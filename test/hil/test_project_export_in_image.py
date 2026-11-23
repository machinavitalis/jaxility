# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A self-contained C project for a Cortex-A build, built in its toolchain image.

``export_project`` took host builds only. For a Pi 5 build it now vendors
the dependency build's cross-built static archives (ADR-018), each checked
against the BLAKE3 the build's manifest recorded for it, with their headers,
a Makefile for the target's pinned compiler and flags, and the closed-loop
HIL program. A copy of the project builds in the toolchain image's container
from its own files alone, the network off (the image holds the compiler and
libc, no acados), and its HIL program's closed loop there is step-locked
with the host reference by the cortex-a76 rows: the container's, not a
Cortex-A76's.

Skips without Docker and the local ``jaxility-cross-aarch64`` image, with
the Pi 5's compiler on ``PATH``, or without acados' ``t_renderer``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import blake3
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"
_ARCHIVES = ("libacados.a", "libhpipm.a", "libblasfeo.a")


def _have_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


pytestmark = [
    pytest.mark.unit,
    pytest.mark.slow,
    pytest.mark.skipif(
        shutil.which("aarch64-none-linux-gnu-gcc") is not None
        or not _have_image(_IMAGE)
        or not _tera_available(),
        reason=(
            f"needs the local {_IMAGE!r} image with the Pi 5's compiler not on "
            "PATH, and acados' t_renderer"
        ),
    ),
]


def _msd(x, u):
    return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.0 * x[0]) / 2.0])


@pytest.fixture(scope="module")
def pi5_project(tmp_path_factory: pytest.TempPathFactory):
    pytest.importorskip("acados_template")
    from jaxility import export_project
    from jaxility.api import build_spec
    from jaxility.lowering import translate
    from jaxility.templates import lqr

    cf = translate(_msd, in_shapes=((2,), (1,)), name="msd_project")
    spec = lqr(
        cf,
        Q=(10.0, 1.0),
        R=(0.1,),
        initial_state=(0.1, 0.0),
        input_bounds=((-5.0,), (5.0,)),
        name="msd_project",
    )
    work = tmp_path_factory.mktemp("pi5-project")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        bundle = build_spec(
            cf,
            spec,
            target="pi5",
            source_attestation_handle=bytes.fromhex("6e" * 32),
            work_dir=work / "build",
            build_timestamp_utc=1,
            validate=False,
        )
    project = export_project(
        bundle, work / "project", deps=work / "build" / "deps", build_timestamp_utc=1
    )
    return bundle, spec, work, project


def test_a_cortex_a_project_vendors_the_cross_built_archives(pi5_project) -> None:
    """Each archive is the build's own, by the BLAKE3 its manifest recorded,
    and the Makefile names the target's compiler and flags, no absolute path."""
    bundle, _, work, project = pi5_project
    lib = project.project_dir / "vendor" / "acados" / "lib"
    assert sorted(p.name for p in lib.iterdir()) == sorted(_ARCHIVES)
    recorded = bundle.manifest.toolchain_versions
    for name in _ARCHIVES:
        digest = blake3.blake3((lib / name).read_bytes()).hexdigest()
        assert digest == recorded[f"dep-archive:{name}"]
        assert project.vendored[f"vendored:vendor/acados/lib/{name}"] == digest
        assert project.manifest.toolchain_versions[f"dep-archive:{name}"] == digest
    makefile = (project.project_dir / "Makefile").read_text()
    assert "CC = aarch64-none-linux-gnu-gcc" in makefile
    assert "-mcpu=cortex-a76" in makefile
    assert str(work) not in makefile and str(Path.home()) not in makefile
    for token in makefile.replace("\\\n", " ").split():
        for flag in ("-I", "-L"):
            if token.startswith(flag):
                assert not token[len(flag) :].startswith("/"), token
    assert project.library_name == "libacados_ocp_solver_msd_project.so"
    assert project.hil_name == "msd_project_hil"
    assert (project.project_dir / "src" / "msd_project_hil_main.c").is_file()


def test_a_cortex_a_project_builds_in_the_image_and_runs_its_parity(
    pi5_project, tmp_path: Path
) -> None:
    """A copy of the project builds in the image's container from its own
    files, the network off; its example runs, and its HIL program's closed
    loop is step-locked with the host reference there."""
    from jaxility.bundle_dir import ocp_trace, trace_schema
    from jaxility.hil import ContainerRunner, ocp_closed_loop_reference, run_hil
    from jaxility.toolchain_image import in_image

    bundle, spec, _, project = pi5_project
    copy = tmp_path / "elsewhere" / "project"
    shutil.copytree(project.project_dir, copy, symlinks=True)
    made = subprocess.run(
        in_image(_IMAGE, ["make", "-C", str(copy)], mounts=(copy,)),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert made.returncode == 0, made.stderr[-1500:]
    for name in (project.library_name, project.example_name, project.hil_name):
        assert (copy / name).is_file(), name
    ran = subprocess.run(
        in_image(_IMAGE, [str(copy / project.example_name)], mounts=(copy,)),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert ran.returncode == 0, (ran.stdout[-800:], ran.stderr[-800:])

    trace = ocp_trace(2, 1)
    n_steps, seed = 40, 0
    reference = ocp_closed_loop_reference(
        bundle.solver,
        _msd,
        initial_state=spec.initial_state,
        plant_dt=spec.time_horizon_s / spec.horizon_steps,
        n_steps=n_steps,
        seed=seed,
        trace=trace,
    )
    runner = ContainerRunner(
        copy / project.hil_name, image=_IMAGE, target_family=bundle.target.family
    )
    report = run_hil(
        reference,
        runner,
        target_family=bundle.target.family,
        dtype="float64",
        schema=trace_schema(trace),
        n_steps=n_steps,
        seed=seed,
    )
    report.assert_passed()
    assert report.where is not None and "not a cortex-a76" in report.where
    for q in report.equivalence.per_quantity:
        print(f"{q.quantity}: max |error| {q.max_abs_error:.3g}")


def test_a_cortex_a_project_needs_its_dependency_build(pi5_project, tmp_path) -> None:
    from jaxility import export_project
    from jaxility.errors import TargetError

    bundle, *_ = pi5_project
    with pytest.raises(TargetError, match="deps="):
        export_project(bundle, tmp_path / "p")


def test_archives_that_do_not_hash_as_the_build_recorded_are_refused(
    pi5_project, tmp_path
) -> None:
    from jaxility import export_project
    from jaxility.errors import ManifestError

    bundle, _, work, _ = pi5_project
    deps = tmp_path / "deps"
    shutil.copytree(work / "build" / "deps", deps)
    with (deps / "lib" / "libhpipm.a").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(ManifestError, match="libhpipm.a"):
        export_project(bundle, tmp_path / "p", deps=deps)
