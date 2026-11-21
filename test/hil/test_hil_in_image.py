# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""HIL parity of a cross-built binary run in its toolchain image.

:class:`jaxility.hil.ContainerRunner` starts a cross-built Linux HIL binary
in a local container image (never pulled, no network), so a Pi 5 build's
step-locked parity can be judged off the board. The machine is a Linux
container on the build host, not a Cortex-A76, and the report says so.

Three layers:

* **the runner** — the ``docker run`` it composes and the place it names, with
  ``subprocess.run`` stubbed (runs everywhere);
* **the fixture** — the deterministic C fixture cross-compiled with the
  pinned compiler in the image and run there through :func:`run_hil`;
* **the OCP controller** — the acados cartpole controller cross-built for
  the Pi 5 in the image (acados, blasfeo and hpipm from a copy of the acados
  source), its closed-loop HIL binary linked against that build's own
  shared object, run in the container, and compared step for step with the
  host reference.

The image tiers skip without Docker and the local ``jaxility-cross-aarch64``
image (and, for the controller, an acados install and source tree).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from cartpole_reference import cartpole_reference

from jaxility.errors import HILError
from jaxility.hil import (
    CARTPOLE_LQR_SCHEMA,
    CARTPOLE_SCHEMA,
    ContainerRunner,
    LocalRunner,
    run_hil,
)

_IMAGE = "jaxility-cross-aarch64"
_FIXTURE_SRC = Path(__file__).parent / "fixtures" / "cartpole_hil.c"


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


_HAVE_IMAGE = _have_image(_IMAGE)
_NEEDS_IMAGE = pytest.mark.skipif(
    not _HAVE_IMAGE, reason=f"needs Docker and the local {_IMAGE!r} image"
)


# ---------------------------------------------------------------------------
# The runner, with subprocess.run stubbed
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_container_runner_runs_the_binary_in_the_image_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The runner starts the binary in the named local image with no pull and
    no network, its directory mounted at its own path; its label and place
    say a container on this build host, not the target."""
    from jaxility.hil import runner as runner_mod
    from jaxility.toolchain_image import in_image

    exe = tmp_path / "bin" / "cartpole_hil"
    exe.parent.mkdir()
    exe.write_bytes(b"\x7fELF")
    calls: list[list[str]] = []

    def fake_run(argv, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, stdout="trace\n", stderr="")

    monkeypatch.setattr(runner_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(runner_mod, "image_id", lambda image: "sha256:abc")
    monkeypatch.setattr(runner_mod, "image_platform", lambda image: "linux/arm64")

    runner = ContainerRunner(exe, image=_IMAGE, target_family="cortex-a76")
    assert runner.run(n_steps=40, seed=3) == "trace\n"
    assert calls == [in_image(_IMAGE, [str(exe), "40", "3"], mounts=(exe.parent,))]
    assert calls[0][:5] == ["docker", "run", "--rm", "--pull=never", "--network=none"]
    assert runner.label == f"container:{_IMAGE}:{exe}"
    assert runner.where == (
        f"the {_IMAGE} image's linux/arm64 container on this build host, "
        "not a cortex-a76"
    )


@pytest.mark.unit
def test_container_runner_refuses_a_missing_binary(tmp_path: Path) -> None:
    runner = ContainerRunner(tmp_path / "absent", image=_IMAGE)
    with pytest.raises(HILError, match="not found"):
        runner.run(n_steps=1, seed=0)


@pytest.mark.unit
def test_run_hil_report_says_where_it_ran(local_hil_binary) -> None:
    """A runner that names its place puts it in the report; one that does
    not leaves it unset."""

    class Placed:
        label = "placed"
        where = "somewhere stated"

        def run(self, *, n_steps: int, seed: int) -> str:
            return LocalRunner(local_hil_binary).run(n_steps=n_steps, seed=seed)

    kwargs = {
        "target_family": "cortex-a76",
        "dtype": "float32",
        "schema": CARTPOLE_SCHEMA,
        "n_steps": 20,
    }
    reference = cartpole_reference(20, 0)
    assert run_hil(reference, Placed(), **kwargs).where == "somewhere stated"
    assert run_hil(reference, LocalRunner(local_hil_binary), **kwargs).where is None


# ---------------------------------------------------------------------------
# The fixture, cross-compiled and run in the image
# ---------------------------------------------------------------------------


@pytest.mark.unit
@_NEEDS_IMAGE
def test_fixture_cross_compiled_runs_its_parity_in_the_image(tmp_path: Path) -> None:
    """The pinned compiler builds the fixture in the image; the container
    runs it, and its trace matches the host reference step for step."""
    from jaxility.toolchain_image import in_image

    exe = tmp_path / "cartpole_hil"
    argv = [
        "aarch64-none-linux-gnu-gcc",
        "-mcpu=cortex-a76",
        "-O2",
        "-std=c99",
        str(_FIXTURE_SRC),
        "-o",
        str(exe),
    ]
    built = subprocess.run(
        in_image(_IMAGE, argv, cwd=tmp_path), capture_output=True, text=True
    )
    assert built.returncode == 0, built.stderr
    assert exe.read_bytes()[:4] == b"\x7fELF"

    n_steps = 200
    runner = ContainerRunner(exe, image=_IMAGE, target_family="cortex-a76")
    report = run_hil(
        cartpole_reference(n_steps, 0),
        runner,
        target_family="cortex-a76",
        dtype="float32",
        schema=CARTPOLE_SCHEMA,
        n_steps=n_steps,
    )
    report.assert_passed()
    assert report.runner_label == f"container:{_IMAGE}:{exe}"
    assert report.where is not None and "not a cortex-a76" in report.where


# ---------------------------------------------------------------------------
# The acados OCP controller, cross-built for the Pi 5 and run in the image
# ---------------------------------------------------------------------------


def _acados_source_dir() -> Path | None:
    env = os.environ.get("JAXILITY_ACADOS_DIR")
    candidates = [Path(env)] if env else []
    candidates.append(Path.home() / "Dev" / "acados")
    for c in candidates:
        if (c / "CMakeLists.txt").exists():
            return c
    return None


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR") or str(_acados_source_dir() or "")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


_ACADOS_SRC = _acados_source_dir()
_OCP_IN_IMAGE = (
    _HAVE_IMAGE
    and shutil.which("aarch64-none-linux-gnu-gcc") is None
    and _ACADOS_SRC is not None
    and _tera_available()
)


@pytest.mark.unit
@pytest.mark.slow
@pytest.mark.skipif(
    not _OCP_IN_IMAGE,
    reason=(
        f"needs the local {_IMAGE!r} image with the compiler not on PATH, an "
        "acados source tree and its t_renderer"
    ),
)
def test_ocp_controller_hil_parity_in_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cartpole OCP controller built for the Pi 5 in the image runs its
    closed loop in the container, linked against the build's own shared
    object, and is step-locked with the host reference (acados control, RK4
    plant) at cortex-a76 x float64; the report says the container."""
    pytest.importorskip("acados_template")
    pytest.importorskip("casadi")
    import blake3
    from cartpole_lqr_reference import build_cartpole_lqr, closed_loop_reference

    from jaxility import build_cross_deps, cross_build_for_target
    from jaxility.bench.cartpole import INITIAL_STATE, cartpole_spec
    from jaxility.hil import (
        CARTPOLE_LQR_TRACE,
        cross_build_controller_hil_binary,
        generate_controller_hil_source,
    )
    from jaxility.targets import PI5

    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    assert _ACADOS_SRC is not None
    deps = build_cross_deps(
        target=PI5,
        acados_source_dir=_ACADOS_SRC,
        build_dir=tmp_path / "deps-build",
        install_prefix=tmp_path / "deps",
    )
    dynamics, spec = cartpole_spec()
    bundle = cross_build_for_target(
        dynamics=dynamics,
        spec=spec,
        target=PI5,
        source_attestation_handle=bytes(32),
        work_dir=tmp_path / "pi5",
        deps=deps,
    )
    source = generate_controller_hil_source(
        model_name=spec.name,
        nx=4,
        nu=1,
        trace=CARTPOLE_LQR_TRACE,
        initial_state=INITIAL_STATE,
    )
    exe = cross_build_controller_hil_binary(bundle, deps=deps, source=source)
    # The binary loads the build's own bytes, beside it.
    beside = exe.parent / bundle.shared_library_path.name
    assert blake3.blake3(beside.read_bytes()).digest() == (
        bundle.manifest.artifact_content_hash
    )

    n_steps, seed = 40, 0
    host = build_cartpole_lqr(tmp_path / "host")
    reference = closed_loop_reference(host.solver, n_steps, seed)
    runner = ContainerRunner(exe, image=_IMAGE, target_family=PI5.family)
    report = run_hil(
        reference,
        runner,
        target_family=PI5.family,
        dtype="float64",
        schema=CARTPOLE_LQR_SCHEMA,
        n_steps=n_steps,
        seed=seed,
    )
    report.assert_passed()
    assert report.where is not None
    assert "container on this build host" in report.where
    assert "not a cortex-a76" in report.where
    for q in report.equivalence.per_quantity:
        print(f"{q.quantity}: max |error| {q.max_abs_error:.3g}")
