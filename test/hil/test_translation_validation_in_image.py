# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The translation validation's Cortex-A stage, run in the toolchain image.

A Pi 5 build's report judged only the host's compiled C (its host-side
solver) and named the cross-compiled C as not covered. With the toolchain
image named, the ``c_cross_compile_target`` stage runs the C cross-compiled
for the Pi 5 (the build's own shared object) in that image's container: it
solves the same sweep of initial states as the host stage, and each step of
each solved trajectory is compared with one step of the source by the
``cortex-a76`` rows. The stage says it is the container's, not a
Cortex-A76's; with no image named it stays not covered.

Skips without Docker and the local ``jaxility-cross-aarch64`` image, with
the Pi 5's compiler on ``PATH`` (the image is not used then), or without an
acados source tree and its ``t_renderer``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from jaxility.cli import main as cli_main
from jaxility.testing import index_quantities, validate_translation
from jaxility.testing.tolerances import lookup_tolerance

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"
_STAGE = "c_cross_compile_target"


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
    """x = [position, velocity]; m = 2 kg, c = 0.4 N.s/m, k = 2 N/m."""
    return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.0 * x[0]) / 2.0])


def _msd_wrong_stiffness(x, u):
    return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.5 * x[0]) / 2.0])


N_STEPS, HORIZON_S = 20, 1.0


@pytest.fixture(scope="module")
def pi5_build(tmp_path_factory: pytest.TempPathFactory):
    """The mass-spring-damper LQR built for the Pi 5 by ``jaxility build``'s
    lane, in the image, with its validation report."""
    pytest.importorskip("acados_template")
    from jaxility.api import build_spec
    from jaxility.lowering import translate
    from jaxility.templates import lqr

    cf = translate(_msd, in_shapes=((2,), (1,)), name="msd_cross_tv")
    spec = lqr(
        cf,
        Q=(10.0, 1.0),
        R=(0.1,),
        initial_state=(0.1, 0.0),
        input_bounds=((-5.0,), (5.0,)),
        name="msd_cross_tv",
        horizon_steps=N_STEPS,
        time_horizon_s=HORIZON_S,
    )
    out = tmp_path_factory.mktemp("cross-tv") / "build"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        bundle = build_spec(
            cf,
            spec,
            target="pi5",
            source_attestation_handle=bytes.fromhex("5d" * 32),
            work_dir=out,
            build_timestamp_utc=0,
            source=_msd,
        )
    return bundle, cf, out


def _report(pi5_build, source=_msd):
    bundle, cf, out = pi5_build
    return validate_translation(
        bundle,
        source,
        cf,
        source_model="blake3:" + "5d" * 32,
        n_steps=N_STEPS,
        dt_s=HORIZON_S / N_STEPS,
        quantities=index_quantities(position=(0,), velocity=(1,)),
        cross_deps=out / "deps",
    )


def test_the_build_judges_its_cross_built_c_in_the_image(pi5_build, capsys) -> None:
    """The Pi 5 build's own report covers the cross-compiled C, run in the
    image's container over the host stage's sweep and judged by the
    cortex-a76 rows; it says the container, not a Cortex-A76."""
    from jaxility.testing import TranslationValidationReport

    bundle, _, out = pi5_build
    report = TranslationValidationReport.model_validate_json(
        (out / "validation.json").read_text()
    )
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == [
        "jax_to_casadi",
        "casadi_to_acados_c_host",
        _STAGE,
    ]
    assert report.stages_not_covered == ["on_target_execution"]
    assert _STAGE not in report.not_covered_why
    stage = {s.stage: s for s in report.stages}[_STAGE]
    assert stage.where is not None
    assert "container on this build host, not a cortex-a76" in stage.where
    assert "cross-compiled for pi5" in stage.candidate
    # The same sweep, each start solved in the container and judged there.
    assert stage.sweep is not None
    assert [s.initial_state for s in stage.sweep] == [
        s.initial_state for s in report.sweep
    ]
    assert all(s.judged and s.solve is not None for s in stage.sweep)
    residual = max(s.solve.residuals.equality for s in stage.sweep if s.solve)
    for qd in stage.equivalence.per_quantity:
        row = lookup_tolerance("cortex-a76", "float64", qd.quantity)
        assert qd.tolerance.abs_tol == row.abs_tol + residual
        assert qd.tolerance.rel_tol == row.rel_tol
        assert qd.passed
    assert report.schema_version == 2
    # The manifest names the report and its stages, and verify checks it.
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["validation"]["stages_covered"][-1] == _STAGE
    assert manifest["validation"]["passed"] is True
    assert cli_main(["verify", str(out / "manifest.json")]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["validation_matches"] is True
    for qd in stage.equivalence.per_quantity:
        print(f"{qd.quantity}: max |error| {qd.max_abs_error:.3g}")


def test_a_wrong_model_fails_the_cortex_a_stage(pi5_build, monkeypatch) -> None:
    """Checked against a source with a 25 % stiffness error, the container's
    solved trajectories fail the cortex-a76 rows."""
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    report = _report(pi5_build, source=_msd_wrong_stiffness)
    stage = {s.stage: s for s in report.stages}[_STAGE]
    assert not stage.passed
    assert not report.overall_passed


def test_the_cortex_a_stage_is_not_covered_without_an_image(
    pi5_build, monkeypatch
) -> None:
    """With no image named, the cross-compiled C cannot run here: the stage
    stays not covered, with why, and the report is the host stages' (v1)."""
    monkeypatch.delenv("JAXILITY_TOOLCHAIN_IMAGE", raising=False)
    report = _report(pi5_build)
    assert _STAGE in report.stages_not_covered
    assert "JAXILITY_TOOLCHAIN_IMAGE" in report.not_covered_why[_STAGE]
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    assert report.schema_version == 1
    assert report.overall_passed
