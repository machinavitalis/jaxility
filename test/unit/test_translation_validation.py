# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Translation-validation report on a host build.

A mass-spring-damper under an LQR controller is built for the host; the
report compares the CasADi translation and the compiled acados C against
the JAX source, ties itself to the build's manifest and artifact hashes,
and fails when the source it is checked against is not the one built.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_for_target
from jaxility.lowering import translate
from jaxility.targets import current_host_target
from jaxility.templates import lqr
from jaxility.testing import (
    TranslationValidationReport,
    index_quantities,
    validate_translation,
)
from jaxility.testing.tolerances import lookup_tolerance

jax.config.update("jax_enable_x64", True)


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


_TERA = _tera_available()

SOURCE_MODEL = "blake3:" + "5d" * 32


def _msd(state, control):
    """x = [position, velocity]; m = 2 kg, c = 0.4 N.s/m, k = 2 N/m."""
    return jnp.array([state[1], (control[0] - 0.4 * state[1] - 2.0 * state[0]) / 2.0])


def _msd_wrong_stiffness(state, control):
    return jnp.array([state[1], (control[0] - 0.4 * state[1] - 2.5 * state[0]) / 2.0])


N_STEPS, HORIZON_S = 20, 1.0


@pytest.fixture(scope="module")
def build(tmp_path_factory: pytest.TempPathFactory):
    cf = translate(_msd, in_shapes=((2,), (1,)), name="msd_tv")
    spec = lqr(
        cf,
        Q=(10.0, 1.0),
        R=(0.1,),
        initial_state=(0.1, 0.0),
        input_bounds=((-5.0,), (5.0,)),
        name="msd_tv",
        horizon_steps=N_STEPS,
        time_horizon_s=HORIZON_S,
    )
    bundle = build_for_target(
        dynamics=cf,
        spec=spec,
        target=current_host_target(),
        source_attestation_handle=bytes.fromhex("5d" * 32),
        work_dir=tmp_path_factory.mktemp("tv") / "build",
        build_timestamp_utc=0,
    )
    return bundle, cf


def _report(build, source=_msd) -> TranslationValidationReport:
    bundle, cf = build
    return validate_translation(
        bundle,
        source,
        cf,
        source_model=SOURCE_MODEL,
        n_steps=N_STEPS,
        dt_s=HORIZON_S / N_STEPS,
        quantities=index_quantities(position=(0,), velocity=(1,)),
    )


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_msd_lqr_host_build_passes_translation_validation(build) -> None:
    report = _report(build)
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    assert report.stages_not_covered == [
        "c_cross_compile_target",
        "on_target_execution",
    ]
    by_stage = {s.stage: s for s in report.stages}
    for qd in by_stage["jax_to_casadi"].equivalence.per_quantity:
        assert qd.max_abs_error <= qd.tolerance.abs_tol
    # acados' ERK (4 stages, 1 step) is the same scheme as the reference.
    for qd in by_stage["casadi_to_acados_c_host"].equivalence.per_quantity:
        assert qd.max_abs_error < 1e-9, qd


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_report_is_tied_to_the_build(build) -> None:
    bundle, _ = build
    report = _report(build)
    assert report.source_model == SOURCE_MODEL
    assert report.source_attestation_handle == bundle.manifest.source_attestation_handle
    assert report.manifest_content_hash == bundle.manifest.content_hash()
    assert report.artifact_content_hash == bundle.artifact.content_hash
    assert report.target_profile_hash == bundle.target.hash
    assert set(report.toolchain_versions) >= {"acados-template", "casadi"}
    assert report.inputs.n_steps == N_STEPS
    assert len(report.inputs.controls) == N_STEPS
    assert report.inputs.initial_state == pytest.approx([0.1, 0.0])


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_report_round_trips_and_hash_is_stable(build) -> None:
    report = _report(build)
    again = TranslationValidationReport.model_validate_json(report.model_dump_json())
    assert again == report
    assert again.content_hash() == report.content_hash()
    assert _report(build).content_hash() == report.content_hash()


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_wrong_source_fails_the_translation_stage(build) -> None:
    """A 25% stiffness error fails the ULP-bounded stage.

    The host stage's bound is engineering-grade (``test/EQUIVALENCE.md``),
    so the same error stays inside it there; see ``KNOWN_GAPS.md``.
    """
    report = _report(build, source=_msd_wrong_stiffness)
    assert not report.overall_passed
    assert report.stages[0].stage == "jax_to_casadi"
    assert not report.stages[0].passed
    with pytest.raises(Exception, match="stage jax_to_casadi"):
        report.assert_passed()


@pytest.mark.unit
def test_index_quantities_pads_controls() -> None:
    states = np.arange(6.0).reshape(3, 2)
    controls = np.array([[1.0], [2.0]])
    q = index_quantities(position=(0,), velocity=(1,))(states, controls)
    assert q["joint_position"].tolist() == [[0.0], [2.0], [4.0]]
    assert q["joint_velocity"].tolist() == [[1.0], [3.0], [5.0]]
    assert q["actuator_torque"].tolist() == [[1.0], [2.0], [2.0]]


@pytest.mark.unit
def test_jax_casadi_rows_are_ulp_bounded() -> None:
    for quantity in ("joint_position", "joint_velocity", "actuator_torque"):
        row = lookup_tolerance("jax-casadi", "float64", quantity)
        assert row.grade == "ulp-bounded"
        assert row.abs_tol <= 1e-12
