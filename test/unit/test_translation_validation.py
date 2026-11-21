# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Translation-validation report on a host build.

A mass-spring-damper under an LQR controller is built for the host; the
report compares the CasADi translation and the compiled acados C against
the JAX source, ties itself to the build's manifest and artifact hashes,
and fails when the source it is checked against is not the one built.

A cart-pole drawn in blocks, steered from 0.4 rad off upright to hanging,
is judged on a converged solve: one real-time iteration from a cold start
is not yet its controls' trajectory. A solve that does not converge leaves
the compiled stage unjudged, with its residuals.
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
from jaxility.errors import EquivalenceError
from jaxility.lowering import continuous_dynamics, translate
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
def test_a_linear_plant_converges_in_one_real_time_iteration(build) -> None:
    solve = _report(build).solve
    assert (solve.nlp_solver_type, solve.start) == ("SQP_RTI", "cold")
    assert solve.converged
    assert solve.iterations == 1
    assert solve.residuals.equality <= solve.tolerances.equality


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
def test_a_25_percent_stiffness_error_fails_every_stage(build) -> None:
    """The compiled C matches its source to round-off, so the host stage
    judges by rows set from what it achieves: a source with a 25 % stiffness
    error fails there as well as in the translation stage."""
    report = _report(build, source=_msd_wrong_stiffness)
    assert not report.overall_passed
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    assert [s.passed for s in report.stages] == [False, False]
    host = report.stages[1].equivalence
    assert host.target_family == "acados-c-host"
    position = next(q for q in host.per_quantity if q.quantity == "joint_position")
    assert position.max_abs_error > 1e3 * position.tolerance.abs_tol
    with pytest.raises(EquivalenceError, match="stage jax_to_casadi"):
        report.assert_passed()


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_the_host_stage_is_judged_over_a_sweep_of_initial_states(build) -> None:
    """Each start of the sweep (the spec's, then one either side of it along
    each state) is solved to convergence, and each step of its solved
    trajectory is compared with one step of the source from the same state."""
    report = _report(build)
    starts = [s.initial_state for s in report.sweep]
    assert len(starts) == 5 and starts[0] == pytest.approx([0.1, 0.0])
    assert len({tuple(s) for s in starts}) == 5
    assert all(s.judged and s.solve.converged for s in report.sweep)
    assert report.inputs.initial_state == pytest.approx(starts[0])
    host = report.stages[1].equivalence
    assert host.target_family == "acados-c-host"
    for qd in host.per_quantity:
        assert qd.tolerance.grade == "ulp-bounded", qd
        assert qd.max_abs_error <= qd.tolerance.abs_tol, qd
    # The solver is left at the spec's start.
    bundle, _ = build
    assert bundle.solver.get(0, "x") == pytest.approx([0.1, 0.0])


@pytest.mark.unit
def test_acados_c_host_rows_are_ulp_bounded() -> None:
    for quantity in ("joint_position", "joint_velocity", "actuator_torque"):
        row = lookup_tolerance("acados-c-host", "float64", quantity)
        assert row.grade == "ulp-bounded"
        assert row.abs_tol <= 1e-11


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


# A cart-pole drawn in blocks (``cartpole_blocks``), steered from 0.4 rad off
# upright to the default reference zero (hanging), with no input bounds.
OFF_UPRIGHT_RAD = 0.4


@pytest.fixture(scope="module")
def cartpole_build(tmp_path_factory: pytest.TempPathFactory):
    cb = pytest.importorskip("cartpole_blocks")
    x0 = cb.UPRIGHT + np.array([0.0, OFF_UPRIGHT_RAD, 0.0, 0.0])
    dyn = continuous_dynamics(cb.plant(x0), input_shapes=((),))
    cf = translate(dyn.fn, in_shapes=dyn.in_shapes, name="cartpole_swing")
    spec = lqr(
        cf,
        Q=(10.0, 10.0, 1.0, 1.0),
        R=(0.1,),
        initial_state=tuple(dyn.initial_state),
        name="cartpole_swing",
        horizon_steps=N_STEPS,
        time_horizon_s=HORIZON_S,
    )
    bundle = build_for_target(
        dynamics=cf,
        spec=spec,
        target=current_host_target(),
        source_attestation_handle=bytes.fromhex("5d" * 32),
        work_dir=tmp_path_factory.mktemp("tv_cartpole") / "build",
        build_timestamp_utc=0,
    )
    return bundle, dyn.fn, cf


def _cartpole_report(cartpole_build, **kwargs) -> TranslationValidationReport:
    bundle, f, cf = cartpole_build
    return validate_translation(
        bundle,
        f,
        cf,
        source_model=SOURCE_MODEL,
        n_steps=N_STEPS,
        dt_s=HORIZON_S / N_STEPS,
        quantities=index_quantities(position=(0, 1), velocity=(2, 3)),
        **kwargs,
    )


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_the_drawn_nonlinear_cartpole_passes_every_host_stage_on_a_converged_solve(
    cartpole_build,
) -> None:
    report = _cartpole_report(cartpole_build)
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    solve = report.solve
    assert solve.converged and solve.start == "cold"
    assert 1 < solve.iterations <= solve.max_iterations
    for name in ("stationarity", "equality", "inequality", "complementarity"):
        assert getattr(solve.residuals, name) <= getattr(solve.tolerances, name)
    for stage in report.stages:
        for qd in stage.equivalence.per_quantity:
            assert qd.max_abs_error <= qd.tolerance.abs_tol, (stage.stage, qd)


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_a_solve_that_does_not_converge_is_reported_not_judged(cartpole_build) -> None:
    report = _cartpole_report(cartpole_build, max_iterations=1)
    solve = report.solve
    assert not solve.converged
    assert (solve.iterations, solve.max_iterations) == (1, 1)
    assert solve.residuals.equality > solve.tolerances.equality
    # The translation is still judged; the compiled stage is not.
    assert report.stages_covered == ["jax_to_casadi"]
    assert report.stages[0].passed
    assert report.stages_not_covered[0] == "casadi_to_acados_c_host"
    assert not report.overall_passed
    with pytest.raises(EquivalenceError, match="not judged: the acados solve") as exc:
        report.assert_passed()
    assert "did not converge in 1 iterations" in str(exc.value)


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_a_callers_solve_goes_on_to_convergence(cartpole_build) -> None:
    cold = _cartpole_report(cartpole_build)
    solver = cartpole_build[0].solver
    solver.reset()
    assert solver.solve() == 0
    warm = _cartpole_report(cartpole_build, solve=False)
    assert warm.solve.start == "caller" and warm.solve.converged
    assert warm.solve.iterations == cold.solve.iterations - 1
    assert warm.inputs.controls == cold.inputs.controls
    assert warm.overall_passed
