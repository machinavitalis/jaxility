# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Translation-validation report: a generated controller against its source model.

:func:`validate_translation` takes a host build (:class:`~jaxility.BuildBundle`)
and the JAX dynamics it was lowered from, and checks each lowering stage it
can observe on the build host against the source:

* ``jax_to_casadi`` — the CasADi function :func:`~jaxility.lowering.translate`
  produced, forward-integrated with ERK4 over the compared control sequence,
  against the JAX source integrated the same way. Tolerances:
  ``jax-casadi`` × ``float64``.
* ``casadi_to_acados_c_host`` — the acados-generated C, compiled for the
  build host and loaded as the build's shared library: its solved
  predicted trajectory against the JAX source integrated with ERK4 from the
  same initial state over the same controls. Tolerances: the build
  target's family × ``dtype``.

The solve is iterated until it has converged: an ``SQP_RTI`` solver does
one SQP iteration per call, and from a cold start (a zero guess) on a
nonlinear plant that iterate's states are not yet its controls'
trajectory, so comparing it would judge the solver, not the translation.
The report's :class:`SolveRecord` states the iterations and the residuals
against the solver's own tolerances. A solve that does not converge
within its iteration budget leaves the host stage unjudged: the report
lists it under ``stages_not_covered``, with the residuals, and does not
pass.

Cross-compilation for an Arm target and execution on that target are
*not* covered here; the report lists them under ``stages_not_covered``
(on-target parity is :mod:`jaxility.hil`). The report carries what it was
run on (initial state, control sequence, step, integrator), the per-quantity
max errors against the tolerance rows used, the toolchain versions, and the
hashes that tie it to the build: the source model's handle, the source
attestation handle, the manifest's content hash and the artifact's content
hash. :meth:`TranslationValidationReport.content_hash` is BLAKE3 over its
canonical bytes; nothing in it depends on wall time.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import blake3
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..errors import EquivalenceError
from ..manifest.canonical import canonical_dumps
from ..manifest.models import HexBytes
from .equivalence import EquivalenceReport, Trajectory, compare

if TYPE_CHECKING:
    from ..builder import BuildBundle
    from ..lowering import CasadiFunction

TRANSLATION_REPORT_KIND: Literal["jaxility.translation_validation"] = (
    "jaxility.translation_validation"
)
TRANSLATION_SCHEMA_V0 = 0

STAGE_JAX_CASADI = "jax_to_casadi"
STAGE_ACADOS_C_HOST = "casadi_to_acados_c_host"
STAGES_NOT_COVERED = ("c_cross_compile_target", "on_target_execution")
"""Stages a host translation validation does not observe."""

JAX_CASADI_FAMILY = "jax-casadi"
"""Tolerance family of the ``jax_to_casadi`` stage (``test/EQUIVALENCE.md``)."""

QuantityMap = Callable[[np.ndarray, np.ndarray], Trajectory]
"""Maps ``(states (N+1, nx), controls (N, nu))`` to the compared quantities."""


class ComparedInputs(BaseModel):
    """What every stage was run on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_state: list[float]
    controls: list[list[float]]
    """The control sequence, one row per step (the solved OCP's controls)."""
    n_steps: int = Field(ge=1)
    dt_s: float = Field(gt=0)
    integrator: Literal["erk4"] = "erk4"
    """How the source (and the CasADi stage) is integrated per step."""
    control_source: Literal["acados_solution"] = "acados_solution"


class SolveResiduals(BaseModel):
    """acados' four KKT residuals (``get_residuals``), or their tolerances."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stationarity: float = Field(ge=0)
    equality: float = Field(ge=0)
    """The dynamics' defects: how far the iterate's states are from the
    trajectory its controls give."""
    inequality: float = Field(ge=0)
    complementarity: float = Field(ge=0)


class SolveRecord(BaseModel):
    """The acados solve the host stage is judged on, and how it was reached."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nlp_solver_type: Literal["SQP", "SQP_RTI"]
    start: Literal["cold", "caller"]
    """``cold``: from a reset (zero) iterate; ``caller``: warm, from the
    iterate the caller's own solve left."""
    iterations: int = Field(ge=0)
    """SQP iterations this validation ran: one per call for ``SQP_RTI``,
    acados' own count for ``SQP``."""
    max_iterations: int = Field(ge=1)
    residuals: SolveResiduals
    """At the judged iterate."""
    tolerances: SolveResiduals
    """The solver's own (``nlp_solver_tol_*``)."""
    converged: bool
    """Every residual within its tolerance."""


class StageResult(BaseModel):
    """One lowering stage compared against the source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    candidate: str
    """What was evaluated as the candidate, in words."""
    passed: bool
    equivalence: EquivalenceReport


class TranslationValidationReport(BaseModel):
    """A generated controller checked against its source model, stage by stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["jaxility.translation_validation"] = TRANSLATION_REPORT_KIND
    schema_version: int = Field(default=TRANSLATION_SCHEMA_V0, ge=0)
    source_model: str
    """The caller's handle of the source model (e.g. its canonical hash)."""
    source_attestation_handle: HexBytes
    manifest_content_hash: HexBytes
    """The attestation this report belongs to."""
    artifact_content_hash: HexBytes
    target_name: str
    target_family: str
    target_profile_hash: HexBytes
    dtype: Literal["float32", "float64"]
    toolchain_versions: dict[str, str]
    stages_covered: list[str]
    stages_not_covered: list[str]
    inputs: ComparedInputs
    solve: SolveRecord
    stages: list[StageResult]
    overall_passed: bool
    """Every covered stage passed, on a converged solve."""

    def content_hash(self) -> bytes:
        """BLAKE3 over the canonical bytes of the report."""
        return blake3.blake3(canonical_dumps(self.model_dump(mode="python"))).digest()

    def assert_passed(self) -> None:
        """Raise :class:`EquivalenceError` naming every failed stage, or the
        solve that did not converge."""
        if not self.solve.converged:
            raise EquivalenceError(
                f"stage {STAGE_ACADOS_C_HOST} not judged: {_not_converged(self.solve)}"
            )
        for stage in self.stages:
            if not stage.passed:
                try:
                    stage.equivalence.assert_passed()
                except EquivalenceError as exc:
                    raise EquivalenceError(f"stage {stage.stage}: {exc}") from exc


def index_quantities(position: Sequence[int], velocity: Sequence[int]) -> QuantityMap:
    """A :data:`QuantityMap` from state indices.

    ``joint_position`` is ``states[:, position]``, ``joint_velocity`` is
    ``states[:, velocity]``, ``actuator_torque`` the controls padded with
    their last row so all three share the time axis.
    """
    pos, vel = list(position), list(velocity)

    def to_quantities(states: np.ndarray, controls: np.ndarray) -> Trajectory:
        padded = np.vstack([controls, controls[-1:]])
        return {
            "joint_position": states[:, pos],
            "joint_velocity": states[:, vel],
            "actuator_torque": padded,
        }

    return to_quantities


def _erk4(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    controls: np.ndarray,
    dt: float,
) -> np.ndarray:
    states = np.zeros((controls.shape[0] + 1, x0.shape[0]), dtype=np.float64)
    states[0] = x0
    for k, u in enumerate(controls):
        x = states[k]
        k1 = f(x, u)
        k2 = f(x + 0.5 * dt * k1, u)
        k3 = f(x + 0.5 * dt * k2, u)
        k4 = f(x + dt * k3, u)
        states[k + 1] = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return states


_RESIDUALS = ("stationarity", "equality", "inequality", "complementarity")
_STATUS = {1: "NaN detected", 2: "iteration limit", 3: "minimum step", 4: "QP failure"}


def _residuals(values: Any) -> SolveResiduals:
    pairs = zip(_RESIDUALS, values, strict=True)
    return SolveResiduals(**{k: float(v) for k, v in pairs})


def _not_converged(solve: SolveRecord) -> str:
    res, tol = solve.residuals, solve.tolerances
    worst = max(_RESIDUALS, key=lambda k: getattr(res, k) / (getattr(tol, k) or 1e-300))
    return (
        f"the acados solve ({solve.nlp_solver_type}) did not converge in "
        f"{solve.iterations} iterations: {worst} residual "
        f"{getattr(res, worst):.3g} > {getattr(tol, worst):.3g}"
    )


def _converge(solver: Any, *, cold: bool, max_iterations: int | None) -> SolveRecord:
    """Iterate ``solver`` until its residuals are within its own tolerances.

    ``SQP_RTI`` does one SQP iteration per call, each warm-started from the
    last; ``SQP`` iterates inside one call. Raises :class:`EquivalenceError`
    when acados fails (NaN, a failed QP), since nothing is left to compare.
    """
    opts = solver.ocp.solver_options
    kind = opts.nlp_solver_type
    tol = np.array(
        [
            opts.nlp_solver_tol_stat,
            opts.nlp_solver_tol_eq,
            opts.nlp_solver_tol_ineq,
            opts.nlp_solver_tol_comp,
        ],
        dtype=np.float64,
    )
    budget = int(opts.nlp_solver_max_iter if max_iterations is None else max_iterations)
    if budget < 1:
        raise ValueError(f"max_iterations must be at least 1; got {budget}.")

    def residuals() -> np.ndarray:
        res = np.asarray(solver.get_residuals(recompute=True), dtype=np.float64)
        if not np.all(np.isfinite(res)):
            raise EquivalenceError(
                f"acados solve left non-finite residuals {res.tolist()}; nothing "
                "to compare."
            )
        return res

    def call(done: int) -> int:
        status = int(solver.solve())
        if status not in (0, 2) or (status == 2 and kind != "SQP"):
            raise EquivalenceError(
                f"acados solve returned status {status} "
                f"({_STATUS.get(status, 'failed')}) at iteration {done + 1}; "
                "nothing to compare."
            )
        return int(solver.get_stats("sqp_iter")) if kind == "SQP" else 1

    if cold:
        # A cold start: the same build gives the same iterates, and so the
        # same report, however often it is validated.
        solver.reset()
        res = None
    else:
        res = residuals()
    iterations = 0
    if kind == "SQP":
        if res is None or not np.all(res <= tol):
            solver.options_set("max_iter", budget)
            try:
                iterations = call(0)
            finally:
                solver.options_set("max_iter", int(opts.nlp_solver_max_iter))
            res = residuals()
    else:
        while iterations < budget and (res is None or not np.all(res <= tol)):
            iterations += call(iterations)
            res = residuals()
    assert res is not None
    return SolveRecord(
        nlp_solver_type=kind,
        start="cold" if cold else "caller",
        iterations=iterations,
        max_iterations=budget,
        residuals=_residuals(res),
        tolerances=_residuals(tol),
        converged=bool(np.all(res <= tol)),
    )


def _solver_trajectory(solver: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    states = np.array([solver.get(k, "x") for k in range(n + 1)], dtype=np.float64)
    controls = np.array([solver.get(k, "u") for k in range(n)], dtype=np.float64)
    return states, controls.reshape(n, -1)


def validate_translation(
    bundle: BuildBundle,
    source: Callable[[Any, Any], Any],
    dynamics: CasadiFunction,
    *,
    source_model: str,
    n_steps: int,
    dt_s: float,
    quantities: QuantityMap,
    dtype: Literal["float32", "float64"] = "float64",
    solve: bool = True,
    max_iterations: int | None = None,
) -> TranslationValidationReport:
    """Check a host build against its JAX source, stage by stage.

    Args
    ----
    bundle : BuildBundle
        From :func:`jaxility.build_for_target` on a host target.
    source : callable
        The JAX dynamics ``f(x, u) -> x_dot`` the build was lowered from.
    dynamics : CasadiFunction
        The translation of ``source`` the build used.
    source_model : str
        The source model's handle, recorded as given.
    n_steps, dt_s : int, float
        The OCP horizon in steps and the step (``time_horizon_s / horizon_steps``).
    quantities : QuantityMap
        Maps trajectories to tolerance-table quantities (:func:`index_quantities`).
    solve : bool
        Solve the OCP from a reset (cold) start (default); pass ``False``
        when the caller already solved it (e.g. after setting a reference
        trajectory), and the solve goes on from the caller's iterate.
        Either way it is iterated until its residuals are within the
        solver's own tolerances (``report.solve``).
    max_iterations : int | None
        The SQP iterations allowed; default the solver's
        ``nlp_solver_max_iter``.

    Raises
    ------
    EquivalenceError
        When acados fails (NaN, a failed QP). A divergence beyond tolerance
        is not raised: it is ``overall_passed = False``; nor is a solve
        that does not converge, whose host stage is then not judged.
    """
    import jax.numpy as jnp

    solved = _converge(bundle.solver, cold=solve, max_iterations=max_iterations)
    c_states, controls = _solver_trajectory(bundle.solver, n_steps)
    x0 = c_states[0]

    def f_jax(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(source(jnp.asarray(x), jnp.asarray(u)), dtype=np.float64)

    def f_casadi(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(dynamics.fn(x, u), dtype=np.float64).reshape(-1)

    jax_states = _erk4(f_jax, x0, controls, dt_s)
    casadi_states = _erk4(f_casadi, x0, controls, dt_s)
    source_q = quantities(jax_states, controls)

    target = bundle.target
    stages = [
        StageResult(
            stage=STAGE_JAX_CASADI,
            candidate="CasADi function, ERK4 over the compared controls",
            passed=False,
            equivalence=compare(
                source_q,
                quantities(casadi_states, controls),
                target_family=JAX_CASADI_FAMILY,
                dtype="float64",
            ),
        ),
        StageResult(
            stage=STAGE_ACADOS_C_HOST,
            candidate="acados C compiled for the build host, solved trajectory",
            passed=False,
            equivalence=compare(
                source_q,
                quantities(c_states, controls),
                target_family=target.family,
                dtype=dtype,
            ),
        ),
    ]
    stages = [
        s.model_copy(update={"passed": s.equivalence.overall_passed}) for s in stages
    ]
    not_covered = list(STAGES_NOT_COVERED)
    if not solved.converged:
        # An unconverged iterate is not the controls' trajectory: comparing
        # it would report the solver as a translation error.
        stages = [s for s in stages if s.stage != STAGE_ACADOS_C_HOST]
        not_covered.insert(0, STAGE_ACADOS_C_HOST)
    manifest = bundle.manifest
    return TranslationValidationReport(
        source_model=source_model,
        source_attestation_handle=manifest.source_attestation_handle,
        manifest_content_hash=manifest.content_hash(),
        artifact_content_hash=manifest.artifact_content_hash,
        target_name=target.name,
        target_family=target.family,
        target_profile_hash=target.hash,
        dtype=dtype,
        toolchain_versions=dict(manifest.toolchain_versions),
        stages_covered=[s.stage for s in stages],
        stages_not_covered=not_covered,
        inputs=ComparedInputs(
            initial_state=[float(v) for v in x0],
            controls=[[float(v) for v in row] for row in controls],
            n_steps=n_steps,
            dt_s=float(dt_s),
        ),
        solve=solved,
        stages=stages,
        overall_passed=solved.converged and all(s.passed for s in stages),
    )
