# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Translation-validation report: a generated controller against its source model.

:func:`validate_translation` takes a host build (:class:`~jaxility.BuildBundle`)
and the JAX dynamics it was lowered from, and checks each lowering stage it
can observe on the build host against the source:

* ``jax_to_casadi`` — the CasADi function :func:`~jaxility.lowering.translate`
  produced against the JAX source: one ERK4 step of each from every state of
  the solved trajectories under its control. Tolerances: ``jax-casadi`` ×
  ``float64``.
* ``casadi_to_acados_c_host`` — the acados-generated C, compiled for the
  build host and loaded as the build's shared library: each step of its
  solved trajectory against one step of the JAX source from the same state
  under the same control, integrated as acados integrates (its ERK's
  sub-steps). Tolerances: ``acados-c-host`` × ``dtype``, set from what the
  compiled C achieves, plus the solve's own equality residual (how far the
  solved states may sit from the trajectory their controls give).
* ``c_cross_compile_target`` — for a Cortex-A build, when a toolchain image
  is named (``JAXILITY_TOOLCHAIN_IMAGE``) and the dependency build's headers
  are given (``cross_deps``): the C cross-compiled for the target (the
  build's own shared object), solved over the same sweep in that image's
  container (:mod:`jaxility.testing.cross_sweep`) and compared as the host
  stage compares. Tolerances: the target family's rows (``cortex-a76`` ×
  ``dtype`` for the Pi 5) plus the container's solves' equality residual.
  The stage carries its own solves and says where it ran: the container on
  the build host, not the target.

Both stages run over a sweep of initial states (by default the spec's, then
one either side of it along each state): each start is solved to
convergence, the others warm from the spec's solve, and compared. The solver
is left as the spec's start's converged solve.

The solve is iterated until it has converged: an ``SQP_RTI`` solver does
one SQP iteration per call, and from a cold start (a zero guess) on a
nonlinear plant that iterate's states are not yet its controls'
trajectory, so comparing it would judge the solver, not the translation.
The report's :class:`SolveRecord` states the iterations and the residuals
against the solver's own tolerances. A solve that does not converge
within its iteration budget leaves the host stage unjudged: the report
lists it under ``stages_not_covered``, with the residuals, and does not
pass.

Execution on the target is *not* covered here, nor is the cross-compiled C
without an image to run it in; the report lists them under
``stages_not_covered``, with why (on-target parity is :mod:`jaxility.hil`).
The report carries what it was run on (initial state, control sequence,
step, integrator), the per-quantity max errors against the tolerance rows
used, the toolchain versions, and the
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
from .tolerances import Tolerance, lookup_tolerance

if TYPE_CHECKING:
    from pathlib import Path

    from ..builder import BuildBundle
    from ..builder_deps import CrossBuiltDeps
    from ..lowering import CasadiFunction

TRANSLATION_REPORT_KIND: Literal["jaxility.translation_validation"] = (
    "jaxility.translation_validation"
)
TRANSLATION_SCHEMA_V0 = 0
TRANSLATION_SCHEMA_V1 = 1
"""v1: the sweep of initial states and each stage's reason when not covered."""
TRANSLATION_SCHEMA_V2 = 2
"""v2: a stage run elsewhere (the cross-compiled C, in the toolchain image's
container) says where (``StageResult.where``) and carries its own solves
(``StageResult.sweep``). A report without such a stage stays v1."""

STAGE_JAX_CASADI = "jax_to_casadi"
STAGE_ACADOS_C_HOST = "casadi_to_acados_c_host"
STAGE_C_CROSS = "c_cross_compile_target"
STAGES_NOT_COVERED = ("c_cross_compile_target", "on_target_execution")
"""Stages a host translation validation does not observe."""
NOT_COVERED_WHY = {
    "c_cross_compile_target": (
        "the C cross-compiled for an Arm target is not run on the build host"
    ),
    "on_target_execution": (
        "execution on the target is the HIL harness's (jaxility.hil)"
    ),
}

JAX_CASADI_FAMILY = "jax-casadi"
"""Tolerance family of the ``jax_to_casadi`` stage (``test/EQUIVALENCE.md``)."""
ACADOS_C_HOST_FAMILY = "acados-c-host"
"""Tolerance family of the ``casadi_to_acados_c_host`` stage
(``test/EQUIVALENCE.md``)."""
SWEEP_STEP = 0.1
"""The default sweep's step along each state: ``0.1 * max(1, |x0_i|)``."""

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


class SweptStart(BaseModel):
    """One initial state of the sweep, solved and compared."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_state: list[float]
    controls: list[list[float]]
    """Its solved controls (empty when the solve failed)."""
    solve: SolveRecord | None
    """``None`` when acados failed on it (``failed`` says how)."""
    judged: bool
    """Its solve converged, so the compiled stage compared it."""
    failed: str | None = None


class StageResult(BaseModel):
    """One lowering stage compared against the source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    candidate: str
    """What was evaluated as the candidate, in words."""
    passed: bool
    equivalence: EquivalenceReport
    where: str | None = None
    """Where the candidate ran, when not here: the toolchain image's
    container on the build host, not the target (v2)."""
    sweep: list[SweptStart] | None = None
    """The candidate's own solves of the sweep, when it solved them
    elsewhere (v2): a start not judged fails the stage."""


class TranslationValidationReport(BaseModel):
    """A generated controller checked against its source model, stage by stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["jaxility.translation_validation"] = TRANSLATION_REPORT_KIND
    schema_version: int = Field(default=TRANSLATION_SCHEMA_V1, ge=0)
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
    not_covered_why: dict[str, str] = Field(default_factory=dict)
    """Why each stage not covered was not."""
    inputs: ComparedInputs
    """The spec's own start."""
    solve: SolveRecord
    """The spec's own start's solve."""
    sweep: list[SweptStart]
    """Every start compared, the spec's first."""
    stages: list[StageResult]
    overall_passed: bool
    """Every covered stage passed, every start of the sweep judged."""

    def content_hash(self) -> bytes:
        """BLAKE3 over the canonical bytes of the report (a stage's v2 fields
        only when set, so a v1 report keeps its hash)."""
        data = self.model_dump(mode="python")
        for stage in data["stages"]:
            for key in _V2_STAGE_FIELDS:
                if stage.get(key) is None:
                    stage.pop(key, None)
        return blake3.blake3(canonical_dumps(data)).digest()

    def assert_passed(self) -> None:
        """Raise :class:`EquivalenceError` naming every failed stage, or the
        solve that did not converge."""
        if not self.solve.converged:
            raise EquivalenceError(
                f"stage {STAGE_ACADOS_C_HOST} not judged: {_not_converged(self.solve)}"
            )
        for start in self.sweep:
            if not start.judged:
                why = start.failed or _not_converged(start.solve)  # type: ignore[arg-type]
                raise EquivalenceError(
                    f"stage {STAGE_ACADOS_C_HOST} not judged from "
                    f"{start.initial_state}: {why}"
                )
        for stage in self.stages:
            for start in stage.sweep or []:
                if not start.judged:
                    why = start.failed or _not_converged(start.solve)  # type: ignore[arg-type]
                    raise EquivalenceError(
                        f"stage {stage.stage} not judged from "
                        f"{start.initial_state}: {why}"
                    )
            if not stage.passed:
                try:
                    stage.equivalence.assert_passed()
                except EquivalenceError as exc:
                    raise EquivalenceError(f"stage {stage.stage}: {exc}") from exc


_V2_STAGE_FIELDS = ("where", "sweep")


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


def _rk4_step(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x: np.ndarray,
    u: np.ndarray,
    dt: float,
    substeps: int = 1,
) -> np.ndarray:
    h = dt / substeps
    for _ in range(substeps):
        k1 = f(x, u)
        k2 = f(x + 0.5 * h * k1, u)
        k3 = f(x + 0.5 * h * k2, u)
        k4 = f(x + h * k3, u)
        x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def _erk4(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    x0: np.ndarray,
    controls: np.ndarray,
    dt: float,
) -> np.ndarray:
    states = np.zeros((controls.shape[0] + 1, x0.shape[0]), dtype=np.float64)
    states[0] = x0
    for k, u in enumerate(controls):
        states[k + 1] = _rk4_step(f, states[k], u, dt)
    return states


def _acados_integrator(solver: Any) -> tuple[int | None, str]:
    """acados' ERK sub-steps per shooting interval, or ``None`` and why the
    compiled stage has no reference integrator to mirror."""
    opts = solver.ocp.solver_options
    kind = str(opts.integrator_type)
    stages = np.unique(np.atleast_1d(np.asarray(opts.sim_method_num_stages)))
    steps = np.unique(np.atleast_1d(np.asarray(opts.sim_method_num_steps)))
    if kind != "ERK" or stages.tolist() != [4] or steps.size != 1:
        return None, (
            f"the compiled integrator is {kind} with {stages.tolist()} stages and "
            f"{steps.tolist()} steps: only a 4-stage ERK with one sub-step count is "
            "mirrored by the reference"
        )
    return int(steps[0]), f"ERK, 4 stages, {int(steps[0])} sub-step(s) per interval"


def _one_step(
    f: Callable[[np.ndarray, np.ndarray], np.ndarray],
    states: np.ndarray,
    controls: np.ndarray,
    dt: float,
    substeps: int,
) -> np.ndarray:
    """The first state, then one step of ``f`` from each state under its
    control: the rows line up with ``states``."""
    return np.vstack(
        [states[:1]]
        + [
            _rk4_step(f, states[k], controls[k], dt, substeps)[None]
            for k in range(len(controls))
        ]
    )


def default_sweep(x0: Sequence[float]) -> list[list[float]]:
    """The spec's start, then one either side of it along each state, by
    :data:`SWEEP_STEP` ``* max(1, |x0_i|)``."""
    base = [float(v) for v in x0]
    starts = [base]
    for i, v in enumerate(base):
        step = SWEEP_STEP * max(1.0, abs(v))
        for sign in (1.0, -1.0):
            moved = list(base)
            moved[i] = v + sign * step
            starts.append(moved)
    return starts


def _stack(trajectories: Sequence[Trajectory]) -> Trajectory:
    return {
        key: np.concatenate([np.asarray(t[key]) for t in trajectories], axis=0)
        for key in trajectories[0]
    }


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
    source: Callable[[Any, Any], Any] | None,
    dynamics: CasadiFunction,
    *,
    source_model: str,
    n_steps: int,
    dt_s: float,
    quantities: QuantityMap,
    dtype: Literal["float32", "float64"] = "float64",
    solve: bool = True,
    max_iterations: int | None = None,
    initial_states: Sequence[Sequence[float]] | None = None,
    cross_deps: CrossBuiltDeps | Path | None = None,
) -> TranslationValidationReport:
    """Check a host build against its JAX source, stage by stage.

    Args
    ----
    bundle : BuildBundle
        From :func:`jaxility.build_for_target`, or a cross build (its
        host-side solver runs the same generated C compiled for the host).
    source : callable | None
        The JAX dynamics ``f(x, u) -> x_dot`` the build was lowered from;
        ``None`` for dynamics generated as CasADi (no JAX source): the
        ``jax_to_casadi`` stage is then not covered and the compiled stage is
        judged against ``dynamics`` itself.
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
        trajectory), and the spec's start goes on from the caller's iterate.
        Either way it is iterated until its residuals are within the
        solver's own tolerances (``report.solve``).
    max_iterations : int | None
        The SQP iterations allowed; default the solver's
        ``nlp_solver_max_iter``.
    initial_states : sequence of states | None
        The sweep, its first the spec's start; default :func:`default_sweep`
        of the spec's initial state. The other starts are solved warm, from
        the spec's converged solve.
    cross_deps : CrossBuiltDeps | Path | None
        For a Cortex-A build: the dependency build it linked (or its install
        prefix), whose headers the program that solves the sweep in the
        toolchain image reads. With it and an image named
        (``JAXILITY_TOOLCHAIN_IMAGE``), the ``c_cross_compile_target`` stage
        runs the cross-compiled C in that image's container; without either,
        the stage is not covered, with why.

    Raises
    ------
    EquivalenceError
        When acados fails (NaN, a failed QP) at the spec's own start. A
        divergence beyond tolerance is not raised: it is ``overall_passed =
        False``; nor is a solve that does not converge, whose start is then
        not judged by the compiled stage.
    """
    import jax.numpy as jnp

    solver = bundle.solver
    spec_x0 = _spec_start(solver)
    sweep = initial_states or default_sweep(spec_x0.tolist())
    starts = [list(map(float, s)) for s in sweep]

    def f_casadi(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return np.asarray(dynamics.fn(x, u), dtype=np.float64).reshape(-1)

    def f_jax(x: np.ndarray, u: np.ndarray) -> np.ndarray:
        assert source is not None
        return np.asarray(source(jnp.asarray(x), jnp.asarray(u)), dtype=np.float64)

    f_source = f_jax if source is not None else f_casadi

    substeps, integrator = _acados_integrator(solver)
    swept: list[SweptStart] = []
    solved_runs: list[tuple[np.ndarray, np.ndarray]] = []
    first_solve: SolveRecord | None = None
    spec_iterate: dict[str, list[np.ndarray]] | None = None
    try:
        for i, start in enumerate(starts):
            x0 = np.asarray(start, dtype=np.float64)
            if spec_iterate is not None:
                # Each other start goes on from the spec's converged solve: a
                # cold start (a zero guess) can be far from it on a nonlinear
                # plant, and a full-step SQP from there judges the solver.
                _set_iterate(solver, spec_iterate)
            _pin_start(solver, x0)
            try:
                record = _converge(
                    solver, cold=solve and i == 0, max_iterations=max_iterations
                )
            except EquivalenceError as exc:
                if i == 0:
                    raise
                swept.append(
                    SweptStart(
                        initial_state=start,
                        controls=[],
                        solve=None,
                        judged=False,
                        failed=str(exc),
                    )
                )
                continue
            c_states, controls = _solver_trajectory(solver, n_steps)
            first_solve = first_solve or record
            swept.append(
                SweptStart(
                    initial_state=start,
                    controls=[[float(v) for v in row] for row in controls],
                    solve=record,
                    judged=record.converged and substeps is not None,
                )
            )
            solved_runs.append((c_states, controls))
            if i == 0:
                spec_iterate = _get_iterate(solver, n_steps)
    finally:
        # Left as the caller expects: solved at the spec's own start.
        if spec_iterate is not None:
            _set_iterate(solver, spec_iterate)
        _pin_start(solver, spec_x0)
    assert first_solve is not None

    # The translation: one ERK4 step of the CasADi function against one of the
    # JAX source, from each state of every start's solved trajectory under its
    # control. Step by step, not a rollout: a rollout amplifies the evaluators'
    # rounding through the plant (a six-joint arm's reached 1e-11 over 20
    # steps, one step from the same state differing by 1e-14).
    stages: list[StageResult] = []
    not_covered = list(STAGES_NOT_COVERED)
    why = dict(NOT_COVERED_WHY)
    if source is not None:
        source_rollouts, casadi_rollouts = [], []
        for c_states, controls in solved_runs:
            source_rollouts.append(
                quantities(_one_step(f_jax, c_states, controls, dt_s, 1), controls)
            )
            casadi_rollouts.append(
                quantities(_one_step(f_casadi, c_states, controls, dt_s, 1), controls)
            )
        stages.append(
            StageResult(
                stage=STAGE_JAX_CASADI,
                candidate=(
                    "CasADi function, one ERK4 step from each solved state under "
                    "its control"
                ),
                passed=False,
                equivalence=compare(
                    _stack(source_rollouts),
                    _stack(casadi_rollouts),
                    target_family=JAX_CASADI_FAMILY,
                    dtype="float64",
                ),
            )
        )
    else:
        not_covered.insert(0, STAGE_JAX_CASADI)
        why[STAGE_JAX_CASADI] = (
            "the dynamics were generated as CasADi: there is no JAX source to "
            "translate; the compiled stage is judged against the CasADi function"
        )

    # The compiled C: each step of each judged start's solved trajectory
    # against one step of the source from the same state, integrated as
    # acados integrates.
    solved_starts = [s for s in swept if s.solve is not None]
    judged = [
        run
        for run, start in zip(solved_runs, solved_starts, strict=True)
        if start.judged
    ]
    if judged and substeps is not None:
        residual = max(
            s.solve.residuals.equality for s in swept if s.judged and s.solve
        )
        c_side, source_side = [], []
        for c_states, controls in judged:
            stepped = _one_step(f_source, c_states, controls, dt_s, substeps)
            c_side.append(quantities(c_states, controls))
            source_side.append(quantities(stepped, controls))
        source_q, c_q = _stack(source_side), _stack(c_side)
        rows = {
            q: _with_residual(
                lookup_tolerance(ACADOS_C_HOST_FAMILY, dtype, q), residual
            )
            for q in source_q
        }
        stages.append(
            StageResult(
                stage=STAGE_ACADOS_C_HOST,
                candidate=(
                    f"acados C compiled for the build host{_cross_note(bundle)}: each "
                    "step of its solved trajectory against one step of the source "
                    f"({integrator})"
                ),
                passed=False,
                equivalence=compare(
                    source_q,
                    c_q,
                    target_family=ACADOS_C_HOST_FAMILY,
                    dtype=dtype,
                    tolerances=rows,
                ),
            )
        )
    else:
        # An unconverged iterate is not the controls' trajectory: comparing
        # it would report the solver as a translation error.
        not_covered.insert(0, STAGE_ACADOS_C_HOST)
        why[STAGE_ACADOS_C_HOST] = (
            integrator
            if substeps is None
            else f"no start's solve converged: {_not_converged(first_solve)}"
        )
    cross, cross_why = _cross_stage(
        bundle,
        cross_deps,
        starts,
        f_source,
        n_steps=n_steps,
        dt_s=dt_s,
        substeps=substeps,
        integrator=integrator,
        quantities=quantities,
        dtype=dtype,
        max_iterations=max_iterations,
    )
    if cross is not None:
        stages.append(cross)
        not_covered.remove(STAGE_C_CROSS)
        del why[STAGE_C_CROSS]
    elif cross_why is not None:
        why[STAGE_C_CROSS] = cross_why
    stages = [
        s.model_copy(
            update={
                "passed": s.equivalence.overall_passed
                and all(t.judged for t in s.sweep or [])
            }
        )
        for s in stages
    ]
    spec_run = solved_runs[0]
    manifest = bundle.manifest
    target = bundle.target
    return TranslationValidationReport(
        schema_version=(
            TRANSLATION_SCHEMA_V2 if cross is not None else TRANSLATION_SCHEMA_V1
        ),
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
        not_covered_why=why,
        inputs=ComparedInputs(
            initial_state=[float(v) for v in spec_run[0][0]],
            controls=[[float(v) for v in row] for row in spec_run[1]],
            n_steps=n_steps,
            dt_s=float(dt_s),
        ),
        solve=first_solve,
        sweep=swept,
        stages=stages,
        overall_passed=(
            STAGE_ACADOS_C_HOST not in not_covered
            and all(start.judged for start in swept)
            and all(s.passed for s in stages)
        ),
    )


def _cross_stage(
    bundle: BuildBundle,
    deps: CrossBuiltDeps | Path | None,
    starts: Sequence[Sequence[float]],
    f_source: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    n_steps: int,
    dt_s: float,
    substeps: int | None,
    integrator: str,
    quantities: QuantityMap,
    dtype: Literal["float32", "float64"],
    max_iterations: int | None,
) -> tuple[StageResult | None, str | None]:
    """The C cross-compiled for a Cortex-A target, solved over the sweep in
    the toolchain image's container and compared step by step with the
    source; or ``None`` and why it was not (``None`` for a host build, whose
    reason is :data:`NOT_COVERED_WHY`'s)."""
    import os

    from ..errors import JaxilityError
    from ..targets import is_host
    from ..toolchain_image import ENV, image_platform
    from .cross_sweep import solve_sweep_in_image

    if is_host(bundle.target):
        return None, None
    target = bundle.target
    image = os.environ.get(ENV) or None
    if image is None:
        return None, (
            f"no toolchain image is named ({ENV}): the C cross-compiled for "
            f"{target.name} runs on the target or in that image's container"
        )
    if deps is None:
        return None, (
            "the dependency build the cross build linked was not given "
            "(cross_deps): the program that solves the sweep in the image needs "
            "its headers"
        )
    if substeps is None:
        return None, integrator
    try:
        solves = solve_sweep_in_image(
            bundle,
            deps=deps,
            image=image,
            starts=starts,
            n_steps=n_steps,
            max_iterations=max_iterations,
        )
        where = (
            f"the {image} image's {image_platform(image)} container on this "
            f"build host, not a {target.family}"
        )
    except JaxilityError as exc:
        return None, (
            f"the C cross-compiled for {target.name} did not run in {image}: "
            f"{' '.join(str(exc).split())[:600]}"
        )
    opts = bundle.solver.ocp.solver_options
    tol = SolveResiduals(
        stationarity=opts.nlp_solver_tol_stat,
        equality=opts.nlp_solver_tol_eq,
        inequality=opts.nlp_solver_tol_ineq,
        complementarity=opts.nlp_solver_tol_comp,
    )
    budget = int(opts.nlp_solver_max_iter if max_iterations is None else max_iterations)
    swept: list[SweptStart] = []
    judged: list[tuple[np.ndarray, np.ndarray]] = []
    for i, solved in enumerate(solves):
        if solved.failed is not None or solved.residuals is None:
            swept.append(
                SweptStart(
                    initial_state=solved.initial_state,
                    controls=[],
                    solve=None,
                    judged=False,
                    failed=f"in the container: {solved.failed}",
                )
            )
            continue
        res = _residuals(solved.residuals)
        record = SolveRecord(
            nlp_solver_type=opts.nlp_solver_type,
            start="cold" if i == 0 else "caller",
            iterations=solved.iterations,
            max_iterations=budget,
            residuals=res,
            tolerances=tol,
            converged=all(getattr(res, k) <= getattr(tol, k) for k in _RESIDUALS),
        )
        assert solved.states is not None and solved.controls is not None
        swept.append(
            SweptStart(
                initial_state=solved.initial_state,
                controls=[[float(v) for v in row] for row in solved.controls],
                solve=record,
                judged=record.converged,
            )
        )
        if record.converged:
            judged.append((solved.states, solved.controls))
    if not judged:
        said = [s.failed or _not_converged(s.solve) for s in swept if s.solve]
        said += [s.failed for s in swept if s.solve is None and s.failed]
        return None, f"no start's solve converged in {image}'s container: " + (
            "; ".join(said)
        )
    residual = max(s.solve.residuals.equality for s in swept if s.judged and s.solve)
    c_side, source_side = [], []
    for states, controls in judged:
        stepped = _one_step(f_source, states, controls, dt_s, substeps)
        c_side.append(quantities(states, controls))
        source_side.append(quantities(stepped, controls))
    source_q, c_q = _stack(source_side), _stack(c_side)
    rows = {
        q: _with_residual(lookup_tolerance(target.family, dtype, q), residual)
        for q in source_q
    }
    return (
        StageResult(
            stage=STAGE_C_CROSS,
            candidate=(
                f"acados C cross-compiled for {target.name} (the build's own shared "
                f"object), run in {where}: each step of its solved trajectory "
                f"against one step of the source ({integrator})"
            ),
            passed=False,
            equivalence=compare(
                source_q,
                c_q,
                target_family=target.family,
                dtype=dtype,
                tolerances=rows,
            ),
            where=where,
            sweep=swept,
        ),
        None,
    )


def _cross_note(bundle: BuildBundle) -> str:
    """For a cross build: whose generated C the host-side solver compiled."""
    from ..targets import is_host

    if is_host(bundle.target):
        return ""
    return (
        f" (the same generated sources this build cross-compiled for "
        f"{bundle.target.name}, compiled for the host)"
    )


def _spec_start(solver: Any) -> np.ndarray:
    """The initial state the spec pinned (``constraints.x0``)."""
    return np.asarray(solver.ocp.constraints.lbx_0, dtype=np.float64)


_ITERATE = ("x", "u", "pi", "lam")


def _get_iterate(solver: Any, n: int) -> dict[str, list[np.ndarray]]:
    """The solver's primal-dual iterate, stage by stage."""
    return {
        "x": [np.array(solver.get(k, "x")) for k in range(n + 1)],
        "u": [np.array(solver.get(k, "u")) for k in range(n)],
        "pi": [np.array(solver.get(k, "pi")) for k in range(n)],
        "lam": [np.array(solver.get(k, "lam")) for k in range(n + 1)],
    }


def _set_iterate(solver: Any, iterate: dict[str, list[np.ndarray]]) -> None:
    for field in _ITERATE:
        for k, value in enumerate(iterate[field]):
            solver.set(k, field, value)


def _pin_start(solver: Any, x0: np.ndarray) -> None:
    solver.constraints_set(0, "lbx", x0)
    solver.constraints_set(0, "ubx", x0)


def _with_residual(row: Tolerance, residual: float) -> Tolerance:
    return row.model_copy(
        update={
            "abs_tol": row.abs_tol + residual,
            "rationale": (
                f"{row.rationale} Plus the solve's equality residual {residual:.3g}."
            ),
        }
    )
