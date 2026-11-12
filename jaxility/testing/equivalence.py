# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Numerical equivalence check between source simulation and generated artifact.

This module implements the *protocol* — the types and the comparison
function. The *policy* — how tight a divergence is acceptable per
``(target_family, dtype, quantity)`` — lives in
:mod:`jaxility.testing.tolerances` and is documented in
``test/EQUIVALENCE.md``. The two are deliberately separate so a future
tolerance loosening (or tightening) is a single-file change reviewable
against the documented contract.

Invariant 1 (CONTEXT.md) says every generated artifact must pass an
equivalence check against the source simulation before the build is
considered successful. This module is the surface that check is
written against. Tests use mock targets exclusively; real
host / HIL targets land later (T-027 / T-033).

See ``test/EQUIVALENCE.md`` for the tolerance contract, PATTERNS §7.2
for the property-test discipline, and PATTERNS §7.4 for the rule that
tolerances come from the documented table (no magic numbers).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..errors import EquivalenceError
from .tolerances import Tolerance, lookup_tolerance

EQUIVALENCE_SCHEMA_V0 = 0
"""Schema version of the ``EquivalenceReport`` payload."""

QuantityArray = np.ndarray
"""A per-quantity trajectory: shape ``(n_steps, ...)``, dtype-flexible.

The first axis is time; trailing axes are per-step shape (a scalar
quantity is ``(n_steps,)``; a 3-vector is ``(n_steps, 3)``). Both the
source and the candidate must agree on shape; ``compare`` raises if
they do not.
"""

Trajectory = dict[str, QuantityArray]
"""A trajectory is a mapping from quantity name to its per-step array.

Quantity names are free-form strings (``"joint_position"``,
``"speed"``, ...). Each needs a tolerance: stated by the caller
(``compare(..., tolerances=...)``) or a row of the tolerance table for the
chosen ``(target_family, dtype)``; otherwise :func:`compare` raises a
:class:`KeyError` (PATTERNS §7.4 — no silent default).
"""


class QuantityDivergence(BaseModel):
    """The divergence between source and candidate for a single quantity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=EQUIVALENCE_SCHEMA_V0, ge=0)
    """Schema version (PATTERNS §3.4); currently v0."""

    quantity: str
    """Quantity name as it appears in the source and candidate trajectories."""

    max_abs_error: float
    """Maximum absolute error across all time steps."""

    max_rel_error: float
    """Maximum relative error (``|a - b| / max(|a|, |b|, eps)``) across steps."""

    first_violation_step: int | None
    """First time step at which the divergence exceeds the tolerance.

    ``None`` when no step violates the bound (``passed`` is then ``True``).
    """

    passed: bool
    """``True`` iff both abs and rel divergence are within the tolerance."""

    tolerance: Tolerance
    """The tolerance row used (``(target_family, dtype, quantity)`` lookup result)."""

    suggestion: str | None
    """Structured hint when ``passed`` is ``False``; ``None`` when ``passed``."""


class EquivalenceReport(BaseModel):
    """Per-trajectory equivalence verdict.

    A report is *passed* iff every quantity in ``per_quantity`` passed.
    Per-quantity failures carry a structured suggestion (PATTERNS §6.3).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=EQUIVALENCE_SCHEMA_V0, ge=0)
    """Schema version (PATTERNS §3.4); currently v0."""

    overall_passed: bool
    target_family: str
    dtype: str
    per_quantity: list[QuantityDivergence]

    def assert_passed(self) -> None:
        """Raise :class:`EquivalenceError` when the report failed.

        Routes through the PATTERNS §6.1 hierarchy. Library code
        catches :class:`JaxilityError` for the uniform-handling path
        and :class:`EquivalenceError` for the codegen-divergence path.
        """
        if self.overall_passed:
            return
        failures = [qd for qd in self.per_quantity if not qd.passed]
        total = len(self.per_quantity)
        lines = [f"Equivalence failed for {len(failures)} of {total} quantities:"]
        for qd in failures:
            lines.append(
                f"  - {qd.quantity}: abs={qd.max_abs_error:.3e} "
                f"(tol {qd.tolerance.abs_tol:.3e}), "
                f"rel={qd.max_rel_error:.3e} "
                f"(tol {qd.tolerance.rel_tol:.3e}), "
                f"first violation at step {qd.first_violation_step}; "
                f"{qd.suggestion or 'no suggestion'}"
            )
        raise EquivalenceError("\n".join(lines))


def _suggest(
    quantity: str,
    per_step_abs: np.ndarray,
    violation_mask: np.ndarray,
    tolerance: Tolerance,
) -> str | None:
    """Describe a failed quantity by what the comparison measured, and only that.

    Names the first violating step and its error against the bound, the
    largest error and its step, how many steps violate, and whether the error
    grows, shrinks or holds after the first violation. It does not guess a
    cause from the quantity's name.
    """
    if not violation_mask.any():
        return None
    first = int(np.argmax(violation_mask))
    peak = int(np.argmax(per_step_abs))
    count = int(violation_mask.sum())
    after = per_step_abs[first:]
    if after.size >= 3:
        third = max(1, after.size // 3)
        early = float(np.mean(after[:third]))
        late = float(np.mean(after[-third:]))
        if late >= 2.0 * early:
            trend = "grows"
        elif late <= 0.5 * early:
            trend = "shrinks"
        else:
            trend = "holds about steady"
        shape = f"After step {first} the error {trend} (mean {early:.3e} over the "
        shape += f"first third, {late:.3e} over the last)."
    else:
        shape = f"Only {after.size} step(s) follow the first violation."
    return (
        f"{quantity!r} first exceeds its bound at step {first} (|error| "
        f"{float(per_step_abs[first]):.3e} against abs_tol "
        f"{tolerance.abs_tol:.3e}); the largest |error| is "
        f"{float(per_step_abs[peak]):.3e} at step {peak}; {count} of "
        f"{per_step_abs.size} steps exceed the bound. {shape}"
    )


def _compute_divergence(
    quantity: str,
    source: QuantityArray,
    candidate: QuantityArray,
    tolerance: Tolerance,
) -> QuantityDivergence:
    """Per-quantity divergence + suggestion. Pure; no I/O."""
    if source.shape != candidate.shape:
        raise EquivalenceError(
            f"Trajectory shape mismatch for quantity {quantity!r}: "
            f"source {source.shape} vs. candidate {candidate.shape}."
        )

    diff = source.astype(np.float64) - candidate.astype(np.float64)
    abs_err = np.abs(diff)
    # Per-step max across trailing axes (per-step scalar magnitude).
    per_step_abs = (
        abs_err.reshape(abs_err.shape[0], -1).max(axis=1)
        if abs_err.ndim > 1
        else abs_err
    )
    max_abs = float(per_step_abs.max(initial=0.0))

    eps = np.finfo(np.float64).tiny
    denom = np.maximum(
        np.maximum(
            np.abs(source.astype(np.float64)), np.abs(candidate.astype(np.float64))
        ),
        eps,
    )
    rel_err = abs_err / denom
    per_step_rel = (
        rel_err.reshape(rel_err.shape[0], -1).max(axis=1)
        if rel_err.ndim > 1
        else rel_err
    )
    max_rel = float(per_step_rel.max(initial=0.0))

    # A per-step violation is one where BOTH abs and rel exceed their tolerances.
    # Pure rel-overshoot at very small magnitudes is noise; pure abs-overshoot
    # at very large magnitudes is a calibration issue we still want to catch.
    violation_mask = (per_step_abs > tolerance.abs_tol) & (
        per_step_rel > tolerance.rel_tol
    )
    if violation_mask.any():
        first_violation = int(np.argmax(violation_mask))
        passed = False
    else:
        first_violation = None
        passed = True

    suggestion = (
        _suggest(quantity, per_step_abs, violation_mask, tolerance)
        if not passed
        else None
    )

    return QuantityDivergence(
        quantity=quantity,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        first_violation_step=first_violation,
        passed=passed,
        tolerance=tolerance,
        suggestion=suggestion,
    )


def compare(
    source: Trajectory,
    candidate: Trajectory,
    *,
    target_family: str,
    dtype: Literal["float32", "float64"],
    tolerances: Mapping[str, Tolerance | tuple[float, float]] | None = None,
) -> EquivalenceReport:
    """Compare a source trajectory against a candidate trajectory.

    Looks up the tolerance row for each
    ``(target_family, dtype, quantity)`` in the tolerance table
    (PATTERNS §7.4), computes per-quantity divergence, and assembles a
    report. The report's :attr:`~EquivalenceReport.overall_passed` is
    the conjunction of per-quantity passes.

    Args
    ----
    source : Trajectory
        The reference trajectory, typically the JAX source simulation.
    candidate : Trajectory
        The trajectory produced by the candidate (mock-lowered or, in
        later phases, a real cross-compiled artifact run on host or HIL).
    target_family : str
        Target family identifier (``"mock-cortex-a"``, ``"cortex-a76"``,
        ``"cortex-m7"``, ...). Used as the first key of the tolerance
        lookup.
    dtype : Literal["float32", "float64"]
        Precision the candidate was evaluated at. The source is always
        evaluated at the highest available precision; ``dtype`` here
        names the *candidate's* precision.
    tolerances : Mapping[str, Tolerance | tuple[float, float]] | None
        Bounds stated by the caller, per signal: a :class:`Tolerance` or an
        ``(abs_tol, rel_tol)`` pair. A signal named here is compared under
        that bound instead of the table's row, so a controller's own
        signals (``"speed"``, ``"voltage"``) need no library edit.

    Returns
    -------
    EquivalenceReport
        A structured verdict. Pass / fail is exposed as
        ``report.overall_passed``; per-quantity diagnostics are in
        ``report.per_quantity``.

    Raises
    ------
    KeyError
        Propagated from :func:`jaxility.testing.tolerances.lookup_tolerance`
        when a quantity has no stated tolerance and the table has no row
        for ``(target_family, dtype, quantity)``. There is no silent
        default; the message says how to state one (PATTERNS §7.4).
    EquivalenceError
        If a quantity is in ``source`` but not in ``candidate`` (or
        vice versa), or if their shapes disagree. (Audit N-4 fix: the
        previous docstring claimed ``ValueError`` here; the actual
        raise has always been :class:`~jaxility.errors.EquivalenceError`,
        the PATTERNS §6.1 subclass of :class:`JaxilityError` that
        carries the structured diagnostic.)
    """
    missing_in_candidate = set(source) - set(candidate)
    if missing_in_candidate:
        raise EquivalenceError(
            f"candidate trajectory is missing quantities present in source: "
            f"{sorted(missing_in_candidate)}"
        )
    missing_in_source = set(candidate) - set(source)
    if missing_in_source:
        raise EquivalenceError(
            f"candidate trajectory has quantities not present in source: "
            f"{sorted(missing_in_source)}"
        )

    stated: dict[str, Tolerance] = {}
    for name, value in (tolerances or {}).items():
        if isinstance(value, Tolerance):
            stated[name] = value
        else:
            abs_tol, rel_tol = value
            stated[name] = Tolerance(abs_tol=float(abs_tol), rel_tol=float(rel_tol))
    unknown = set(stated) - set(source)
    if unknown:
        raise EquivalenceError(
            f"tolerances given for signals the trajectories do not carry: "
            f"{sorted(unknown)}"
        )

    per_quantity: list[QuantityDivergence] = []
    for quantity in sorted(source):
        tolerance = stated.get(quantity) or lookup_tolerance(
            target_family, dtype, quantity
        )
        per_quantity.append(
            _compute_divergence(
                quantity, source[quantity], candidate[quantity], tolerance
            )
        )

    overall_passed = all(qd.passed for qd in per_quantity)
    return EquivalenceReport(
        overall_passed=overall_passed,
        target_family=target_family,
        dtype=dtype,
        per_quantity=per_quantity,
    )
