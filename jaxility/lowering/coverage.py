# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Coverage declaration for the JAX → acados / NPU lowering pipeline.

Invariant 7 (CONTEXT.md) — *no code generation without coverage.* Every
JAX operation emitted into generated code is declared here. Adding new
op support is a documented PR touching the coverage table; the
lowering implementation cannot silently support a new op.

The table is keyed by ``(op_name, dtype, target_family)``:

* ``op_name`` — canonical JAX op identifier
  (``"add"``, ``"jnp.sin"``, ``"matmul"``, ...). For ``jnp.*`` operations
  the table key keeps the ``jnp.`` prefix; for primitive operators the
  table key is the short name (``"add"``, ``"sub"``, ``"mul"``,
  ``"div"``, ``"pow"``).
* ``dtype`` — ``"float32"`` or ``"float64"`` (PATTERNS §7.4 mirrors the
  equivalence-table dtype).
* ``target_family`` — the same family identifier the tolerance table
  uses (``"mock-cortex-a"``, ``"mock-cortex-m"``, ...).

A miss is *not* silent — :func:`assert_supported` raises a structured
:class:`CoverageError` with a documented suggestion. PATTERNS: loud,
not silent.

Every family of a non-mock target profile (``host-darwin``, ``cortex-a76``,
``cortex-m4``, ...) has a row for each primitive the translator lowers, keyed
by the primitive's name as :attr:`CasadiFunction.primitives_used` records it,
and the refused rows of :data:`REFUSAL_ROWS`. Those rows are generated from
the translator's handlers when it is imported (:func:`lowering_rows`), so
they follow the lowering: a handler is its own declaration, and its row's
hint and known issues are declared here.

The lowering pipeline (T-020+) calls :func:`assert_supported` on every
op it would emit. The schema declares the contract; the coverage gate enforces it.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..errors import CoverageError

COVERAGE_SCHEMA_V0 = 0
"""Schema version of the ``CoverageEntry`` payload."""

NumericalGrade = Literal["bit-exact", "ulp-bounded", "approximate"]
"""Mirrors :data:`jaxility.testing.tolerances.NumericalGrade`."""


class CoverageEntry(BaseModel):
    """A single ``(op, dtype, target_family)`` coverage row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = Field(default=COVERAGE_SCHEMA_V0, ge=0)
    """Schema version (PATTERNS §3.4); currently v0."""

    op_name: str
    """Canonical op identifier, e.g. ``"jnp.sin"``."""

    dtype: Literal["float32", "float64"]
    """Precision the row applies to."""

    target_family: str
    """Target family identifier."""

    supported: bool
    """Whether the lowering pipeline may emit code for this combination."""

    implementation_hint: str
    """How the lowering implements (or would implement) this op."""

    grade: NumericalGrade | None
    """Numerical grade when ``supported``; ``None`` when not supported."""

    known_issues: tuple[str, ...] = Field(
        default=(),
        description=(
            "Documented limitations that travel with the entry — surfaces "
            "in coverage CLI output and in CoverageError suggestions."
        ),
    )

    suggestion: str = Field(
        description=(
            "What the user should do when this combination is requested. "
            "For supported ops, a one-line confirmation. For unsupported "
            "ops, a documented workaround: a smoothing approximation, a "
            "different template, or 'wait for release'."
        ),
    )


# The coverage table itself. The mock targets' rows cover the canonical
# smooth-op subset acados consumes (per SKILL.md), named as the user writes
# them (``jnp.sin``); every family has the deliberate "not supported" rows
# that PATTERNS §6 / SKILL.md call out (``REFUSAL_ROWS``). The real targets'
# rows are generated from the translator's handlers (``lowering_rows``).

_SUPPORTED_OPS_SMOOTH = (
    "add",
    "sub",
    "mul",
    "div",
    "pow",
    "jnp.sin",
    "jnp.cos",
    "jnp.tan",
    "jnp.exp",
    "jnp.log",
    "jnp.sqrt",
    "jnp.tanh",
    "jnp.sinh",
    "jnp.cosh",
    "jnp.arcsin",
    "jnp.arccos",
    "jnp.arctan",
    "jnp.arctan2",
    "jnp.arcsinh",
    "jnp.arccosh",
    "jnp.log1p",
    "jnp.expm1",
    "jnp.square",
    "jax.nn.sigmoid",
    "matmul",
    "slice[static]",
    "dynamic_slice[static]",
)
"""Smooth ops every supported (dtype, target) row covers.

``slice[static]`` covers JAX's static-index slicing (``x[a:b]`` with
compile-time constants) — distinct from a future ``slice[dynamic]``
row that would track dynamic-index indexing. ``jnp.where[static]`` is
added separately below because the surface keys it on the predicate
shape, not the operand shape.
"""

_DTYPE_GRADE: dict[tuple[str, str], NumericalGrade] = {
    ("mock-cortex-a", "float64"): "ulp-bounded",
    ("mock-cortex-a", "float32"): "approximate",
    ("mock-cortex-m", "float32"): "approximate",
}


def _supported_entry(
    op: str,
    target_family: str,
    dtype: str,
    grade: NumericalGrade,
    *,
    hint: str | None = None,
    known_issues: tuple[str, ...] = (),
) -> CoverageEntry:
    return CoverageEntry(
        op_name=op,
        dtype=dtype,  # type: ignore[arg-type]
        target_family=target_family,
        supported=True,
        implementation_hint=hint
        or f"mock pipeline: pass-through to source JAX at {dtype}.",
        grade=grade,
        known_issues=known_issues,
        suggestion=(f"{op} is supported at {dtype} on {target_family}; no action."),
    )


_NON_SMOOTH = (
    "non-smooth: inside an OCP's dynamics, cost or constraints the kink "
    "is a discontinuous gradient to a Newton-type solver."
)

_MORE_THAN_32 = (
    "the terms are combined in order, as XLA's CPU reduction does over one "
    "axis of up to 32 terms (bit-exact with JAX on the build host, measured); "
    "over more terms, or over both axes of a matrix, XLA associates them "
    "otherwise, so the result differs from JAX's by rounding."
)

_SPECIFIC_ROWS: dict[str, tuple[str, tuple[str, ...]]] = {
    # op -> (implementation hint, known issues)
    "max": (
        "CasADi fmax with a NaN guard; jnp.maximum and the lower bound of "
        "jnp.clip trace to it. NaN propagates as in JAX, and the derivative "
        "at a tie is 0.5 to each operand, as in JAX.",
        (
            _NON_SMOOTH,
            "the sign of a zero result from zeros of opposite sign follows the "
            "C library's fmax.",
        ),
    ),
    "min": (
        "CasADi fmin with a NaN guard; jnp.minimum and the upper bound of "
        "jnp.clip trace to it. NaN propagates as in JAX, and the derivative "
        "at a tie is 0.5 to each operand, as in JAX.",
        (
            _NON_SMOOTH,
            "the sign of a zero result from zeros of opposite sign follows the "
            "C library's fmin.",
        ),
    ),
    "jnp.abs": (
        "CasADi fabs; the derivative at 0 is 0, as in JAX.",
        (_NON_SMOOTH,),
    ),
    "jnp.prod": (
        "a product over a static number of terms (jnp.prod over an axis or "
        "all of a rank 0, 1 or 2 value; jaxonomy's Product block) is a chain "
        "of multiplications; an empty product is 1.",
        (_MORE_THAN_32,),
    ),
    "jnp.sum": (
        "a sum over a static number of terms (jnp.sum over an axis or all of "
        "a rank 0, 1 or 2 value; jaxonomy's SumOfElements) is a chain of "
        "additions; an empty sum is 0.",
        (_MORE_THAN_32,),
    ),
    "jnp.max": (
        "the largest of a static number of terms (jnp.max, jaxonomy's MinMax) "
        "is a chain of max, NaN propagating as in JAX.",
        (
            _NON_SMOOTH,
            "the sign of a zero result from zeros of opposite sign follows the "
            "C library's fmax.",
        ),
    ),
    "jnp.min": (
        "the smallest of a static number of terms (jnp.min, jaxonomy's MinMax) "
        "is a chain of min, NaN propagating as in JAX.",
        (
            _NON_SMOOTH,
            "the sign of a zero result from zeros of opposite sign follows the "
            "C library's fmin.",
        ),
    ),
    "convert_element_type[float->int]": (
        "truncate toward zero, saturate at the integer type's bounds, NaN -> 0 "
        "(XLA's conversion), held in double.",
        ("the derivative through the cast is 0, as in JAX.",),
    ),
    "convert_element_type[float->bool]": ("x != 0, held in double as 0 or 1.", ()),
    "lax.cond[static]": (
        "a lax.cond / lax.switch whose branch index is known at trace time "
        "folds to the selected branch, which is lowered on its own.",
        (),
    ),
    "split": ("static-size slices along axis 0 or 1 (jnp.split).", ()),
    "step-branch": (
        "the step lane (a step function built as plain C: discrete_step, "
        "build_function, translate(..., lane='step')): jnp.where, lax.cond and "
        "select_n on a traced predicate, and the comparisons, remainder and "
        "Booleans that make it, lower to CasADi's if_else, which takes the "
        "selected side's value exactly (a float's sign put back with copysign, "
        "so a -0.0 it selects keeps its sign); stop_gradient is the identity. "
        "The OCP lane refuses them (acados needs smooth dynamics).",
        (
            "both sides are lowered, as C compiles both: an operation that does "
            "not lower is refused on a side the step never takes.",
        ),
    ),
    "step-table": (
        "the step lane's lookups, searches and loops, as a traced chart steps "
        "through them: a gather or dynamic_slice at a traced index into a value "
        "of static shape selects among the elements it can reach, the index "
        "clamped as JAX clamps it (or the slice filled, in fill mode); argmax and "
        "argmin pick the first extreme (a NaN the extreme, as JAX takes it); "
        "reduce_or and reduce_and combine Booleans; a scan of fixed length is "
        "unrolled, its body lowered once per iteration; a while_loop with a static "
        "bound (a counter from a constant tested against a constant in its "
        "condition, or the caller's max_iterations) runs up to it, each iteration "
        "applied while its condition holds, and a caller's bound reached with the "
        "condition still true is flagged (CasadiFunction.flags); a function with "
        "its own "
        "derivative rule lowers as its forward (a step takes no derivative); a "
        "linear solve of one unknown (jnp.linalg.solve of a 1x1 system, the "
        "Newton step of jaxonomy's ImplicitLoopSolve on a scalar loop) is its LU, "
        "the matrix itself, and XLA's triangular solve, b * (1 / a), exactly. "
        "Values of rank 3 on the way are taken element by element. The OCP lane "
        "refuses them.",
        (
            "a scan's body is copied once per iteration into the C: a long scan "
            "makes long code.",
        ),
    ),
    "sample-hit": (
        "a counted step's sample hit (discrete_step of a diagram with several "
        "rates, a start count or the time): a lax.cond or jnp.where on the tick "
        "count alone, and the comparisons, remainder and Booleans of it, lower "
        "exactly (CasADi if_else, fmod, logic operations), so each slower "
        "block updates only on its hit. A branch on anything else is refused "
        "(lax.cond[traced], jnp.where[traced], compare[traced]).",
        (),
    ),
    "compare[static]": (
        "a comparison (lt, le, gt, ge, eq, ne) of values known at trace time "
        "folds to its result, as JAX computes it; with the select_n it feeds, "
        "an index held as an array (jaxonomy's Demultiplexer) slices "
        "statically. A comparison of a traced value is refused.",
        (),
    ),
    "convert_element_type[exact]": (
        "identity: a widening float, integer or bool cast, a cast to the "
        "same dtype, or (in a float32 trace) a cast to float32. A cast of a "
        "constant is evaluated by JAX at translation time.",
        (),
    ),
}


def _unsupported_entry(
    op: str, target_family: str, dtype: str, *, reason: str, suggestion: str
) -> CoverageEntry:
    return CoverageEntry(
        op_name=op,
        dtype=dtype,  # type: ignore[arg-type]
        target_family=target_family,
        supported=False,
        implementation_hint=f"Not implemented: {reason}",
        grade=None,
        known_issues=(reason,),
        suggestion=suggestion,
    )


REFUSAL_ROWS: dict[str, tuple[str, str]] = {
    # row -> (reason, suggestion). Every refusal the translator names falls
    # under one of these (``UnsupportedOp.row``); every family has them all.
    "convert_element_type[narrowing]": (
        "the lowering computes in double precision: rounding to a float "
        "narrower than the trace dtype, or a type other than bool, integer and "
        "float, has no equivalent (a cast to a narrower integer wraps as JAX "
        "does).",
        "trace at dtype='float32' for single-precision arithmetic (the "
        "approximate grade), or remove the cast. The error names the exact "
        "cast, e.g. convert_element_type[float64->float32].",
    ),
    "div[integer]": (
        "integer division rounds toward zero in JAX; the lowering divides in "
        "double precision.",
        "divide in floating point, or cast the quotient with "
        ".astype(<int type>), which truncates.",
    ),
    "jnp.where[traced]": (
        "jnp.where over traced predicates produces a non-smooth graph that "
        "acados cannot consume: refused in the OCP lane. The step lane (a step "
        "function built as plain C) lowers it (select_n[step]).",
        "in a step function, translate(..., lane='step') (discrete_step and "
        "build_function lower there); in an OCP's dynamics, use a smoothing "
        "approximation (sigmoid/softmax with a named sharpness factor; mirrors "
        "Jaxterity invariant 6) or pick a template that does not need a traced "
        "predicate.",
    ),
    "compare[traced]": (
        "a comparison of a traced value is a branch, outside the OCP lane's "
        "smooth-op subset (acados needs smooth dynamics); a comparison of "
        "constants folds (compare[static]), and the step lane lowers one of a "
        "traced value (lt[step], ...).",
        "compare constants only (an index or a flag known at trace time); for "
        "a branch on a signal use max/min (jnp.clip, jnp.maximum), jnp.abs or "
        "a smoothing approximation with a named sharpness factor.",
    ),
    "lax.cond[traced]": (
        "lax.cond over traced predicates is rejected in the OCP lane for the "
        "same non-smoothness reason as jnp.where[traced]; the step lane lowers "
        "it (cond[step]).",
        "replace with a smoothed branch or restructure the dynamics to avoid "
        "the conditional.",
    ),
    "lax.while_loop[unbounded]": (
        "a while_loop with no bound on its iterations has no worst case: its C "
        "would have no end it is sure to reach.",
        "count its iterations in the loop (a counter from a constant, tested "
        "against a constant in its condition, `i < N`), or pass max_iterations=N "
        "to translate, discrete_step or build_function: the step stops at N and "
        "flags a sample it cut short.",
    ),
    "lax.while_loop": (
        "acados' OCP formulation does not consume dynamic iteration counts (the "
        "step lane lowers a loop with a static bound: while[step]). "
        "Also: MJX's forward-dynamics path runs the constraint solver under a "
        "while_loop unconditionally, so MJX-driven Jaxterity Robot dynamics "
        "cannot translate directly (see ADR-016).",
        "bound the loop statically (Python ``range``) or fold the loop body "
        "into the OCP horizon. For MJX-emitted while_loops (constraint "
        "solver), supply a closed-form per-robot dynamics function instead of "
        "going through MJX.",
    ),
    "lax.scan": (
        "a scan is a loop the OCP lane does not unroll; the step lane unrolls a "
        "scan of fixed length (scan[step]).",
        "in a step function, translate(..., lane='step') (discrete_step and "
        "build_function lower there); in an OCP's dynamics, unroll it with a "
        "Python ``for`` over a static range, or fold the loop into the OCP "
        "horizon.",
    ),
    "dynamic_slice[traced]": (
        "a load at a traced index (a dynamic_slice or gather) is a case "
        "expression over the elements it can reach: outside the OCP lane's "
        "smooth-op subset. The step lane lowers it (gather[step], "
        "dynamic_slice[step]).",
        "in a step function, translate(..., lane='step'); in an OCP's dynamics "
        "use ``jax.lax.dynamic_slice`` with literal start indices (the "
        "``dynamic_slice[static]`` row) or a plain ``operand[a:b]`` slice.",
    ),
    "linear_solve[n x n]": (
        "a linear solve of more than one unknown: LU factorisation pivots on "
        "the values (a row exchange chosen as the step runs), and a solve "
        "written for CasADi rounds differently from XLA's, so it would match "
        "simulate within a tolerance, not bit for bit. The step lane solves a "
        "1x1 system (custom_linear_solve[step]).",
        "solve a scalar system (a loop on one signal), or write a small "
        "system's solve in closed form (the adjugate over the determinant).",
    ),
    "linear_solve[ocp]": (
        "a linear solve (lu, its triangular solves, custom_linear_solve) is "
        "outside the OCP lane's smooth-op subset: LU pivots on the values. The "
        "step lane lowers a 1x1 solve (custom_linear_solve[step]).",
        "in a step function, translate(..., lane='step'); in an OCP's dynamics "
        "write the inverse of a small matrix in closed form (the adjugate over "
        "the determinant).",
    ),
    "dynamic_shape": (
        "dynamic array shapes are incompatible with embedded codegen.",
        "fix the shape at trace time, or move the dynamic-shape code outside "
        "the lowered region.",
    ),
    "primitive[no handler]": (
        "the primitive has no lowering handler: it is outside the smooth-op "
        "subset the translator covers.",
        "restructure the source to use only supported primitives (the "
        "supported rows of this table), or register a handler in "
        "``jaxility.lowering.jax_to_casadi``; its row follows from it.",
    ),
    "operands[unsupported]": (
        "the primitive lowers, but not with these operands: a value of rank 3 "
        "or more, a strided slice, a batched contraction, a layout its handler "
        "does not cover, or a result whose shape would differ from JAX's.",
        "restructure the source around the operation (the error names the "
        "exact form, e.g. slice[strided] or dot_general[batched]).",
    ),
}
"""The refused rows, shared by every target family. Each record
:func:`~jaxility.lowering.find_unsupported` returns names its row
(:attr:`~jaxility.lowering.UnsupportedOp.row`)."""


def _build_table() -> dict[tuple[str, str, str], CoverageEntry]:
    rows: dict[tuple[str, str, str], CoverageEntry] = {}
    for (target_family, dtype), grade in _DTYPE_GRADE.items():
        for op in _SUPPORTED_OPS_SMOOTH:
            rows[(op, dtype, target_family)] = _supported_entry(
                op, target_family, dtype, grade
            )
        for op, (hint, issues) in _SPECIFIC_ROWS.items():
            rows[(op, dtype, target_family)] = _supported_entry(
                op, target_family, dtype, grade, hint=hint, known_issues=issues
            )
        # ``jnp.where`` is supported only over *static* predicates;
        # the lowering distinguishes by inspecting the JAX trace.
        rows[("jnp.where[static]", dtype, target_family)] = _supported_entry(
            "jnp.where[static]", target_family, dtype, grade
        )
        rows.update(_refused_rows(target_family, dtype))
    return rows


def _refused_rows(
    target_family: str, dtype: str
) -> dict[tuple[str, str, str], CoverageEntry]:
    return {
        (op, dtype, target_family): _unsupported_entry(
            op, target_family, dtype, reason=reason, suggestion=suggestion
        )
        for op, (reason, suggestion) in REFUSAL_ROWS.items()
    }


# Rows of the real target families, generated from the translator's handlers.
_PRIMITIVE_ROWS: dict[str, str] = {
    # primitive -> the row of _SPECIFIC_ROWS that documents it
    "max": "max",
    "min": "min",
    "abs": "jnp.abs",
    "reduce_prod": "jnp.prod",
    "reduce_sum": "jnp.sum",
    "reduce_max": "jnp.max",
    "reduce_min": "jnp.min",
    "cond[static]": "lax.cond[static]",
    "split": "split",
    **{p: "compare[static]" for p in ("lt", "le", "gt", "ge", "eq", "ne")},
    **{
        f"{p}[step]": "step-branch"
        for p in (
            *("cond", "select_n", "rem", "and", "or", "not", "stop_gradient"),
            *("lt", "le", "gt", "ge", "eq", "ne"),
        )
    },
    **{
        f"{p}[step]": "step-table"
        for p in (
            *("gather", "dynamic_slice", "argmax", "argmin", "reduce_or"),
            *("reduce_and", "scan", "while", "custom_jvp_call", "custom_vjp_call"),
            "custom_linear_solve",
        )
    },
    **{
        f"{p}[sample-hit]": "sample-hit"
        for p in (
            *("cond", "select_n", "rem", "and", "or", "not"),
            *("lt", "le", "gt", "ge", "eq", "ne"),
        )
    },
}

_PRIMITIVE_HINTS: dict[str, str] = {
    "convert_element_type": (
        "an exact cast is the identity; float to integer truncates toward "
        "zero, saturates and maps NaN to 0 (XLA's conversion); float to bool "
        "is x != 0; a cast of a constant is evaluated by JAX. A cast that "
        "rounds is refused (convert_element_type[narrowing]); one to a narrower "
        "integer wraps modulo its range, as JAX does."
    ),
    "dot_general": (
        "CasADi matrix product (matmul and contractions over rank 2 or less); "
        "a batched contraction is refused (operands[unsupported])."
    ),
    "slice": "static-index slicing (x[a:b]); a strided slice is refused.",
    "dynamic_slice": (
        "a slice at a start known at trace time (dynamic_slice[static]); a "
        "traced start is refused (dynamic_slice[traced])."
    ),
    "add_any": "the sum of two tangents (jax.jacfwd's), lowered as add.",
    "lu": (
        "the LU factorisation of a 1x1 matrix, in the step lane: the matrix "
        "itself, no row exchanged (linear_solve[n x n] for a larger one)."
    ),
    "triangular_solve": (
        "a 1x1 triangular solve, in the step lane: b * (1 / a), as XLA "
        "computes it (linear_solve[n x n] for a larger one)."
    ),
    "iota": ("a constant, each element its index (jnp.arange, jnp.eye, jnp.diag)."),
    "pad": (
        "static padding (jnp.pad with a constant, jnp.diag): the operand's "
        "elements placed, the padding value between them."
    ),
    "gather": (
        "a gather at indices known at trace time (jnp.take, x[index_array]; "
        "jaxonomy's Product with a divisor) picks the elements statically; a "
        "traced index is refused (dynamic_slice[traced]) and an index out of "
        "range is refused by name."
    ),
    "copy": "the identity (a copy of a value).",
    "clamp": (
        "lax.clamp(lo, x, hi): XLA's min(max(x, lo), hi), a NaN operand "
        "propagated as max and min propagate it."
    ),
    "select_n": (
        "jnp.where over a predicate known at trace time folds to the selected "
        "case, element-wise for a constant mask (jnp.where[static]); a traced "
        "predicate is refused (jnp.where[traced])."
    ),
}

_LIBM = frozenset(
    {
        "sin",
        "cos",
        "tan",
        "exp",
        "log",
        "pow",
        "tanh",
        "sinh",
        "cosh",
        "asin",
        "acos",
        "atan",
        "atan2",
        "asinh",
        "acosh",
        "log1p",
        "expm1",
        "logistic",
    }
)
"""Primitives the generated C computes with the C library's math functions."""

_REAL_GRADE: dict[str, NumericalGrade] = {
    "float64": "ulp-bounded",
    "float32": "approximate",
}
"""The grade of a lowered primitive on a real target: the C computes in
double; a float32 trace gives JAX float32 results the double C does not."""


def _real_families() -> list[str]:
    # ``jaxility.targets`` imports cleanly only once ``jaxility.manifest`` has
    # (its models hash through the manifest's canonical JSON, whose toolchain
    # detection reads ``Target``); the translator calls this at import time.
    from .. import manifest  # noqa: F401
    from ..targets import ALL_TARGETS
    from ..targets.registry import is_mock

    return sorted({t.family for t in ALL_TARGETS.values() if not is_mock(t)})


def lowering_rows(
    lowered: Iterable[str],
) -> dict[tuple[str, str, str], CoverageEntry]:
    """The rows of every real target family, from the primitives the
    translator lowers.

    One supported row per primitive in ``lowered`` (named as
    :attr:`~jaxility.lowering.CasadiFunction.primitives_used` names it, the
    form the walk folds included) and one refused row per entry of
    :data:`REFUSAL_ROWS`, for each family of a non-mock target profile and
    each dtype. The translator calls this once its handlers are registered;
    the handlers decide what lowers, so the table cannot drift from them.
    """
    rows: dict[tuple[str, str, str], CoverageEntry] = {}
    for family in _real_families():
        host = family.startswith("host-")
        for dtype, grade in _REAL_GRADE.items():
            for prim in sorted(set(lowered)):
                specific = _SPECIFIC_ROWS.get(_PRIMITIVE_ROWS.get(prim, ""))
                hint = (
                    specific[0]
                    if specific is not None
                    else _PRIMITIVE_HINTS.get(
                        prim,
                        f"the translator's `{prim}` handler: the CasADi "
                        "operation that computes it, checked against JAX.",
                    )
                )
                issues = specific[1] if specific is not None else ()
                if prim in _LIBM and not host:
                    issues = (
                        *issues,
                        "graded against JAX with the build host's C library; "
                        "this target's C library computes the function and "
                        "may differ in the last bits.",
                    )
                rows[(prim, dtype, family)] = _supported_entry(
                    prim,
                    family,
                    dtype,
                    grade,
                    hint=f"lowered: {hint}",
                    known_issues=issues,
                )
            rows.update(_refused_rows(family, dtype))
    return rows


def add_lowering_rows(lowered: Iterable[str]) -> None:
    """Put :func:`lowering_rows` into :data:`COVERAGE_TABLE` (called once, by
    the translator, after its handlers are registered)."""
    COVERAGE_TABLE.update(lowering_rows(lowered))


COVERAGE_TABLE: dict[tuple[str, str, str], CoverageEntry] = _build_table()


def lookup(op: str, dtype: str, target_family: str) -> CoverageEntry:
    """Return the coverage entry for ``(op, dtype, target_family)``.

    Raises
    ------
    CoverageError
        If no entry exists for the combination. There is no silent
        default; an unknown op on an unknown target is a deliberate
        loud failure (invariant 7).
    """
    key = (op, dtype, target_family)
    try:
        return COVERAGE_TABLE[key]
    except KeyError:
        raise CoverageError(
            (
                f"no coverage entry for op={op!r}, dtype={dtype!r}, "
                f"target_family={target_family!r}. Add an entry to "
                f"jaxility.lowering.coverage.COVERAGE_TABLE before lowering "
                f"for this combination (invariant 7)."
            ),
            op=op,
            dtype=dtype,
            target_family=target_family,
            suggestion=(
                "add a row to COVERAGE_TABLE with implementation_hint, "
                "grade, and either supported=True (with a tolerance entry "
                "for the same combination) or supported=False (with a "
                "documented suggestion)."
            ),
        ) from None


def assert_supported(op: str, dtype: str, target_family: str) -> CoverageEntry:
    """Return the entry iff ``supported``; otherwise raise.

    Returns
    -------
    CoverageEntry
        The matching row (always ``supported=True`` on return).

    Raises
    ------
    CoverageError
        When the row exists but ``supported=False``, or when no row
        exists (via :func:`lookup`).
    """
    entry = lookup(op, dtype, target_family)
    if entry.supported:
        return entry
    raise CoverageError(
        (
            f"op {op!r} is not supported at dtype={dtype!r} "
            f"on target_family={target_family!r}."
        ),
        op=op,
        dtype=dtype,
        target_family=target_family,
        suggestion=entry.suggestion,
    )


def coverage_markdown(target_family: str | None = None) -> str:
    """Render the coverage table as a Markdown table.

    Args
    ----
    target_family : str | None
        If supplied, only rows for that family appear. ``None``
        emits every row.

    Returns
    -------
    str
        A Markdown table grouped by ``(target_family, dtype)``.
    """
    rows = sorted(
        (
            entry
            for entry in COVERAGE_TABLE.values()
            if target_family is None or entry.target_family == target_family
        ),
        key=lambda e: (e.target_family, e.dtype, e.op_name),
    )

    lines: list[str] = ["# Jaxility coverage matrix", ""]
    if target_family is not None:
        lines.append(f"Filtered to ``target_family = {target_family!r}``.")
        lines.append("")

    last_section: tuple[str, str] | None = None
    for entry in rows:
        section = (entry.target_family, entry.dtype)
        if section != last_section:
            if last_section is not None:
                lines.append("")
            lines.append(f"## `{entry.target_family}` × `{entry.dtype}`")
            lines.append("")
            lines.append(
                "| Op | Supported | Grade | Implementation hint | Suggestion |"
            )
            lines.append(
                "|----|-----------|-------|----------------------|-----------|"
            )
            last_section = section

        grade = entry.grade or "-"
        supported = "yes" if entry.supported else "no"
        lines.append(
            f"| `{entry.op_name}` | {supported} | `{grade}` | "
            f"{entry.implementation_hint} | {entry.suggestion} |"
        )

    return "\n".join(lines) + "\n"
