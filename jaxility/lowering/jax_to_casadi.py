# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""JAX → CasADi translator, smooth-op subset (T-020 / ADR-001).

This module is the first of the three lowering passes named in ADR-001
(JAX → CasADi → acados). It walks the jaxpr emitted by
:func:`jax.make_jaxpr` and dispatches each primitive to a small CasADi
handler. The handlers decide what lowers: every real target family's rows of
the coverage table are generated from them when this module is imported
(:func:`jaxility.lowering.coverage.lowering_rows`), the refusals the walk
names each fall under a refused row (:attr:`UnsupportedOp.row`), and the
explicitly rejected primitives go through
:func:`jaxility.lowering.coverage.assert_supported`.

Design points worth recording:

* The translator works at the jaxpr level rather than tracing CasADi
  through ``jax.eval_shape``-like instrumentation because jaxprs are
  the stable JAX IR; we want the translation to remain valid across
  JAX minor versions.
* Constant literals appearing as inputs to a primitive are passed
  through as numeric values (CasADi handles ``ca.SX + float``
  naturally).
* The ``jit`` call primitive is treated as a *transparent* boundary:
  we recurse into its sub-jaxpr with the same env. This matters
  because ``jnp.where`` over a *static* predicate is lowered by JAX
  into a ``jit``-wrapped ``select_n`` with a literal predicate, which
  we then constant-fold.
* The ``cond`` primitive and ``select_n`` over a traced predicate
  are rejected with a structured :class:`CoverageError` referencing
  the ``lax.cond[traced]`` / ``jnp.where[traced]`` rows in the
  coverage table.
* Output shapes are recovered from the jaxpr's outvar avals rather
  than from CasADi (CasADi flattens trailing singleton dims).
* Every value keeps one CasADi layout per JAX shape: a scalar is 1×1, a
  rank-1 ``(k,)`` value a k×1 column, a rank-2 ``(r, c)`` value an r×c
  matrix. Each handler's result is checked against its JAX shape, and a
  mismatch is refused rather than carried on (CasADi would broadcast a
  row against a column into a matrix without complaint).
* No dtype change or shape change is passed through unless it is the
  identity in JAX too: casts to integer types truncate and saturate like
  XLA, narrowing casts are refused, and ``reshape`` is row-major.
* The walk does not stop at the first operation it cannot lower. It
  records each one, with the source line JAX gives, and carries on with
  the unknown value, so one :class:`CoverageError` (or one
  :func:`find_unsupported` call) names every unsupported operation.

T-021 picks up the ``CasadiFunction`` produced here and
builds an ``acados`` OCP from it; T-031 cross-compiles the
result.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from typing import Literal as PyLiteral

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import source_info_util
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Literal, Var

from ..errors import CoverageError
from .coverage import REFUSAL_ROWS, add_lowering_rows, assert_supported, lookup

Lane = PyLiteral["ocp", "step"]
"""Which lane a function is lowered for (:func:`translate`'s ``lane``)."""

JAX_TO_CASADI_SCHEMA_V0 = 0
"""Schema version of the ``CasadiFunction`` payload."""


@dataclass(frozen=True)
class UnsupportedOp:
    """One operation in a JAX function that the translator cannot lower.

    :func:`find_unsupported` returns these, and
    :attr:`jaxility.errors.CoverageError.unsupported` carries the same
    records when :func:`translate` refuses a function.
    """

    primitive: str
    """The JAX primitive, e.g. ``"sign"`` or ``"cond"``."""

    op: str
    """The coverage identifier, e.g. ``"lax.cond[traced]"`` or
    ``"convert_element_type[float64->float32]"``. Equals
    :attr:`primitive` for a primitive with no lowering handler."""

    source: str | None
    """``path:line`` of the user code that emitted the operation, as JAX
    recorded it; ``None`` when JAX recorded none."""

    message: str
    """Why the operation does not lower."""

    suggestion: str
    """The documented workaround."""

    block: str | None = None
    """The name path of the jaxonomy block the operation comes from (when
    a diagram is lowered through :func:`~jaxility.lowering.discrete_step`;
    two names joined by ``" or "`` when blocks of one kind both hold it);
    ``None`` otherwise."""

    row: str | None = None
    """The coverage row the refusal falls under, a key of
    :data:`~jaxility.lowering.coverage.REFUSAL_ROWS`: every target family's
    ``COVERAGE_TABLE[(row, dtype, family)]`` is its refused entry (e.g.
    ``"convert_element_type[narrowing]"`` for the cast ``op`` names)."""


@dataclass(frozen=True)
class CasadiFunction:
    """A translated CasADi :class:`~casadi.Function` + provenance.

    Carries the function itself plus the input / output shapes (from
    the source jaxpr) and the set of JAX primitives that participated
    in the translation. The primitive set is the audit trail the
    manifest carries (invariant 7 — every emitted op is declared in
    coverage).

    The raw symbolic inputs (:attr:`sx_inputs`) and outputs
    (:attr:`sx_outputs`) are preserved alongside the compiled
    Function. Downstream passes (T-021 acados OCP builder, T-024 WBC
    template) consume the symbolic expressions directly; without them
    a reconstructed function via ``Function.sx_in()`` would carry
    *new* SX symbols that are not the ones inside the original
    expression tree, causing acados to reject the model with a "free
    variable" error.
    """

    name: str
    fn: Any  # casadi.Function; left untyped to avoid a top-level casadi import
    """The CasADi :class:`~casadi.Function`."""

    input_shapes: tuple[tuple[int, ...], ...]
    """Shapes of the function's inputs, in jaxpr order."""

    output_shapes: tuple[tuple[int, ...], ...]
    """Shapes of the function's outputs, in jaxpr order."""

    primitives_used: frozenset[str]
    """Set of JAX primitive names emitted into the CasADi graph."""

    sx_inputs: tuple[Any, ...]
    """Original CasADi SX input symbols (the same objects the expression tree uses)."""

    sx_outputs: tuple[Any, ...]
    """Original CasADi SX output expressions (rooted in :attr:`sx_inputs`)."""

    def __call__(self, *args: Any) -> list[np.ndarray]:
        """Evaluate the translated function on numpy / list inputs.

        Returns a list of :class:`numpy.ndarray` reshaped to the
        original jaxpr output shapes (CasADi flattens trailing
        singleton dims; this restores them).
        """
        raw = self.fn(*args)
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        out: list[np.ndarray] = []
        for value, shape in zip(raw, self.output_shapes):
            arr = (
                np.asarray(value).reshape(shape)
                if shape
                else np.asarray(value).reshape(())
            )
            out.append(arr)
        return out


# ---------------------------------------------------------------------------
# Primitive dispatch.
# ---------------------------------------------------------------------------


PrimitiveHandler = Callable[[Any, list[Any], dict[str, Any]], list[Any]]
"""Per-primitive handler. Signature: ``(ca, in_vals, eqn.params) -> out_vals``.

``ca`` is the imported ``casadi`` module (passed in so handlers do
not need to re-import it). ``in_vals`` are the inputs after
literal-resolution; ``params`` are the primitive's static params.
The handler returns a list of CasADi values (one per output).
"""


_PRIMITIVE_HANDLERS: dict[str, PrimitiveHandler] = {}


def _register(name: str) -> Callable[[PrimitiveHandler], PrimitiveHandler]:
    def deco(fn: PrimitiveHandler) -> PrimitiveHandler:
        _PRIMITIVE_HANDLERS[name] = fn
        return fn

    return deco


@dataclass(frozen=True)
class _Shapes:
    """What a shaped handler knows beyond its values: the JAX avals (shape
    and dtype) of its operands and results, and the trace precision."""

    in_avals: tuple[Any, ...]
    out_avals: tuple[Any, ...]
    trace_dtype: str


ShapedHandler = Callable[[Any, list[Any], dict[str, Any], _Shapes], list[Any]]
"""Handler for casts and shape changes, which need the JAX avals because
CasADi values carry neither a dtype nor a rank:
``(ca, in_vals, params, shapes) -> out_vals``."""


_SHAPED_HANDLERS: dict[str, ShapedHandler] = {}


def _register_shaped(name: str) -> Callable[[ShapedHandler], ShapedHandler]:
    def deco(fn: ShapedHandler) -> ShapedHandler:
        _SHAPED_HANDLERS[name] = fn
        return fn

    return deco


def _has_handler(name: str) -> bool:
    return name in _PRIMITIVE_HANDLERS or name in _SHAPED_HANDLERS


def _is_casadi(ca: Any, value: Any) -> bool:
    return isinstance(value, (ca.SX, ca.MX, ca.DM))


def _as_casadi(ca: Any, value: Any) -> Any:
    """Lift a numpy / Python constant to ``DM``; CasADi values pass through."""
    if _is_casadi(ca, value):
        return value
    return ca.DM(np.asarray(value, dtype=np.float64))


def _layout(shape: tuple[int, ...]) -> tuple[int, int]:
    """The CasADi (rows, cols) that holds a JAX value of ``shape``."""
    if len(shape) == 0:
        return (1, 1)
    if len(shape) == 1:
        return (shape[0], 1)
    if len(shape) == 2:
        return (shape[0], shape[1])
    raise CoverageError(
        f"rank-{len(shape)} values are not supported",
        op=f"rank-{len(shape)}",
        dtype="float64",
        target_family="host",
        suggestion="the lowering holds rank 0, 1 and 2 values only.",
    )


# Arithmetic.
def _bcast(ca: Any, a: Any, b: Any) -> tuple[Any, Any]:
    """Reconcile two operands for an element-wise op, mirroring JAX/numpy
    broadcasting. CasADi lifts Python/1×1 scalars implicitly, so only a
    non-scalar shape mismatch — e.g. a ``(k, 1)`` column against a ``(1, k)``
    row, as an outer product ``u[:, None] * u[None, :]`` produces — is
    ``repmat``'d to the common shape. Numpy constants are lifted to ``DM``."""
    if isinstance(a, np.ndarray):
        a = ca.DM(a)
    if isinstance(b, np.ndarray):
        b = ca.DM(b)
    ash = (a.size1(), a.size2()) if hasattr(a, "size1") else (1, 1)
    bsh = (b.size1(), b.size2()) if hasattr(b, "size1") else (1, 1)
    if ash == (1, 1) or bsh == (1, 1) or ash == bsh:
        return a, b  # native scalar broadcast, or already aligned
    rows, cols = max(ash[0], bsh[0]), max(ash[1], bsh[1])
    if ash != (rows, cols):
        a = ca.repmat(a, rows // ash[0], cols // ash[1])
    if bsh != (rows, cols):
        b = ca.repmat(b, rows // bsh[0], cols // bsh[1])
    return a, b


@_register("add")
def _add(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, xs[0], xs[1])
    return [a + b]


@_register("sub")
def _sub(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, xs[0], xs[1])
    return [a - b]


@_register("mul")
def _mul(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, xs[0], xs[1])
    return [a * b]


@_register("div")
def _div(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, xs[0], xs[1])
    return [a / b]


@_register("neg")
def _neg(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [-xs[0]]


@_register("integer_pow")
def _integer_pow(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    y = params["y"]
    if y == 2:
        return [xs[0] * xs[0]]
    if y == 3:
        return [xs[0] * xs[0] * xs[0]]
    return [xs[0] ** y]


@_register("pow")
def _pow(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [xs[0] ** xs[1]]


# Smooth elementwise.
@_register("sin")
def _sin(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.sin(xs[0])]


@_register("cos")
def _cos(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.cos(xs[0])]


@_register("tan")
def _tan(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.tan(xs[0])]


@_register("exp")
def _exp(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.exp(xs[0])]


@_register("log")
def _log(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.log(xs[0])]


@_register("sqrt")
def _sqrt(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [ca.sqrt(xs[0])]


# Element-wise ops with a CasADi counterpart that computes the same
# function (checked against JAX in test/unit/test_coverage_report.py).
_UNARY_CASADI: dict[str, str] = {
    "abs": "fabs",
    "tanh": "tanh",
    "sinh": "sinh",
    "cosh": "cosh",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "asinh": "asinh",
    "acosh": "acosh",
    "log1p": "log1p",
    "expm1": "expm1",
}


def _unary(casadi_name: str) -> PrimitiveHandler:
    def handler(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
        return [getattr(ca, casadi_name)(_as_casadi(ca, xs[0]))]

    return handler


for _prim, _casadi_name in _UNARY_CASADI.items():
    _register(_prim)(_unary(_casadi_name))


@_register("atan2")
def _atan2(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    y, x = _bcast(ca, _as_casadi(ca, xs[0]), _as_casadi(ca, xs[1]))
    return [ca.atan2(y, x)]


@_register("logistic")
def _logistic(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    x = _as_casadi(ca, xs[0])
    return [1.0 / (1.0 + ca.exp(-x))]


@_register("square")
def _square(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [xs[0] * xs[0]]


def _numbers(a: Any, b: Any) -> Any:
    """``1.0`` when neither operand is NaN, else ``0.0``.

    Exactly one of ``a <= b`` and ``b < a`` holds for two numbers (infinities
    included) and neither does with a NaN. Written as a sum of comparisons, not
    ``&&`` or ``?:`` on doubles, so the C has no double used as a Boolean
    (``-Wfloat-conversion``) and no ``float`` ``INFINITY`` promoted to double
    (``-Wdouble-promotion``); CasADi folds ``a == a`` to 1, so that is not used.
    """
    return (a <= b) + (b < a)


# Saturation: ``jnp.maximum`` / ``jnp.minimum`` / ``jnp.clip``. C's
# fmax/fmin return the non-NaN operand where JAX (XLA) propagates NaN, so
# a NaN operand is put back by subtracting ``sqrt(numbers - 1)``: ``+0`` for
# two numbers, ``sqrt(-1)``, a NaN, otherwise. Subtracting ``+0`` keeps the
# sign of a zero result, and the guard's derivative is structurally zero (it
# reads comparisons only), so the derivative is CasADi's fmax/fmin one: 0.5
# to each operand at a tie, as in JAX.
def _nan_propagating(ca: Any, fn: Any, a: Any, b: Any) -> Any:
    return fn(a, b) - ca.sqrt(_numbers(a, b) - 1)


@_register("max")
def _max(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, _as_casadi(ca, xs[0]), _as_casadi(ca, xs[1]))
    return [_nan_propagating(ca, ca.fmax, a, b)]


@_register("min")
def _min(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    a, b = _bcast(ca, _as_casadi(ca, xs[0]), _as_casadi(ca, xs[1]))
    return [_nan_propagating(ca, ca.fmin, a, b)]


@_register("clamp")
def _clamp(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    # lax.clamp(lo, x, hi): XLA's min(max(x, lo), hi), a NaN propagated as there.
    lo, x, hi = (_as_casadi(ca, v) for v in xs)
    x, lo = _bcast(ca, x, lo)
    above = _nan_propagating(ca, ca.fmax, x, lo)
    above, hi = _bcast(ca, above, hi)
    return [_nan_propagating(ca, ca.fmin, above, hi)]


# Reductions over a static number of terms: the terms in order, combined
# pairwise from the first, as XLA's CPU reduction does over one axis of up to
# 32 terms (it associates more terms, or both axes of a matrix, otherwise).
# An empty reduction is JAX's own result (1, 0, the type's lowest or highest).
_REDUCTIONS: dict[str, Callable[[Any, Any, Any], Any]] = {
    "reduce_prod": lambda ca, a, b: a * b,
    "reduce_sum": lambda ca, a, b: a + b,
    "reduce_max": lambda ca, a, b: _nan_propagating(ca, ca.fmax, a, b),
    "reduce_min": lambda ca, a, b: _nan_propagating(ca, ca.fmin, a, b),
}


def _reduction(name: str) -> ShapedHandler:
    combine = _REDUCTIONS[name]

    def handler(
        ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
    ) -> list[Any]:
        shape = tuple(shapes.in_avals[0].shape)
        _layout(shape)  # refuses rank 3 and more
        axes = tuple(sorted(int(a) for a in params["axes"]))
        x = _as_casadi(ca, xs[0])
        if not axes:
            return [x]
        if any(shape[a] == 0 for a in axes):
            empty = jnp.zeros(shape, dtype=shapes.in_avals[0].dtype)
            return [np.asarray(getattr(jax.lax, f"{name}_p").bind(empty, **params))]
        if len(shape) == 1:
            terms = [x[i] for i in range(shape[0])]
        elif axes == (0,):
            terms = [x[i, :] for i in range(shape[0])]  # a row: conformed to (cols,)
        elif axes == (1,):
            terms = [x[:, j] for j in range(shape[1])]
        else:  # every element, in row-major order
            terms = [x[i, j] for i in range(shape[0]) for j in range(shape[1])]
        acc = terms[0]
        for term in terms[1:]:
            acc = combine(ca, acc, term)
        return [acc]

    return handler


for _name in _REDUCTIONS:
    _register_shaped(_name)(_reduction(_name))


# Shape ops.
@_register_shaped("broadcast_in_dim")
def _broadcast_in_dim(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    # ``broadcast_in_dim`` places the operand's dims at ``broadcast_dimensions``
    # of the target and tiles every size-1 dim. This is how ``jnp.stack`` /
    # ``jnp.array`` build a matrix from vectors (a rank-1 value indexing the
    # rows is a column, indexing the columns a row) and how a scalar becomes
    # a vector: materialised, because a 1×1 fed into a matmul would be taken
    # as a scalar multiply.
    x = _as_casadi(ca, xs[0])
    in_shape = tuple(shapes.in_avals[0].shape)
    out_shape = tuple(params["shape"])
    bdims = tuple(params["broadcast_dimensions"])
    if len(out_shape) > 2 or len(in_shape) > 2:
        raise CoverageError(
            f"broadcast_in_dim to shape {out_shape} with broadcast_dimensions "
            f"{bdims} is not supported",
            op=f"broadcast_in_dim[{out_shape}]",
            dtype="float64",
            target_family="host",
            suggestion=(
                "the lowering supports broadcasts between rank 0, 1 and 2; "
                "rank-3+ broadcasts need a real tensor type."
            ),
        )
    # The operand's extent along each target dim (1 where it is broadcast).
    placed = [1] * len(out_shape)
    for operand_dim, target_dim in enumerate(bdims):
        placed[target_dim] = in_shape[operand_dim]
    if len(out_shape) == 2 and len(in_shape) == 1 and bdims == (1,):
        x = x.T  # a vector indexing the columns is a row
    rows, cols = _layout(tuple(placed))
    out_rows, out_cols = _layout(out_shape)
    if (rows, cols) == (out_rows, out_cols):
        return [x]
    return [ca.repmat(x, out_rows // rows, out_cols // cols)]


@_register_shaped("squeeze")
def _squeeze(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    # Dropping size-1 dims keeps the row-major element order, so this is a
    # reshape: a (1, k) row becomes the (k,) column, not a row.
    return [
        _reshape_row_major(
            ca, xs[0], tuple(shapes.in_avals[0].shape), tuple(shapes.out_avals[0].shape)
        )
    ]


# Casts. CasADi has one numeric type (double), so a cast is the identity
# only where it is exact in JAX too.
def _dtype_kind(dtype: Any) -> str:
    dt = np.dtype(dtype)
    if dt == np.bool_:
        return "bool"
    if np.issubdtype(dt, np.integer):
        return "int"
    if np.issubdtype(dt, np.floating):
        return "float"
    return "other"


def _int_range(dtype: Any) -> tuple[int, int]:
    dt = np.dtype(dtype)
    if dt == np.bool_:
        return (0, 1)
    info = np.iinfo(dt)
    return (int(info.min), int(info.max))


def _exact_in_float(int_dtype: Any, float_dtype: Any) -> bool:
    """Every value of ``int_dtype`` is representable in ``float_dtype``."""
    lo, hi = _int_range(int_dtype)
    limit = 2 ** (np.finfo(np.dtype(float_dtype)).nmant + 1)
    return -limit <= lo and hi <= limit


def _within_trace_grade(dst: Any, trace_dtype: str) -> bool:
    """A float32 trace computes in double against JAX's float32 (the
    ``approximate`` grade), so rounding to float32 is inside that grade."""
    return trace_dtype == "float32" and np.dtype(dst) == np.float32


def _refuse_cast(src: Any, dst: Any, reason: str) -> CoverageError:
    return CoverageError(
        f"cast {np.dtype(src).name} -> {np.dtype(dst).name} does not lower: {reason}",
        op=f"convert_element_type[{np.dtype(src).name}->{np.dtype(dst).name}]",
        dtype="float64",
        target_family="host",
        suggestion=(
            "the lowering computes in double precision, so a cast that rounds "
            "to a narrower float has no equivalent. Trace at dtype='float32' "
            "for single-precision arithmetic (the approximate grade), or remove "
            "the cast."
        ),
    )


@_register_shaped("convert_element_type")
def _convert_element_type(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    x = xs[0]
    src = np.dtype(shapes.in_avals[0].dtype)
    dst = np.dtype(params["new_dtype"])
    if src == dst:
        return [x]  # a weak-type change only
    if not _is_casadi(ca, x) or (isinstance(x, ca.DM) and not x.is_symbolic()):
        # A constant: evaluate the cast with JAX itself.
        value = x.full() if isinstance(x, ca.DM) else x
        value = jnp.asarray(
            np.asarray(value).reshape(shapes.in_avals[0].shape), dtype=src
        )
        return [np.asarray(jax.lax.convert_element_type(value, dst))]

    src_kind, dst_kind = _dtype_kind(src), _dtype_kind(dst)
    if dst_kind == "bool":
        return [x != 0]
    if dst_kind == "int" and src_kind == "float":
        # XLA: truncate toward zero, saturate at the type's bounds, NaN -> 0.
        # fmin drops a NaN, so NaN clamps to ``hi`` (positive) and the product
        # with ``_numbers`` (0 for NaN) gives +0; no Boolean or INFINITY in C.
        lo, hi = _int_range(dst)
        clamped = ca.fmax(ca.fmin(x, float(hi)), float(lo))
        truncated = clamped - ca.fmod(clamped, 1.0)
        return [truncated * _numbers(x, 0.0)]
    if dst_kind == "int" and src_kind in ("int", "bool"):
        lo, hi = _int_range(dst)
        src_lo, src_hi = _int_range(src)
        if lo <= src_lo and src_hi <= hi:
            return [x]
        # JAX wraps the value modulo the narrower type (two's complement); the
        # double holds an integer exactly below 2**53, and so does the wrap.
        span = float(hi - lo + 1)
        return [x - span * ca.floor((x - float(lo)) / span)]
    if dst_kind == "float" and src_kind in ("int", "bool"):
        # A float64 result is the double the lowering already holds.
        if dst == np.float64 or _exact_in_float(src, dst):
            return [x]
        if _within_trace_grade(dst, shapes.trace_dtype):
            return [x]
        raise _refuse_cast(
            src, dst, "the integer type has values the float type rounds."
        )
    if dst_kind == "float" and src_kind == "float":
        if dst.itemsize >= src.itemsize or _within_trace_grade(dst, shapes.trace_dtype):
            return [x]  # widening is exact
        raise _refuse_cast(
            src, dst, "rounding to the narrower float is not reproduced."
        )
    raise _refuse_cast(src, dst, "only bool, integer and float casts lower.")


@_register("concatenate")
def _concatenate(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    dim = params["dimension"]
    if dim == 0:
        return [ca.vertcat(*xs)]
    if dim == 1:
        return [ca.horzcat(*xs)]
    raise CoverageError(
        f"concatenate along dimension {dim} is not supported",
        op=f"concatenate[dim={dim}]",
        dtype="float64",
        target_family="host",
        suggestion=(
            "use ``dimension=0`` or ``dimension=1`` (vertcat / horzcat); "
            "rank-3+ concatenations require a real tensor type in the "
            "lowering and are deferred to a future schema."
        ),
    )


def _reshape_row_major(
    ca: Any, x: Any, in_shape: tuple[int, ...], out_shape: tuple[int, ...]
) -> Any:
    """Reshape in JAX's (row-major) element order.

    ``ca.reshape`` is column-major, so a matrix is flattened through its
    transpose and refilled the same way; a rank-0/1 value is already a
    column in row-major order.
    """
    if len(in_shape) > 2 or len(out_shape) > 2:
        raise CoverageError(
            f"reshape from rank {len(in_shape)} to rank {len(out_shape)} "
            "is not supported",
            op="reshape",
            dtype="float64",
            target_family="host",
            suggestion="reshape between rank 0, 1, or 2 only.",
        )
    x = _as_casadi(ca, x)
    size = int(np.prod(in_shape, dtype=np.int64))
    flat = ca.reshape(x.T, size, 1) if len(in_shape) == 2 else x
    if len(out_shape) < 2:
        return flat
    rows, cols = out_shape
    return ca.reshape(flat, cols, rows).T


@_register_shaped("split")
def _split(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    # ``jnp.split`` with static sizes (``ravel_pytree``'s unravel emits it).
    x = _as_casadi(ca, xs[0])
    rank = len(shapes.in_avals[0].shape)
    axis = int(params["axis"])
    if rank > 2:
        raise CoverageError(
            f"split of a rank-{rank} value is not supported",
            op="split",
            dtype="float64",
            target_family="host",
            suggestion="split rank 1 or 2 values only.",
        )
    out: list[Any] = []
    start = 0
    for size in params["sizes"]:
        stop = start + int(size)
        out.append(x[start:stop, :] if axis == 0 else x[:, start:stop])
        start = stop
    return out


@_register("copy")
def _copy(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    return [xs[0]]


@_register_shaped("iota")
def _iota(ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes) -> list[Any]:
    # A constant: each element's index along ``dimension`` (``jnp.arange``,
    # ``jnp.eye`` and ``jnp.diag`` build one).
    shape = tuple(int(n) for n in params["shape"])
    index = np.indices(shape)[int(params["dimension"])]
    return [index.astype(np.dtype(params["dtype"]))]


def _sources(fn: Callable[[Any], Any], in_shape: tuple[int, ...]) -> np.ndarray:
    """Where each element of ``fn(operand)`` comes from, for an ``fn`` that
    only moves elements: the operand's row-major flat index, or the marker
    ``fn`` puts where none of them goes. Found by running ``fn`` on the
    indices."""
    size = int(np.prod(in_shape, dtype=np.int64))
    marks = np.arange(size, dtype=np.float64).reshape(in_shape)
    return np.asarray(fn(jnp.asarray(marks)))


def _pick(
    ca: Any, x: Any, in_shape: tuple[int, ...], sources: np.ndarray, fill: Any
) -> Any:
    """The value whose elements are ``x``'s at ``sources`` (row-major flat
    indices), and ``fill`` where a source is negative."""
    x = _as_casadi(ca, x)
    cols = _layout(in_shape)[1]
    rows_out, cols_out = _layout(tuple(sources.shape))
    if sources.size == 0:
        return ca.DM.zeros(rows_out, cols_out)
    filler = _as_casadi(ca, fill) if fill is not None else None

    def element(k: float) -> Any:
        if k < 0:
            return filler
        i, j = divmod(int(k), cols)
        return x[i, j]

    grid = sources.reshape(rows_out, cols_out)
    return ca.vertcat(*(ca.horzcat(*(element(k) for k in row)) for row in grid))


@_register_shaped("pad")
def _pad(ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes) -> list[Any]:
    # Static padding (``jnp.pad`` with a constant, ``jnp.diag``): the operand's
    # elements moved, the padding value between them; negative padding crops.
    in_shape = tuple(shapes.in_avals[0].shape)
    _layout(in_shape)
    config = params["padding_config"]
    sources = _sources(lambda m: jax.lax.pad(m, -1.0, config), in_shape)
    return [_pick(ca, xs[0], in_shape, sources, xs[1])]


@_register_shaped("gather")
def _gather(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    # A gather at indices known at trace time (``jnp.take`` or ``x[idx]`` with
    # a constant index array; jaxonomy's ``Product`` with a divisor) picks
    # elements statically.
    operand, indices = xs
    if not _is_concrete(ca, indices):
        raise CoverageError(
            "gather at a traced index is rejected",
            op="gather[traced]",
            dtype="float64",
            target_family="host",
            suggestion=(
                "index with constants (a Python int or a constant index "
                "array), or rewrite as a plain ``operand[a:b]`` slice."
            ),
        )
    index_aval = shapes.in_avals[1]
    index = np.asarray(indices.full()) if _is_dm(ca, indices) else np.asarray(indices)
    index = index.reshape(index_aval.shape).astype(index_aval.dtype)
    in_shape = tuple(shapes.in_avals[0].shape)
    _layout(in_shape)
    rule = {k: v for k, v in params.items() if k != "fill_value"}

    def moved(marks: Any) -> Any:
        return jax.lax.gather(marks, jnp.asarray(index), fill_value=np.nan, **rule)

    sources = _sources(moved, in_shape)
    if np.isnan(sources).any():
        raise CoverageError(
            f"gather reads outside its operand of shape {in_shape}",
            op="gather[out-of-bounds]",
            dtype="float64",
            target_family="host",
            suggestion="index inside the array; an index out of range is a bug.",
        )
    return [_pick(ca, operand, in_shape, sources, None)]


@_register_shaped("reshape")
def _reshape(
    ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
) -> list[Any]:
    out_shape = tuple(params["new_sizes"])
    return [_reshape_row_major(ca, xs[0], tuple(shapes.in_avals[0].shape), out_shape)]


@_register("transpose")
def _transpose(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    perm = params["permutation"]
    if perm == (1, 0):
        return [xs[0].T]
    if perm == (0,) or perm == (0, 1):
        return [xs[0]]
    raise CoverageError(
        f"transpose with permutation {perm!r} is not supported",
        op="transpose",
        dtype="float64",
        target_family="host",
        suggestion=(
            "only the 2D matrix transpose ``(1, 0)`` and identity "
            "permutations are supported."
        ),
    )


# Linear algebra.
@_register("dot_general")
def _dot_general(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    contracting, batch = params["dimension_numbers"]
    if batch != ((), ()):
        raise CoverageError(
            "batched dot_general is not supported",
            op="dot_general[batched]",
            dtype="float64",
            target_family="host",
            suggestion=(
                "rewrite the call as a non-batched 2D ``@`` or 1D "
                "inner product; batched matmul lands with a tensor type."
            ),
        )
    # CasADi stores every value as a 2D matrix (a JAX rank-1 ``(k,)`` is a
    # k×1 column). Constant operands arrive as numpy arrays and must be lifted
    # to CasADi ``DM`` before ``@`` — numpy's ``__matmul__`` does not defer to
    # CasADi. The left operand's contracting axis then selects the product:
    #
    #   * left contracts axis 1 (``([1], [0])``): standard matmul — 2D×2D or a
    #     matrix·vector (6×6 @ 6×1 → 6×1).
    #   * left contracts axis 0 (``([0], [0])``): the left operand is contracted
    #     on its leading axis — a 1D·1D inner product or vector·matrix. In
    #     CasADi's column convention that is ``aᵀ @ b`` (1×k @ k×n).
    left_contract = tuple(contracting[0])
    a = ca.DM(xs[0]) if isinstance(xs[0], np.ndarray) else xs[0]
    b = ca.DM(xs[1]) if isinstance(xs[1], np.ndarray) else xs[1]
    if left_contract == (0,):
        return [a.T @ b]
    return [a @ b]


# Indexing.
@_register("slice")
def _slice(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    start = params["start_indices"]
    limit = params["limit_indices"]
    strides = params.get("strides")
    if strides is not None and any(s != 1 for s in strides):
        raise CoverageError(
            f"strided slicing (strides={strides!r}) is not supported",
            op="slice[strided]",
            dtype="float64",
            target_family="host",
            suggestion="rewrite without strides; only unit-stride is supported.",
        )
    if len(start) == 1:
        return [xs[0][start[0] : limit[0]]]
    if len(start) == 2:
        return [xs[0][start[0] : limit[0], start[1] : limit[1]]]
    raise CoverageError(
        f"slicing of rank-{len(start)} arrays is not supported",
        op="slice",
        dtype="float64",
        target_family="host",
        suggestion="only rank-1 and rank-2 slicing is supported.",
    )


# ``dynamic_slice`` with literal start indices — the runtime equivalent of
# ``slice`` but expressed as a separate primitive when the source code
# uses ``jax.lax.dynamic_slice`` directly. Traced (non-Literal) start
# indices remain rejected (they would need a CasADi conditional / case
# expression and a dynamic-shape coverage row).
@_register("dynamic_slice")
def _dynamic_slice(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    # xs[0] is the source; xs[1:] are the start indices (one per axis). A
    # start computed from constants (an index held as an array, put through
    # JAX's negative-index check) arrives as a numeric ``DM``.
    operand = xs[0]
    starts = [np.asarray(s.full()).reshape(()) if _is_dm(ca, s) else s for s in xs[1:]]
    sizes = params["slice_sizes"]
    # Only accept literal-integer starts.
    if not all(
        isinstance(s, (int, np.integer))
        or (isinstance(s, np.ndarray) and s.shape == ())
        for s in starts
    ):
        raise CoverageError(
            "dynamic_slice over a traced start index is rejected",
            op="dynamic_slice[traced]",
            dtype="float64",
            target_family="host",
            suggestion=(
                "use ``jax.lax.dynamic_slice`` with literal start indices, "
                "or rewrite as a plain ``operand[a:b]`` slice. The lowering "
                "accepts static-index slicing only (see the "
                "``dynamic_slice[static]`` row in COVERAGE_TABLE)."
            ),
        )
    if len(starts) == 1:
        s0 = int(np.asarray(starts[0]).item())
        n0 = int(sizes[0])
        return [operand[s0 : s0 + n0]]
    if len(starts) == 2:
        s0 = int(np.asarray(starts[0]).item())
        n0 = int(sizes[0])
        s1 = int(np.asarray(starts[1]).item())
        n1 = int(sizes[1])
        return [operand[s0 : s0 + n0, s1 : s1 + n1]]
    raise CoverageError(
        f"rank-{len(starts)} dynamic_slice is not supported",
        op="dynamic_slice",
        dtype="float64",
        target_family="host",
        suggestion="only rank-1 and rank-2 are supported.",
    )


def _is_dm(ca: Any, value: Any) -> bool:
    """A numeric CasADi value (a constant), not a symbolic one."""
    return isinstance(value, ca.DM)


_COMPARISONS: dict[str, Callable[[Any, Any], Any]] = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
}


def _comparison(name: str) -> ShapedHandler:
    """A comparison of values known at trace time, folded to its result.

    jaxonomy's ``Demultiplexer`` indexes with an array, which JAX checks for a
    negative index (``lt``) and selects on (``select_n``); with constant
    operands both fold, and the ``dynamic_slice`` takes a static start. A
    comparison of a traced value is refused: its result is a branch, outside
    the smooth-op subset, and the ``jnp.where`` it feeds is named after it.
    """
    compare = _COMPARISONS[name]

    def handler(
        ca: Any, xs: list[Any], params: dict[str, Any], shapes: _Shapes
    ) -> list[Any]:
        if not all(_is_concrete(ca, x) for x in xs):
            raise CoverageError(
                f"{name!r} compares a traced value: the result is a branch, "
                "outside the OCP lane's smooth-op subset (acados needs smooth "
                "dynamics)",
                op=name,
                dtype="float64",
                target_family="host",
                suggestion=(
                    "a step function built as plain C takes the branch: "
                    "translate(..., lane='step'), as discrete_step and "
                    "build_function lower. In an OCP's dynamics, compare constants "
                    "only, or for a branch on a signal use max/min (jnp.clip, "
                    "jnp.maximum), jnp.abs or a smoothing approximation with a "
                    "named sharpness factor."
                ),
            )
        operands = [
            np.asarray(x.full()).reshape(aval.shape) if _is_dm(ca, x) else np.asarray(x)
            for x, aval in zip(xs, shapes.in_avals)
        ]
        out = np.asarray(compare(*operands)).reshape(shapes.out_avals[0].shape)
        return [out]

    return handler


for _name in _COMPARISONS:
    _register_shaped(_name)(_comparison(_name))


# Static-predicate where folds through here. JAX wraps the operation
# in a ``jit[name=_where]`` containing a ``select_n d a b`` with a
# literal predicate.
@_register("select_n")
def _select_n(ca: Any, xs: list[Any], params: dict[str, Any]) -> list[Any]:
    predicate = xs[0]
    if isinstance(predicate, (bool, np.bool_, np.integer, np.ndarray)):
        # Literal predicate → constant-fold. JAX's select_n is the n-ary
        # form: ``select_n(pred, *cases)`` returns ``cases[int(pred)]``,
        # element by element when the predicate is an array.
        pred = np.asarray(predicate).astype(np.int64)
        cases = xs[1:]
        if pred.size == 1 or bool(np.all(pred == pred.flat[0])):
            return [cases[int(pred.flat[0])]]
        if pred.ndim > 2:
            raise CoverageError(
                "select_n over a rank-3+ predicate is not supported",
                op="select_n[rank-3+]",
                dtype="float64",
                target_family="host",
                suggestion="select over rank 0, 1 or 2 values only.",
            )
        mats = [_as_casadi(ca, c) for c in cases]
        grid = pred.reshape(pred.shape[0], -1) if pred.ndim else pred.reshape(1, 1)
        rows = [
            ca.horzcat(*(mats[int(k)][r, c] for c, k in enumerate(row)))
            for r, row in enumerate(grid)
        ]
        return [ca.vertcat(*rows)]
    raise CoverageError(
        "jnp.where over a traced predicate is rejected",
        op="jnp.where[traced]",
        dtype="float64",
        target_family="host",
        suggestion=(
            "the smooth-op subset excludes traced predicates because "
            "the resulting graph is non-smooth; use a smoothing "
            "approximation (sigmoid with a named sharpness factor) or "
            "restructure the dynamics."
        ),
    )


class _Unknown:
    """The value of an operation that could not be lowered. The walk carries
    it on so that later operations are still checked; nothing downstream of
    it is evaluated."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unknown>"


_UNKNOWN = _Unknown()


def _aval_dtype(var: Any) -> Any:
    """The dtype of a jaxpr variable (its aval is a ShapedArray)."""
    return var.aval.dtype


def _is_concrete(ca: Any, value: Any) -> bool:
    """A value known at trace time (a literal or constant), not symbolic."""
    if isinstance(value, _Unknown):
        return False
    if isinstance(value, ca.DM):
        return True
    return not _is_casadi(ca, value)


def _source_line(eqn: JaxprEqn, fallback: str | None) -> str | None:
    """``path:line`` of the user code JAX recorded for ``eqn``.

    Equations inside a ``jit`` body (``jnp.clip``'s, say) carry no user
    frame; they inherit the line of the call that contains them.
    """
    summary = source_info_util.summarize(eqn.source_info)
    match = re.match(r"^(.*?):(\d+)(?::\d+)?(?: \(.*\))?$", summary)
    if match is None:
        return fallback
    return f"{match.group(1)}:{match.group(2)}"


@dataclass
class _Walk:
    """State shared by one translation walk (and its recursion into
    ``jit`` and control-flow bodies)."""

    ca: Any
    target_family: str
    dtype: str
    primitives_used: set[str]
    failures: list[UnsupportedOp]
    clock: Any = None
    """The tick count's scalar symbol, for a counted step
    (:class:`~jaxility.lowering.SampleClock`): a branch, comparison or
    Boolean of it alone is a sample hit, exact, and lowers."""
    lane: str = "ocp"
    """The lane the function is lowered for: ``"ocp"``, dynamics an OCP's
    solver differentiates (a branch on a traced value is refused: acados needs
    smooth dynamics), or ``"step"``, a step function built as plain C (a branch
    lowers, exactly, as an ``if_else``)."""

    def on_clock(self, value: Any) -> bool:
        """Whether ``value`` is symbolic in the tick count and nothing else."""
        if self.clock is None or not isinstance(value, self.ca.SX):
            return False
        syms = self.ca.symvar(value)
        return bool(syms) and all(self.ca.is_equal(v, self.clock) for v in syms)

    def branch(self, values: list[Any]) -> str | None:
        """How an operation on ``values`` that branches (or makes the predicate
        of one) lowers: ``"sample-hit"`` when its traced values are the tick
        count alone, ``"step"`` in the step lane, otherwise ``None`` (refused)."""
        traced = [v for v in values if not _is_concrete(self.ca, v)]
        if not traced or not all(isinstance(v, self.ca.SX) for v in traced):
            return None  # nothing traced, or downstream of a failure
        if all(self.on_clock(v) for v in traced):
            return "sample-hit"
        return "step" if self.lane == "step" else None

    def fail(self, eqn: JaxprEqn, exc: CoverageError, source: str | None) -> None:
        message = str(exc.args[0]) if exc.args else str(exc)
        self.failures.append(
            UnsupportedOp(
                primitive=eqn.primitive.name,
                op=exc.op,
                source=source,
                message=message,
                suggestion=exc.suggestion,
                row=_row_of(eqn.primitive.name, exc.op),
            )
        )


def _row_of(primitive: str, op: str) -> str:
    """The :data:`~jaxility.lowering.coverage.REFUSAL_ROWS` key a refusal of
    ``primitive`` named ``op`` falls under."""
    if op in REFUSAL_ROWS:
        return op
    if op == "gather[traced]":
        return "dynamic_slice[traced]"
    if primitive == "convert_element_type":
        return "convert_element_type[narrowing]"
    if primitive in _FLOAT_ONLY:
        return f"{primitive}[integer]"
    if primitive in _COMPARISONS:
        return "compare[traced]"
    if not _has_handler(primitive):
        return "primitive[no handler]"
    return "operands[unsupported]"


def _sub_jaxprs(eqn: JaxprEqn) -> Iterator[Jaxpr]:
    for p_name, p_val in eqn.params.items():
        if isinstance(p_val, ClosedJaxpr):
            yield p_val.jaxpr
        elif isinstance(p_val, Jaxpr):
            yield p_val
        elif p_name == "branches" and isinstance(p_val, tuple):
            for branch in p_val:
                if isinstance(branch, ClosedJaxpr):
                    yield branch.jaxpr


def _conform(ca: Any, value: Any, aval: Any, eqn: JaxprEqn) -> Any:
    """Check a handler's result against the JAX shape it stands for.

    A rank-1 result may come back as a row (CasADi has no rank-1 values);
    it is turned into the column every other handler expects. Any other
    mismatch is refused: carried on, CasADi would broadcast it silently.
    """
    if not _is_casadi(ca, value):
        return value
    shape = tuple(aval.shape)
    want = _layout(shape)
    got = (value.size1(), value.size2())
    if got == want:
        return value
    if len(shape) == 1 and got == (1, shape[0]):
        return value.T
    raise CoverageError(
        f"lowering {eqn.primitive.name!r} gave a {got[0]}x{got[1]} value for a "
        f"JAX value of shape {shape}",
        op=f"{eqn.primitive.name}[shape {shape}]",
        dtype="float64",
        target_family="host",
        suggestion=(
            "the handler does not cover this operand layout; restructure the "
            "source or extend the handler (the lowering refuses rather than "
            "carry a mis-shaped value)."
        ),
    )


_LOGICAL = frozenset({"and", "or", "not"})
_ON_CLOCK: dict[str, Callable[..., Any]] = {
    # The operations a sample hit is computed with, on the tick count alone:
    # exact on its integer values, so the branch they feed is the simulation's.
    "lt": lambda ca, x, y: x < y,
    "le": lambda ca, x, y: x <= y,
    "gt": lambda ca, x, y: x > y,
    "ge": lambda ca, x, y: x >= y,
    "eq": lambda ca, x, y: x == y,
    "ne": lambda ca, x, y: x != y,
    "rem": lambda ca, x, y: ca.fmod(x, y),
    "and": lambda ca, x, y: ca.logic_and(x, y),
    "or": lambda ca, x, y: ca.logic_or(x, y),
    "not": lambda ca, x: ca.logic_not(x),
}


SAMPLE_HIT_FORMS = frozenset(
    {
        "cond[sample-hit]",
        "select_n[sample-hit]",
        *(f"{p}[sample-hit]" for p in _ON_CLOCK),
    }
)
"""How :attr:`CasadiFunction.primitives_used` names what a counted step's
sample hits lower to (a branch, a comparison or a Boolean of the tick count)."""

STEP_FORMS = frozenset(
    {
        "cond[step]",
        "select_n[step]",
        "stop_gradient[step]",
        *(f"{p}[step]" for p in _ON_CLOCK),
    }
)
"""How :attr:`CasadiFunction.primitives_used` names a branch on a traced value
lowered in the step lane (the branch, its predicate's comparisons, remainder
and Booleans, and ``stop_gradient``'s identity)."""


def _on_hit(ca: Any, index: Any, cases: list[Any]) -> Any:
    """``cases[index]``, the index a sample hit (clamped, as ``lax.cond`` and
    ``select_n`` clamp it): a CasADi ``if_else`` per case, which takes the
    selected value exactly."""
    vals = [_as_casadi(ca, c) for c in cases]
    out = vals[-1]
    for i in range(len(vals) - 2, -1, -1):
        out = ca.if_else(index <= i, vals[i], out)
    return out


def _walk(
    walk: _Walk,
    eqns: list[JaxprEqn],
    env: dict[Var, Any],
    parent_source: str | None = None,
) -> None:
    ca = walk.ca
    for eqn in eqns:
        prim_name = eqn.primitive.name
        source = _source_line(eqn, parent_source)
        in_vals = [_resolve_var(env, v) for v in eqn.invars]
        unknown = [_UNKNOWN] * len(eqn.outvars)

        if prim_name in ("pjit", "jit"):
            # JAX < 0.5 names this ``jit``; >= 0.5 names it ``pjit``. The
            # boundary is transparent: ``jnp.where`` over a static predicate
            # is a ``jit`` around a ``select_n`` with a literal predicate.
            closed_inner: ClosedJaxpr = eqn.params["jaxpr"]
            inner: Jaxpr = closed_inner.jaxpr
            inner_env: dict[Var, Any] = dict(env)
            for inner_var, in_val in zip(inner.invars, in_vals):
                inner_env[inner_var] = in_val
            # A jitted function that closes over arrays carries them as the
            # body's own constants.
            for constvar, constval in zip(inner.constvars, closed_inner.consts):
                inner_env[constvar] = np.asarray(constval)
            _walk(walk, list(inner.eqns), inner_env, source)
            out_vals = [_resolve_var(inner_env, v) for v in inner.outvars]
        elif prim_name == "cond" and _is_concrete(ca, in_vals[0]):
            # A constant branch index (``lax.switch`` / ``lax.cond`` on a
            # value known at trace time) selects one branch; it is walked as
            # transparently as a ``jit`` body. Only a traced index is the
            # non-smooth ``lax.cond[traced]``.
            branches = eqn.params["branches"]
            index = int(
                np.clip(int(np.asarray(in_vals[0]).item()), 0, len(branches) - 1)
            )
            branch: ClosedJaxpr = branches[index]
            branch_env: dict[Var, Any] = dict(env)
            for inner_var, in_val in zip(branch.jaxpr.invars, in_vals[1:]):
                branch_env[inner_var] = in_val
            for constvar, constval in zip(branch.jaxpr.constvars, branch.consts):
                branch_env[constvar] = np.asarray(constval)
            walk.primitives_used.add("cond[static]")
            _walk(walk, list(branch.jaxpr.eqns), branch_env, source)
            out_vals = [_resolve_var(branch_env, v) for v in branch.jaxpr.outvars]
        elif prim_name == "cond" and (kind := walk.branch(in_vals[:1])):
            # A branch on a sample hit (a counted step's slower rates), or on any
            # traced value in the step lane: every branch is lowered, as C compiles
            # each, and each output takes the selected branch's value exactly.
            branches = eqn.params["branches"]
            outs = []
            for branch in branches:
                branch_env = dict(env)
                for inner_var, in_val in zip(branch.jaxpr.invars, in_vals[1:]):
                    branch_env[inner_var] = in_val
                for constvar, constval in zip(branch.jaxpr.constvars, branch.consts):
                    branch_env[constvar] = np.asarray(constval)
                _walk(walk, list(branch.jaxpr.eqns), branch_env, source)
                outs.append([_resolve_var(branch_env, v) for v in branch.jaxpr.outvars])
            walk.primitives_used.add(f"cond[{kind}]")
            if any(isinstance(v, _Unknown) for out in outs for v in out):
                out_vals = unknown
            else:
                out_vals = [
                    _on_hit(ca, in_vals[0], [out[j] for out in outs])
                    for j in range(len(eqn.outvars))
                ]
        elif prim_name == "select_n" and (kind := walk.branch(in_vals[:1])):
            walk.primitives_used.add(f"select_n[{kind}]")
            if any(isinstance(v, _Unknown) for v in in_vals[1:]):
                out_vals = unknown
            else:
                out_vals = [_on_hit(ca, in_vals[0], in_vals[1:])]
        elif (
            prim_name in _ON_CLOCK
            and (
                prim_name not in _LOGICAL
                or _dtype_kind(_aval_dtype(eqn.outvars[0])) == "bool"
            )
            and (kind := walk.branch(in_vals))
        ):
            walk.primitives_used.add(f"{prim_name}[{kind}]")
            xs = [_as_casadi(ca, v) for v in in_vals]
            out_vals = [_ON_CLOCK[prim_name](ca, *xs)]
        elif prim_name == "stop_gradient" and walk.lane == "step":
            # The identity on values; only a derivative would see it, and a step
            # function built as C takes none.
            walk.primitives_used.add("stop_gradient[step]")
            out_vals = [in_vals[0]]
        elif prim_name in _REJECTED_PRIMITIVES:
            # Route through the coverage table so the error is consistent
            # with the documented surface (the row's suggestion surfaces).
            try:
                assert_supported(
                    op=_REJECTED_PRIMITIVES[prim_name],
                    dtype=walk.dtype,
                    target_family=walk.target_family,
                )
            except CoverageError as exc:
                walk.fail(eqn, exc, source)
            # The body never runs, but what is inside it is named too.
            for body in _sub_jaxprs(eqn):
                body_env: dict[Var, Any] = {v: _UNKNOWN for v in body.invars}
                body_env.update({v: _UNKNOWN for v in body.constvars})
                _walk(walk, list(body.eqns), body_env, source)
            out_vals = unknown
        elif not _has_handler(prim_name):
            walk.fail(
                eqn,
                CoverageError(
                    f"JAX primitive {prim_name!r} has no lowering handler",
                    op=prim_name,
                    dtype=walk.dtype,
                    target_family=walk.target_family,
                    suggestion=(
                        "the primitive is outside the smooth-op "
                        "subset. Either restructure the source to use only "
                        "supported primitives (see "
                        "``jaxility.lowering.coverage.COVERAGE_TABLE``) or "
                        "register a handler in "
                        "``jaxility.lowering.jax_to_casadi._PRIMITIVE_HANDLERS`` "
                        "with a coverage table row."
                    ),
                ),
                source,
            )
            out_vals = unknown
        elif prim_name == "select_n" and isinstance(in_vals[0], _Unknown):
            # A predicate computed by an operation that does not lower is not
            # a literal: this is a ``jnp.where`` over a traced predicate.
            try:
                where_row = lookup("jnp.where[traced]", walk.dtype, walk.target_family)
                where_hint = where_row.suggestion
            except CoverageError:
                where_hint = "use a smoothing approximation or restructure the source."
            walk.fail(
                eqn,
                CoverageError(
                    "jnp.where over a traced predicate is rejected",
                    op="jnp.where[traced]",
                    dtype=walk.dtype,
                    target_family=walk.target_family,
                    suggestion=where_hint,
                ),
                source,
            )
            out_vals = unknown
        elif any(isinstance(v, _Unknown) for v in in_vals):
            out_vals = unknown  # downstream of a failure: not evaluated
        elif (
            prim_name in _FLOAT_ONLY
            and _dtype_kind(_aval_dtype(eqn.outvars[0])) != "float"
        ):
            int_dtype = np.dtype(_aval_dtype(eqn.outvars[0])).name
            walk.fail(
                eqn,
                CoverageError(
                    f"{prim_name!r} on {int_dtype} operands does not lower: JAX "
                    "rounds the quotient toward zero, the lowering would not.",
                    op=f"{prim_name}[{int_dtype}]",
                    dtype=walk.dtype,
                    target_family=walk.target_family,
                    suggestion=(
                        "divide in floating point, or cast the quotient with "
                        "``.astype(<int type>)`` (which truncates)."
                    ),
                ),
                source,
            )
            out_vals = unknown
        else:
            walk.primitives_used.add(prim_name)
            try:
                if prim_name in _SHAPED_HANDLERS:
                    shapes = _Shapes(
                        in_avals=tuple(v.aval for v in eqn.invars),
                        out_avals=tuple(v.aval for v in eqn.outvars),
                        trace_dtype=walk.dtype,
                    )
                    out_vals = _SHAPED_HANDLERS[prim_name](
                        ca, in_vals, eqn.params, shapes
                    )
                else:
                    out_vals = _PRIMITIVE_HANDLERS[prim_name](ca, in_vals, eqn.params)
                out_vals = [
                    _conform(ca, val, var.aval, eqn)
                    for val, var in zip(out_vals, eqn.outvars)
                ]
            except CoverageError as exc:
                # Handlers raise with placeholder ``dtype`` / ``target_family``
                # coordinates (they have no lowering context); the record
                # carries the op and suggestion, and the walk the real ones.
                walk.fail(eqn, exc, source)
                out_vals = unknown
            except Exception as exc:  # noqa: BLE001 - a handler crash is a refusal
                # A handler that cannot cope with its operands (CasADi
                # rejecting a shape, say) refuses the operation by name rather
                # than escape as a bare ValueError / RuntimeError.
                walk.fail(
                    eqn,
                    CoverageError(
                        f"lowering {prim_name!r} failed: {type(exc).__name__}: {exc}",
                        op=prim_name,
                        dtype=walk.dtype,
                        target_family=walk.target_family,
                        suggestion=(
                            "the handler does not cover these operands; "
                            "restructure the source around this operation."
                        ),
                    ),
                    source,
                )
                out_vals = unknown
        for out_var, out_val in zip(eqn.outvars, out_vals):
            env[out_var] = out_val


# Primitives that are *explicitly* rejected — the coverage table has a
# row for each so the error message matches the documented contract.
#
# Note on ``while`` / ``while_loop``: MJX's constraint solver runs
# under a ``while_loop`` unconditionally (even with no active joint
# limits or contacts). This is the architecturally load-bearing reason
# JAX dynamics emitted by ``jaxterity.Robot.build_system`` cannot flow
# through this translator — see ADR-016. Closed-form per-robot
# dynamics functions (the cartpole zoo entry pattern) is the
# lowering contract.
_FLOAT_ONLY = frozenset({"div"})
"""Primitives whose handler is correct for floats only: integer ``div``
truncates in JAX, which double-precision division does not."""


_REJECTED_PRIMITIVES: dict[str, str] = {
    "cond": "lax.cond[traced]",
    "while": "lax.while_loop",
    "while_loop": "lax.while_loop",
    "scan": "lax.scan",
    "dynamic_update_slice": "dynamic_shape",
}


# ---------------------------------------------------------------------------
# Translator core.
# ---------------------------------------------------------------------------


def lowered_primitives() -> frozenset[str]:
    """What the translator lowers, as :attr:`CasadiFunction.primitives_used`
    names it: every registered handler, ``cond[static]`` (a ``lax.cond``
    with a constant index, walked as its branch), the sample-hit forms
    (:data:`SAMPLE_HIT_FORMS`) a counted step's tick count lowers to, and the
    step lane's branches (:data:`STEP_FORMS`)."""
    return frozenset(
        {
            *_PRIMITIVE_HANDLERS,
            *_SHAPED_HANDLERS,
            "cond[static]",
            *SAMPLE_HIT_FORMS,
            *STEP_FORMS,
        }
    )


# Every real target family's coverage rows follow from the handlers above.
add_lowering_rows(lowered_primitives())


def _resolve_var(env: dict[Var, Any], var: Any) -> Any:
    if isinstance(var, Literal):
        return var.val
    return env[var]


def _build_input_symbols(ca: Any, jaxpr: Jaxpr) -> list[Any]:
    syms: list[Any] = []
    for i, var in enumerate(jaxpr.invars):
        shape = tuple(var.aval.shape)  # type: ignore[attr-defined]
        name = f"in_{i}"
        if len(shape) == 0:
            syms.append(ca.SX.sym(name))
        elif len(shape) == 1:
            syms.append(ca.SX.sym(name, shape[0]))
        elif len(shape) == 2:
            syms.append(ca.SX.sym(name, shape[0], shape[1]))
        else:
            raise CoverageError(
                f"rank-{len(shape)} inputs are not supported",
                op="input",
                dtype="float64",
                target_family="host",
                suggestion=(
                    "flatten or reshape to rank ≤ 2 before calling the "
                    "translator; tensor-rank inputs land with a future "
                    "schema."
                ),
            )
    return syms


def _trace(
    jax_fn: Callable[..., Any],
    in_shapes: tuple[tuple[int, ...], ...],
    dtype: str,
    target_family: str,
    lane: Lane | None = None,
) -> tuple[Any, ClosedJaxpr, list[Any], dict[Var, Any], _Walk]:
    """Trace ``jax_fn`` and walk its jaxpr, collecting every failure."""
    import casadi as ca  # local import — extras guard per PATTERNS §1.2

    if not callable(jax_fn) and hasattr(type(jax_fn), "periodic_events"):
        raise CoverageError(
            f"{type(jax_fn).__name__} is a jaxonomy system, not a function",
            op="jaxonomy-system",
            dtype=dtype,
            target_family=target_family,
            suggestion=(
                "turn a discrete-time block or a discrete subsystem into "
                "a pure step function first: step = "
                "jaxility.lowering.discrete_step(system, input_shapes=...); then "
                "translate(step.fn, in_shapes=step.in_shapes)."
            ),
        )

    if dtype == "float64" and not jax.config.read("jax_enable_x64"):
        # Translation at float64 needs x64 mode enabled or JAX will
        # trace in float32 regardless of input dtype.
        jax.config.update("jax_enable_x64", True)

    sample_dtype = jnp.float64 if dtype == "float64" else jnp.float32
    sample_inputs = [jnp.zeros(shape, dtype=sample_dtype) for shape in in_shapes]
    closed: ClosedJaxpr = jax.make_jaxpr(jax_fn)(*sample_inputs)
    jaxpr = closed.jaxpr

    ca_inputs = _build_input_symbols(ca, jaxpr)
    env: dict[Var, Any] = {}
    for invar, sym in zip(jaxpr.invars, ca_inputs):
        env[invar] = sym
    for constvar, constval in zip(jaxpr.constvars, closed.consts):
        env[constvar] = np.asarray(constval)

    walk = _Walk(
        ca=ca,
        target_family=target_family,
        dtype=dtype,
        primitives_used=set(),
        failures=[],
        lane=lane or getattr(jax_fn, "lane", None) or "ocp",
    )
    if walk.lane not in ("ocp", "step"):
        raise ValueError(f"lane must be 'ocp' or 'step', not {walk.lane!r}")
    tick = getattr(jax_fn, "tick_count", None)
    if tick is not None:
        argument, element = tick
        walk.clock = ca_inputs[argument][element]
    _walk(walk, list(jaxpr.eqns), env)
    locate = getattr(jax_fn, "locate_unsupported", None)
    if walk.failures and callable(locate):
        # A discrete_step of a jaxonomy diagram: name each operation's block.
        walk.failures = list(
            locate(tuple(walk.failures), dtype=dtype, target_family=target_family)
        )
    return ca, closed, ca_inputs, env, walk


def _coverage_error(
    failures: list[UnsupportedOp], *, dtype: str, target_family: str
) -> CoverageError:
    """One error naming every failure; the first keeps the structured fields."""
    first = failures[0]
    # ADR-016: a ``while_loop`` is the MJX signature. It heads
    # the error wherever it sits in the program, so a user translating MJX
    # dynamics sees the architectural answer, not the first missing handler.
    loops = [f for f in failures if f.op == "lax.while_loop"]
    if loops:
        row = lookup("lax.while_loop", dtype, target_family)
        headline = (
            f"the source contains a `lax.while_loop` ({loops[0].primitive!r}) "
            "— translation is rejected. This is the "
            "load-bearing MJX signature: Jaxterity Robot dynamics "
            "exposed via MJX run the constraint solver under a "
            "while_loop unconditionally (ADR-016). Supply closed-form "
            "per-robot dynamics instead."
        )
        op, suggestion = "lax.while_loop", row.suggestion
    elif len(failures) == 1:
        headline, op, suggestion = first.message, first.op, first.suggestion
    else:
        headline, op, suggestion = (
            first.message,
            first.op,
            "each entry of CoverageError.unsupported carries its own "
            f"suggestion; for {first.op!r}: {first.suggestion}",
        )
    if len(failures) == 1 and not loops:
        block = f" in block {first.block}" if first.block else ""
        where = f" (at {first.source})" if first.source else ""
        message = f"{headline}{block}{where}"
    else:
        listing = "; ".join(
            f"{f.op!r}"
            + (f" in block {f.block}" if f.block else "")
            + (f" at {f.source}" if f.source else "")
            for f in failures
        )
        message = f"{headline} {len(failures)} operations do not lower: {listing}."
    return CoverageError(
        message,
        op=op,
        dtype=dtype,
        target_family=target_family,
        suggestion=suggestion,
        unsupported=tuple(failures),
    )


def find_unsupported(
    jax_fn: Callable[..., Any],
    *,
    in_shapes: tuple[tuple[int, ...], ...],
    dtype: PyLiteral["float32", "float64"] = "float64",
    target_family: str = "mock-cortex-a",
    lane: Lane | None = None,
) -> tuple[UnsupportedOp, ...]:
    """List every operation in ``jax_fn`` that :func:`translate` cannot lower.

    Runs the same walk as :func:`translate` without building the CasADi
    Function, so it returns, in program order, exactly the records a
    refused translation carries in :attr:`CoverageError.unsupported`. An
    empty tuple means the function lowers.

    Operations downstream of an unsupported one are not evaluated, but a
    primitive with no handler is still named wherever it sits, including
    inside the bodies of rejected control flow (``lax.cond``,
    ``lax.while_loop``, ``lax.scan``), and so is a ``jnp.where`` whose
    predicate comes from an operation that does not lower. A rejection that
    depends on other values (a strided slice of an unknown value, say) shows
    only once the operation before it is fixed.
    """
    _, _, _, _, walk = _trace(jax_fn, in_shapes, dtype, target_family, lane)
    return tuple(walk.failures)


def translate(
    jax_fn: Callable[..., Any],
    *,
    in_shapes: tuple[tuple[int, ...], ...],
    dtype: PyLiteral["float32", "float64"] = "float64",
    target_family: str = "mock-cortex-a",
    lane: Lane | None = None,
    name: str = "f",
) -> CasadiFunction:
    """Translate a JAX function to a CasADi :class:`~casadi.Function`.

    The translator traces ``jax_fn`` with sample inputs of the given
    ``in_shapes`` to obtain a jaxpr, then walks the jaxpr and emits a
    CasADi expression graph. Every emitted primitive is gated through
    :func:`jaxility.lowering.coverage.assert_supported` so the
    coverage table is the documented authority on what is allowed.

    Args
    ----
    jax_fn : Callable
        The JAX function to translate. Must be pure (no Python side
        effects); the trace uses zero-valued sample inputs of the
        given shapes.
    in_shapes : tuple[tuple[int, ...], ...]
        Shapes of the function's inputs, in argument order. Rank 0, 1,
        or 2 only.
    dtype : "float32" | "float64"
        Precision the trace runs at. ``float64`` recommended (CasADi
        runs in double internally; cross-precision differences show
        up as ULP noise).
    target_family : str
        Target family identifier; routed through the coverage gate.
        Defaults to ``"mock-cortex-a"`` for the mock surface.
    lane : "ocp" | "step" | None
        The lane the function is lowered for. ``"ocp"`` (dynamics an OCP's
        solver differentiates) refuses a branch on a traced value: acados needs
        smooth dynamics. ``"step"`` (a step function built as plain C) lowers
        ``jnp.where``, ``lax.cond`` and ``select_n`` on a traced predicate,
        and the comparisons and Booleans that make it, to CasADi's ``if_else``,
        exactly. ``None`` takes the function's own ``lane`` (a
        :class:`~jaxility.lowering.DiscreteStep`'s is ``"step"``), else
        ``"ocp"``.
    name : str
        Name for the resulting CasADi Function.

    Returns
    -------
    CasadiFunction
        The translated function, the input / output shapes, and the
        audit set of primitives used.

    Raises
    ------
    CoverageError
        When any operation in the jaxpr does not lower. One error names
        them all, with a count and each one's source line;
        :attr:`CoverageError.unsupported` holds the records
        :func:`find_unsupported` returns.
    """
    ca, closed, ca_inputs, env, walk = _trace(
        jax_fn, in_shapes, dtype, target_family, lane
    )
    if walk.failures:
        raise _coverage_error(walk.failures, dtype=dtype, target_family=target_family)
    jaxpr = closed.jaxpr

    ca_outputs = [_as_casadi(ca, _resolve_var(env, v)) for v in jaxpr.outvars]
    # ``aval.shape`` is present on the concrete ShapedArray subclass of
    # AbstractValue that all jaxpr outvars carry — mypy's stricter view
    # of the base type doesn't see it, so we cast through ``Any``.
    output_shapes = tuple(tuple(v.aval.shape) for v in jaxpr.outvars)  # type: ignore[attr-defined]

    fn = ca.Function(name, ca_inputs, ca_outputs)
    return CasadiFunction(
        name=name,
        fn=fn,
        input_shapes=tuple(in_shapes),
        output_shapes=output_shapes,
        primitives_used=frozenset(walk.primitives_used),
        sx_inputs=tuple(ca_inputs),
        sx_outputs=tuple(ca_outputs),
    )
