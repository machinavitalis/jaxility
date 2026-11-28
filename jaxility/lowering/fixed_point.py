# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Fixed-point conversion: a JAX controller as integer-only C.

:func:`to_fixed_point` takes a pure JAX function of float inputs, or a
:class:`~jaxility.lowering.DiscreteStep`, and returns a
:class:`FixedPointController`: the same computation in two's-complement
integers of a stated word length (16 or 32 bits), as C source that needs no
floating-point unit, a bit-accurate Python model of that C, and a bound on
how far its outputs can be from the float controller's.

How the conversion works:

1. The function is traced to a jaxpr at float64 and flattened to scalar
   operations: every element of every intermediate array is its own signal.
   Shape changes (reshape, squeeze, slice, split, concatenate, transpose,
   broadcast) are bookkeeping only, ``jit`` bodies are walked through, a
   constant-index ``cond`` and a constant-predicate ``select_n`` select
   their case, values computed from constants alone are folded, division by
   a constant becomes multiplication by its reciprocal, and ``dot_general``
   becomes products and sums.
2. Range analysis gives every signal a float interval: by interval
   arithmetic from stated input ranges, by evaluating every signal over
   recorded inputs, or the union of both.
3. Every signal gets a signed Q format of its word length: the fewest integer
   bits that cover its range, every other bit fractional. Inputs and outputs
   take the stated word length, or their own (``word_lengths``); an
   intermediate takes the widest word length among the signals it reads.
4. Every operation is computed in an ``int64`` accumulator (exactly, unless
   an operand of a sum or comparison is so much finer than the other that it
   is rounded to the accumulator's scale first) and requantized to its
   result format with the stated rounding (``"nearest"``, ties toward plus
   infinity, or ``"floor"``) and overflow handling (``"saturate"`` or
   ``"wrap"``). Formats are chosen so that no ``int64`` intermediate can
   exceed ``2**62`` whatever integers the inputs hold: the C has no signed
   overflow and shifts no negative value.
5. An error bound is propagated alongside: the input quantization error, the
   error each constant's quantization adds, each rounding, and the float64
   reference's own rounding (a ``2**-52`` relative term per add, subtract and
   multiply), carried through each operation with the magnitudes of its
   operands' ranges (``e_a + e_b`` for a sum, ``|a| e_b + |b| e_a + e_a e_b``
   for a product, ``max(e_a, e_b)`` for max and min). A second propagation
   keeps errors as linear forms in their sources, so that correlated errors
   cancel (``u - clip(u)`` errs by no more than ``u``); each bound reported
   is the smaller of the two.

The bound holds while every float signal stays inside the range the
analysis gave it: always, for stated ranges and inputs inside them; for
recorded ranges, on the recorded inputs (and on any other input whose float
signals stay inside the recorded ranges). Under that premise saturation
never increases the error (a saturated value moves toward the float value,
which lies inside the format), and in ``"wrap"`` mode the formats are
widened until every value, error included, fits, so nothing wraps.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any
from typing import Literal as PyLiteral

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import source_info_util
from jax.extend.core import Jaxpr, JaxprEqn, Literal

from ..errors import CoverageError, FixedPointBoundError
from .discrete import DiscreteStep

__all__ = [
    "FixedPointController",
    "FixedPointReport",
    "QFormat",
    "WordLengthProposal",
    "propose_word_lengths",
    "to_fixed_point",
]

Rounding = PyLiteral["nearest", "floor"]
Overflow = PyLiteral["saturate", "wrap"]

WORD_LENGTHS: tuple[int, ...] = (16, 32)
"""The word lengths :func:`to_fixed_point` converts to."""

_ROUNDINGS = ("nearest", "floor")
_OVERFLOWS = ("saturate", "wrap")

_ACC_LIMIT = 1 << 62
"""Bound on every ``int64`` value the generated C computes: an accumulator, a
rounding step or a scaled operand. Twice it still fits, so nothing overflows."""

_ALIGN_LIMIT = 1 << 61
"""Bound on one aligned operand of a sum or a comparison (two of them stay
within ``_ACC_LIMIT``)."""

_F64_UNIT = 2.0**-52
"""Relative rounding of one float64 operation, generously (the unit roundoff
is ``2**-53``), charged to the bound for the float reference's own rounding."""

_SAFE_SHIFT = 63
"""Largest shift the generated C passes to its floor-shift helper; a larger
one gives the same result on any value below ``2**63`` in magnitude."""

_HEADROOM_ROUNDS = 128
"""Most widening rounds ``"wrap"`` mode makes before giving up."""

_C_KEYWORDS = frozenset(
    """auto break case char const continue default do double else enum extern
    float for goto if inline int long register restrict return short signed
    sizeof static struct switch typedef union unsigned void volatile while
    _Bool _Complex _Imaginary main""".split()
)


# ---------------------------------------------------------------------------
# Public data types.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QFormat:
    """A signed two's-complement fixed-point format.

    A raw ``word_length``-bit integer ``q`` stands for ``q * 2**-frac_bits``.
    One bit is the sign, ``int_bits`` the integer part and ``frac_bits`` the
    fraction: ``1 + int_bits + frac_bits == word_length``. ``int_bits`` is
    negative for a signal below one half in magnitude (it then has more
    fractional bits than the word below its sign), ``frac_bits`` negative for
    a signal above ``2**(word_length - 1)``. ``str()`` gives the usual
    ``"Q<int_bits>.<frac_bits>"`` form, e.g. ``"Q3.12"``.
    """

    word_length: int
    int_bits: int
    frac_bits: int

    def __post_init__(self) -> None:
        if 1 + self.int_bits + self.frac_bits != self.word_length:
            raise CoverageError(
                f"a Q{self.int_bits}.{self.frac_bits} format does not fill a "
                f"{self.word_length}-bit word",
                op="fixed-point[format]",
                dtype=f"int{self.word_length}",
                target_family="fixed-point",
                suggestion="use 1 + int_bits + frac_bits == word_length.",
            )

    def __str__(self) -> str:
        return f"Q{self.int_bits}.{self.frac_bits}"

    @property
    def min_raw(self) -> int:
        """The most negative raw integer, ``-2**(word_length - 1)``."""
        return -(1 << (self.word_length - 1))

    @property
    def max_raw(self) -> int:
        """The largest raw integer, ``2**(word_length - 1) - 1``."""
        return (1 << (self.word_length - 1)) - 1

    @property
    def lsb(self) -> float:
        """The value of one raw step, ``2**-frac_bits``."""
        return math.ldexp(1.0, -self.frac_bits)

    @property
    def min_value(self) -> float:
        """The most negative representable value."""
        return math.ldexp(float(self.min_raw), -self.frac_bits)

    @property
    def max_value(self) -> float:
        """The largest representable value."""
        return math.ldexp(float(self.max_raw), -self.frac_bits)

    @property
    def ctype(self) -> str:
        """The C integer type of a raw value, ``int16_t`` or ``int32_t``."""
        return f"int{self.word_length}_t"


@dataclass(frozen=True)
class FixedPointReport:
    """What a fixed-point conversion chose and what it guarantees."""

    word_length: int
    """The default word length, 16 or 32; each format in :attr:`formats`
    carries its signal's own (``QFormat.word_length``)."""

    rounding: str
    """``"nearest"`` (ties toward plus infinity) or ``"floor"``."""

    overflow: str
    """``"saturate"`` or ``"wrap"``."""

    formats: dict[str, QFormat]
    """The Q format of every signal by name: the inputs, the intermediates
    ``t<k>`` (as the generated C names them) and the outputs. An input or
    output array has one format for all its elements."""

    ranges: dict[str, tuple[float, float]]
    """The float range the analysis gave every signal, by the same names."""

    step_bound: tuple[float, ...]
    """Per output, a bound on ``|fixed - float|`` over its elements for one
    step: each input quantized from a float inside its range, every operation
    rounded as stated."""


@dataclass(frozen=True)
class _Operand:
    """One operand of a generated operation, as the C and the model read it."""

    src: str
    """``"in"`` (an input element), ``"t"`` (an intermediate) or ``"const"``."""

    index: tuple[int, ...] = ()
    """``(input, element)`` for ``"in"``, ``(k,)`` for ``"t"``."""

    value: int = 0
    """The raw literal of a constant."""

    pre_shift: int = 0
    """A rounded right shift applied first: a finer operand brought to a
    coarser accumulator scale."""

    scale: int = 0
    """A left scaling (multiplication by ``2**scale``) applied next."""

    mag: float = 0.0
    """A bound on the magnitude of the float value the operand stands for."""

    err: float = 0.0
    """Error the operand adds on its own: a constant's quantization or the
    rounding of :attr:`pre_shift`."""

    real: float = 0.0
    """The value a constant's literal stands for (its quantized value)."""


@dataclass(frozen=True)
class _Instr:
    """One generated operation: an intermediate or one output element."""

    kind: str
    """``add``, ``sub``, ``mul``, ``neg``, ``abs``, ``max``, ``min`` or ``copy``."""

    operands: tuple[_Operand, ...]
    shift: int
    """Accumulator fraction bits minus result fraction bits: positive is a
    rounded right shift, negative an exact left scaling."""

    clamp: bool
    """Whether overflow handling can change the value (otherwise a plain cast)."""

    fmt: QFormat
    lo: float
    hi: float
    """The float range of the value."""

    delta: float
    """Error the operation adds: its requantization rounding and the float64
    reference's own rounding."""

    key: tuple[Any, ...]
    """What ``"wrap"`` mode widens when this value lacks headroom."""


@dataclass(frozen=True)
class _Program:
    word_length: int
    rounding: str
    overflow: str
    input_formats: tuple[QFormat, ...]
    output_formats: tuple[QFormat, ...]
    temps: tuple[_Instr, ...]
    outputs: tuple[tuple[_Instr, ...], ...]


@dataclass(frozen=True, eq=False)
class FixedPointController:
    """A controller converted to fixed point by :func:`to_fixed_point`.

    :attr:`c_source` is the integer-only C; :meth:`step_int` is its
    bit-accurate Python model; calling the controller quantizes float
    inputs, runs :meth:`step_int` and dequantizes the outputs.
    """

    name: str
    """The C function's name."""

    c_source: str
    """The generated C: one function ``void <name>(const int<W>_t *in0, ...,
    int<W>_t *out0, ...)``, one pointer per input then per output, each typed
    by its signal's word length (``int16_t`` or ``int32_t``) and pointing to
    the array's elements in row-major order (a scalar is one element), every
    element in its signal's Q format. Outputs are written after every input
    is read, so a state output may share its input's buffer. It includes only
    ``<stdint.h>`` and uses integer arithmetic only."""

    report: FixedPointReport
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    input_formats: tuple[QFormat, ...]
    output_formats: tuple[QFormat, ...]
    feedback: dict[int, int]
    """Outputs fed back as inputs (output index to input index): each such
    output has its input's format, so its raw value is the next step's raw
    input unchanged."""

    _program: _Program = field(repr=False)
    _out_tree: Any = field(repr=False)

    # -- quantization ------------------------------------------------------

    def quantize_input(self, index: int, value: Any) -> np.ndarray:
        """Raw integers of input ``index`` for a float ``value``: scaled,
        rounded and saturated (or wrapped) as stated."""
        fmt = self.input_formats[index]
        flat = _as_floats(value, self.input_shapes[index], self.input_names[index])
        raws = [
            _quantize(x, fmt, self.report.rounding, self.report.overflow) for x in flat
        ]
        return np.asarray(raws, dtype=_np_int(fmt.word_length)).reshape(
            self.input_shapes[index]
        )

    def dequantize_output(self, index: int, raw: Any) -> np.ndarray:
        """The float values raw integers of output ``index`` stand for."""
        fmt = self.output_formats[index]
        ints = _as_ints(raw, self.output_shapes[index], self.output_names[index], fmt)
        return np.asarray(
            [math.ldexp(float(q), -fmt.frac_bits) for q in ints], dtype=np.float64
        ).reshape(self.output_shapes[index])

    # -- evaluation --------------------------------------------------------

    def step_int(self, *raw_inputs: Any) -> Any:
        """One step on raw integers, exactly as the generated C computes it.

        Takes one integer array per input (its shape, its format) and returns
        the raw outputs as ``int16`` / ``int32`` arrays, structured like the
        source function's result (one array, or a tuple of them).
        """
        prog = self._program
        if len(raw_inputs) != len(self.input_shapes):
            raise _refuse(
                f"step_int takes {len(self.input_shapes)} inputs, got "
                f"{len(raw_inputs)}",
                "fixed-point[inputs]",
                "pass one integer array per input.",
                prog.word_length,
            )
        ins = [
            _as_ints(v, shape, name, fmt)
            for v, shape, name, fmt in zip(
                raw_inputs, self.input_shapes, self.input_names, self.input_formats
            )
        ]
        outs = _run(prog, ins)
        arrays = [
            np.asarray(vals, dtype=_np_int(fmt.word_length)).reshape(shape)
            for vals, shape, fmt in zip(outs, self.output_shapes, self.output_formats)
        ]
        return jax.tree_util.tree_unflatten(self._out_tree, arrays)

    def __call__(self, *inputs: Any) -> Any:
        """Quantize float inputs, run :meth:`step_int`, dequantize the outputs."""
        if len(inputs) != len(self.input_shapes):
            raise _refuse(
                f"the controller takes {len(self.input_shapes)} inputs, got "
                f"{len(inputs)}",
                "fixed-point[inputs]",
                "pass one float array per input.",
                self._program.word_length,
            )
        raws = [self.quantize_input(i, x) for i, x in enumerate(inputs)]
        leaves = jax.tree_util.tree_leaves(self.step_int(*raws))
        floats = [self.dequantize_output(o, r) for o, r in enumerate(leaves)]
        return jax.tree_util.tree_unflatten(self._out_tree, floats)

    # -- error bounds ------------------------------------------------------

    def error_bound_over(
        self, n_steps: int, feedback: Mapping[int, int] | None = None
    ) -> tuple[float, ...]:
        """Per output, a bound on ``|fixed - float|`` at every step of a run.

        The fixed-point and float controllers run ``n_steps`` steps side by
        side; ``feedback`` maps an output index to the input index it feeds
        at the next step (defaults to :attr:`feedback`, the state of a step
        function). Every other input is quantized afresh each step. The error
        a fed-back output carries becomes its input's error at the next step
        (plus its requantization when the two formats differ), and the
        propagation is iterated element by element. Where every operation
        from the state to a fed-back output is linear in it and keeps inside
        its format (a state-space controller, an observer, a filter), the
        state's error is also carried by the loop's own map across steps
        (``e' = J e + f``, ``J`` the quantized coefficients'), so a loop that
        contracts, even one whose elements feed each other, is bounded by
        about what a sequence of roundings can drive it to, and each bound is
        the tighter of the two. The result bounds each
        output at every one of the ``n_steps`` steps, provided the float run
        keeps every signal inside its analyzed range. In ``"wrap"`` mode a
        bound is ``inf`` once the accumulated error could push a value past
        its format.
        """
        worst: tuple[float, ...] = ()
        for worst in self._running_bounds(n_steps, feedback):
            pass
        return worst

    def _running_bounds(
        self,
        n_steps: int,
        feedback: Mapping[int, int] | None = None,
        *,
        across_steps: bool = True,
    ) -> Iterator[tuple[float, ...]]:
        """:meth:`error_bound_over` after each of ``n_steps`` steps, in turn.

        With ``across_steps`` (the default), a loop whose state is linear
        between steps is also bounded by its own map (:class:`_LinearLoop`),
        and each bound is the tighter of the two; without, the state is
        carried element by element only.
        """
        prog = self._program
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise _refuse(
                f"n_steps must be a positive integer, got {n_steps!r}",
                "fixed-point[n_steps]",
                "pass the number of steps the controller runs.",
                prog.word_length,
            )
        loop = (
            self.feedback
            if feedback is None
            else _check_feedback(
                feedback, self.input_shapes, self.output_shapes, prog.word_length
            )
        )
        fresh = [
            [_rounding_error(fmt.frac_bits, prog.rounding)] * math.prod(shape)
            for fmt, shape in zip(prog.input_formats, self.input_shapes)
        ]
        in_err = [list(e) for e in fresh]
        worst = [0.0] * len(self.output_shapes)
        wrapped = tuple(math.inf for _ in worst)
        lin = _linear_loop(prog, loop) if across_steps and loop else None
        if lin is not None:
            # What a step adds to the state's error whatever the state's own
            # error is: the step's bound with the state exact, plus the
            # coefficient slack on the state's share and the requantization.
            zeroed = [list(e) for e in fresh]
            for _, i in lin.pairs:
                zeroed[i] = [0.0] * len(zeroed[i])
            _, added, _ = _bounds(prog, zeroed)
            slack = _affine_slack(prog, sum(len(e) for e in fresh))
            extras = {
                o: _requant_error(
                    prog.output_formats[o], prog.input_formats[i], prog.rounding
                )
                for o, i in lin.pairs
            }
            instrs = [*prog.temps, *(ins for out in prog.outputs for ins in out)]
            boxes = [np.array([e for _, i in lin.pairs for e in fresh[i]])]
            added_max = np.zeros_like(boxes[0])
            in_norm = math.inf  # |e_k|_P, carried by a loop with a norm
        for k in range(n_steps):
            t_err, o_err, roomy = _bounds(prog, in_err)
            if prog.overflow == "wrap" and not roomy:
                yield from (wrapped for _ in range(k, n_steps))
                return
            if lin is not None:
                errs = [*t_err, *(e for es in o_err for e in es)]
                if not all(
                    _fits(ins, e)
                    for ins, e, dep in zip(instrs, errs, lin.dependent)
                    if dep
                ):
                    lin = None  # saturation could scale the state's error
            ahead: dict[int, list[float]] = {}
            if lin is not None:
                _, o_mag = _propagate(prog, in_err)
                step = np.array(
                    [
                        _up(_up(added[o][j] + slack * o_mag[o][j]) + extras[o])
                        for o, _ in lin.pairs
                        for j in range(len(o_err[o]))
                    ]
                )
                added_max = np.maximum(added_max, step)
                n_state = len(added_max)
                if lin.norm is not None:
                    # |e_{k+1}|_P <= rho |e_k|_P + |f_k|_P, each element of
                    # e at most |e|_P / sqrt(mu) and |f|_P <= sqrt(big) |f|_2;
                    # the state's last box tightens |e_k|_P too.
                    rho, mu, big = lin.norm
                    root = math.sqrt(big)
                    last = _up(root * math.sqrt(float(np.sum(boxes[-1] ** 2))))
                    held = min(in_norm, _up(last * (1 + 4 * n_state * _F64_UNIT)))
                    f_p = _up(root * math.sqrt(float(np.sum(step**2))))
                    in_norm = _up(_up(rho * held) + f_p)
                    each = _up(in_norm / math.sqrt(mu))
                    nxt = np.full(n_state, each)
                else:
                    if k + 1 <= lin.m:
                        start, power = boxes[0], lin.powers[k + 1]
                        tail = lin.sums[k + 1]
                    else:
                        start, power = boxes[k + 1 - lin.m], lin.powers[lin.m]
                        tail = lin.sums[lin.m]
                    nxt = _lifted(power @ start + tail @ added_max, 2 * n_state)
                pos = 0
                for o, _ in lin.pairs:
                    size = len(o_err[o])
                    ahead[o] = [float(v) for v in nxt[pos : pos + size]]
                    pos += size
            raw = [list(e) for e in o_err]
            for o, nxt_o in ahead.items():
                o_err[o] = [min(e, _up(v + extras[o])) for e, v in zip(o_err[o], nxt_o)]
            worst = [max(w, max(e, default=0.0)) for w, e in zip(worst, o_err)]
            in_err = [list(e) for e in fresh]
            for o, i in loop.items():
                src, dst = prog.output_formats[o], prog.input_formats[i]
                extra = _requant_error(src, dst, prog.rounding)
                in_err[i] = [_up(e + extra) for e in raw[o]]
                if o in ahead:
                    in_err[i] = [min(e, v) for e, v in zip(in_err[i], ahead[o])]
                lo, hi = self.report.ranges[self.output_names[o]]
                reach = max(in_err[i], default=0.0)
                if prog.overflow == "wrap" and (
                    lo - reach < dst.min_value or hi + reach > dst.max_value
                ):
                    # Requantized into its input's format, the output could wrap.
                    yield from (wrapped for _ in range(k, n_steps))
                    return
            if lin is not None:
                boxes.append(np.array([e for _, i in lin.pairs for e in in_err[i]]))
            yield tuple(worst)

    # -- provenance --------------------------------------------------------

    def manifest_entries(self) -> dict[str, str]:
        """The formats of the C interface, for the build manifest.

        One entry per input and output, keyed ``"fixed-point:<signal>"``,
        valued ``"<Q format>/int<W>/<rounding>/<overflow>"`` with the
        signal's own word length ``W``. A signal with no elements (the state
        of a stateless step) has no format and no entry.
        """
        rep = self.report
        tag = f"{rep.rounding}/{rep.overflow}"
        entries: dict[str, str] = {}
        for name, fmt, shape in zip(
            (*self.input_names, *self.output_names),
            (*self.input_formats, *self.output_formats),
            (*self.input_shapes, *self.output_shapes),
        ):
            if math.prod(shape) == 0:
                continue
            entries[f"fixed-point:{name}"] = f"{fmt}/int{fmt.word_length}/{tag}"
        return entries


# ---------------------------------------------------------------------------
# Errors and small numeric helpers.
# ---------------------------------------------------------------------------


def _refuse(message: str, op: str, suggestion: str, word_length: int) -> CoverageError:
    return CoverageError(
        message,
        op=op,
        dtype=f"int{word_length}",
        target_family="fixed-point",
        suggestion=suggestion,
    )


_UNSUPPORTED_HINT = (
    "the fixed-point conversion covers add, sub, mul, neg, abs, max and min "
    "(jnp.clip), division by a constant, integer powers, dot products, static "
    "reshapes, slices and concatenation, and a constant-index cond or where. "
    "Rewrite this operation with those (a piecewise-linear approximation, say) "
    "or keep the controller in floating point."
)


def _np_int(word_length: int) -> Any:
    return np.int16 if word_length == 16 else np.int32


def _up(x: float) -> float:
    """The next float up: an upper bound on a rounded-to-nearest result."""
    return math.nextafter(x, math.inf)


def _frac_up(value: Fraction) -> float:
    """The smallest float at or above an exact rational."""
    f = float(value)
    if Fraction(f) < value:
        f = math.nextafter(f, math.inf)
    return f


def _round_nearest(value: Fraction) -> int:
    """Round to the nearest integer, ties toward plus infinity."""
    return math.floor(value + Fraction(1, 2))


def _pow2(exponent: int) -> Fraction:
    return Fraction(2) ** exponent


def _rshift(value: int, shift: int, rounding: str) -> int:
    """``value / 2**shift`` rounded as stated (``shift >= 1``), on Python ints."""
    if rounding == "floor":
        return value >> shift
    return ((value >> (shift - 1)) + 1) >> 1


def _requant(value: int, shift: int, rounding: str) -> int:
    if shift > 0:
        return _rshift(value, shift, rounding)
    if shift < 0:
        return value << -shift
    return value


def _overflow(value: int, word_length: int, overflow: str) -> int:
    half = 1 << (word_length - 1)
    if overflow == "saturate":
        return min(max(value, -half), half - 1)
    return ((value + half) % (2 * half)) - half


def _rounding_error(frac_bits: int, rounding: str) -> float:
    """Bound on one rounding to ``frac_bits`` fractional bits."""
    if rounding == "nearest":
        return math.ldexp(1.0, -frac_bits - 1)
    return math.ldexp(1.0, -frac_bits)


def _requant_error(src: QFormat, dst: QFormat, rounding: str) -> float:
    if src.frac_bits > dst.frac_bits:
        return _rounding_error(dst.frac_bits, rounding)
    return 0.0


def _quantize(x: float, fmt: QFormat, rounding: str, overflow: str) -> int:
    if not math.isfinite(x):
        raise _refuse(
            f"cannot quantize the non-finite value {x!r}",
            "fixed-point[quantize]",
            "pass finite inputs.",
            fmt.word_length,
        )
    scaled = Fraction(x) * _pow2(fmt.frac_bits)
    raw = _round_nearest(scaled) if rounding == "nearest" else math.floor(scaled)
    return _overflow(raw, fmt.word_length, overflow)


def _int_bits_for(lo: float, hi: float, word_length: int) -> int:
    """The fewest integer bits whose format of ``word_length`` covers [lo, hi]."""
    floor_bits = -2 * word_length
    magnitude = max(-lo, hi, 0.0)
    if magnitude == 0.0:
        return floor_bits
    bits = max(floor_bits, math.frexp(magnitude)[1] - 1)
    while not (
        -math.ldexp(1.0, bits) <= lo
        and hi <= math.ldexp(1.0, bits) - math.ldexp(1.0, bits - word_length + 1)
    ):
        bits += 1
    return bits


def _format_for(lo: float, hi: float, word_length: int, extra: int = 0) -> QFormat:
    int_bits = _int_bits_for(lo, hi, word_length) + extra
    return QFormat(word_length, int_bits, word_length - 1 - int_bits)


def _headroom_bits(magnitude: int) -> int:
    """The largest ``k >= 0`` with ``magnitude * 2**k <= _ACC_LIMIT``."""
    if magnitude == 0:
        return 62
    k = 0
    while (magnitude << (k + 1)) <= _ACC_LIMIT:
        k += 1
    return k


def _const_cap(exact: Fraction) -> int:
    """The finest scale at which a constant's literal stays within
    ``_ALIGN_LIMIT``."""
    if exact == 0:
        return 1 << 16
    return 61 - math.frexp(float(abs(exact)))[1]


def _as_floats(value: Any, shape: tuple[int, ...], name: str) -> list[float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size != math.prod(shape):
        raise CoverageError(
            f"input {name!r} has shape {shape}, got a value of shape {arr.shape}",
            op="fixed-point[inputs]",
            dtype="float64",
            target_family="fixed-point",
            suggestion="pass each input with the shape it was converted with.",
        )
    return [float(x) for x in arr.reshape(-1)]


def _as_ints(value: Any, shape: tuple[int, ...], name: str, fmt: QFormat) -> list[int]:
    arr = np.asarray(value)
    if arr.size != math.prod(shape):
        raise _refuse(
            f"{name!r} has shape {shape}, got a value of shape {arr.shape}",
            "fixed-point[inputs]",
            "pass each array with the shape it was converted with.",
            fmt.word_length,
        )
    ints: list[int] = []
    for v in arr.reshape(-1).tolist():
        q = int(v)
        if q != v or not fmt.min_raw <= q <= fmt.max_raw:
            raise _refuse(
                f"{name!r} holds {v!r}, not a {fmt.word_length}-bit integer",
                "fixed-point[inputs]",
                "pass raw integers of the word length (quantize_input makes them).",
                fmt.word_length,
            )
        ints.append(q)
    return ints


# ---------------------------------------------------------------------------
# The scalar graph: every element of every value is a signal or a constant.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ref:
    """A scalar signal: an index into :attr:`_Graph.nodes`."""

    id: int


@dataclass(frozen=True)
class _Const:
    """A constant operand: the float64 value the reference computes with, and
    the exact value the bound measures against (``1/c`` for a division)."""

    value: float
    exact: Fraction


@dataclass(frozen=True)
class _Node:
    kind: str
    """``in``, ``add``, ``sub``, ``mul``, ``neg``, ``abs``, ``max`` or ``min``."""

    args: tuple[Any, ...]
    """``(input, element)`` for ``in``; otherwise node ids and :class:`_Const`."""


def _is_signal(value: Any) -> bool:
    return isinstance(value, _Ref)


def _has_signal(arr: np.ndarray) -> bool:
    return any(isinstance(v, _Ref) for v in arr.flat)


def _is_value(value: Any, target: float) -> bool:
    return not _is_signal(value) and float(value) == target


class _Graph:
    """Builds the scalar graph, folding constants and hash-consing nodes."""

    def __init__(self, word_length: int) -> None:
        self.word_length = word_length
        self.nodes: list[_Node] = []
        self._index: dict[tuple[Any, ...], int] = {}

    def _node(self, kind: str, args: tuple[Any, ...]) -> _Ref:
        key = (kind, args)
        idx = self._index.get(key)
        if idx is None:
            idx = len(self.nodes)
            self.nodes.append(_Node(kind, args))
            self._index[key] = idx
        return _Ref(idx)

    def _arg(self, value: Any, prim: str) -> Any:
        if isinstance(value, _Ref):
            return value.id
        c = float(value)
        if not math.isfinite(c):
            raise _refuse(
                f"{prim!r} has the non-finite constant {c!r}",
                f"fixed-point[{prim}]",
                "use finite constants.",
                self.word_length,
            )
        return _Const(c, Fraction(c))

    def input(self, index: int, element: int) -> _Ref:
        return self._node("in", (index, element))

    def add(self, a: Any, b: Any, prim: str = "add") -> Any:
        if not _is_signal(a) and not _is_signal(b):
            return float(np.float64(a) + np.float64(b))
        if _is_value(b, 0.0):
            return a
        if _is_value(a, 0.0):
            return b
        return self._node("add", (self._arg(a, prim), self._arg(b, prim)))

    def sub(self, a: Any, b: Any, prim: str = "sub") -> Any:
        if not _is_signal(a) and not _is_signal(b):
            return float(np.float64(a) - np.float64(b))
        if _is_value(b, 0.0):
            return a
        if _is_value(a, 0.0):
            return self.neg(b, prim)
        if a == b:
            return 0.0
        return self._node("sub", (self._arg(a, prim), self._arg(b, prim)))

    def mul(self, a: Any, b: Any, prim: str = "mul") -> Any:
        if not _is_signal(a) and not _is_signal(b):
            return float(np.float64(a) * np.float64(b))
        if not _is_signal(a):
            a, b = b, a
        if not _is_signal(b):
            c = float(b)
            if c == 0.0:
                return 0.0
            if c == 1.0:
                return a
            if c == -1.0:
                return self.neg(a, prim)
        return self._node("mul", (self._arg(a, prim), self._arg(b, prim)))

    def div(self, a: Any, b: Any, prim: str = "div") -> Any:
        if _is_signal(b):
            raise _refuse(
                "division by a signal does not convert to fixed point",
                f"fixed-point[{prim}]",
                "divide by a constant only (it becomes a multiplication by its "
                "reciprocal), or move the division out of the controller.",
                self.word_length,
            )
        c = float(b)
        if not _is_signal(a):
            return float(np.float64(a) / np.float64(c))
        if c == 0.0 or not math.isfinite(c):
            raise _refuse(
                f"division by the constant {c!r}",
                f"fixed-point[{prim}]",
                "divide by a finite, non-zero constant.",
                self.word_length,
            )
        if c == 1.0:
            return a
        if c == -1.0:
            return self.neg(a, prim)
        inverse = _Const(float(np.float64(1.0) / np.float64(c)), 1 / Fraction(c))
        return self._node("mul", (a.id, inverse))

    def neg(self, a: Any, prim: str = "neg") -> Any:
        if not _is_signal(a):
            return float(-np.float64(a))
        return self._node("neg", (a.id,))

    def abs(self, a: Any, prim: str = "abs") -> Any:
        if not _is_signal(a):
            return float(np.abs(np.float64(a)))
        return self._node("abs", (a.id,))

    def max(self, a: Any, b: Any, prim: str = "max") -> Any:
        if not _is_signal(a) and not _is_signal(b):
            return float(np.maximum(np.float64(a), np.float64(b)))
        if a == b:
            return a
        return self._node("max", (self._arg(a, prim), self._arg(b, prim)))

    def min(self, a: Any, b: Any, prim: str = "min") -> Any:
        if not _is_signal(a) and not _is_signal(b):
            return float(np.minimum(np.float64(a), np.float64(b)))
        if a == b:
            return a
        return self._node("min", (self._arg(a, prim), self._arg(b, prim)))


# ---------------------------------------------------------------------------
# The jaxpr walk.
# ---------------------------------------------------------------------------


def _const_array(value: Any) -> np.ndarray:
    arr = np.asarray(value)
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        out[idx] = arr[idx].item()
    return out


def _read(env: dict[Any, np.ndarray], var: Any) -> np.ndarray:
    if isinstance(var, Literal):
        return _const_array(var.val)
    return env[var]


def _map(fn: Callable[..., Any], *arrays: np.ndarray) -> np.ndarray:
    parts = np.broadcast_arrays(*arrays)
    out = np.empty(parts[0].shape, dtype=object)
    for idx in np.ndindex(out.shape):
        out[idx] = fn(*(p[idx] for p in parts))
    return out


def _source(eqn: JaxprEqn) -> str | None:
    summary = source_info_util.summarize(eqn.source_info)
    match = re.match(r"^(.*?):(\d+)(?::\d+)?(?: \(.*\))?$", summary)
    if match is None:
        return None
    return f"{match.group(1)}:{match.group(2)}"


def _located(exc: CoverageError, where: str | None) -> CoverageError:
    if where is None:
        return exc
    message = str(exc.args[0]) if exc.args else ""
    return CoverageError(
        f"{message} (at {where})",
        op=exc.op,
        dtype=exc.dtype,
        target_family=exc.target_family,
        suggestion=exc.suggestion,
    )


def _numeric(arr: np.ndarray, dtype: Any) -> np.ndarray:
    return np.asarray(arr.tolist(), dtype=dtype)


def _fold(graph: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    """Evaluate an equation whose operands are all constants."""
    name = eqn.primitive.name
    try:
        vals = [
            _numeric(a, v.aval.dtype)  # type: ignore[attr-defined]
            for a, v in zip(ins, eqn.invars)
        ]
        out = eqn.primitive.bind(*vals, **eqn.params)
    except Exception as exc:  # noqa: BLE001 - a failed fold is a refusal
        raise _refuse(
            f"folding the constant {name!r} failed: {type(exc).__name__}: {exc}",
            f"fixed-point[{name}]",
            _UNSUPPORTED_HINT,
            graph.word_length,
        ) from None
    outs = out if eqn.primitive.multiple_results else [out]
    return [_const_array(np.asarray(o)) for o in outs]


Handler = Callable[[_Graph, JaxprEqn, list[np.ndarray]], list[np.ndarray]]
_HANDLERS: dict[str, Handler] = {}


def _handles(*names: str) -> Callable[[Handler], Handler]:
    def deco(fn: Handler) -> Handler:
        for n in names:
            _HANDLERS[n] = fn
        return fn

    return deco


def _binary(method: str) -> Handler:
    def handler(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
        fn = getattr(g, method)
        prim = eqn.primitive.name
        return [_map(lambda a, b: fn(a, b, prim), ins[0], ins[1])]

    return handler


def _unary(method: str) -> Handler:
    def handler(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
        fn = getattr(g, method)
        prim = eqn.primitive.name
        return [_map(lambda a: fn(a, prim), ins[0])]

    return handler


for _name in ("add", "sub", "mul", "div", "max", "min"):
    _HANDLERS[_name] = _binary(_name)
_HANDLERS["add_any"] = _binary("add")
_HANDLERS["neg"] = _unary("neg")
_HANDLERS["abs"] = _unary("abs")


@_handles("copy", "copy_p")
def _identity(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [ins[0]]


@_handles("square")
def _square(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [_map(lambda a: g.mul(a, a, "square"), ins[0])]


@_handles("integer_pow")
def _integer_pow(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    y = int(eqn.params["y"])
    if y < 1 and _has_signal(ins[0]):
        raise _refuse(
            f"integer_pow with exponent {y} does not convert",
            "fixed-point[integer_pow]",
            "use a positive integer power (x**2 is a multiplication); a "
            "negative power divides by a signal.",
            g.word_length,
        )
    if not _has_signal(ins[0]):
        return _fold(g, eqn, ins)

    def power(a: Any) -> Any:
        result = a
        for _ in range(y - 1):
            result = g.mul(result, a, "integer_pow")
        return result

    return [_map(power, ins[0])]


@_handles("clamp")
def _clamp(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    lo, x, hi = ins
    return [_map(lambda a, b, c: g.min(g.max(b, a, "clamp"), c, "clamp"), lo, x, hi)]


@_handles("convert_element_type")
def _convert(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    src = np.dtype(eqn.invars[0].aval.dtype)  # type: ignore[attr-defined]
    dst = np.dtype(eqn.params["new_dtype"])
    if np.issubdtype(src, np.floating) and np.issubdtype(dst, np.floating):
        return [ins[0]]
    if not _has_signal(ins[0]):
        return _fold(g, eqn, ins)
    raise _refuse(
        f"convert_element_type from {src.name} to {dst.name} does not convert; "
        "only a float-to-float cast is a no-op in fixed point",
        "fixed-point[convert_element_type]",
        "keep signals floating point in the source; the conversion picks their "
        "integer formats.",
        g.word_length,
    )


@_handles("select_n")
def _select_n(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    pred, *cases = ins
    if _has_signal(pred):
        raise _refuse(
            "select_n over a predicate computed from signals does not convert",
            "fixed-point[select_n]",
            "only a constant predicate selects at conversion time; express "
            "saturation and switching with jnp.clip / jnp.maximum / jnp.minimum.",
            g.word_length,
        )
    parts = np.broadcast_arrays(pred, *cases)
    out = np.empty(parts[0].shape, dtype=object)
    for idx in np.ndindex(out.shape):
        out[idx] = parts[1 + int(parts[0][idx])][idx]
    return [out]


@_handles("broadcast_in_dim")
def _broadcast_in_dim(
    g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]
) -> list[np.ndarray]:
    shape = tuple(int(s) for s in eqn.params["shape"])
    dims = tuple(eqn.params["broadcast_dimensions"])
    operand = ins[0]
    expanded = [1] * len(shape)
    for k, d in enumerate(dims):
        expanded[d] = operand.shape[k]
    return [np.broadcast_to(operand.reshape(expanded), shape).copy()]


@_handles("reshape")
def _reshape(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    operand = ins[0]
    dims = eqn.params.get("dimensions")
    if dims is not None:
        operand = np.transpose(operand, tuple(dims))
    return [operand.reshape(tuple(eqn.params["new_sizes"]))]


@_handles("squeeze", "expand_dims")
def _squeeze(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [ins[0].reshape(tuple(eqn.outvars[0].aval.shape))]  # type: ignore[attr-defined]


@_handles("slice")
def _slice(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    starts = eqn.params["start_indices"]
    limits = eqn.params["limit_indices"]
    strides = eqn.params.get("strides") or (1,) * len(starts)
    index = tuple(slice(s, e, st) for s, e, st in zip(starts, limits, strides))
    return [ins[0][index]]


@_handles("concatenate")
def _concatenate(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [np.concatenate(ins, axis=int(eqn.params["dimension"]))]


@_handles("split")
def _split(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    sizes = [int(s) for s in eqn.params["sizes"]]
    cuts = list(np.cumsum(sizes)[:-1])
    return list(np.split(ins[0], cuts, axis=int(eqn.params["axis"])))


@_handles("transpose")
def _transpose(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [np.transpose(ins[0], tuple(eqn.params["permutation"]))]


@_handles("rev")
def _rev(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    return [np.flip(ins[0], axis=tuple(eqn.params["dimensions"]))]


@_handles("dot_general")
def _dot_general(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
    (lc, rc), (lb, rb) = eqn.params["dimension_numbers"]
    if tuple(lb) or tuple(rb):
        raise _refuse(
            "batched dot_general does not convert",
            "fixed-point[dot_general]",
            "write the product without batch dimensions (a matrix-vector or "
            "matrix-matrix product).",
            g.word_length,
        )
    a, b = ins
    lc, rc = [int(d) for d in lc], [int(d) for d in rc]
    a_free = [d for d in range(a.ndim) if d not in lc]
    b_free = [d for d in range(b.ndim) if d not in rc]
    depth = math.prod(a.shape[d] for d in lc)
    a_shape = [a.shape[d] for d in a_free]
    b_shape = [b.shape[d] for d in b_free]
    lhs = np.transpose(a, a_free + lc).reshape(math.prod(a_shape), depth)
    rhs = np.transpose(b, rc + b_free).reshape(depth, math.prod(b_shape))
    out = np.empty((lhs.shape[0], rhs.shape[1]), dtype=object)
    for i in range(lhs.shape[0]):
        for j in range(rhs.shape[1]):
            acc: Any = 0.0
            for k in range(depth):
                acc = g.add(
                    acc, g.mul(lhs[i, k], rhs[k, j], "dot_general"), "dot_general"
                )
            out[i, j] = acc
    return [out.reshape(a_shape + b_shape)]


def _reducer(method: str) -> Handler:
    def handler(g: _Graph, eqn: JaxprEqn, ins: list[np.ndarray]) -> list[np.ndarray]:
        prim = eqn.primitive.name
        operand = ins[0]
        axes = [int(d) for d in eqn.params["axes"]]
        keep = [d for d in range(operand.ndim) if d not in axes]
        out_shape = [operand.shape[d] for d in keep]
        depth = math.prod(operand.shape[d] for d in axes)
        if depth == 0:
            raise _refuse(
                f"{prim} over an empty axis",
                f"fixed-point[{prim}]",
                "reduce over non-empty axes.",
                g.word_length,
            )
        rows = np.transpose(operand, keep + axes).reshape(math.prod(out_shape), depth)
        fn = getattr(g, method)
        out = np.empty(rows.shape[0], dtype=object)
        for r in range(rows.shape[0]):
            acc = rows[r, 0]
            for k in range(1, depth):
                acc = fn(acc, rows[r, k], prim)
            out[r] = acc
        return [out.reshape(out_shape)]

    return handler


_HANDLERS["reduce_sum"] = _reducer("add")
_HANDLERS["reduce_max"] = _reducer("max")
_HANDLERS["reduce_min"] = _reducer("min")

_CALLS = ("pjit", "jit", "custom_jvp_call", "custom_vjp_call")


def _walk(
    graph: _Graph,
    jaxpr: Jaxpr,
    consts: Sequence[Any],
    args: Sequence[np.ndarray],
    fallback: str | None,
) -> list[np.ndarray]:
    env: dict[Any, np.ndarray] = {}
    for var, value in zip(jaxpr.constvars, consts):
        env[var] = _const_array(value)
    for var, arg in zip(jaxpr.invars, args):
        env[var] = arg
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        where = _source(eqn) or fallback
        ins = [_read(env, v) for v in eqn.invars]
        if name in _CALLS and ("jaxpr" in eqn.params or "call_jaxpr" in eqn.params):
            body = eqn.params["jaxpr" if "jaxpr" in eqn.params else "call_jaxpr"]
            if isinstance(body, Jaxpr):
                outs = _walk(graph, body, (), ins, where)
            else:
                outs = _walk(graph, body.jaxpr, body.consts, ins, where)
        elif name == "cond":
            if _has_signal(ins[0]):
                raise _located(
                    _refuse(
                        "cond over an index computed from signals does not convert",
                        "fixed-point[cond]",
                        "only a constant branch index selects at conversion "
                        "time; express switching with jnp.clip / jnp.maximum / "
                        "jnp.minimum.",
                        graph.word_length,
                    ),
                    where,
                )
            branches = eqn.params["branches"]
            index = int(np.clip(int(ins[0][()]), 0, len(branches) - 1))
            branch = branches[index]
            outs = _walk(graph, branch.jaxpr, branch.consts, ins[1:], where)
        else:
            try:
                handler = _HANDLERS.get(name)
                if handler is not None:
                    outs = handler(graph, eqn, ins)
                elif not any(_has_signal(a) for a in ins):
                    outs = _fold(graph, eqn, ins)
                else:
                    raise _refuse(
                        f"JAX primitive {name!r} has no fixed-point conversion",
                        f"fixed-point[{name}]",
                        _UNSUPPORTED_HINT,
                        graph.word_length,
                    )
            except CoverageError as exc:
                raise _located(exc, where) from None
        for var, value in zip(eqn.outvars, outs):
            env[var] = value
    return [_read(env, v) for v in jaxpr.outvars]


# ---------------------------------------------------------------------------
# Range analysis.
# ---------------------------------------------------------------------------


def _live(graph: _Graph, outputs: list[list[Any]]) -> list[bool]:
    live = [False] * len(graph.nodes)
    for elems in outputs:
        for e in elems:
            if isinstance(e, _Ref):
                live[e.id] = True
    for nid in range(len(graph.nodes) - 1, -1, -1):
        node = graph.nodes[nid]
        if live[nid] and node.kind != "in":
            for arg in node.args:
                if isinstance(arg, int):
                    live[arg] = True
    return live


def _rounded(exact: Fraction, approx: float, toward: float) -> float:
    """``approx`` moved one step toward ``toward`` if it is not on that side
    of ``exact`` already."""
    if not math.isfinite(approx):
        return approx
    if toward < 0 and Fraction(approx) > exact:
        return math.nextafter(approx, -math.inf)
    if toward > 0 and Fraction(approx) < exact:
        return math.nextafter(approx, math.inf)
    return approx


def _iv_add(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    lo = _rounded(Fraction(a[0]) + Fraction(b[0]), a[0] + b[0], -1)
    hi = _rounded(Fraction(a[1]) + Fraction(b[1]), a[1] + b[1], 1)
    return lo, hi


def _iv_mul(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    corners = [(x, y) for x in a for y in b]
    los = [_rounded(Fraction(x) * Fraction(y), x * y, -1) for x, y in corners]
    his = [_rounded(Fraction(x) * Fraction(y), x * y, 1) for x, y in corners]
    return min(los), max(his)


def _intervals(
    graph: _Graph,
    live: list[bool],
    in_lo: list[np.ndarray],
    in_hi: list[np.ndarray],
) -> list[tuple[float, float] | None]:
    iv: list[tuple[float, float] | None] = [None] * len(graph.nodes)

    def of(arg: Any) -> tuple[float, float]:
        if isinstance(arg, _Const):
            return arg.value, arg.value
        r = iv[arg]
        assert r is not None  # noqa: S101 - nodes precede their users
        return r

    for nid, node in enumerate(graph.nodes):
        if not live[nid]:
            continue
        kind, args = node.kind, node.args
        if kind == "in":
            i, j = args
            iv[nid] = (float(in_lo[i][j]), float(in_hi[i][j]))
        elif kind == "add":
            iv[nid] = _iv_add(of(args[0]), of(args[1]))
        elif kind == "sub":
            b = of(args[1])
            iv[nid] = _iv_add(of(args[0]), (-b[1], -b[0]))
        elif kind == "mul":
            a = of(args[0])
            if args[0] == args[1]:
                sq = _iv_mul(a, a)
                lo = 0.0 if a[0] <= 0.0 <= a[1] else max(sq[0], 0.0)
                iv[nid] = (lo, sq[1])
            else:
                iv[nid] = _iv_mul(a, of(args[1]))
        elif kind == "neg":
            a = of(args[0])
            iv[nid] = (-a[1], -a[0])
        elif kind == "abs":
            a = of(args[0])
            top = max(-a[0], a[1])
            low = 0.0 if a[0] <= 0.0 <= a[1] else min(abs(a[0]), abs(a[1]))
            iv[nid] = (low, top)
        elif kind == "max":
            a, b = of(args[0]), of(args[1])
            iv[nid] = (max(a[0], b[0]), max(a[1], b[1]))
        elif kind == "min":
            a, b = of(args[0]), of(args[1])
            iv[nid] = (min(a[0], b[0]), min(a[1], b[1]))
    return iv


def _recorded_ranges(
    graph: _Graph, live: list[bool], records: list[np.ndarray]
) -> list[tuple[float, float] | None]:
    vals: list[np.ndarray | None] = [None] * len(graph.nodes)

    def of(arg: Any) -> Any:
        if isinstance(arg, _Const):
            return arg.value
        return vals[arg]

    with np.errstate(all="ignore"):
        for nid, node in enumerate(graph.nodes):
            if not live[nid]:
                continue
            kind, args = node.kind, node.args
            if kind == "in":
                vals[nid] = records[args[0]][:, args[1]]
            elif kind == "add":
                vals[nid] = of(args[0]) + of(args[1])
            elif kind == "sub":
                vals[nid] = of(args[0]) - of(args[1])
            elif kind == "mul":
                vals[nid] = of(args[0]) * of(args[1])
            elif kind == "neg":
                vals[nid] = -of(args[0])
            elif kind == "abs":
                vals[nid] = np.abs(of(args[0]))
            elif kind == "max":
                vals[nid] = np.maximum(of(args[0]), of(args[1]))
            elif kind == "min":
                vals[nid] = np.minimum(of(args[0]), of(args[1]))
    ranges: list[tuple[float, float] | None] = []
    for v in vals:
        if v is None:
            ranges.append(None)
            continue
        lo, hi = float(np.min(v)), float(np.max(v))
        # A relative margin covers the reference's own rounding: the recorded
        # run and the float controller may differ in the last bit.
        ranges.append((lo - abs(lo) * 2.0**-50, hi + abs(hi) * 2.0**-50))
    return ranges


# ---------------------------------------------------------------------------
# Formats and the integer program.
# ---------------------------------------------------------------------------


def _mag(r: tuple[float, float]) -> float:
    return max(abs(r[0]), abs(r[1]))


def _trailing_zeros(value: int) -> int:
    return 64 if value == 0 else (value & -value).bit_length() - 1


def _exact_bits(kind: str, operands: list[_Operand]) -> int:
    """How many low bits of the accumulator are always zero: a requantization
    shifting out no more than these rounds nothing."""
    bits = []
    for op in operands:
        zeros = _trailing_zeros(op.value) if op.src == "const" else 0
        bits.append(zeros + op.scale)
    if kind == "mul":
        return sum(bits)
    return min(bits)


def _combine(kind: str, ivs: list[tuple[int, int]]) -> tuple[int, int]:
    a = ivs[0]
    if kind == "copy":
        return a
    if kind == "neg":
        return -a[1], -a[0]
    if kind == "abs":
        low = 0 if a[0] <= 0 <= a[1] else min(abs(a[0]), abs(a[1]))
        return low, max(abs(a[0]), abs(a[1]))
    b = ivs[1]
    if kind == "add":
        return a[0] + b[0], a[1] + b[1]
    if kind == "sub":
        return a[0] - b[1], a[1] - b[0]
    if kind == "mul":
        corners = [x * y for x in a for y in b]
        return min(corners), max(corners)
    if kind == "max":
        return max(a[0], b[0]), max(a[1], b[1])
    return min(a[0], b[0]), min(a[1], b[1])


class _Lowering:
    """Assigns formats and builds the integer program for one conversion."""

    def __init__(
        self,
        graph: _Graph,
        ranges: list[tuple[float, float] | None],
        widths: Mapping[int, int],
        rounding: str,
        overflow: str,
        extra: Mapping[tuple[Any, ...], int],
    ) -> None:
        self.graph = graph
        self.ranges = ranges
        self.widths = widths
        self.rounding = rounding
        self.overflow = overflow
        self.extra = extra
        self.loc: dict[int, tuple[str, tuple[int, ...], QFormat]] = {}
        self.temps: list[_Instr] = []

    def refuse(self, message: str, prim: str, word_length: int) -> CoverageError:
        return _refuse(
            message,
            f"fixed-point[{prim}]",
            "the signal ranges around this operation differ by more than the "
            "64-bit accumulator spans; state tighter or more similar ranges, or "
            "use the other word length.",
            word_length,
        )

    def _signal(self, nid: int) -> tuple[_Operand, QFormat]:
        src, index, fmt = self.loc[nid]
        r = self.ranges[nid]
        assert r is not None  # noqa: S101 - live nodes have ranges
        return _Operand(src, index, mag=_mag(r)), fmt

    def _const_at(self, c: _Const, frac_bits: int) -> tuple[_Operand, tuple[int, int]]:
        raw = _round_nearest(c.exact * _pow2(frac_bits))
        err = _frac_up(abs(Fraction(raw) * _pow2(-frac_bits) - c.exact))
        op = _Operand(
            "const",
            value=raw,
            mag=_frac_up(abs(c.exact)),
            err=err,
            real=float(Fraction(raw) * _pow2(-frac_bits)),
        )
        return op, (raw, raw)

    def _mul_operands(
        self, args: tuple[Any, ...], w: int
    ) -> tuple[list[_Operand], list[tuple[int, int]], int]:
        operands: list[_Operand] = []
        ivs: list[tuple[int, int]] = []
        f_acc = 0
        for arg in args:
            if isinstance(arg, _Const):
                # A gain's literal takes the operation's word length.
                fmt = _format_for(arg.value, arg.value, w)
                op, iv = self._const_at(arg, fmt.frac_bits)
                if not fmt.min_raw <= op.value <= fmt.max_raw:
                    # Rounding up to 2**(W-1): keep the word's largest value.
                    op, iv = self._const_at(arg, fmt.frac_bits - 1)
                    fmt = QFormat(w, fmt.int_bits + 1, fmt.frac_bits - 1)
                operands.append(op)
                ivs.append(iv)
                f_acc += fmt.frac_bits
            else:
                op, fmt = self._signal(arg)
                operands.append(op)
                ivs.append((fmt.min_raw, fmt.max_raw))
                f_acc += fmt.frac_bits
        return operands, ivs, f_acc

    def _aligned_operands(
        self, args: tuple[Any, ...], f_want: int
    ) -> tuple[list[_Operand], list[tuple[int, int]], int]:
        signals = [self._signal(a) for a in args if not isinstance(a, _Const)]
        f_acc = max([fmt.frac_bits for _, fmt in signals] + [f_want])
        # An operand scaled to the accumulator stays within _ALIGN_LIMIT.
        caps = [fmt.frac_bits + 62 - fmt.word_length for _, fmt in signals]
        caps += [_const_cap(a.exact) for a in args if isinstance(a, _Const)]
        f_acc = min([f_acc, *caps])
        operands: list[_Operand] = []
        ivs: list[tuple[int, int]] = []
        for arg in args:
            if isinstance(arg, _Const):
                op, iv = self._const_at(arg, f_acc)
                operands.append(op)
                ivs.append(iv)
                continue
            op, fmt = self._signal(arg)
            lo, hi = fmt.min_raw, fmt.max_raw
            if fmt.frac_bits > f_acc:
                s = fmt.frac_bits - f_acc
                op = _Operand(
                    op.src,
                    op.index,
                    pre_shift=s,
                    mag=op.mag,
                    err=_rounding_error(f_acc, self.rounding),
                )
                ivs.append(
                    (_rshift(lo, s, self.rounding), _rshift(hi, s, self.rounding))
                )
            else:
                k = f_acc - fmt.frac_bits
                op = _Operand(op.src, op.index, scale=k, mag=op.mag)
                ivs.append((lo << k, hi << k))
            operands.append(op)
        return operands, ivs, f_acc

    def _finish(
        self,
        kind: str,
        operands: list[_Operand],
        ivs: list[tuple[int, int]],
        f_acc: int,
        want: QFormat,
        r: tuple[float, float],
        key: tuple[Any, ...],
        prim: str,
        fixed: bool = False,
    ) -> _Instr:
        w = want.word_length
        acc = _combine(kind, ivs)
        top = max(abs(acc[0]), abs(acc[1]))
        if top > _ACC_LIMIT:
            raise self.refuse(f"{prim!r} needs more than 64 bits", prim, w)
        if fixed:
            fmt = want
        else:
            f_out = min(want.frac_bits, f_acc + _headroom_bits(top))
            fmt = QFormat(w, w - 1 - f_out, f_out)
        shift = f_acc - fmt.frac_bits
        res = (
            _requant(acc[0], shift, self.rounding),
            _requant(acc[1], shift, self.rounding),
        )
        if shift < 0 and max(abs(res[0]), abs(res[1])) > _ACC_LIMIT:
            raise self.refuse(f"{prim!r} needs more than 64 bits", prim, w)
        clamp = res[0] < fmt.min_raw or res[1] > fmt.max_raw
        rounds = shift > _exact_bits(kind, operands)
        delta = (
            _rounding_error(fmt.frac_bits, self.rounding)
            if shift > 0 and rounds
            else 0.0
        )
        if kind in ("add", "sub", "mul"):
            delta = _up(delta + _up(_F64_UNIT * _mag(r)))
        return _Instr(
            kind=kind,
            operands=tuple(operands),
            shift=shift,
            clamp=clamp,
            fmt=fmt,
            lo=r[0],
            hi=r[1],
            delta=delta,
            key=key,
        )

    def node(self, nid: int) -> None:
        node = self.graph.nodes[nid]
        r = self.ranges[nid]
        assert r is not None  # noqa: S101 - live nodes have ranges
        key = ("t", nid)
        w = self.widths[nid]
        want = _format_for(r[0], r[1], w, self.extra.get(key, 0))
        kind = node.kind
        if kind == "mul":
            operands, ivs, f_acc = self._mul_operands(node.args, w)
        elif kind in ("add", "sub", "max", "min"):
            operands, ivs, f_acc = self._aligned_operands(node.args, want.frac_bits)
        else:
            op, fmt = self._signal(node.args[0])
            operands, ivs, f_acc = [op], [(fmt.min_raw, fmt.max_raw)], fmt.frac_bits
        instr = self._finish(kind, operands, ivs, f_acc, want, r, key, kind)
        self.loc[nid] = ("t", (len(self.temps),), instr.fmt)
        self.temps.append(instr)

    def output(self, elem: Any, fmt: QFormat, key: tuple[Any, ...]) -> _Instr:
        if isinstance(elem, _Ref):
            op, src_fmt = self._signal(elem.id)
            r = self.ranges[elem.id]
            assert r is not None  # noqa: S101 - live nodes have ranges
            return self._finish(
                "copy",
                [op],
                [(src_fmt.min_raw, src_fmt.max_raw)],
                src_fmt.frac_bits,
                fmt,
                r,
                key,
                "output",
                fixed=True,
            )
        c = float(elem)
        exact = Fraction(c)
        raw = _overflow(
            _round_nearest(exact * _pow2(fmt.frac_bits)), fmt.word_length, "saturate"
        )
        err = _frac_up(abs(Fraction(raw) * _pow2(-fmt.frac_bits) - exact))
        op = _Operand("const", value=raw, mag=abs(c), err=err)
        return _Instr(
            kind="copy",
            operands=(op,),
            shift=0,
            clamp=False,
            fmt=fmt,
            lo=c,
            hi=c,
            delta=0.0,
            key=key,
        )


def _node_widths(
    graph: _Graph, live: list[bool], in_widths: Sequence[int]
) -> dict[int, int]:
    """Each live node's word length: an input's own; an operation's, the
    widest among the signals it reads (constants do not count)."""
    widths: dict[int, int] = {}
    for nid, node in enumerate(graph.nodes):
        if not live[nid]:
            continue
        if node.kind == "in":
            widths[nid] = in_widths[node.args[0]]
        else:
            widths[nid] = max(widths[a] for a in node.args if isinstance(a, int))
    return widths


def _build(
    graph: _Graph,
    live: list[bool],
    ranges: list[tuple[float, float] | None],
    in_lo: list[np.ndarray],
    in_hi: list[np.ndarray],
    outputs: list[list[Any]],
    out_ranges: list[tuple[float, float]],
    feedback: Mapping[int, int],
    in_widths: Sequence[int],
    out_widths: Sequence[int],
    word_length: int,
    rounding: str,
    overflow: str,
    extra: Mapping[tuple[Any, ...], int],
) -> _Program:
    widths = _node_widths(graph, live, in_widths)
    low = _Lowering(graph, ranges, widths, rounding, overflow, extra)
    in_fmts: list[QFormat] = []
    for i in range(len(in_lo)):
        lo = float(np.min(in_lo[i])) if in_lo[i].size else 0.0
        hi = float(np.max(in_hi[i])) if in_hi[i].size else 0.0
        for o, target in feedback.items():
            if target == i:
                lo, hi = min(lo, out_ranges[o][0]), max(hi, out_ranges[o][1])
        in_fmts.append(_format_for(lo, hi, in_widths[i], extra.get(("in", i), 0)))
    for nid, node in enumerate(graph.nodes):
        if not live[nid]:
            continue
        if node.kind == "in":
            i, j = node.args
            low.loc[nid] = ("in", (i, j), in_fmts[i])
        else:
            low.node(nid)
    out_fmts: list[QFormat] = []
    out_instrs: list[tuple[_Instr, ...]] = []
    for o, elems in enumerate(outputs):
        if o in feedback:
            fmt = in_fmts[feedback[o]]
            key: tuple[Any, ...] = ("in", feedback[o])
        else:
            key = ("out", o)
            fmt = _format_for(*out_ranges[o], out_widths[o], extra.get(key, 0))
        out_fmts.append(fmt)
        out_instrs.append(tuple(low.output(e, fmt, key) for e in elems))
    return _Program(
        word_length=word_length,
        rounding=rounding,
        overflow=overflow,
        input_formats=tuple(in_fmts),
        output_formats=tuple(out_fmts),
        temps=tuple(low.temps),
        outputs=tuple(out_instrs),
    )


# ---------------------------------------------------------------------------
# The bit-accurate model and the error propagation.
# ---------------------------------------------------------------------------


def _exec(
    prog: _Program, ins: _Instr, inputs: list[list[int]], temps: list[int]
) -> int:
    vals: list[int] = []
    for op in ins.operands:
        if op.src == "const":
            v = op.value
        elif op.src == "in":
            v = inputs[op.index[0]][op.index[1]]
        else:
            v = temps[op.index[0]]
        if op.pre_shift:
            v = _rshift(v, op.pre_shift, prog.rounding)
        if op.scale:
            v = v << op.scale
        vals.append(v)
    kind = ins.kind
    if kind == "add":
        acc = vals[0] + vals[1]
    elif kind == "sub":
        acc = vals[0] - vals[1]
    elif kind == "mul":
        acc = vals[0] * vals[1]
    elif kind == "neg":
        acc = -vals[0]
    elif kind == "abs":
        acc = abs(vals[0])
    elif kind == "max":
        acc = max(vals[0], vals[1])
    elif kind == "min":
        acc = min(vals[0], vals[1])
    else:
        acc = vals[0]
    out = _requant(acc, ins.shift, prog.rounding)
    if ins.clamp:
        out = _overflow(out, ins.fmt.word_length, prog.overflow)
    return out


def _run(prog: _Program, inputs: list[list[int]]) -> list[list[int]]:
    temps: list[int] = []
    for ins in prog.temps:
        temps.append(_exec(prog, ins, inputs, temps))
    return [[_exec(prog, ins, inputs, temps) for ins in out] for out in prog.outputs]


def _instr_error(ins: _Instr, in_err: list[list[float]], t_err: list[float]) -> float:
    es: list[float] = []
    for op in ins.operands:
        if op.src == "in":
            base = in_err[op.index[0]][op.index[1]]
        elif op.src == "t":
            base = t_err[op.index[0]]
        else:
            base = 0.0
        es.append(_up(base + op.err))
    kind = ins.kind
    if kind in ("add", "sub"):
        e = _up(es[0] + es[1])
    elif kind == "mul":
        ma, mb = ins.operands[0].mag, ins.operands[1].mag
        e = _up(_up(_up(ma * es[1]) + _up(mb * es[0])) + _up(es[0] * es[1]))
    elif kind in ("max", "min"):
        e = max(es)
    else:
        e = es[0]
    return _up(e + ins.delta)


def _propagate(
    prog: _Program, in_err: list[list[float]]
) -> tuple[list[float], list[list[float]]]:
    t_err: list[float] = []
    for ins in prog.temps:
        t_err.append(_instr_error(ins, in_err, t_err))
    o_err = [[_instr_error(ins, in_err, t_err) for ins in out] for out in prog.outputs]
    return t_err, o_err


def _fits(ins: _Instr, err: float) -> bool:
    return ins.lo - err >= ins.fmt.min_value and ins.hi + err <= ins.fmt.max_value


def _reach(ins: _Instr) -> float:
    """The farthest a value in ``ins``'s format is from one in its range.

    Every result lies in its format (an operation whose integer range could
    leave it saturates or wraps), so no error exceeds this, however large
    the errors reaching it: a value analysed at zero (the ``u - clip(u)`` of
    an anti-windup that never saturates) has a format a few least
    significant bits wide.
    """
    return _up(max(ins.fmt.max_value - ins.lo, ins.hi - ins.fmt.min_value))


def _lacking_headroom(
    prog: _Program, t_err: list[float], o_err: list[list[float]]
) -> list[tuple[Any, ...]]:
    keys: list[tuple[Any, ...]] = []
    for ins, e in zip(prog.temps, t_err):
        if not _fits(ins, e) and ins.key not in keys:
            keys.append(ins.key)
    for out, errs in zip(prog.outputs, o_err):
        for ins, e in zip(out, errs):
            if not _fits(ins, e) and ins.key not in keys:
                keys.append(ins.key)
    return keys


_VERTEX_LIMIT = 10
"""Most max/min operations whose selections the affine bound enumerates;
past it each is bounded by magnitude alone."""


def _affine(
    prog: _Program,
    in_err: list[list[float]],
    t_mag: list[float],
    o_mag: list[list[float]],
    exact: list[bool],
) -> tuple[list[float], list[list[float]]]:
    """Bounds from affine error forms: a refinement of :func:`_propagate`.

    The magnitude propagation adds the errors of ``u - clip(u)`` although
    they cancel. Here each error is a linear form in independent error terms
    (each input element's error, each operation's own rounding, each
    constant's quantization), so a difference of correlated signals keeps
    its cancellation. ``max(a, b)`` errs by ``s * e_a + (1 - s) * e_b`` for
    some ``s`` in [0, 1]; the bound is convex in each ``s``, so it is
    maximal at ``s`` in {0, 1}, and every combination is enumerated. What is
    not linear (a product of two signals, ``abs``, a value saturation may
    move) is bounded by magnitude into a remainder. Coefficient rounding is
    covered by a ``2**-50`` relative slack on the magnitude bound, which
    bounds the sum of every path's absolute contribution.

    ``exact`` says, per intermediate then output element, which values a
    valid bound already keeps inside their format, so that saturation cannot
    touch them; every other one is bounded by magnitude.
    """
    sizes = [len(e) for e in in_err]
    in_off = [sum(sizes[:i]) for i in range(len(sizes))]
    instrs = [*prog.temps, *(ins for out in prog.outputs for ins in out)]
    mags = [*t_mag, *(e for errs in o_mag for e in errs)]
    offsets: list[int] = []
    n_sym = sum(sizes)
    for ins in instrs:
        offsets.append(n_sym)
        n_sym += 1 + len(ins.operands)
    gamma = (len(instrs) + n_sym + 8) * 2.0**-50
    choices = [k for k, ins in enumerate(prog.temps) if ins.kind in ("max", "min")]
    enumerate_all = len(choices) <= _VERTEX_LIMIT
    vertex_count = 1 << len(choices) if enumerate_all else 1
    best = [0.0] * len(instrs)
    zero = np.zeros(n_sym)

    for vertex in range(vertex_count):
        pick = {k: (vertex >> bit) & 1 for bit, k in enumerate(choices)}
        forms: list[tuple[np.ndarray, float]] = []
        for g, ins in enumerate(instrs):
            ops: list[tuple[np.ndarray, float, float, float]] = []
            for n, op in enumerate(ins.operands):
                if op.src == "in":
                    v = zero.copy()
                    i, j = op.index
                    v[in_off[i] + j] = in_err[i][j]
                    r, slack, mag = 0.0, 0.0, in_err[i][j]
                elif op.src == "t":
                    k = op.index[0]
                    v, r = forms[k]
                    slack, mag = gamma * mags[k], mags[k]
                else:
                    v, r, slack, mag = zero, 0.0, 0.0, 0.0
                if op.err:
                    v = v.copy()
                    v[offsets[g] + 1 + n] += op.err
                    mag = _up(mag + op.err)
                bound = _up(_up(float(np.sum(np.abs(v))) + r) + slack)
                ops.append((v, r, bound, mag))
            kind = ins.kind
            if kind in ("add", "sub"):
                sign = 1.0 if kind == "add" else -1.0
                v = ops[0][0] + sign * ops[1][0]
                r = _up(ops[0][1] + ops[1][1])
            elif kind == "neg":
                v, r = -ops[0][0], ops[0][1]
            elif kind == "copy":
                v, r = ops[0][0], ops[0][1]
            elif kind == "mul":
                a, b = ins.operands
                if b.src == "const" or a.src == "const":
                    s, c = (0, 1) if b.src == "const" else (1, 0)
                    chat = ins.operands[c].real
                    v = chat * ops[s][0]
                    # c_hat * e_s is linear; (c_hat - c) * s is not (s varies).
                    r = _up(
                        _up(abs(chat) * ops[s][1])
                        + _up(ins.operands[c].err * ins.operands[s].mag)
                    )
                else:
                    v = zero
                    r = _up(
                        _up(_up(a.mag * ops[1][2]) + _up(b.mag * ops[0][2]))
                        + _up(ops[0][2] * ops[1][3])
                    )
            elif kind in ("max", "min") and g in pick:
                chosen = ops[0] if pick[g] else ops[1]
                v, r = chosen[0], chosen[1]
            else:  # abs, or a max/min past the enumeration limit
                v, r = zero, max(o[2] for o in ops)
            v = v.copy()
            v[offsets[g]] += ins.delta
            bound = _up(_up(float(np.sum(np.abs(v))) + r) + gamma * mags[g])
            if not exact[g]:
                # Saturation may scale this error by any factor in [0, 1],
                # and leaves the value inside its format.
                bound = min(bound, _reach(ins))
                v, r = zero, bound
            forms.append((v, r))
            best[g] = max(best[g], bound)
    n_t = len(prog.temps)
    t_aff = best[:n_t]
    o_aff: list[list[float]] = []
    pos = n_t
    for out in prog.outputs:
        o_aff.append(best[pos : pos + len(out)])
        pos += len(out)
    return t_aff, o_aff


def _bounds(
    prog: _Program, in_err: list[list[float]]
) -> tuple[list[float], list[list[float]], bool]:
    """Per intermediate and output element, the tighter of the magnitude and
    the affine bound; and whether every value keeps its headroom (which
    ``"wrap"`` mode needs for any bound to hold)."""
    t_mag, o_mag = _propagate(prog, in_err)
    roomy = not _lacking_headroom(prog, t_mag, o_mag)
    if prog.overflow == "wrap" and not roomy:
        return t_mag, o_mag, False
    instrs = [*prog.temps, *(ins for out in prog.outputs for ins in out)]
    t_err, o_err = t_mag, o_mag
    exact: list[bool] | None = None
    # A value no valid bound lets past its format cannot saturate, so its
    # error stays linear. Each round's bounds are valid and no larger than
    # the last, so values only become exact; stop when none does.
    for _ in range(len(instrs) + 1):
        errs = [*t_err, *(e for es in o_err for e in es)]
        now = [_fits(ins, e) for ins, e in zip(instrs, errs)]
        if now == exact:
            break
        exact = now
        t_aff, o_aff = _affine(prog, in_err, t_mag, o_mag, exact)
        t_err = [min(a, b) for a, b in zip(t_err, t_aff)]
        o_err = [[min(a, b) for a, b in zip(m, f)] for m, f in zip(o_err, o_aff)]
    return t_err, o_err, roomy


# ---------------------------------------------------------------------------
# A fed-back state's error between steps.
# ---------------------------------------------------------------------------

_CONTRACTION_STEPS = 512
"""Most steps of a linear loop composed in search of a block that contracts."""


def _lifted(x: np.ndarray, terms: int) -> np.ndarray:
    """At or above the exact value of a float computation on non-negative
    numbers (``x``, its result) whose every entry sums at most ``terms``
    rounded products."""
    return np.nextafter(x * (1.0 + 2.0 * (terms + 2) * _F64_UNIT), np.inf)


def _affine_slack(prog: _Program, n_inputs: int) -> float:
    """The relative slack :func:`_affine` charges for coefficient rounding."""
    instrs = [*prog.temps, *(ins for out in prog.outputs for ins in out)]
    n_sym = n_inputs + sum(1 + len(ins.operands) for ins in instrs)
    return (len(instrs) + n_sym + 8) * 2.0**-50


@dataclass(frozen=True)
class _LinearLoop:
    """A fed-back state's error map between steps, where it is linear.

    The state is every fed-back input's elements, in ``pairs`` order. When
    each operation on a path from the state to a fed-back output is linear
    in it (a sum, a difference, a negation, a copy or a product with a
    constant) and keeps inside its format, the state's error after a step is
    ``J e + f``: ``e`` its error before, ``J`` the loop's own map (the
    quantized constants' products along those paths, exactly) and ``f`` what
    the step adds, whatever ``e`` is. Then ``e_k = J**k e_0 + sum_i J**i
    f_{k-1-i}``: the bound carries the state's affine form across steps
    rather than element by element, and over blocks of ``m`` steps, where
    ``|J**m|`` contracts in the infinity norm, it does not grow.
    """

    pairs: tuple[tuple[int, int], ...]
    """``(output, input)`` of each fed-back pair."""

    dependent: tuple[bool, ...]
    """Per intermediate then output element: whether it reads the state
    linearly (and must keep inside its format for ``J`` to hold)."""

    powers: tuple[np.ndarray, ...]
    """``powers[l]`` is at or above ``|J**l|``, element by element, for
    ``l`` up to :attr:`m`."""

    sums: tuple[np.ndarray, ...]
    """``sums[l]`` is at or above ``sum_{i<l} |J**i|``."""

    m: int
    """The block length: ``powers[m]``'s rows sum below one."""

    norm: tuple[float, float, float] | None = None
    """When the state's way back passes a clip, a min, a max or an abs:
    ``(rho, mu, big)``, a quadratic norm ``|e|_P`` in which the loop's map at
    every vertex of those factors (each in ``[0, 1]``, an abs's in
    ``[-1, 1]``) contracts by ``rho``, with ``mu`` at or below ``P``'s least
    eigenvalue and ``big`` at or above its greatest. :attr:`powers` are then
    unused."""


_LIPSCHITZ_NODES = 8
"""Most clip, min, max or abs operations on the state's way back whose
vertices the cross-step bound enumerates."""

_NORM_STATES = 16
"""The largest state the quadratic norm is sought for."""


def _pd(matrix: np.ndarray, shift: float) -> bool:
    """Whether ``matrix - shift * I`` (symmetric) is positive definite, by a
    Cholesky factorization of it less a margin for the factorization's own
    rounding (a positive definite result of the shifted factorization is
    one of the unshifted matrix)."""
    n = matrix.shape[0]
    a = 0.5 * (matrix + matrix.T)
    margin = 4.0 * (n + 2) * _F64_UNIT * float(np.sum(np.abs(np.diag(a)))) + 1e-300
    try:
        np.linalg.cholesky(a - (shift + margin) * np.eye(n))
    except np.linalg.LinAlgError:
        return False
    return True


def _norm_contraction(
    vertices: list[np.ndarray], errors: list[np.ndarray]
) -> tuple[float, float, float] | None:
    """A quadratic norm in which every vertex map contracts: ``(rho, mu,
    big)``, or ``None``. ``errors[v]`` bounds ``|J_v - vertices[v]|`` (the
    exact map against its float), carried into the check."""
    n = vertices[0].shape[0]
    if n > _NORM_STATES:
        return None
    centre = np.mean(np.stack(vertices), axis=0)
    candidates = [np.eye(n)]
    try:
        # The discrete Lyapunov equation of the centre: C' P C - P = -I.
        kron = np.kron(centre.T, centre.T)
        vec = np.linalg.solve(np.eye(n * n) - kron, np.eye(n).ravel())
        lyap = vec.reshape(n, n)
        candidates.append(0.5 * (lyap + lyap.T))
    except np.linalg.LinAlgError:
        pass
    best: tuple[float, np.ndarray] | None = None
    for p in candidates:
        if not np.all(np.isfinite(p)) or np.linalg.eigvalsh(p).min() <= 0:
            continue
        rho = 0.0
        for j in vertices:
            gen = np.linalg.solve(p, j.T @ p @ j)
            rho = max(rho, float(np.sqrt(max(np.linalg.eigvals(gen).real.max(), 0.0))))
        if best is None or rho < best[0]:
            best = (rho, p)
    if best is None or best[0] >= 1.0:
        return None
    estimate, p = best
    rho = estimate + 0.05 * (1.0 - estimate)
    abs_p = np.abs(p)
    gamma = 4.0 * (2 * n + 2) * _F64_UNIT
    for j, dj in zip(vertices, errors):
        product = j.T @ p @ j
        # |J'PJ - fl(Jf'PJf)| by the products' rounding and the map's own.
        mag = np.abs(j) + dj
        err = gamma * (np.abs(j).T @ abs_p @ np.abs(j)) + 2.0 * (dj.T @ abs_p @ mag)
        shift = float(np.max(_lifted(np.maximum(err.sum(axis=0), err.sum(axis=1)), n)))
        if not _pd(rho * rho * p - product, shift):
            return None
    eig = np.linalg.eigvalsh(p)
    mu, big = 0.9 * float(eig.min()), 1.1 * float(eig.max())
    if not (_pd(p, mu) and _pd(big * np.eye(n) - p, 0.0)):
        return None
    return rho, mu, big


def _linear_loop(prog: _Program, loop: Mapping[int, int]) -> _LinearLoop | None:
    """The loop's linear map and its powers, or ``None`` when a path from the
    state to a fed-back output is not linear or no block of up to
    :data:`_CONTRACTION_STEPS` steps contracts."""
    pairs = tuple(sorted(loop.items()))
    slot: dict[tuple[int, int], int] = {}
    for o, i in pairs:
        for j in range(len(prog.outputs[o])):
            slot[(i, j)] = len(slot)
    n = len(slot)
    if n == 0:
        return None
    Coef = dict[int, Fraction]
    temps: list[Coef | None] = []
    choice: dict[int, int] = {}
    nodes: list[int] = []
    where = {"g": 0, "union": 0}

    def operand(op: _Operand) -> Coef | None:
        if op.src == "in":
            s = slot.get((op.index[0], op.index[1]))
            return {} if s is None else {s: Fraction(1)}
        if op.src == "t":
            return temps[op.index[0]]
        return {}

    def linear(ins: _Instr) -> Coef | None:
        """The value's coefficients on the state, ``None`` when not linear."""
        args = [operand(op) for op in ins.operands]
        if any(a is None for a in args):
            return None
        coefs = [a for a in args if a is not None]
        if not any(coefs):
            return {}
        kind = ins.kind
        if kind in ("add", "sub"):
            out = dict(coefs[0])
            sign = 1 if kind == "add" else -1
            for s, c in coefs[1].items():
                out[s] = out.get(s, Fraction(0)) + sign * c
            return out
        if kind == "neg":
            return {s: -c for s, c in coefs[0].items()}
        if kind == "copy":
            return dict(coefs[0])
        if kind == "mul":
            for k, op in enumerate(ins.operands):
                if op.src == "const":
                    real = Fraction(op.real)
                    return {s: real * c for s, c in coefs[1 - k].items()}
            return None  # a product of signals, one of them the state
        if kind in ("max", "min", "abs"):
            # 1-Lipschitz: the error out is a factor of the error in, at a
            # vertex of its range: max / min one operand's or the other's
            # (a convex weight between them), abs the operand's or its negation.
            g = where["g"]
            if g not in nodes:
                nodes.append(g)
            if where["union"]:
                # Finding the nodes: depend on whatever either operand reads.
                merged = dict(coefs[0])
                for other in coefs[1:]:
                    merged.update({k: v for k, v in other.items() if k not in merged})
                return merged
            pick = choice.get(g, 1)
            if kind == "abs":
                return dict(coefs[0]) if pick else {s: -c for s, c in coefs[0].items()}
            return dict(coefs[0] if pick else coefs[1])
        return None

    def coefficients(picked: dict[int, int]) -> tuple[Any, Any]:
        choice.clear()
        choice.update(picked)
        temps.clear()
        for g, ins in enumerate(prog.temps):
            where["g"] = g
            temps.append(linear(ins))
        outs = []
        g = len(prog.temps)
        for out in prog.outputs:
            row = []
            for ins in out:
                where["g"] = g
                row.append(linear(ins))
                g += 1
            outs.append(row)
        return list(temps), outs

    def matrix(outs: Any) -> np.ndarray | None:
        exact = np.zeros((n, n), dtype=object)
        exact[:] = Fraction(0)
        for o, _ in pairs:
            for j, row in enumerate(outs[o]):
                if row is None:
                    return None
                for s, c in row.items():
                    exact[slot[(loop[o], j)], s] = c
        return exact

    # Find every clip, min, max or abs the state can reach, whichever vertex
    # the ones before take; what reads the state under any of them must keep
    # inside its format.
    where["union"] = 1
    temps_u, outs_u = coefficients({})
    where["union"] = 0
    if matrix(outs_u) is None:
        return None
    found = list(nodes)
    dependent = tuple(
        bool(c) or g in found
        for g, c in enumerate((*temps_u, *(c for out in outs_u for c in out)))
    )
    _, outs_1 = coefficients({})
    exact = matrix(outs_1)
    if exact is None:
        return None
    if nodes != found:
        return None
    if nodes:
        if len(nodes) > _LIPSCHITZ_NODES:
            return None
        vertices, errors = [], []
        for mask in range(1 << len(nodes)):
            picked = {g: (mask >> b) & 1 for b, g in enumerate(nodes)}
            _, outs_v = coefficients(picked)
            exact_v = matrix(outs_v)
            if exact_v is None or nodes != found:
                return None
            vertices.append(np.array([[float(c) for c in r] for r in exact_v]))
            errors.append(
                np.array(
                    [
                        [_frac_up(abs(c - Fraction(float(c)))) for c in r]
                        for r in exact_v
                    ]
                )
            )
        norm = _norm_contraction(vertices, errors)
        if norm is None:
            return None
        return _LinearLoop(
            pairs=pairs, dependent=dependent, powers=(), sums=(), m=0, norm=norm
        )

    jf = np.array([[float(c) for c in r] for r in exact], dtype=np.float64)
    dj = np.array(
        [[_frac_up(abs(c - Fraction(float(c)))) for c in r] for r in exact],
        dtype=np.float64,
    )
    abs_j = np.abs(jf)
    unit = n * _F64_UNIT
    power, err = np.eye(n), np.zeros((n, n))
    powers, sums = [np.eye(n)], [np.zeros((n, n))]
    best: tuple[float, int] | None = None
    for length in range(1, _CONTRACTION_STEPS + 1):
        # J**l - P_l, with P_l the float power and J the exact map, is bounded
        # by |Jf| D + |J - Jf| (|P| + D) + n u |Jf| |P| from the last step's.
        mag = np.abs(power)
        err = _lifted(abs_j @ err + dj @ (mag + err) + unit * (abs_j @ mag), 3 * n)
        power = jf @ power
        bound = _lifted(np.abs(power) + err, 1)
        total = _lifted(sums[-1] + powers[-1], 1)
        if not (np.all(np.isfinite(bound)) and np.all(np.isfinite(total))):
            break
        powers.append(bound)
        sums.append(total)
        q = float(np.max(_lifted(bound.sum(axis=1), n)))
        if q < 1.0:
            score = float(np.max(_lifted(total.sum(axis=1), n))) / (1.0 - q)
            if best is None or score < best[0]:
                best = (score, length)
    if best is None:
        return None
    m = best[1]
    return _LinearLoop(
        pairs=pairs,
        dependent=dependent,
        powers=tuple(powers[: m + 1]),
        sums=tuple(sums[: m + 1]),
        m=m,
    )


# ---------------------------------------------------------------------------
# C emission.
# ---------------------------------------------------------------------------


def _width_helpers(word_length: int) -> dict[str, str]:
    top = (1 << (word_length - 1)) - 1
    bottom = -(1 << (word_length - 1))
    mask = (1 << word_length) - 1
    ctype = f"int{word_length}_t"
    return {
        f"fxi_sat{word_length}": (
            f"/* Saturate to the {word_length}-bit range. */\n"
            f"static {ctype} fxi_sat{word_length}(int64_t x)\n"
            "{\n"
            "    int64_t r = x;\n"
            f"    if (r > INT64_C({top})) {{\n"
            f"        r = INT64_C({top});\n"
            f"    }} else if (r < INT64_C({bottom})) {{\n"
            f"        r = INT64_C({bottom});\n"
            "    } else {\n"
            "        /* in range */\n"
            "    }\n"
            f"    return ({ctype})r;\n"
            "}\n"
        ),
        f"fxi_wrap{word_length}": (
            f"/* Wrap modulo 2^{word_length} (two's complement), computed on the\n"
            " * unsigned bit pattern. */\n"
            f"static {ctype} fxi_wrap{word_length}(int64_t x)\n"
            "{\n"
            f"    int64_t r = (int64_t)((uint64_t)x & UINT64_C({mask:#x}));\n"
            f"    if (r > INT64_C({top})) {{\n"
            f"        r = r - INT64_C({mask + 1});\n"
            "    }\n"
            f"    return ({ctype})r;\n"
            "}\n"
        ),
    }


def _c_helpers() -> dict[str, str]:
    return {
        "fxi_shr": (
            "/* x / 2^s rounded toward minus infinity, 0 <= s <= 63; only a\n"
            " * non-negative value is shifted. */\n"
            "static int64_t fxi_shr(int64_t x, uint32_t s)\n"
            "{\n"
            "    int64_t r;\n"
            "    if (x >= INT64_C(0)) {\n"
            "        r = (int64_t)((uint64_t)x >> s);\n"
            "    } else {\n"
            "        r = INT64_C(-1) - (int64_t)((uint64_t)(INT64_C(-1) - x) >> s);\n"
            "    }\n"
            "    return r;\n"
            "}\n"
        ),
        "fxi_rnd": (
            "/* x / 2^s rounded to nearest, ties toward plus infinity,\n"
            " * 1 <= s <= 64. */\n"
            "static int64_t fxi_rnd(int64_t x, uint32_t s)\n"
            "{\n"
            "    return fxi_shr(fxi_shr(x, s - 1U) + INT64_C(1), 1U);\n"
            "}\n"
        ),
        **_width_helpers(16),
        **_width_helpers(32),
        "fxi_max": (
            "static int64_t fxi_max(int64_t a, int64_t b)\n"
            "{\n"
            "    return (a > b) ? a : b;\n"
            "}\n"
        ),
        "fxi_min": (
            "static int64_t fxi_min(int64_t a, int64_t b)\n"
            "{\n"
            "    return (a < b) ? a : b;\n"
            "}\n"
        ),
        "fxi_abs": (
            "static int64_t fxi_abs(int64_t a)\n"
            "{\n"
            "    return (a < INT64_C(0)) ? (INT64_C(0) - a) : a;\n"
            "}\n"
        ),
    }


class _Emitter:
    def __init__(self, prog: _Program, input_names: Sequence[str]) -> None:
        self.prog = prog
        self.input_names = input_names
        self.used: set[str] = set()

    def _shift(self, expr: str, s: int) -> str:
        if self.prog.rounding == "floor":
            self.used.add("fxi_shr")
            return f"fxi_shr({expr}, {min(s, _SAFE_SHIFT)}U)"
        self.used.update(("fxi_shr", "fxi_rnd"))
        return f"fxi_rnd({expr}, {min(s, _SAFE_SHIFT + 1)}U)"

    def name(self, op: _Operand) -> str:
        if op.src == "const":
            return str(op.value)
        if op.src == "in":
            return f"{self.input_names[op.index[0]]}[{op.index[1]}]"
        return f"t{op.index[0]}"

    def width(self, op: _Operand) -> int:
        if op.src == "in":
            return self.prog.input_formats[op.index[0]].word_length
        if op.src == "t":
            return self.prog.temps[op.index[0]].fmt.word_length
        return 64

    def operand(self, op: _Operand) -> str:
        if op.src == "const":
            return f"INT64_C({op.value})"
        expr = f"(int64_t){self.name(op)}"
        if op.pre_shift:
            expr = self._shift(expr, op.pre_shift)
        if op.scale:
            expr = f"({expr} * INT64_C({1 << op.scale}))"
        return expr

    def value(self, ins: _Instr) -> str:
        kind = ins.kind
        plain = ins.operands[0]
        if (
            kind == "copy"
            and plain.src != "const"
            and not (ins.shift or ins.clamp or plain.pre_shift or plain.scale)
        ):
            if self.width(plain) == ins.fmt.word_length:
                return self.name(plain)
            return f"({ins.fmt.ctype}){self.name(plain)}"
        ops = [self.operand(op) for op in ins.operands]
        if kind == "add":
            acc = f"({ops[0]} + {ops[1]})"
        elif kind == "sub":
            acc = f"({ops[0]} - {ops[1]})"
        elif kind == "mul":
            acc = f"({ops[0]} * {ops[1]})"
        elif kind == "neg":
            acc = f"(INT64_C(0) - {ops[0]})"
        elif kind in ("abs", "max", "min"):
            self.used.add(f"fxi_{kind}")
            acc = f"fxi_{kind}({', '.join(ops)})"
        else:
            acc = ops[0]
        if ins.shift > 0:
            acc = self._shift(acc, ins.shift)
        elif ins.shift < 0:
            acc = f"({acc} * INT64_C({1 << -ins.shift}))"
        if ins.clamp:
            mode = "sat" if self.prog.overflow == "saturate" else "wrap"
            helper = f"fxi_{mode}{ins.fmt.word_length}"
            self.used.add(helper)
            return f"{helper}({acc})"
        return f"({ins.fmt.ctype}){acc}"

    def describe(self, ins: _Instr) -> str:
        names = [self.name(op) for op in ins.operands]
        if ins.kind == "copy":
            return names[0]
        return f"{ins.kind}({', '.join(names)})"


def _emit_c(
    prog: _Program,
    name: str,
    input_names: Sequence[str],
    output_names: Sequence[str],
    input_sizes: Sequence[int],
    output_sizes: Sequence[int],
) -> str:
    from .. import __version__

    em = _Emitter(prog, input_names)
    body: list[str] = []
    used_inputs: set[int] = set()
    for k, ins in enumerate(prog.temps):
        for op in ins.operands:
            if op.src == "in":
                used_inputs.add(op.index[0])
        body.append(f"    /* t{k} = {em.describe(ins)}: {ins.fmt} */")
        body.append(f"    const {ins.fmt.ctype} t{k} = {em.value(ins)};")
    stores: list[str] = []
    for o, out in enumerate(prog.outputs):
        for j, ins in enumerate(out):
            for op in ins.operands:
                if op.src == "in":
                    used_inputs.add(op.index[0])
            local = f"fxi_{output_names[o]}_{j}"
            body.append(
                f"    /* {output_names[o]}[{j}] = {em.describe(ins)}: {ins.fmt} */"
            )
            body.append(f"    const {ins.fmt.ctype} {local} = {em.value(ins)};")
            stores.append(f"    {output_names[o]}[{j}] = {local};")
    unused = [
        f"    (void){input_names[i]};"
        for i in range(len(input_names))
        if i not in used_inputs
    ]
    params = [
        f"const {fmt.ctype} *{n}" for n, fmt in zip(input_names, prog.input_formats)
    ]
    params += [f"{fmt.ctype} *{n}" for n, fmt in zip(output_names, prog.output_formats)]
    signature = f"void {name}({', '.join(params) if params else 'void'})"

    widths = sorted(
        {fmt.word_length for fmt in (*prog.input_formats, *prog.output_formats)}
        | {ins.fmt.word_length for ins in prog.temps}
    )
    if len(widths) == 1:
        word = f"Word length {widths[0]} bits"
        signals = f"signals are int{widths[0]}_t"
    else:
        word = "Word lengths " + " and ".join(map(str, widths)) + " bits, per signal"
        signals = "signals are " + " or ".join(f"int{w}_t" for w in widths)
    header = [
        f"/* Generated by Jaxility v{__version__}: fixed-point step function",
        f" * {name}.",
        " *",
        f" * {word}; rounding {prog.rounding}"
        + (" (ties toward plus infinity)" if prog.rounding == "nearest" else "")
        + f"; overflow {prog.overflow}.",
        f" * Integer arithmetic only: {signals}, sums and products",
        " * int64_t. A raw value q in format Qm.n stands for q / 2^n.",
        " *",
        " * Interface (one pointer per array, elements in row-major order):",
    ]
    for n, fmt, size in zip(input_names, prog.input_formats, input_sizes):
        header.append(f" *   in  {n}: {size} x {fmt.ctype}, {fmt}")
    for n, fmt, size in zip(output_names, prog.output_formats, output_sizes):
        header.append(f" *   out {n}: {size} x {fmt.ctype}, {fmt}")
    header += [
        " * Every input is read before any output is written, so an output may",
        " * share its buffer with an input (a state updated in place).",
        " *",
        " * DO NOT EDIT MANUALLY. Regeneration replaces this file.",
        " */",
        "",
        "#include <stdint.h>",
        "",
        "/* The step function's prototype (it has external linkage). */",
        f"{signature};",
        "",
    ]
    helpers = _c_helpers()
    helper_text = [text for h, text in helpers.items() if h in em.used]
    lines = header + ["\n".join(helper_text)] if helper_text else header
    lines = [*lines, signature, "{", *unused, *body, *stores, "}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The entry point.
# ---------------------------------------------------------------------------


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _check_name(name: str, what: str, word_length: int) -> None:
    if (
        not isinstance(name, str)
        or not _IDENT.match(name)
        or name in _C_KEYWORDS
        or name.startswith("fxi_")
        or re.match(r"^t\d+$", name)
        or name in ("int64_t", "uint64_t", "uint32_t", "int16_t", "int32_t")
    ):
        raise _refuse(
            f"{what} {name!r} is not usable as a C identifier here",
            "fixed-point[names]",
            "use a C identifier that is not a keyword, not t<digits> (the "
            "intermediates) and does not start with fxi_ (the helpers).",
            word_length,
        )


def _check_feedback(
    feedback: Mapping[int, int],
    in_shapes: Sequence[tuple[int, ...]],
    out_shapes: Sequence[tuple[int, ...]],
    word_length: int,
) -> dict[int, int]:
    loop = {int(o): int(i) for o, i in feedback.items()}
    targets = list(loop.values())
    for o, i in loop.items():
        if not 0 <= o < len(out_shapes) or not 0 <= i < len(in_shapes):
            raise _refuse(
                f"feedback {o} -> {i} names an output or input that does not "
                f"exist ({len(out_shapes)} outputs, {len(in_shapes)} inputs)",
                "fixed-point[feedback]",
                "map output indices to input indices.",
                word_length,
            )
        if math.prod(out_shapes[o]) != math.prod(in_shapes[i]):
            raise _refuse(
                f"output {o} {out_shapes[o]} cannot feed input {i} {in_shapes[i]}",
                "fixed-point[feedback]",
                "feed an output back into an input of the same size.",
                word_length,
            )
    if len(set(targets)) != len(targets):
        raise _refuse(
            "two outputs feed the same input",
            "fixed-point[feedback]",
            "feed each input from one output at most.",
            word_length,
        )
    return loop


def _check_options(word_length: Any, rounding: str, overflow: str) -> None:
    if isinstance(word_length, bool) or word_length not in WORD_LENGTHS:
        raise _refuse(
            f"word length {word_length!r} is not supported",
            "fixed-point[word_length]",
            "use word_length=16 or word_length=32.",
            16,
        )
    if rounding not in _ROUNDINGS:
        raise _refuse(
            f"rounding {rounding!r} is not supported",
            "fixed-point[rounding]",
            "use rounding='nearest' or rounding='floor'.",
            word_length,
        )
    if overflow not in _OVERFLOWS:
        raise _refuse(
            f"overflow {overflow!r} is not supported",
            "fixed-point[overflow]",
            "use overflow='saturate' or overflow='wrap'.",
            word_length,
        )


_NO_RANGES = (
    "pass in_ranges=((lo, hi), ...) or recorded=[(x0, ...), ...]; a step "
    "function's state needs its range too."
)


def _source_fn(
    fn: Any,
    in_shapes: Sequence[tuple[int, ...]] | None,
    in_ranges: Sequence[tuple[Any, Any]] | None,
    recorded: Sequence[Sequence[Any]] | None,
    word_length: int,
) -> tuple[Callable[..., Any], tuple[tuple[int, ...], ...], dict[int, int]]:
    """The function to trace, its input shapes and its default feedback."""
    if isinstance(fn, DiscreteStep):
        if fn.clock is not None:
            raise _refuse(
                "the step keeps a tick count (several rates, a start count or the "
                "time); its sample hits are branches, which the fixed-point "
                "conversion does not take",
                "fixed-point[multi-rate]",
                "convert each rate's subsystem as its own one-rate step, or keep "
                "the multi-rate step in floating point.",
                word_length,
            )
        shapes = in_shapes if in_shapes is not None else fn.in_shapes
        return fn.fn, tuple(tuple(int(d) for d in s) for s in shapes), {0: 0}
    if not callable(fn) and hasattr(type(fn), "periodic_events"):
        raise _refuse(
            f"{type(fn).__name__} is a jaxonomy system, not a function",
            "fixed-point[jaxonomy-system]",
            "turn it into a step function first: step = "
            "jaxility.lowering.discrete_step(system, input_shapes=...); then "
            "to_fixed_point(step, ...).",
            word_length,
        )
    if not callable(fn):
        raise _refuse(
            f"{type(fn).__name__} is not callable",
            "fixed-point[function]",
            "pass a JAX function or a DiscreteStep.",
            word_length,
        )
    if in_shapes is not None:
        shapes = in_shapes
    elif recorded:
        shapes = [np.shape(v) for v in recorded[0]]
    elif in_ranges is not None:
        shapes = [() for _ in in_ranges]
    else:
        raise _refuse(
            "no input ranges: state in_ranges or pass recorded signals",
            "fixed-point[range]",
            _NO_RANGES,
            word_length,
        )
    return fn, tuple(tuple(int(d) for d in s) for s in shapes), {}


def _input_ranges(
    shapes: Sequence[tuple[int, ...]],
    in_ranges: Sequence[tuple[Any, Any]] | None,
    recorded: Sequence[Sequence[Any]] | None,
    word_length: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Per input, the element-wise low and high bounds (stated and recorded
    together) and the recorded samples (one row per record)."""
    w = word_length
    if in_ranges is None and not recorded:
        raise _refuse(
            "no input ranges: state in_ranges or pass recorded signals",
            "fixed-point[range]",
            _NO_RANGES,
            w,
        )
    sizes = [math.prod(s) for s in shapes]
    in_lo = [np.full(n, np.inf) for n in sizes]
    in_hi = [np.full(n, -np.inf) for n in sizes]
    if in_ranges is not None:
        if len(in_ranges) != len(shapes):
            raise _refuse(
                f"{len(in_ranges)} input ranges for {len(shapes)} inputs",
                "fixed-point[range]",
                "give one (lo, hi) per input, in argument order.",
                w,
            )
        for i, rng in enumerate(in_ranges):
            if sizes[i] == 0:
                continue  # an empty input (a stateless step's state): no range
            lo, hi = rng
            lo_arr = np.broadcast_to(np.asarray(lo, dtype=np.float64), shapes[i])
            hi_arr = np.broadcast_to(np.asarray(hi, dtype=np.float64), shapes[i])
            in_lo[i] = np.minimum(in_lo[i], lo_arr.reshape(-1))
            in_hi[i] = np.maximum(in_hi[i], hi_arr.reshape(-1))
    records: list[np.ndarray] = []
    if recorded:
        for k, rec in enumerate(recorded):
            if len(rec) != len(shapes):
                raise _refuse(
                    f"record {k} has {len(rec)} entries for {len(shapes)} inputs",
                    "fixed-point[recorded]",
                    "record one value per input at every sample.",
                    w,
                )
        for i, n in enumerate(sizes):
            rows = np.stack(
                [np.asarray(rec[i], dtype=np.float64).reshape(n) for rec in recorded]
            )
            records.append(rows)
            in_lo[i] = np.minimum(in_lo[i], rows.min(axis=0))
            in_hi[i] = np.maximum(in_hi[i], rows.max(axis=0))
    for i in range(len(shapes)):
        if not (np.all(np.isfinite(in_lo[i])) and np.all(np.isfinite(in_hi[i]))):
            raise _refuse(
                f"input {i} has no finite range",
                "fixed-point[range]",
                "state a finite (lo, hi) for every input or record it.",
                w,
            )
        if np.any(in_lo[i] > in_hi[i]):
            raise _refuse(
                f"input {i} has a range with lo > hi",
                "fixed-point[range]",
                "state each range as (lo, hi) with lo <= hi.",
                w,
            )
    return in_lo, in_hi, records


def _signal_names(
    name: str,
    input_names: Sequence[str] | None,
    output_names: Sequence[str] | None,
    n_in: int,
    n_out: int,
    word_length: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    names_in = tuple(input_names or (f"in{i}" for i in range(n_in)))
    names_out = tuple(output_names or (f"out{o}" for o in range(n_out)))
    if len(names_in) != n_in or len(names_out) != n_out:
        raise _refuse(
            f"{len(names_in)} input names and {len(names_out)} output names for "
            f"{n_in} inputs and {n_out} outputs",
            "fixed-point[names]",
            "give one name per input and per output.",
            word_length,
        )
    _check_name(name, "function name", word_length)
    for n in (*names_in, *names_out):
        _check_name(n, "signal name", word_length)
    if len({name, *names_in, *names_out}) != 1 + n_in + n_out:
        raise _refuse(
            "the function and signal names are not distinct",
            "fixed-point[names]",
            "give every input, output and the function its own name.",
            word_length,
        )
    return names_in, names_out


def _signal_ranges(
    graph: _Graph,
    live: list[bool],
    in_lo: list[np.ndarray],
    in_hi: list[np.ndarray],
    stated: bool,
    records: list[np.ndarray],
) -> list[tuple[float, float] | None]:
    """Every live signal's range: interval arithmetic from the input bounds
    when ranges are stated, the min and max over the records when signals
    are recorded, the union when both."""
    ranges: list[tuple[float, float] | None] = [None] * len(graph.nodes)
    if stated:
        ranges = _intervals(graph, live, in_lo, in_hi)
    if records:
        merged: list[tuple[float, float] | None] = []
        for a, b in zip(ranges, _recorded_ranges(graph, live, records)):
            if a is None or b is None:
                merged.append(b if a is None else a)
            else:
                merged.append((min(a[0], b[0]), max(a[1], b[1])))
        ranges = merged
    for nid, rng in enumerate(ranges):
        if not live[nid]:
            continue
        if rng is None or not (math.isfinite(rng[0]) and math.isfinite(rng[1])):
            kind = graph.nodes[nid].kind
            raise _refuse(
                f"an intermediate ({kind}) has no finite range",
                f"fixed-point[{kind}]",
                "state narrower input ranges, or record signals that keep it finite.",
                graph.word_length,
            )
    return ranges


def _signal_widths(
    word_lengths: Mapping[str, int] | None,
    names_in: Sequence[str],
    names_out: Sequence[str],
    feedback: Mapping[int, int],
    word_length: int,
) -> tuple[list[int], list[int]]:
    """Each input's and output's word length: as named, else the default; a
    fed-back output its input's."""
    given = dict(word_lengths or {})
    for signal, width in given.items():
        if signal not in (*names_in, *names_out):
            raise _refuse(
                f"word_lengths names {signal!r}, which is neither an input "
                f"({', '.join(names_in)}) nor an output ({', '.join(names_out)})",
                "fixed-point[word_lengths]",
                "name inputs and outputs by input_names / output_names (by "
                "default in0, in1, ... and out0, out1, ...).",
                word_length,
            )
        if isinstance(width, bool) or width not in WORD_LENGTHS:
            raise _refuse(
                f"word_lengths gives {signal!r} the word length {width!r}",
                "fixed-point[word_lengths]",
                "give each signal 16 or 32.",
                word_length,
            )
    in_widths = [given.get(n, word_length) for n in names_in]
    out_widths = [given.get(n, word_length) for n in names_out]
    for o, i in feedback.items():
        if names_out[o] in given and out_widths[o] != in_widths[i]:
            raise _refuse(
                f"word_lengths gives the fed-back output {names_out[o]!r} "
                f"{out_widths[o]} bits and its input {names_in[i]!r} "
                f"{in_widths[i]}",
                "fixed-point[word_lengths]",
                "a fed-back output takes its input's format; name the input only.",
                word_length,
            )
        out_widths[o] = in_widths[i]
    return in_widths, out_widths


def _output_ranges(
    outputs: list[list[Any]], ranges: list[tuple[float, float] | None]
) -> list[tuple[float, float]]:
    result = []
    for elems in outputs:
        los, his = [], []
        for e in elems:
            if isinstance(e, _Ref):
                rng = ranges[e.id]
                assert rng is not None  # noqa: S101 - live nodes have ranges
                los.append(rng[0])
                his.append(rng[1])
            else:
                los.append(float(e))
                his.append(float(e))
        result.append((min(los, default=0.0), max(his, default=0.0)))
    return result


def to_fixed_point(
    fn: Callable[..., Any] | DiscreteStep,
    *,
    in_ranges: Sequence[tuple[Any, Any]] | None = None,
    in_shapes: Sequence[tuple[int, ...]] | None = None,
    recorded: Sequence[Sequence[Any]] | None = None,
    word_length: int = 16,
    word_lengths: Mapping[str, int] | None = None,
    rounding: Rounding = "nearest",
    overflow: Overflow = "saturate",
    name: str = "fx_step",
    feedback: Mapping[int, int] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
) -> FixedPointController:
    """Convert a JAX controller to fixed point, with C and an error bound.

    Args
    ----
    fn
        A pure JAX function of float arrays, one per positional argument,
        returning an array or a tuple of arrays; or a
        :class:`~jaxility.lowering.DiscreteStep`, whose ``fn`` and
        ``in_shapes`` are used and whose state (input 0, fed by output 0) is
        fed back by default.
    in_ranges
        One ``(lo, hi)`` per input, applied element-wise (``lo`` and ``hi``
        may also be arrays broadcastable to the input's shape). Every
        intermediate and output range follows by interval arithmetic. An
        input with no elements (the zero-size state :func:`discrete_step`
        gives a stateless law) needs none: its entry may be ``None``.
    in_shapes
        Input shapes; default: the ``DiscreteStep``'s, else those of the
        first record, else one scalar per entry of ``in_ranges``.
    recorded
        A sequence of input tuples (recorded signals, one entry per input):
        every intermediate is evaluated over them and its range taken as
        their min and max. With ``in_ranges`` as well, each range is the
        union of both analyses.
    word_length
        16 or 32: the word length of every input and output that
        ``word_lengths`` does not name.
    word_lengths
        A word length (16 or 32) per input or output, by its name (see
        ``input_names`` / ``output_names``). An output fed back to an input
        (``feedback``) takes that input's format, word length included, so
        ``{"state": 32}`` widens a step function's next state too. An
        intermediate takes the widest word length among the signals it
        reads (constants do not count): a value derived from a wide signal
        stays wide, so the precision the wide signal carries is not rounded
        away on the way, while one derived from narrow signals only already
        carries their quantization, which a wider word would shrink by at
        most about half. An output is requantized to its own word length.
    rounding
        ``"nearest"`` (ties toward plus infinity) or ``"floor"``, applied at
        every requantization and when inputs are quantized. Constants are
        always rounded to nearest.
    overflow
        ``"saturate"`` or ``"wrap"``: what a value past its format's range
        does, at every requantization and when inputs are quantized. A
        format's range is its signal's range widened to the next power of
        two (``[-1, 1]`` becomes ``Q1.14`` at 16 bits, ``[-2, 2)``), so a
        value past the stated range saturates (or wraps) at that limit.
    name
        The generated C function's name.
    feedback
        Outputs fed back as inputs, ``{output_index: input_index}``: each
        such output gets its input's format (covering both ranges), so the
        raw output is the next step's raw input. Default: ``{0: 0}`` for a
        ``DiscreteStep``, none otherwise.
    input_names, output_names
        Signal names, also the C parameter names; default ``in0, in1, ...``
        and ``out0, out1, ...``. Intermediates are ``t0, t1, ...``.

    A state input of a step function (one whose next value is an output) has
    no range of its own to derive: state its range in ``in_ranges`` or
    record it in ``recorded``, wide enough for every state the run visits.

    Returns
    -------
    FixedPointController
        The C source, the bit-accurate model, the formats and the bounds.

    Raises
    ------
    CoverageError
        An operation has no fixed-point conversion (``op`` is
        ``"fixed-point[<primitive>]"``); the word length, rounding or
        overflow is not one of those above; ``word_lengths`` names a signal
        that is neither an input nor an output, gives a width other than 16
        or 32, or gives a fed-back output a width other than its input's
        (``op`` is ``"fixed-point[word_lengths]"``); no range is stated or
        recorded; a range is not finite; or two ranges in one operation
        differ by more than the 64-bit accumulator spans.
    """
    _check_options(word_length, rounding, overflow)
    w = word_length
    step_fn, shapes, default_feedback = _source_fn(
        fn, in_shapes, in_ranges, recorded, w
    )
    sizes = [math.prod(s) for s in shapes]
    in_lo, in_hi, records = _input_ranges(shapes, in_ranges, recorded, w)

    if not jax.config.read("jax_enable_x64"):
        # The float reference is float64; without x64 JAX traces in float32.
        jax.config.update("jax_enable_x64", True)
    samples = [jnp.zeros(s, dtype=jnp.float64) for s in shapes]
    closed, out_shape = jax.make_jaxpr(step_fn, return_shape=True)(*samples)
    out_avals: list[Any] = [v.aval for v in closed.jaxpr.outvars]
    for aval in out_avals:
        if not np.issubdtype(np.dtype(aval.dtype), np.floating):
            raise _refuse(
                f"an output of dtype {aval.dtype} is not a float signal",
                "fixed-point[output]",
                "return float arrays only.",
                w,
            )
    out_shapes = tuple(tuple(int(d) for d in a.shape) for a in out_avals)
    names_in, names_out = _signal_names(
        name, input_names, output_names, len(shapes), len(out_shapes), w
    )
    loop = _check_feedback(
        default_feedback if feedback is None else feedback, shapes, out_shapes, w
    )
    in_widths, out_widths = _signal_widths(word_lengths, names_in, names_out, loop, w)

    graph = _Graph(w)
    args = []
    for i, shape in enumerate(shapes):
        arr = np.empty(shape, dtype=object)
        for j, idx in enumerate(np.ndindex(shape)):
            arr[idx] = graph.input(i, j)
        args.append(arr)
    outs = _walk(graph, closed.jaxpr, closed.consts, args, None)
    outputs = [list(np.asarray(o, dtype=object).reshape(-1)) for o in outs]
    live = _live(graph, outputs)
    ranges = _signal_ranges(graph, live, in_lo, in_hi, in_ranges is not None, records)
    out_ranges = _output_ranges(outputs, ranges)

    # In wrap mode a value with too little headroom for its error gets one
    # more integer bit, until none lacks it.
    extra: dict[tuple[Any, ...], int] = {}
    for _ in range(_HEADROOM_ROUNDS):
        prog = _build(
            graph,
            live,
            ranges,
            in_lo,
            in_hi,
            outputs,
            out_ranges,
            loop,
            in_widths,
            out_widths,
            w,
            rounding,
            overflow,
            extra,
        )
        fresh = [
            [_rounding_error(fmt.frac_bits, rounding)] * n
            for fmt, n in zip(prog.input_formats, sizes)
        ]
        short = (
            []
            if overflow == "saturate"
            else _lacking_headroom(prog, *_propagate(prog, fresh))
        )
        if not short:
            break
        for key in short:
            extra[key] = extra.get(key, 0) + 1
    else:
        raise _refuse(
            "no formats leave every value headroom for its error in wrap mode",
            "fixed-point[wrap]",
            "use overflow='saturate', or state narrower ranges.",
            w,
        )
    _, o_err, _ = _bounds(prog, fresh)

    formats: dict[str, QFormat] = {}
    report_ranges: dict[str, tuple[float, float]] = {}
    for i, n in enumerate(names_in):
        formats[n] = prog.input_formats[i]
        report_ranges[n] = (
            (float(np.min(in_lo[i])), float(np.max(in_hi[i])))
            if in_lo[i].size
            else (0.0, 0.0)  # an empty input (a stateless step's state)
        )
    for k, ins in enumerate(prog.temps):
        formats[f"t{k}"] = ins.fmt
        report_ranges[f"t{k}"] = (ins.lo, ins.hi)
    for o, n in enumerate(names_out):
        formats[n] = prog.output_formats[o]
        report_ranges[n] = out_ranges[o]
    report = FixedPointReport(
        word_length=w,
        rounding=rounding,
        overflow=overflow,
        formats=formats,
        ranges=report_ranges,
        step_bound=tuple(max(e, default=0.0) for e in o_err),
    )
    c_source = _emit_c(
        prog, name, names_in, names_out, sizes, [math.prod(s) for s in out_shapes]
    )
    return FixedPointController(
        name=name,
        c_source=c_source,
        report=report,
        input_names=names_in,
        output_names=names_out,
        input_shapes=shapes,
        output_shapes=out_shapes,
        input_formats=prog.input_formats,
        output_formats=prog.output_formats,
        feedback=loop,
        _program=prog,
        _out_tree=jax.tree_util.tree_structure(out_shape),
    )


# ---------------------------------------------------------------------------
# Word lengths proposed for a stated precision.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WordLengthProposal:
    """Word lengths chosen by :func:`propose_word_lengths`, with their certificate.

    :attr:`bounds` bounds ``|fixed - float|`` for each output at every one of
    :attr:`n_steps` steps of a run (:meth:`FixedPointController.error_bound_over`),
    under the same premise as that bound: every float signal stays inside the
    range the analysis gave it (for recorded ranges, on the recorded inputs).
    Each output named in :attr:`tolerances` has its bound within its
    tolerance.
    """

    word_lengths: dict[str, int]
    """16 or 32 for every input and output, by name (a fed-back output has its
    input's)."""

    controller: FixedPointController
    """The controller converted with :attr:`word_lengths`; pass it, or the
    proposal, to :func:`jaxility.build_fixed_point`."""

    bounds: dict[str, float]
    """The run bound of every output over :attr:`n_steps` steps, by name."""

    tolerances: dict[str, float]
    """The stated precision: output name to the largest ``|fixed - float|``."""

    n_steps: int
    """The run length the bounds certify."""

    def manifest_entries(self) -> dict[str, str]:
        """The controller's formats plus one ``"fixed-point-bound:<output>"``
        entry per tolerance: ``"<bound> <= <tolerance> over <n> steps"``."""
        entries = self.controller.manifest_entries()
        for out, tol in self.tolerances.items():
            entries[f"fixed-point-bound:{out}"] = (
                f"{self.bounds[out]!r} <= {tol!r} over {self.n_steps} steps"
            )
        return entries


def _tolerance_refusal(
    bounds: dict[str, float],
    tol: dict[str, float],
    n_steps: int,
    held: int,
    wide: int,
) -> FixedPointBoundError:
    """The refusal of a tolerance missed over ``n_steps`` at ``wide`` bits:
    the whole run's bound and the ``held`` first steps that meet it."""
    missed = [o for o, t in tol.items() if bounds[o] > t]
    against = ", ".join(
        f"{o} (run bound {bounds[o]:.3g} against a tolerance of {tol[o]:.3g})"
        for o in missed
    )
    looser = ", ".join(f"{bounds[o]:.3g} for {o}" for o in missed)
    if held:
        holds = f"the stated tolerances hold over the first {held} steps only"
        suggestion = (
            f"certify a run of at most {held} steps (n_steps={held}), state a "
            f"tolerance of at least {looser} over {n_steps} steps, or narrower "
            "ranges."
        )
    else:
        holds = "the stated tolerances hold not even over one step"
        suggestion = (
            f"state a looser tolerance (at least {looser} over {n_steps} "
            "steps), or narrower ranges."
        )
    return FixedPointBoundError(
        f"no word lengths meet the tolerance of {against} over {n_steps} steps, "
        f"even with every signal at {wide} bits: {holds}",
        suggestion=suggestion,
        bounds=dict(bounds),
        tolerances=dict(tol),
        n_steps=n_steps,
        certified_steps=held,
    )


def propose_word_lengths(
    fn: Callable[..., Any] | DiscreteStep,
    *,
    tolerances: Mapping[str, float],
    n_steps: int,
    feedback: Mapping[int, int] | None = None,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    **convert: Any,
) -> WordLengthProposal:
    """Choose 16 or 32 bits per signal so the run bound meets ``tolerances``.

    Every input and output of ``fn`` gets a word length (a fed-back output
    takes its input's) such that the run bound of the converted controller
    over ``n_steps`` steps is within the tolerance of each output named in
    ``tolerances``. With every signal at 16 bits meeting them, that is the
    proposal; otherwise the search starts from every signal at 32 bits and
    narrows one signal at a time back to 16, each time the one that leaves the
    most slack, while the bound still meets every tolerance. No signal left at
    32 bits can be narrowed alone and keep the certificate.

    Args
    ----
    fn
        As for :func:`to_fixed_point`.
    tolerances
        Output name to the largest ``|fixed - float|`` allowed at any step
        (a positive, finite number, in the output's units).
    n_steps
        The run length to certify: the longest scenario of the suite.
    feedback, input_names, output_names
        As for :func:`to_fixed_point`.
    **convert
        The other :func:`to_fixed_point` arguments (``in_ranges``,
        ``recorded``, ``in_shapes``, ``rounding``, ``overflow``, ``name``);
        not ``word_length`` or ``word_lengths``, which the search chooses.

    Returns
    -------
    WordLengthProposal

    Raises
    ------
    FixedPointBoundError
        The tolerance is not met over ``n_steps`` even with every signal at
        32 bits. It gives each output's bound over the run at 32 bits
        (``bounds``, the tightest tolerance the run certifies) and the
        longest run the tolerances hold over (``certified_steps``), so the
        next step is a number: a tolerance, or a shorter run.
    CoverageError
        A tolerance names no output or is not a positive finite number
        (``op`` ``"fixed-point[tolerance]"``), or any error of
        :func:`to_fixed_point`.
    """
    for key in ("word_length", "word_lengths"):
        if key in convert:
            raise _refuse(
                f"propose_word_lengths chooses {key} itself",
                "fixed-point[tolerance]",
                "leave word_length and word_lengths out.",
                16,
            )
    narrow, wide = WORD_LENGTHS

    def converted(widths: Mapping[str, int]) -> FixedPointController:
        return to_fixed_point(
            fn,
            word_length=narrow,
            word_lengths=widths,
            feedback=feedback,
            input_names=input_names,
            output_names=output_names,
            **convert,
        )

    base = converted({})
    outs = base.output_names
    tol: dict[str, float] = {}
    for out, value in tolerances.items():
        if out not in outs:
            raise _refuse(
                f"tolerances names {out!r}, which is not an output ({', '.join(outs)})",
                "fixed-point[tolerance]",
                "name outputs by output_names (by default out0, out1, ...).",
                narrow,
            )
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise _refuse(
                f"the tolerance of {out!r} must be a positive finite number, got "
                f"{value!r}",
                "fixed-point[tolerance]",
                "state the largest |fixed - float| the output may have.",
                narrow,
            )
        tol[out] = float(value)

    def ratio(bounds: Mapping[str, float]) -> float:
        return max(bounds[o] / t for o, t in tol.items()) if tol else 0.0

    def bounds_within(ctrl: FixedPointController) -> dict[str, float] | None:
        """The run's bound, or None at the first step whose bound breaks a tolerance.

        Each step's bound is the running maximum over the steps before it, so a
        trial that breaks a tolerance at a step never meets it again; the rest
        of the run is not bounded.
        """
        worst: tuple[float, ...] = ()
        for worst in ctrl._running_bounds(n_steps):
            if not ratio(dict(zip(outs, worst))) <= 1.0:
                return None
        return dict(zip(outs, worst))

    def proposal(
        ctrl: FixedPointController, bounds: dict[str, float]
    ) -> WordLengthProposal:
        names = (*ctrl.input_names, *ctrl.output_names)
        formats = (*ctrl.input_formats, *ctrl.output_formats)
        return WordLengthProposal(
            word_lengths={n: f.word_length for n, f in zip(names, formats)},
            controller=ctrl,
            bounds=bounds,
            tolerances=dict(tol),
            n_steps=n_steps,
        )

    met = bounds_within(base)
    if met is not None:
        return proposal(base, met)
    fed = {outs[o] for o in base.feedback}
    free = [*base.input_names, *(o for o in outs if o not in fed)]
    widths = dict.fromkeys(free, wide)
    ctrl = converted(widths)
    # One pass gives the whole run's bound and the longest run that holds: the
    # bound after each step is a running maximum, so the steps within every
    # tolerance are the run's first ones.
    held = 0
    worst: tuple[float, ...] = ()
    for worst in ctrl._running_bounds(n_steps):
        held += ratio(dict(zip(outs, worst))) <= 1.0
    bounds = dict(zip(outs, worst))
    if held < n_steps:
        raise _tolerance_refusal(bounds, tol, n_steps, held, wide)
    while True:
        best: tuple[float, str, FixedPointController, dict[str, float]] | None = None
        for signal in free:
            if widths[signal] == narrow:
                continue
            trial = converted({**widths, signal: narrow})
            trial_bounds = bounds_within(trial)
            if trial_bounds is None:
                continue
            r = ratio(trial_bounds)
            if best is None or r < best[0]:
                best = (r, signal, trial, trial_bounds)
        if best is None:
            return proposal(ctrl, bounds)
        _, signal, ctrl, bounds = best
        widths[signal] = narrow
