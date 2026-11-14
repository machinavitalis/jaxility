# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Fixed-point conversion of a JAX controller.

:func:`jaxility.lowering.to_fixed_point` turns a float controller into
integer-only C, a bit-accurate Python model of that C and a bound on how far
the fixed-point outputs can be from the float ones. These tests run both
side by side over recorded inputs, check the C against the model bit for bit
and check the C carries no floating point, down to a Cortex-M0 object.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import lowering
from jaxility.errors import CoverageError
from jaxility.lowering import FixedPointController, QFormat, to_fixed_point

jax.config.update("jax_enable_x64", True)

FLOAT_TOKEN = re.compile(r"\b(float|double)\b")

TS, KI, KP = 1e-3, 6.0, 2.0
N_STEPS = 200
PID_DT = 1e-3


def _pi_step(x: Any, e: Any) -> tuple[Any, Any]:
    """A PI controller step: integrator state ``x``, error ``e``."""
    return x + TS * KI * e, KP * e + x


def _pi_errors() -> list[tuple[np.ndarray]]:
    k = np.arange(N_STEPS)
    rng = np.random.default_rng(7)
    e = 0.8 * np.sin(2 * np.pi * k / 50) + 0.15 * rng.uniform(-1.0, 1.0, N_STEPS)
    return [(np.array(v),) for v in e]


def _pi_controller(word_length: int, **kw: Any) -> FixedPointController:
    return to_fixed_point(
        _pi_step,
        in_ranges=((-2.0, 2.0), (-1.0, 1.0)),
        word_length=word_length,
        feedback={0: 0},
        **kw,
    )


def _saturated_pid_step() -> Any:
    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=40.0,
        ki=60.0,
        kd=0.05,
        dt=PID_DT,
        output_min=-1.5,
        output_max=1.5,
        anti_windup_method="back_calc",
        name="pid",
    )
    return lowering.discrete_step(pid, input_shapes=((), ()))


def _pid_inputs() -> list[tuple[np.ndarray, np.ndarray]]:
    t = np.arange(N_STEPS) * PID_DT
    y = np.sin(30.0 * t) + 0.3 * np.sin(170.0 * t)
    return [(np.array(1.0), np.array(v)) for v in y]


def _float_run(
    fn: Any, x0: np.ndarray, inputs: list[tuple[np.ndarray, ...]]
) -> tuple[list[tuple[np.ndarray, ...]], list[list[np.ndarray]]]:
    """The float controller in closed loop: the records it saw (state and
    inputs at every step) and its outputs."""
    step = jax.jit(fn)
    x = np.asarray(x0, dtype=np.float64)
    records, outputs = [], []
    for args in inputs:
        records.append((x.copy(), *args))
        out = [np.asarray(v) for v in step(x, *args)]
        outputs.append(out)
        x = out[0].reshape(x.shape)
    return records, outputs


def _fixed_run(
    ctrl: FixedPointController, x0: np.ndarray, inputs: list[tuple[np.ndarray, ...]]
) -> list[list[np.ndarray]]:
    """The model in closed loop: raw outputs at every step, the raw state fed
    back unchanged."""
    x = ctrl.quantize_input(0, x0)
    raws = []
    for args in inputs:
        quantized = [ctrl.quantize_input(i + 1, a) for i, a in enumerate(args)]
        out = list(ctrl.step_int(x, *quantized))
        raws.append(out)
        x = out[0]
    return raws


def _worst_errors(
    ctrl: FixedPointController,
    raws: list[list[np.ndarray]],
    want: list[list[np.ndarray]],
) -> list[float]:
    worst = [0.0] * len(ctrl.output_shapes)
    for raw, ref in zip(raws, want):
        for o, (r, w) in enumerate(zip(raw, ref)):
            got = ctrl.dequantize_output(o, r)
            worst[o] = max(worst[o], float(np.max(np.abs(got - w))))
    return worst


# ---------------------------------------------------------------------------
# 1. The repro: a gain converts to integer-only C within its bound.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_gain_converts_to_integer_only_c_within_its_bound() -> None:
    ctrl = lowering.to_fixed_point(
        lambda x: 2.0 * x, in_ranges=((-1.0, 1.0),), word_length=16
    )
    assert FLOAT_TOKEN.search(ctrl.c_source) is None
    assert re.findall(r"#include\s*(\S+)", ctrl.c_source) == ["<stdint.h>"]
    assert "void fx_step(const int16_t *in0, int16_t *out0)" in ctrl.c_source
    bound = ctrl.report.step_bound[0]
    # Input quantization (half an LSB of Q1.14) doubled; the gain is exact.
    assert bound == pytest.approx(2.0**-14, rel=1e-9)
    for x in np.linspace(-1.0, 1.0, 401):
        assert abs(float(ctrl(x)) - 2.0 * x) <= bound


# ---------------------------------------------------------------------------
# 2. Step functions run in closed loop within their stated bound.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("word_length", [16, 32])
def test_pi_step_stays_within_its_bound_over_a_run(word_length: int) -> None:
    """Stated ranges; the state fed back in float and in fixed point."""
    ctrl = _pi_controller(word_length)
    assert ctrl.output_formats[0] == ctrl.input_formats[0]  # state round-trips
    inputs = _pi_errors()
    x0 = np.array(0.0)
    _, want = _float_run(_pi_step, x0, inputs)
    worst = _worst_errors(ctrl, _fixed_run(ctrl, x0, inputs), want)
    bound = ctrl.error_bound_over(N_STEPS)
    assert all(w <= b for w, b in zip(worst, bound)), (worst, bound)
    assert max(bound) < 0.02 * 2.0 ** (16 - word_length)


@pytest.mark.unit
@pytest.mark.parametrize("word_length", [16, 32])
def test_saturated_jaxonomy_pid_stays_within_its_bound_over_a_run(
    word_length: int,
) -> None:
    """Recorded ranges: jaxonomy's PIDController2DOF with output limits and
    back-calculation anti-windup, through discrete_step."""
    step = _saturated_pid_step()
    inputs = _pid_inputs()
    records, want = _float_run(step.fn, step.initial_state, inputs)
    assert max(abs(float(o[1])) for o in want) == 1.5  # the limit is reached
    ctrl = to_fixed_point(step, recorded=records, word_length=word_length)
    assert ctrl.feedback == {0: 0}
    assert {"max", "min"} <= {ins.kind for ins in ctrl._program.temps}
    worst = _worst_errors(ctrl, _fixed_run(ctrl, step.initial_state, inputs), want)
    bound = ctrl.error_bound_over(N_STEPS)
    assert all(w <= b for w, b in zip(worst, bound)), (worst, bound)
    assert all(np.isfinite(bound))


@pytest.mark.unit
def test_lqr_gain_stays_within_its_step_bound() -> None:
    k = np.array([[1.3, -0.4, 2.2, 0.0], [0.05, 7.5, -3.1, 0.9]])
    ctrl = to_fixed_point(
        lambda x: -(k @ x), in_ranges=((-1.5, 1.5),), in_shapes=((4,),)
    )
    bound = ctrl.report.step_bound[0]
    rng = np.random.default_rng(3)
    for _ in range(200):
        x = rng.uniform(-1.5, 1.5, 4)
        assert np.max(np.abs(ctrl(x) - (-(k @ x)))) <= bound


# ---------------------------------------------------------------------------
# 3. The generated C is bit-exact with the Python model.
# ---------------------------------------------------------------------------

_HARNESS = """\
#include <stdio.h>
#include <stdint.h>
#include "ctrl.c"

static const {ctype} inputs[{n}][{width}] = {{
{rows}
}};

int main(void)
{{
    {ctype} state[{n_state}] = {{ {x0} }};
    {ctype} u[{n_u}];
    int k;
    int j;
    for (k = 0; k < {n}; k++) {{
        /* The state is updated in place: out0 shares in0's buffer. */
        {call};
        for (j = 0; j < {n_state}; j++) {{
            printf("%ld ", (long)state[j]);
        }}
        for (j = 0; j < {n_u}; j++) {{
            printf("%ld ", (long)u[j]);
        }}
        printf("\\n");
    }}
    return 0;
}}
"""


def _run_c(
    ctrl: FixedPointController,
    x0: np.ndarray,
    inputs: list[tuple[np.ndarray, ...]],
    tmp_path: Path,
) -> list[list[int]]:
    ctype = ctrl.input_formats[0].ctype
    rows = []
    for args in inputs:
        quantized = [ctrl.quantize_input(i + 1, a) for i, a in enumerate(args)]
        flat = [int(v) for q in quantized for v in np.asarray(q).reshape(-1)]
        rows.append("    { " + ", ".join(map(str, flat)) + " },")
    width = len(ctrl.input_shapes) - 1
    offsets = np.cumsum([0] + [int(np.prod(s)) for s in ctrl.input_shapes[1:]])
    args_c = [f"&inputs[k][{offsets[i]}]" for i in range(width)]
    call = f"{ctrl.name}(state, {', '.join(args_c)}, state, u)"
    x_raw = [int(v) for v in np.asarray(ctrl.quantize_input(0, x0)).reshape(-1)]
    (tmp_path / "ctrl.c").write_text(ctrl.c_source)
    (tmp_path / "main.c").write_text(
        _HARNESS.format(
            ctype=ctype,
            n=len(inputs),
            width=int(offsets[-1]),
            rows="\n".join(rows),
            n_state=len(x_raw),
            x0=", ".join(map(str, x_raw)),
            n_u=int(np.prod(ctrl.output_shapes[1])),
            call=call,
        )
    )
    exe = tmp_path / "harness"
    subprocess.run(
        [
            "cc",
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(tmp_path / "main.c"),
            "-o",
            str(exe),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    run = subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True, timeout=60
    )
    return [[int(v) for v in line.split()] for line in run.stdout.splitlines()]


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
@pytest.mark.parametrize(
    "case, word_length, rounding, overflow",
    [
        ("pi", 16, "nearest", "saturate"),
        ("pid", 16, "nearest", "saturate"),
        ("pid", 32, "floor", "wrap"),
    ],
)
def test_generated_c_is_bit_exact_with_step_int(
    case: str, word_length: int, rounding: str, overflow: str, tmp_path: Path
) -> None:
    if case == "pi":
        ctrl = _pi_controller(word_length, rounding=rounding, overflow=overflow)
        x0, inputs = np.array(0.0), _pi_errors()
    else:
        step = _saturated_pid_step()
        x0, inputs = step.initial_state, _pid_inputs()
        records, _ = _float_run(step.fn, x0, inputs)
        ctrl = to_fixed_point(
            step,
            recorded=records,
            word_length=word_length,
            rounding=rounding,  # type: ignore[arg-type]
            overflow=overflow,  # type: ignore[arg-type]
        )
    want = [
        [int(v) for o in out for v in np.asarray(o).reshape(-1)]
        for out in _fixed_run(ctrl, x0, inputs)
    ]
    assert _run_c(ctrl, x0, inputs, tmp_path) == want


# ---------------------------------------------------------------------------
# 4. No soft-float on a Cortex-M0.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None
    or shutil.which("arm-none-eabi-nm") is None,
    reason="arm-none-eabi-gcc / arm-none-eabi-nm not on PATH",
)
@pytest.mark.parametrize("word_length", [16, 32])
def test_c_compiles_for_cortex_m0_without_soft_float(
    word_length: int, tmp_path: Path
) -> None:
    step = _saturated_pid_step()
    records, _ = _float_run(step.fn, step.initial_state, _pid_inputs())
    ctrl = to_fixed_point(step, recorded=records, word_length=word_length)
    src = tmp_path / "ctrl.c"
    obj = tmp_path / "ctrl.o"
    src.write_text(ctrl.c_source)
    subprocess.run(
        [
            "arm-none-eabi-gcc",
            "-mcpu=cortex-m0",
            "-mthumb",
            "-mfloat-abi=soft",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(src),
            "-o",
            str(obj),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    nm = subprocess.run(
        ["arm-none-eabi-nm", str(obj)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    assert re.search(r"\bfx_step\b", nm)
    assert re.search(r"__aeabi_(?:[fd]\w*|\w*2[fd])\b", nm) is None, nm
    undefined = [line.split()[-1] for line in nm.splitlines() if " U " in line]
    # Only the integer run-time helpers (64-bit multiply and shift) remain.
    assert all(sym.startswith("__aeabi_l") for sym in undefined), undefined


# ---------------------------------------------------------------------------
# 5. Rounding and overflow as stated.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a_value_past_its_range_saturates_or_wraps() -> None:
    sat = to_fixed_point(lambda x: x, in_ranges=((-1.0, 1.0),))
    wrap = to_fixed_point(lambda x: x, in_ranges=((-1.0, 1.0),), overflow="wrap")
    assert str(sat.input_formats[0]) == "Q1.14"  # [-1, 1] needs the 1.0
    assert int(sat.quantize_input(0, 5.0)) == 32767
    assert float(sat(5.0)) == 2.0 - 2.0**-14
    assert int(sat.quantize_input(0, -5.0)) == -32768
    assert float(sat(-5.0)) == -2.0
    # 5 * 2**14 = 81920 wraps to 81920 - 65536 = 16384, i.e. 1.0.
    assert int(wrap.quantize_input(0, 5.0)) == 16384
    assert float(wrap(5.0)) == 1.0


@pytest.mark.unit
def test_an_operation_past_its_range_saturates_or_wraps() -> None:
    def triple(x: Any) -> Any:
        return 3.0 * x

    sat = to_fixed_point(triple, in_ranges=((-1.0, 1.0),))
    wrap = to_fixed_point(triple, in_ranges=((-1.0, 1.0),), overflow="wrap")
    assert str(sat.output_formats[0]) == "Q2.13"  # [-3, 3]
    # Raw -32768 is -2.0 in Q1.14, past the stated range; 3 * -2.0 = -6.0
    # does not fit Q2.13 ([-4, 4)).
    assert int(sat.step_int(np.int16(-32768))) == -32768  # -4.0
    assert wrap.output_formats[0] == sat.output_formats[0]
    assert int(wrap.step_int(np.int16(-32768))) == 16384  # -6.0 + 8.0 = 2.0


@pytest.mark.unit
def test_requantization_rounds_to_nearest_or_floor() -> None:
    def add(x: Any, y: Any) -> Any:
        return x + y

    ranges = ((-1.0, 1.0), (-1.0, 1.0))
    nearest = to_fixed_point(add, in_ranges=ranges)
    floor = to_fixed_point(add, in_ranges=ranges, rounding="floor")
    # Q1.14 + Q1.14 -> Q2.13: one bit is shifted out.
    assert str(nearest.output_formats[0]) == "Q2.13"
    one, minus_one, zero = np.int16(1), np.int16(-1), np.int16(0)
    assert int(nearest.step_int(one, zero)) == 1  # +0.5 LSB rounds up
    assert int(floor.step_int(one, zero)) == 0
    assert int(nearest.step_int(minus_one, zero)) == 0  # -0.5 LSB: tie up
    assert int(floor.step_int(minus_one, zero)) == -1
    assert int(nearest.step_int(np.int16(3), zero)) == 2  # 1.5 LSB
    assert int(floor.step_int(np.int16(3), zero)) == 1
    # Quantizing an input rounds the same way: 0.6 LSB of Q1.14.
    assert int(nearest.quantize_input(0, 0.6 * 2.0**-14)) == 1
    assert int(floor.quantize_input(0, 0.6 * 2.0**-14)) == 0
    assert int(floor.quantize_input(0, -0.4 * 2.0**-14)) == -1
    assert floor.report.step_bound[0] == pytest.approx(
        2 * nearest.report.step_bound[0], rel=1e-9
    )


# ---------------------------------------------------------------------------
# 6. What does not convert is refused by name.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "fn, op",
    [
        (jnp.sin, "fixed-point[sin]"),
        (lambda x: 1.0 / x, "fixed-point[div]"),
        (lambda x: jnp.where(x > 0.0, x, 0.5 * x), "fixed-point[gt]"),
    ],
)
def test_an_unsupported_operation_is_refused_by_name(fn: Any, op: str) -> None:
    with pytest.raises(CoverageError) as excinfo:
        to_fixed_point(fn, in_ranges=((-1.0, 1.0),))
    assert excinfo.value.op == op
    assert op.split("[")[1].rstrip("]") in str(excinfo.value)
    assert excinfo.value.suggestion


@pytest.mark.unit
def test_an_unsupported_word_length_is_refused() -> None:
    with pytest.raises(CoverageError) as excinfo:
        to_fixed_point(lambda x: x, in_ranges=((-1.0, 1.0),), word_length=8)
    assert excinfo.value.op == "fixed-point[word_length]"


@pytest.mark.unit
def test_missing_ranges_are_refused() -> None:
    with pytest.raises(CoverageError) as excinfo:
        to_fixed_point(lambda x: x, in_shapes=((),))
    assert excinfo.value.op == "fixed-point[range]"


# ---------------------------------------------------------------------------
# 7. The manifest record names every input and output with its format.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_manifest_entries_name_every_input_and_output_with_its_format() -> None:
    names = {"input_names": ("x", "e"), "output_names": ("x_next", "u")}
    ctrl = _pi_controller(16, **names)
    entries = ctrl.manifest_entries()
    assert entries == {
        "fixed-point:x": "Q2.13/int16/nearest/saturate",
        "fixed-point:e": "Q1.14/int16/nearest/saturate",
        "fixed-point:x_next": "Q2.13/int16/nearest/saturate",
        "fixed-point:u": "Q3.12/int16/nearest/saturate",
    }
    again = _pi_controller(16, **names)
    assert again.manifest_entries() == entries  # deterministic
    assert again.c_source == ctrl.c_source
    signature = "const int16_t *x, const int16_t *e, int16_t *x_next, int16_t *u"
    assert signature in ctrl.c_source
    default = _pi_controller(32, rounding="floor", overflow="wrap")
    assert set(default.manifest_entries()) == {
        "fixed-point:in0",
        "fixed-point:in1",
        "fixed-point:out0",
        "fixed-point:out1",
    }
    assert all(
        v.endswith("/int32/floor/wrap") for v in default.manifest_entries().values()
    )


# ---------------------------------------------------------------------------
# Formats.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_formats_take_their_integer_bits_from_the_range() -> None:
    ctrl = to_fixed_point(
        lambda x: 0.001 * x, in_ranges=((-5.0, 5.0),), input_names=("x",)
    )
    fmts = ctrl.report.formats
    assert str(fmts["x"]) == "Q3.12"
    assert fmts["x"] == QFormat(16, 3, 12)
    # 0.001 * [-5, 5] = [-0.005, 0.005]: below 2**-7, so negative int bits.
    assert str(fmts["out0"]) == "Q-7.22"
    assert set(fmts) == {"x", "t0", "out0"}
    wide = to_fixed_point(lambda x: x, in_ranges=((-5.0, 5.0),), word_length=32)
    assert str(wide.input_formats[0]) == "Q3.28"
    with pytest.raises(CoverageError):
        QFormat(16, 3, 13)


@pytest.mark.unit
def test_recorded_and_stated_ranges_combine() -> None:
    recorded = [(np.array(v),) for v in (-0.2, 0.1, 3.5)]
    both = to_fixed_point(lambda x: x, in_ranges=((-1.0, 1.0),), recorded=recorded)
    assert both.report.ranges["in0"] == (-1.0, 3.5)
    assert str(both.input_formats[0]) == "Q2.13"
    alone = to_fixed_point(lambda x: x, recorded=recorded)
    assert alone.input_shapes == ((),)
    assert alone.report.ranges["in0"] == (-0.2, 3.5)


# ---------------------------------------------------------------------------
# A word length per signal.
# ---------------------------------------------------------------------------

VOLT_STEPS = 400


def _voltage_pid_step() -> Any:
    """jaxonomy's PIDController2DOF driving a voltage limited to +-12 V, with
    back-calculation anti-windup."""
    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=2.0,
        ki=6.0,
        kd=0.0,
        dt=PID_DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.1 / 6.0,
        name="pid",
    )
    return lowering.discrete_step(pid, input_shapes=((), ()))


def _voltage_inputs() -> list[tuple[np.ndarray, np.ndarray]]:
    """Setpoint 0 against a measurement sine of amplitude 50 at 40 Hz."""
    t = np.arange(VOLT_STEPS) * PID_DT
    y = 50.0 * np.sin(2 * np.pi * 40.0 * t)
    return [(np.array(0.0), np.array(v)) for v in y]


_VOLT_NAMES: dict[str, Any] = {
    "input_names": ("state", "r", "y"),
    "output_names": ("next_state", "u"),
}


def _voltage_controller(**kw: Any) -> tuple[Any, FixedPointController, list[Any]]:
    step = _voltage_pid_step()
    records, want = _float_run(step.fn, step.initial_state, _voltage_inputs())
    ctrl = to_fixed_point(step, recorded=records, **_VOLT_NAMES, **kw)
    return step, ctrl, want


@pytest.mark.unit
def test_a_wide_state_keeps_the_pid_voltage_close_to_the_float_run() -> None:
    step, mixed, want = _voltage_controller(word_lengths={"state": 32})
    fmts = mixed.report.formats
    assert fmts["state"].word_length == 32
    assert fmts["next_state"].word_length == 32  # fed back: the state's format
    assert fmts["next_state"] == fmts["state"]
    assert [fmts[n].word_length for n in ("r", "y", "u")] == [16, 16, 16]
    inputs = _voltage_inputs()
    worst = _worst_errors(mixed, _fixed_run(mixed, step.initial_state, inputs), want)
    bound = mixed.error_bound_over(VOLT_STEPS)
    assert all(w <= b for w, b in zip(worst, bound)), (worst, bound)

    _, narrow, _ = _voltage_controller()
    narrow_worst = _worst_errors(
        narrow, _fixed_run(narrow, step.initial_state, inputs), want
    )
    assert worst[1] < narrow_worst[1] / 10  # the voltage, against all 16-bit
    assert bound[1] < 0.05  # volts, over the whole run

    entries = mixed.manifest_entries()
    assert entries["fixed-point:state"].endswith("/int32/nearest/saturate")
    assert entries["fixed-point:next_state"] == entries["fixed-point:state"]
    assert entries["fixed-point:u"] == f"{fmts['u']}/int16/nearest/saturate"
    assert entries["fixed-point:y"].endswith("/int16/nearest/saturate")


@pytest.mark.unit
def test_the_all_16_bit_pid_run_bound_holds_and_stays_under_the_voltage_limit() -> None:
    """Saturation the bound cannot rule out breaks the cancellation in
    ``u - clip(u)``; deciding that with the tighter bound keeps the run bound
    linear in the number of steps instead of geometric."""
    step, narrow, want = _voltage_controller()
    worst = _worst_errors(
        narrow, _fixed_run(narrow, step.initial_state, _voltage_inputs()), want
    )
    bound = narrow.error_bound_over(VOLT_STEPS)
    assert all(w <= b for w, b in zip(worst, bound)), (worst, bound)
    assert bound[1] < 12.0  # volts: below the output limit


@pytest.mark.unit
def test_an_intermediate_takes_the_widest_word_length_it_reads() -> None:
    ctrl = to_fixed_point(
        lambda x, e: (x + 0.003 * e, 0.8 * e + x),
        in_ranges=((-10.0, 10.0), (-5.0, 5.0)),
        word_lengths={"in0": 32},
        feedback={0: 0},
    )
    widths = {
        (ins.kind, tuple(op.src for op in ins.operands)): ins.fmt.word_length
        for ins in ctrl._program.temps
    }
    assert widths[("mul", ("in", "const"))] == 16  # 0.003 * e, 0.8 * e: e only
    assert widths[("add", ("in", "t"))] == 32  # x + 0.003 * e reads the wide x
    assert widths[("add", ("t", "in"))] == 32  # 0.8 * e + x
    assert ctrl.output_formats[0].word_length == 32  # fed back into x
    assert ctrl.output_formats[1].word_length == 16  # requantized to its own
    x, e = 7.25, -3.5
    got = ctrl(x, e)
    assert abs(float(got[0]) - (x + 0.003 * e)) <= ctrl.report.step_bound[0]
    assert abs(float(got[1]) - (0.8 * e + x)) <= ctrl.report.step_bound[1]


def _run_c_typed(
    ctrl: FixedPointController,
    x0: np.ndarray,
    inputs: list[tuple[np.ndarray, ...]],
    tmp_path: Path,
) -> list[list[int]]:
    """The C in a harness: each input sequence in a table of its own type,
    the state updated in place."""
    tables, args_c = [], []
    for i, fmt in enumerate(ctrl.input_formats[1:], start=1):
        size = int(np.prod(ctrl.input_shapes[i]))
        rows = []
        for args in inputs:
            q = np.asarray(ctrl.quantize_input(i, args[i - 1])).reshape(-1)
            rows.append("    { " + ", ".join(str(int(v)) for v in q) + " },")
        tables.append(
            f"static const {fmt.ctype} seq{i}[{len(inputs)}][{size}] = {{\n"
            + "\n".join(rows)
            + "\n};"
        )
        args_c.append(f"seq{i}[k]")
    x_raw = [int(v) for v in np.asarray(ctrl.quantize_input(0, x0)).reshape(-1)]
    n_u = int(np.prod(ctrl.output_shapes[1]))
    main = "\n".join(
        [
            "#include <stdio.h>",
            "#include <stdint.h>",
            '#include "ctrl.c"',
            *tables,
            "int main(void)",
            "{",
            f"    {ctrl.input_formats[0].ctype} state[{len(x_raw)}] = "
            f"{{ {', '.join(map(str, x_raw))} }};",
            f"    {ctrl.output_formats[1].ctype} u[{n_u}];",
            "    int k;",
            "    int j;",
            f"    for (k = 0; k < {len(inputs)}; k++) {{",
            f"        {ctrl.name}(state, {', '.join(args_c)}, state, u);",
            f"        for (j = 0; j < {len(x_raw)}; j++) {{",
            '            printf("%ld ", (long)state[j]);',
            "        }",
            f"        for (j = 0; j < {n_u}; j++) {{",
            '            printf("%ld ", (long)u[j]);',
            "        }",
            '        printf("\\n");',
            "    }",
            "    return 0;",
            "}",
            "",
        ]
    )
    (tmp_path / "ctrl.c").write_text(ctrl.c_source)
    (tmp_path / "main.c").write_text(main)
    exe = tmp_path / "harness"
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
        + [str(tmp_path / "main.c"), "-o", str(exe)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    run = subprocess.run(
        [str(exe)], check=True, capture_output=True, text=True, timeout=60
    )
    return [[int(v) for v in line.split()] for line in run.stdout.splitlines()]


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
@pytest.mark.parametrize(
    "rounding, overflow", [("nearest", "saturate"), ("floor", "wrap")]
)
def test_mixed_word_length_c_is_bit_exact_with_step_int(
    rounding: str, overflow: str, tmp_path: Path
) -> None:
    step, ctrl, _ = _voltage_controller(
        word_lengths={"state": 32}, rounding=rounding, overflow=overflow
    )
    signature = (
        "void fx_step(const int32_t *state, const int16_t *r, const int16_t *y, "
        "int32_t *next_state, int16_t *u)"
    )
    assert signature in ctrl.c_source
    assert FLOAT_TOKEN.search(ctrl.c_source) is None
    assert re.findall(r"#include\s*(\S+)", ctrl.c_source) == ["<stdint.h>"]
    inputs = _voltage_inputs()
    want = [
        [int(v) for o in out for v in np.asarray(o).reshape(-1)]
        for out in _fixed_run(ctrl, step.initial_state, inputs)
    ]
    assert _run_c_typed(ctrl, step.initial_state, inputs, tmp_path) == want


@pytest.mark.unit
@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None
    or shutil.which("arm-none-eabi-nm") is None,
    reason="arm-none-eabi-gcc / arm-none-eabi-nm not on PATH",
)
def test_mixed_word_length_c_compiles_for_cortex_m0_without_soft_float(
    tmp_path: Path,
) -> None:
    _, ctrl, _ = _voltage_controller(word_lengths={"state": 32})
    src, obj = tmp_path / "ctrl.c", tmp_path / "ctrl.o"
    src.write_text(ctrl.c_source)
    subprocess.run(
        ["arm-none-eabi-gcc", "-mcpu=cortex-m0", "-mthumb", "-mfloat-abi=soft"]
        + ["-O2", "-Wall", "-Wextra", "-Werror", "-c", str(src), "-o", str(obj)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    nm = subprocess.run(
        ["arm-none-eabi-nm", str(obj)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout
    assert re.search(r"\bfx_step\b", nm)
    assert re.search(r"__aeabi_(?:[fd]\w*|\w*2[fd])\b", nm) is None, nm
    undefined = [line.split()[-1] for line in nm.splitlines() if " U " in line]
    assert all(sym.startswith("__aeabi_l") for sym in undefined), undefined


@pytest.mark.unit
@pytest.mark.parametrize(
    "word_lengths, named",
    [
        ({"velocity": 32}, "velocity"),
        ({"state": 24}, "state"),
        ({"u": True}, "u"),
        ({"state": 32, "next_state": 16}, "next_state"),
    ],
)
def test_word_lengths_refuse_an_unknown_signal_or_a_bad_width(
    word_lengths: dict[str, Any], named: str
) -> None:
    with pytest.raises(CoverageError) as excinfo:
        to_fixed_point(
            _pi_step,
            in_ranges=((-2.0, 2.0), (-1.0, 1.0)),
            feedback={0: 0},
            input_names=("state", "e"),
            output_names=("next_state", "u"),
            word_lengths=word_lengths,
        )
    assert excinfo.value.op == "fixed-point[word_lengths]"
    assert repr(named) in str(excinfo.value.args[0])
