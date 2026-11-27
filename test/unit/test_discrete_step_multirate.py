# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A multi-rate jaxonomy diagram lowers as one step at its base rate.

By the single-tasking norm of embedded code generators,
:func:`jaxility.lowering.discrete_step` turns a diagram whose blocks update at
more than one rate into one step at the fastest rate. A tick count kept in the
state says which rates hit at each step, so each slower block updates only on
its own sample hit; the time an update reads is the count's, and an event
that starts after ``t = 0`` waits for its start count. A signal that crosses
rates must go through a rate transition at the slower rate (a
``ZeroOrderHold`` or a ``UnitDelay``); one that does not is refused with both
blocks named.

The lowered step is checked against jaxonomy's own ``simulate`` of the same
diagram on the base-rate grid: the same float64 bits at every sample, over
1,200 samples, the simulation's inputs replayed into the step. The simulation
runs op by op (``jax.disable_jit``), each operation rounded once, as the
lowered step and its C compute; compiled, XLA fuses some of jaxonomy's own
operations, and the simulation then differs from itself by up to one ulp
(4.4e-16 on the two-rate cascade's 1.5 to 3.2 range).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import CoverageError
from jaxility.lowering import discrete_step, to_fixed_point, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

FAST, SLOW, SUPERVISOR = 1e-3, 5e-3, 2e-2
N = 1200
_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _cascade(three: bool = False):
    """A speed loop at 5 ms over a current loop at 1 ms (and, with ``three``, a
    supervisor at 20 ms trimming the speed setpoint), every crossing through a
    rate transition at the slower rate: the measurement sampled by a hold at
    1 ms and again by holds at 5 ms and 20 ms; each slower loop's command
    held by a unit delay at its own rate before the faster loop reads it."""
    b = jaxonomy.DiagramBuilder()
    y_fast = b.add(lib.ZeroOrderHold(dt=FAST, name="y fast"))
    y_slow = b.add(lib.ZeroOrderHold(dt=SLOW, name="y slow"))
    b.connect(y_fast.output_ports[0], y_slow.input_ports[0])
    outer_error = b.add(
        lib.Adder(
            3 if three else 2, operators="++-" if three else "+-", name="outer error"
        )
    )
    outer = b.add(lib.PIDDiscrete(kp=1.5, ki=4.0, kd=0.0, dt=SLOW, name="outer"))
    setpoint = b.add(lib.UnitDelay(dt=SLOW, initial_state=0.0, name="setpoint hold"))
    inner_error = b.add(lib.Adder(2, operators="+-", name="inner error"))
    inner = b.add(lib.PIDDiscrete(kp=2.0, ki=30.0, kd=0.001, dt=FAST, name="inner"))
    b.connect(y_slow.output_ports[0], outer_error.input_ports[2 if three else 1])
    b.connect(outer_error.output_ports[0], outer.input_ports[0])
    b.connect(outer.output_ports[0], setpoint.input_ports[0])
    b.connect(setpoint.output_ports[0], inner_error.input_ports[0])
    b.connect(y_fast.output_ports[0], inner_error.input_ports[1])
    b.connect(inner_error.output_ports[0], inner.input_ports[0])
    if three:
        y_sup = b.add(lib.ZeroOrderHold(dt=SUPERVISOR, name="y supervisor"))
        sup = b.add(
            lib.PIDDiscrete(kp=0.2, ki=0.5, kd=0.0, dt=SUPERVISOR, name="supervisor")
        )
        trim = b.add(lib.UnitDelay(dt=SUPERVISOR, initial_state=0.0, name="trim hold"))
        b.connect(y_slow.output_ports[0], y_sup.input_ports[0])
        b.connect(y_sup.output_ports[0], sup.input_ports[0])
        b.connect(sup.output_ports[0], trim.input_ports[0])
        b.connect(trim.output_ports[0], outer_error.input_ports[1])
    b.export_input(outer_error.input_ports[0], "r")
    b.export_input(y_fast.input_ports[0], "y")
    b.export_output(inner.output_ports[0], "u")
    return b.build(name="cascade3" if three else "cascade")


def _simulated(make, n: int = N, inputs: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """jaxonomy's simulation of ``make()`` driven by a setpoint of 1 and a sine
    measurement, run op by op: the measurement and the output at each
    base-rate sample, as recorded at the sample (after its update)."""
    b = jaxonomy.DiagramBuilder()
    c = b.add(make())
    y = b.add(lib.Sine(frequency=7.0, amplitude=0.8, name="y"))
    if inputs == 2:
        r = b.add(lib.Constant(1.0, name="r"))
        b.connect(r.output_ports[0], c.input_ports[0])
    if inputs:
        b.connect(y.output_ports[0], c.input_ports[inputs - 1])
    d = b.build()
    with jax.disable_jit():  # op by op, each operation rounded once
        res = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, (n - 1) * FAST + FAST / 4),
            recorded_signals={"u": c.output_ports[0], "y": y.output_ports[0]},
        )
    t = np.asarray(res.time)
    y_at, u_at = np.asarray(res.outputs["y"]), np.asarray(res.outputs["u"])
    last = [
        np.flatnonzero(np.isclose(t, k * FAST, rtol=0, atol=1e-12))[-1]
        for k in range(n)
    ]
    return y_at[last].astype(np.float64), u_at[last].astype(np.float64)


def _stepped(call, x0, ys: np.ndarray, setpoint: bool = True) -> np.ndarray:
    x, got = np.asarray(x0), []
    for y in ys:
        args = (np.array(1.0), np.array(y)) if setpoint else (np.array(y),)
        out = call(x, *args)
        x = np.asarray(out[0]).reshape(np.shape(x0))
        got.append(float(np.asarray(out[1]).ravel()[0]))
    return np.asarray(got)


@pytest.mark.unit
@pytest.mark.parametrize("three", [False, True], ids=["two rates", "three rates"])
def test_a_multi_rate_cascade_lowers_as_one_base_rate_step_bit_for_bit(three) -> None:
    step = discrete_step(_cascade(three), input_shapes=((), ()))
    assert step.period == FAST
    clock = step.clock
    assert clock is not None
    assert clock.index == step.initial_state.shape[0] - 1
    assert step.initial_state[clock.index] == 0.0
    every = {period: hits for period, _, hits, _ in clock.rates}
    assert every[FAST] == 1 and every[SLOW] == 5
    if three:
        assert every[SUPERVISOR] == 20
    cf = translate(step.fn, in_shapes=step.in_shapes, name="cascade_step")
    assert "cond[sample-hit]" in cf.primitives_used
    ys, want = _simulated(lambda: _cascade(three))
    got = _stepped(cf, step.initial_state, ys)
    np.testing.assert_array_equal(got, want)
    assert np.ptp(want) > 1.0  # the loops move: the comparison is not of zeros


@pytest.mark.unit
@_CC
def test_the_built_c_of_a_two_rate_step_matches_the_simulation_and_verifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    step = discrete_step(_cascade(), input_shapes=((), ()))
    built = build_function(
        step,
        target="host",
        name="cascade_step",
        out_dir=tmp_path,
        build_timestamp_utc=1,
    )
    ys, want = _simulated(_cascade)
    states, (u,) = built.run_steps(step.initial_state, [(1.0, y) for y in ys])
    np.testing.assert_array_equal(np.asarray(u).ravel(), want)
    assert states[-1][step.clock.index] == N  # one tick per step
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    capsys.readouterr()
    assert code == 0


@pytest.mark.unit
def test_a_rate_crossing_without_a_rate_transition_is_refused_naming_both_blocks() -> (
    None
):
    b = jaxonomy.DiagramBuilder()
    outer = b.add(lib.PIDDiscrete(kp=1.0, ki=1.0, kd=0.0, dt=SLOW, name="outer"))
    inner = b.add(lib.PIDDiscrete(kp=2.0, ki=1.0, kd=0.0, dt=FAST, name="inner"))
    b.connect(outer.output_ports[0], inner.input_ports[0])
    b.export_input(outer.input_ports[0], "e")
    b.export_output(inner.output_ports[0], "u")
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(b.build(name="no_transition"), input_shapes=((),))
    err = excinfo.value
    assert err.op == "jaxonomy[rate-crossing]"
    assert "'outer'" in str(err) and "'inner'" in str(err)
    assert {row.block for row in err.unsupported} == {"outer", "inner"}
    assert "UnitDelay" in err.suggestion and "KNOWN_GAPS.md" in err.suggestion


@pytest.mark.unit
def test_a_hold_at_the_faster_rate_is_no_rate_transition() -> None:
    # Slow to fast, the hold is the faster block's: the crossing is the slow
    # loop's output into it, which no block at the slower rate holds.
    b = jaxonomy.DiagramBuilder()
    outer = b.add(lib.PIDDiscrete(kp=1.0, ki=1.0, kd=0.0, dt=SLOW, name="outer"))
    hold = b.add(lib.ZeroOrderHold(dt=FAST, name="fast hold"))
    inner = b.add(lib.PIDDiscrete(kp=2.0, ki=1.0, kd=0.0, dt=FAST, name="inner"))
    b.connect(outer.output_ports[0], hold.input_ports[0])
    b.connect(hold.output_ports[0], inner.input_ports[0])
    b.export_input(outer.input_ports[0], "e")
    b.export_output(inner.output_ports[0], "u")
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(b.build(name="fast_hold"), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[rate-crossing]"
    assert "'outer'" in str(excinfo.value) and "'fast hold'" in str(excinfo.value)


@pytest.mark.unit
def test_a_crossing_through_a_memoryless_block_names_the_block_it_enters() -> None:
    # The gain takes the slow rate it reads; the crossing is where the slow
    # signal leaves it for the fast loop.
    b = jaxonomy.DiagramBuilder()
    outer = b.add(lib.PIDDiscrete(kp=1.0, ki=1.0, kd=0.0, dt=SLOW, name="outer"))
    gain = b.add(lib.Gain(2.0, name="gain"))
    inner = b.add(lib.PIDDiscrete(kp=2.0, ki=1.0, kd=0.0, dt=FAST, name="inner"))
    b.connect(outer.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], inner.input_ports[0])
    b.export_input(outer.input_ports[0], "e")
    b.export_output(inner.output_ports[0], "u")
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(b.build(name="through_gain"), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[rate-crossing]"
    assert "'gain'" in str(excinfo.value) and "'inner'" in str(excinfo.value)


@pytest.mark.unit
def test_a_rate_that_is_no_whole_multiple_of_the_base_rate_is_refused() -> None:
    b = jaxonomy.DiagramBuilder()
    fast = b.add(lib.ZeroOrderHold(dt=FAST, name="fast"))
    slow = b.add(lib.ZeroOrderHold(dt=1.5 * FAST, name="slow"))
    b.connect(fast.output_ports[0], slow.input_ports[0])
    b.export_input(fast.input_ports[0], "u")
    b.export_output(slow.output_ports[0], "y")
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(b.build(name="ratio"), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[rate-ratio]"
    assert "0.0015" in str(excinfo.value)


@pytest.mark.unit
def test_an_update_that_reads_the_time_takes_it_from_the_tick_count() -> None:
    step = discrete_step(lib.DiscreteClock(dt=FAST, name="clock"), input_shapes=())
    assert step.clock is not None
    cf = translate(step.fn, in_shapes=step.in_shapes, name="clock_step")

    def clock():
        b = jaxonomy.DiagramBuilder()
        c = b.add(lib.DiscreteClock(dt=FAST, name="clock"))
        b.export_output(c.output_ports[0], "t")
        return b.build(name="clock")

    _, want = _simulated(clock, inputs=0)
    x, got = np.asarray(step.initial_state), []
    for _ in range(N):
        x, t = (np.asarray(v) for v in cf(x))
        x = x.reshape(step.initial_state.shape)
        got.append(float(t.ravel()[0]))
    np.testing.assert_array_equal(np.asarray(got), want)
    assert want[-1] == pytest.approx((N - 1) * FAST)


@pytest.mark.unit
def test_an_event_that_starts_after_zero_waits_for_its_start_count() -> None:
    def delayed():
        b = jaxonomy.DiagramBuilder()
        delay = b.add(lib.UnitDelay(dt=FAST, initial_state=0.25, name="delay"))
        b.export_input(delay.input_ports[0], "u")
        b.export_output(delay.output_ports[0], "y")
        return b.build(name="delayed")

    step = discrete_step(delayed(), input_shapes=((),))
    starts = {(period, offset): start for period, offset, _, start in step.clock.rates}
    assert starts[(FAST, FAST)] == 1  # jaxonomy's UnitDelay first updates at t = dt
    cf = translate(step.fn, in_shapes=step.in_shapes, name="delay_step")
    ys, want = _simulated(delayed, inputs=1)
    got = _stepped(cf, step.initial_state, ys, setpoint=False)
    np.testing.assert_array_equal(got, want)
    assert got[0] == 0.25


@pytest.mark.unit
def test_a_step_with_a_tick_count_starts_from_a_context_at_zero() -> None:
    clock = lib.DiscreteClock(dt=FAST, name="clock")
    later = clock.create_context().with_time(0.25)
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(clock, input_shapes=(), context=later)
    assert excinfo.value.op == "jaxonomy[start-time]"


@pytest.mark.unit
def test_a_one_rate_step_keeps_no_tick_count() -> None:
    pid = lib.PIDController2DOF(kp=2.0, ki=6.0, kd=0.0, dt=FAST, name="pid")
    step = discrete_step(pid, input_shapes=((), ()))
    assert step.clock is None
    assert (
        "cond[sample-hit]"
        not in translate(step.fn, in_shapes=step.in_shapes).primitives_used
    )


@pytest.mark.unit
def test_a_branch_on_a_signal_is_still_refused() -> None:
    # Only a predicate of the tick count alone lowers as a branch.
    with pytest.raises(CoverageError) as excinfo:
        translate(lambda x: jnp.where(x > 0.0, x, 0.0), in_shapes=((),))
    assert excinfo.value.op in {"gt", "jnp.where[traced]"}


@pytest.mark.unit
def test_a_multi_rate_step_has_no_fixed_point_form_yet() -> None:
    step = discrete_step(_cascade(), input_shapes=((), ()))
    with pytest.raises(CoverageError) as excinfo:
        to_fixed_point(
            step,
            in_ranges=[
                (np.zeros(step.initial_state.shape), np.ones(step.initial_state.shape)),
                (-1.0, 1.0),
                (-1.0, 1.0),
            ],
            input_names=("x", "r", "y"),
            output_names=("x_next", "u"),
        )
    assert excinfo.value.op == "fixed-point[multi-rate]"
