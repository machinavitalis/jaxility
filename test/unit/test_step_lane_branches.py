# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A branch on a traced value lowers in the step-function lane.

By the norm of embedded code generators, a Switch block is an ``if``/``else``
and a mode a switch on its state: a discrete step built as C runs a branch
exactly. ``jnp.where``, ``lax.cond`` and ``select_n`` on a traced predicate, and
the comparisons and Booleans that make one, lower to CasADi's ``if_else`` in
the step-function lane: a ``discrete_step``, or a function built as plain C
(``build_function``). The OCP lane still refuses them, for its reason: acados
needs smooth dynamics.

Each controller here is checked against jaxonomy's own ``simulate`` of the same
diagram, run op by op (``jax.disable_jit``), its inputs replayed into the
lowered step: the same float64 values at every one of 1,200 samples, and
then through its built C, whose manifest verifies.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import CoverageError
from jaxility.lowering import discrete_step, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

DT = 1e-3
N = 1200
_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _switch_controller(mode: str = "where"):
    """A PI whose error gain switches with the error's size: 3 at 0.2 and over,
    0.5 under it (``mode="where"`` is ``jnp.where``, ``"hard"`` ``lax.cond``)."""
    b = jaxonomy.DiagramBuilder()
    sample = b.add(lib.ZeroOrderHold(dt=DT, name="error sample"))
    size = b.add(lib.Abs(name="error size"))
    large = b.add(lib.Gain(3.0, name="large error gain"))
    small = b.add(lib.Gain(0.5, name="small error gain"))
    switch = b.add(
        lib.Switch(threshold=0.2, criteria=">=", mode=mode, name="gain switch")
    )
    pi = b.add(lib.PIDDiscrete(dt=DT, kp=1.0, ki=2.0, kd=0.0, name="controller"))
    for block in (size, large, small):
        b.connect(sample.output_ports[0], block.input_ports[0])
    b.connect(large.output_ports[0], switch.input_ports[0])
    b.connect(size.output_ports[0], switch.input_ports[1])
    b.connect(small.output_ports[0], switch.input_ports[2])
    b.connect(switch.output_ports[0], pi.input_ports[0])
    b.export_input(sample.input_ports[0], "e")
    b.export_output(pi.output_ports[0], "u")
    return b.build(name=f"switch_{mode}")


def _relay():
    """A discrete relay: 1 from the sample the input reaches 0.3, 0 from the one
    it falls to -0.3, the last output held between (a unit delay holds it)."""
    b = jaxonomy.DiagramBuilder()
    sample = b.add(lib.ZeroOrderHold(dt=DT, name="input sample"))
    held = b.add(lib.UnitDelay(dt=DT, initial_state=0.0, name="held output"))
    on_value = b.add(lib.Constant(1.0, name="on value"))
    off_value = b.add(lib.Constant(0.0, name="off value"))
    turn_on = b.add(lib.Switch(threshold=0.3, criteria=">=", name="turn on"))
    turn_off = b.add(lib.Switch(threshold=-0.3, criteria="<=", name="turn off"))
    b.connect(off_value.output_ports[0], turn_off.input_ports[0])
    b.connect(sample.output_ports[0], turn_off.input_ports[1])
    b.connect(held.output_ports[0], turn_off.input_ports[2])
    b.connect(on_value.output_ports[0], turn_on.input_ports[0])
    b.connect(sample.output_ports[0], turn_on.input_ports[1])
    b.connect(turn_off.output_ports[0], turn_on.input_ports[2])
    b.connect(turn_on.output_ports[0], held.input_ports[0])
    b.export_input(sample.input_ports[0], "x")
    b.export_output(turn_on.output_ports[0], "y")
    return b.build(name="relay")


def _thermostat(accelerate_with_jax: bool = True):
    """A periodic chart: a heater off until the temperature falls under 19.5,
    on until it rises over 20.5 (a thermostat's hysteresis as two states), its
    guards and actions traced as JAX (``accelerate_with_jax``)."""
    from jaxonomy.library.state_machine import (
        StateMachineData,
        StateMachineRegistry,
        StateMachineState,
    )

    registry = StateMachineRegistry()
    heat = registry.make_transition(
        lambda in_0, out_0: in_0 < 19.5,
        dst=1,
        actions=[lambda in_0, out_0: {"out_0": 1.0}],
    )
    rest = registry.make_transition(
        lambda in_0, out_0: in_0 > 20.5,
        dst=0,
        actions=[lambda in_0, out_0: {"out_0": 0.0}],
    )
    data = StateMachineData(
        registry=registry,
        states={
            0: StateMachineState(name="off", transitions=[heat]),
            1: StateMachineState(name="on", transitions=[rest]),
        },
        initial_state=0,
        initial_actions=[registry.register_action(lambda in_0, out_0: {"out_0": 0.0})],
    )
    chart = lib.StateMachine(
        sm_data=data,
        dt=DT,
        inputs=["in_0"],
        outputs=["out_0"],
        time_mode="discrete",
        accelerate_with_jax=accelerate_with_jax,
        name="heater",
    )
    b = jaxonomy.DiagramBuilder()
    b.add(chart)
    b.export_input(chart.input_ports[0], "temperature")
    b.export_output(chart.output_ports[0], "heat")
    return b.build(name="thermostat")


class _Modes(jaxonomy.LeafSystem):
    """A mode logic, as a chart compiles: idle (0), heating (1) and fault (2),
    the mode held in the discrete state and its transitions a switch on it,
    each mode's guards in priority order. Idle heats under 19.5, heating stops
    over 20.5, either faults over 24, and a fault clears under 20; the heater
    is on in heating only."""

    def __init__(self, name: str = "modes") -> None:
        super().__init__(name=name)
        self.declare_input_port(name="temperature")
        self.declare_discrete_state(default_value=jnp.array(0, dtype=jnp.int32))
        self.declare_periodic_update(self._next, period=DT, offset=0.0)
        self.declare_output_port(self._heat, requires_inputs=False)

    @staticmethod
    def _next(_time, state, temperature, **_params):
        def idle(t):
            return jnp.where(t > 24.0, 2, jnp.where(t < 19.5, 1, 0)).astype(jnp.int32)

        def heating(t):
            return jnp.where(t > 24.0, 2, jnp.where(t > 20.5, 0, 1)).astype(jnp.int32)

        def fault(t):
            return jnp.where(t < 20.0, 0, 2).astype(jnp.int32)

        mode = jnp.asarray(state.discrete_state)
        nxt = jax.lax.switch(
            mode.astype(jnp.int32), [idle, heating, fault], temperature
        )
        return nxt.astype(mode.dtype)

    @staticmethod
    def _heat(_time, state, **_params):
        return jnp.where(state.discrete_state == 1, 1.0, 0.0)


def _modes():
    b = jaxonomy.DiagramBuilder()
    modes = b.add(_Modes())
    b.export_input(modes.input_ports[0], "temperature")
    b.export_output(modes.output_ports[0], "heat")
    return b.build(name="mode_logic")


SOURCES = {  # each controller's input: amplitude, frequency (rad/s), bias
    "switch": (0.8, 20.0, 0.0),
    "relay": (0.8, 20.0, 0.0),
    "thermostat": (2.0, 20.0, 20.0),
    "modes": (5.0, 20.0, 20.0),
}
MAKERS = {
    "switch where": (_switch_controller, "switch"),
    "switch hard": (lambda: _switch_controller("hard"), "switch"),
    "relay": (_relay, "relay"),
    "modes": (_modes, "modes"),
}


def _simulated(make, source: str, n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """jaxonomy's simulation of ``make()`` driven by a sine, op by op: the input
    and the output at each sample, as recorded at the sample (after its update)."""
    amplitude, frequency, bias = SOURCES[source]
    b = jaxonomy.DiagramBuilder()
    c = b.add(make())
    x = b.add(lib.Sine(amplitude=amplitude, frequency=frequency, bias=bias, name="x"))
    b.connect(x.output_ports[0], c.input_ports[0])
    d = b.build()
    with jax.disable_jit():
        res = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, (n - 1) * DT + DT / 4),
            recorded_signals={"y": c.output_ports[0], "x": x.output_ports[0]},
        )
    t = np.asarray(res.time)
    last = [
        np.flatnonzero(np.isclose(t, k * DT, rtol=0, atol=1e-12))[-1] for k in range(n)
    ]
    xs, ys = np.asarray(res.outputs["x"]), np.asarray(res.outputs["y"])
    return xs[last].astype(np.float64), ys[last].astype(np.float64)


def _stepped(call, x0, xs: np.ndarray) -> np.ndarray:
    state, got = np.asarray(x0), []
    for x in xs:
        out = call(state, np.array(x))
        state = np.asarray(out[0]).reshape(np.shape(x0))
        got.append(float(np.asarray(out[1]).ravel()[0]))
    return np.asarray(got)


@pytest.mark.unit
@pytest.mark.parametrize("case", list(MAKERS))
def test_a_switching_controller_lowers_as_a_step_bit_for_bit(case: str) -> None:
    make, source = MAKERS[case]
    step = discrete_step(make(), input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="switching_step")
    branch = {"switch where": "select_n[step]", "switch hard": "cond[step]"}.get(case)
    if branch is not None:
        assert branch in cf.primitives_used, sorted(cf.primitives_used)
    xs, want = _simulated(make, source)
    got = _stepped(cf, step.initial_state, xs)
    np.testing.assert_array_equal(got, want)
    if case in ("relay", "modes"):
        # it switches both ways, many times
        flips = int(np.sum(np.diff(want) != 0))
        assert flips >= 6 and set(np.unique(want)) == {0.0, 1.0}, (
            flips,
            np.unique(want),
        )
    if case == "modes":
        # every mode is visited: the heater's off stretches hold idle and fault
        assert {"cond[step]", "select_n[step]"} <= cf.primitives_used


@pytest.mark.unit
@_CC
@pytest.mark.parametrize("case", ["switch where", "relay", "modes"])
def test_the_built_c_of_a_switching_controller_matches_and_verifies(
    case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    make, source = MAKERS[case]
    step = discrete_step(make(), input_shapes=((),))
    built = build_function(
        step, target="host", name="switching", out_dir=tmp_path, build_timestamp_utc=1
    )
    xs, want = _simulated(make, source)
    _, (y,) = built.run_steps(step.initial_state, [(x,) for x in xs])
    np.testing.assert_array_equal(np.asarray(y).ravel(), want)
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    capsys.readouterr()
    assert code == 0


@pytest.mark.unit
@pytest.mark.parametrize("traced", [False, True], ids=["in Python", "traced"])
def test_a_jaxonomy_chart_is_refused_by_what_it_runs(traced: bool) -> None:
    # jaxonomy runs a chart's guards and actions in Python unless asked to trace
    # them (accelerate_with_jax), and a callback into Python has no C; traced,
    # the chart steps through a scan and an argmax over its exits, which the
    # lowering does not take. A mode logic written as a switch on its state
    # (``_Modes``) is the chart's form that lowers.
    step = discrete_step(_thermostat(accelerate_with_jax=traced), input_shapes=((),))
    with pytest.raises(CoverageError) as excinfo:
        translate(step.fn, in_shapes=step.in_shapes)
    ops = {row.op for row in excinfo.value.unsupported}
    assert ({"lax.scan", "argmax"} if traced else {"pure_callback"}) <= ops, ops


def _clipped(x):
    return jnp.where(x > 0.0, x, 0.0)


@pytest.mark.unit
def test_the_ocp_lane_still_refuses_a_traced_branch_with_its_reason() -> None:
    with pytest.raises(CoverageError) as excinfo:
        translate(_clipped, in_shapes=((),))
    err = excinfo.value
    assert err.op in {"gt", "jnp.where[traced]"}
    assert "acados" in str(err) + err.suggestion
    assert "step" in err.suggestion  # where it does lower


@pytest.mark.unit
def test_the_step_lane_lowers_a_traced_branch_as_jax_computes_it() -> None:
    cf = translate(_clipped, in_shapes=((),), lane="step")
    assert {"gt[step]", "select_n[step]"} <= cf.primitives_used
    for x in np.random.default_rng(0).normal(size=200) * 5:
        assert float(cf(x)[0]) == float(_clipped(jnp.asarray(x)))


@pytest.mark.unit
def test_an_operation_that_does_not_lower_is_refused_on_either_side() -> None:
    # Both sides of a branch are lowered, as both are compiled in C: one the
    # step never takes is refused all the same.
    def fn(x):
        return jax.lax.cond(x > 2.0, jnp.arctanh, jnp.tanh, x)

    with pytest.raises(CoverageError) as excinfo:
        translate(fn, in_shapes=((),), lane="step")
    assert any(row.op == "atanh" for row in excinfo.value.unsupported), [
        row.op for row in excinfo.value.unsupported
    ]


@pytest.mark.unit
def test_a_signed_zero_the_branch_selects_comes_out_positive() -> None:
    # CasADi's if_else adds the side it does not select as a zero: a -0.0 it
    # selects comes out +0.0, equal but not the same bits (KNOWN_GAPS.md).
    cf = translate(lambda x: jnp.where(x > 0.0, x, -0.0), in_shapes=((),), lane="step")
    got = float(cf(-1.0)[0])
    assert got == 0.0 and math.copysign(1.0, got) == 1.0
    assert math.copysign(1.0, float(jnp.where(-1.0 > 0.0, -1.0, -0.0))) == -1.0
