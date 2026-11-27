# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A jaxonomy chart and a sampled relay lower in the step-function lane.

By the norm of chart code generation, a chart is a ``switch`` on its state with
each exit's guard tested in its order. jaxonomy's ``StateMachine``, its guards
and actions traced (``accelerate_with_jax``), steps exactly so: it picks the
first true guard of the active state with an ``argmax``, looks up the exit's
target and actions in its tables at the state's index, and applies the actions
in a fixed-length ``scan``. Each of those lowers in the step lane, and the chart
gives the float64 values of jaxonomy's own ``simulate``, run op by op, at every
one of 1,200 samples, through CasADi and through its built C.

By the norm of generated code for a discrete-time model, a relay switches at
the sample times, with no zero-crossing detection between them. jaxonomy's
``Relay`` fed by a sample (a ``ZeroOrderHold``) does just that in the
simulation: its zero crossings are tested across each sample's update. The step
tests them there too, as jaxonomy's own handler does. A relay on a signal that
moves between samples stays refused.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import jax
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


def _chart(name, inputs, outputs, states, initial, entry, *, dt=DT):
    """A chart as a document gives it: guards and actions as text, compiled by
    jaxonomy's strict grammar with trace-safe Boolean operators and traced as
    JAX. ``states`` is ``[(name, [(guard, dst, [action, ...]), ...]), ...]``,
    each state's exits in priority order."""
    from jaxonomy.dashboard.serialization.strict_state_machine import (
        compile_action,
        compile_guard,
    )
    from jaxonomy.library.state_machine import (
        StateMachineData,
        StateMachineRegistry,
        StateMachineState,
    )

    registry = StateMachineRegistry()

    def action(text, entry_action=False):
        return compile_action(
            text, inputs, outputs, trace_safe_bool_ops=True, entry=entry_action
        )

    machine = {}
    for index, (state_name, exits) in enumerate(states):
        transitions = []
        for guard, dst, actions in exits:
            fn, _ = compile_guard(guard, inputs, outputs, trace_safe_bool_ops=True)
            transitions.append(
                registry.make_transition(
                    fn, dst=dst, actions=[action(a) for a in actions]
                )
            )
        machine[index] = StateMachineState(name=state_name, transitions=transitions)
    data = StateMachineData(
        registry=registry,
        states=machine,
        initial_state=initial,
        initial_actions=[registry.register_action(action(a, True)) for a in entry],
    )
    block = lib.StateMachine(
        sm_data=data,
        dt=dt,
        inputs=list(inputs),
        outputs=list(outputs),
        time_mode="discrete",
        accelerate_with_jax=True,
        name=name,
    )
    b = jaxonomy.DiagramBuilder()
    b.add(block)
    for port, label in zip(block.input_ports, inputs):
        b.export_input(port, label)
    for port, label in zip(block.output_ports, outputs):
        b.export_output(port, label)
    return b.build(name=f"{name}_chart")


def _heater():
    """A heater controller as a two-state chart: off until the temperature falls
    under 21 - 0.5, on until it rises over 21 + 0.5; the heat a Boolean."""
    return _chart(
        "heater",
        ["temperature"],
        ["heat"],
        [
            ("off", [("temperature < 21 - 0.5", 1, ["heat = True"])]),
            ("on", [("temperature > 21 + 0.5", 0, ["heat = False"])]),
        ],
        initial=0,
        entry=["heat = False"],
    )


def _tank():
    """A tank's level controller as a four-state chart: idle, filling, draining
    and an alarm. A state's exits are tested in their order (filling raises the
    alarm over 0.95 before it stops over 0.7), an exit can run two actions (the
    last one's assignment is what the chart keeps, each computed from the
    outputs before the exit), and the actions compute from the level and from
    the outputs. jaxonomy's traced chart takes one action of all its actions by
    a ``lax.switch``, so each assigns every output (one structure for all)."""
    keep = "pump = pump; valve = valve; count = count"
    return _chart(
        "tank",
        ["level"],
        ["pump", "valve", "count"],
        [
            (
                "idle",
                [
                    (
                        "level < 0.3",
                        1,
                        ["pump = 1.0; valve = valve; count = count + 1"],
                    ),
                    (
                        "level > 0.8",
                        2,
                        [
                            keep,
                            "pump = pump; valve = 2.0 * level - 0.6; count = count + 1",
                        ],
                    ),
                ],
            ),
            (
                "filling",
                [
                    (
                        "level > 0.9 and count < 4",
                        3,
                        ["pump = 0.0; valve = 1.0; count = count + 10"],
                    ),
                    ("level > 0.9", 0, ["pump = 0.0; valve = valve; count = count"]),
                ],
            ),
            (
                "draining",
                [
                    (
                        "level < 0.4 and count < 3",
                        3,
                        ["pump = 0.5; valve = 0.0; count = count"],
                    ),
                    (
                        "level < 0.4",
                        0,
                        ["pump = pump; valve = valve * 0.5; count = count + 1"],
                    ),
                ],
            ),
            (
                "alarm",
                [
                    (
                        "level > 0.3 and level < 0.6",
                        0,
                        ["pump = 0.0; valve = 0.0; count = count"],
                    )
                ],
            ),
        ],
        initial=0,
        entry=["pump = 0.0; valve = 0.0; count = 0.0"],
    )


def _sampled_relay():
    """jaxonomy's ``Relay`` on a sample: on at 0.3, off at -0.3."""
    b = jaxonomy.DiagramBuilder()
    sample = b.add(lib.ZeroOrderHold(dt=DT, name="input sample"))
    relay = b.add(
        lib.Relay(
            on_threshold=0.3,
            off_threshold=-0.3,
            on_value=1.0,
            off_value=0.0,
            initial_state=0.0,
            name="relay",
        )
    )
    b.connect(sample.output_ports[0], relay.input_ports[0])
    b.export_input(sample.input_ports[0], "x")
    b.export_output(relay.output_ports[0], "y")
    return b.build(name="sampled_relay")


SOURCES = {  # each system's input: amplitude, frequency (rad/s), bias
    "heater": (2.0, 20.0, 21.0),
    "tank": (0.6, 20.0, 0.5),
    "relay": (0.8, 20.0, 0.0),
}
MAKERS = {"heater": _heater, "tank": _tank, "relay": _sampled_relay}


def _simulated(case: str, n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """jaxonomy's simulation of the case driven by a sine, op by op: the input
    and the outputs at each sample, as recorded at the sample (after its update)."""
    amplitude, frequency, bias = SOURCES[case]
    b = jaxonomy.DiagramBuilder()
    c = b.add(MAKERS[case]())
    x = b.add(lib.Sine(amplitude=amplitude, frequency=frequency, bias=bias, name="x"))
    b.connect(x.output_ports[0], c.input_ports[0])
    d = b.build()
    signals = {"x": x.output_ports[0]}
    signals.update({f"y{j}": port for j, port in enumerate(c.output_ports)})
    with jax.disable_jit():
        res = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, (n - 1) * DT + DT / 4),
            recorded_signals=signals,
        )
    t = np.asarray(res.time)
    last = [
        np.flatnonzero(np.isclose(t, k * DT, rtol=0, atol=1e-12))[-1] for k in range(n)
    ]
    xs = np.asarray(res.outputs["x"])[last].astype(np.float64)
    ys = np.stack(
        [
            np.asarray(res.outputs[f"y{j}"])[last].astype(np.float64)
            for j in range(len(c.output_ports))
        ],
        axis=1,
    )
    return xs, ys


def _stepped(call, x0, xs: np.ndarray) -> np.ndarray:
    state, got = np.asarray(x0), []
    for x in xs:
        out = call(state, np.array(x))
        state = np.asarray(out[0]).reshape(np.shape(x0))
        got.append([float(np.asarray(y).ravel()[0]) for y in out[1:]])
    return np.asarray(got)


@pytest.mark.unit
@pytest.mark.parametrize("case", ["heater", "tank"])
def test_a_chart_lowers_as_a_step_bit_for_bit(case: str) -> None:
    step = discrete_step(MAKERS[case](), input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="chart_step")
    # the first true guard by an argmax, its exit's row by a gather at the state's
    # index, the exit's actions in a scan of fixed length
    assert {"argmax[step]", "gather[step]", "scan[step]"} <= cf.primitives_used, sorted(
        cf.primitives_used
    )
    xs, want = _simulated(case)
    got = _stepped(cf, step.initial_state, xs)
    np.testing.assert_array_equal(got, want)
    # the chart goes through its states, both ways, many times
    first = want[:, 0]
    assert int(np.sum(np.diff(first) != 0)) >= 6, np.unique(first)
    if case == "tank":
        # each state's two exits are taken: the alarm from filling (count + 10)
        # and from draining (pump at 0.5), and later the plain exits to idle
        counts = set(np.unique(want[:, 2]))
        assert {1.0, 2.0, 12.0, 13.0, 14.0, 15.0} <= counts, sorted(counts)
        assert np.any(want[:, 0] == 0.5) and np.any(want[:, 1] > 1.0), (
            "the alarm and the drain"
        )


@pytest.mark.unit
@_CC
@pytest.mark.parametrize("case", ["heater", "tank", "relay"])
def test_the_built_c_of_a_chart_or_a_relay_matches_and_verifies(
    case: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    step = discrete_step(MAKERS[case](), input_shapes=((),))
    built = build_function(
        step,
        target="host",
        name=f"{case}_step",
        out_dir=tmp_path,
        build_timestamp_utc=1,
    )
    xs, want = _simulated(case)
    _, ys = built.run_steps(step.initial_state, [(x,) for x in xs])
    got = np.stack(
        [np.asarray(y, dtype=np.float64).reshape(len(xs)) for y in ys], axis=1
    )
    np.testing.assert_array_equal(got, want)
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    capsys.readouterr()
    assert code == 0


@pytest.mark.unit
def test_a_sampled_relay_lowers_as_a_step_bit_for_bit() -> None:
    step = discrete_step(_sampled_relay(), input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="relay_step")
    xs, want = _simulated("relay")
    got = _stepped(cf, step.initial_state, xs)
    np.testing.assert_array_equal(got, want)
    flips = int(np.sum(np.diff(want[:, 0]) != 0))
    assert flips >= 6 and set(np.unique(want)) == {0.0, 1.0}, (flips, np.unique(want))


@pytest.mark.unit
def test_a_relay_on_a_signal_that_moves_between_samples_is_refused() -> None:
    # On its input directly the relay's crossing falls between the samples of
    # the input the simulation integrates; on a sine inside the diagram it reads
    # the time. Either switches between samples: refused, with the reason.
    b = jaxonomy.DiagramBuilder()
    relay = b.add(
        lib.Relay(
            on_threshold=0.3,
            off_threshold=-0.3,
            on_value=1.0,
            off_value=0.0,
            initial_state=0.0,
        )
    )
    b.export_input(relay.input_ports[0], "x")
    b.export_output(relay.output_ports[0], "y")
    with pytest.raises(CoverageError) as on_input:
        discrete_step(b.build(name="relay_on_input"), input_shapes=((),))
    assert on_input.value.op == "jaxonomy[zero-crossing]"
    assert "between samples" in str(on_input.value) and "input" in str(on_input.value)
    assert "ZeroOrderHold" in on_input.value.suggestion

    b = jaxonomy.DiagramBuilder()
    wave = b.add(lib.Sine(amplitude=1.0, frequency=3.0, name="wave"))
    relay = b.add(
        lib.Relay(
            on_threshold=0.3,
            off_threshold=-0.3,
            on_value=1.0,
            off_value=0.0,
            initial_state=0.0,
        )
    )
    tick = b.add(lib.ZeroOrderHold(dt=DT, name="tick"))
    b.connect(wave.output_ports[0], relay.input_ports[0])
    b.connect(relay.output_ports[0], tick.input_ports[0])
    b.export_output(tick.output_ports[0], "y")
    with pytest.raises(CoverageError) as on_time:
        discrete_step(b.build(name="relay_on_a_sine"), input_shapes=())
    assert on_time.value.op == "jaxonomy[zero-crossing]"
    assert "time" in str(on_time.value)


@pytest.mark.unit
def test_a_chart_whose_guards_run_in_python_is_refused() -> None:
    # jaxonomy runs a chart's guards and actions in Python unless asked to trace
    # them (accelerate_with_jax), and a callback into Python has no C.
    from jaxonomy.library.state_machine import (
        StateMachineData,
        StateMachineRegistry,
        StateMachineState,
    )

    registry = StateMachineRegistry()
    on = registry.make_transition(
        lambda t, h: t < 20.5, dst=1, actions=[lambda t, h: {"heat": 1.0}]
    )
    off = registry.make_transition(
        lambda t, h: t > 21.5, dst=0, actions=[lambda t, h: {"heat": 0.0}]
    )
    data = StateMachineData(
        registry=registry,
        states={
            0: StateMachineState(name="off", transitions=[on]),
            1: StateMachineState(name="on", transitions=[off]),
        },
        initial_state=0,
        initial_actions=[registry.register_action(lambda t, h: {"heat": 0.0})],
    )
    chart = lib.StateMachine(
        sm_data=data,
        dt=DT,
        inputs=["t"],
        outputs=["heat"],
        time_mode="discrete",
        accelerate_with_jax=False,
    )
    step = discrete_step(chart, input_shapes=((),))
    with pytest.raises(CoverageError) as excinfo:
        translate(step.fn, in_shapes=step.in_shapes)
    assert "pure_callback" in {row.op for row in excinfo.value.unsupported}


@pytest.mark.unit
def test_the_ocp_lane_refuses_a_chart_naming_the_step_lane() -> None:
    step = discrete_step(_heater(), input_shapes=((),))
    with pytest.raises(CoverageError) as excinfo:
        translate(step.fn, in_shapes=step.in_shapes, lane="ocp")
    ops = {row.op for row in excinfo.value.unsupported}
    assert {"argmax", "lax.scan"} & ops, ops
    assert any("step" in row.suggestion for row in excinfo.value.unsupported)
