# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A jaxonomy discrete controller lowers through its own step function.

:func:`jaxility.lowering.discrete_step` turns a jaxonomy discrete block,
or a one-rate discrete diagram, into ``step(state, *inputs, *params)``;
its translation must match a jaxonomy simulation of the block sample for
sample, and the C generated from it must too.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import discrete_step, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

DT = 1e-3
N_SAMPLES = 40
FREQ = 30.0


def _measurement(t: float) -> float:
    return float(np.sin(FREQ * t))


def _simulated_u(make_pid, setpoint: float = 1.0) -> np.ndarray:
    """The PID's output at each sample time, from a jaxonomy simulation."""
    builder = jaxonomy.DiagramBuilder()
    pid = builder.add(make_pid())
    r = builder.add(lib.Constant(setpoint, name="r"))
    y = builder.add(lib.Sine(frequency=FREQ, name="y"))
    builder.connect(r.output_ports[0], pid.input_ports[0])
    builder.connect(y.output_ports[0], pid.input_ports[1])
    diagram = builder.build()
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, (N_SAMPLES - 1) * DT + DT / 4),
        recorded_signals={"u": pid.output_ports[0]},
    )
    times = np.asarray(res.time)
    u = np.asarray(res.outputs["u"])
    samples = []
    for k in range(N_SAMPLES):
        # The value recorded at the sample time (after its update).
        idx = np.flatnonzero(np.isclose(times, k * DT, rtol=0, atol=1e-12))
        samples.append(u[idx[-1]])
    return np.asarray(samples, dtype=np.float64)


def _replayed_u(call, x0: np.ndarray, setpoint: float = 1.0, extra=()) -> np.ndarray:
    x, us = np.asarray(x0), []
    for k in range(N_SAMPLES):
        out = call(x, np.array(setpoint), np.array(_measurement(k * DT)), *extra)
        x, u = np.asarray(out[0]).reshape(x.shape), float(np.asarray(out[1]).ravel()[0])
        us.append(u)
    return np.asarray(us)


def _pid():
    return lib.PIDController2DOF(kp=2.0, ki=6.0, kd=0.0, dt=DT, name="pid")


def _saturated_pid():
    return lib.PIDController2DOF(
        kp=40.0,
        ki=60.0,
        kd=0.05,
        dt=DT,
        output_min=-1.5,
        output_max=1.5,
        anti_windup_method="back_calc",
        name="pid",
    )


def _compile(cf, tmp_path: Path, name: str):
    import casadi as ca

    gen = ca.CodeGenerator(f"{name}.c")
    gen.add(cf.fn)
    gen.generate(f"{tmp_path}/")
    lib_path = tmp_path / f"{name}.so"
    subprocess.run(
        [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            str(tmp_path / f"{name}.c"),
            "-o",
            str(lib_path),
            "-lm",
        ],
        check=True,
        capture_output=True,
    )
    return ca.external(cf.fn.name(), str(lib_path))


@pytest.mark.unit
def test_pid_block_lowers_through_its_step_function() -> None:
    pid = _pid()
    step = discrete_step(pid, input_shapes=((), ()))
    assert step.period == DT
    cf = translate(step.fn, in_shapes=step.in_shapes, name="pid_step")
    got = _replayed_u(cf, step.initial_state)
    np.testing.assert_allclose(got, _simulated_u(_pid), rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_translate_refuses_a_jaxonomy_system_naming_the_step_path() -> None:
    with pytest.raises(CoverageError) as excinfo:
        translate(_pid(), in_shapes=((), ()))
    assert excinfo.value.op == "jaxonomy-system"
    assert "discrete_step" in excinfo.value.suggestion


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
def test_pid_step_c_matches_the_jaxonomy_simulation(tmp_path: Path) -> None:
    step = discrete_step(_pid(), input_shapes=((), ()))
    compiled = _compile(
        translate(step.fn, in_shapes=step.in_shapes, name="pid_c"), tmp_path, "pid_c"
    )
    got = _replayed_u(compiled, step.initial_state)
    np.testing.assert_allclose(got, _simulated_u(_pid), rtol=1e-12, atol=1e-12)


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
def test_saturated_pid_c_holds_its_limit_and_matches_the_simulation(
    tmp_path: Path,
) -> None:
    step = discrete_step(_saturated_pid(), input_shapes=((), ()))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="sat_pid")
    assert {"max", "min"} <= cf.primitives_used
    compiled = _compile(cf, tmp_path, "sat_pid")
    got = _replayed_u(compiled, step.initial_state)
    want = _simulated_u(_saturated_pid)
    assert np.max(np.abs(want)) == 1.5  # the limit is reached in this run
    assert np.all(np.abs(got) <= 1.5)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_step_takes_named_parameters_as_arguments() -> None:
    step = discrete_step(_pid(), input_shapes=((), ()), params=("kp", "ki"))
    assert step.param_names == ("kp", "ki")
    assert step.in_shapes == (step.initial_state.shape, (), (), (), ())
    cf = translate(step.fn, in_shapes=step.in_shapes, name="pid_gains")

    def retuned():
        return lib.PIDController2DOF(kp=3.0, ki=1.5, kd=0.0, dt=DT, name="pid")

    got = _replayed_u(cf, step.initial_state, extra=(np.array(3.0), np.array(1.5)))
    np.testing.assert_allclose(got, _simulated_u(retuned), rtol=1e-12, atol=1e-12)


def _controller_diagram():
    builder = jaxonomy.DiagramBuilder()
    pid = builder.add(_pid())
    gain = builder.add(lib.Gain(0.5, name="gain"))
    hold = builder.add(lib.ZeroOrderHold(dt=DT, name="hold"))
    builder.connect(pid.output_ports[0], gain.input_ports[0])
    builder.connect(gain.output_ports[0], hold.input_ports[0])
    builder.export_input(pid.input_ports[0], "r")
    builder.export_input(pid.input_ports[1], "y")
    builder.export_output(hold.output_ports[0], "u")
    return builder.build(name="ctrl")


@pytest.mark.unit
def test_one_rate_discrete_diagram_lowers() -> None:
    step = discrete_step(_controller_diagram(), input_shapes=((), ()))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="ctrl_step")
    got = _replayed_u(cf, step.initial_state)
    np.testing.assert_allclose(
        got, _simulated_u(_controller_diagram), rtol=1e-12, atol=1e-12
    )


@pytest.mark.unit
def test_continuous_state_is_refused() -> None:
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(lib.Integrator(initial_state=0.0), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[continuous-state]"
    assert "KNOWN_GAPS.md" in excinfo.value.suggestion


@pytest.mark.unit
def test_wrong_number_of_input_shapes_is_refused() -> None:
    with pytest.raises(CoverageError) as excinfo:
        discrete_step(_pid(), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[input-shapes]"


def _held_into_pid():
    """A hold whose output the PI after it reads: jaxonomy keeps the hold's
    value as a held output (the context's cache), not in the discrete state."""
    builder = jaxonomy.DiagramBuilder()
    hold = builder.add(lib.ZeroOrderHold(dt=DT, name="hold"))
    pi = builder.add(lib.PIDDiscrete(dt=DT, kp=1.0, ki=2.0, kd=0.0, name="pi"))
    builder.connect(hold.output_ports[0], pi.input_ports[0])
    builder.export_input(hold.input_ports[0], "e")
    builder.export_output(pi.output_ports[0], "u")
    return builder.build(name="held")


@pytest.mark.unit
@pytest.mark.parametrize("bias", [0.0, 0.5])
def test_a_one_rate_step_carries_a_held_output_the_next_sample_reads(
    bias: float,
) -> None:
    # From a bias of 0.5 the first input is not 0: a context made with the sine
    # holds the hold's (and the PI's) first value from it, and so does the step
    # at its first sample, though its own context was made with no source.
    step = discrete_step(_held_into_pid(), input_shapes=((),))
    assert step.held_outputs and step.clock is None
    cf = translate(step.fn, in_shapes=step.in_shapes, name="held_step")
    builder = jaxonomy.DiagramBuilder()
    c = builder.add(_held_into_pid())
    y = builder.add(lib.Sine(frequency=FREQ, bias=bias, name="y"))
    builder.connect(y.output_ports[0], c.input_ports[0])
    diagram = builder.build()
    with jax.disable_jit():  # op by op, as the lowered step computes
        res = jaxonomy.simulate(
            diagram,
            diagram.create_context(),
            (0.0, (N_SAMPLES - 1) * DT + DT / 4),
            recorded_signals={"u": c.output_ports[0], "y": y.output_ports[0]},
        )
    times = np.asarray(res.time)
    at = [
        np.flatnonzero(np.isclose(times, k * DT, rtol=0, atol=1e-12))[-1]
        for k in range(N_SAMPLES)
    ]
    ys, want = np.asarray(res.outputs["y"])[at], np.asarray(res.outputs["u"])[at]
    x, got = np.asarray(step.initial_state), []
    for e in ys:
        x, u = (np.asarray(v) for v in cf(x, e))
        x = x.reshape(step.initial_state.shape)
        got.append(float(u.ravel()[0]))
    np.testing.assert_array_equal(np.asarray(got), want)


@pytest.mark.unit
def test_a_step_whose_blocks_rewrite_their_outputs_first_keeps_its_discrete_state() -> (
    None
):
    step = discrete_step(_pid(), input_shapes=((), ()))
    assert not step.held_outputs and step.initial_state.shape == (3,)
