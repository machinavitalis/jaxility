# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A plant paced by the wall clock, against the controller's step server.

A ``JaxonomyPlant`` advances by one ``jaxonomy.simulate`` call per period,
tens of milliseconds each, so ``run_with_plant`` against it is lock-step. A
``RealTimePlant`` compiles the plant's fixed-step integration once
(``integrated_step``, jitted in its own process) and is paced by the wall clock:
each period it takes the controller's latest command, advances one period
and publishes its outputs, and the next command has until the next tick. A
command that misses its tick is a missed deadline (the plant holds the last
one); a tick whose work runs past the next one is an overrun; both are
recorded with the step's time distribution.

The default tier checks what holds at any load: the plant's outputs are its
compiled step's under the commands it applied, tick by tick, and every missed
deadline is accounted for. The timing tier (``pytest -m timing``) judges the
rates kept on this host, the load stated.
"""

from __future__ import annotations

import os
import shutil
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cosim_plants import DT, cartpole_plant, dc_motor_plant

from jaxility import build_tunable
from jaxility.hil import RealTimePlant, StepConnection, run_with_plant
from jaxility.lowering import discrete_step, integrated_step

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

SET_POINT = 50.0
CARTPOLE_DT = 0.01


@pytest.fixture(scope="module")
def speed_pi(tmp_path_factory):
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=DT, name="pid")
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    return build_tunable(
        step,
        out_dir=tmp_path_factory.mktemp("rt-pi"),
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )


@pytest.fixture(scope="module")
def cartpole_lqr_server(tmp_path_factory):
    import cartpole_lqr

    step = discrete_step(cartpole_lqr.controller(20.0), input_shapes=((4,),))
    return build_tunable(
        step,
        out_dir=tmp_path_factory.mktemp("rt-lqr"),
        name="cart_lqr",
        input_names=("x",),
        output_names=("force",),
    )


def _replay(plant_factory, applied: list[np.ndarray], period: float) -> np.ndarray:
    """The plant's compiled step, stepped here under the commands it applied."""
    plant = plant_factory()
    step = integrated_step(
        plant.diagram, input_shapes=plant.input_shapes, step_s=period, method="rk4"
    )

    def advance(x, *u):
        xn = step.fn(x, *u)[0]
        return xn, step.fn(xn, *u)[1]

    run = jax.jit(advance)
    x = jnp.asarray(step.initial_state)
    outs = []
    for u in applied:
        x, y = run(x, jnp.asarray(u).reshape(plant.input_shapes[0]))
        outs.append(np.asarray(y).ravel())
    return np.stack(outs)


@pytest.mark.unit
def test_a_realtime_plant_advances_well_under_its_period() -> None:
    """Compiled once in its own process: a period's advance of the motor takes
    a small part of its 1 ms period."""
    with RealTimePlant(dc_motor_plant, period_s=DT) as plant:
        assert plant.pid != os.getpid()
        assert "jax.jit" in plant.route
        warm = plant.warm_step_ns
        assert warm.size >= 100
        assert float(np.median(warm)) < 0.1 * DT * 1e9


@pytest.mark.unit
def test_the_motor_runs_in_real_time_against_its_step_server(speed_pi) -> None:
    """The controller's step server against the motor at 1 kHz: the run takes
    about its simulated time, every tick is accounted for, and the plant's
    outputs are its compiled step's under the commands it applied."""
    n = 400
    with RealTimePlant(dc_motor_plant, period_s=DT) as plant:
        started = time.monotonic()
        rec = run_with_plant(
            speed_pi.runner(),
            plant,
            n_steps=n,
            dt=DT,
            inputs=speed_pi.input_names,
            outputs=speed_pi.output_names,
            sources={"reference": lambda t: SET_POINT},
            artifact=speed_pi.server_path,
        )
        wall = time.monotonic() - started
    rt = rec.realtime
    assert rt is not None and rt.period_s == DT and rt.ticks == n
    assert "plant on this machine" in rt.where
    # paced by the clock: at least its simulated time, not a lock-step race
    assert wall >= 0.95 * n * DT
    # every tick: its schedule, its lateness, its step's time, the command it took
    assert rt.step_ns.shape == rt.lateness_ns.shape == rt.applied.shape == (n,)
    assert set(rt.missed) == {k for k in range(n - 1) if rt.applied[k + 1] != k}
    assert all(0 <= k < n for k in rt.overruns)
    # the motor's speed as the controller saw it is the compiled step's output
    # under the voltage each tick applied (held where a command missed)
    voltage = rec.signals["voltage"][:, 0]
    applied = [np.array([0.0 if a < 0 else voltage[a]]) for a in rt.applied[1:]]
    speed = rec.signals["speed"][1:, 0]
    np.testing.assert_allclose(
        speed, _replay(dc_motor_plant, applied, DT)[:, 0], rtol=0, atol=1e-12
    )
    assert rec.signals["speed"][-1, 0] > 0.5 * SET_POINT  # the loop closed


class _SlowToAnswer:
    """A runner whose step server answers its first line only after
    ``delay_s``: a freshly linked binary's first start, checked by the system,
    took 2.2 s on a laptop linking and running other fresh binaries (load 22)."""

    def __init__(self, runner, delay_s: float) -> None:
        self._runner = runner
        self._delay_s = delay_s
        self.label = runner.label
        self.parameter_changes: list = []

    def open(self) -> StepConnection:
        exe = str(self._runner.executable)
        argv = ["/bin/sh", "-c", f'sleep {self._delay_s}; exec "$0"', exe]
        return StepConnection(argv, label=self.label, timeout_s=30.0)


@pytest.mark.unit
def test_the_plant_clock_starts_after_the_step_servers_first_answer(speed_pi) -> None:
    """A step server slow to give its first answer is waited for before the
    plant's first tick, so the run measures the loop, not the server's start:
    with a start longer than the whole run, the loop still closes, and the
    record says how long the server took to answer."""
    n = 400
    delay_s = 0.6  # past the run's end: its first tick 0.1 s out, then 0.4 s
    with RealTimePlant(dc_motor_plant, period_s=DT) as plant:
        rec = run_with_plant(
            _SlowToAnswer(speed_pi.runner(), delay_s),
            plant,
            n_steps=n,
            dt=DT,
            inputs=speed_pi.input_names,
            outputs=speed_pi.output_names,
            sources={"reference": lambda t: SET_POINT},
        )
    rt = rec.realtime
    assert rt is not None and rt.ticks == n
    assert rec.signals["speed"][-1, 0] > 0.5 * SET_POINT  # the loop closed
    assert rt.server_ready_ns >= delay_s * 1e9
    assert rt.summary()["server_ready_ns"] == rt.server_ready_ns


@pytest.mark.unit
def test_a_plant_paced_slower_than_real_time_keeps_its_period(speed_pi) -> None:
    """A transport that keeps no 1 kHz loop can still run the 1 kHz motor: the
    plant integrates one 1 ms period a tick, its ticks 4 ms apart on the wall
    clock (a quarter of real time), and its outputs are its compiled step's at
    the controller's own period."""
    n = 100
    wall = 4 * DT
    with RealTimePlant(dc_motor_plant, period_s=DT, wall_period_s=wall) as plant:
        started = time.monotonic()
        rec = run_with_plant(
            speed_pi.runner(),
            plant,
            n_steps=n,
            dt=DT,
            inputs=speed_pi.input_names,
            outputs=speed_pi.output_names,
            sources={"reference": lambda t: SET_POINT},
        )
        took = time.monotonic() - started
    rt = rec.realtime
    assert rt is not None and rt.period_s == DT and rt.wall_period_s == wall
    assert took >= 0.95 * n * wall
    assert "250 Hz" in rt.where and "0.25x real time" in rt.where
    assert rt.summary()["wall_period_s"] == wall
    voltage = rec.signals["voltage"][:, 0]
    applied = [np.array([0.0 if a < 0 else voltage[a]]) for a in rt.applied[1:]]
    np.testing.assert_allclose(
        rec.signals["speed"][1:, 0],
        _replay(dc_motor_plant, applied, DT)[:, 0],
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.unit
def test_the_cartpole_runs_in_real_time_against_its_lqr(cartpole_lqr_server) -> None:
    """The cartpole's LQR step server at 100 Hz against the cartpole: kept
    upright, every tick accounted for, the outputs the compiled step's."""
    n = 150
    with RealTimePlant(cartpole_plant, period_s=CARTPOLE_DT) as plant:
        rec = run_with_plant(
            cartpole_lqr_server.runner(),
            plant,
            n_steps=n,
            dt=CARTPOLE_DT,
            inputs=cartpole_lqr_server.input_names,
            outputs=cartpole_lqr_server.output_names,
            artifact=cartpole_lqr_server.server_path,
        )
    rt = rec.realtime
    assert rt is not None and rt.ticks == n
    assert set(rt.missed) == {k for k in range(n - 1) if rt.applied[k + 1] != k}
    force = rec.signals["force"][:, 0]
    applied = [np.array([0.0 if a < 0 else force[a]]) for a in rt.applied[1:]]
    np.testing.assert_allclose(
        rec.signals["x"][1:],
        _replay(cartpole_plant, applied, CARTPOLE_DT),
        rtol=0,
        atol=1e-12,
    )
    assert abs(rec.signals["x"][-1, 1] - np.pi) < 0.05  # held upright


@pytest.mark.timing
@pytest.mark.parametrize(
    ("which", "period", "seconds"),
    [("motor", DT, 3.0), ("cartpole", CARTPOLE_DT, 5.0)],
)
def test_the_rates_are_kept_on_this_host(
    which, period, seconds, speed_pi, cartpole_lqr_server
) -> None:
    """Timing tier: at the controllers' rates no tick overruns and no command
    misses its tick; a failure states the load and the core count."""
    server, factory, sources = (
        (speed_pi, dc_motor_plant, {"reference": lambda t: SET_POINT})
        if which == "motor"
        else (cartpole_lqr_server, cartpole_plant, {})
    )
    n = int(round(seconds / period))
    with RealTimePlant(factory, period_s=period) as plant:
        rec = run_with_plant(
            server.runner(),
            plant,
            n_steps=n,
            dt=period,
            inputs=server.input_names,
            outputs=server.output_names,
            sources=sources,
        )
    rt = rec.realtime
    assert rt is not None
    load = os.getloadavg()[0]
    said = (
        f"{which} at {1 / period:g} Hz: {len(rt.overruns)} overruns, "
        f"{len(rt.missed)} missed of {n}; plant step p99 "
        f"{np.percentile(rt.step_ns, 99) / 1e3:.1f} us, lateness p99 "
        f"{np.percentile(rt.lateness_ns, 99) / 1e3:.1f} us; load {load:.1f} on "
        f"{os.cpu_count()} cores"
    )
    print(said)
    assert not rt.overruns and not rt.missed, said
