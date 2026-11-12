# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""The controller against a plant running as a separate process.

``TargetRunner.run`` took only ``n_steps`` and ``seed``: no plant, signals or
faults. ``run_with_plant`` connects a controller's step server (a local
process here, ``ssh`` on a board) to a ``PlantProcess`` over a pipe — here a
jaxonomy simulation of a DC motor — with named signals, faults on them at
stated times, and a ``BenchRecord`` that carries the time of each step.
"""

from __future__ import annotations

import os
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from cosim_plants import DT, dc_motor_plant, pid_reporter

from jaxility import build_tunable
from jaxility.errors import HILError
from jaxility.hil import Fault, PlantProcess, run_with_plant
from jaxility.lowering import discrete_step

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

KP, KI, N = 0.05, 2.0, 30
SET_POINT = 50.0


def _step():
    pid = lib.PIDController2DOF(kp=KP, ki=KI, kd=0.0, dt=DT, name="pid")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


@pytest.fixture(scope="module")
def controller(tmp_path_factory):
    return build_tunable(
        _step(),
        out_dir=tmp_path_factory.mktemp("cosim"),
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )


def _run(controller, plant, faults=()):
    return run_with_plant(
        controller.runner(),
        plant,
        n_steps=N,
        dt=DT,
        inputs=controller.input_names,
        outputs=controller.output_names,
        sources={"reference": lambda t: SET_POINT},
        faults=faults,
        artifact=controller.server_path,
    )


def _in_process(faults=()):
    """The same loop with the model's step in JAX and the plant in this process."""
    from jaxility.hil.cosim import _apply_faults

    step, plant = _step(), dc_motor_plant()
    x, out = jnp.asarray(step.initial_state), plant.reset()
    hits = {i: [] for i in range(len(faults))}
    stuck: dict = {}
    trace = {"speed": [], "voltage": []}
    for k in range(N):
        seen = _apply_faults(
            {
                **{n: np.atleast_1d(v) for n, v in out.items()},
                "reference": np.array([SET_POINT]),
            },
            k * DT,
            k,
            faults,
            stuck,
            hits,
        )
        x, u = step.fn(x, seen["reference"][0], seen["speed"][0], KP, KI)
        sent = _apply_faults(
            {"voltage": np.atleast_1d(float(u))}, k * DT, k, faults, stuck, hits
        )
        trace["speed"].append(float(seen["speed"][0]))
        trace["voltage"].append(float(sent["voltage"][0]))
        out = plant.step(sent, DT)
    return {k: np.asarray(v) for k, v in trace.items()}


def test_plant_runs_in_a_process_of_its_own(controller) -> None:
    with PlantProcess(pid_reporter) as plant:
        assert plant.pid != os.getpid()
        record = _run(controller, plant)
    pids = set(record.signals["plant_pid"].ravel())
    assert pids == {float(plant.pid)}


def test_controller_against_a_jaxonomy_plant_process_matches_the_model(
    controller,
) -> None:
    with PlantProcess(dc_motor_plant) as plant:
        record = _run(controller, plant)
    ref = _in_process()
    for name in ("speed", "voltage"):
        np.testing.assert_allclose(
            record.signals[name].ravel(), ref[name], rtol=0, atol=1e-9
        )
    assert record.signals["speed"][-1, 0] > 5.0  # the motor is spinning up
    assert set(record.signals) == {"speed", "reference", "voltage"}


def test_faults_hit_named_signals_at_the_stated_times(controller) -> None:
    faults = (
        Fault("speed", start_s=0.0095, kind="stuck"),
        Fault("voltage", start_s=0.0195, end_s=0.0245, kind="set", value=0.0),
    )
    with PlantProcess(dc_motor_plant) as plant:
        record = _run(controller, plant, faults)
    assert record.fault_steps == {0: tuple(range(10, N)), 1: tuple(range(20, 25))}
    speed = record.signals["speed"].ravel()
    assert np.all(speed[10:] == speed[10])  # the stuck sensor
    assert np.all(record.signals["voltage"].ravel()[20:25] == 0.0)  # the dropout
    ref = _in_process(faults)
    for name in ("speed", "voltage"):
        np.testing.assert_allclose(
            record.signals[name].ravel(), ref[name], rtol=0, atol=1e-9
        )


def test_bench_record_carries_the_time_of_each_step(controller) -> None:
    with PlantProcess(pid_reporter) as plant:
        record = _run(controller, plant)
    bench = record.bench
    assert bench.step_ns is not None and len(bench.step_ns) == N
    assert bench.solve.count == N and bench.solve.max_ns == max(bench.step_ns)
    assert bench.runner_label == f"local:{controller.server_path}"
    assert bench.max_rss_kib > 0
    assert record.artifact_hash_hex == controller.manifest.artifact_content_hash.hex()


def test_a_fault_or_input_naming_no_signal_is_refused(controller) -> None:
    with PlantProcess(pid_reporter) as plant:
        with pytest.raises(HILError, match="torque"):
            _run(controller, plant, (Fault("torque", start_s=0.0),))
        with pytest.raises(HILError, match="come from no plant output"):
            run_with_plant(
                controller.runner(),
                plant,
                n_steps=1,
                dt=DT,
                inputs=("reference", "speed"),
                outputs=("voltage",),
            )
