# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A built step function timed in C on the host, for placement.

:func:`jaxility.bench.bench_step` links a timing harness against the library
:func:`jaxility.build_function` built and runs a warm loop of a stated number
of steps, each call timed with the monotonic clock, the state fed back. Its
:class:`~jaxility.bench.BenchRecord` gives the best and the median step (and
the worst, which placement reads); it is a measurement on the build host, not
a worst-case execution time. Here it times a cartpole LQR and a DC motor's
speed PI, and :func:`jaxility.schedule.place` takes both records.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from jaxility import build_function
from jaxility.bench import BenchRecord, bench_step
from jaxility.errors import TargetError
from jaxility.lowering import discrete_step
from jaxility.schedule import place

cartpole_lqr = pytest.importorskip("cartpole_lqr")
from jaxonomy import library as lib  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

N_STEPS = 2000
PASSES = 5
SPEED_DT = 1e-3


def _speed_pi():
    pi = lib.PIDController2DOF(
        kp=0.05,
        ki=2.0,
        kd=0.0,
        dt=SPEED_DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.5,
        name="speed",
    )
    return discrete_step(pi, input_shapes=((), ()))


@pytest.fixture(scope="module")
def builds(tmp_path_factory: pytest.TempPathFactory):
    work = tmp_path_factory.mktemp("bench")
    cartpole = discrete_step(cartpole_lqr.controller(20.0), input_shapes=((4,),))
    return {
        "cartpole": build_function(
            cartpole, target="host", out_dir=work / "cartpole", name="cartpole_ctl"
        ),
        "speed": build_function(
            _speed_pi(), target="host", out_dir=work / "speed", name="speed_pi"
        ),
    }


def test_bench_step_times_the_built_steps_in_c(builds, tmp_path: Path) -> None:
    states = [
        cartpole_lqr.UPRIGHT + np.array([0.1 * k, -0.05 * k, 0.0, 0.0])
        for k in range(5)
    ]
    records = {
        "cartpole": bench_step(
            builds["cartpole"], n_steps=N_STEPS, inputs=states, work_dir=tmp_path / "c"
        ),
        "speed": bench_step(
            builds["speed"],
            n_steps=N_STEPS,
            inputs=[(100.0, 90.0 + k) for k in range(20)],
            work_dir=tmp_path / "s",
        ),
    }
    for name, rec in records.items():
        built = builds[name]
        assert isinstance(rec, BenchRecord)
        assert rec.solve.count == PASSES and rec.n_cycles == PASSES * N_STEPS
        assert rec.step_ns is not None and len(rec.step_ns) == PASSES
        assert 0 < rec.solve.min_ns <= rec.solve.p50_ns <= rec.solve.max_ns
        assert rec.solve.p50_ns < 1e6  # a fixed law: well under a millisecond
        assert rec.source_manifest_hash == built.manifest.content_hash().hex()
        assert rec.target_name == built.target.name
        assert rec.robot == built.function.name
        assert rec.max_rss_kib > 0
    placement = place(
        {"cartpole": cartpole_lqr.DT, "speed": SPEED_DT}, cores=1, step_times=records
    )
    assert placement.schedulable
    assert set(placement.assignment) == {"cartpole", "speed"}
    load = placement.cores[0].utilization
    want = sum(  # place takes each worst pass, rounded up to whole nanoseconds
        math.ceil(records[name].solve.max_ns) / 1e9 / period
        for name, period in (("cartpole", cartpole_lqr.DT), ("speed", SPEED_DT))
    )
    assert load == pytest.approx(want, rel=1e-6)


def test_bench_step_feeds_the_state_back(builds, tmp_path: Path) -> None:
    """The harness steps the controller as it runs: the state it ends on, after
    the warm-up and both passes, is the one stepping the library from Python
    reaches."""
    built = builds["speed"]
    inputs = [(100.0, 90.0 + k) for k in range(7)]
    rec = bench_step(
        built, n_steps=50, passes=2, n_warmup=3, inputs=inputs, work_dir=tmp_path
    )
    raw = json.loads((tmp_path / "bench.json").read_text())
    final = np.asarray(raw["final_state"], dtype=np.float64)
    assert [v / 50 for v in raw["pass_ns"]] == list(rec.step_ns or ())
    step = built.source
    host = built.load()
    cycle = [inputs[k % len(inputs)] for k in range(3 + 2 * 50)]
    states, _ = host.run_steps(step.initial_state, cycle)
    np.testing.assert_array_equal(final, states[-1].reshape(-1))
    assert rec.n_warmup == 3


def test_bench_step_refuses_a_build_for_another_target(tmp_path: Path) -> None:
    if shutil.which("arm-none-eabi-gcc") is None:
        pytest.skip("arm-none-eabi-gcc required")
    built = build_function(
        _speed_pi(), target="cortex-m4", out_dir=tmp_path / "m4", name="speed_pi"
    )
    with pytest.raises(TargetError, match="host"):
        bench_step(built, n_steps=10)
