# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Rates mapped to cores, checked by rate-monotonic response-time analysis.

:func:`jaxility.schedule.place` assigns periodic tasks to cores and computes
each task's worst-case response time; the expected values below are worked
by hand in each test's docstring.
"""

from __future__ import annotations

import pytest

from jaxility.bench import BenchRecord
from jaxility.errors import BenchmarkError
from jaxility.schedule import CoreLoad, DeadlineMiss, place, rates_of

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize("unit_s", [1.0, 1e-3])
def test_rta_hand_worked_three_tasks_on_one_core(unit_s: float) -> None:
    """Three tasks (C, T) = (1, 4), (2, 6), (3, 10) on one core.

    Rate-monotonic priorities: a (T=4) > b (T=6) > c (T=10).
    U = 1/4 + 2/6 + 3/10 = 0.8833, above the Liu & Layland bound
    3(2^(1/3) - 1) = 0.7798, so only the exact analysis decides.

    R_a = C_a = 1                       (no higher-priority task)
    R_b: R0 = 2
         R1 = 2 + ceil(2/4)*1 = 3
         R2 = 2 + ceil(3/4)*1 = 3 = R1  -> R_b = 3 <= D_b = 6
    R_c: R0 = 3
         R1 = 3 + ceil(3/4)*1  + ceil(3/6)*2  = 3 + 1 + 2 = 6
         R2 = 3 + ceil(6/4)*1  + ceil(6/6)*2  = 3 + 2 + 2 = 7
         R3 = 3 + ceil(7/4)*1  + ceil(7/6)*2  = 3 + 2 + 4 = 9
         R4 = 3 + ceil(9/4)*1  + ceil(9/6)*2  = 3 + 3 + 4 = 10
         R5 = 3 + ceil(10/4)*1 + ceil(10/6)*2 = 3 + 3 + 4 = 10 = R4
         -> R_c = 10 <= D_c = 10, met with no slack.

    Run in seconds and in milliseconds: at 1e-3 s, float arithmetic gives
    0.003 + 0.003 + 0.004 = 0.010000000000000002 > 0.01 and would report a
    false miss; the analysis runs on integer nanoseconds, so it does not.
    """
    u = unit_s
    placement = place(
        {"a": 4 * u, "b": 6 * u, "c": 10 * u},
        cores=1,
        step_times={"a": 1 * u, "b": 2 * u, "c": 3 * u},
    )

    assert placement.schedulable
    assert placement.misses == ()
    assert dict(placement.response_times) == {"a": 1 * u, "b": 3 * u, "c": 10 * u}
    (core,) = placement.cores
    assert core.core == 0
    assert core.tasks == ("a", "b", "c")
    assert core.utilization == pytest.approx(1 / 4 + 2 / 6 + 3 / 10)


@pytest.mark.unit
def test_two_cores_schedule_a_set_one_core_cannot() -> None:
    """(C, T): A = (2, 4), B = (3, 6), C = (2, 8); U = 0.5 + 0.5 + 0.25 = 1.25.

    One core (priorities A > B > C):
      R_A = 2
      R_B: 3 -> 3 + ceil(3/4)*2 = 5 -> 3 + ceil(5/4)*2 = 7 > 6       miss
      R_C: 2 -> 2 + ceil(2/4)*2 + ceil(2/6)*3 = 7
             -> 2 + ceil(7/4)*2 + ceil(7/6)*3 = 12 > 8               miss
    Two cores, first-fit decreasing by utilization (A, B, C):
      A -> core 0.
      B on core 0 fails (R_B = 7 > 6 as above) -> core 1, R_B = 3.
      C on core 0 with A: 2 -> 2 + ceil(2/4)*2 = 4 -> 2 + ceil(4/4)*2 = 4,
        R_C = 4 <= 8 -> core 0.
    """
    rates = {"A": 4.0, "B": 6.0, "C": 8.0}
    steps = {"A": 2.0, "B": 3.0, "C": 2.0}

    one = place(rates, cores=1, step_times=steps)
    assert not one.schedulable
    assert one.misses == (
        DeadlineMiss(task="B", core=0, deadline_s=6.0, response_s=7.0),
        DeadlineMiss(task="C", core=0, deadline_s=8.0, response_s=12.0),
    )

    two = place(rates, cores=2, step_times=steps)
    assert two.schedulable
    assert two.cores == (
        CoreLoad(core=0, tasks=("A", "C"), utilization=0.75),
        CoreLoad(core=1, tasks=("B",), utilization=0.5),
    )
    assert dict(two.response_times) == {"A": 2.0, "B": 3.0, "C": 4.0}
    assert dict(two.assignment) == {"A": 0, "B": 1, "C": 0}


@pytest.mark.unit
def test_unschedulable_set_names_the_task_and_its_deadline() -> None:
    """fast = (C 1, T 5), slow = (C 3, T 10, D 3.5) on one core.

    R_fast = 1. R_slow: 3 -> 3 + ceil(3/5)*1 = 4 > D = 3.5: slow misses its
    3.5 s deadline (not its period) with a response of at least 4 s.
    """
    placement = place(
        {"fast": 5.0, "slow": 10.0},
        cores=1,
        step_times={"fast": 1.0, "slow": 3.0},
        deadlines={"slow": 3.5},
    )

    assert not placement.schedulable
    assert placement.misses == (
        DeadlineMiss(task="slow", core=0, deadline_s=3.5, response_s=4.0),
    )
    assert placement.response_times["fast"] == 1.0


@pytest.mark.unit
def test_admission_rechecks_tasks_already_on_the_core() -> None:
    """X = (C 7, T 10), U 0.7, is placed first; Y = (C 1, T 2), U 0.5, next.

    Y alone on core 0 would pass (R_Y = 1), but it preempts X there:
    R_X: 7 -> 7 + ceil(7/2)*1 = 11 > 10. Admission re-checks X, so Y goes
    to core 1 and both meet their deadlines.
    """
    placement = place({"X": 10.0, "Y": 2.0}, cores=2, step_times={"X": 7.0, "Y": 1.0})

    assert placement.schedulable
    assert dict(placement.assignment) == {"X": 0, "Y": 1}


@pytest.mark.unit
def test_step_times_from_bench_record_use_the_worst_cycle() -> None:
    """ctrl takes its execution time from a BenchRecord's solve.max_ns.

    Solve times 200, 250, 400 us -> C_ctrl = max = 0.4 ms (not the mean,
    0.2833 ms). ctrl (T 1 ms) > est (C 0.5 ms, T 2 ms):
    R_ctrl = 0.4 ms; R_est: 0.5 -> 0.5 + ceil(0.5/1)*0.4 = 0.9
                                -> 0.5 + ceil(0.9/1)*0.4 = 0.9 ms.
    """
    record = BenchRecord.from_solve_times(
        [200_000.0, 250_000.0, 400_000.0],
        robot="cartpole",
        target_family="cortex-a76",
        target_name="pi5",
        runner_label="local",
        n_warmup=0,
        max_rss_kib=0,
    )
    placement = place(
        {"ctrl": 0.001, "est": 0.002},
        cores=1,
        step_times={"ctrl": record, "est": 0.0005},
    )

    assert placement.schedulable
    assert dict(placement.response_times) == {"ctrl": 0.0004, "est": 0.0009}
    assert placement.cores[0].utilization == pytest.approx(0.4 + 0.25)


@pytest.mark.unit
def test_rates_of_reads_two_discrete_blocks_at_their_periods() -> None:
    builder = jaxonomy.DiagramBuilder()
    src = builder.add(lib.Sine(name="src"))
    fast = builder.add(lib.ZeroOrderHold(0.002, name="fast"))
    slow = builder.add(lib.ZeroOrderHold(0.01, name="slow"))
    plant = builder.add(lib.Integrator(0.0, name="plant"))
    builder.connect(src.output_ports[0], fast.input_ports[0])
    builder.connect(src.output_ports[0], slow.input_ports[0])
    builder.connect(slow.output_ports[0], plant.input_ports[0])
    diagram = builder.build(name="root")

    # Continuous-only leaves (the sine, the integrator) are not tasks.
    assert rates_of(diagram) == {"fast": 0.002, "slow": 0.01}

    # A system goes straight into place(): R_fast = 0.5 ms;
    # R_slow: 3 -> 3 + ceil(3/2)*0.5 = 4 -> 3 + ceil(4/2)*0.5 = 4 ms.
    placement = place(diagram, cores=1, step_times={"fast": 5e-4, "slow": 3e-3})
    assert placement.schedulable
    assert dict(placement.response_times) == {"fast": 5e-4, "slow": 4e-3}


@pytest.mark.unit
def test_rates_of_keys_each_period_of_a_multi_rate_leaf() -> None:
    class TwoRate(jaxonomy.LeafSystem):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.declare_discrete_state(default_value=0.0)
            self.declare_periodic_update(self._tick, period=0.001, offset=0.0)
            self.declare_periodic_update(self._tick, period=0.004, offset=0.0)

        def _tick(self, time, state, *inputs, **params):
            return state.discrete_state + 1.0

    builder = jaxonomy.DiagramBuilder()
    builder.add(TwoRate(name="ctrl"))
    diagram = builder.build(name="root")

    assert rates_of(diagram) == {"ctrl@0.001": 0.001, "ctrl@0.004": 0.004}


@pytest.mark.unit
@pytest.mark.parametrize(
    "rates, kwargs, match",
    [
        ({"a": 1.0}, {"cores": 1, "step_times": {}}, "no step time"),
        ({"a": 0.0}, {"cores": 1, "step_times": {"a": 0.1}}, "positive"),
        ({"a": -1.0}, {"cores": 1, "step_times": {"a": 0.1}}, "positive"),
        ({"a": 1.0}, {"cores": 0, "step_times": {"a": 0.1}}, "cores"),
        ({"a": 1.0}, {"cores": 1, "step_times": {"a": -0.1}}, "non-negative"),
        (
            {"a": 1.0},
            {"cores": 1, "step_times": {"a": 0.1}, "deadlines": {"a": 2.0}},
            "constrained deadlines",
        ),
    ],
)
def test_bad_inputs_raise_benchmark_error(
    rates: dict[str, float], kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(BenchmarkError, match=match):
        place(rates, **kwargs)  # type: ignore[arg-type]


@pytest.mark.unit
def test_rates_of_rejects_a_non_system() -> None:
    with pytest.raises(BenchmarkError, match="not a jaxonomy system"):
        rates_of(object())
