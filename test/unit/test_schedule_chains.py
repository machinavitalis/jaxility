# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Chains of tasks across cores and the buses between them.

:func:`jaxility.schedule.place` takes pinned tasks, :class:`Bus` links and
:class:`Chain` s; each chain gets its worst end-to-end latency,
the first task's response, each later task's period and response, and per
hop across a bus the bus's latency and one of each of its messages, checked
against the chain's deadline. The
expected values are worked by hand in each test's docstring, in microseconds.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from jaxility.errors import BenchmarkError
from jaxility.schedule import Bus, Chain, place

pytestmark = pytest.mark.unit

US = 1e-6
SENSE_TO_COMMAND = Chain(
    name="sense->command",
    tasks=("estimator", "controller"),
    deadline_s=1500 * US,
    message_bytes=64,
)


def _two_tasks(**kwargs: Any) -> Any:
    """estimator (T 1000, C 100) on core 0, controller (T 1000, C 200) on core 1."""
    return place(
        {"estimator": 1000 * US, "controller": 1000 * US},
        cores=2,
        step_times={"estimator": 100 * US, "controller": 200 * US},
        **{"pinned": {"estimator": 0, "controller": 1}, **kwargs},
    )


def test_chain_across_two_cores_on_a_stated_bus_meets_its_deadline() -> None:
    """A 64-byte message on a 20 us, 1 MB/s bus.

    Each task is alone on its core: R_est = 100, R_ctl = 200.
    The message occupies the bus 64 B / 1e6 B/s = 64 us; it is the bus's only
    one, so drain = 64 us, within T - R of its producer (1000 - 100 = 900):
    the bus delivers. Its hop takes latency + drain = 20 + 64 = 84 us.

    From the estimator's sample: it answers within R_est, the hop takes 84,
    and the controller may just have missed it (T_ctl) before its R_ctl:
    L = R_est + 84 + (T_ctl + R_ctl) = 100 + 84 + (1000 + 200) = 1384 us
    <= 1500: met.
    """
    bus = Bus(cores=(0, 1), latency_s=20 * US, bandwidth_bytes_per_s=1e6)
    placement = _two_tasks(buses=[bus], chains=[SENSE_TO_COMMAND])

    assert placement.schedulable
    assert dict(placement.assignment) == {"estimator": 0, "controller": 1}
    assert [c.utilization for c in placement.cores] == [0.1, 0.2]
    (load,) = placement.buses
    assert load.bus == "core 0 - core 1" and load.cores == (0, 1)
    assert load.messages == ("estimator -> controller",)
    assert load.drain_s == pytest.approx(64 * US) and load.delivers
    assert load.utilization == pytest.approx(64 / 1000)
    (chain,) = placement.chains
    assert chain.cores == (0, 1)
    (hop,) = chain.hops
    assert (hop.producer, hop.consumer, hop.bus) == (
        "estimator",
        "controller",
        load.bus,
    )
    assert hop.transfer_s == pytest.approx(84 * US)
    assert chain.latency_s == pytest.approx(1384 * US)
    assert chain.met and chain.reason == "" and placement.chain_misses == ()


def test_chain_over_its_deadline_is_named_with_its_latency() -> None:
    """The same chain with a 1300 us deadline: 1384 > 1300, a miss."""
    bus = Bus(cores=(1, 0), latency_s=20 * US, bandwidth_bytes_per_s=1e6, name="spi")
    tight = Chain(
        name="tight",
        tasks=("estimator", "controller"),
        deadline_s=1300 * US,
        message_bytes=64,
    )
    placement = _two_tasks(buses=[bus], chains=[SENSE_TO_COMMAND, tight])

    assert placement.schedulable  # every task meets its own deadline
    (miss,) = placement.chain_misses
    assert miss.chain == "tight" and not miss.met
    assert miss.latency_s == pytest.approx(1384 * US)
    assert "over its deadline" in miss.reason
    assert placement.buses[0].bus == "spi"
    # one message, shared by both chains: the hop is counted once on the bus
    assert placement.buses[0].messages == ("estimator -> controller",)


def test_chain_on_one_core_needs_no_bus() -> None:
    """Both tasks on core 0; at equal periods the controller is first by name.

    R_ctl = 200; R_est = 100 + ceil(R/1000) * 200 = 300.
    L = R_est + (T_ctl + R_ctl) = 300 + (1000 + 200) = 1500 us; the hop
    passes in memory (0).
    """
    placement = place(
        {"estimator": 1000 * US, "controller": 1000 * US},
        cores=1,
        step_times={"estimator": 100 * US, "controller": 200 * US},
        chains=[
            Chain(name="local", tasks=("estimator", "controller"), deadline_s=3e-3)
        ],
    )
    (chain,) = placement.chains
    assert chain.hops[0].bus is None and chain.hops[0].transfer_s == 0.0
    assert chain.latency_s == pytest.approx(1500 * US) and chain.met
    assert placement.buses == ()


def test_a_one_task_chain_is_the_tasks_response_time() -> None:
    """From the task's sample to its output: R = 200 us, no period added."""
    placement = _two_tasks(
        chains=[Chain(name="alone", tasks=("controller",), deadline_s=1e-3)]
    )
    (chain,) = placement.chains
    assert chain.hops == () and chain.latency_s == pytest.approx(200 * US)
    assert chain.latency_s == placement.response_times["controller"]


def test_messages_on_one_bus_each_wait_for_one_of_the_other() -> None:
    """Two hops on one bus: a -> b (32 B) and c -> d (96 B), 1 MB/s, 10 us.

    a, c on core 0 (T 1000, C 100 and T 2000, C 100); b, d on core 1
    (T 1000, C 100 and T 2000, C 100). R_a = 100; R_c = 100 + 100 = 200;
    R_b = 100; R_d = 200.
    Occupancies 32 and 96 us, drain = 128 us; producers' T - R: a 900, c 1800,
    both >= 128: the bus delivers. Each hop takes 10 + 128 = 138 us.
    L_ab = R_a + 138 + (T_b + R_b) = 100 + 138 + (1000 + 100) = 1338
    L_cd = R_c + 138 + (T_d + R_d) = 200 + 138 + (2000 + 200) = 2538
    Load = 32/1000 + 96/2000 = 0.08.
    """
    placement = place(
        {"a": 1e-3, "b": 1e-3, "c": 2e-3, "d": 2e-3},
        cores=2,
        step_times={k: 100 * US for k in "abcd"},
        pinned={"a": 0, "c": 0, "b": 1, "d": 1},
        buses=[Bus(cores=(0, 1), latency_s=10 * US, bandwidth_bytes_per_s=1e6)],
        chains=[
            Chain(name="ab", tasks=("a", "b"), deadline_s=5e-3, message_bytes=32),
            Chain(name="cd", tasks=("c", "d"), deadline_s=5e-3, message_bytes=(96,)),
        ],
    )
    (load,) = placement.buses
    assert load.messages == ("a -> b", "c -> d")
    assert load.drain_s == pytest.approx(128 * US)
    assert load.utilization == pytest.approx(0.08)
    ab, cd = placement.chains
    assert ab.hops[0].transfer_s == cd.hops[0].transfer_s == pytest.approx(138 * US)
    assert ab.latency_s == pytest.approx(1338 * US)
    assert cd.latency_s == pytest.approx(2538 * US)
    assert ab.met and cd.met


def test_a_bus_that_cannot_deliver_between_sends_names_its_chains() -> None:
    """1000 bytes at 1 MB/s take 1000 us on the bus, more than the producer's
    T - R = 1000 - 100 = 900 us: a second message could queue behind the
    first, so the hop has no bound and the chain is named."""
    bus = Bus(cores=(0, 1), latency_s=0.0, bandwidth_bytes_per_s=1e6, name="can")
    big = Chain(
        name="big",
        tasks=("estimator", "controller"),
        deadline_s=10e-3,
        message_bytes=1000,
    )
    placement = _two_tasks(buses=[bus], chains=[big])
    (load,) = placement.buses
    assert not load.delivers and load.utilization == pytest.approx(1.0)
    (miss,) = placement.chain_misses
    assert miss.latency_s is None and math.isinf(miss.hops[0].transfer_s)
    assert "bus 'can' cannot deliver" in miss.reason


def test_a_hop_between_cores_no_bus_links_names_the_chain() -> None:
    placement = _two_tasks(chains=[SENSE_TO_COMMAND])
    (miss,) = placement.chain_misses
    assert miss.latency_s is None
    assert "no bus links core 0 ('estimator') and core 1 ('controller')" in miss.reason


def test_a_task_over_its_deadline_leaves_its_chain_unbounded() -> None:
    """The controller (C 1200 > T 1000) misses; the chain has no latency."""
    placement = place(
        {"estimator": 1000 * US, "controller": 1000 * US},
        cores=2,
        step_times={"estimator": 100 * US, "controller": 1200 * US},
        pinned={"estimator": 0, "controller": 1},
        buses=[Bus(cores=(0, 1), latency_s=0.0, bandwidth_bytes_per_s=1e9)],
        chains=[SENSE_TO_COMMAND],
    )
    assert not placement.schedulable
    (miss,) = placement.chain_misses
    assert miss.latency_s is None
    assert "task 'controller' misses its deadline" in miss.reason


def test_pinned_tasks_stay_put_and_the_rest_fit_around_them() -> None:
    """a (U 0.6) pinned to core 1; b (U 0.5) and c (U 0.3) placed first fit
    decreasing: b on core 0, c on core 0 (0.8, RTA passes: R_c = 300 + 500
    = 800 <= 1000)."""
    placement = place(
        {"a": 1e-3, "b": 1e-3, "c": 1e-3},
        cores=2,
        step_times={"a": 600 * US, "b": 500 * US, "c": 300 * US},
        pinned={"a": 1},
    )
    assert dict(placement.assignment) == {"b": 0, "c": 0, "a": 1}
    assert placement.schedulable


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pinned": {"nope": 0}}, "not a task"),
        ({"pinned": {"estimator": 2}}, "cores are 0 .. 1"),
        (
            {"buses": [Bus(cores=(0, 0), latency_s=0, bandwidth_bytes_per_s=1)]},
            "to itself",
        ),
        (
            {"buses": [Bus(cores=(0, 3), latency_s=0, bandwidth_bytes_per_s=1)]},
            "two of the cores",
        ),
        (
            {"buses": [Bus(cores=(0, 1), latency_s=-1.0, bandwidth_bytes_per_s=1)]},
            "negative latency",
        ),
        (
            {"buses": [Bus(cores=(0, 1), latency_s=0, bandwidth_bytes_per_s=0)]},
            "positive number of bytes",
        ),
        (
            {"buses": [Bus(cores=(0, 1), latency_s=0, bandwidth_bytes_per_s=1)] * 2},
            "two buses link",
        ),
        ({"chains": [Chain(name="x", tasks=(), deadline_s=1.0)]}, "no tasks"),
        ({"chains": [Chain(name="x", tasks=("nope",), deadline_s=1.0)]}, "not a task"),
        (
            {"chains": [Chain(name="x", tasks=("estimator",), deadline_s=0.0)]},
            "must be positive",
        ),
        ({"chains": [SENSE_TO_COMMAND, SENSE_TO_COMMAND]}, "share a name"),
        (
            {
                "chains": [
                    Chain(
                        name="x",
                        tasks=("estimator", "controller"),
                        deadline_s=1.0,
                        message_bytes=(1, 2),
                    )
                ]
            },
            "1 hops and 2 message sizes",
        ),
        (
            {
                "buses": [Bus(cores=(0, 1), latency_s=0, bandwidth_bytes_per_s=1)],
                "chains": [
                    Chain(name="x", tasks=("estimator", "controller"), deadline_s=1.0)
                ],
            },
            "give its message_bytes",
        ),
        (
            {
                "buses": [Bus(cores=(0, 1), latency_s=0, bandwidth_bytes_per_s=1e9)],
                "chains": [
                    SENSE_TO_COMMAND,
                    Chain(
                        name="y",
                        tasks=("estimator", "controller"),
                        deadline_s=1.0,
                        message_bytes=8,
                    ),
                ],
            },
            "two message sizes",
        ),
    ],
)
def test_bad_pins_buses_and_chains_raise_benchmark_error(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(BenchmarkError, match=match):
        _two_tasks(**kwargs)


def test_a_jaxonomy_loop_gets_every_block_a_home_and_its_chain_a_latency() -> None:
    """A sampled speed sensor and a PI, both at 1 ms, from a jaxonomy diagram.

    ``rates_of`` keys them by block: ``sensor`` and ``pi``. Pinned apart (C 50
    and 30 us), each alone on its core: R = C. One double (8 B) on a 5 us,
    10 MB/s bus: 0.8 us, ceil to 800 ns; hop = 5 + 0.8 = 5.8 us.
    L = R_sensor + 5.8 + (T_pi + R_pi) = 50 + 5.8 + (1000 + 30) = 1085.8 us
    <= 3 ms.
    """
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxonomy import library as lib

    builder = jaxonomy.DiagramBuilder()
    motor = builder.add(lib.Integrator(0.0, name="motor"))
    sensor = builder.add(lib.ZeroOrderHold(1e-3, name="sensor"))
    pi = builder.add(lib.PIDController2DOF(kp=1.0, ki=1.0, kd=0.0, dt=1e-3, name="pi"))
    builder.connect(motor.output_ports[0], sensor.input_ports[0])
    reference = builder.add(lib.Constant(1.0, name="reference"))
    builder.connect(reference.output_ports[0], pi.input_ports[0])
    builder.connect(sensor.output_ports[0], pi.input_ports[1])
    builder.connect(pi.output_ports[0], motor.input_ports[0])
    diagram = builder.build(name="loop")

    placement = place(
        diagram,
        cores=2,
        step_times={"sensor": 50 * US, "pi": 30 * US},
        pinned={"sensor": 0, "pi": 1},
        buses=[Bus(cores=(0, 1), latency_s=5 * US, bandwidth_bytes_per_s=10e6)],
        chains=[
            Chain(
                name="speed", tasks=("sensor", "pi"), deadline_s=3e-3, message_bytes=8
            )
        ],
    )
    assert sorted(placement.assignment) == ["pi", "sensor"]  # every block a home
    assert [c.utilization for c in placement.cores] == [0.05, 0.03]
    (chain,) = placement.chains
    assert chain.hops[0].transfer_s == pytest.approx(5.8 * US)
    assert chain.latency_s == pytest.approx(1085.8 * US) and chain.met
