# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Map periodic tasks onto cores and check every deadline is met.

A multi-rate controller deploys as one periodic task per rate. Given each
task's period and its measured worst-case step time, :func:`place` assigns
tasks to cores and runs a rate-monotonic response-time analysis on each
core, so the verdict says, per task, the worst-case response and the
deadline it would miss.

* :func:`rates_of` reads the periods from a jaxonomy ``Diagram`` or
  ``LeafSystem`` (public attributes only).
* :func:`place` takes those rates, the step times — a
  :class:`~jaxility.bench.BenchRecord` (its ``solve.max_ns``) or seconds —
  and a core count, and returns a :class:`Placement`. Tasks may be pinned to
  a core; :class:`Bus` links between cores and :class:`Chain` s of tasks
  that feed each other give each chain's end-to-end latency, checked against
  its deadline.

Model: independent, preemptive, fixed-priority tasks released together at
t = 0 (the critical instant, so offsets are ignored), constrained deadlines
(0 < D ≤ T), no blocking, no migration, zero context-switch cost. Times are
quantised to integer nanoseconds — execution times rounded up, periods and
deadlines rounded down, both conservative — so the analysis is exact
integer arithmetic.

Chains: a task reads its inputs when it is released and writes its outputs
when it completes, the last value held (no queue). A hop between two tasks on
one core passes the value in memory; a hop across cores is a message on the
bus between them, queued when its producer completes and delivered after the
bus's latency plus its bytes over the bandwidth, behind at most one message of
every other hop on that bus (first in, first out). That bound holds while the
bus delivers one of each of its messages, ``drain``, within ``T - R`` of every
producer on it (the least time between two of its sends); a bus that cannot
is named and its chains get no latency. A chain's worst end-to-end latency,
from the first task's sample of its input (its release) to the last task's
output that reflects that sample, is the classic bound for unsynchronised
periodic tasks::

    L = R_1 + Σ_{i ≥ 2} (T_i + R_i) + Σ_bus hops (latency + drain)

each later task possibly having just missed the value (a period) and then
taking its worst response; for one task it is the task's response time. A
change that arrives between two samples of the first task waits up to one
more of its periods, ``T_1``, which is not counted.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Union

from .bench.record import BenchRecord
from .errors import BenchmarkError

__all__ = [
    "Bus",
    "BusLoad",
    "Chain",
    "ChainLatency",
    "CoreLoad",
    "DeadlineMiss",
    "Hop",
    "Placement",
    "place",
    "rates_of",
]

StepTime = Union[BenchRecord, float, int]
"""A task's worst-case execution time: a benchmark record or seconds."""

_NS_PER_S = 10**9


@dataclass(frozen=True)
class CoreLoad:
    """The tasks on one core, highest priority first."""

    core: int
    tasks: tuple[str, ...]
    """Rate-monotonic priority order: shorter period first, ties by name."""

    utilization: float
    """Σ C/T over the core's tasks."""


@dataclass(frozen=True)
class DeadlineMiss:
    """A task whose worst-case response exceeds its deadline."""

    task: str
    core: int
    deadline_s: float
    response_s: float
    """The first response-time iterate past the deadline — a lower bound on
    the true worst case, which may be unbounded on an overloaded core."""


@dataclass(frozen=True)
class Bus:
    """A link between two cores, with its latency and bandwidth stated."""

    cores: tuple[int, int]
    """The two cores it links (either order)."""
    latency_s: float
    """From a message's start on the bus to its arrival, its bytes aside."""
    bandwidth_bytes_per_s: float
    name: str | None = None
    """Defaults to ``"core <a> - core <b>"``."""

    @property
    def label(self) -> str:
        a, b = sorted(self.cores)
        return self.name or f"core {a} - core {b}"


@dataclass(frozen=True)
class Chain:
    """Tasks whose outputs feed each other, in order, and the deadline of the
    whole: from the first task's sample of its input to the last one's output
    that reflects it (see the module docstring)."""

    name: str
    tasks: tuple[str, ...]
    deadline_s: float
    message_bytes: int | tuple[int, ...] | None = None
    """What each task hands the next: one size per hop, or one for every
    hop. A hop that crosses a bus needs it; one on a single core does not."""


@dataclass(frozen=True)
class Hop:
    """One task's output to the next task of a chain."""

    producer: str
    consumer: str
    bus: str | None
    """The bus it crosses; ``None`` on one core."""
    transfer_s: float
    """0 on one core; on a bus, its latency plus one of each of its
    messages (:attr:`BusLoad.drain_s`); ``inf`` with no bound (no bus links
    the two cores, or the bus cannot deliver)."""


@dataclass(frozen=True)
class BusLoad:
    """The messages on one bus."""

    bus: str
    cores: tuple[int, int]
    messages: tuple[str, ...]
    """``"<producer> -> <consumer>"``, sorted."""
    utilization: float
    """Σ (bytes / bandwidth) / T over its messages (T: the producer's)."""
    drain_s: float
    """The time on the bus of one of each of its messages."""
    delivers: bool
    """``drain_s`` is within ``T - R`` of every producer on it, so no
    message waits behind two of another."""


@dataclass(frozen=True)
class ChainLatency:
    """A chain's worst end-to-end latency against its deadline."""

    chain: str
    tasks: tuple[str, ...]
    cores: tuple[int, ...]
    """Each task's core, in chain order."""
    hops: tuple[Hop, ...]
    latency_s: float | None
    """``None`` when it has no bound: a task of it misses its deadline, a hop
    has no bus, or a bus it crosses cannot deliver (:attr:`reason`)."""
    deadline_s: float
    met: bool
    reason: str = ""
    """Why it is not met; empty when it is."""


@dataclass(frozen=True)
class Placement:
    """Tasks assigned to cores, with each task's worst-case response time."""

    cores: tuple[CoreLoad, ...]
    response_times: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Task → worst-case response time (s); for a missed task, see
    :attr:`DeadlineMiss.response_s`."""

    misses: tuple[DeadlineMiss, ...] = ()
    buses: tuple[BusLoad, ...] = ()
    """One per bus given, with its messages (none if no hop crosses it)."""
    chains: tuple[ChainLatency, ...] = ()

    @property
    def schedulable(self) -> bool:
        """Every task meets its deadline."""
        return not self.misses

    @property
    def chain_misses(self) -> tuple[ChainLatency, ...]:
        """The chains whose latency is over their deadline or unbounded."""
        return tuple(c for c in self.chains if not c.met)

    @property
    def assignment(self) -> Mapping[str, int]:
        """Task → core index."""
        return MappingProxyType(
            {task: load.core for load in self.cores for task in load.tasks}
        )


# ---------------------------------------------------------------------------
# Rates from a jaxonomy system
# ---------------------------------------------------------------------------


def rates_of(system: Any, *, context: Any = None) -> dict[str, float]:
    """Each periodic leaf of a jaxonomy system → its period (s).

    Keys are the leaf's ``name_path_str``. A leaf whose periodic events run
    at more than one period gets one entry per period, keyed
    ``"<path>@<period>"``. Not placed (no entry):

    * continuous-only leaves (no periodic event — integrators, sources);
    * one-shot events, which jaxonomy declares with an infinite period.

    jaxonomy configures a block's periodic events when a context is created,
    so this calls ``system.create_context()`` unless ``context`` (one already
    created for ``system``) is given; a diagram whose exported inputs are
    unconnected needs them held while its context is built, as for
    simulation.

    Raises
    ------
    BenchmarkError
        ``system`` is not a jaxonomy system, its context cannot be built, or
        two leaves share a path.
    """
    if not hasattr(type(system), "periodic_events"):
        raise BenchmarkError(
            f"{type(system).__name__} is not a jaxonomy system; pass a "
            "Diagram or LeafSystem, or a mapping of task name to period."
        )
    if context is None:
        try:
            system.create_context()
        except Exception as exc:  # jaxonomy raises its own hierarchy
            raise BenchmarkError(
                f"could not build a context for {getattr(system, 'name', system)!r} "
                f"to read its periodic events ({type(exc).__name__}: {exc}); "
                "connect or hold its inputs and pass the context."
            ) from exc

    rates: dict[str, float] = {}
    for leaf in _leaves(system):
        periods = sorted(
            {
                float(event.event_data.period)
                for event in leaf.periodic_events.events
                if math.isfinite(float(event.event_data.period))
            }
        )
        path = leaf.name_path_str
        names = [path] if len(periods) == 1 else [f"{path}@{p!r}" for p in periods]
        for name, period in zip(names, periods):
            if name in rates:
                raise BenchmarkError(
                    f"two periodic leaves share the path {name!r}; give the "
                    "blocks distinct names."
                )
            rates[name] = period
    return rates


def _leaves(system: Any) -> list[Any]:
    leaves = getattr(system, "leaf_systems", None)
    if leaves is not None:
        return list(leaves)
    nodes = getattr(system, "nodes", None)
    if nodes is None:
        return [system]
    # A diagram nested in a parent hands its leaf list up; walk its nodes.
    return [leaf for node in nodes for leaf in _leaves(node)]


# ---------------------------------------------------------------------------
# Placement and response-time analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Task:
    name: str
    c_ns: int
    t_ns: int
    d_ns: int

    @property
    def utilization(self) -> float:
        return self.c_ns / self.t_ns

    @property
    def priority_key(self) -> tuple[int, str]:
        return (self.t_ns, self.name)


def place(
    rates: Mapping[str, float] | Any,
    *,
    cores: int,
    step_times: Mapping[str, StepTime],
    deadlines: Mapping[str, float] | None = None,
    pinned: Mapping[str, int] | None = None,
    buses: Sequence[Bus] = (),
    chains: Sequence[Chain] = (),
) -> Placement:
    """Assign periodic tasks to cores and check their deadlines.

    Pinned tasks go on their cores first. The others go first-fit decreasing
    by utilization (ties by name): a task is
    admitted to the first core on which rate-monotonic response-time
    analysis still passes for every task, itself included; if no core admits
    it, it goes on the least-loaded core and the verdict fails. On each
    core, priorities are rate-monotonic (shorter period higher, ties by
    name) and the response time of task *i* is the fixed point of

        R = C_i + Σ_{j ∈ hp(i)} ⌈R / T_j⌉ · C_j,   from R = C_i,

    stopping at the fixed point or once R > D_i (a miss).

    Args
    ----
    rates
        Task → period (s), or a jaxonomy system (then :func:`rates_of`).
    cores
        Number of cores, ≥ 1.
    step_times
        Task → worst-case execution time: a :class:`BenchRecord` (its
        ``solve.max_ns``) or seconds. Extra keys are ignored.
    deadlines
        Task → relative deadline (s); default the period. Must satisfy
        0 < D ≤ T.
    pinned
        Task → the core it must run on (``0`` .. ``cores - 1``).
    buses
        The links between cores (at most one per pair of cores).
    chains
        Chains of tasks; each gets a :class:`ChainLatency` (see the module
        docstring for the bound). A chain whose consecutive tasks land on two
        cores no bus links has no latency, and is named so.

    Raises
    ------
    BenchmarkError
        ``cores`` < 1; a non-positive or non-finite period; a task with no
        step time or a negative one; a deadline outside (0, T]; a pin, bus or
        chain that names an unknown task or core, a second bus between two
        cores, a bus hop with no message size, or one hop given two sizes.
    """
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise BenchmarkError(f"cores must be an integer >= 1, got {cores!r}.")
    if not isinstance(rates, Mapping):
        rates = rates_of(rates)
    tasks = [
        _task(name, period, step_times, deadlines) for name, period in rates.items()
    ]
    pins = _pins(pinned, rates, cores)
    links = _buses(buses, cores)
    chain_specs = [_chain(c, rates) for c in chains]
    if len({c.name for c in chain_specs}) != len(chain_specs):
        raise BenchmarkError("two chains share a name; give each its own.")

    assigned: list[list[_Task]] = [[] for _ in range(cores)]
    by_name = {t.name: t for t in tasks}
    for name, core in sorted(pins.items()):
        assigned[core].append(by_name[name])
    unpinned = [t for t in tasks if t.name not in pins]
    for task in sorted(unpinned, key=lambda t: (-t.utilization, t.name)):
        for core_tasks in assigned:
            if _core_passes([*core_tasks, task]):
                core_tasks.append(task)
                break
        else:
            least = min(
                range(cores),
                key=lambda k: (sum(t.utilization for t in assigned[k]), k),
            )
            assigned[least].append(task)

    loads: list[CoreLoad] = []
    response: dict[str, float] = {}
    response_ns: dict[str, int | None] = {}
    misses: list[DeadlineMiss] = []
    for k, core_tasks in enumerate(assigned):
        ordered = sorted(core_tasks, key=lambda t: t.priority_key)
        for i, task in enumerate(ordered):
            r_ns, met = _response_time(task, ordered[:i])
            response[task.name] = r_ns / _NS_PER_S
            response_ns[task.name] = r_ns if met else None
            if not met:
                misses.append(
                    DeadlineMiss(
                        task=task.name,
                        core=k,
                        deadline_s=task.d_ns / _NS_PER_S,
                        response_s=r_ns / _NS_PER_S,
                    )
                )
        loads.append(
            CoreLoad(
                core=k,
                tasks=tuple(t.name for t in ordered),
                utilization=sum(t.utilization for t in ordered),
            )
        )
    home = {
        task.name: k for k, core_tasks in enumerate(assigned) for task in core_tasks
    }
    bus_loads, transfer = _bus_loads(links, chain_specs, home, by_name, response_ns)
    return Placement(
        cores=tuple(loads),
        response_times=MappingProxyType(response),
        misses=tuple(misses),
        buses=bus_loads,
        chains=tuple(
            _latency(c, home, links, bus_loads, transfer, by_name, response_ns)
            for c in chain_specs
        ),
    )


# ---------------------------------------------------------------------------
# Pins, buses and chains
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Chain:
    name: str
    tasks: tuple[str, ...]
    d_ns: int
    deadline_s: float
    sizes: tuple[int | None, ...]
    """Bytes per hop; ``None`` where none was stated."""


def _is_core(value: object, cores: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < cores


def _pins(
    pinned: Mapping[str, int] | None, rates: Mapping[str, float], cores: int
) -> dict[str, int]:
    pins = dict(pinned or {})
    for name, core in pins.items():
        if name not in rates:
            raise BenchmarkError(f"pinned names {name!r}, which is not a task.")
        if not _is_core(core, cores):
            raise BenchmarkError(
                f"task {name!r} is pinned to core {core!r}; cores are 0 .. {cores - 1}."
            )
    return pins


def _buses(buses: Sequence[Bus], cores: int) -> dict[frozenset[int], Bus]:
    links: dict[frozenset[int], Bus] = {}
    for bus in buses:
        if not isinstance(bus, Bus):
            raise BenchmarkError(f"buses takes Bus values, got {bus!r}.")
        pair = tuple(bus.cores)
        if len(pair) != 2 or not all(_is_core(c, cores) for c in pair):
            raise BenchmarkError(
                f"bus {bus.label!r} links {bus.cores!r}; it links two of the cores "
                f"0 .. {cores - 1}."
            )
        if pair[0] == pair[1]:
            raise BenchmarkError(f"bus {bus.label!r} links core {pair[0]} to itself.")
        if not _is_real(bus.latency_s) or not math.isfinite(bus.latency_s):
            raise BenchmarkError(f"bus {bus.label!r} has latency {bus.latency_s!r}.")
        if bus.latency_s < 0:
            raise BenchmarkError(f"bus {bus.label!r} has a negative latency.")
        bandwidth = bus.bandwidth_bytes_per_s
        if not _is_real(bandwidth) or not math.isfinite(bandwidth) or bandwidth <= 0:
            raise BenchmarkError(
                f"bus {bus.label!r} has bandwidth {bandwidth!r}; it must be a "
                "positive number of bytes per second."
            )
        key = frozenset(pair)
        if key in links:
            raise BenchmarkError(
                f"two buses link cores {sorted(key)}: {links[key].label!r} and "
                f"{bus.label!r}; give one per pair."
            )
        links[key] = bus
    return links


def _chain(chain: Chain, rates: Mapping[str, float]) -> _Chain:
    if not isinstance(chain, Chain):
        raise BenchmarkError(f"chains takes Chain values, got {chain!r}.")
    tasks = tuple(chain.tasks)
    if not tasks:
        raise BenchmarkError(f"chain {chain.name!r} has no tasks.")
    for name in tasks:
        if name not in rates:
            raise BenchmarkError(f"chain {chain.name!r} names {name!r}, not a task.")
    deadline = chain.deadline_s
    if not _is_real(deadline) or not math.isfinite(deadline) or deadline <= 0:
        raise BenchmarkError(
            f"chain {chain.name!r} has deadline {deadline!r}; it must be positive."
        )
    n_hops = len(tasks) - 1
    raw = chain.message_bytes
    sizes: tuple[int | None, ...]
    if raw is None:
        sizes = (None,) * n_hops
    elif isinstance(raw, bool) or not isinstance(raw, (int, tuple, list)):
        raise BenchmarkError(
            f"chain {chain.name!r} has message_bytes {raw!r}; give a whole number "
            "of bytes, or one per hop."
        )
    elif isinstance(raw, int):
        sizes = (raw,) * n_hops
    else:
        sizes = tuple(raw)
        if len(sizes) != n_hops:
            raise BenchmarkError(
                f"chain {chain.name!r} has {n_hops} hops and "
                f"{len(sizes)} message sizes."
            )
    for size in sizes:
        if size is not None and (
            isinstance(size, bool) or not isinstance(size, int) or size < 0
        ):
            raise BenchmarkError(
                f"chain {chain.name!r} has message size {size!r}; a size is a "
                "whole number of bytes."
            )
    return _Chain(
        name=chain.name,
        tasks=tasks,
        d_ns=math.floor(_exact(deadline) * _NS_PER_S),
        deadline_s=float(deadline),
        sizes=sizes,
    )


def _hops(chain: _Chain) -> list[tuple[str, str, int | None]]:
    return [
        (chain.tasks[k], chain.tasks[k + 1], chain.sizes[k])
        for k in range(len(chain.tasks) - 1)
    ]


def _bus_loads(
    links: Mapping[frozenset[int], Bus],
    chains: Sequence[_Chain],
    home: Mapping[str, int],
    tasks: Mapping[str, _Task],
    response_ns: Mapping[str, int | None],
) -> tuple[tuple[BusLoad, ...], dict[str, int | None]]:
    """Each bus's messages and load, and each bus's transfer time (ns) for a
    hop on it, ``None`` when it cannot deliver."""
    messages: dict[frozenset[int], dict[tuple[str, str], int]] = {
        key: {} for key in links
    }
    for chain in chains:
        for producer, consumer, size in _hops(chain):
            key = frozenset((home[producer], home[consumer]))
            if len(key) == 1 or key not in links:
                continue
            if size is None:
                raise BenchmarkError(
                    f"chain {chain.name!r}: {producer!r} -> {consumer!r} crosses "
                    f"bus {links[key].label!r}; give its message_bytes."
                )
            sent = messages[key]
            if sent.setdefault((producer, consumer), size) != size:
                raise BenchmarkError(
                    f"{producer!r} -> {consumer!r} is given two message sizes "
                    f"({sent[(producer, consumer)]} and {size} bytes)."
                )
    loads: list[BusLoad] = []
    transfer: dict[str, int | None] = {}
    for key, bus in links.items():
        bandwidth = _exact(bus.bandwidth_bytes_per_s)
        occupancy = {
            m: math.ceil(Fraction(size) * _NS_PER_S / bandwidth)
            for m, size in messages[key].items()
        }
        drain = sum(occupancy.values())
        delivers = all(_slack(tasks[p], response_ns[p]) >= drain for p, _ in occupancy)
        transfer[bus.label] = (
            math.ceil(_exact(bus.latency_s) * _NS_PER_S) + drain if delivers else None
        )
        low, high = sorted(key)
        loads.append(
            BusLoad(
                bus=bus.label,
                cores=(low, high),
                messages=tuple(sorted(f"{p} -> {c}" for p, c in occupancy)),
                utilization=sum(occupancy[m] / tasks[m[0]].t_ns for m in occupancy),
                drain_s=drain / _NS_PER_S,
                delivers=delivers,
            )
        )
    return tuple(loads), transfer


def _slack(producer: _Task, r_ns: int | None) -> float:
    """The least time between two of a producer's sends: ``T - R`` (its
    outputs are written anywhere in ``[release, release + R]``)."""
    return -math.inf if r_ns is None else producer.t_ns - r_ns


def _latency(
    chain: _Chain,
    home: Mapping[str, int],
    links: Mapping[frozenset[int], Bus],
    bus_loads: Sequence[BusLoad],
    transfer: Mapping[str, int | None],
    tasks: Mapping[str, _Task],
    response_ns: Mapping[str, int | None],
) -> ChainLatency:
    hops: list[Hop] = []
    reasons: list[str] = []
    total = 0
    for k, name in enumerate(chain.tasks):
        r_ns = response_ns[name]
        if r_ns is None:
            reasons.append(f"task {name!r} misses its deadline")
        else:
            # every task after the first may have just missed the value
            total += r_ns + (tasks[name].t_ns if k else 0)
    for producer, consumer, _ in _hops(chain):
        a, b = home[producer], home[consumer]
        if a == b:
            hops.append(Hop(producer, consumer, bus=None, transfer_s=0.0))
            continue
        bus = links.get(frozenset((a, b)))
        if bus is None:
            reasons.append(
                f"no bus links core {a} ({producer!r}) and core {b} ({consumer!r})"
            )
            hops.append(Hop(producer, consumer, bus=None, transfer_s=math.inf))
            continue
        w_ns = transfer[bus.label]
        if w_ns is None:
            load = next(x for x in bus_loads if x.bus == bus.label)
            reasons.append(
                f"bus {bus.label!r} cannot deliver its messages: one of each takes "
                f"{load.drain_s!r} s, more than the least time between two sends "
                "(T - R) of a producer on it"
            )
            hops.append(Hop(producer, consumer, bus=bus.label, transfer_s=math.inf))
            continue
        total += w_ns
        hops.append(Hop(producer, consumer, bus=bus.label, transfer_s=w_ns / _NS_PER_S))
    latency = None if reasons else total
    met = latency is not None and latency <= chain.d_ns
    if latency is not None and not met:
        reasons.append(
            f"its latency {latency / _NS_PER_S!r} s is over its deadline "
            f"{chain.deadline_s!r} s"
        )
    return ChainLatency(
        chain=chain.name,
        tasks=chain.tasks,
        cores=tuple(home[t] for t in chain.tasks),
        hops=tuple(hops),
        latency_s=None if latency is None else latency / _NS_PER_S,
        deadline_s=chain.deadline_s,
        met=met,
        reason="; ".join(reasons),
    )


def _task(
    name: str,
    period: float,
    step_times: Mapping[str, StepTime],
    deadlines: Mapping[str, float] | None,
) -> _Task:
    if not _is_real(period) or not math.isfinite(period) or period <= 0:
        raise BenchmarkError(
            f"task {name!r} has period {period!r}; a period must be positive "
            "and finite."
        )
    t_ns = math.floor(_exact(period) * _NS_PER_S)
    if t_ns < 1:
        raise BenchmarkError(f"task {name!r} has a period under 1 ns ({period!r}).")

    if name not in step_times:
        raise BenchmarkError(
            f"task {name!r} has no step time; give a BenchRecord or seconds "
            "in step_times."
        )
    step = step_times[name]
    if isinstance(step, BenchRecord):
        c_ns = math.ceil(_exact(step.solve.max_ns))
    elif _is_real(step) and math.isfinite(step) and step >= 0:
        c_ns = math.ceil(_exact(step) * _NS_PER_S)
    else:
        raise BenchmarkError(
            f"task {name!r} has step time {step!r}; give a BenchRecord or a "
            "non-negative number of seconds."
        )

    d_ns = t_ns
    if deadlines is not None and name in deadlines:
        deadline = deadlines[name]
        if not _is_real(deadline) or not math.isfinite(deadline) or deadline <= 0:
            raise BenchmarkError(
                f"task {name!r} has deadline {deadline!r}; it must be positive."
            )
        d_ns = math.floor(_exact(deadline) * _NS_PER_S)
        if d_ns < 1 or d_ns > t_ns:
            raise BenchmarkError(
                f"task {name!r} has deadline {deadline!r} s outside (0, period "
                f"{period!r} s]; only constrained deadlines are analysed."
            )
    return _Task(name=name, c_ns=c_ns, t_ns=t_ns, d_ns=d_ns)


def _is_real(value: object) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _exact(value: float) -> Fraction:
    # The decimal the float prints as, so 0.001 s is exactly 1_000_000 ns.
    return Fraction(repr(float(value)))


def _core_passes(tasks: list[_Task]) -> bool:
    ordered = sorted(tasks, key=lambda t: t.priority_key)
    return all(_response_time(t, ordered[:i])[1] for i, t in enumerate(ordered))


def _response_time(task: _Task, higher: list[_Task]) -> tuple[int, bool]:
    """(R in ns, met) by the standard iteration from R = C_i."""
    r = task.c_ns
    while r <= task.d_ns:
        nxt = task.c_ns + sum(-(-r // hp.t_ns) * hp.c_ns for hp in higher)
        if nxt == r:
            return r, True
        r = nxt
    return r, False
