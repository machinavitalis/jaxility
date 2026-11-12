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
  and a core count, and returns a :class:`Placement`.

Model: independent, preemptive, fixed-priority tasks released together at
t = 0 (the critical instant, so offsets are ignored), constrained deadlines
(0 < D ≤ T), no blocking, no migration, zero context-switch cost. Times are
quantised to integer nanoseconds — execution times rounded up, periods and
deadlines rounded down, both conservative — so the analysis is exact
integer arithmetic.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Union

from .bench.record import BenchRecord
from .errors import BenchmarkError

__all__ = [
    "CoreLoad",
    "DeadlineMiss",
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
class Placement:
    """Tasks assigned to cores, with each task's worst-case response time."""

    cores: tuple[CoreLoad, ...]
    response_times: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType({})
    )
    """Task → worst-case response time (s); for a missed task, see
    :attr:`DeadlineMiss.response_s`."""

    misses: tuple[DeadlineMiss, ...] = ()

    @property
    def schedulable(self) -> bool:
        """Every task meets its deadline."""
        return not self.misses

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
) -> Placement:
    """Assign periodic tasks to cores and check their deadlines.

    Tasks go first-fit decreasing by utilization (ties by name): a task is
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

    Raises
    ------
    BenchmarkError
        ``cores`` < 1; a non-positive or non-finite period; a task with no
        step time or a negative one; a deadline outside (0, T].
    """
    if isinstance(cores, bool) or not isinstance(cores, int) or cores < 1:
        raise BenchmarkError(f"cores must be an integer >= 1, got {cores!r}.")
    if not isinstance(rates, Mapping):
        rates = rates_of(rates)
    tasks = [
        _task(name, period, step_times, deadlines) for name, period in rates.items()
    ]

    assigned: list[list[_Task]] = [[] for _ in range(cores)]
    for task in sorted(tasks, key=lambda t: (-t.utilization, t.name)):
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
    misses: list[DeadlineMiss] = []
    for k, core_tasks in enumerate(assigned):
        ordered = sorted(core_tasks, key=lambda t: t.priority_key)
        for i, task in enumerate(ordered):
            r_ns, met = _response_time(task, ordered[:i])
            response[task.name] = r_ns / _NS_PER_S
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
    return Placement(
        cores=tuple(loads),
        response_times=MappingProxyType(response),
        misses=tuple(misses),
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
