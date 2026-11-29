# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A plant paced by the wall clock, in its own process.

A :class:`~jaxility.hil.JaxonomyPlant` advances by one ``jaxonomy.simulate``
call per period (tens of milliseconds on a laptop), so
:func:`~jaxility.hil.run_with_plant` against it is lock-step. A
:class:`RealTimePlant` takes the same plant (its factory returns a
``JaxonomyPlant``), integrates it at a fixed step of one period
(:func:`jaxility.lowering.integrated_step`, RK4) and compiles that step once
with ``jax.jit`` in its own process, where a period's advance takes
microseconds. Measured on an Apple-silicon laptop under a load near 40: one
``jaxonomy.simulate`` period 52 ms (a DC motor) to 107 ms (a cart-pole); the
jitted step 3.5 to 3.9 us median, 13 to 15 us at the 99th percentile; the same
step lowered to C by ``build_function`` and called from Python 15 to 19 us.

Its clock starts once the controller's step server has answered a first
``ping`` (:attr:`RealTimeRecord.server_ready_ns`): a freshly linked binary's
first start, which the system checks, took 2.2 s on a laptop linking and
running other fresh binaries, longer than a short run, and a container's
start takes about a second; none of it is the loop's.

It is paced by the wall clock: tick ``k`` is due at ``t0 + k * period``, or at
``t0 + k * wall_period_s`` when a slower clock is asked for: the plant still
advances one period a tick, so a controller built for 1 kHz runs as it would,
at a fraction of real time, over a transport that cannot keep 1 kHz. At each tick
it takes the controller's latest command, advances one period and publishes
its outputs, so command ``k`` (computed from the outputs of tick ``k``) has
until tick ``k + 1``. A command that is not there by then is a missed
deadline, and the plant holds the last one it has; a tick whose work ends
after the next tick is due is an overrun. Every tick's lateness, its step's
time and the command it applied are recorded (:class:`RealTimeRecord`).
Without a missed deadline the run's signals are those of the same loop in
lock-step with the compiled plant.

The plant and the controller's step server talk through pipes on this
machine; a board's I/O (a bus, a serial line, GPIO) is not wired.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..errors import HILError

__all__ = ["RealTimePlant", "RealTimeRecord"]

_SPIN_NS = 2_000_000
"""Before a tick, sleep until this close to it, then spin on the clock: a
sleep's wake-up under load is late by up to milliseconds."""

_QOS_CLASS_USER_INTERACTIVE = 0x21


class priority_raised(AbstractContextManager[str]):
    """Raise the calling thread to the class :func:`_raise_priority` asks
    for, for a ``with`` block, then restore what it had (macOS; elsewhere a
    no-op). A process started inside it starts with that class."""

    _libc: Any
    """The C library, loaded only on macOS."""

    def __enter__(self) -> str:
        import ctypes
        import ctypes.util
        import sys

        self._previous: int | None = None
        if sys.platform != "darwin":
            return "the default scheduling class"
        try:
            self._libc = libc = ctypes.CDLL(ctypes.util.find_library("c"))
            libc.pthread_self.restype = ctypes.c_void_p
            libc.pthread_get_qos_class_np.argtypes = (
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint),
                ctypes.POINTER(ctypes.c_int),
            )
            libc.pthread_set_qos_class_self_np.argtypes = (ctypes.c_uint, ctypes.c_int)
            current = ctypes.c_uint(0)
            relative = ctypes.c_int(0)
            if libc.pthread_get_qos_class_np(
                libc.pthread_self(), ctypes.byref(current), ctypes.byref(relative)
            ):
                return "the default scheduling class"
            self._previous = int(current.value)
        except (OSError, AttributeError):
            return "the default scheduling class"
        return _raise_priority()

    def __exit__(self, *exc: object) -> None:
        if self._previous is not None:
            self._libc.pthread_set_qos_class_self_np(self._previous, 0)


def _raise_priority() -> str:
    """Ask for the scheduling class a real-time loop needs, without privilege:
    macOS's user-interactive quality of service; elsewhere, nothing (a
    real-time class needs privilege). Says what it got."""
    import ctypes
    import ctypes.util
    import sys

    if sys.platform != "darwin":
        return "the default scheduling class"
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        libc.pthread_set_qos_class_self_np.argtypes = (ctypes.c_uint, ctypes.c_int)
        if libc.pthread_set_qos_class_self_np(_QOS_CLASS_USER_INTERACTIVE, 0) == 0:
            return "macOS user-interactive QoS"
    except (OSError, AttributeError):
        pass
    return "the default scheduling class"


_START_NS = 100_000_000
"""How long after the start is asked for the first tick is due."""


@dataclass(frozen=True)
class RealTimeRecord:
    """What a :class:`RealTimePlant` measured over a run."""

    period_s: float
    ticks: int
    route: str
    """How the plant was stepped (``"jax.jit of the plant's rk4 step"``)."""
    where: str
    """Where it ran, in words."""
    step_ns: np.ndarray
    """Each tick's advance and publication, in nanoseconds (tick 0 publishes
    only)."""
    lateness_ns: np.ndarray
    """How late each tick started after it was due."""
    applied: np.ndarray
    """The controller step whose command each tick applied (``-1``: none yet,
    the inputs at zero); tick ``k`` applies command ``k - 1`` when it was on
    time."""
    overruns: tuple[int, ...]
    """Ticks whose work ended after the next tick was due."""
    missed: tuple[int, ...]
    """Controller steps whose command reached the plant after its next tick."""
    round_trip_ns: np.ndarray
    """Per controller step: from the plant's outputs received to the command
    sent (the controller's step and its transport)."""
    wall_period_s: float | None = None
    """The wall-clock time between ticks (``period_s`` in real time)."""
    server_ready_ns: int | None = None
    """From the step server's start to its first answer; the plant's clock
    started after it, so no tick counts it."""

    def summary(self) -> dict[str, float]:
        """The counts and the distributions as numbers."""

        def pct(a: np.ndarray, q: float) -> float:
            return float(np.percentile(a, q)) if a.size else 0.0

        steps = self.step_ns[1:] if self.step_ns.size > 1 else self.step_ns
        return {
            "period_s": self.period_s,
            "wall_period_s": self.wall_period_s or self.period_s,
            "ticks": float(self.ticks),
            "overruns": float(len(self.overruns)),
            "missed": float(len(self.missed)),
            "step_p50_ns": pct(steps, 50),
            "step_p99_ns": pct(steps, 99),
            "step_max_ns": float(steps.max()) if steps.size else 0.0,
            "lateness_p50_ns": pct(self.lateness_ns, 50),
            "lateness_p99_ns": pct(self.lateness_ns, 99),
            "lateness_max_ns": float(self.lateness_ns.max())
            if self.lateness_ns.size
            else 0.0,
            "round_trip_p50_ns": pct(self.round_trip_ns, 50),
            "round_trip_p99_ns": pct(self.round_trip_ns, 99),
            **(
                {"server_ready_ns": float(self.server_ready_ns)}
                if self.server_ready_ns is not None
                else {}
            ),
        }


def _compile(factory: Any, args: tuple[Any, ...], period: float, method: str) -> Any:
    """The plant's step, jitted: ``advance(x, u) -> (x_next, outputs at
    x_next)``, with its names, shapes and initial state."""
    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from ..lowering import integrated_step
    from .cosim import _resolve

    plant = _resolve(factory)(*args)
    shapes = tuple(tuple(s) for s in plant.input_shapes)
    step = integrated_step(
        plant.diagram, input_shapes=shapes, step_s=period, method=method
    )

    def advance(x: Any, *u: Any) -> Any:
        xn = step.fn(x, *u)[0]
        return xn, step.fn(xn, *u)[1:]

    def outputs(x: Any, *u: Any) -> Any:
        return step.fn(x, *u)[1:]

    zeros = tuple(jnp.zeros(s) for s in shapes)
    return (
        plant,
        shapes,
        jax.jit(advance),
        jax.jit(outputs),
        jnp.asarray(step.initial_state),
        zeros,
    )


def _wait_until(due: int) -> None:
    while True:
        left = due - time.perf_counter_ns()
        if left <= 0:
            return
        if left > _SPIN_NS + 100_000:
            time.sleep((left - _SPIN_NS) / 1e9)


def _named(plant: Any, values: Sequence[Any]) -> dict[str, np.ndarray]:
    return {
        n: np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()
        for n, v in zip(plant.output_names, values)
    }


class _Board:
    """The run's shared memory: a slot per tick for the plant's outputs and a
    slot per controller step for its command, each side's count of slots
    written published behind a lock only its writer takes (:func:`_publish`),
    so neither side waits on the other."""

    def __init__(self, n: int, n_out: int, n_in: int, name: str | None = None) -> None:
        from multiprocessing import shared_memory

        size = max(8, 8 * n * (n_out + n_in))
        self.shm = (
            shared_memory.SharedMemory(create=True, size=size)
            if name is None
            else shared_memory.SharedMemory(name=name)
        )
        self.owner = name is None
        buf = np.ndarray((n * (n_out + n_in),), dtype=np.float64, buffer=self.shm.buf)
        self.outputs = buf[: n * n_out].reshape(n, n_out)
        self.commands = buf[n * n_out :].reshape(n, n_in)

    def close(self) -> None:
        del self.outputs, self.commands
        self.shm.close()
        if self.owner:
            self.shm.unlink()


def _count(counter: Any) -> int:
    """A count read without its lock: each count has one writer, and the slot
    read after it is found through it."""
    return int(counter.get_obj().value)


def _publish(counter: Any, value: int) -> None:
    """A count written behind its lock, whose system calls order the slot's
    writes before it (a full barrier on Arm too); only its one writer takes
    it, so it never waits."""
    with counter.get_lock():
        counter.value = value


def _realtime_main(
    conn: Any,
    out_count: Any,
    in_count: Any,
    factory: Any,
    args: tuple[Any, ...],
    period: float,
    method: str,
    warmup: int,
    wall: float,
) -> None:
    """The plant process: compile, warm up, then keep the clock (a tick every
    ``wall`` seconds, each advancing ``period``).

    During a run nothing waits: commands are read from shared memory at each
    tick (the latest one written) and outputs written there, the counts
    published behind their locks.
    """
    import gc

    priority = _raise_priority()
    try:
        plant, shapes, advance, outputs, x0, zeros = _compile(
            factory, args, period, method
        )
        warm = []
        x = x0
        for _ in range(warmup):
            t = time.perf_counter_ns()
            x, y = advance(x, *zeros)
            _named(plant, y)
            warm.append(time.perf_counter_ns() - t)
        y0 = _named(plant, outputs(x0, *zeros))
        sizes = tuple(int(np.prod(s, dtype=np.int64)) for s in shapes)
        layout = (tuple(plant.input_names), sizes)
        conn.send(("ok", y0, np.asarray(warm, dtype=np.int64), priority, layout))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        return
    cuts = np.cumsum(sizes)[:-1]
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message[0] == "close":
            return
        n, t0, name, n_out, n_in = message[1:]
        board = _Board(n, n_out, n_in, name)
        step_ns = np.zeros(n, dtype=np.int64)
        late_ns = np.zeros(n, dtype=np.int64)
        applied = np.full(n, -1, dtype=np.int64)
        overruns: list[int] = []
        x, held, held_seq = x0, zeros, -1
        due_ns = int(round(wall * 1e9))
        gc.disable()  # no collection pause inside a tick
        for k in range(n):
            due = t0 + k * due_ns
            _wait_until(due)
            start = time.perf_counter_ns()
            late_ns[k] = start - due
            if k == 0:
                y = outputs(x0, *zeros)
            else:
                latest = _count(in_count) - 1  # the latest command wins
                if latest > held_seq:
                    held_seq = latest
                    flat = board.commands[latest].copy()
                    held = tuple(
                        part.reshape(s) for part, s in zip(np.split(flat, cuts), shapes)
                    )
                applied[k] = held_seq
                x, y = advance(x, *held)
            board.outputs[k] = np.concatenate(
                [np.asarray(v, dtype=np.float64).ravel() for v in y]
            )
            _publish(out_count, k + 1)
            end = time.perf_counter_ns()
            step_ns[k] = end - start
            if end > due + due_ns:
                overruns.append(k)
        gc.enable()
        board.close()
        conn.send(("done", step_ns, late_ns, applied, tuple(overruns)))


class RealTimePlant:
    """A plant compiled once and paced by the wall clock in its own process.

    ``factory`` (as for :class:`~jaxility.hil.PlantProcess`) returns a
    :class:`~jaxility.hil.JaxonomyPlant`: its diagram, input and output names
    and input shapes. In the new process the diagram is integrated at a fixed
    step of ``period_s`` (``method``, RK4 by default:
    :func:`~jaxility.lowering.integrated_step`), that step is jitted and run
    ``warmup`` times (:attr:`warm_step_ns`), and :attr:`initial_outputs` are
    the plant's at its initial state with the inputs at zero.

    :func:`~jaxility.hil.run_with_plant` given a ``RealTimePlant`` runs in real
    time: see the module. Its record's ``realtime`` field is a
    :class:`RealTimeRecord`. ``wall_period_s`` paces the ticks by another
    clock than ``period_s``: each tick still advances one ``period_s``, so a
    1 ms controller runs at a tenth of real time with ``wall_period_s=0.01``.

    Raises
    ------
    HILError
        The plant cannot be built or compiled, or the process stops answering.
    """

    def __init__(
        self,
        factory: Any,
        *args: Any,
        period_s: float,
        method: str = "rk4",
        warmup: int = 200,
        timeout_s: float = 180.0,
        wall_period_s: float | None = None,
    ) -> None:
        if not period_s > 0:
            raise HILError(f"period_s must be positive, got {period_s!r}")
        if wall_period_s is not None and not wall_period_s > 0:
            raise HILError(f"wall_period_s must be positive, got {wall_period_s!r}")
        self.period_s = float(period_s)
        self.wall_period_s = float(wall_period_s or period_s)
        """The wall-clock time between ticks; ``period_s`` (real time) by
        default."""
        self.method = method
        self.timeout_s = timeout_s
        self.route = f"jax.jit of the plant's {method} step, compiled once"
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._out_count = ctx.Value("q", 0)
        self._in_count = ctx.Value("q", 0)
        self._board: _Board | None = None
        self._proc = ctx.Process(
            target=_realtime_main,
            args=(
                child,
                self._out_count,
                self._in_count,
                factory,
                args,
                self.period_s,
                method,
                warmup,
                self.wall_period_s,
            ),
            daemon=True,
        )
        self._proc.start()
        child.close()
        self.pid = self._proc.pid
        if not self._conn.poll(timeout_s):
            self.close()
            raise HILError(f"real-time plant: not compiled within {timeout_s} s")
        status, *payload = self._conn.recv()
        if status != "ok":
            self.close()
            raise HILError(f"real-time plant failed to start: {payload[0]}")
        self.initial_outputs: dict[str, np.ndarray] = dict(payload[0])
        self.warm_step_ns: np.ndarray = payload[1]
        self.priority: str = payload[2]
        """The scheduling class the plant process got."""
        self._input_names, self._input_sizes = payload[3]
        self._output_sizes = [int(v.size) for v in self.initial_outputs.values()]

    @property
    def where(self) -> str:
        slowed = (
            ""
            if self.wall_period_s == self.period_s
            else (
                f", one {self.period_s * 1e3:g} ms period a tick "
                f"({self.period_s / self.wall_period_s:g}x real time)"
            )
        )
        return (
            f"the plant on this machine (pid {self.pid}, {self.priority}), "
            f"{self.route}, paced by its clock at {1 / self.wall_period_s:g} Hz"
            f"{slowed}; a board's I/O is not wired"
        )

    # -- the run, as run_with_plant drives it --------------------------------

    def start(self, n_ticks: int) -> None:
        """Schedule ``n_ticks`` ticks, the first a moment from now."""
        n_out, n_in = sum(self._output_sizes), sum(self._input_sizes)
        self._board = _Board(int(n_ticks), n_out, n_in)
        self._read = 0
        _publish(self._out_count, 0)
        _publish(self._in_count, 0)
        t0 = time.perf_counter_ns() + _START_NS
        self._conn.send(("start", int(n_ticks), t0, self._board.shm.name, n_out, n_in))

    def receive(self) -> tuple[int, dict[str, np.ndarray]]:
        """The next tick's outputs, as ``(tick, outputs)``, read from shared
        memory as soon as the plant has written them (the count is polled)."""
        assert self._board is not None, "start() first"
        k = self._read
        deadline = time.monotonic() + self.timeout_s
        while _count(self._out_count) <= k:
            if time.monotonic() > deadline:
                raise HILError(f"real-time plant: no tick within {self.timeout_s} s")
            if not self._proc.is_alive():
                raise HILError("real-time plant process exited during the run")
        row = self._board.outputs[k].copy()
        self._read = k + 1
        cuts = np.cumsum(self._output_sizes)[:-1]
        return k, dict(zip(self.initial_outputs, np.split(row, cuts)))

    def send(self, seq: int, inputs: Mapping[str, np.ndarray]) -> None:
        """Controller step ``seq``'s command, written to its slot and published."""
        assert self._board is not None, "start() first"
        self._board.commands[seq] = np.concatenate(
            [
                np.asarray(inputs[name], dtype=np.float64).ravel()
                for name in self._input_names
            ]
        )
        _publish(self._in_count, seq + 1)

    def finish(
        self, round_trip_ns: Sequence[int], *, server_ready_ns: int | None = None
    ) -> RealTimeRecord:
        """Wait for the run's end and return what the plant measured."""
        while True:
            if not self._conn.poll(self.timeout_s):
                raise HILError("real-time plant: the run did not end")
            message = self._conn.recv()
            if message[0] == "done":
                break
        if self._board is not None:
            self._board.close()
            self._board = None
        _, step_ns, late_ns, applied, overruns = message
        n = int(applied.size)
        missed = tuple(k for k in range(n - 1) if int(applied[k + 1]) != k)
        return RealTimeRecord(
            period_s=self.period_s,
            ticks=n,
            route=self.route,
            where=self.where,
            step_ns=np.asarray(step_ns),
            lateness_ns=np.asarray(late_ns),
            applied=np.asarray(applied),
            overruns=tuple(int(k) for k in overruns),
            missed=missed,
            round_trip_ns=np.asarray(round_trip_ns, dtype=np.int64),
            wall_period_s=self.wall_period_s,
            server_ready_ns=server_ready_ns,
        )

    def close(self) -> None:
        if self._board is not None:
            self._board.close()
            self._board = None
        if self._proc.is_alive():
            try:
                self._conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join()

    def __enter__(self) -> RealTimePlant:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
