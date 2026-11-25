# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The controller against a plant that runs as a separate process.

:func:`run_hil` compares a binary that carries its own plant with a reference.
This module closes the loop through processes instead: the controller is a
step server (:func:`jaxility.build_tunable`) reached through its runner — a
local subprocess for software-in-the-loop, ``ssh`` to the board for
hardware-in-the-loop — and the plant is a :class:`PlantProcess`, a Python
process (a jaxonomy simulation, say: :class:`JaxonomyPlant`) reached over a
pipe. :func:`run_with_plant` steps them in lock-step at a fixed period:

    plant outputs + sources at t[k] -> faults -> controller step
    -> controller outputs -> faults -> plant advanced to t[k+1]

Every signal is named (the plant's outputs and inputs, the controller's
inputs and outputs, and ``sources`` such as a set point). A :class:`Fault`
changes one named signal over a stated time window. The record
(:class:`CosimRecord`) carries every signal at every step, the faults and the
steps they covered, the parameter changes applied (from
:meth:`LocalRunner.set_parameter`), the artifact's hash before and after, and a
:class:`~jaxility.bench.BenchRecord` with the controller's time for each step.
"""

from __future__ import annotations

import importlib
import logging
import multiprocessing
import os
import select
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import blake3
import numpy as np

from ..errors import HILError

if TYPE_CHECKING:
    from ..bench.record import BenchRecord
    from .realtime import RealTimePlant, RealTimeRecord

FaultKind = Literal["set", "offset", "scale", "stuck"]


def _where(runner: Any) -> str | None:
    """The runner's ``where`` (a container runner's), when it says one."""
    where = getattr(runner, "where", None)
    return where if isinstance(where, str) else None


class StepConnection:
    """A running step server, spoken to line by line over its stdin / stdout.

    The protocol (written by :func:`jaxility.build_tunable`'s server):
    ``step <u...>`` -> ``ok <y...> <ns>``; ``set <name> <v...>`` -> ``ok``;
    ``get <name>`` -> ``ok <v...>``; ``ping`` -> ``ok``; ``quit`` ->
    ``bye <peak_rss_kib>``.

    With ``xcp_a2l`` (the build's A2L) the server is started with
    ``--xcp-tcp 0`` and :meth:`set_parameter` / :meth:`get_parameter` go over
    XCP on TCP instead, a download or an upload by the A2L's address
    (:mod:`jaxility.xcp`); steps stay on the stdio channel.
    """

    def __init__(
        self,
        argv: list[str],
        *,
        label: str,
        timeout_s: float,
        xcp_a2l: Path | None = None,
    ) -> None:
        self.label = label
        self.timeout_s = timeout_s
        self.peak_rss_kib: int | None = None
        self.transport = "the step server's stdio"
        """How a parameter reaches the server."""
        self._xcp: Any = None
        self._xcp_map: dict[str, tuple[int, int, str]] = {}
        if xcp_a2l is not None:
            argv = [*argv, "--xcp-tcp", "0"]
        self._started_ns = time.perf_counter_ns()
        try:
            self._proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise HILError(f"{label}: cannot start the step server: {exc}") from exc
        self._buffer = b""
        if xcp_a2l is not None:
            self._open_xcp(Path(xcp_a2l))

    def _open_xcp(self, a2l: Path) -> None:
        """Read the port the server says on stderr, connect XCP's master."""
        from ..xcp import TRANSPORT, XcpMaster, parameter_map

        assert self._proc.stderr is not None
        ready, _, _ = select.select([self._proc.stderr], [], [], self.timeout_s)
        said = self._proc.stderr.readline().decode().split() if ready else []
        if said[:1] != ["xcp"] or len(said) < 2:
            self.close()
            raise HILError(f"{self.label}: the step server did not listen for XCP")
        self._xcp = XcpMaster("127.0.0.1", int(said[1]), timeout_s=self.timeout_s)
        self._xcp.connect()
        self._xcp_map = parameter_map(a2l.read_text())
        self.transport = TRANSPORT

    def _address(self, name: str) -> tuple[int, int]:
        entry = self._xcp_map.get(name)
        if entry is None or entry[2] != "characteristic":
            raise HILError(f"{self.label}: no parameter {name!r} in the build's A2L")
        return entry[0], entry[1]

    def _send(self, line: str) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write((line + "\n").encode("ascii"))
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise HILError(
                f"{self.label}: step server closed its input ({exc})"
            ) from exc

    def _readline(self) -> str:
        assert self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + self.timeout_s
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HILError(f"{self.label}: no reply within {self.timeout_s} s")
            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                err = self._proc.stderr.read().decode() if self._proc.stderr else ""
                raise HILError(
                    f"{self.label}: step server exited ({self._proc.poll()}); "
                    f"stderr: {err.strip() or '(empty)'}"
                )
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        return line.decode("ascii").strip()

    def _ask(self, line: str) -> list[str]:
        self._send(line)
        reply = self._readline().split()
        if not reply or reply[0] != "ok":
            raise HILError(
                f"{self.label}: {line.split()[0]!r} refused: {' '.join(reply)}"
            )
        return reply[1:]

    def step(self, inputs: Sequence[float]) -> tuple[np.ndarray, int]:
        """One controller cycle: the outputs and the measured time (ns)."""
        words = self._ask("step " + " ".join(repr(float(v)) for v in inputs))
        return np.asarray([float(w) for w in words[:-1]]), int(words[-1])

    def ping(self) -> int:
        """Wait for the server's answer to ``ping`` and return the time from
        this connection's start to it, in nanoseconds: how long the server
        took to start answering (a freshly linked binary's first start,
        checked by the system, or a container's start).

        A server built before ``ping`` answers ``err unknown command``, which
        is an answer too.
        """
        self._send("ping")
        reply = self._readline().split()
        if reply[:1] not in (["ok"], ["err"]):
            raise HILError(f"{self.label}: 'ping' answered {' '.join(reply)!r}")
        return time.perf_counter_ns() - self._started_ns

    def set_parameter(self, name: str, value: Sequence[float]) -> None:
        if self._xcp is not None:
            address, count = self._address(name)
            if len(value) != count:
                raise HILError(f"{self.label}: {name} takes {count} values")
            self._xcp.write_doubles(address, [float(v) for v in value])
            return
        self._ask(f"set {name} " + " ".join(repr(float(v)) for v in value))

    def get_parameter(self, name: str) -> tuple[float, ...]:
        if self._xcp is not None:
            address, count = self._address(name)
            return tuple(self._xcp.read_doubles(address, count))
        return tuple(float(w) for w in self._ask(f"get {name}"))

    def close(self) -> None:
        """Ask the server to quit (recording its peak memory), then reap it."""
        if self._xcp is not None:
            try:
                self._xcp.disconnect()
            except Exception:  # noqa: BLE001 - the session is ending either way
                pass
            self._xcp.close()
            self._xcp = None
        if self._proc.poll() is None:
            try:
                self._send("quit")
                reply = self._readline().split()
                if reply[:1] == ["bye"] and len(reply) > 1:
                    self.peak_rss_kib = int(reply[1])
            except HILError:
                pass
            try:
                self._proc.wait(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()

    def __enter__(self) -> StepConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@dataclass(frozen=True)
class Fault:
    """A change to one named signal over ``[start_s, end_s)``.

    ``kind``: ``"set"`` replaces the value with ``value``; ``"offset"`` adds
    it; ``"scale"`` multiplies by it; ``"stuck"`` holds the value the signal
    had at the first step of the window.
    """

    signal: str
    start_s: float
    kind: FaultKind = "set"
    value: float = 0.0
    end_s: float | None = None

    def active(self, t: float) -> bool:
        return t >= self.start_s and (self.end_s is None or t < self.end_s)


@dataclass(frozen=True)
class ParameterChange:
    """A parameter set on the running controller, as applied."""

    step: int
    name: str
    value: tuple[float, ...]
    previous: tuple[float, ...]
    transport: str = "the step server's stdio"
    """How the change reached the server: its stdio channel's ``set``, or
    an XCP download by address (:data:`jaxility.xcp.TRANSPORT`)."""


@dataclass(frozen=True)
class CosimRecord:
    """What :func:`run_with_plant` measured."""

    runner_label: str
    n_steps: int
    dt: float
    time: np.ndarray
    signals: dict[str, np.ndarray]
    """Every named signal, ``(n_steps, size)``, as the receiver saw it (after
    faults)."""
    faults: tuple[Fault, ...]
    fault_steps: dict[int, tuple[int, ...]]
    """Fault index -> the steps it was active on."""
    parameter_changes: tuple[ParameterChange, ...]
    bench: BenchRecord
    artifact_hash_hex: str | None
    """BLAKE3 of the controller binary, the same before and after the run."""
    realtime: RealTimeRecord | None = None
    where: str | None = None
    """Where the controller ran, in words, when its runner says (a
    :class:`~jaxility.hil.ContainerRunner`: its image's container on the
    build host, not the target)."""
    """Against a :class:`~jaxility.hil.RealTimePlant`: each tick's lateness, its
    step's time, the command it applied, the overruns and missed deadlines."""


def _resolve(factory: Any) -> Callable[..., Any]:
    if isinstance(factory, str):
        module, _, attr = factory.partition(":")
        if not attr:
            raise HILError(f"plant factory {factory!r} is not 'module:function'")
        return getattr(importlib.import_module(module), attr)  # type: ignore[no-any-return]
    if callable(factory):
        return factory  # type: ignore[no-any-return]
    raise HILError(f"plant factory {factory!r} is not callable")


def _flat(values: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        k: np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()
        for k, v in values.items()
    }


def _plant_main(conn: Any, factory: Any, args: tuple[Any, ...]) -> None:
    """The plant process: build the plant, then answer reset / step / close."""
    try:
        plant = _resolve(factory)(*args)
        conn.send(("ok", _flat(plant.reset())))
    except Exception as exc:  # noqa: BLE001 - reported to the parent
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
        return
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message[0] == "close":
            return
        try:
            conn.send(("ok", _flat(plant.step(message[1], message[2]))))
        except Exception as exc:  # noqa: BLE001 - reported to the parent
            conn.send(("error", f"{type(exc).__name__}: {exc}"))


class PlantProcess:
    """A plant running in its own process, reached over a pipe.

    ``factory`` (a ``"module:function"`` string, or a picklable top-level
    function) is called in the new process with ``args`` and returns a plant:
    an object with ``reset() -> {name: value}`` (the outputs at the start) and
    ``step(inputs: {name: value}, dt) -> {name: value}`` (the outputs after
    holding ``inputs`` for ``dt``). The process is started with ``spawn`` so it
    shares nothing with the caller but the pipe.
    """

    def __init__(self, factory: Any, *args: Any, timeout_s: float = 120.0) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(
            target=_plant_main, args=(child, factory, args), daemon=True
        )
        self.timeout_s = timeout_s
        self._proc.start()
        child.close()
        self.pid = self._proc.pid
        self.initial_outputs = self._receive("start")

    def _receive(self, what: str) -> dict[str, np.ndarray]:
        if not self._conn.poll(self.timeout_s):
            raise HILError(
                f"plant process: no reply to {what} within {self.timeout_s} s"
            )
        try:
            status, payload = self._conn.recv()
        except EOFError as exc:
            raise HILError(f"plant process exited during {what}") from exc
        if status != "ok":
            raise HILError(f"plant process failed during {what}: {payload}")
        return dict(payload)

    def step(
        self, inputs: Mapping[str, np.ndarray], dt: float
    ) -> dict[str, np.ndarray]:
        self._conn.send(("step", dict(inputs), float(dt)))
        return self._receive("step")

    def close(self) -> None:
        if self._proc.is_alive():
            try:
                self._conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
            self._proc.join(timeout=10)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join()

    def __enter__(self) -> PlantProcess:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class JaxonomyPlant:
    """A jaxonomy diagram as a plant: inputs held for each period, simulated.

    ``diagram``'s exported input ports, in order, are ``input_names``; its
    exported output ports are ``output_names``. Each :meth:`step` holds the
    inputs (``InputPort.fixed``) and runs ``jaxonomy.simulate`` over one
    period from the context the last step ended in, with the engine's
    per-run INFO log held at WARNING meanwhile.
    """

    def __init__(
        self,
        diagram: Any,
        *,
        input_names: Sequence[str],
        output_names: Sequence[str],
        input_shapes: Sequence[tuple[int, ...]] | None = None,
        options: Any = None,
    ) -> None:
        import jax.numpy as jnp

        if len(input_names) != len(diagram.input_ports):
            raise HILError(
                f"{len(input_names)} input names for {len(diagram.input_ports)} "
                "exported input ports"
            )
        if len(output_names) != len(diagram.output_ports):
            raise HILError(
                f"{len(output_names)} output names for {len(diagram.output_ports)} "
                "exported output ports"
            )
        self.diagram = diagram
        self.input_names = tuple(input_names)
        self.output_names = tuple(output_names)
        self.input_shapes = tuple(input_shapes or [()] * len(input_names))
        self.options = options
        zeros = [jnp.zeros(s) for s in self.input_shapes]
        with _held(diagram, zeros):
            self.context = diagram.create_context()
        self.time = 0.0

    def _outputs(self, values: Sequence[Any]) -> dict[str, np.ndarray]:
        with _held(self.diagram, values):
            return {
                name: np.asarray(port.eval(self.context))
                for name, port in zip(self.output_names, self.diagram.output_ports)
            }

    def reset(self) -> dict[str, np.ndarray]:
        import jax.numpy as jnp

        return self._outputs([jnp.zeros(s) for s in self.input_shapes])

    def step(self, inputs: Mapping[str, Any], dt: float) -> dict[str, np.ndarray]:
        import jax.numpy as jnp
        import jaxonomy

        values = [
            jnp.asarray(inputs[n], dtype=jnp.float64).reshape(s)
            for n, s in zip(self.input_names, self.input_shapes)
        ]
        engine_log = logging.getLogger("jaxonomy")
        level = engine_log.level
        engine_log.setLevel(max(level, logging.WARNING))  # one INFO line per period
        try:
            with _held(self.diagram, values):
                kwargs = {"options": self.options} if self.options is not None else {}
                result = jaxonomy.simulate(
                    self.diagram, self.context, (self.time, self.time + dt), **kwargs
                )
        finally:
            engine_log.setLevel(level)
        self.context = result.context
        self.time += dt
        return self._outputs(values)


class _held:
    """Hold a diagram's exported inputs at ``values`` (a context manager)."""

    def __init__(self, diagram: Any, values: Sequence[Any]) -> None:
        from contextlib import ExitStack

        self._stack = ExitStack()
        self._ports = list(zip(diagram.input_ports, values))

    def __enter__(self) -> None:
        for port, value in self._ports:
            self._stack.enter_context(port.fixed(value))

    def __exit__(self, *exc: object) -> None:
        self._stack.close()


def _apply_faults(
    values: dict[str, np.ndarray],
    t: float,
    step: int,
    faults: Sequence[Fault],
    stuck: dict[int, np.ndarray],
    hits: dict[int, list[int]],
) -> dict[str, np.ndarray]:
    out = dict(values)
    for i, fault in enumerate(faults):
        if fault.signal not in out or not fault.active(t):
            continue
        hits[i].append(step)
        v = out[fault.signal]
        if fault.kind == "set":
            out[fault.signal] = np.full_like(v, fault.value)
        elif fault.kind == "offset":
            out[fault.signal] = v + fault.value
        elif fault.kind == "scale":
            out[fault.signal] = v * fault.value
        else:  # stuck
            stuck.setdefault(i, v.copy())
            out[fault.signal] = stuck[i]
    return out


def _digest(path: Path | None) -> str | None:
    return blake3.blake3(Path(path).read_bytes()).hexdigest() if path else None


def run_with_plant(
    runner: Any,
    plant: PlantProcess | RealTimePlant,
    *,
    n_steps: int,
    dt: float,
    inputs: Sequence[str],
    outputs: Sequence[str],
    sources: Mapping[str, Callable[[float], Any]] | None = None,
    faults: Sequence[Fault] = (),
    artifact: Path | None = None,
    label: str = "controller",
    output_sizes: Sequence[int] | None = None,
) -> CosimRecord:
    """Step a controller against a plant process for ``n_steps`` periods ``dt``.

    Args
    ----
    runner
        A :class:`LocalRunner` (software in the loop) or :class:`SshRunner`
        (hardware in the loop) over a step server; its scheduled
        :meth:`~LocalRunner.set_parameter` changes are applied at their steps.
    plant
        The :class:`PlantProcess`, stepped in lock-step; or a
        :class:`~jaxility.hil.RealTimePlant`, paced by the wall clock at
        ``dt`` (its period) while the controller answers each tick, the
        record's ``realtime`` saying how each tick went.
    inputs, outputs
        The controller's input and output signal names, in the step server's
        order (``TunableBuild.input_names`` / ``output_names``).
    sources
        Signals from neither side, ``name -> f(t)`` (a set point).
    faults
        Changes to named signals at stated times.
    artifact
        The controller binary; its BLAKE3 is checked before and after.
    label
        The ``robot`` name the bench record carries.
    output_sizes
        Each output's length (``TunableBuild.output_sizes``); default 1 each.

    Raises
    ------
    HILError
        A signal is named by no one, a fault names an unknown signal, a
        parameter change is scheduled past the last step, either process
        fails, or the artifact changed during the run.
    """
    sources = dict(sources or {})
    known = set(plant.initial_outputs) | set(sources) | set(outputs)
    missing = [n for n in inputs if n not in set(plant.initial_outputs) | set(sources)]
    if missing:
        raise HILError(
            f"controller inputs {missing} come from no plant output or source"
        )
    unknown = [f.signal for f in faults if f.signal not in known]
    if unknown:
        raise HILError(f"faults name signals that do not exist: {unknown}")
    sizes = list(output_sizes or [1] * len(outputs))
    if len(sizes) != len(outputs):
        raise HILError(f"{len(sizes)} output sizes for {len(outputs)} outputs")
    pending = sorted(getattr(runner, "parameter_changes", []), key=lambda c: c[0])
    late = [c for c in pending if c[0] >= n_steps]
    if late:
        raise HILError(
            f"parameter changes scheduled at or after step {n_steps} would never "
            f"apply in a {n_steps}-step run: {late}"
        )
    from .realtime import RealTimePlant

    paced = plant if isinstance(plant, RealTimePlant) else None
    # Any other plant (a PlantProcess, or an object with the same step) is
    # stepped in lock-step.
    stepped: Any = None if paced is not None else plant
    if paced is not None and abs(paced.period_s - dt) > 1e-12 * max(dt, 1.0):
        raise HILError(
            f"the real-time plant's period is {paced.period_s} s; "
            f"the run's dt is {dt} s"
        )
    before = _digest(artifact)

    round_trip: list[int] = []
    recorded: dict[str, list[np.ndarray]] = {}
    hits: dict[int, list[int]] = {i: [] for i in range(len(faults))}
    stuck: dict[int, np.ndarray] = {}
    applied: list[ParameterChange] = []
    step_ns: list[float] = []
    plant_out = dict(plant.initial_outputs)
    from contextlib import AbstractContextManager, nullcontext

    from .realtime import priority_raised

    raised: AbstractContextManager[Any] = nullcontext()
    if paced is not None:
        raised = priority_raised()
    ready_ns: int | None = None
    with raised, runner.open() as conn:
        if paced is not None:
            # The clock starts once the server answers: its start (a freshly
            # linked binary's first, a container's) takes milliseconds to
            # seconds, and none of it is the loop's.
            ready_ns = conn.ping()
            paced.start(n_steps)
        for k in range(n_steps):
            if paced is not None:
                _, plant_out = paced.receive()
                received = time.perf_counter_ns()
            t = k * dt
            for change in [c for c in pending if c[0] == k]:
                previous = conn.get_parameter(change[1])
                conn.set_parameter(change[1], change[2])
                applied.append(
                    ParameterChange(
                        k,
                        change[1],
                        change[2],
                        previous,
                        getattr(conn, "transport", "the step server's stdio"),
                    )
                )
            seen = dict(plant_out)
            for name, source in sources.items():
                seen[name] = np.atleast_1d(np.asarray(source(t), dtype=np.float64))
            seen = _apply_faults(seen, t, k, faults, stuck, hits)
            u = np.concatenate([seen[n] for n in inputs]) if inputs else np.zeros(0)
            y, ns = conn.step(u)
            step_ns.append(float(ns))
            if len(y) != sum(sizes):
                raise HILError(
                    f"{runner.label}: the controller gave {len(y)} values for "
                    f"outputs {list(outputs)} of sizes {sizes}"
                )
            split = np.split(y, np.cumsum(sizes)[:-1]) if outputs else []
            sent = _apply_faults(dict(zip(outputs, split)), t, k, faults, stuck, hits)
            for name, value in {**seen, **sent}.items():
                recorded.setdefault(name, []).append(
                    np.asarray(value, dtype=np.float64)
                )
            if paced is not None:
                paced.send(k, sent)
                round_trip.append(time.perf_counter_ns() - received)
            else:
                plant_out = stepped.step(sent, dt)
    realtime = (
        paced.finish(round_trip, server_ready_ns=ready_ns)
        if paced is not None
        else None
    )
    # The server reports its peak memory when it quits.
    conn_rss = conn.peak_rss_kib
    after = _digest(artifact)
    if before != after:
        raise HILError(
            f"the controller binary changed during the run ({before} -> {after})"
        )
    from ..bench.record import BenchRecord

    bench = BenchRecord.from_solve_times(
        step_ns,
        robot=label,
        target_family="sil" if runner.label.startswith("local:") else "hil",
        target_name=runner.label.split(":", 1)[0],
        runner_label=runner.label,
        n_warmup=0,
        max_rss_kib=conn_rss or 0,
        source_manifest_hash=None,
        keep_steps=True,
    )
    return CosimRecord(
        runner_label=runner.label,
        where=_where(runner),
        n_steps=n_steps,
        dt=dt,
        time=np.arange(n_steps) * dt,
        signals={k: np.stack(v) for k, v in recorded.items()},
        faults=tuple(faults),
        fault_steps={i: tuple(v) for i, v in hits.items()},
        parameter_changes=tuple(applied),
        bench=bench,
        artifact_hash_hex=after,
        realtime=realtime,
    )


__all__ = [
    "CosimRecord",
    "Fault",
    "JaxonomyPlant",
    "ParameterChange",
    "PlantProcess",
    "StepConnection",
    "run_with_plant",
]
