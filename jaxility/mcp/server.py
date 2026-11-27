# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""FastMCP server exposing Jaxility as agent-callable tools.

Tools: ``ping`` (a health check); ``build``, ``verify``, ``bench``, ``hil``,
``targets``, ``coverage`` and ``build_urdf``, each the command line of the
same name (``jaxility build-urdf`` for the last), its flags its parameters;
and ``build_function`` and ``export_fmu``, the Python API calls of the same
name, which have no command line. Every tool but ``ping`` runs in a process
of its own (so nothing a compiler or a solver prints reaches the server's
stdio, which carries the protocol), with the server's interpreter and
environment: a command line as ``jaxility <command>``, an API call in
``python -m jaxility.mcp.worker`` (:mod:`jaxility.mcp.worker`), whose
function is named by an importable reference (``"package.module:attr"``).
Each answers with what the process answered:

``{"ok": exit == 0, "exit_code": ..., "result": <its last JSON object>,
"notes": <its earlier JSON objects>, "reason": <why, when refused>}``

so a refusal is the command line's, with its exit code (2 bad arguments, 10
coverage, 20 toolchain, 30 equivalence, 40 manifest, 50 target, 60 HIL, 70
benchmark), not a protocol error. The tools added after the first five also
answer ``"stdout"`` (what it printed outside its JSON, its tail:
``coverage``'s Markdown matrix) and ``"stderr"`` (its tail).

While a tool runs, its stages are reported to the client through the
request's context: a progress notification (and an ``info`` log message)
when it starts, for each line it writes to stderr, for each program it starts
(a compiler, ``make``, ``docker``, ``ssh``) and when it ends, and a progress
notification every :data:`HEARTBEAT_S` seconds of silence. A process still
running after :data:`TIMEOUT_S` is killed, and the answer says so.

A call may set, for itself alone, the environment a command line reads for
what it builds against: ``toolchain_image`` (``JAXILITY_TOOLCHAIN_IMAGE``),
``deps_cache`` (``JAXILITY_DEPS_CACHE``), ``ssh_host``
(``JAXILITY_HIL_SSH_HOST``) and ``remote_acados`` (``JAXILITY_HIL_ACADOS``),
on the tools whose command reads it (:data:`PER_CALL_ENVIRONMENT`). Each is
set in that call's process only, never in the server's; a call that leaves
it out has the server's. No other variable can be set.

Launch with ``jaxility mcp serve`` (stdio transport). ``fastmcp`` is an
optional dependency (the ``[mcp]`` extra); importing this module requires it.
The ``jaxility.mcp`` package ``__init__`` does not import this module, so the
rest of the package imports without ``fastmcp`` installed.
"""

from __future__ import annotations

import asyncio
import codecs
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastmcp import Context, FastMCP

from .worker import STAGE

SERVER_NAME = "jaxility"
TIMEOUT_S = 3600.0
"""How long a tool's process may run (a Cortex-A build from source takes
minutes)."""
HEARTBEAT_S = 15.0
"""After this many seconds with no stage to report, a running tool reports
that it is still running (and for how long)."""
STDERR_TAIL = 2000
"""The most of a process's stderr an answer carries (its end)."""
STDOUT_TAIL = 2_000_000
"""The most of a process's text outside its JSON an answer carries (its end):
room for ``jaxility coverage``'s whole matrix."""

PER_CALL_ENVIRONMENT: Mapping[str, str] = {
    "toolchain_image": "JAXILITY_TOOLCHAIN_IMAGE",
    "deps_cache": "JAXILITY_DEPS_CACHE",
    "ssh_host": "JAXILITY_HIL_SSH_HOST",
    "remote_acados": "JAXILITY_HIL_ACADOS",
}
"""Each parameter a call may set its process's environment with, and the
variable it sets. These, and nothing else."""

_DRAIN_S = 10.0
"""How long the output of a process that has exited is still read (a program
it left running may hold its pipes open)."""


def ping() -> str:
    """Health check: confirm the Jaxility MCP server is reachable.

    Returns
    -------
    str
        Always ``"pong"``.

    Examples
    --------
    >>> ping()
    'pong'
    """
    return "pong"


def _scan(text: str) -> tuple[list[Any], str]:
    """Every JSON object the process printed, one to a line or indented over
    several (``jaxility bench`` writes its record so), and the text outside
    them."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    outside: list[str] = []
    at = 0
    kept = 0
    while at < len(text):
        brace = text.find("{", at)
        if brace < 0:
            break
        line_start = text.rfind("\n", 0, brace) + 1
        if text[line_start:brace].strip():
            at = brace + 1  # a brace inside a line of text, not an object's start
            continue
        try:
            obj, end = decoder.raw_decode(text, brace)
        except ValueError:
            at = brace + 1
            continue
        found.append(obj)
        outside.append(text[kept:brace])
        at = kept = end
    outside.append(text[kept:])
    return found, "".join(outside)


def _objects(text: str) -> list[Any]:
    """Every JSON object the process printed (see :func:`_scan`)."""
    return _scan(text)[0]


class _Progress:
    """The stages of one call, reported through its request context."""

    def __init__(self, ctx: Context | None, label: str) -> None:
        self.ctx = ctx
        self.label = label
        self.count = 0
        self.started = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

    async def say(self, message: str, *, log: bool = True) -> None:
        if self.ctx is None or not message:
            return
        self.count += 1
        try:
            await self.ctx.report_progress(self.count, None, message)
            if log:
                await self.ctx.info(message)
        except Exception:  # a client that stopped listening never fails a call
            pass


@dataclass(frozen=True)
class _Ran:
    """A finished (or killed) process: its exit code (``None`` when killed at
    :data:`TIMEOUT_S`), its stdout, and its stderr without stage lines."""

    code: int | None
    stdout: str
    stderr: str


def _text(data: bytes | bytearray) -> str:
    return data.decode("utf-8", errors="replace").replace("\r\n", "\n")


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Kill the process and every program it started (its process group)."""
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - jaxility runs on POSIX hosts
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass


async def _lines(
    stream: asyncio.StreamReader | None,
    each: Callable[[str], None],
    data: bytearray,
) -> None:
    """Read ``stream`` to its end into ``data``; call ``each`` on every line
    as it comes."""
    if stream is None:
        return
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    while chunk := await stream.read(1 << 16):
        data += chunk
        *done, pending = (pending + decoder.decode(chunk)).split("\n")
        for line in done:
            each(line)
    pending += decoder.decode(b"", final=True)
    if pending:
        each(pending)


async def _spawn(
    cmd: list[str],
    *,
    label: str,
    env: dict[str, str],
    stdin: bytes | None,
    progress: _Progress,
) -> _Ran:
    """Run ``cmd``, reporting its stages as it runs; kill it at the limit."""
    queue: asyncio.Queue[str] = asyncio.Queue()
    stderr_kept: list[str] = []

    def on_stderr(line: str) -> None:
        line = line.rstrip("\r")
        if line.startswith(STAGE):
            queue.put_nowait(line[len(STAGE) :].strip())
            return
        stderr_kept.append(line)
        queue.put_nowait(line.strip())

    async def feed(proc: asyncio.subprocess.Process) -> None:
        if proc.stdin is None or stdin is None:
            return
        try:
            proc.stdin.write(stdin)
            await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass  # it exited before reading its request; its answer says why

    await progress.say(f"{label}: started")
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
        start_new_session=os.name == "posix",
    )
    stdout = bytearray()  # what was read, even of a process killed mid-line
    out = asyncio.ensure_future(_lines(proc.stdout, lambda _line: None, stdout))
    err = asyncio.ensure_future(_lines(proc.stderr, on_stderr, bytearray()))
    fed = asyncio.ensure_future(feed(proc))

    async def finish() -> None:
        await proc.wait()
        await asyncio.wait({out, err}, timeout=_DRAIN_S)

    finished = asyncio.ensure_future(finish())
    deadline = time.monotonic() + TIMEOUT_S
    timed_out = False
    try:
        while not finished.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait(
                {getter, finished},
                timeout=min(HEARTBEAT_S, remaining),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if getter in done:
                await progress.say(getter.result())
                continue
            getter.cancel()
            if not done:
                await progress.say(
                    f"{label}: running, {progress.elapsed:.0f} s", log=False
                )
    finally:
        if proc.returncode is None:
            _kill(proc)
            await proc.wait()
        await asyncio.wait({out, err}, timeout=_DRAIN_S)
        for task in (out, err, fed, finished):
            if not task.done():
                task.cancel()
    while not queue.empty():
        await progress.say(queue.get_nowait())
    code = None if timed_out else proc.returncode
    ending = "killed at the time limit" if code is None else f"exit {code}"
    await progress.say(f"{label}: {ending} after {progress.elapsed:.1f} s")
    return _Ran(code=code, stdout=_text(stdout), stderr="\n".join(stderr_kept))


def _environment(per_call: Mapping[str, str | None]) -> dict[str, str]:
    """The server's environment, with jaxility importable and each per-call
    variable a call set (:data:`PER_CALL_ENVIRONMENT`): a copy."""
    import jaxility

    env = dict(os.environ)
    here = str(Path(jaxility.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [here, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    for name, value in per_call.items():
        if value is not None:
            env[PER_CALL_ENVIRONMENT[name]] = value
    return env


def _answer(label: str, ran: _Ran, *, tails: bool) -> dict[str, Any]:
    """The tool's answer (see the module) from its finished process."""
    said, outside = _scan(ran.stdout)
    if ran.code is None:
        answer: dict[str, Any] = {
            "ok": False,
            "exit_code": 1,
            "result": None,
            "notes": [],
            "reason": f"{label} did not finish within {TIMEOUT_S:g} s",
        }
    else:
        result = said[-1] if said else None
        answer = {
            "ok": ran.code == 0,
            "exit_code": ran.code,
            "result": result,
            "notes": said[:-1],
        }
        if ran.code != 0:
            reason = result.get("reason") if isinstance(result, dict) else None
            answer["reason"] = (
                reason or ran.stderr.strip()[-STDERR_TAIL:] or "no reason given"
            )
    if tails:
        answer["stdout"] = outside.strip()[-STDOUT_TAIL:]
        answer["stderr"] = ran.stderr.strip()[-STDERR_TAIL:]
    return answer


async def _run(
    argv: list[str],
    ctx: Context | None = None,
    *,
    tails: bool = False,
    **per_call: str | None,
) -> dict[str, Any]:
    """``jaxility <argv>`` in a process of its own; its answer (see the
    module). ``tails`` adds its stdout and stderr to the answer."""
    label = f"jaxility {argv[0]}"
    ran = await _spawn(
        [sys.executable, "-m", "jaxility.mcp.worker", "cli", *argv],
        label=label,
        env=_environment(per_call),
        stdin=None,
        progress=_Progress(ctx, label),
    )
    return _answer(label, ran, tails=tails)


async def _work(
    call: str,
    reference: str,
    factory: bool,
    args: Mapping[str, Any],
    ctx: Context | None,
    **per_call: str | None,
) -> dict[str, Any]:
    """The API ``call`` in the worker process; its answer (see the module).
    Only the arguments given (not ``None``) are passed: the rest are the
    API's defaults."""
    request = {
        "call": call,
        "reference": reference,
        "factory": factory,
        "args": {k: v for k, v in args.items() if v is not None},
    }
    ran = await _spawn(
        [sys.executable, "-m", "jaxility.mcp.worker", "api"],
        label=call,
        env=_environment(per_call),
        stdin=json.dumps(request).encode(),
        progress=_Progress(ctx, call),
    )
    return _answer(call, ran, tails=True)


async def build(
    robot: str,
    target: str = "host",
    template: str | None = None,
    work_dir: str | None = None,
    project: str | None = None,
    toolchain_image: str | None = None,
    deps_cache: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Build a zoo robot's controller for a target (``jaxility build``).

    Args
    ----
    robot : str
        The zoo entry (``cartpole``, ``crazyflie``, ...).
    target : str
        ``host``, ``pi5``, ... (``jaxility targets`` lists them).
    template : str | None
        The controller template; default the entry's own.
    work_dir : str | None
        Where the build, its ``manifest.json`` and ``validation.json`` go.
    project : str | None
        Also write a self-contained C project there.
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE``: the local image a
        Cortex-A target's compiler runs in when it is not on ``PATH`` (``""``
        for none). Default the server's.
    deps_cache : str | None
        For this call, ``JAXILITY_DEPS_CACHE``: where a cross build's
        dependency installs are cached, or ``off``. Default the server's.

    Returns
    -------
    dict
        The command line's answer: ``ok``, ``exit_code``, ``result`` (its
        JSON: the manifest's and the library's paths, the hashes, the
        validation), ``reason`` when refused.
    """
    argv = ["build", robot, "--target", target]
    if template:
        argv += ["--template", template]
    if work_dir:
        argv += ["--work-dir", work_dir]
    if project:
        argv += ["--project", project]
    return await _run(argv, ctx, toolchain_image=toolchain_image, deps_cache=deps_cache)


async def verify(
    manifest: str,
    artifact: str | None = None,
    expected_hash: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Verify a manifest (``jaxility verify``).

    Args
    ----
    manifest : str
        The ``manifest.json``.
    artifact : str | None
        The artifact: its BLAKE3 is checked against the manifest's.
    expected_hash : str | None
        A content hash claimed elsewhere, checked against the manifest's.

    Returns
    -------
    dict
        The command line's answer; ``result`` is its report.
    """
    argv = ["verify", manifest]
    if artifact:
        argv += ["--artifact", artifact]
    if expected_hash:
        argv += ["--expected-hash", expected_hash]
    return await _run(argv, ctx)


async def bench(
    robot: str,
    target: str = "host",
    cycles: int = 1000,
    warmup: int = 100,
    seed: int = 0,
    toolchain_image: str | None = None,
    ssh_host: str | None = None,
    remote_acados: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Time a controller's step (``jaxility bench``).

    Args
    ----
    robot : str
        ``cartpole``, or a build's directory (with its ``bundle.json``).
    target : str
        ``host``, or ``pi5`` (its board, or its toolchain image's container).
    cycles, warmup, seed : int
        As the command line takes them.
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE``: the Pi 5's compiler
        image, run off the board (``""`` for none). Default the server's.
    ssh_host : str | None
        For this call, ``JAXILITY_HIL_SSH_HOST``: the tethered Pi 5
        (``user@host``; ``""`` for none). Default the server's.
    remote_acados : str | None
        For this call, ``JAXILITY_HIL_ACADOS``: acados on the board (default
        the server's, else ``$HOME/acados`` there).

    Returns
    -------
    dict
        The command line's answer; ``result`` is the benchmark record.
    """
    return await _run(
        [
            "bench",
            robot,
            "--target",
            target,
            "--cycles",
            str(int(cycles)),
            "--warmup",
            str(int(warmup)),
            "--seed",
            str(int(seed)),
        ],
        ctx,
        toolchain_image=toolchain_image,
        ssh_host=ssh_host,
        remote_acados=remote_acados,
    )


async def hil(
    robot: str,
    target: str = "host",
    steps: int = 40,
    seed: int = 0,
    toolchain_image: str | None = None,
    deps_cache: str | None = None,
    ssh_host: str | None = None,
    remote_acados: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Run a controller's HIL parity (``jaxility hil``).

    Args
    ----
    robot : str
        ``cartpole``, or a build's directory (with its ``bundle.json``).
    target : str
        ``host``, or ``pi5`` (``JAXILITY_HIL_SSH_HOST`` for the board, or
        ``JAXILITY_TOOLCHAIN_IMAGE`` for its image's container).
    steps, seed : int
        As the command line takes them.
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE`` (``""`` for none).
        Default the server's.
    deps_cache : str | None
        For this call, ``JAXILITY_DEPS_CACHE`` (the image run's cross-built
        dependencies), or ``off``. Default the server's.
    ssh_host : str | None
        For this call, ``JAXILITY_HIL_SSH_HOST`` (``""`` for none). Default
        the server's.
    remote_acados : str | None
        For this call, ``JAXILITY_HIL_ACADOS``: acados on the board.

    Returns
    -------
    dict
        The command line's answer; ``result`` is the HIL report, with
        ``where`` it ran.
    """
    return await _run(
        [
            "hil",
            robot,
            "--target",
            target,
            "--steps",
            str(int(steps)),
            "--seed",
            str(int(seed)),
        ],
        ctx,
        toolchain_image=toolchain_image,
        deps_cache=deps_cache,
        ssh_host=ssh_host,
        remote_acados=remote_acados,
    )


async def targets(
    detail: bool = False,
    toolchain_image: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """List every target profile, its toolchain and status (``jaxility
    targets``).

    Args
    ----
    detail : bool
        Add each full profile, its hash, and whether its pinned toolchain is
        installed on this host (``--detail``).
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE``: the image a compiler not
        on ``PATH`` is looked for in (``""`` for none). Default the server's.

    Returns
    -------
    dict
        The command line's answer; ``result`` is ``{"host", "targets"}``.
    """
    argv = ["targets", *(["--detail"] if detail else [])]
    return await _run(argv, ctx, tails=True, toolchain_image=toolchain_image)


async def coverage(
    target: str | None = None, ctx: Context | None = None
) -> dict[str, Any]:
    """The JAX-op coverage matrix as Markdown (``jaxility coverage``).

    Args
    ----
    target : str | None
        Restrict the table to this target (``pi5``) or family
        (``cortex-a76``, ``mock-cortex-a``). Default every family: about a
        megabyte.

    Returns
    -------
    dict
        The command line's answer: ``result`` is ``None`` (it prints no JSON)
        and ``stdout`` the Markdown.
    """
    argv = ["coverage", *(["--target", target] if target else [])]
    return await _run(argv, ctx, tails=True)


async def build_urdf(
    source: str,
    format: Literal["urdf", "mjcf"] | None = None,
    backend: Literal["auto", "pinocchio-casadi", "jaxility-aba"] = "auto",
    target: str = "host",
    horizon: int = 20,
    time_horizon: float = 1.0,
    state_cost: float = 1.0,
    input_cost: float = 0.1,
    work_dir: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Build a joint-space regulator from a fixed-base URDF or MJCF
    (``jaxility build-urdf``), host targets only.

    Args
    ----
    source : str
        The description file.
    format : str | None
        ``urdf`` or ``mjcf``; default from the file's extension.
    backend : str
        ``auto``, ``pinocchio-casadi`` or ``jaxility-aba`` (the dynamics).
    target : str
        ``host``, ``host-darwin`` or ``host-linux``.
    horizon, time_horizon : int, float
        The OCP's steps and its horizon in seconds.
    state_cost, input_cost : float
        The regulation's uniform diagonal weights.
    work_dir : str | None
        Where the generated C, the binaries and ``manifest.json`` go.

    Returns
    -------
    dict
        The command line's answer; ``result`` is its report (the hashes, the
        library's path, the Pinocchio version).
    """
    argv = ["build-urdf", source, "--backend", backend, "--target", target]
    if format:
        argv += ["--format", format]
    argv += [
        "--horizon",
        str(int(horizon)),
        "--time-horizon",
        repr(float(time_horizon)),
        "--state-cost",
        repr(float(state_cost)),
        "--input-cost",
        repr(float(input_cost)),
    ]
    if work_dir:
        argv += ["--work-dir", work_dir]
    return await _run(argv, ctx, tails=True)


async def build_function(
    fn: str,
    out_dir: str,
    target: str = "host",
    in_shapes: list[list[int]] | None = None,
    name: str | None = None,
    factory: bool = False,
    source_attestation_handle: str | None = None,
    build_timestamp_utc: int | None = None,
    extra_toolchain_versions: dict[str, str] | None = None,
    static_check: bool = False,
    justifications: dict[str, str] | None = None,
    timeout_s: float = 120.0,
    max_iterations: int | None = None,
    toolchain_image: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Generate, compile and attest a lowered function for a target
    (:func:`jaxility.build_function`), in a worker process.

    Args
    ----
    fn : str
        An importable reference, ``"package.module:attr"``, to a
        ``DiscreteStep``, a ``CasadiFunction`` or a JAX function (then
        ``in_shapes``); with ``factory``, to a callable returning one.
    out_dir : str
        Directory for the C, the artifact, ``manifest.json`` and
        ``bundle.json``.
    target : str
        ``host``, a Cortex-A target (``pi5``: a shared object) or a
        bare-metal one (``cortex-m4``: an object file).
    in_shapes : list[list[int]] | None
        For a JAX function: each input's shape.
    name : str | None
        The C function's name.
    factory : bool
        Call ``fn`` with no arguments and build what it returns.
    source_attestation_handle : str | None
        The chain anchor, hex (32 bytes); default 32 zero bytes.
    build_timestamp_utc : int | None
        The manifest's timestamp (microseconds; outside its content hash).
    extra_toolchain_versions : dict[str, str] | None
        Entries merged into the manifest's ``toolchain_versions``.
    static_check : bool
        Check the generated C before compiling; an unjustified finding fails
        the build.
    justifications : dict[str, str] | None
        Finding or rule key -> justification, for ``static_check``.
    timeout_s : float
        The compiler's timeout.
    max_iterations : int | None
        The bound on a ``while`` loop's iterations, as ``translate`` takes it.
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE``: the image a Cortex-A
        target's compiler runs in when it is not on ``PATH`` (``""`` for
        none). Default the server's.

    Returns
    -------
    dict
        ``ok``, ``exit_code``, ``result`` (the build: ``c_path``,
        ``artifact_path``, ``manifest_path``, ``bundle_path``, the artifact's
        and the manifest's hashes, the shapes, the manifest itself, the
        static check's report), ``reason`` when refused, ``stdout``,
        ``stderr``.
    """
    return await _work(
        "build_function",
        fn,
        factory,
        {
            "out_dir": out_dir,
            "target": target,
            "in_shapes": in_shapes,
            "name": name,
            "source_attestation_handle": source_attestation_handle,
            "build_timestamp_utc": build_timestamp_utc,
            "extra_toolchain_versions": extra_toolchain_versions,
            "static_check": static_check,
            "justifications": justifications,
            "timeout_s": timeout_s,
            "max_iterations": max_iterations,
        },
        ctx,
        toolchain_image=toolchain_image,
    )


async def export_fmu(
    source: str,
    out_dir: str,
    factory: bool = False,
    name: str | None = None,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    period_s: float | None = None,
    sources: bool = False,
    input_shapes: list[list[int]] | None = None,
    build_timestamp_utc: int | None = None,
    timeout_s: float = 120.0,
    step_s: float | None = None,
    method: str = "rk4",
    tolerance: float = 1e-6,
    rel_tolerance: float = 1e-6,
    parity_steps: int = 1000,
    parity_inputs: list[Any] | None = None,
    platforms: list[str] | None = None,
    fmi_version: Literal["2.0", "3.0"] = "2.0",
    toolchain_image: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Write an FMI co-simulation FMU of a step and its manifest
    (:func:`jaxility.fmu.export_fmu`), in a worker process.

    Args
    ----
    source : str
        An importable reference, ``"package.module:attr"``, to a
        ``DiscreteStep`` or a jaxonomy system (then ``input_shapes``); with
        ``factory``, to a callable returning one (or a host
        ``FunctionBuild`` of a step).
    out_dir : str
        An empty (or new) directory: it gets ``<name>.fmu`` and
        ``manifest.json``.
    factory : bool
        Call ``source`` with no arguments and export what it returns.
    name, input_names, output_names, period_s
        The model identifier, the variables' names and the communication step
        (default the step's period).
    sources : bool
        Also ship the C the binary was compiled from.
    input_shapes : list[list[int]] | None
        For a jaxonomy system: each input port's shape.
    build_timestamp_utc : int | None
        The manifest's timestamp (outside its content hash).
    timeout_s : float
        The compiler's timeout.
    step_s, method
        For a continuous plant: the fixed integration step and ``rk4`` or
        ``euler``.
    tolerance, rel_tolerance, parity_steps, parity_inputs
        For a continuous plant: its outputs' bound against the engine's run,
        the steps compared and each input's held value.
    platforms : list[str] | None
        Other platforms to carry a binary for (``aarch64-linux``, in the
        toolchain image when its compiler is not on ``PATH``).
    fmi_version : str
        ``"2.0"`` or ``"3.0"``.
    toolchain_image : str | None
        For this call, ``JAXILITY_TOOLCHAIN_IMAGE`` (``""`` for none).
        Default the server's.

    Returns
    -------
    dict
        ``ok``, ``exit_code``, ``result`` (the FMU: ``path``, ``name``,
        ``guid``, ``members``, ``variables``, ``platforms``, ``binary_hash``,
        ``manifest_path``, the manifest and its hashes, a plant's ``parity``,
        and the step's ``build``), ``reason`` when refused, ``stdout``,
        ``stderr``.
    """
    return await _work(
        "export_fmu",
        source,
        factory,
        {
            "out_dir": out_dir,
            "name": name,
            "input_names": input_names,
            "output_names": output_names,
            "period_s": period_s,
            "sources": sources,
            "input_shapes": input_shapes,
            "build_timestamp_utc": build_timestamp_utc,
            "timeout_s": timeout_s,
            "step_s": step_s,
            "method": method,
            "tolerance": tolerance,
            "rel_tolerance": rel_tolerance,
            "parity_steps": parity_steps,
            "parity_inputs": parity_inputs,
            "platforms": platforms,
            "fmi_version": fmi_version,
        },
        ctx,
        toolchain_image=toolchain_image,
    )


# The tools the server exposes: the command line's, then the API's.
TOOLS: tuple[Callable[..., Any], ...] = (
    ping,
    build,
    verify,
    bench,
    hil,
    targets,
    coverage,
    build_urdf,
    build_function,
    export_fmu,
)


def build_server(name: str = SERVER_NAME) -> FastMCP:
    """Construct the Jaxility FastMCP server with every tool in ``TOOLS``.

    Args
    ----
    name : str
        The server name advertised to MCP clients. Defaults to ``"jaxility"``.

    Returns
    -------
    FastMCP
        A configured server, ready to ``.run()`` or to introspect.
    """
    mcp = FastMCP(name)
    for fn in TOOLS:
        mcp.tool(fn)
    return mcp


def serve() -> None:
    """Run the Jaxility MCP server on stdio (blocking).

    stdio is FastMCP's default transport — the one MCP clients spawn as a
    subprocess. Invoked by ``jaxility mcp serve``.
    """
    build_server().run()
