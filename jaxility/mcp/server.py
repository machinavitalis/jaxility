# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""FastMCP server exposing Jaxility as agent-callable tools.

Tools: ``ping`` (a health check), and ``build``, ``verify``, ``bench`` and
``hil``, each the command line of the same name. A tool runs ``jaxility
<command>`` in a process of its own (so nothing a compiler or a solver prints
reaches the server's stdio, which carries the protocol), with the server's
interpreter and environment, and answers with what the command line answered:

``{"ok": exit == 0, "exit_code": ..., "result": <its last JSON object>,
"notes": <its earlier JSON lines>, "reason": <why, when refused>}``

so a refusal is the command line's, with its exit code (2 bad arguments, 10
coverage, 20 toolchain, 30 equivalence, 40 manifest, 50 target, 60 HIL, 70
benchmark), not a protocol error. Launch with ``jaxility mcp serve`` (stdio
transport).

``fastmcp`` is an optional dependency (the ``[mcp]`` extra); importing this
module requires it. The ``jaxility.mcp`` package ``__init__`` does not import
this module, so the rest of the package imports without ``fastmcp`` installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastmcp import FastMCP

SERVER_NAME = "jaxility"
TIMEOUT_S = 3600.0
"""How long a tool's command line may run (a Cortex-A build from source takes
minutes)."""

_LAUNCH = "import sys; from jaxility.cli import main; sys.exit(main(sys.argv[1:]))"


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


def _objects(text: str) -> list[Any]:
    """Every JSON object the command line printed, one to a line or indented
    over several (``jaxility bench`` writes its record so)."""
    decoder = json.JSONDecoder()
    found: list[Any] = []
    at = 0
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
        at = end
    return found


def _run(argv: list[str]) -> dict[str, Any]:
    """``jaxility <argv>`` in a process of its own; its answer (see the module)."""
    import jaxility

    env = dict(os.environ)
    here = str(Path(jaxility.__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [here, *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])]
    )
    try:
        done = subprocess.run(
            [sys.executable, "-c", _LAUNCH, *argv],
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "exit_code": 1,
            "result": None,
            "notes": [],
            "reason": f"jaxility {argv[0]} did not finish within {TIMEOUT_S:g} s",
        }
    said = _objects(done.stdout)
    result = said[-1] if said else None
    answer: dict[str, Any] = {
        "ok": done.returncode == 0,
        "exit_code": done.returncode,
        "result": result,
        "notes": said[:-1],
    }
    if done.returncode != 0:
        reason = result.get("reason") if isinstance(result, dict) else None
        answer["reason"] = reason or done.stderr.strip()[-2000:] or "no reason given"
    return answer


def build(
    robot: str,
    target: str = "host",
    template: str | None = None,
    work_dir: str | None = None,
    project: str | None = None,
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
    return _run(argv)


def verify(
    manifest: str, artifact: str | None = None, expected_hash: str | None = None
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
    return _run(argv)


def bench(
    robot: str,
    target: str = "host",
    cycles: int = 1000,
    warmup: int = 100,
    seed: int = 0,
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

    Returns
    -------
    dict
        The command line's answer; ``result`` is the benchmark record.
    """
    return _run(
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
        ]
    )


def hil(
    robot: str, target: str = "host", steps: int = 40, seed: int = 0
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

    Returns
    -------
    dict
        The command line's answer; ``result`` is the HIL report, with
        ``where`` it ran.
    """
    return _run(
        [
            "hil",
            robot,
            "--target",
            target,
            "--steps",
            str(int(steps)),
            "--seed",
            str(int(seed)),
        ]
    )


# The tools the server exposes, each the command line of its name.
TOOLS = (ping, build, verify, bench, hil)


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
