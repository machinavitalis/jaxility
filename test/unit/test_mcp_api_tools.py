# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The MCP server's API tools, its progress, and a call's own environment.

``build_function`` and ``export_fmu`` have no command line: each tool imports
the function an importable reference names (``"package.module:attr"``, or a
factory of one) in a worker process (``python -m jaxility.mcp.worker``), runs
the API call there and answers with what it returned (its paths, its manifest
and its hashes) and the command line's exit codes. Here the worker imports
``jax.numpy:tanh`` and this module's factories; what it builds is the API's
own build, byte for byte, and the ``verify`` tool checks it.

Every tool reports its stages to the client as it runs (progress
notifications and log messages: its start, each program it starts, its end,
and a heartbeat while it is silent), and a process past the time limit is
killed with every program it started. A call may set a toolchain image (or a
dependency cache, a board) for itself alone: here a toolchain image that is
not on this machine is named by the call and refused by name, and the
server's own environment is untouched.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import blake3
import jax
import pytest

pytest.importorskip("fastmcp")
from fastmcp import Client  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402

from jaxility import build_function  # noqa: E402
from jaxility.lowering import discrete_step  # noqa: E402
from jaxility.mcp import server  # noqa: E402
from jaxility.mcp.server import build_server  # noqa: E402

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required"),
]

HERE = Path(__file__).resolve().parent
MODULE = Path(__file__).stem
IMAGE = "jaxility-mcp-test-no-such-image"
ENV = "JAXILITY_TOOLCHAIN_IMAGE"


def speed_pi() -> Any:
    """The DC motor's speed PI as a step: a factory the worker imports."""
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=1e-3, name="pi")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


def never_returns() -> None:
    """A factory that does not return (the time limit's subject)."""
    time.sleep(600)


@pytest.fixture
def importable(monkeypatch: pytest.MonkeyPatch) -> str:
    """This module importable by the server's processes; its name."""
    path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv(
        "PYTHONPATH", os.pathsep.join([str(HERE), *([path] if path else [])])
    )
    return MODULE


def _reporting(
    tool: str, args: dict[str, Any]
) -> tuple[dict[str, Any], list[tuple[float, str]], list[str]]:
    """The tool's answer, its progress notifications and its log messages."""
    progress: list[tuple[float, str]] = []
    logs: list[str] = []

    async def on_progress(
        value: float, total: float | None, message: str | None
    ) -> None:
        progress.append((value, message or ""))

    async def on_log(message: Any) -> None:
        logs.append(str(message.data["msg"]))

    async def go() -> dict[str, Any]:
        async with Client(
            build_server(), progress_handler=on_progress, log_handler=on_log
        ) as client:
            result = await client.call_tool(tool, args)
            return dict(result.structured_content or {})

    return asyncio.run(go()), progress, logs


def _call(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    return _reporting(tool, args)[0]


def test_build_function_builds_a_jax_function(tmp_path) -> None:
    """``jax.numpy:tanh`` over three inputs: the C, the library, the manifest
    and ``bundle.json``, the manifest's hash of the library's bytes, checked
    by the ``verify`` tool."""
    said = _call(
        "build_function",
        {
            "fn": "jax.numpy:tanh",
            "in_shapes": [[3]],
            "name": "tanh3",
            "out_dir": str(tmp_path / "tanh"),
        },
    )
    assert said["ok"] is True and said["exit_code"] == 0, said
    built = said["result"]
    assert built["name"] == "tanh3" and built["target"].startswith("host")
    assert (built["input_shapes"], built["output_shapes"]) == ([[3]], [[3]])
    artifact = Path(built["artifact_path"])
    assert (
        built["artifact_content_hash_hex"]
        == blake3.blake3(artifact.read_bytes()).hexdigest()
    )
    assert json.loads(Path(built["manifest_path"]).read_text()) == built["manifest"]
    assert Path(built["bundle_path"]).is_file() and Path(built["c_path"]).is_file()
    assert built["source_attestation_handle_hex"] == "00" * 32
    checked = _call(
        "verify", {"manifest": built["manifest_path"], "artifact": str(artifact)}
    )
    assert checked["ok"] is True and checked["result"]["artifact_hash_matches"] is True


def test_build_function_builds_what_a_factory_returns_as_the_api_does(
    importable, tmp_path
) -> None:
    """The speed PI's step from this module's factory: the manifest the API
    writes in this process, hash for hash, and a directory ``hil`` steps."""
    handle = "ab" * 32
    said = _call(
        "build_function",
        {
            "fn": f"{importable}:speed_pi",
            "factory": True,
            "name": "speed_pi",
            "source_attestation_handle": handle,
            "out_dir": str(tmp_path / "mcp"),
        },
    )
    assert said["ok"] is True, said
    direct = build_function(
        speed_pi(),
        name="speed_pi",
        source_attestation_handle=bytes.fromhex(handle),
        out_dir=tmp_path / "api",
    )
    built = said["result"]
    assert built["artifact_content_hash_hex"] == (
        direct.manifest.artifact_content_hash.hex()
    )
    assert built["manifest_content_hash_hex"] == direct.manifest.content_hash().hex()
    assert built["source_attestation_handle_hex"] == handle
    hil = _call("hil", {"robot": str(tmp_path / "mcp"), "steps": 20})
    assert hil["ok"] is True and hil["result"]["equivalence"]["overall_passed"], hil


def test_an_api_refusal_carries_the_command_lines_exit_code(tmp_path) -> None:
    """A JAX function without shapes and a mock target are target errors
    (50); a reference that does not import or name a callable is a bad
    argument (2); each with its reason."""
    out = str(tmp_path / "out")
    said = _call("build_function", {"fn": "jax.numpy:tanh", "out_dir": out})
    assert said["ok"] is False and said["exit_code"] == 50, said
    assert said["result"]["error"] == "TargetError" and "in_shapes" in said["reason"]
    said = _call(
        "build_function",
        {
            "fn": "jax.numpy:tanh",
            "in_shapes": [[3]],
            "target": "mock-cortex-a",
            "out_dir": out,
        },
    )
    assert said["exit_code"] == 50 and "mock" in said["reason"], said
    for reference, why in (
        ("jax.numpy", "not an importable reference"),
        ("jaxility_no_such_module:f", "cannot import"),
        ("jax.numpy:no_such_function", "has no attribute"),
    ):
        said = _call("build_function", {"fn": reference, "out_dir": out})
        assert said["ok"] is False and said["exit_code"] == 2, said
        assert why in said["reason"]
    said = _call(
        "export_fmu",
        {"source": "jaxility.mcp.worker:STAGE", "factory": True, "out_dir": out},
    )
    assert said["exit_code"] == 2 and "not callable" in said["reason"], said


def test_export_fmu_writes_an_fmu_the_verify_tool_checks(importable, tmp_path) -> None:
    """The speed PI's FMU: its members, its variables, the step's own build,
    and a manifest whose artifact is the ``.fmu``'s bytes; a second export
    into the same directory is refused (50)."""
    out = tmp_path / "fmu"
    args = {
        "source": f"{importable}:speed_pi",
        "factory": True,
        "name": "speed_pi",
        "out_dir": str(out),
    }
    said = _call("export_fmu", args)
    assert said["ok"] is True, said
    exported = said["result"]
    fmu = Path(exported["path"])
    assert fmu == out / "speed_pi.fmu" and fmu.is_file()
    assert "modelDescription.xml" in exported["members"]
    assert exported["fmi_version"] == "2.0" and exported["period_s"] == 1e-3
    assert [v["name"] for v in exported["variables"]][:2] == ["r", "y"]
    assert exported["platforms"][0]["built_in"] == "this host"
    assert (
        exported["artifact_content_hash_hex"]
        == blake3.blake3(fmu.read_bytes()).hexdigest()
    )
    assert exported["build"]["target"].startswith("host")
    checked = _call(
        "verify", {"manifest": exported["manifest_path"], "artifact": str(fmu)}
    )
    assert checked["ok"] is True and checked["result"]["artifact_hash_matches"] is True
    again = _call("export_fmu", args)
    assert again["exit_code"] == 50 and "not an empty directory" in again["reason"]


def test_a_call_reports_its_stages_as_it_runs(tmp_path) -> None:
    """Progress notifications, each also a log message: the start, what the
    API call does, each program it starts (the compiler), and the end, in
    increasing order; and the same for a command line's programs."""
    said, progress, logs = _reporting(
        "build_function",
        {
            "fn": "jax.numpy:tanh",
            "in_shapes": [[3]],
            "out_dir": str(tmp_path / "tanh"),
        },
    )
    assert said["ok"] is True, said
    values = [v for v, _ in progress]
    assert all(a < b for a, b in zip(values, values[1:])), values
    messages = [m for _, m in progress]
    assert messages[0] == "build_function: started"
    assert "imports jax.numpy:tanh" in messages
    assert any(m.startswith("runs ") and "-shared" in m for m in messages), messages
    assert messages[-1].startswith("build_function: exit 0 after ")
    assert logs == [m for m in messages if ": running, " not in m]

    said, progress, _ = _reporting("targets", {"detail": True})
    assert said["ok"] is True, said
    messages = [m for _, m in progress]
    assert messages[0] == "jaxility targets: started"
    assert any(m.startswith("runs ") and "--version" in m for m in messages)
    assert messages[-1].startswith("jaxility targets: exit 0 after ")


def test_a_call_past_the_time_limit_is_killed_and_says_so(
    importable, monkeypatch
) -> None:
    """A factory that never returns, under a 4 s limit: the heartbeat while it
    is silent, then the kill, and an answer naming the limit."""
    monkeypatch.setattr(server, "TIMEOUT_S", 4.0)
    monkeypatch.setattr(server, "HEARTBEAT_S", 0.5)
    started = time.monotonic()
    said, progress, _ = _reporting(
        "build_function",
        {"fn": f"{importable}:never_returns", "factory": True, "out_dir": "unused"},
    )
    assert time.monotonic() - started < 30
    assert said["ok"] is False and said["exit_code"] == 1, said
    assert said["reason"] == "build_function did not finish within 4 s"
    messages = [m for _, m in progress]
    assert any(m.startswith("build_function: running, ") for m in messages)
    assert messages[-1].startswith("build_function: killed at the time limit")


def test_the_time_limit_kills_every_program_the_process_started(
    monkeypatch, tmp_path
) -> None:
    """The process and a program it started, both still running at the limit,
    are killed (its process group), not left behind."""
    monkeypatch.setattr(server, "TIMEOUT_S", 2.0)
    pids = tmp_path / "pids"
    script = (
        "import os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; "
        "time.sleep(600)'])\n"
        f"open({str(pids)!r}, 'w').write(f'{{os.getpid()}} {{child.pid}}')\n"
        "time.sleep(600)\n"
    )
    ran = asyncio.run(
        server._spawn(
            [sys.executable, "-c", script],
            label="sleeper",
            env=dict(os.environ),
            stdin=None,
            progress=server._Progress(None, "sleeper"),
        )
    )
    assert ran.code is None
    left = [int(p) for p in pids.read_text().split()]
    deadline = time.monotonic() + 10
    while left and time.monotonic() < deadline:
        for pid in list(left):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                left.remove(pid)
        time.sleep(0.1)
    assert left == []


_AARCH64_ON_PATH = shutil.which("aarch64-none-linux-gnu-gcc") is not None


@pytest.mark.skipif(
    _AARCH64_ON_PATH, reason="the Pi 5's compiler is on PATH: no image is used"
)
def test_a_call_names_its_toolchain_image_for_itself_alone(
    monkeypatch, tmp_path
) -> None:
    """``toolchain_image`` is ``JAXILITY_TOOLCHAIN_IMAGE`` for that call's
    process only: the Pi 5's toolchain is looked for in the image the call
    names (not on this machine, so refused by name), the next call has the
    server's own (none, or one it names), ``""`` clears it for one call, and
    the server's environment never changes."""
    monkeypatch.delenv(ENV, raising=False)

    def pi5_problem(said: dict[str, Any]) -> str:
        assert said["ok"] is True, said
        rows = {r["name"]: r for r in said["result"]["targets"]}
        return str(rows["pi5"]["toolchain_problem"])

    named = _call("targets", {"detail": True, "toolchain_image": IMAGE})
    assert IMAGE in pi5_problem(named)
    assert ENV not in os.environ
    plain = pi5_problem(_call("targets", {"detail": True}))
    assert "not found on PATH" in plain and IMAGE not in plain

    built = _call(
        "build_function",
        {
            "fn": "jax.numpy:tanh",
            "in_shapes": [[3]],
            "target": "pi5",
            "out_dir": str(tmp_path / "pi5"),
            "toolchain_image": IMAGE,
        },
    )
    assert built["exit_code"] == 20 and IMAGE in built["reason"], built
    assert ENV not in os.environ

    monkeypatch.setenv(ENV, "jaxility-mcp-test-server-image")
    assert "jaxility-mcp-test-server-image" in pi5_problem(
        _call("targets", {"detail": True})
    )
    cleared = pi5_problem(_call("targets", {"detail": True, "toolchain_image": ""}))
    assert "not found on PATH" in cleared
    assert os.environ[ENV] == "jaxility-mcp-test-server-image"


def test_no_other_variable_can_be_set() -> None:
    """A call takes the named per-call parameters, not an environment."""
    with pytest.raises(ToolError, match="environment"):
        _call("targets", {"environment": {"PATH": "/nowhere"}})
    per_call = {
        n
        for fn in server.TOOLS
        for n in inspect.signature(fn).parameters
        if n in server.PER_CALL_ENVIRONMENT
    }
    assert per_call == set(server.PER_CALL_ENVIRONMENT)


def test_the_api_tools_take_the_apis_parameters() -> None:
    """``build_function`` and ``export_fmu`` take every parameter of the API
    call, named and defaulted as it is (the source handle is hex, its default
    the API's), and beside them only ``factory``, the per-call toolchain image
    and the request's context."""
    from jaxility.fmu import export_fmu

    for tool, api, filled in (
        (server.build_function, build_function, "fn"),
        (server.export_fmu, export_fmu, "source"),
    ):
        taken = inspect.signature(tool).parameters
        wanted = inspect.signature(api).parameters
        assert next(iter(taken)) == filled
        assert set(taken) - set(wanted) == {"factory", "toolchain_image", "ctx"}
        assert set(wanted) <= set(taken)
        for name, param in wanted.items():
            if name in (filled, "source_attestation_handle"):
                continue
            assert taken[name].default == param.default, (tool.__name__, name)
    handle = inspect.signature(server.build_function).parameters
    assert handle["source_attestation_handle"].default is None


def test_the_worker_answers_on_stdout_alone(tmp_path) -> None:
    """``python -m jaxility.mcp.worker api``: one JSON line on stdout, the
    stages on stderr, a malformed request refused with exit 2."""
    from jaxility.mcp.worker import STAGE

    request = {
        "call": "build_function",
        "reference": "jax.numpy:tanh",
        "args": {"in_shapes": [[2]], "out_dir": str(tmp_path / "w")},
    }
    env = server._environment({})
    done = subprocess.run(
        [sys.executable, "-m", "jaxility.mcp.worker", "api"],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    lines = done.stdout.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["ok"] is True
    assert any(line.startswith(STAGE + "runs ") for line in done.stderr.splitlines())
    bad = subprocess.run(
        [sys.executable, "-m", "jaxility.mcp.worker", "api"],
        input=json.dumps({**request, "args": {"out_dir": "x", "nope": 1}}),
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )
    assert bad.returncode == 2 and "not ['nope']" in json.loads(bad.stdout)["reason"]
