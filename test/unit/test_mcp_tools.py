# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The MCP server's tools: build, verify, bench and HIL, as the command line.

``jaxility mcp serve`` had one tool, ``ping``. Its ``build``, ``verify``,
``bench`` and ``hil`` tools each run the command line (in a process of its
own, so nothing a toolchain prints reaches the server's stdio) and answer
with what it answered: ``ok``, its exit code, its JSON result, and, when it
refuses, its reason. An agent drives jaxility through them as a person does
through the command line. FastMCP's own in-memory client calls them here.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import jax
import pytest

pytest.importorskip("fastmcp")
from fastmcp import Client  # noqa: E402

from jaxility import build_function  # noqa: E402
from jaxility.cli import main as cli_main  # noqa: E402
from jaxility.lowering import discrete_step  # noqa: E402
from jaxility.mcp.server import build_server  # noqa: E402

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required"),
]


def _call(tool: str, args: dict[str, Any]) -> dict[str, Any]:
    async def go() -> dict[str, Any]:
        async with Client(build_server()) as client:
            result = await client.call_tool(tool, args)
            return dict(result.structured_content or {})

    return asyncio.run(go())


@pytest.fixture(scope="module")
def motor_pi(tmp_path_factory) -> Path:
    """The DC motor's speed PI built for the host: a build directory."""
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=1e-3, name="pi")
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    out = tmp_path_factory.mktemp("mcp") / "speed_pi"
    build_function(step, target="host", out_dir=out, name="speed_pi")
    return out


def test_the_server_lists_build_verify_bench_and_hil() -> None:
    async def go() -> list[str]:
        async with Client(build_server()) as client:
            return sorted(t.name for t in await client.list_tools())

    assert asyncio.run(go()) == ["bench", "build", "hil", "ping", "verify"]


def test_verify_answers_as_the_command_line(motor_pi, capsys) -> None:
    manifest = motor_pi / "manifest.json"
    said = _call("verify", {"manifest": str(manifest)})
    assert cli_main(["verify", str(manifest)]) == 0
    cli = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert said["ok"] is True and said["exit_code"] == 0
    assert said["result"]["ok"] is True
    recomputed = "recomputed_content_hash_hex"
    assert said["result"][recomputed] == cli[recomputed]


def test_a_refusal_is_the_command_lines_with_its_exit_code(
    motor_pi, tmp_path, monkeypatch
) -> None:
    """A tampered manifest (40), a robot that is not in the zoo (2), and the
    Pi 5's HIL with neither a board nor an image named (60): each refused as
    the command line refuses it, its reason in the answer."""
    bad = tmp_path / "manifest.json"
    doc = json.loads((motor_pi / "manifest.json").read_text())
    doc["source_attestation_handle"] = "00" * 32
    bad.write_text(json.dumps(doc))
    said = _call("verify", {"manifest": str(bad), "expected_hash": "ab" * 32})
    assert said["ok"] is False and said["exit_code"] == 40
    assert said["reason"]
    said = _call("build", {"robot": "no-such-robot"})
    assert said["ok"] is False and said["exit_code"] == 2
    assert "no-such-robot" in said["reason"]
    monkeypatch.delenv("JAXILITY_TOOLCHAIN_IMAGE", raising=False)
    monkeypatch.delenv("JAXILITY_HIL_SSH_HOST", raising=False)
    said = _call("hil", {"robot": "cartpole", "target": "pi5"})
    assert said["ok"] is False and said["exit_code"] == 60
    assert "JAXILITY_HIL_SSH_HOST" in said["reason"]


def test_bench_and_hil_run_a_build_directory(motor_pi) -> None:
    """The motor's PI from its directory, on the host: hil steps it against
    its model, bench times it, as ``jaxility hil|bench DIR`` do."""
    hil = _call("hil", {"robot": str(motor_pi), "target": "host", "steps": 50})
    assert hil["ok"] is True, hil
    assert hil["result"]["equivalence"]["overall_passed"] is True, hil
    bench = _call("bench", {"robot": str(motor_pi), "target": "host", "cycles": 200})
    assert bench["ok"] is True, bench
    assert bench["result"]["target_name"].startswith("host")
    assert bench["result"]["solve"]["count"] > 0
    refused = _call("bench", {"robot": str(motor_pi.parent / "nowhere")})
    assert refused["ok"] is False and refused["exit_code"] == 2


@pytest.mark.slow
def test_build_writes_a_manifest_the_verify_tool_checks(tmp_path) -> None:
    """The cartpole built for the host through the build tool; its manifest
    verified through the verify tool."""
    built = _call("build", {"robot": "cartpole", "work_dir": str(tmp_path / "w")})
    assert built["ok"] is True, built
    manifest = built["result"]["manifest_path"]
    assert Path(manifest).is_file()
    checked = _call(
        "verify",
        {"manifest": manifest, "artifact": built["result"]["shared_library_path"]},
    )
    assert checked["ok"] is True and checked["result"]["artifact_hash_matches"] is True
