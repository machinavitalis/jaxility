# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The MCP server's command-line tools, as the command line.

``jaxility mcp serve`` had one tool, ``ping``. Its ``build``, ``verify``,
``bench``, ``hil``, ``targets``, ``coverage`` and ``build_urdf`` tools each run
the command line of that name (in a process of its own, so nothing a
toolchain prints reaches the server's stdio), its flags their parameters, and
answer with what it answered: ``ok``, its exit code, its JSON result, and,
when it refuses, its reason; the last three also with its stdout outside its
JSON (``coverage``'s Markdown) and its stderr. An agent drives jaxility
through them as a person does through the command line. FastMCP's own
in-memory client calls them here. The API's tools, progress and a call's own
environment are ``test_mcp_api_tools.py``'s.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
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


def _t_renderer() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


@pytest.fixture(scope="module")
def motor_pi(tmp_path_factory) -> Path:
    """The DC motor's speed PI built for the host: a build directory."""
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=1e-3, name="pi")
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    out = tmp_path_factory.mktemp("mcp") / "speed_pi"
    build_function(step, target="host", out_dir=out, name="speed_pi")
    return out


def test_the_server_lists_the_command_lines_and_the_apis_tools() -> None:
    async def go() -> list[str]:
        async with Client(build_server()) as client:
            return sorted(t.name for t in await client.list_tools())

    assert asyncio.run(go()) == [
        "bench",
        "build",
        "build_function",
        "build_urdf",
        "coverage",
        "export_fmu",
        "hil",
        "ping",
        "targets",
        "verify",
    ]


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
@pytest.mark.skipif(not _t_renderer(), reason="acados' t_renderer required")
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


def test_targets_answers_as_the_command_line(capsys) -> None:
    """``targets`` is ``jaxility targets``'s JSON; with ``detail``, each
    profile, its hash and whether its toolchain is installed."""
    said = _call("targets", {})
    assert cli_main(["targets"]) == 0
    cli = json.loads(capsys.readouterr().out)
    assert said["ok"] is True and said["exit_code"] == 0, said
    assert said["result"] == cli
    assert said["stdout"] == "" and said["notes"] == []
    detail = _call("targets", {"detail": True})
    assert detail["ok"] is True, detail
    rows = {r["name"]: r for r in detail["result"]["targets"]}
    assert set(rows) == {r["name"] for r in cli["targets"]}
    assert all(len(r["profile_hash_hex"]) == 64 for r in rows.values())
    assert all("toolchain_installed" in r for r in rows.values())


def test_coverage_answers_with_the_markdown_matrix(capsys) -> None:
    """``coverage`` prints Markdown, not JSON: the answer's ``stdout`` is the
    matrix the command line prints, for a target or a family with no rows."""
    said = _call("coverage", {"target": "pi5"})
    assert cli_main(["coverage", "--target", "pi5"]) == 0
    cli = capsys.readouterr().out
    assert said["ok"] is True and said["result"] is None, said
    assert said["stdout"] == cli.strip()
    assert said["stdout"].startswith("# Jaxility coverage matrix")
    assert "`cortex-a76` × `float64`" in said["stdout"]
    none = _call("coverage", {"target": "no-such-family"})
    assert none["ok"] is True
    assert "No rows are declared for family 'no-such-family'" in none["stdout"]


def test_build_urdf_refuses_a_missing_description(tmp_path) -> None:
    said = _call("build_urdf", {"source": str(tmp_path / "none.urdf")})
    assert said["ok"] is False and said["exit_code"] == 2
    assert "no such description file" in said["reason"]


_ONE_LINK_URDF = """<?xml version="1.0"?>
<robot name="pendulum">
  <link name="base"><inertial><origin xyz="0 0 0"/><mass value="1.0"/>
    <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
  </inertial></link>
  <link name="arm"><inertial><origin xyz="0.1 0 0"/><mass value="0.5"/>
    <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
  </inertial></link>
  <joint name="j1" type="revolute"><parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2" upper="2" effort="5" velocity="5"/></joint>
</robot>
"""


@pytest.mark.skipif(not _t_renderer(), reason="acados' t_renderer required")
def test_build_urdf_builds_a_regulator_from_a_description(tmp_path) -> None:
    """A one-link URDF through ``build_urdf``: Pinocchio's dynamics, a
    regulator's library and its hashes, as ``jaxility build-urdf`` reports."""
    pytest.importorskip("pinocchio")
    source = tmp_path / "pendulum.urdf"
    source.write_text(_ONE_LINK_URDF)
    said = _call(
        "build_urdf",
        {
            "source": str(source),
            "backend": "jaxility-aba",
            "horizon": 5,
            "time_horizon": 0.1,
            "work_dir": str(tmp_path / "build"),
        },
    )
    assert said["ok"] is True, said
    report = said["result"]
    assert (report["nx"], report["nu"]) == (2, 1)
    assert report["source_format"] == "urdf" and report["backend"] == "jaxility-aba"
    assert Path(report["shared_library_path"]).is_file()
    assert len(report["manifest_content_hash_hex"]) == 64
    assert report["pinocchio_version"]


def test_the_command_line_tools_take_its_flags() -> None:
    """``targets``, ``coverage`` and ``build_urdf`` take each flag of their
    command line, named as the flag, with its default; and, beside them, only
    the per-call environment and the request's context."""
    from jaxility.cli import build_parser
    from jaxility.mcp import server

    commands = build_parser()._subparsers._group_actions[0].choices  # type: ignore[union-attr]
    for tool, command in (
        (server.targets, "targets"),
        (server.coverage, "coverage"),
        (server.build_urdf, "build-urdf"),
    ):
        params = inspect.signature(tool).parameters
        flags = {}
        for action in commands[command]._actions:
            if isinstance(action, argparse._HelpAction):
                continue
            if action.option_strings:
                flags[action.option_strings[0][2:].replace("-", "_")] = action.default
            else:
                assert next(iter(params)) == action.dest, (tool, action.dest)
        taken = {
            n: p.default
            for n, p in params.items()
            if p.default is not inspect.Parameter.empty
            and n != "ctx"
            and n not in server.PER_CALL_ENVIRONMENT
        }
        assert taken == flags, command
