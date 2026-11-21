# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""The command line does what ``SKILL.md`` says.

``SKILL.md`` is the consumer manual: every ``jaxility`` command it shows must
parse, every target it names must be accepted, ``from jaxility import build``
must take the arguments its example passes, ``build`` must write the manifest
``verify`` reads, and a build from a shell with no acados environment must
either find acados or say which variable fixes it.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jaxility.cli import build_parser
from jaxility.cli import main as cli_main
from jaxility.targets import ALL_TARGETS

REPO = Path(__file__).resolve().parents[2]
SKILL_MD = REPO / "SKILL.md"
_PLACEHOLDERS = {
    "<robot>": "cartpole",
    "<soc>": "pi5",
    "<controller>": "LQR",
    "<manifest_path>": "manifest.json",
    "<manifest>": "manifest.json",
}


def _acados_ready() -> bool:
    from jaxility.acados_env import resolve_acados_root

    root, _ = resolve_acados_root()
    return (root / "bin" / "t_renderer").exists() and shutil.which("cc") is not None


_NEEDS_ACADOS = pytest.mark.skipif(
    not _acados_ready(), reason="acados (with bin/t_renderer) and a host cc required"
)


def _skill_commands() -> list[str]:
    """Every ``jaxility ...`` command line in SKILL.md (code blocks and inline)."""
    text = SKILL_MD.read_text()
    found = re.findall(r"^jaxility [^\n`]+$", text, flags=re.MULTILINE)
    found += re.findall(r"`(jaxility [^`]+)`", text)
    commands = []
    for line in found:
        for key, value in _PLACEHOLDERS.items():
            line = line.replace(key, value)
        commands.append(line.strip())
    return sorted(set(commands))


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    code = cli_main(argv)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    return code, json.loads(lines[-1]) if lines else {}


@pytest.mark.unit
def test_every_command_in_skill_md_parses() -> None:
    commands = _skill_commands()
    assert any(c.startswith("jaxility hil") for c in commands)
    assert any(c.startswith("jaxility targets") for c in commands)
    parser = build_parser()
    verbs = set(parser._subparsers._group_actions[0].choices)  # type: ignore[union-attr]
    for command in commands:
        argv = command.split()[1:]
        if argv[0] in ("skills", "mcp"):
            continue
        assert argv[0] in verbs, command
        if len(argv) > 1 or argv[0] == "targets":
            parser.parse_args(argv)  # SystemExit(2) on any mismatch


@pytest.mark.unit
def test_build_reaches_the_builder_for_every_target_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No target name is refused as unknown; each reaches ``jaxility.build``."""
    import jaxility.api as api

    seen: list[tuple[str, str | None]] = []

    real_spec = api.template_spec

    def spy_spec(entry, dynamics, template=None):
        seen.append(("", template))
        return real_spec(entry, dynamics, template)

    def fake_build(dynamics, spec, *, target, source_attestation_handle, work_dir, **_):
        seen.append((target.name, None))
        raise api.TargetError("stop here")

    monkeypatch.setattr(api, "template_spec", spy_spec)
    monkeypatch.setattr(api, "build_spec", fake_build)
    for name in ["host", *ALL_TARGETS]:
        code, payload = _run(
            ["build", "cartpole", "--target", name, "--template", "lqr"], capsys
        )
        assert code == 50, (name, payload)
        assert "unknown target" not in payload["reason"]
    assert {n for n, _ in seen if n} == set(ALL_TARGETS) | {
        "host-darwin",
        "host-linux",
    }
    assert {t for n, t in seen if not n} == {"lqr"}


@pytest.mark.unit
def test_build_rejects_unknown_target_and_template_with_exit_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, payload = _run(["build", "cartpole", "--target", "z80"], capsys)
    assert code == 2 and "unknown target 'z80'" in payload["reason"]
    assert "pi5" in payload["reason"]  # the message lists the names
    code, payload = _run(["build", "cartpole", "--template", "pid"], capsys)
    assert code == 2 and "TrackingMPC" in payload["reason"]


@pytest.mark.unit
def test_build_for_a_bare_metal_target_names_the_known_gap(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    pytest.importorskip("acados_template")
    code, payload = _run(
        ["build", "cartpole", "--target", "cortex-m4", "--work-dir", str(tmp_path)],
        capsys,
    )
    assert code == 50, payload
    assert "OCP controllers on bare-metal Cortex-M" in payload["reason"]


@pytest.mark.unit
@pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None,
    reason="the pinned aarch64 toolchain is installed; this checks its absence",
)
def test_build_for_pi5_without_its_toolchain_says_what_to_install(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, payload = _run(
        ["build", "cartpole", "--target", "pi5", "--work-dir", str(tmp_path)], capsys
    )
    assert code == 20, payload
    assert "aarch64-none-linux-gnu-gcc" in payload["reason"]
    assert "15.2.1" in payload["reason"] and "developer.arm.com" in payload["reason"]


@pytest.mark.unit
def test_build_for_a_mock_target_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    code, payload = _run(["build", "cartpole", "--target", "mock-cortex-a"], capsys)
    assert code == 50 and "mock profile" in payload["reason"]


@pytest.mark.unit
def test_python_build_takes_the_arguments_skill_md_passes() -> None:
    from jaxility import build

    text = SKILL_MD.read_text()
    example = re.search(r"from jaxility import build\n(.*?)```", text, re.DOTALL)
    assert example, "SKILL.md has no `from jaxility import build` example"
    passed = set(re.findall(r"^\s+(\w+)=", example.group(1), flags=re.MULTILINE))
    params = set(inspect.signature(build).parameters)
    assert passed and passed <= params, passed - params


@pytest.mark.unit
def test_targets_lists_every_profile_with_its_status(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = cli_main(["targets", "--detail"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    rows = {row["name"]: row for row in payload["targets"]}
    assert set(rows) == set(ALL_TARGETS)
    assert rows["pi5"]["status"].startswith("supported")
    assert rows["cortex-m4"]["status"].startswith("experimental")
    assert all(len(row["profile_hash_hex"]) == 64 for row in rows.values())
    m4 = rows["cortex-m4"]["toolchain_installed"]
    if shutil.which("arm-none-eabi-gcc"):
        assert m4 == "15.2.1"
    else:
        assert (
            m4 is False
            and "arm-none-eabi-gcc" in rows["cortex-m4"]["toolchain_problem"]
        )


@pytest.mark.unit
def test_hil_for_pi5_without_a_board_or_an_image_names_both(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("JAXILITY_HIL_SSH_HOST", raising=False)
    monkeypatch.delenv("JAXILITY_TOOLCHAIN_IMAGE", raising=False)
    code, payload = _run(["hil", "cartpole", "--target", "pi5"], capsys)
    assert code == 60
    assert "JAXILITY_HIL_SSH_HOST" in payload["reason"]
    assert "JAXILITY_TOOLCHAIN_IMAGE" in payload["reason"]


def _have_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


_IMAGE = "jaxility-cross-aarch64"
_IN_THE_IMAGE = pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None or not _have_image(_IMAGE),
    reason=f"needs the local {_IMAGE!r} image, the Pi 5's compiler not on PATH",
)


@pytest.mark.slow
@_NEEDS_ACADOS
@_IN_THE_IMAGE
def test_hil_for_pi5_without_a_board_runs_its_parity_in_the_image(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """No board named, the toolchain image named: the controller built for
    the Pi 5 in the image runs its closed loop there, step-locked with the
    host reference, and the report says it is the container's."""
    monkeypatch.delenv("JAXILITY_HIL_SSH_HOST", raising=False)
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    code = cli_main(
        ["hil", "cartpole", "--target", "pi5", "--steps", "20"]
        + ["--work-dir", str(tmp_path)]
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    report = json.loads(lines[-1])
    assert code == 0, report
    assert report["equivalence"]["overall_passed"] is True
    assert report["runner_label"].startswith(f"container:{_IMAGE}:")
    assert "container on this build host, not a cortex-a76" in report["where"]


@pytest.mark.unit
def test_build_with_acados_unset_or_wrong_names_the_variable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    pytest.importorskip("acados_template")
    empty = tmp_path / "no-acados"
    empty.mkdir()
    monkeypatch.setenv("JAXILITY_ACADOS_DIR", str(empty))
    code, payload = _run(
        ["build", "cartpole", "--work-dir", str(tmp_path / "w")], capsys
    )
    assert code == 20, payload
    assert "JAXILITY_ACADOS_DIR" in payload["reason"]
    assert "no include/ directory" in payload["reason"]
    assert "t_renderer" in payload["reason"]  # the install steps follow


# ---------------------------------------------------------------------------
# Real host builds (acados)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    work = tmp_path_factory.mktemp("cli_build")
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from jaxility.cli import main; sys.exit(main(sys.argv[1:]))",
            "build",
            "cartpole",
            "--work-dir",
            str(work),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        timeout=600,
    )
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("{")]
    return {"code": out.returncode, "payload": json.loads(lines[-1]), "work": work}


@_NEEDS_ACADOS
def test_build_writes_the_manifest_that_verify_reads(
    built: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    assert built["code"] == 0, built["payload"]
    manifest = Path(built["payload"]["manifest_path"])
    library = Path(built["payload"]["shared_library_path"])
    assert manifest.is_file() and manifest.parent == built["work"]
    code = cli_main(["verify", str(manifest), "--artifact", str(library)])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["ok"] and report["artifact_hash_matches"] is True
    assert (
        report["recomputed_content_hash_hex"]
        == (built["payload"]["manifest_content_hash_hex"])
    )


@_NEEDS_ACADOS
def test_verify_rejects_an_artifact_the_manifest_does_not_attest(
    built: dict, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    library = Path(built["payload"]["shared_library_path"])
    altered = tmp_path / library.name
    data = bytearray(library.read_bytes())
    data[-1] ^= 0xFF
    altered.write_bytes(bytes(data))
    code = cli_main(
        ["verify", built["payload"]["manifest_path"], "--artifact", str(altered)]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 40 and report["artifact_hash_matches"] is False
    assert "not the attested binary" in report["reason"]


@_NEEDS_ACADOS
def test_build_from_a_shell_with_no_acados_environment_finds_acados(
    tmp_path: Path,
) -> None:
    """The loader error a plain macOS shell used to hit is gone."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "ACADOS_SOURCE_DIR",
            "JAXILITY_ACADOS_DIR",
            "DYLD_LIBRARY_PATH",
            "LD_LIBRARY_PATH",
        )
    }
    from jaxility.acados_env import resolve_acados_root

    root, _ = resolve_acados_root()
    if os.environ.get("JAXILITY_ACADOS_DIR") or os.environ.get("ACADOS_SOURCE_DIR"):
        # Found through a variable here; give the child the acados_template
        # route only when that is the same tree, else name it.
        from jaxility.acados_env import _template_tree

        if _template_tree() != root.resolve():
            env["ACADOS_SOURCE_DIR"] = str(root)
    env["PYTHONPATH"] = str(REPO)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from jaxility.cli import main; sys.exit(main(sys.argv[1:]))",
            "build",
            "cartpole",
            "--work-dir",
            str(tmp_path / "w"),
        ],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=600,
    )
    assert out.returncode == 0, (out.stdout[-800:], out.stderr[-800:])
    assert "Library not loaded" not in out.stderr


@_NEEDS_ACADOS
def test_hil_runs_step_locked_parity_on_the_host(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = cli_main(
        [
            "hil",
            "cartpole",
            "--target",
            "host",
            "--steps",
            "20",
            "--work-dir",
            str(tmp_path),
        ]
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    report = json.loads(lines[-1])
    assert code == 0, report
    assert report["equivalence"]["overall_passed"] is True
    assert report["n_steps"] == 20
    assert {q["quantity"] for q in report["equivalence"]["per_quantity"]} == {
        "joint_position",
        "joint_velocity",
        "actuator_torque",
    }
