# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Tests for the CLI ↔ zoo dynamics-extraction adapter."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from importlib.util import find_spec
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.cli import main as cli_main


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


_TERA = _tera_available()

# The X500 is newer than jaxterity 1.4.0.
_needs_x500 = pytest.mark.skipif(
    find_spec("jaxterity") is None or find_spec("jaxterity.zoo.x500") is None,
    reason="installed jaxterity predates the X500 zoo entry (no zoo.x500)",
)


# ---------------------------------------------------------------------------
# Dynamics adapter (no Jaxterity needed beyond the import skip).
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_jax_dynamics_from_robot_returns_jit_traceable_callable() -> None:
    """The adapter produces a JAX-traceable ``f(state, control) -> dx``."""
    pytest.importorskip("jaxterity")
    from jaxterity.zoo import load

    from jaxility.cli.dynamics_adapter import jax_dynamics_from_robot

    robot = load("cartpole")
    jax_fn, state_shape, control_shape = jax_dynamics_from_robot(
        robot, q0=[0.0, 0.0], qd0=[0.0, 0.0], nu=1
    )

    assert state_shape == (4,)
    assert control_shape == (1,)

    x = jnp.array([0.3, 0.0, 0.0, 0.0])
    u = jnp.array([1.0])

    direct = jax_fn(x, u)
    assert direct.shape == (4,)
    assert np.all(np.isfinite(np.asarray(direct)))

    jitted = jax.jit(jax_fn)
    jit_result = jitted(x, u)
    np.testing.assert_allclose(np.asarray(direct), np.asarray(jit_result))


# ---------------------------------------------------------------------------
# Zoo entries expose the dynamics factory + template_options.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cartpole_entry_has_dynamics_factory_and_options() -> None:
    pytest.importorskip("jaxterity")
    from jaxility.zoo import load

    entry = load("cartpole")
    assert entry.jax_dynamics_factory is not None
    opts = entry.template_options
    assert "Q" in opts
    assert "R" in opts
    assert "initial_state" in opts


@pytest.mark.unit
def test_crazyflie_entry_has_dynamics_factory() -> None:
    """Crazyflie ships a closed-form Newton-Euler factory (T-110)."""
    pytest.importorskip("jaxterity")
    from jaxility.zoo import load

    entry = load("crazyflie")
    assert entry.jax_dynamics_factory is not None
    dynamics, state_shape, control_shape = entry.jax_dynamics_factory()
    assert state_shape == (13,)
    assert control_shape == (4,)


@pytest.mark.unit
def test_so100_entry_has_dynamics_factory() -> None:
    """SO-100 ships a closed-form articulated-body factory (T-111)."""
    pytest.importorskip("jaxterity")
    from jaxility.zoo import load

    entry = load("so100")
    assert entry.jax_dynamics_factory is not None
    dynamics, state_shape, control_shape = entry.jax_dynamics_factory()
    assert state_shape == (12,)  # [q(6), q̇(6)]
    assert control_shape == (6,)


@pytest.mark.unit
def test_stub_entries_have_no_dynamics_factory() -> None:
    pytest.importorskip("jaxterity")
    from jaxility.zoo import load

    for name in ("berkeley_humanoid_lite",):
        assert load(name).jax_dynamics_factory is None


# ---------------------------------------------------------------------------
# CLI: real-robot path now compiles end-to-end on host.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_cli_build_cartpole_host_succeeds_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``jaxility build cartpole --target host`` produces a real artifact."""
    pytest.importorskip("jaxterity")
    exit_code = cli_main(
        ["build", "cartpole", "--target", "host", "--work-dir", str(tmp_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0, captured.out
    report = json.loads(captured.out)
    assert report["ok"] is True
    assert report["zoo_name"] == "cartpole"
    assert report["target"] in ("host-darwin", "host-linux")
    assert report["payload_bytes"] > 0
    assert Path(report["shared_library_path"]).exists()
    # Chain hashes are 64-char hex BLAKE3 digests.
    assert len(report["artifact_content_hash_hex"]) == 64
    assert len(report["manifest_content_hash_hex"]) == 64


# ---------------------------------------------------------------------------
# Audit M-6: CLI emits a self-explaining marker when the Source factory
# fails instead of silently forging a zero attestation handle.
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_cli_build_surfaces_source_factory_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit M-6: if ``source_factory()`` raises, the CLI emits a warning,
    derives the attestation handle from a documented marker, and does NOT
    silently zero the handle.
    """
    pytest.importorskip("jaxterity")
    import dataclasses

    from jaxility import zoo

    original = zoo.load("cartpole")

    def boom() -> object:
        raise RuntimeError("synthetic source failure")

    broken = dataclasses.replace(original, source_factory=boom)
    monkeypatch.setattr(
        zoo, "load", lambda name: broken if name == "cartpole" else original
    )

    exit_code = cli_main(
        ["build", "cartpole", "--target", "host", "--work-dir", str(tmp_path)]
    )
    out = capsys.readouterr().out

    assert exit_code == 0, out
    # The marker travels through the CLI's NDJSON stream as a warning row.
    assert "source-unavailable:source_factory" in out
    assert "synthetic source failure" in out

    # The handle is non-zero: it is BLAKE3 of the marker, NOT bytes(32).
    final_report = json.loads(out.splitlines()[-1])
    assert final_report["ok"] is True
    assert len(final_report["source_attestation_handle_hex"]) == 64
    assert final_report["source_attestation_handle_hex"] != "00" * 32


@pytest.mark.unit
def test_cli_build_surfaces_failing_jax_dynamics_factory(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit N-5: when a zoo entry's ``jax_dynamics_factory()`` raises,
    the CLI emits a structured ``{"ok": false, "reason": "failed to
    extract JAX dynamics: ..."}`` report and returns exit code 1.

    Before this test the branch carried a ``# pragma: no cover``
    marker; the pragma is gone and the branch is now exercised.
    """
    pytest.importorskip("jaxterity")
    import dataclasses

    from jaxility import zoo

    original = zoo.load("cartpole")

    def boom_factory() -> object:
        raise RuntimeError("synthetic JAX factory failure")

    broken = dataclasses.replace(original, jax_dynamics_factory=boom_factory)
    monkeypatch.setattr(
        zoo, "load", lambda name: broken if name == "cartpole" else original
    )

    exit_code = cli_main(["build", "cartpole", "--target", "host"])
    out = capsys.readouterr().out

    assert exit_code == 1, out
    report = json.loads(out)
    assert report["ok"] is False
    assert "failed to extract JAX dynamics" in report["reason"]
    assert "synthetic JAX factory failure" in report["reason"]


@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
@pytest.mark.parametrize("name", ["so100", "crazyflie"])
def test_cli_build_manipulator_and_flyer_succeed_end_to_end(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """T-024 / T-110b: SO-100 (WBC) and Crazyflie (hover tracking MPC) now build
    a real artifact end-to-end — their OCP templates are wired, not just their
    dynamics lowerable."""
    pytest.importorskip("jaxterity")
    exit_code = cli_main(
        ["build", name, "--target", "host", "--work-dir", str(tmp_path)]
    )
    captured = capsys.readouterr()

    assert exit_code == 0, captured.out
    report = json.loads(captured.out.splitlines()[-1])
    assert report["ok"] is True
    assert report["zoo_name"] == name
    assert report["payload_bytes"] > 0
    assert Path(report["shared_library_path"]).exists()
    assert len(report["artifact_content_hash_hex"]) == 64


@pytest.mark.unit
@pytest.mark.parametrize(
    "name,nx,nu",
    [
        ("so100", 12, 6),
        ("crazyflie", 13, 4),
        pytest.param("x500", 13, 4, marks=_needs_x500),
    ],
)
def test_zoo_ocp_template_builds(name: str, nx: int, nu: int) -> None:
    """The OCP template constructs a valid acados OCP with the right dims —
    always-runnable evidence (no solver / libacados) that the template is wired."""
    pytest.importorskip("jaxterity")
    pytest.importorskip("acados_template")
    from jaxility.cli.build_cmd import _select_template_spec
    from jaxility.lowering import build_ocp, translate
    from jaxility.zoo import load

    entry = load(name)
    f, state_shape, control_shape = entry.jax_dynamics_factory()
    dynamics = translate(
        f,
        in_shapes=(state_shape, control_shape),
        dtype=entry.dtype,
        target_family=entry.target.family,
        name=name,
    )
    ocp = build_ocp(dynamics, _select_template_spec(entry, dynamics))
    assert ocp.model.x.rows() == nx
    assert ocp.model.u.rows() == nu


@_needs_x500
@pytest.mark.unit
@pytest.mark.skipif(not _TERA, reason="t_renderer required for host build")
def test_cli_build_x500_host_project_carries_the_controller(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The build's project holds the rotor speed controller beside the solver,
    compiled into its library and listed in its lock."""
    project = tmp_path / "project"
    exit_code = cli_main(
        ["build", "x500", "--target", "host", "--work-dir", str(tmp_path / "build")]
        + ["--project", str(project)]
    )
    out = capsys.readouterr().out

    assert exit_code == 0, out
    report = json.loads(out.splitlines()[-1])
    assert report["ok"] is True
    assert report["validation_passed"] is True
    files = dict(json.loads((project / "jaxility.lock.json").read_text())["files"])
    assert {"src/x500_controller.c", "src/x500_controller.h"} <= set(files)
    assert "src/x500_controller.c" in (project / "Makefile").read_text()


@pytest.mark.unit
def test_cli_build_x500_without_the_robot_says_which_jaxterity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Against a jaxterity with no X500: one report, one sentence, no traceback."""
    pytest.importorskip("jaxterity")
    from jaxility.api import build
    from jaxility.errors import TargetError

    real = importlib.util.find_spec

    def without_x500(name: str, *args: object) -> object:
        return None if name == "jaxterity.zoo.x500" else real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", without_x500)

    exit_code = cli_main(["build", "x500", "--target", "host"])
    captured = capsys.readouterr()

    assert exit_code == 1
    report = json.loads(captured.out)  # one object: no warning line before it
    assert report["ok"] is False
    # The sentence itself, not wrapped in a "failed to ..." around an exception.
    assert report["reason"].startswith(
        "the x500 entry needs a jaxterity newer than 1.4.0"
    )
    assert report["error"] == "TargetError"
    assert "Traceback" not in captured.out + captured.err
    with pytest.raises(TargetError, match="newer than 1.4.0"):
        build("x500", target="host")


@pytest.mark.unit
def test_cli_build_unknown_zoo_returns_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = cli_main(["build", "definitely-not-an-entry"])
    captured = capsys.readouterr()
    assert exit_code == 2
    report = json.loads(captured.out)
    assert report["ok"] is False
