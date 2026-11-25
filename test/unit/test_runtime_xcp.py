# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""XCP on TCP in the deployed runtime's control loop, behind a build option.

The step server's XCP slave serves SIL and HIL runs; the deployable runtime
(``runtime-c``: the cycle loop that drives a controller ``.so`` through the
deploy ABI) had none. Built with ``xcp=True`` the runtime archive and the
launcher carry the same subset, and the loop answers it between steps, never
during one: each tick it first answers what the master sent (a gain
downloaded there is in memory before the step reads it), then steps, then
samples the DAQ list. Off by default: the default plans name no XCP source and
no define, and a launcher built without it refuses ``--xcp-tcp``.

On this host the loop runs a tunable build's controller (inputs held, as a
board's I/O is not wired) with a master in this process: every DAQ sample
before the download's answer has the old gain and every one after it the
new, and each sample's output is the step's own for the gain it shows, so the
gain reached the next step whole. The Pi 5's, in the toolchain image's
container, is ``test/hil/test_runtime_xcp_in_image.py``'s.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import jax
import pytest

from jaxility import build_tunable
from jaxility.lowering import discrete_step
from jaxility.runtime import plan_deploy_launcher, plan_runtime_build
from jaxility.targets import PI5
from jaxility.tunable import deploy_tunable
from jaxility.xcp import deployed_session

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.unit

DT = 1e-3
HOLD = (50.0, 0.0)  # reference, measured speed: held, as no board I/O is wired


def _pi():
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=DT, name="pid")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


def test_the_default_runtime_and_launcher_carry_no_xcp(tmp_path: Path) -> None:
    plan = plan_runtime_build(target=PI5, work_dir=tmp_path)
    assert "xcp_tcp.c" not in {s.name for s in plan.sources}
    assert not any("JX_RUNTIME_XCP" in a for argv in plan.compile_argvs for a in argv)
    assert plan.archive_path.name == "libjaxility_runtime_cortex-a76.a"
    on = plan_runtime_build(target=PI5, work_dir=tmp_path / "x", xcp=True)
    assert "xcp_tcp.c" in {s.name for s in on.sources}
    assert all("-DJX_RUNTIME_XCP=1" in argv for argv in on.compile_argvs)
    assert on.archive_path.name == "libjaxility_runtime_cortex-a76_xcp.a"
    launcher = plan_deploy_launcher(
        target=PI5, runtime_archive=plan.archive_path, work_dir=tmp_path
    )
    assert "-DJX_RUNTIME_XCP=1" not in launcher.compile_argv
    with_xcp = plan_deploy_launcher(
        target=PI5, runtime_archive=on.archive_path, work_dir=tmp_path, xcp=True
    )
    assert "-DJX_RUNTIME_XCP=1" in with_xcp.compile_argv
    assert with_xcp.output_path.name == "jx_deploy_cortex-a76_xcp"


@pytest.fixture(scope="module")
def host_pi(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("host cc required")
    return build_tunable(
        _pi(),
        out_dir=tmp_path_factory.mktemp("rt-xcp-host"),
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )


def _replay(build, steps: int, change_at: int, value: float) -> list[float]:
    """The step's own outputs with the inputs held, kp set before step
    ``change_at`` (0-based), through the build's step server."""
    from jaxility.hil import LocalRunner

    out = []
    with LocalRunner(build.server_path).open() as conn:
        for k in range(steps):
            if k == change_at:
                conn.set_parameter("kp", [value])
            y, _ = conn.step(list(HOLD))
            out.append(float(y[0]))
    return out


def _check(rec, build, value: float) -> int:
    """Every sample before the download's answer has the old kp, every one
    after it the new, and each output is the step's for the kp it shows."""
    samples = rec.samples
    assert len(samples) == rec.after + rec.read_after
    steps = [s["step"] for s in samples]
    assert steps == list(range(steps[0], steps[0] + len(steps)))  # one per step
    before, after = samples[: rec.ack_after], samples[rec.ack_after :]
    assert before and after
    assert all(s["kp"] == [0.05] for s in before)
    assert all(s["kp"] == [value] for s in after)
    first_new = after[0]["step"]  # the 1-based count of steps done
    replay = _replay(build, steps[-1], first_new - 1, value)
    for s in samples:
        assert s["outputs"] == [replay[s["step"] - 1]], s
    return first_new


@pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")
def test_a_gain_downloaded_to_the_deployed_loop_reaches_the_next_step(
    host_pi, tmp_path: Path
) -> None:
    """The deployed loop on this host, built with XCP: kp downloaded over
    XCP between two steps, the DAQ list reading it back after each."""
    dep = deploy_tunable(host_pi, tmp_path / "dep", xcp=True, hold_inputs=HOLD)
    assert dep.xcp and dep.launcher_path.name.endswith("_xcp")
    rec = deployed_session(dep, change=("kp", (0.075,)), after=100, read_after=200)
    assert "this host" in rec.where and rec.transport == "XCP on TCP, 127.0.0.1"
    assert rec.connect["resource"] & 0x05 == 0x05
    assert rec.status["daq_running"] is True
    first_new = _check(rec, host_pi, 0.075)
    print(f"kp reached the loop at its step {first_new}")


@pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")
def test_a_launcher_built_without_xcp_refuses_it(host_pi, tmp_path: Path) -> None:
    dep = deploy_tunable(host_pi, tmp_path / "plain", hold_inputs=HOLD)
    assert not dep.xcp
    done = subprocess.run(
        [str(dep.launcher_path), "--xcp-tcp", "0", str(dep.controller_path)],
        capture_output=True,
        text=True,
        timeout=30,
        env={"JX_DEPLOY_STEPS": "3"},
    )
    assert done.returncode != 0
    assert "without XCP" in done.stderr
    # And without the option it runs the controller to its step limit.
    ran = subprocess.run(
        [str(dep.launcher_path), str(dep.controller_path)],
        capture_output=True,
        text=True,
        timeout=30,
        env={"JX_DEPLOY_STEPS": "20"},
    )
    assert ran.returncode == 0, ran.stderr


@pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")
def test_the_loops_xcp_refuses_what_it_does_not_do(host_pi, tmp_path: Path) -> None:
    """A write outside the parameters and a command left out, refused with
    XCP's codes, as the step server's slave refuses them."""
    from jaxility.xcp import XcpError, XcpMaster

    dep = deploy_tunable(host_pi, tmp_path / "dep", xcp=True, hold_inputs=HOLD)
    proc = subprocess.Popen(
        [str(dep.launcher_path), "--xcp-tcp", "0", str(dep.controller_path)],
        stderr=subprocess.PIPE,
        text=True,
        env={"JX_DEPLOY_STEPS": "3000"},
    )
    try:
        assert proc.stderr is not None
        port = int(proc.stderr.readline().split()[1])
        with XcpMaster("127.0.0.1", port) as m:
            m.connect()
            with pytest.raises(XcpError, match="0x23"):  # an output
                m.write_doubles(0x10000, [1.0])
            with pytest.raises(XcpError, match="0x20"):
                m.command(0xF1)  # PROGRAM_START: left out
            raw = m.short_upload(0x40000, 8)  # the loop's step count
            assert struct.unpack("<Q", raw)[0] >= 0
            assert m.read_doubles(host_pi.parameters[0].offset, 1) == [0.05]
            m.disconnect()
    finally:
        proc.kill()
        proc.wait(timeout=30)
