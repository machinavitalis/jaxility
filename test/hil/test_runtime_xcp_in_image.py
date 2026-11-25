# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""XCP in the Pi 5's deployed loop, in the toolchain image's container.

The Pi 5's runtime archive and launcher, built with ``xcp=True`` by the pinned
aarch64 compiler in the ``jaxility-cross-aarch64`` image, run a tunable build's
controller in that image's linux/arm64 container; jaxility's master runs in
the image's own Python over the container's loopback (``--network=none``).
A gain downloaded over XCP reaches the next step, never one already running:
every DAQ sample before the download's answer has the old gain and every one
after it the new, and each sample's output is the step's own for the gain it
shows (the host build's step server replaying the run). This is a container
on this build host, not a Cortex-A76, and XCP on a board's network has not
been run. The default Pi 5 runtime archive carries no XCP.

Skips without Docker and the local image, or with the Pi 5's compiler on
``PATH`` (the image is not used then).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from jaxility import build_tunable
from jaxility.lowering import discrete_step
from jaxility.runtime import build_runtime_archive
from jaxility.targets import PI5
from jaxility.tunable import deploy_tunable
from jaxility.xcp import deployed_session

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"
DT = 1e-3
HOLD = (50.0, 0.0)


def _have_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    done = subprocess.run(["docker", "image", "inspect", image], capture_output=True)
    return done.returncode == 0


pytestmark = [
    pytest.mark.unit,
    pytest.mark.slow,
    pytest.mark.skipif(
        shutil.which("aarch64-none-linux-gnu-gcc") is not None
        or not _have_image(_IMAGE)
        or shutil.which("cc") is None,
        reason=f"needs the local {_IMAGE!r} image, the Pi 5's compiler not on PATH",
    ),
]


def _pi():
    pid = lib.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=DT, name="pid")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


def _elf_machine(blob: bytes) -> int:
    assert blob[:4] == b"\x7fELF"
    return int.from_bytes(blob[18:20], "little")


def test_xcp_in_the_pi5_deployed_loop_reaches_the_next_step(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    names = {"input_names": ("reference", "speed"), "output_names": ("voltage",)}
    pi5 = build_tunable(
        _pi(), out_dir=tmp_path / "pi5", name="speed_pi", target="pi5", **names
    )
    host = build_tunable(_pi(), out_dir=tmp_path / "host", name="speed_pi", **names)
    dep = deploy_tunable(pi5, tmp_path / "dep", xcp=True, hold_inputs=HOLD)
    assert dep.launcher_path.name == "jx_deploy_cortex-a76_xcp"
    assert dep.runtime_archive is not None
    assert dep.runtime_archive.name == "libjaxility_runtime_cortex-a76_xcp.a"
    assert b"jx_xcp_poll" in dep.runtime_archive.read_bytes()
    assert _elf_machine(dep.launcher_path.read_bytes()) == 183  # AArch64
    assert _elf_machine(dep.controller_path.read_bytes()) == 183

    rec = deployed_session(dep, change=("kp", (0.075,)), after=100, read_after=200)
    assert "container on this build host, not a cortex-a76" in rec.where
    assert "no network" in rec.where
    assert rec.status["daq_running"] is True
    samples = rec.samples
    steps = [s["step"] for s in samples]
    assert steps == list(range(steps[0], steps[0] + len(steps)))
    before, after = samples[: rec.ack_after], samples[rec.ack_after :]
    assert before and after
    assert all(s["kp"] == [0.05] for s in before)
    assert all(s["kp"] == [0.075] for s in after)
    first_new = after[0]["step"]

    from jaxility.hil import LocalRunner

    replay = []
    with LocalRunner(host.server_path).open() as conn:
        for k in range(steps[-1]):
            if k == first_new - 1:
                conn.set_parameter("kp", [0.075])
            y, _ = conn.step(list(HOLD))
            replay.append(float(y[0]))
    got = np.asarray([s["outputs"][0] for s in samples])
    want = np.asarray([replay[s - 1] for s in steps])
    err = float(np.max(np.abs(got - want)))
    peak = float(np.max(np.abs(want)))
    assert err <= 1e-10 + 1e-9 * peak, err  # L4's lean rows; measured below
    print(
        f"kp reached the Pi 5's loop at its step {first_new}; voltage error {err:.3g}"
    )


def test_the_default_pi5_runtime_carries_no_xcp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    plain = build_runtime_archive(target=PI5, work_dir=tmp_path / "rt")
    assert plain.archive_path.name == "libjaxility_runtime_cortex-a76.a"
    assert b"jx_xcp" not in plain.archive_path.read_bytes()
