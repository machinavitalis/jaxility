# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A Pi 5 build's step server in its toolchain image, against a plant.

``build_tunable(step, target="pi5")`` cross-builds the step server with the
Pi 5's pinned compiler, in the toolchain image when it runs from one
(``JAXILITY_TOOLCHAIN_IMAGE``); its runner is a
:class:`~jaxility.hil.ContainerRunner`, whose ``open()`` starts the server in
the image's container over its stdin. The co-simulation's ``where`` says it
is the container's, not a Cortex-A76's.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

from jaxility.hil import ContainerRunner

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"


@pytest.mark.unit
def test_a_container_runner_opens_its_server_over_the_containers_stdin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jaxility.hil import cosim

    seen: dict = {}

    class Captured:
        def __init__(self, argv, *, label, timeout_s):
            seen.update(argv=argv, label=label)

    monkeypatch.setattr(cosim, "StepConnection", Captured)
    monkeypatch.setattr("jaxility.hil.runner.image_id", lambda image: "sha256:0")
    exe = tmp_path / "speed_pi_server"
    exe.write_bytes(b"\x7fELF")
    ContainerRunner(exe, image=_IMAGE, target_family="cortex-a76").open()
    argv = seen["argv"]
    assert argv[:2] == ["docker", "run"] and "-i" in argv
    assert "--pull=never" in argv and "--network=none" in argv
    assert argv[-2:] == [_IMAGE, str(exe.absolute())]
    assert seen["label"].startswith(f"container:{_IMAGE}")


def _have_image(name: str) -> bool:
    if shutil.which("docker") is None:
        return False
    done = subprocess.run(["docker", "image", "inspect", name], capture_output=True)
    return done.returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None or not _have_image(_IMAGE),
    reason=f"needs the local {_IMAGE!r} image, the Pi 5's compiler not on PATH",
)
def test_a_pi5_step_server_runs_in_the_image_against_the_plant_in_real_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The motor's PI built for the Pi 5: its step server, cross-built in the
    image, runs in the container against the motor paced by the wall clock;
    every tick is accounted for and the motor's speed is its compiled step's
    under the voltages it applied."""
    jaxonomy = pytest.importorskip("jaxonomy")
    from cosim_plants import DT, dc_motor_plant
    from test_realtime_plant import _replay

    from jaxility import build_tunable
    from jaxility.hil import RealTimePlant, run_with_plant
    from jaxility.lowering import discrete_step

    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    pid = jaxonomy.library.PIDController2DOF(kp=0.05, ki=2.0, kd=0.0, dt=DT, name="pid")
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    server = build_tunable(
        step,
        out_dir=tmp_path / "pi5",
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
        target="pi5",
    )
    assert server.target.name == "pi5"
    assert server.server_path.read_bytes()[:4] == b"\x7fELF"
    assert (
        "toolchain-image:aarch64-none-linux-gnu-gcc"
        in server.manifest.toolchain_versions
    )
    runner = server.runner()
    assert isinstance(runner, ContainerRunner)
    n = 300
    with RealTimePlant(dc_motor_plant, period_s=DT) as plant:
        rec = run_with_plant(
            runner,
            plant,
            n_steps=n,
            dt=DT,
            inputs=server.input_names,
            outputs=server.output_names,
            sources={"reference": lambda t: 50.0},
            artifact=server.server_path,
        )
    assert (
        rec.where is not None
        and "container on this build host, not a cortex-a76" in rec.where
    )
    rt = rec.realtime
    assert rt is not None and rt.ticks == n
    assert set(rt.missed) == {k for k in range(n - 1) if rt.applied[k + 1] != k}
    voltage = rec.signals["voltage"][:, 0]
    applied = [np.array([0.0 if a < 0 else voltage[a]]) for a in rt.applied[1:]]
    np.testing.assert_allclose(
        rec.signals["speed"][1:, 0],
        _replay(dc_motor_plant, applied, DT)[:, 0],
        rtol=0,
        atol=1e-12,
    )
