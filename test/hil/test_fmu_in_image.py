# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""An FMU that carries a Linux binary, built and run in the toolchain image.

:func:`jaxility.fmu.export_fmu` built for the build host only. With
``platforms=("aarch64-linux",)`` it also compiles the same generated C with
the pinned aarch64 compiler, in the toolchain image when the compiler is not
on ``PATH``, so one FMU carries a ``binaries/linux64/<name>.so`` beside the
host's binary: FMI 2.0's folder for 64-bit Linux, whatever its instruction
set, where an FMI 2.0 master on aarch64 Linux (FMPy's) loads it.
:func:`jaxility.fmu.run_fmu_in_image` steps that binary in the image's
container through a small FMI 2.0 master written in C, and each is held to the
parity the host's binary is: a controller step-locked against the build's own
step, a plant against the engine's run within the export's bound. A platform
jaxility does not build for is refused by name, and one with no compiler on
this machine says which it needs.

Skips without Docker and the local ``jaxility-cross-aarch64`` image, with
the Pi 5's compiler on ``PATH`` (the image is not used then), or on a Linux
build host (its own binary has FMI 2.0's one 64-bit Linux folder).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import TargetError, ToolchainError
from jaxility.fmu import export_fmu, platform_parity, run_fmu_in_image
from jaxility.lowering import discrete_step
from jaxility.targets import current_host_target
from jaxility.testing import compare

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"
HOST = "darwin64" if sys.platform == "darwin" else "linux64"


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


pytestmark = [
    pytest.mark.unit,
    pytest.mark.slow,
    pytest.mark.skipif(
        shutil.which("aarch64-none-linux-gnu-gcc") is not None
        or not _have_image(_IMAGE)
        or shutil.which("cc") is None
        or HOST == "linux64",
        reason=(
            f"needs the local {_IMAGE!r} image with the Pi 5's compiler not on "
            "PATH, a host cc, and a build host that is not Linux"
        ),
    ),
]

DT = 1e-3
N = 600
MOTOR_A, MOTOR_B = -20.0, 100.0
REFERENCE = 60.0


def _speed_step() -> Any:
    pi = lib.PIDController2DOF(
        kp=0.05,
        ki=2.0,
        kd=0.0,
        dt=DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.5,
        name="speed_law",
    )
    return discrete_step(pi, input_shapes=((), ()))


def _msd() -> Any:
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(jnp.array(0.1), name="position"))
    v = b.add(lib.Integrator(jnp.array(0.0), name="velocity"))
    k = b.add(lib.Gain(-2.0, name="spring"))
    c = b.add(lib.Gain(-0.4, name="damper"))
    net = b.add(lib.Adder(3, name="net force"))
    inv_m = b.add(lib.Gain(0.5, name="inverse mass"))
    b.connect(v.output_ports[0], x.input_ports[0])
    b.connect(x.output_ports[0], k.input_ports[0])
    b.connect(v.output_ports[0], c.input_ports[0])
    b.connect(k.output_ports[0], net.input_ports[0])
    b.connect(c.output_ports[0], net.input_ports[1])
    b.connect(net.output_ports[0], inv_m.input_ports[0])
    b.connect(inv_m.output_ports[0], v.input_ports[0])
    b.export_input(net.input_ports[2], name="force")
    b.export_output(x.output_ports[0], name="x")
    b.export_output(v.output_ports[0], name="v")
    return b.build(name="msd")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    work = tmp_path_factory.mktemp("fmu-linux")
    step = _speed_step()
    build = build_function(step, target="host", out_dir=work / "build", name="speed_pi")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        fmu = export_fmu(
            build,
            work / "fmu",
            input_names=("reference", "speed"),
            output_names=("voltage",),
            platforms=("aarch64-linux",),
        )
        plant = export_fmu(
            _msd(),
            work / "plant",
            input_shapes=((),),
            name="msd",
            step_s=1e-3,
            parity_steps=500,
            parity_inputs=[1.5],
            platforms=("aarch64-linux",),
        )
    return SimpleNamespace(work=work, step=step, build=build, fmu=fmu, plant=plant)


def _elf(blob: bytes) -> tuple[int, int, int]:
    """(class, type, machine) of an ELF file."""
    assert blob[:4] == b"\x7fELF"
    return (
        blob[4],
        int.from_bytes(blob[16:18], "little"),
        int.from_bytes(blob[18:20], "little"),
    )


def test_one_fmu_carries_the_hosts_binary_and_an_aarch64_linux_one(built) -> None:
    """The host's binary and the aarch64 Linux one, the same C compiled twice,
    each listed with its compiler and where it was built."""
    fmu = built.fmu
    assert fmu.members == (
        f"binaries/{HOST}/speed_pi{'.dylib' if HOST == 'darwin64' else '.so'}",
        "binaries/linux64/speed_pi.so",
        "modelDescription.xml",
    )
    assert [b.platform for b in fmu.platforms] == [HOST, "aarch64-linux"]
    arm = fmu.platforms[1]
    with zipfile.ZipFile(fmu.path) as z:
        blob = z.read(arm.member)
    assert _elf(blob) == (2, 3, 183)  # 64-bit, a shared object, AArch64
    assert arm.compiler.startswith("aarch64-none-linux-gnu-gcc")
    assert f"the {_IMAGE} image" in arm.built_in
    versions = fmu.manifest.toolchain_versions
    assert versions["toolchain-image:aarch64-none-linux-gnu-gcc"].startswith(_IMAGE)
    from fmpy.validation import validate_fmu

    assert validate_fmu(str(fmu.path)) == []


def test_an_fmi_2_master_on_aarch64_linux_finds_the_binary_where_it_looks(
    built,
) -> None:
    """FMI 2.0 names 64-bit Linux ``linux64`` whatever its instruction set,
    and FMPy on aarch64 Linux (its platform ``linux64`` there) loads an FMI 2.0
    binary from ``binaries/linux64``: the aarch64 binary is there, and FMPy
    lists the FMU as runnable on 64-bit Linux beside this host."""
    from fmpy import supported_platforms

    arm = built.fmu.platforms[1]
    assert arm.platform == "aarch64-linux"
    assert arm.member == "binaries/linux64/speed_pi.so"
    assert set(supported_platforms(str(built.fmu.path))) == {HOST, "linux64"}
    assert [b.member for b in built.plant.platforms][1] == "binaries/linux64/msd.so"


def test_the_aarch64_binary_runs_in_its_container_step_locked_to_the_build(
    built,
) -> None:
    """The motor's closed loop as the build steps it; the same inputs through
    the aarch64 Linux binary in the image's container give its outputs, held
    by the host's float64 parity row (as the host's FMU is)."""
    lib_fn, state = built.build.load(), [np.asarray(built.step.initial_state)]
    decay = np.exp(MOTOR_A * DT)
    speed, inputs, volts = 0.0, [], []
    for _ in range(N):
        nxt, voltage = lib_fn(state[0], REFERENCE, speed)
        state[0] = nxt
        voltage = float(np.asarray(voltage).ravel()[0])
        inputs.append((REFERENCE, speed))
        volts.append(voltage)
        speed = decay * speed + (decay - 1.0) / MOTOR_A * MOTOR_B * voltage
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        got = run_fmu_in_image(built.fmu.path, np.asarray(inputs))
    assert got.shape == (N, 1)
    report = compare(
        {"actuator_torque": np.asarray(volts).reshape(N, 1)},
        {"actuator_torque": got},
        target_family=current_host_target().family,
        dtype="float64",
    )
    assert report.overall_passed, report
    print(f"voltage: max |error| {np.max(np.abs(got[:, 0] - volts)):.3g}")


def test_the_plants_aarch64_binary_holds_the_engines_run_in_its_container(
    built,
) -> None:
    """The plant's aarch64 Linux binary, run in its container over the
    export's parity inputs, is within the export's bound of the engine's run."""
    host = built.plant.parity
    assert host is not None and host.passed
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        arm = platform_parity(built.plant, "aarch64-linux")
    assert arm.passed, arm
    assert (arm.steps, arm.inputs, arm.method) == (host.steps, host.inputs, host.method)
    for a, h in zip(arm.outputs, host.outputs):
        assert a.name == h.name and a.bound == h.bound
        print(f"{a.name}: {a.max_abs_error:.3g} (host {h.max_abs_error:.3g})")


def test_a_platform_is_refused_by_name(built, tmp_path: Path) -> None:
    with pytest.raises(TargetError, match="win64"):
        export_fmu(built.build, tmp_path / "win", platforms=("win64",))


@pytest.mark.skipif(
    shutil.which("x86_64-linux-gnu-gcc") is not None,
    reason="an x86_64 Linux compiler is on PATH",
)
def test_linux64_without_a_compiler_for_it_says_which_it_needs(
    built, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    with pytest.raises(ToolchainError, match="x86_64-linux-gnu-gcc"):
        export_fmu(built.build, tmp_path / "x86", platforms=("linux64",))
