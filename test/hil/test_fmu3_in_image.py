# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""An FMI 3.0 FMU with the host's binary and an aarch64 Linux one.

FMI 3.0 names each binary's folder by its platform tuple, so the aarch64
Linux binary sits under ``binaries/aarch64-linux/`` beside the host's
(``binaries/aarch64-darwin/`` on this Mac), and an x86_64 one would sit under
``binaries/x86_64-linux/`` in the same FMU: FMI 2.0's single ``linux64``
folder could hold one of the two. The aarch64 binary is compiled with the
pinned compiler in the toolchain image and stepped in the image's linux/arm64
container through jaxility's own FMI 3.0 master in C, held to the parity the
host's binary is: a controller against the build's own step, a plant against
the engine's run within the export's bound. The x86_64 Linux binary needs an
x86_64 Linux compiler on ``PATH``; without one it is refused by name, and
nothing is downloaded.

Skips without Docker and the local ``jaxility-cross-aarch64`` image, or with
the Pi 5's compiler on ``PATH`` (the image is not used then).
"""

from __future__ import annotations

import platform as _platform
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
from jaxility.errors import ToolchainError
from jaxility.fmu import export_fmu, platform_parity, run_fmu, run_fmu_in_image
from jaxility.lowering import discrete_step
from jaxility.targets import current_host_target
from jaxility.testing import compare

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

_IMAGE = "jaxility-cross-aarch64"
_ARCH = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}
HOST = (
    f"{_ARCH[_platform.machine()]}-{'darwin' if sys.platform == 'darwin' else 'linux'}"
)
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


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
        or HOST == "aarch64-linux",
        reason=(
            f"needs the local {_IMAGE!r} image with the Pi 5's compiler not on "
            "PATH, a host cc, and a build host that is not aarch64 Linux"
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
    work = tmp_path_factory.mktemp("fmu3-linux")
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
            fmi_version="3.0",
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
            fmi_version="3.0",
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


def test_an_fmi_3_fmu_carries_each_binary_under_its_platform_tuple(built) -> None:
    """The host's binary and the aarch64 Linux one, each under its tuple, the
    aarch64 one compiled in the image; FMPy reads both platforms."""
    fmu = built.fmu
    assert fmu.fmi_version == "3.0"
    assert fmu.members == tuple(
        sorted(
            (
                "binaries/aarch64-linux/speed_pi.so",
                f"binaries/{HOST}/speed_pi{SUFFIX}",
                "modelDescription.xml",
            )
        )
    )
    assert [b.platform for b in fmu.platforms] == [HOST, "aarch64-linux"]
    arm = fmu.platforms[1]
    with zipfile.ZipFile(fmu.path) as z:
        blob = z.read(arm.member)
    assert _elf(blob) == (2, 3, 183)  # 64-bit, a shared object, AArch64
    assert arm.compiler.startswith("aarch64-none-linux-gnu-gcc")
    assert f"the {_IMAGE} image" in arm.built_in
    assert fmu.manifest.toolchain_versions["fmi"] == "3.0"
    from fmpy.validation import validate_fmu

    assert validate_fmu(str(fmu.path)) == []
    # FMPy's FMI 3.0 loader opens binaries/<its platform tuple>/<id><ext>: on
    # aarch64 Linux, binaries/aarch64-linux/speed_pi.so. (Its
    # supported_platforms() helper knows x86_64 and i686 Linux only, so it
    # does not list aarch64-linux; its loader does not use it.)
    assert arm.member == "binaries/aarch64-linux/speed_pi.so"


def test_the_aarch64_binary_runs_in_its_container_through_an_fmi_3_master(
    built,
) -> None:
    """The motor's closed loop as the build steps it; the same inputs through
    the aarch64 Linux binary in the image's container, by jaxility's FMI 3.0
    master in C there, and through the host's binary here."""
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
    here = run_fmu(built.fmu.path, np.asarray(inputs))
    np.testing.assert_array_equal(here[:, 0], volts)
    print(
        f"voltage in the container: max |error| {np.max(np.abs(got[:, 0] - volts)):.3g}"
    )


def test_the_plants_aarch64_binary_holds_the_engines_run_in_its_container(
    built,
) -> None:
    host = built.plant.parity
    assert host is not None and host.passed
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        arm = platform_parity(built.plant, "aarch64-linux")
    assert arm.passed, arm
    for a, h in zip(arm.outputs, host.outputs):
        assert a.name == h.name and a.bound == h.bound
        print(f"{a.name}: {a.max_abs_error:.3g} (host {h.max_abs_error:.3g})")


@pytest.mark.skipif(
    shutil.which("x86_64-linux-gnu-gcc") is not None,
    reason="an x86_64 Linux compiler is on PATH",
)
def test_both_linux_binaries_asked_only_the_missing_compiler_refuses(
    built, tmp_path: Path, monkeypatch
) -> None:
    """FMI 3.0 takes both 64-bit Linux binaries in one FMU (FMI 2.0 refuses the
    pair for its one folder); without an x86_64 Linux compiler the export is
    refused naming it, before anything is compiled."""
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    with pytest.raises(ToolchainError, match="x86_64-linux-gnu-gcc"):
        export_fmu(
            built.build,
            tmp_path / "both",
            platforms=("aarch64-linux", "x86_64-linux"),
            fmi_version="3.0",
        )
    assert not (tmp_path / "both").exists()
