# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A built step function as an FMI 3.0 co-simulation FMU.

``export_fmu(..., fmi_version="3.0")`` writes the same binary behind the FMI
3.0 functions, its description to the 3.0 schema, and each binary under its
platform tuple (``binaries/aarch64-darwin/``, ``binaries/aarch64-linux/``,
``binaries/x86_64-linux/``), so one FMU can carry both 64-bit Linux binaries,
which FMI 2.0's single ``linux64`` folder cannot. FMI 2.0 stays the default,
its bytes unchanged. Here the host's binary runs in jaxility's own FMI 3.0
master in C and in FMPy's, each step-locked to the build's own step; a plant's
against the engine's run within the export's bound. The aarch64 Linux binary
in the toolchain image's container is ``test/hil/test_fmu3_in_image.py``'s.
"""

from __future__ import annotations

import platform as _platform
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import TargetError, ToolchainError
from jaxility.fmu import TUPLES, export_fmu, run_fmu
from jaxility.lowering import discrete_step

fmpy = pytest.importorskip("fmpy", reason="FMPy (an FMI master) is not installed")
jaxonomy = pytest.importorskip("jaxonomy")
from fmpy import read_model_description, simulate_fmu  # noqa: E402
from fmpy.fmi3 import FMU3Slave  # noqa: E402
from fmpy.validation import validate_fmu  # noqa: E402
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required"),
]

DT = 1e-3
N = 600
MOTOR_A, MOTOR_B = -20.0, 100.0
REFERENCE = 60.0
_ARCH = {
    "arm64": "aarch64",
    "aarch64": "aarch64",
    "x86_64": "x86_64",
    "AMD64": "x86_64",
}
HOST_TUPLE = (
    f"{_ARCH[_platform.machine()]}-{'darwin' if sys.platform == 'darwin' else 'linux'}"
)
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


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
    return discrete_step(pi, input_shapes=((), ()), params=("kp", "ki"))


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
def speed(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    work = tmp_path_factory.mktemp("fmu3-speed")
    step = _speed_step()
    build = build_function(step, target="host", out_dir=work / "build", name="speed_pi")
    names = {"input_names": ("reference", "speed"), "output_names": ("voltage",)}
    fmu3 = export_fmu(build, work / "fmu3", fmi_version="3.0", **names)
    fmu2 = export_fmu(build, work / "fmu2", **names)
    fmu2_named = export_fmu(build, work / "fmu2-named", fmi_version="2.0", **names)
    return SimpleNamespace(
        work=work, step=step, build=build, fmu3=fmu3, fmu2=fmu2, fmu2_named=fmu2_named
    )


def _closed_loop(controller: Any) -> tuple[np.ndarray, np.ndarray]:
    decay = np.exp(MOTOR_A * DT)
    speed, inputs, volts = 0.0, [], []
    for _ in range(N):
        voltage = controller(REFERENCE, speed)
        inputs.append((REFERENCE, speed))
        volts.append(voltage)
        speed = decay * speed + (decay - 1.0) / MOTOR_A * MOTOR_B * voltage
    return np.asarray(inputs), np.asarray(volts)


def _build_run(build: Any, step: Any) -> tuple[np.ndarray, np.ndarray]:
    lib_fn, state = build.load(), [np.asarray(step.initial_state)]

    def ctl(reference: float, speed: float) -> float:
        out = lib_fn(state[0], reference, speed, *step.param_values)
        state[0] = out[0]
        return float(np.asarray(out[1]).ravel()[0])

    return _closed_loop(ctl)


def test_an_fmi_3_fmu_names_its_binary_by_the_hosts_platform_tuple(speed) -> None:
    """The description is FMI 3.0's (Float64 variables, an instantiation token,
    the independent time) and FMPy's schema check passes; the binary sits
    under the host's platform tuple."""
    fmu = speed.fmu3
    assert HOST_TUPLE in TUPLES
    assert fmu.fmi_version == "3.0"
    assert fmu.members == (
        f"binaries/{HOST_TUPLE}/speed_pi{SUFFIX}",
        "modelDescription.xml",
    )
    assert [b.platform for b in fmu.platforms] == [HOST_TUPLE]
    assert validate_fmu(str(fmu.path)) == []
    with zipfile.ZipFile(fmu.path) as z:
        root = ElementTree.fromstring(z.read("modelDescription.xml"))
    assert root.get("fmiVersion") == "3.0"
    assert root.get("instantiationToken") == fmu.guid
    variables = root.find("ModelVariables")
    assert variables is not None
    kinds = [(v.tag, v.get("name"), v.get("causality")) for v in variables]
    assert kinds == [
        ("Float64", "reference", "input"),
        ("Float64", "speed", "input"),
        ("Float64", "voltage", "output"),
        ("Float64", "kp", "parameter"),
        ("Float64", "ki", "parameter"),
        ("Float64", "time", "independent"),
    ]
    md = read_model_description(str(fmu.path), validate=True)
    assert md.fmiVersion == "3.0"
    assert md.coSimulation.modelIdentifier == "speed_pi"
    assert float(md.coSimulation.fixedInternalStepSize) == DT
    # The value references are the FMI 2.0 export's, time after them.
    two = read_model_description(str(speed.fmu2.path))
    vr2 = {v.name: v.valueReference for v in two.modelVariables}
    vr3 = {v.name: v.valueReference for v in md.modelVariables}
    assert {k: vr3[k] for k in vr2} == vr2 and vr3["time"] == len(vr2)


def test_fmi_2_stays_the_default_and_unchanged(speed) -> None:
    """No ``fmi_version`` is FMI 2.0, byte for byte the export asked for 2.0."""
    assert speed.fmu2.fmi_version == "2.0"
    assert speed.fmu2.path.read_bytes() == speed.fmu2_named.path.read_bytes()
    assert speed.fmu2.members == (
        f"binaries/{'darwin64' if sys.platform == 'darwin' else 'linux64'}/"
        f"speed_pi{SUFFIX}",
        "modelDescription.xml",
    )
    assert speed.fmu3.guid != speed.fmu2.guid


def test_the_hosts_fmi_3_binary_runs_in_jaxilitys_c_master_step_locked(speed) -> None:
    """jaxility's FMI 3.0 master in C, compiled here, steps the host's binary
    over the motor's closed loop: the build's voltages, bit for bit."""
    inputs, volts = _build_run(speed.build, speed.step)
    assert np.max(np.abs(volts)) == pytest.approx(12.0)
    got = run_fmu(speed.fmu3.path, inputs)
    assert got.shape == (N, 1)
    np.testing.assert_array_equal(got[:, 0], volts)


def test_fmpy_runs_the_fmi_3_fmu_in_closed_loop_step_locked(speed) -> None:
    """FMPy's FMI 3.0 co-simulation slave, not jaxility's master, in the
    motor's closed loop: set the inputs, read the voltage, step."""
    md = read_model_description(str(speed.fmu3.path), validate=True)
    slave = FMU3Slave(
        guid=md.guid,  # FMPy keeps the instantiation token as guid
        unzipDirectory=fmpy.extract(str(speed.fmu3.path)),
        modelIdentifier=md.coSimulation.modelIdentifier,
        instanceName="recipient",
    )
    vr = {v.name: v.valueReference for v in md.modelVariables}
    slave.instantiate()
    slave.enterInitializationMode()
    slave.exitInitializationMode()
    t = [0.0]

    def step(reference: float, speed_now: float) -> float:
        slave.setFloat64([vr["reference"], vr["speed"]], [reference, speed_now])
        voltage = float(slave.getFloat64([vr["voltage"]])[0])
        slave.doStep(currentCommunicationPoint=t[0], communicationStepSize=DT)
        t[0] += DT
        return voltage

    try:
        _, fmpy_volts = _closed_loop(step)
        assert float(slave.getFloat64([vr["time"]])[0]) == pytest.approx(N * DT)
    finally:
        slave.terminate()
        slave.freeInstance()
    _, volts = _build_run(speed.build, speed.step)
    np.testing.assert_array_equal(fmpy_volts, volts)


def test_fmpys_stock_simulation_reads_the_fmi_3_fmu(speed) -> None:
    """FMPy's ``simulate_fmu`` with no inputs: the reference held at 0 and the
    speed at 0, the PI's output stays 0 and the time column is the steps'."""
    result = simulate_fmu(str(speed.fmu3.path), stop_time=0.1, output=["voltage"])
    assert result["time"][-1] == pytest.approx(0.1)
    assert np.all(result["voltage"] == 0.0)


def test_a_plants_fmi_3_binary_holds_the_engines_run(tmp_path: Path) -> None:
    """A continuous plant's FMI 3.0 export integrates as the 2.0 one does: its
    parity against the engine held, and its host binary, run in jaxility's
    master, the build's own run."""
    plant = export_fmu(
        _msd(),
        tmp_path / "plant",
        input_shapes=((),),
        name="msd",
        step_s=1e-3,
        parity_steps=500,
        parity_inputs=[1.5],
        fmi_version="3.0",
    )
    assert plant.parity is not None and plant.parity.passed
    got = run_fmu(plant.path, np.full((500, 1), 1.5))
    two = export_fmu(
        _msd(),
        tmp_path / "plant2",
        input_shapes=((),),
        name="msd",
        step_s=1e-3,
        parity_steps=500,
        parity_inputs=[1.5],
    )
    np.testing.assert_array_equal(got, run_fmu(two.path, np.full((500, 1), 1.5)))


def test_fmi_2s_platform_names_are_refused_in_fmi_3(speed, tmp_path: Path) -> None:
    """``linux64`` is FMI 2.0's: an FMI 3.0 FMU names the instruction set."""
    with pytest.raises(TargetError, match="x86_64-linux.*aarch64-linux"):
        export_fmu(
            speed.build, tmp_path / "x", fmi_version="3.0", platforms=("linux64",)
        )
    with pytest.raises(TargetError, match="win64"):
        export_fmu(speed.build, tmp_path / "y", fmi_version="3.0", platforms=("win64",))


@pytest.mark.skipif(
    shutil.which("x86_64-linux-gnu-gcc") is not None,
    reason="an x86_64 Linux compiler is on PATH",
)
def test_x86_64_linux_without_its_compiler_is_refused_by_name(
    speed, tmp_path: Path
) -> None:
    with pytest.raises(ToolchainError, match="x86_64-linux-gnu-gcc"):
        export_fmu(
            speed.build, tmp_path / "x", fmi_version="3.0", platforms=("x86_64-linux",)
        )


@pytest.mark.skipif(
    shutil.which("x86_64-linux-gnu-gcc") is not None,
    reason="an x86_64 Linux compiler is on PATH",
)
def test_a_platform_with_no_compiler_is_refused_before_the_step_is_built(
    tmp_path: Path,
) -> None:
    """From a step (not a build), the export would build it first: a platform
    with no compiler here is refused before that, and nothing is written."""
    with pytest.raises(ToolchainError, match="x86_64-linux-gnu-gcc"):
        export_fmu(
            _speed_step(),
            tmp_path / "x",
            fmi_version="3.0",
            platforms=("x86_64-linux",),
        )
    assert not (tmp_path / "x").exists()


def test_an_fmi_version_jaxility_does_not_write_is_refused(
    speed, tmp_path: Path
) -> None:
    with pytest.raises(TargetError, match="1.0"):
        export_fmu(speed.build, tmp_path / "x", fmi_version="1.0")
