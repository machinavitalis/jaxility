# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A built step function as a compiled FMI 2.0 co-simulation FMU.

:func:`jaxility.fmu.export_fmu` wraps a :func:`jaxility.build_function` host
build in an FMU whose binary is the build's own generated C. Here FMPy, an FMI
master that is not jaxility, loads and steps two of them: a DC motor's speed PI
in closed loop against the motor, and the cartpole's LQR under FMPy's stock
``simulate_fmu``. Each is step-locked against the build's own step within the
host ``float64`` parity row the firmware host package uses (both match
exactly). The default FMU's members are listed: no source, no model document,
no Python. With ``sources=True`` the C is there, and a binary rebuilt from it
runs the same steps. A continuous plant, integrated at a fixed step, is
``test_fmu_plant.py``'s.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import math
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import blake3
import jax
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import TargetError
from jaxility.fmu import export_fmu
from jaxility.lowering import discrete_step
from jaxility.manifest.verify import verify_cli
from jaxility.targets import PI5, current_host_target
from jaxility.testing import compare

fmpy = pytest.importorskip("fmpy", reason="FMPy (an FMI master) is not installed")
cartpole_lqr = pytest.importorskip("cartpole_lqr")
from fmpy import read_model_description, simulate_fmu  # noqa: E402
from fmpy.fmi1 import FMICallException  # noqa: E402
from fmpy.fmi2 import FMU2Slave  # noqa: E402
from fmpy.validation import validate_fmu  # noqa: E402
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.framework.units import parse_unit  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required"),
]

DT = 1e-3  # the speed loop's period (s)
N = 600
MOTOR_A, MOTOR_B = -20.0, 100.0  # speed' = -20 speed + 100 voltage (cosim_plants)
REFERENCE = 60.0  # rad/s: the 12 V limit clips the first steps
BLOCK = "speed_law"  # the PI block's name: an internal, never in the FMU
PLATFORM = "darwin64" if sys.platform == "darwin" else "linux64"
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"


class SpeedPI(lib.PIDController2DOF):
    """The speed PI with its output's unit stated (volts); its inputs state none."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.output_ports[0].units = parse_unit("V")


def _speed_step() -> Any:
    pi = SpeedPI(
        kp=0.05,
        ki=2.0,
        kd=0.0,
        dt=DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.5,
        name=BLOCK,
    )
    return discrete_step(pi, input_shapes=((), ()))


@pytest.fixture(scope="module")
def speed(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    work = tmp_path_factory.mktemp("fmu-speed")
    step = _speed_step()
    build = build_function(step, target="host", out_dir=work / "build", name="speed_pi")
    fmu = export_fmu(
        build,
        work / "fmu",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )
    return SimpleNamespace(work=work, step=step, build=build, fmu=fmu)


@pytest.fixture(scope="module")
def cartpole(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    work = tmp_path_factory.mktemp("fmu-cartpole")
    step = discrete_step(cartpole_lqr.controller(20.0), input_shapes=((4,),))
    build = build_function(
        step, target="host", out_dir=work / "build", name="cartpole_ctl"
    )
    fmu = export_fmu(
        build,
        work / "fmu",
        input_names=("x",),
        output_names=("force",),
        period_s=cartpole_lqr.DT,
    )
    return SimpleNamespace(work=work, step=step, build=build, fmu=fmu)


class _Slave:
    """An FMPy co-simulation slave of an FMU, instantiated and initialised."""

    def __init__(self, path: Path, unzipped: Path | None = None) -> None:
        self.md = read_model_description(str(path), validate=True)
        directory = unzipped or Path(fmpy.extract(str(path)))
        self.slave = FMU2Slave(
            guid=self.md.guid,
            unzipDirectory=str(directory),
            modelIdentifier=self.md.coSimulation.modelIdentifier,
            instanceName="recipient",
        )
        self.vr = {v.name: v.valueReference for v in self.md.modelVariables}
        self.slave.instantiate()
        self.slave.setupExperiment(startTime=0.0)
        self.slave.enterInitializationMode()
        self.slave.exitInitializationMode()

    def close(self) -> None:
        self.slave.terminate()
        self.slave.freeInstance()


def _motor_step(speed: float, voltage: float) -> float:
    """The motor over one period with the voltage held (exact ZOH)."""
    decay = math.exp(MOTOR_A * DT)
    return decay * speed + (decay - 1.0) / MOTOR_A * MOTOR_B * voltage


def _closed_loop(controller: Any) -> tuple[np.ndarray, np.ndarray]:
    """A master's loop: the controller's voltage drives the motor, the motor's
    speed feeds back; ``controller(reference, speed) -> voltage`` is one step."""
    speed, speeds, volts = 0.0, [], []
    for _ in range(N):
        voltage = controller(REFERENCE, speed)
        speeds.append(speed)
        volts.append(voltage)
        speed = _motor_step(speed, voltage)
    return np.asarray(speeds), np.asarray(volts)


def _fmu_controller(slave: _Slave) -> Any:
    """One sample: set the inputs, read the output, step to the next sample."""
    vr, t = slave.vr, [0.0]

    def step(reference: float, speed: float) -> float:
        slave.slave.setReal([vr["reference"], vr["speed"]], [reference, speed])
        voltage = float(slave.slave.getReal([vr["voltage"]])[0])
        slave.slave.doStep(currentCommunicationPoint=t[0], communicationStepSize=DT)
        t[0] += DT
        return voltage

    return step


def _build_controller(build: Any, step: Any) -> Any:
    lib_fn, state = build.load(), [np.asarray(step.initial_state)]

    def ctl(reference: float, speed: float) -> float:
        nxt, voltage = lib_fn(state[0], reference, speed)
        state[0] = nxt
        return float(np.asarray(voltage).ravel()[0])

    return ctl


def _parity(want: np.ndarray, got: np.ndarray) -> None:
    report = compare(
        {"actuator_torque": np.asarray(want).reshape(len(want), -1)},
        {"actuator_torque": np.asarray(got).reshape(len(got), -1)},
        target_family=current_host_target().family,
        dtype="float64",
    )
    assert report.overall_passed, report


def test_dc_motor_pi_fmu_runs_in_fmpy_step_locked_to_the_build(speed) -> None:
    assert validate_fmu(str(speed.fmu.path)) == []
    slave = _Slave(speed.fmu.path)
    try:
        fmu_speed, fmu_volts = _closed_loop(_fmu_controller(slave))
    finally:
        slave.close()
    build_speed, build_volts = _closed_loop(_build_controller(speed.build, speed.step))
    assert np.max(np.abs(build_volts)) == pytest.approx(12.0)  # the limit is hit
    assert abs(build_speed[-1] - REFERENCE) < 1.0  # and the loop settles
    _parity(build_volts, fmu_volts)
    _parity(build_speed, fmu_speed)
    np.testing.assert_array_equal(fmu_volts, build_volts)  # the same C, bit for bit


def test_cartpole_lqr_fmu_runs_under_fmpys_stock_master_step_locked(
    cartpole,
) -> None:
    assert validate_fmu(str(cartpole.fmu.path)) == []
    states, _ = cartpole_lqr.closed_loop(20.0, np.array([0.0, 0.2, 0.0, 0.0]), 3.0)
    signal = np.zeros(
        len(states),
        dtype=[("time", float)] + [(f"x[{k}]", float) for k in (1, 2, 3, 4)],
    )
    signal["time"] = np.arange(len(states)) * cartpole_lqr.DT
    for k in range(4):
        signal[f"x[{k + 1}]"] = states[:, k]
    result = simulate_fmu(
        str(cartpole.fmu.path),
        input=signal,
        stop_time=(len(states) - 1) * cartpole_lqr.DT,
        output=["force[1]"],
    )
    force = np.asarray(result["force[1]"])
    _, (want,) = cartpole.build.load().run_steps(
        cartpole.step.initial_state, [(row,) for row in states]
    )
    want = want.reshape(-1)
    assert np.max(np.abs(want)) > 1.0  # the controller acts
    # FMPy sets x[n], steps, then records with x[n] still set: for this
    # stateless law, step n's force (and at t[0], the initial sample's)
    assert len(force) == len(states)
    _parity(want[:1], force[:1])
    _parity(want[:-1], force[1:])
    np.testing.assert_array_equal(force[1:], want[:-1])


def _members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as fmu:
        return {name: fmu.read(name) for name in fmu.namelist()}


def _exported(binary: Path) -> list[str]:
    argv = (
        ["nm", "-gU", str(binary)]
        if sys.platform == "darwin"
        else ["nm", "-D", "--defined-only", str(binary)]
    )
    done = subprocess.run(argv, capture_output=True, text=True, check=True)
    names = [line.split()[-1] for line in done.stdout.splitlines() if line.strip()]
    return [n[1:] if sys.platform == "darwin" else n for n in names]


def test_default_fmu_holds_no_source_no_model_document_and_no_python(
    speed, tmp_path: Path
) -> None:
    members = _members(speed.fmu.path)
    binary = f"binaries/{PLATFORM}/speed_pi{SUFFIX}"
    assert sorted(members) == [binary, "modelDescription.xml"]
    assert speed.fmu.members == tuple(sorted(members))
    for name, data in members.items():
        assert BLOCK.encode() not in data, name  # no internal block name
        assert b"python" not in data.lower(), name
    description = members["modelDescription.xml"].decode()
    assert "<SourceFiles>" not in description
    # the interface, and only it: inputs, the output, its period and units
    md = read_model_description(str(speed.fmu.path), validate=True)
    assert [
        (v.name, v.causality, v.variability, v.unit) for v in md.modelVariables
    ] == [
        ("reference", "input", "continuous", None),
        ("speed", "input", "continuous", None),
        ("voltage", "output", "discrete", "V"),
    ]
    assert [v.start for v in md.modelVariables[:2]] == ["0.0", "0.0"]
    assert md.defaultExperiment.stepSize == str(DT)
    assert md.coSimulation.canHandleVariableCommunicationStepSize is False
    if shutil.which("nm") is not None:
        (tmp_path / "lib").write_bytes(members[binary])
        exported = _exported(tmp_path / "lib")
        assert exported and all(n.startswith("fmi2") for n in exported), exported
        assert "fmi2DoStep" in exported


def test_fmu_with_sources_ships_the_c_it_was_compiled_from(
    speed, tmp_path: Path
) -> None:
    fmu = export_fmu(
        speed.build,
        tmp_path / "with-sources",
        input_names=("reference", "speed"),
        output_names=("voltage",),
        sources=True,
    )
    members = _members(fmu.path)
    sources = sorted(m for m in members if m.startswith("sources/"))
    assert sources == [
        "sources/fmi2_wrapper.c",
        "sources/speed_pi.c",
        "sources/speed_pi.h",
        "sources/speed_pi/speed_pi.h",
        "sources/speed_pi_api.c",
    ]
    assert members["sources/speed_pi.c"] == speed.build.c_path.read_bytes()
    md = read_model_description(str(fmu.path), validate=True)
    (listed,) = md.buildConfigurations[0].sourceFileSets
    assert sorted(listed.sourceFiles) == [
        "fmi2_wrapper.c",
        "speed_pi.c",
        "speed_pi_api.c",
    ]
    # the sources are complete: a binary rebuilt from them runs the same steps
    unzipped = tmp_path / "unzipped"
    with zipfile.ZipFile(fmu.path) as z:
        z.extractall(unzipped)
    rebuilt = unzipped / "binaries" / PLATFORM / f"speed_pi{SUFFIX}"
    rebuilt.unlink()
    done = subprocess.run(
        [
            "cc",
            "-O2",
            "-std=c99",
            "-fPIC",
            "-shared",
            *(str(unzipped / "sources" / f) for f in listed.sourceFiles),
            "-o",
            str(rebuilt),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert ctypes.CDLL(str(rebuilt)).fmi2GetVersion  # it exports the FMI API
    slave = _Slave(fmu.path, unzipped=unzipped)
    try:
        _, volts = _closed_loop(_fmu_controller(slave))
    finally:
        slave.close()
    _, want = _closed_loop(_build_controller(speed.build, speed.step))
    _parity(want, volts)


def test_fmu_hash_is_in_its_manifest_chained_to_the_build(speed, capsys) -> None:
    fmu = speed.fmu
    data = json.loads(fmu.manifest_path.read_text())
    assert (
        data["artifact_content_hash"]
        == blake3.blake3(fmu.path.read_bytes()).hexdigest()
    )
    # the chain: the FMU's source is the step build's manifest
    assert fmu.manifest.source_attestation_handle == speed.build.manifest.content_hash()
    assert fmu.manifest.target_profile_hash == speed.build.target.hash
    compiler = speed.build.target.toolchain.name
    assert fmu.manifest.toolchain_versions == {
        compiler: speed.build.manifest.toolchain_versions[compiler],
        "fmi": "2.0",
    }
    assert verify_cli(fmu.manifest_path, None, fmu.path) == 0
    assert json.loads(capsys.readouterr().out)["artifact_hash_matches"] is True


def test_same_build_inputs_give_the_same_fmu_bytes(speed, tmp_path: Path) -> None:
    again = build_function(
        _speed_step(), target="host", out_dir=tmp_path / "elsewhere", name="speed_pi"
    )
    fmu = export_fmu(
        again,
        tmp_path / "fmu",
        input_names=("reference", "speed"),
        output_names=("voltage",),
    )
    assert fmu.path.read_bytes() == speed.fmu.path.read_bytes()
    assert fmu.manifest.content_hash() == speed.fmu.manifest.content_hash()
    assert str(tmp_path).encode() not in fmu.path.read_bytes()


def test_a_discrete_jaxonomy_system_exports_in_one_call(tmp_path: Path) -> None:
    fmu = export_fmu(
        _speed_step().system,
        tmp_path / "one-call",
        input_shapes=((), ()),
        name="speed_pi",
        output_names=("voltage",),
    )
    md = read_model_description(str(fmu.path), validate=True)
    # the inputs keep the block's port names
    assert [v.name for v in md.modelVariables] == ["r", "y", "voltage"]
    assert (tmp_path / "one-call" / "build" / "manifest.json").is_file()


def test_fmu_steps_only_by_whole_periods(speed, capfd) -> None:
    slave = _Slave(speed.fmu.path)
    vr = slave.vr
    try:
        slave.slave.setReal([vr["reference"], vr["speed"]], [REFERENCE, 5.0])
        with pytest.raises(FMICallException, match="fmi2DoStep failed"):
            slave.slave.doStep(
                currentCommunicationPoint=0.0, communicationStepSize=1.5 * DT
            )
        assert "is not a whole number of the period 0.001 s" in capfd.readouterr().out
        first = slave.slave.getReal([vr["voltage"]])[0]
        # three periods in one call: three of the build's steps, the inputs held
        slave.slave.doStep(currentCommunicationPoint=0.0, communicationStepSize=3 * DT)
        fourth = slave.slave.getReal([vr["voltage"]])[0]
    finally:
        slave.close()
    _, (want,) = speed.build.load().run_steps(
        speed.step.initial_state, [(REFERENCE, 5.0)] * 4
    )
    assert (first, fourth) == (float(want[0]), float(want[3]))


def test_fmu_refuses_a_build_for_another_target_and_a_used_directory(
    speed, tmp_path: Path
) -> None:
    with pytest.raises(TargetError, match="not an empty directory"):
        export_fmu(speed.build, speed.build.c_path.parent)
    other = dataclasses.replace(speed.build, target=PI5)
    with pytest.raises(TargetError, match="target='host'"):
        export_fmu(other, tmp_path / "pi5")


def test_two_binaries_for_64_bit_linux_are_refused_by_name(
    speed, tmp_path: Path
) -> None:
    """FMI 2.0 has one folder for 64-bit Linux, ``binaries/linux64``, for any
    instruction set: an FMU cannot carry both an x86_64 and an aarch64 Linux
    binary, and asking for both is refused before anything is compiled."""
    with pytest.raises(TargetError, match="binaries/linux64"):
        export_fmu(
            speed.build, tmp_path / "both", platforms=("linux64", "aarch64-linux")
        )
    assert not (tmp_path / "both").exists() or not any((tmp_path / "both").iterdir())
