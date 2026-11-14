# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Generated controllers as code that drops into existing firmware.

A controller built with :func:`jaxility.build_function` from a
:func:`~jaxility.lowering.discrete_step` is packaged three ways behind one C
API (``<name>_init``, ``<name>_step``, ``<name>_reset``):

* a CMake package with a sample host project: built here with plain CMake,
  installed, found with ``find_package`` and run step-locked; its outputs
  match the model within the host ``float64`` parity row the
  software-in-the-loop check uses;
* a ROS 2 ``ament_cmake`` package and a PX4 module, generated from a topic
  map the user writes; their mappings are checked here, field by field. They
  are not built: this host has no ROS 2 or PX4 toolchain.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import blake3
import jax
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import TargetError
from jaxility.firmware import (
    export_host_package,
    export_px4_module,
    export_ros2_package,
    load_topic_map,
)
from jaxility.lowering import discrete_step
from jaxility.targets import current_host_target
from jaxility.testing import compare

jaxonomy = pytest.importorskip("jaxonomy")

jax.config.update("jax_enable_x64", True)

DT = 1e-3
N = 400
NAMES: dict[str, Any] = {
    "name": "speed_ctl",
    "input_names": ("reference", "speed"),
    "output_names": ("voltage",),
}
ROS_MAP = {
    "inputs": {
        "reference": {
            "topic": "/speed/setpoint",
            "type": "std_msgs/msg/Float64",
            "field": "data",
        },
        "speed": {
            "topic": "/motor/odom",
            "type": "geometry_msgs/msg/TwistStamped",
            "fields": ["twist.angular.z"],
        },
    },
    "outputs": {
        "voltage": {
            "topic": "/motor/voltage",
            "type": "std_msgs/msg/Float64",
            "field": "data",
        }
    },
}
PX4_MAP = {
    "rate_hz": 500,
    "inputs": {
        "reference": {"value": 30.0},
        "speed": {
            "topic": "esc_status",
            "field": "esc[0].esc_rpm",
            "scale": 2 * math.pi / 60,  # rpm to rad/s
        },
    },
    "outputs": {
        # volts to the normalised motor command
        "voltage": {"topic": "actuator_motors", "field": "control[0]", "scale": 1 / 12}
    },
}


def _step() -> Any:
    pid = jaxonomy.library.PIDController2DOF(
        kp=2.0,
        ki=6.0,
        kd=0.0,
        dt=DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.1 / 6.0,
        name="controller",
    )
    return discrete_step(pid, input_shapes=((), ()))


def _inputs() -> np.ndarray:
    t = np.arange(N) * DT
    reference = np.where(t >= 0.05, 60.0, 0.0)  # a step the 12 V limit clips
    speed = 40.0 * (1.0 - np.exp(-t / 0.08)) + 3.0 * np.sin(2 * np.pi * 25.0 * t)
    return np.stack([reference, speed], axis=1)


def _model_voltage(step: Any, inputs: np.ndarray) -> np.ndarray:
    fn = jax.jit(step.fn)
    x, out = np.asarray(step.initial_state), []
    for reference, speed in inputs:
        x_next, u = fn(x, reference, speed)
        out.append(float(u))
        x = np.asarray(x_next)
    return np.asarray(out)


def _cmake(*argv: str, cwd: Path | None = None) -> None:
    done = subprocess.run(
        ["cmake", *argv], capture_output=True, text=True, timeout=300, cwd=cwd
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    if shutil.which("cc") is None:
        pytest.skip("no host C compiler")
    work = tmp_path_factory.mktemp("firmware")
    step = _step()
    build = build_function(
        step, target="host", out_dir=work / "build", name="speed_step"
    )
    return SimpleNamespace(work=work, step=step, build=build)


@pytest.fixture(scope="module")
def host_project(built: SimpleNamespace) -> SimpleNamespace:
    if shutil.which("cmake") is None:
        pytest.skip("no cmake on this host")
    work = built.work
    pkg = export_host_package(built.build, work / "pkg", **NAMES)
    _cmake("-S", str(pkg.root), "-B", str(work / "pkg-build"))
    _cmake("--build", str(work / "pkg-build"))
    _cmake("--install", str(work / "pkg-build"), "--prefix", str(work / "prefix"))
    _cmake(
        "-S",
        str(pkg.root / "example"),
        "-B",
        str(work / "host-build"),
        f"-DCMAKE_PREFIX_PATH={work / 'prefix'}",
    )
    _cmake("--build", str(work / "host-build"))
    exe = work / "host-build" / "speed_ctl_host"
    assert exe.is_file()
    return SimpleNamespace(pkg=pkg, exe=exe, prefix=work / "prefix")


def _run_host(exe: Path, inputs: np.ndarray, tmp: Path, *flags: str) -> np.ndarray:
    tmp.mkdir(parents=True, exist_ok=True)
    inputs.astype("<f8").tofile(tmp / "in.bin")
    done = subprocess.run(
        [str(exe), str(tmp / "in.bin"), str(tmp / "out.bin"), *flags],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"{len(inputs)} steps"
    return np.fromfile(tmp / "out.bin", dtype="<f8")


@pytest.mark.unit
def test_host_project_builds_with_cmake_and_matches_the_model_step_locked(
    built, host_project, tmp_path: Path
) -> None:
    inputs = _inputs()
    voltage = _run_host(host_project.exe, inputs, tmp_path)
    want = _model_voltage(built.step, inputs)
    assert voltage.shape == want.shape == (N,)
    assert np.max(np.abs(want)) == pytest.approx(12.0)  # the limit is exercised
    report = compare(
        {"actuator_torque": want[:, None]},
        {"actuator_torque": voltage[:, None]},
        target_family=current_host_target().family,
        dtype="float64",
    )
    assert report.overall_passed, report
    # and it is the same code the build attests: the SIL lane's library agrees
    _, (sil,) = built.build.load().run_steps(
        built.step.initial_state, [tuple(row) for row in inputs]
    )
    np.testing.assert_allclose(voltage, sil.ravel(), rtol=1e-9, atol=1e-10)


@pytest.mark.unit
def test_host_project_paced_runs_at_the_controller_rate(
    host_project, tmp_path: Path
) -> None:
    inputs = _inputs()[:50]
    start = time.monotonic()
    paced = _run_host(host_project.exe, inputs, tmp_path / "paced", "--paced")
    elapsed = time.monotonic() - start
    assert elapsed >= 0.9 * len(inputs) * DT  # a sleep is never shorter
    np.testing.assert_array_equal(paced, _run_host(host_project.exe, inputs, tmp_path))


@pytest.mark.unit
def test_host_package_documents_init_step_reset_and_reset_restores_the_state(
    built, host_project, tmp_path: Path
) -> None:
    header = host_project.pkg.header.read_text()
    for symbol in (
        "int speed_ctl_init(speed_ctl_t *ctl);",
        "int speed_ctl_step(speed_ctl_t *ctl, const double reference[1], "
        "const double speed[1], double voltage[1]);",
        "void speed_ctl_reset(speed_ctl_t *ctl);",
        "#define SPEED_CTL_PERIOD_S (0.001)",
    ):
        assert symbol in header, symbol
    assert "/** One sample" in header and "/** Set the state" in header
    (tmp_path / "reset.c").write_text(
        """
#include <string.h>
#include "speed_ctl/speed_ctl.h"
int main(void) {
  speed_ctl_t ctl; double first[1], again[1], r[1] = {60.0}, y[1] = {3.0};
  double initial[SPEED_CTL_STATE_SIZE > 0 ? SPEED_CTL_STATE_SIZE : 1];
  speed_ctl_init(&ctl);
  memcpy(initial, ctl.state, sizeof initial);
  speed_ctl_step(&ctl, r, y, first);
  for (int k = 0; k < 20; k++) speed_ctl_step(&ctl, r, y, again);
  if (memcmp(initial, ctl.state, sizeof initial) == 0) return 1;  /* it moved */
  speed_ctl_reset(&ctl);
  if (memcmp(initial, ctl.state, sizeof initial) != 0) return 2;
  speed_ctl_step(&ctl, r, y, again);
  return first[0] == again[0] ? 0 : 3;
}
"""
    )
    lib = next((host_project.prefix / "lib").glob("libspeed_ctl.a"))
    done = subprocess.run(
        [
            "cc",
            "-std=c99",
            str(tmp_path / "reset.c"),
            f"-I{host_project.prefix / 'include'}",
            str(lib),
            "-lm",
            "-o",
            str(tmp_path / "reset"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert subprocess.run([str(tmp_path / "reset")], timeout=30).returncode == 0


@pytest.mark.unit
def test_host_package_carries_the_attested_c_its_manifest_and_a_lock(
    built, host_project
) -> None:
    root = host_project.pkg.root
    assert (root / "src/speed_step.c").read_bytes() == built.build.c_path.read_bytes()
    assert (root / "manifest.json").read_bytes() == (
        built.build.manifest_path.read_bytes()
    )
    lock = json.loads((root / "jaxility.lock.json").read_text())["files"]
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.name != "jaxility.lock.json"
    }
    assert set(lock) == on_disk
    for rel, digest in lock.items():
        assert blake3.blake3((root / rel).read_bytes()).hexdigest() == digest
    banner = built.build.manifest.content_hash().hex()
    assert banner in (root / "src/speed_ctl_api.c").read_text()


@pytest.mark.unit
def test_ros2_package_maps_each_topic_field_to_its_signal(
    built, tmp_path: Path
) -> None:
    (tmp_path / "topics.json").write_text(json.dumps(ROS_MAP))
    pkg = export_ros2_package(
        built.build, tmp_path / "ros", topics=tmp_path / "topics.json", **NAMES
    )
    root = pkg.root
    xml = (root / "package.xml").read_text()
    assert "<name>speed_ctl</name>" in xml
    assert "<build_type>ament_cmake</build_type>" in xml
    assert re.findall(r"<depend>([a-z_]+)</depend>", xml) == [
        "rclcpp",
        "geometry_msgs",
        "std_msgs",
    ]
    cmake = (root / "CMakeLists.txt").read_text()
    assert "find_package(ament_cmake REQUIRED)" in cmake
    assert "add_executable(speed_ctl_node src/speed_ctl_node.cpp)" in cmake
    assert "ament_package()" in cmake
    node = (root / "src/speed_ctl_node.cpp").read_text()
    assert '#include "std_msgs/msg/float64.hpp"' in node
    assert '#include "geometry_msgs/msg/twist_stamped.hpp"' in node
    assert 'create_subscription<std_msgs::msg::Float64>("/speed/setpoint", 10,' in node
    assert "in_reference_[0] = static_cast<double>(msg->data);" in node
    assert (
        'create_subscription<geometry_msgs::msg::TwistStamped>("/motor/odom", 10,'
        in node
    )
    assert "in_speed_[0] = static_cast<double>(msg->twist.angular.z);" in node
    assert 'create_publisher<std_msgs::msg::Float64>("/motor/voltage", 10);' in node
    assert "msg_0.data = static_cast<" in node and "(out_voltage[0]);" in node
    assert "speed_ctl_step(&ctl_, in_reference_, in_speed_, out_voltage)" in node
    assert "std::chrono::nanoseconds(1000000)" in node  # the controller's 1 kHz
    assert json.loads((root / "config/topics.json").read_text()) == {
        "inputs": {
            "reference": {
                "topic": "/speed/setpoint",
                "type": "std_msgs/msg/Float64",
                "fields": ["data"],
            },
            "speed": {
                "topic": "/motor/odom",
                "type": "geometry_msgs/msg/TwistStamped",
                "fields": ["twist.angular.z"],
            },
        },
        "outputs": {
            "voltage": {
                "topic": "/motor/voltage",
                "type": "std_msgs/msg/Float64",
                "fields": ["data"],
            }
        },
    }
    # the controller library inside is the host package's, byte for byte
    assert (root / "src/speed_step.c").read_bytes() == built.build.c_path.read_bytes()


@pytest.mark.unit
def test_px4_module_maps_each_uorb_field_to_its_signal(built, tmp_path: Path) -> None:
    pkg = export_px4_module(built.build, tmp_path / "px4", topics=PX4_MAP, **NAMES)
    root = pkg.root
    hpp = (root / "speed_ctl_module.hpp").read_text()
    cpp = (root / "speed_ctl_module.cpp").read_text()
    assert "#include <uORB/topics/esc_status.h>" in hpp
    assert "#include <uORB/topics/actuator_motors.h>" in hpp
    assert "uORB::Subscription _sub_esc_status{ORB_ID(esc_status)};" in hpp
    assert (
        "uORB::Publication<actuator_motors_s> _pub_actuator_motors"
        "{ORB_ID(actuator_motors)};" in hpp
    )
    assert "double _in_reference[1]{30.0};" in hpp  # the constant input
    assert "public px4::ScheduledWorkItem" in hpp
    assert (
        f"_in_speed[0] = {2 * math.pi / 60!r} * "
        "static_cast<double>(msg.esc[0].esc_rpm);" in cpp
    )
    assert "msg.control[0] = static_cast<" in cpp
    assert f"({1 / 12!r} * out_voltage[0]);" in cpp
    assert json.loads((root / "topics.json").read_text())["outputs"] == {
        "voltage": {
            "topic": "actuator_motors",
            "fields": ["control[0]"],
            "scale": 1 / 12,
        }
    }
    assert "msg.timestamp = hrt_absolute_time();" in cpp
    assert "ScheduleOnInterval(2000);" in cpp  # rate_hz 500 from the map
    assert 'extern "C" __EXPORT int speed_ctl_main(int argc, char *argv[])' in cpp
    cmake = (root / "CMakeLists.txt").read_text()
    assert "MODULE modules__speed_ctl" in cmake and "MAIN speed_ctl" in cmake
    assert "menuconfig MODULES_SPEED_CTL" in (root / "Kconfig").read_text()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda m: m["inputs"].pop("speed"), r"speed.*unmapped"),
        (lambda m: m["inputs"].update(torque={"value": 1.0}), "torque"),
        (
            lambda m: m["inputs"]["reference"].update(field="data; rm"),
            "field",
        ),
        (
            lambda m: m["inputs"]["speed"].update(fields=["a", "b"]),
            "1 elements",
        ),
        (
            lambda m: m["outputs"]["voltage"].update(type="Float64"),
            "message type",
        ),
        (lambda m: m["inputs"]["speed"].update(scale=0), "scale"),
    ],
    ids=["unmapped", "unknown-signal", "bad-field", "width", "bad-type", "scale"],
)
def test_a_topic_map_is_refused_with_what_is_wrong(
    built, tmp_path: Path, change, match: str
) -> None:
    bad = json.loads(json.dumps(ROS_MAP))
    change(bad)
    with pytest.raises(TargetError, match=match):
        export_ros2_package(built.build, tmp_path / "ros", topics=bad, **NAMES)


@pytest.mark.unit
def test_a_px4_map_needs_uorb_topic_names(tmp_path: Path) -> None:
    with pytest.raises(TargetError, match="uORB topic"):
        load_topic_map(
            {"inputs": {"speed": {"topic": "/motor/speed", "field": "x"}}},
            middleware="px4",
        )


@pytest.mark.unit
def test_a_build_without_its_step_is_refused(built, tmp_path: Path) -> None:
    plain = build_function(
        lambda e: 2.0 * e, target="host", out_dir=tmp_path / "b", in_shapes=((),)
    )
    with pytest.raises(TargetError, match="discrete_step"):
        export_host_package(plain, tmp_path / "pkg")


@pytest.mark.unit
def test_a_signal_name_the_c_would_reject_is_refused(built, tmp_path: Path) -> None:
    for bad in (("double", "speed"), ("reference", "status"), ("Reference", "speed")):
        with pytest.raises(TargetError, match="input_names"):
            export_host_package(
                built.build, tmp_path / "pkg", name="speed_ctl", input_names=bad
            )


@pytest.mark.unit
def test_a_package_named_after_its_kernel_compiles(built, tmp_path: Path) -> None:
    """The default name is the generated function's: the API's symbols, header
    and sources must not collide with CasADi's."""
    pkg = export_host_package(built.build, tmp_path / "pkg")
    assert pkg.name == "speed_step"
    (tmp_path / "use.c").write_text(
        '#include "speed_step/speed_step.h"\n'
        "int main(void) { speed_step_t c; double r[1] = {1.0}, y[1] = {0.0}, u[1];\n"
        "  speed_step_init(&c); return speed_step_step(&c, r, y, u); }\n"
    )
    root = pkg.root
    done = subprocess.run(
        [
            "cc",
            "-std=c99",
            "-Wall",
            "-Werror",
            f"-I{root / 'include'}",
            f"-I{root / 'src'}",
            str(tmp_path / "use.c"),
            str(root / "src/speed_step_api.c"),
            str(root / "src/speed_step.c"),
            "-lm",
            "-o",
            str(tmp_path / "use"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert subprocess.run([str(tmp_path / "use")], timeout=30).returncode == 0
