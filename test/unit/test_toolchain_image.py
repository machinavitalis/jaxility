# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A cross toolchain run from a local container image.

Arm publishes no ``aarch64-none-linux-gnu-gcc`` for macOS on Apple silicon,
so a Pi 5 build of a lowered function stops there unless the pinned compiler
is reachable. ``JAXILITY_TOOLCHAIN_IMAGE`` names a local image that holds it
(``docker/cross-aarch64.Dockerfile`` builds one): a target whose compiler is
not on ``PATH`` is then detected, version-checked and compiled inside that
image, never pulled, and the manifest records the image beside the compiler's
version. The same image runs :func:`jaxility.bench.bench_step` on such a
build, and :meth:`jaxility.FunctionBuild.run_steps` steps it sample by sample
for parity against the host build: an arm64 Linux container on the build
host, which is not the target.

The tests that need Docker and the image skip without them; nothing is
downloaded.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from jaxility import build_function
from jaxility.bench import bench_step
from jaxility.builder_cross import verify_toolchain_installed
from jaxility.errors import TargetError, ToolchainError
from jaxility.targets import PI5

IMAGE = "jaxility-cross-aarch64"
COMPILER = PI5.toolchain.detect_command[0]


def _pi(x, e):
    return x + 0.003 * e, 0.8 * e + x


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


needs_image = pytest.mark.skipif(
    shutil.which(COMPILER) is not None or not _have_image(IMAGE),
    reason=f"needs Docker with the local {IMAGE!r} image, and {COMPILER} not on PATH",
)


@pytest.mark.unit
@pytest.mark.skipif(shutil.which(COMPILER) is not None, reason=f"{COMPILER} on PATH")
def test_a_missing_compiler_names_the_image_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("JAXILITY_TOOLCHAIN_IMAGE", raising=False)
    with pytest.raises(ToolchainError) as info:
        verify_toolchain_installed(PI5)
    message = str(info.value)
    assert COMPILER in message and "15.2.1" in message
    assert "JAXILITY_TOOLCHAIN_IMAGE" in message


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("docker") is None, reason="no docker")
@pytest.mark.skipif(shutil.which(COMPILER) is not None, reason=f"{COMPILER} on PATH")
def test_an_image_that_is_not_here_is_named_and_not_pulled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    absent = "jaxility-no-such-toolchain-image:never"
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", absent)
    with pytest.raises(ToolchainError) as info:
        verify_toolchain_installed(PI5)
    assert absent in str(info.value)
    assert "docker build" in str(info.value)
    assert not _have_image(absent)


@pytest.mark.unit
@needs_image
def test_a_pi5_build_compiles_in_the_image_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", IMAGE)
    assert verify_toolchain_installed(PI5) == PI5.toolchain.version
    first = build_function(
        _pi, in_shapes=((), ()), name="pi_step", target="pi5", out_dir=tmp_path / "a"
    )
    second = build_function(
        _pi, in_shapes=((), ()), name="pi_step", target="pi5", out_dir=tmp_path / "b"
    )
    head = first.artifact_path.read_bytes()[:20]
    assert head[:4] == b"\x7fELF"
    assert int.from_bytes(head[18:20], "little") == 183  # EM_AARCH64
    versions = first.manifest.toolchain_versions
    assert versions[COMPILER] == "15.2.1"
    image = versions[f"toolchain-image:{COMPILER}"]
    assert image.startswith(f"{IMAGE}@sha256:")
    # the same inputs give the same bytes and the same manifest
    assert first.artifact_path.read_bytes() == second.artifact_path.read_bytes()
    assert first.manifest.content_hash() == second.manifest.content_hash()


@pytest.mark.unit
@needs_image
def test_a_pi5_build_is_timed_in_the_image_and_says_where(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jaxility import lowering

    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05, ki=0.5, kd=0.0, dt=1e-3, output_min=-12.0, output_max=12.0,
        anti_windup_method="back_calc", anti_windup_gain=0.1, name="speed_pi",
    )  # fmt: skip
    step = lowering.discrete_step(pid, input_shapes=((), ()))
    inputs = [(40.0, 40.0 * (1.0 - np.exp(-k / 500.0))) for k in range(50)]
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", IMAGE)
    arm = build_function(step, name="speed_pi", target="pi5", out_dir=tmp_path / "a")
    host = build_function(step, name="speed_pi", target="host", out_dir=tmp_path / "h")
    kw = dict(n_steps=200, passes=3, n_warmup=10, inputs=inputs)
    record = bench_step(arm, work_dir=tmp_path / "bench_a", **kw)
    on_host = bench_step(host, work_dir=tmp_path / "bench_h", **kw)

    assert record.runner_label == f"container:{IMAGE}"
    assert record.target_name == "pi5"
    assert record.solve.count == 3 and record.solve.min_ns > 0
    assert on_host.runner_label == "local"
    # the cross-built bytes end the loop on the host build's state
    ends = [
        np.asarray(json.loads((tmp_path / d / "bench.json").read_text())["final_state"])
        for d in ("bench_a", "bench_h")
    ]
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-12, atol=1e-12)


def _speed_pi() -> object:
    from jaxility import lowering

    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05, ki=0.5, kd=0.0, dt=1e-3, output_min=-12.0, output_max=12.0,
        anti_windup_method="back_calc", anti_windup_gain=0.1, name="speed_pi",
    )  # fmt: skip
    return lowering.discrete_step(pid, input_shapes=((), ()))


@pytest.mark.unit
@needs_image
def test_a_pi5_build_is_stepped_in_the_image_as_the_host_build_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = _speed_pi()
    # a rise to 44 rad/s against 40, then a drop that saturates the output
    speed = [44.3 * (1.0 - np.exp(-k / 500.0)) for k in range(1500)]
    speed += [-400.0] * 300
    inputs = [(40.0, y) for y in speed]
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", IMAGE)
    arm = build_function(step, name="speed_pi", target="pi5", out_dir=tmp_path / "a")
    host = build_function(step, name="speed_pi", target="host", out_dir=tmp_path / "h")
    states, (volts,) = arm.run_steps(
        step.initial_state, inputs, work_dir=tmp_path / "run"
    )
    host_states, (host_volts,) = host.run_steps(step.initial_state, inputs)

    assert states.shape == host_states.shape == (len(inputs) + 1, 3)
    assert volts.shape == host_volts.shape == (len(inputs),)
    np.testing.assert_array_equal(states[0], step.initial_state)
    # the cross-built bytes give the host build's numbers, step by step
    np.testing.assert_allclose(states, host_states, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(volts, host_volts, rtol=1e-12, atol=1e-12)
    assert volts.max() == 12.0  # the output limit was reached
    # the program ran from the build's own shared object
    assert (tmp_path / "run" / "speed_pi_steps.c").is_file()
    assert arm.artifact_path.suffix == ".so"


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("arm-none-eabi-gcc") is None, reason="no Arm GCC")
def test_a_bare_metal_build_is_not_stepped_here(tmp_path: Path) -> None:
    build = build_function(
        _pi, in_shapes=((), ()), name="pi_step", target="cortex-m4", out_dir=tmp_path
    )
    with pytest.raises(TargetError) as info:
        build.run_steps(0.0, [1.0, 2.0])
    assert "cortex-m4" in str(info.value)
    assert "JAXILITY_TOOLCHAIN_IMAGE" in str(info.value)


@pytest.mark.unit
@pytest.mark.slow
@needs_image
def test_a_pi5_ocp_controller_builds_in_one_call_in_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("acados_template")
    from jaxility import build
    from jaxility.acados_env import ensure_acados
    from jaxility.cli import main

    root = ensure_acados()
    # what acados' configure writes into its source tree, which a host
    # install reads: the image's build works on a copy
    watched = [
        root / "lib" / "link_libs.json",
        root / "external" / "blasfeo" / "include" / "blasfeo_target.h",
    ]
    before = {p: p.read_bytes() for p in watched if p.exists()}
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", IMAGE)
    kw = dict(target="pi5", template="lqr", build_timestamp_utc=1)
    bundle = build("cartpole", work_dir=tmp_path / "b", **kw)
    again = build("cartpole", work_dir=tmp_path / "elsewhere", **kw)
    so = bundle.shared_library_path
    head = so.read_bytes()[:20]
    assert head[:4] == b"\x7fELF"
    assert int.from_bytes(head[18:20], "little") == 183  # EM_AARCH64
    versions = bundle.manifest.toolchain_versions
    assert versions[COMPILER] == "15.2.1"
    assert versions[f"toolchain-image:{COMPILER}"].startswith(f"{IMAGE}@sha256:")
    archives = {k for k in versions if k.startswith("dep-archive:")}
    assert archives == {f"dep-archive:lib{n}.a" for n in ("acados", "hpipm", "blasfeo")}
    assert {p: p.read_bytes() for p in watched if p.exists()} == before
    # the same inputs in another directory give the same bytes and manifest
    assert so.read_bytes() == again.shared_library_path.read_bytes()
    assert bundle.manifest.content_hash() == again.manifest.content_hash()
    assert bundle.manifest_path is not None
    artifact = str(bundle.shared_library_path)
    assert main(["verify", str(bundle.manifest_path), "--artifact", artifact]) == 0
