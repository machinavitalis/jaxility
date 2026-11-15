# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A lowered function's C is built and stepped on the host in one call.

``build_host`` turns a translated function (or a ``discrete_step``
controller) into compiled C loaded as a callable; ``build_function`` builds it
for any target and writes the manifest ``jaxility verify`` reads; and the
closed-loop host reference of a HIL comparison is
``jaxility.hil.ocp_closed_loop_reference``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function, build_host
from jaxility.lowering import discrete_step, translate

_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _pi(x, e):
    return x + 0.001 * 3.0 * e, 0.8 * e + x


@_CC
def test_build_host_returns_the_lowered_function_as_compiled_c(tmp_path: Path) -> None:
    cf = translate(_pi, in_shapes=((), ()), name="pi_step")
    host = build_host(cf, work_dir=tmp_path)
    assert host.c_path.read_text().count("#include") >= 1
    assert host.library_path.is_file()
    rng = np.random.default_rng(0)
    for x, e in rng.normal(size=(20, 2)) * 10:
        got = host(x, e)
        want = cf(x, e)
        for g, w in zip(got, want):
            assert g.shape == w.shape
            assert abs(float(g) - float(w)) <= 1e-15 * max(1.0, abs(float(w)))


@_CC
def test_compiled_discrete_controller_steps_like_its_jax_step(tmp_path: Path) -> None:
    lib = pytest.importorskip("jaxonomy.library")
    block = lib.PIDController2DOF(
        kp=2.0,
        ki=5.0,
        kd=0.0,
        dt=1e-3,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        name="pid",
    )
    step = discrete_step(block, input_shapes=((), ()))
    host = build_host(step, work_dir=tmp_path, name="pid_step")
    t = np.arange(300) * 1e-3
    inputs = [(float(np.sin(20 * k)), 0.0) for k in t]
    states, (u,) = host.run_steps(step.initial_state, inputs)
    x = jnp.asarray(step.initial_state)
    for k, (r, y) in enumerate(inputs):
        x, out = step.fn(x, jnp.asarray(r), jnp.asarray(y))
        assert abs(float(out) - float(u[k])) <= 1e-12, k
        assert np.allclose(np.asarray(x), states[k + 1], rtol=0, atol=1e-12)
    assert np.max(np.abs(u)) <= 12.0


@_CC
def test_build_function_writes_the_manifest_verify_reads(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    built = build_function(
        _pi, in_shapes=((), ()), name="pi_step", out_dir=tmp_path, build_timestamp_utc=1
    )
    assert built.manifest_path == tmp_path / "manifest.json"
    versions = built.manifest.toolchain_versions
    assert set(versions) == {built.target.toolchain.name, "casadi"}
    assert built.manifest.artifact_content_hash == built.artifact.content_hash
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["artifact_hash_matches"] is True


@_CC
def test_host_library_bytes_do_not_depend_on_its_build_directory(
    tmp_path: Path,
) -> None:
    """The same inputs built in two directories give the same bytes and hash.

    The library names itself by ``@rpath`` (macOS) or its ``SONAME`` (Linux),
    not by the path it was written to, and still loads wherever it is put.
    """
    import casadi

    dirs = (tmp_path / "first" / "nested" / "build", tmp_path / "b")
    builds = [
        build_function(
            _pi, in_shapes=((), ()), name="pi_step", out_dir=d, build_timestamp_utc=1
        )
        for d in dirs
    ]
    first, second = (b.artifact_path.read_bytes() for b in builds)
    assert first == second
    assert builds[0].manifest.content_hash() == builds[1].manifest.content_hash()
    assert builds[0].manifest_path.read_bytes() == builds[1].manifest_path.read_bytes()
    for d in (*dirs, tmp_path):
        assert str(d).encode() not in first
    elsewhere = tmp_path / "copied" / builds[0].artifact_path.name
    elsewhere.parent.mkdir()
    shutil.copyfile(builds[0].artifact_path, elsewhere)
    moved = casadi.external("pi_step", str(elsewhere))
    want = [float(v) for v in moved(0.5, -2.0)]
    assert np.allclose(want, _pi(0.5, -2.0), rtol=1e-15, atol=0)
    for build in builds:
        assert [float(v) for v in build.load()(0.5, -2.0)] == want


@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None, reason="arm-none-eabi-gcc required"
)
def test_build_function_for_cortex_m4_is_a_deterministic_arm_object(
    tmp_path: Path,
) -> None:
    builds = [
        build_function(
            _pi,
            in_shapes=((), ()),
            name="pi_step",
            target="cortex-m4",
            out_dir=tmp_path / f"b{i}",
            build_timestamp_utc=1,
        )
        for i in range(2)
    ]
    head = builds[0].artifact_path.read_bytes()[:20]
    assert head[:4] == b"\x7fELF" and head[4] == 1  # ELF32
    assert int.from_bytes(head[16:18], "little") == 1  # relocatable
    assert int.from_bytes(head[18:20], "little") == 40  # EM_ARM
    assert builds[0].manifest.toolchain_versions["arm-none-eabi-gcc"] == "15.2.1"
    assert builds[0].artifact.content_hash == builds[1].artifact.content_hash
    assert builds[0].manifest.content_hash() == builds[1].manifest.content_hash()
    includes = [
        ln
        for ln in builds[0].c_path.read_text().splitlines()
        if ln.startswith("#include")
    ]
    assert includes == ["#include <math.h>"]
    with pytest.raises(Exception, match="host build"):
        builds[0].load()


@pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None,
    reason="the pinned aarch64 toolchain is installed; this checks its absence",
)
def test_build_function_for_pi5_without_its_toolchain_names_it(tmp_path: Path) -> None:
    from jaxility.errors import ToolchainError

    with pytest.raises(ToolchainError, match="aarch64-none-linux-gnu-gcc.*15.2.1"):
        build_function(_pi, in_shapes=((), ()), target="pi5", out_dir=tmp_path)


def test_ocp_closed_loop_reference_is_the_hil_host_reference(tmp_path: Path) -> None:
    """The library reference matches the generated HIL binary step for step;
    a heavier pole planted in it is named at the first step it shows."""
    from jaxility.acados_env import resolve_acados_root

    if not (resolve_acados_root()[0] / "bin" / "t_renderer").exists():
        pytest.skip("acados with bin/t_renderer required")
    from jaxility.bench import cartpole as cp
    from jaxility.errors import EquivalenceError
    from jaxility.hil import (
        CARTPOLE_LQR_SCHEMA,
        CARTPOLE_LQR_TRACE,
        LocalRunner,
        build_controller_hil_binary,
        generate_controller_hil_source,
        ocp_closed_loop_reference,
        run_hil,
    )

    bundle = cp.build_cartpole_controller(tmp_path / "build")
    gen = bundle.shared_library_path.parent
    exe = build_controller_hil_binary(
        generated_code_dir=gen,
        model_name=cp.MODEL_NAME,
        source=generate_controller_hil_source(
            model_name=cp.MODEL_NAME,
            nx=cp.NX,
            nu=cp.NU,
            trace=CARTPOLE_LQR_TRACE,
            initial_state=cp.INITIAL_STATE,
        ),
        out_path=gen / "hil",
    )

    def reference(dynamics, seed):
        return ocp_closed_loop_reference(
            bundle.solver,
            dynamics,
            initial_state=cp.INITIAL_STATE,
            plant_dt=cp.PLANT_DT,
            n_steps=30,
            seed=seed,
        )

    for seed in (0, 3):
        report = run_hil(
            reference(cp.cartpole_dynamics, seed),
            LocalRunner(exe),
            target_family="cortex-a76",
            dtype="float64",
            schema=CARTPOLE_LQR_SCHEMA,
            n_steps=30,
            seed=seed,
        )
        assert report.passed, report

    def heavier(x, u):
        return cp.cartpole_dynamics(x, u) * jnp.array([1.0, 1.0, 1.0, 0.7])

    planted = run_hil(
        reference(heavier, 0),
        LocalRunner(exe),
        target_family="cortex-a76",
        dtype="float64",
        schema=CARTPOLE_LQR_SCHEMA,
        n_steps=30,
        seed=0,
    )
    assert not planted.passed
    with pytest.raises(EquivalenceError, match="joint_velocity"):
        planted.assert_passed()
