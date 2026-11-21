# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility hil`` and ``jaxility bench`` on a built bundle's directory.

Past the cart-pole: each command takes the directory a build wrote
(``bundle.json`` beside the manifest), an OCP controller's
(:func:`jaxility.api.build_spec`) or a fixed law's
(:func:`jaxility.build_function`), and refuses by name what the directory
lacks. Proved on the DC motor's discrete PI and the mass-spring-damper LQR.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from jaxility.cli import main as cli_main

jax.config.update("jax_enable_x64", True)


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict, str]:
    code = cli_main(argv)
    captured = capsys.readouterr()
    out = captured.out.strip()
    if not out:
        return code, {}, captured.err
    try:  # bench prints one indented record; hil one line per message
        return code, json.loads(out), captured.err
    except json.JSONDecodeError:
        return code, json.loads(out.splitlines()[-1]), captured.err


@pytest.fixture(scope="module")
def motor_pi(tmp_path_factory: pytest.TempPathFactory) -> Path:
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility import build_function
    from jaxility.lowering import discrete_step

    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05, ki=2.0, kd=0.0, dt=1e-3, name="pi"
    )
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    out = tmp_path_factory.mktemp("motor-pi")
    build_function(step, target="host", out_dir=out, name="speed_pi")
    return out


@pytest.fixture(scope="module")
def msd_lqr(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _tera_available():
        pytest.skip("t_renderer required for host build")
    from jaxility.api import build_spec
    from jaxility.lowering import translate
    from jaxility.templates import lqr

    def msd(x, u):
        return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.0 * x[0]) / 2.0])

    cf = translate(msd, in_shapes=((2,), (1,)), name="msd_bundle")
    spec = lqr(
        cf,
        Q=(10.0, 1.0),
        R=(0.1,),
        initial_state=(0.1, 0.0),
        input_bounds=((-5.0,), (5.0,)),
        name="msd_bundle",
        horizon_steps=20,
        time_horizon_s=1.0,
    )
    out = tmp_path_factory.mktemp("msd-lqr")
    build_spec(
        cf,
        spec,
        target="host",
        source_attestation_handle=bytes(32),
        work_dir=out,
        source=msd,
    )
    return out


@pytest.mark.unit
def test_bench_times_the_motors_pi_from_its_directory(motor_pi, capsys) -> None:
    code, record, err = _run(
        ["bench", str(motor_pi), "--target", "host", "--cycles", "2000"], capsys
    )
    assert code == 0, err
    assert record["robot"] == "speed_pi" and record["target_name"].startswith("host")
    assert record["solve"]["p50_ns"] > 0 and record["n_cycles"] >= 2000


@pytest.mark.unit
def test_hil_steps_the_motors_pi_against_its_model_from_its_directory(
    motor_pi, capsys
) -> None:
    code, report, err = _run(
        ["hil", str(motor_pi), "--target", "host", "--steps", "200"], capsys
    )
    assert code == 0, (report, err)
    assert report["n_steps"] == 200
    assert report["equivalence"]["overall_passed"] is True
    quantities = {q["quantity"] for q in report["equivalence"]["per_quantity"]}
    assert "state" in quantities and "output_0" in quantities


@pytest.mark.unit
def test_bench_times_the_msd_lqr_from_its_directory(msd_lqr, capsys) -> None:
    code, record, err = _run(
        ["bench", str(msd_lqr), "--target", "host", "--cycles", "200"], capsys
    )
    assert code == 0, err
    assert record["robot"] == "msd_bundle" and record["solve"]["p50_ns"] > 0


@pytest.mark.unit
def test_hil_runs_the_msd_lqr_closed_loop_from_its_directory(msd_lqr, capsys) -> None:
    code, report, err = _run(
        ["hil", str(msd_lqr), "--target", "host", "--steps", "40"], capsys
    )
    assert code == 0, (report, err)
    assert report["n_steps"] == 40 and report["equivalence"]["overall_passed"] is True
    quantities = {q["quantity"] for q in report["equivalence"]["per_quantity"]}
    assert quantities == {"joint_position", "joint_velocity", "actuator_torque"}


@pytest.mark.unit
def test_a_directory_that_is_not_a_build_is_refused_by_name(
    tmp_path: Path, capsys
) -> None:
    code, said, _ = _run(["hil", str(tmp_path), "--target", "host"], capsys)
    assert code == 2 and "no bundle.json" in said["reason"]
    code, _, err = _run(["bench", str(tmp_path), "--target", "host"], capsys)
    assert code == 2 and "no bundle.json" in err


@pytest.mark.unit
def test_a_host_build_asked_for_the_pi5_is_refused_by_name(motor_pi, capsys) -> None:
    code, said, _ = _run(["hil", str(motor_pi), "--target", "pi5"], capsys)
    assert (
        code == 2
        and "built for host-" in said["reason"]
        and "--target pi5" in said["reason"]
    )


@pytest.mark.unit
def test_a_function_with_no_state_is_refused_by_hil_and_timed_by_bench(
    tmp_path: Path, capsys
) -> None:
    from jaxility import build_function

    build_function(
        lambda x: (2.0 * x,),
        target="host",
        out_dir=tmp_path,
        in_shapes=((),),
        name="gain",
    )
    code, said, _ = _run(["hil", str(tmp_path), "--target", "host"], capsys)
    assert code == 2 and "no state fed back" in said["reason"]
    code, record, err = _run(
        ["bench", str(tmp_path), "--target", "host", "--cycles", "500"], capsys
    )
    assert code == 0, err
    assert record["robot"] == "gain"


@pytest.mark.unit
def test_a_file_the_bundle_names_that_is_gone_is_refused_by_name(
    msd_lqr, tmp_path: Path, capsys
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(msd_lqr, copy)
    (copy / "dynamics.casadi").unlink()
    code, said, _ = _run(["hil", str(copy), "--target", "host", "--steps", "5"], capsys)
    assert code == 2 and "dynamics.casadi" in said["reason"]


_IMAGE = "jaxility-cross-aarch64"


def _have_image(name: str) -> bool:
    import subprocess

    if shutil.which("docker") is None:
        return False
    probe = subprocess.run(
        ["docker", "image", "inspect", name], capture_output=True, text=True
    )
    return probe.returncode == 0


@pytest.mark.slow
@pytest.mark.skipif(
    shutil.which("aarch64-none-linux-gnu-gcc") is not None
    or not _have_image(_IMAGE)
    or not _tera_available(),
    reason=f"needs the local {_IMAGE!r} image, the Pi 5's compiler not on PATH",
)
def test_pi5_builds_run_from_their_directories_in_the_image(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mass-spring-damper LQR and the motor's PI built for the Pi 5 in the
    toolchain image: hil and bench run each from its directory in that image's
    container, and say it is the container's, not a Cortex-A76's."""
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility import build_function
    from jaxility.api import build_spec
    from jaxility.lowering import discrete_step, translate
    from jaxility.templates import lqr

    monkeypatch.delenv("JAXILITY_HIL_SSH_HOST", raising=False)
    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)

    def msd(x, u):
        return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.0 * x[0]) / 2.0])

    cf = translate(msd, in_shapes=((2,), (1,)), name="msd_pi5")
    spec = lqr(cf, Q=(10.0, 1.0), R=(0.1,), initial_state=(0.1, 0.0), name="msd_pi5")
    msd_dir = tmp_path / "msd"
    build_spec(
        cf,
        spec,
        target="pi5",
        source_attestation_handle=bytes(32),
        work_dir=msd_dir,
        source=msd,
    )
    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05, ki=2.0, kd=0.0, dt=1e-3, name="pi"
    )
    step = discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))
    pi_dir = tmp_path / "pi"
    build_function(step, target="pi5", out_dir=pi_dir, name="speed_pi")

    for built, steps in ((msd_dir, 20), (pi_dir, 100)):
        code, report, err = _run(
            ["hil", str(built), "--target", "pi5", "--steps", str(steps)], capsys
        )
        assert code == 0, (built.name, report, err)
        assert report["equivalence"]["overall_passed"] is True
        assert report["runner_label"].startswith(f"container:{_IMAGE}")
        assert "container on this build host, not a cortex-a76" in report["where"]
        code, record, err = _run(
            ["bench", str(built), "--target", "pi5", "--cycles", "200"], capsys
        )
        assert code == 0, (built.name, err)
        assert record["target_name"] == "pi5" and record["runner_label"].startswith(
            "container:"
        )
