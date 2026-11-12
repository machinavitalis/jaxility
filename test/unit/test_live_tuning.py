# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Live tuning: parameters in one struct, set while the controller runs.

``build_tunable`` keeps a controller's named parameters in one C struct (no
gain is a literal), emits an A2L file that describes the struct beside the
manifest, and its step server takes ``set`` while it runs. The runners take
``set_parameter(name, value)``; a change made at run time is recorded in the
run and does not move the artifact hash.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import blake3
import jax
import jax.numpy as jnp
import pytest

from jaxility import build_tunable
from jaxility.errors import HILError
from jaxility.hil import LocalRunner, SshRunner
from jaxility.lowering import discrete_step

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

KP, KI, DT = 0.05, 2.0, 1e-3


def _step():
    pid = lib.PIDController2DOF(kp=KP, ki=KI, kd=0.0, dt=DT, name="pid")
    return discrete_step(pid, input_shapes=((), ()), params=("kp", "ki"))


@pytest.fixture(scope="module")
def tunable(tmp_path_factory):
    return build_tunable(
        _step(),
        out_dir=tmp_path_factory.mktemp("tunable"),
        name="speed_pi",
        input_names=("reference", "speed"),
        output_names=("voltage",),
        build_timestamp_utc=1,
    )


def test_set_parameter_exists_on_both_runners() -> None:
    local = LocalRunner(Path("/bin/true"))
    local.set_parameter("kp", 3.0)
    local.set_parameter("gains", [1.0, 2.0], at_step=7)
    assert local.parameter_changes == [(0, "kp", (3.0,)), (7, "gains", (1.0, 2.0))]
    remote = SshRunner(host="pi@target", remote_executable="/opt/ctl")
    remote.set_parameter("ki", 0.5, at_step=3)
    assert remote.parameter_changes == [(3, "ki", (0.5,))]
    with pytest.raises(HILError, match="run_with_plant"):
        local.run(n_steps=1, seed=0)  # a trace run has no parameter channel


def test_parameters_live_in_one_struct_not_in_literals(tunable) -> None:
    header = tunable.params_h_path.read_text()
    struct = re.search(r"typedef struct \{(.*?)\} speed_pi_params_t;", header, re.S)
    assert struct and re.findall(r"double (\w+);", struct.group(1)) == ["kp", "ki"]
    source = tunable.params_c_path.read_text()
    assert ".kp = 0.05," in source and ".ki = 2.0," in source
    assert "&speed_pi_params.kp" in source and "&speed_pi_params.ki" in source
    generated = tunable.c_path.read_text()
    for literal in ("0.05", "5.0000000000000003e-02", "2.0000000000000000e+00"):
        assert literal not in generated  # the gains are arguments, not constants


def test_a2l_beside_the_manifest_describes_the_struct(tunable, tmp_path) -> None:
    assert tunable.a2l_path.parent == tunable.manifest_path.parent
    a2l = tunable.a2l_path.read_text()
    assert a2l.startswith("ASAP2_VERSION 1 71")
    blocks = re.findall(
        r"/begin CHARACTERISTIC (\w+) .*?SYMBOL_LINK \"(\w+)\" (\d+)"
        r"\s+/end CHARACTERISTIC",
        a2l,
        re.S,
    )
    assert [b[0] for b in blocks] == ["kp", "ki"]
    assert {b[1] for b in blocks} == {"speed_pi_params"}
    probe = tmp_path / "offsets.c"
    probe.write_text(
        '#include <stddef.h>\n#include <stdio.h>\n#include "speed_pi_params.h"\n'
        'int main(void) { printf("%zu %zu\\n", offsetof(speed_pi_params_t, kp), '
        "offsetof(speed_pi_params_t, ki)); return 0; }\n"
    )
    exe = tmp_path / "offsets"
    subprocess.run(
        ["cc", f"-I{tunable.out_dir}", str(probe), "-o", str(exe)],
        check=True,
        capture_output=True,
    )
    offsets = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert [int(v) for v in offsets.stdout.split()] == [int(b[2]) for b in blocks]
    entry = tunable.manifest.toolchain_versions["a2l:speed_pi.a2l"]
    assert entry == blake3.blake3(tunable.a2l_path.read_bytes()).hexdigest()


def test_step_server_reads_and_sets_the_struct_while_running(tunable) -> None:
    with tunable.runner().open() as conn:
        assert conn.get_parameter("kp") == (KP,)
        y0, _ = conn.step([1.0, 0.0])
        conn.set_parameter("kp", [3 * KP])
        assert conn.get_parameter("kp") == (3 * KP,)
        with pytest.raises(HILError, match="no parameter gain"):
            conn.get_parameter("gain")
        y1, _ = conn.step([1.0, 0.0])
    step = _step()
    x, u0 = step.fn(jnp.asarray(step.initial_state), 1.0, 0.0, KP, KI)
    _, u1 = step.fn(x, 1.0, 0.0, 3 * KP, KI)
    assert float(y0[0]) == pytest.approx(float(u0), abs=1e-15)
    assert float(y1[0]) == pytest.approx(float(u1), abs=1e-15)


def test_parameter_changed_at_run_time_is_recorded_without_moving_the_hash(
    tunable,
) -> None:
    from cosim_plants import pid_reporter

    from jaxility.hil import PlantProcess, run_with_plant

    runner = tunable.runner()
    runner.set_parameter("kp", 3 * KP, at_step=15)
    with PlantProcess(pid_reporter) as plant:
        record = run_with_plant(
            runner,
            plant,
            n_steps=30,
            dt=DT,
            inputs=tunable.input_names,
            outputs=tunable.output_names,
            sources={"reference": lambda t: 1.0},
            artifact=tunable.server_path,
        )
    (change,) = record.parameter_changes
    assert (change.step, change.name, change.value, change.previous) == (
        15,
        "kp",
        (3 * KP,),
        (KP,),
    )
    assert record.artifact_hash_hex == tunable.manifest.artifact_content_hash.hex()
    # the outputs follow the model with kp changed at step 15
    step = _step()
    x = jnp.asarray(step.initial_state)
    speed = 0.0
    for k in range(30):
        kp = KP if k < 15 else 3 * KP
        x, u = step.fn(x, 1.0, speed, kp, KI)
        assert float(record.signals["voltage"][k][0]) == pytest.approx(
            float(u), abs=1e-12
        )
        speed = float(u)  # the reporter plant echoes the voltage as speed


def test_a_change_scheduled_past_the_run_is_refused(tunable) -> None:
    from cosim_plants import pid_reporter

    from jaxility.hil import PlantProcess, run_with_plant

    runner = tunable.runner()
    runner.set_parameter("kp", 1.0, at_step=5)
    with PlantProcess(pid_reporter) as plant:
        with pytest.raises(HILError, match="never apply"):
            run_with_plant(
                runner,
                plant,
                n_steps=5,
                dt=DT,
                inputs=tunable.input_names,
                outputs=tunable.output_names,
                sources={"reference": lambda t: 1.0},
            )
