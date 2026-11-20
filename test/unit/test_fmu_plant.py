# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A continuous plant as a compiled FMI 2.0 co-simulation FMU.

A mass-spring-damper drawn as jaxonomy blocks (two ``Integrator`` blocks, a
force in, position and velocity out) is integrated at a fixed, stated step
(:func:`jaxility.lowering.integrated_step`) and exported by
:func:`jaxility.fmu.export_fmu`: its binary is the step's generated C, its
``modelDescription.xml`` states the method and the step and carries each
port's unit from the model, and its parity against the engine's own run is
the export's report. FMPy, an FMI master that is not jaxility, runs it
against the engine. A step that cannot hold the plant within the tolerance
is refused naming a step that does; a plant with a sampled block is refused
naming the block; a plant given no step is refused naming what to state.
"""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError, EquivalenceError, TargetError
from jaxility.fmu import export_fmu
from jaxility.lowering import integrated_step

fmpy = pytest.importorskip("fmpy", reason="FMPy (an FMI master) is not installed")
jaxonomy = pytest.importorskip("jaxonomy")
from fmpy import read_model_description, simulate_fmu  # noqa: E402
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.framework import Parameter  # noqa: E402
from jaxonomy.framework.units import parse_unit  # noqa: E402

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required"),
]

X0 = 0.1  # m: the position the mass starts from
FORCE = 1.0  # N: the force held through the parity run
STEP_S = 1e-2  # s: the integration step (and the FMU's period)
STEPS = 1000
TOLERANCE = 1e-6  # export_fmu's default bounds: absolute, and of the peak


def msd(extra: Any = None) -> Any:
    """m x'' = F - c x' - k x with m = 2 kg, c = 0.4 N.s/m, k = 2 N/m.

    The integrators' outputs state m and m/s, the force port N; the spring's
    gain carries N/m, so its exported force is in N only by propagation.
    ``extra(builder, position)`` may add a block on the position whose
    output is the diagram's last output.
    """
    b = jaxonomy.DiagramBuilder()
    x = b.add(lib.Integrator(jnp.array(X0), name="position"))
    v = b.add(lib.Integrator(jnp.array(0.0), name="velocity"))
    k = b.add(lib.Gain(Parameter(-2.0, units="N/m"), name="spring"))
    c = b.add(lib.Gain(-0.4, name="damper"))
    net = b.add(lib.Adder(3, name="net force"))
    inv_m = b.add(lib.Gain(0.5, name="inverse mass"))
    x.output_ports[0].units = parse_unit("m")
    v.output_ports[0].units = parse_unit("m/s")
    net.input_ports[2].units = parse_unit("N")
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
    b.export_output(k.output_ports[0], name="spring_force")
    if extra is not None:
        b.export_output(extra(b, x.output_ports[0]), name="extra")
    return b.build(name="msd")


def _engine(system: Any, steps: int, step_s: float) -> dict[str, np.ndarray]:
    from jaxonomy.simulation import ResultsMode, ResultsOptions

    with system.input_ports[0].fixed(jnp.asarray(FORCE)):
        result = jaxonomy.simulate(
            system,
            system.create_context(),
            (0.0, steps * step_s),
            options=jaxonomy.SimulatorOptions(rtol=1e-10, atol=1e-12),
            results_options=ResultsOptions(
                mode=ResultsMode.fixed_interval, fixed_results_interval=step_s
            ),
            recorded_signals={"x": system.output_ports[0], "v": system.output_ports[1]},
        )
    return {k: np.asarray(v)[: steps + 1] for k, v in result.outputs.items()}


@pytest.fixture(scope="module")
def plant(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    work = tmp_path_factory.mktemp("fmu-plant")
    fmu = export_fmu(
        msd(),
        work / "fmu",
        input_shapes=((),),
        name="msd",
        step_s=STEP_S,
        parity_inputs=[FORCE],
    )
    return SimpleNamespace(work=work, fmu=fmu)


def test_a_continuous_plant_becomes_an_fmu_with_its_integration_stated(plant) -> None:
    fmu = plant.fmu
    assert fmu.members == ("binaries/darwin64/msd.dylib", "modelDescription.xml") or (
        fmu.members == ("binaries/linux64/msd.so", "modelDescription.xml")
    )
    md = read_model_description(str(fmu.path), validate=True)
    assert md.coSimulation is not None and md.modelExchange is None
    assert md.defaultExperiment.stepSize == str(STEP_S)
    assert "rk4" in md.description and f"{STEP_S!r} s" in md.description
    assert [(v.name, v.causality) for v in md.modelVariables] == [
        ("force", "input"),
        ("x", "output"),
        ("v", "output"),
        ("spring_force", "output"),
    ]
    assert fmu.period_s == STEP_S


def test_the_plants_parity_against_the_engine_is_the_exports_report(plant) -> None:
    parity = plant.fmu.parity
    assert parity is not None and parity.passed
    assert (parity.method, parity.step_s, parity.steps) == ("rk4", STEP_S, STEPS)
    assert parity.inputs == ((FORCE,),)
    assert [o.name for o in parity.outputs] == ["x", "v", "spring_force"]
    for out in parity.outputs:
        assert out.passed and out.max_abs_error <= out.bound
        assert (out.tolerance, out.rel_tolerance) == (TOLERANCE, TOLERANCE)
        assert out.bound == out.tolerance + out.rel_tolerance * out.peak
    written = json.loads((plant.work / "fmu" / "parity.json").read_text())
    assert written["kind"] == "jaxility.fmu_parity"
    assert written["passed"] is True
    assert written["outputs"][0]["max_abs_error"] == parity.outputs[0].max_abs_error


def test_the_plant_fmu_runs_in_fmpy_against_the_engines_run(plant) -> None:
    signals = np.array(
        [(0.0, FORCE), (STEPS * STEP_S, FORCE)],
        dtype=[("time", np.float64), ("force", np.float64)],
    )
    run = simulate_fmu(
        str(plant.fmu.path),
        stop_time=STEPS * STEP_S,
        output_interval=STEP_S,
        input=signals,
        output=["x", "v"],
    )
    engine = _engine(msd(), STEPS, STEP_S)
    # FMPy records after each doStep: row n is the state at t[n].
    n = min(len(run["x"]), len(engine["x"]))
    assert n == STEPS + 1
    for name in ("x", "v"):
        err = np.max(np.abs(np.asarray(run[name][:n]) - engine[name][:n]))
        assert err <= TOLERANCE, (name, err)


def test_the_fmu_carries_each_ports_unit_from_the_model(plant) -> None:
    md = read_model_description(str(plant.fmu.path), validate=True)
    units = {v.name: v.unit for v in md.modelVariables}
    # declared on the block behind each exported port, or (the spring's
    # force) carried by the model's own unit rules from its gain's N/m
    assert units == {"force": "N", "x": "m", "v": "m/s", "spring_force": "N"}
    assert sorted(u.name for u in md.unitDefinitions) == ["N", "m", "m/s"]


def test_a_step_that_cannot_hold_the_plant_is_refused_naming_one_that_does(
    tmp_path: Path,
) -> None:
    with pytest.raises(EquivalenceError) as caught:
        export_fmu(
            msd(),
            tmp_path / "coarse",
            input_shapes=((),),
            step_s=0.25,
            parity_inputs=[FORCE],
            parity_steps=100,
        )
    message = str(caught.value)
    assert "rk4 at a fixed step of 0.25 s" in message
    assert "off the engine's run" in message and "1e-06 + 1e-06 of its peak" in message
    assert "a step of 0.0625 s holds it" in message
    assert not list((tmp_path / "coarse").glob("**/*.fmu"))
    held = export_fmu(
        msd(),
        tmp_path / "named",
        input_shapes=((),),
        step_s=0.0625,
        parity_inputs=[FORCE],
        parity_steps=400,
    )
    assert held.parity is not None and held.parity.passed


def test_euler_that_cannot_hold_the_plant_names_an_rk4_step(tmp_path: Path) -> None:
    with pytest.raises(EquivalenceError, match="with rk4 a step of") as caught:
        export_fmu(
            msd(),
            tmp_path / "euler",
            input_shapes=((),),
            step_s=0.5,
            method="euler",
            parity_inputs=[FORCE],
            parity_steps=40,
        )
    assert "integrated with euler" in str(caught.value)


def test_a_continuous_plant_without_a_step_is_refused_naming_what_to_state(
    tmp_path: Path,
) -> None:
    with pytest.raises(TargetError) as caught:
        export_fmu(msd(), tmp_path / "plant", input_shapes=((),))
    message = str(caught.value)
    assert "continuous plant" in message and "step_s" in message
    assert not list((tmp_path / "plant").glob("**/*.fmu"))


def test_a_plant_with_a_sampled_block_is_refused_naming_the_block(
    tmp_path: Path,
) -> None:
    def sampled(b: Any, position: Any) -> Any:
        hold = b.add(lib.ZeroOrderHold(dt=STEP_S, name="position sampler"))
        b.connect(position, hold.input_ports[0])
        return hold.output_ports[0]

    with pytest.raises(CoverageError) as caught:
        export_fmu(
            msd(sampled), tmp_path / "sampled", input_shapes=((),), step_s=STEP_S
        )
    assert caught.value.op == "jaxonomy[discrete-state]"
    assert "position sampler" in str(caught.value)


def test_the_integrated_step_is_rk4_of_the_plants_own_derivatives() -> None:
    step = integrated_step(msd(), input_shapes=((),), step_s=STEP_S)
    assert step.period == STEP_S and step.method == "rk4"
    assert step.state_names == ("position", "velocity")
    x0 = np.array([X0, 0.0])

    def f(x: np.ndarray) -> np.ndarray:
        return np.array([x[1], 0.5 * (FORCE - 0.4 * x[1] - 2.0 * x[0])])

    k1 = f(x0)
    k2 = f(x0 + STEP_S / 2 * k1)
    k3 = f(x0 + STEP_S / 2 * k2)
    k4 = f(x0 + STEP_S * k3)
    want = x0 + STEP_S / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    out = step.fn(jnp.asarray(x0), jnp.asarray(FORCE))
    np.testing.assert_allclose(np.asarray(out[0]), want, rtol=0, atol=1e-16)
    assert [float(y) for y in out[1:3]] == [X0, 0.0]
    with pytest.raises(ValueError, match="method"):
        integrated_step(msd(), input_shapes=((),), step_s=STEP_S, method="rk45")
    with pytest.raises(ValueError, match="step_s"):
        integrated_step(msd(), input_shapes=((),), step_s=0.0)


def test_the_same_plant_gives_the_same_fmu_bytes(plant, tmp_path: Path) -> None:
    again = export_fmu(
        msd(),
        tmp_path / "again",
        input_shapes=((),),
        name="msd",
        step_s=STEP_S,
        parity_inputs=[FORCE],
    )
    assert again.path.read_bytes() == plant.fmu.path.read_bytes()
    with zipfile.ZipFile(again.path) as z:
        assert not any(n.startswith("sources/") for n in z.namelist())
