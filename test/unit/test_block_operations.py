# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A built step's operations, traced back to the model's blocks.

:meth:`jaxility.lowering.DiscreteStep.block_operations` maps each leaf block
of the diagram a step was built from to the JAX primitives it computes, and
:attr:`jaxility.FunctionBuild.source` keeps the step a build came from. The
case is a cartpole's discrete LQR with a force limit.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.lowering import discrete_step

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.models import CartPole  # noqa: E402

jax.config.update("jax_enable_x64", True)

DT = 0.01
UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
FORCE_LIMIT = 20.0


def _controller() -> Any:
    plant = CartPole(
        x0=jnp.asarray(UPRIGHT),
        m_c=1.0,
        m_p=0.1,
        L=0.5,
        full_state_output=True,
        name="cartpole",
    )
    with plant.input_ports[0].fixed(jnp.zeros(1)):
        lin = jaxonomy.linearize(plant, plant.create_context())
    zoh = jaxonomy.discretize(lin, DT)
    a, b = np.asarray(zoh.A), np.asarray(zoh.B)

    builder = jaxonomy.DiagramBuilder()
    upright = builder.add(lib.Constant(jnp.asarray(UPRIGHT), name="upright"))
    error = builder.add(lib.Adder(2, operators="+-", name="error"))
    lqr = builder.add(
        lib.DiscreteTimeLinearQuadraticRegulator(
            a, b, np.diag([10.0, 10.0, 1.0, 1.0]), np.array([[0.1]]), DT, name="lqr"
        )
    )
    limit = builder.add(
        lib.FeedthroughBlock(
            lambda u: jnp.clip(u, -FORCE_LIMIT, FORCE_LIMIT), name="force_limit"
        )
    )
    builder.connect(upright.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], lqr.input_ports[0])
    builder.connect(lqr.output_ports[0], limit.input_ports[0])
    builder.export_input(error.input_ports[0])
    builder.export_output(limit.output_ports[0])
    return builder.build(name="controller")


@pytest.mark.unit
def test_block_operations_name_each_block_and_its_primitives() -> None:
    controller = _controller()
    step = discrete_step(controller, input_shapes=((4,),))
    assert step.system is controller
    blocks = step.block_operations()  # name paths inside the controller diagram
    assert set(blocks) == {"upright", "error", "lqr", "force_limit"}
    assert "dot_general" in blocks["lqr"]
    assert {"max", "min"} <= set(blocks["force_limit"])
    assert all(n > 0 for ops in blocks.values() for n in ops.values())


@pytest.mark.unit
def test_a_build_keeps_the_step_it_was_built_from(tmp_path: Path) -> None:
    if shutil.which("cc") is None:
        pytest.skip("no host C compiler")
    step = discrete_step(_controller(), input_shapes=((4,),))
    build = build_function(step, target="host", out_dir=tmp_path, name="cartpole_ctl")
    assert build.source is step
    assert set(build.source.block_operations()) == {
        "upright",
        "error",
        "lqr",
        "force_limit",
    }
