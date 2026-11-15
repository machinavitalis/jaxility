# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A cartpole held upright by a discrete LQR with a force limit (test helper).

The controller is stateless: ``discrete_step`` gives it a zero-size state. Its
plant is jaxonomy's ``CartPole``, linearized upright and discretized by a
zero-order hold for the gain.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.models import CartPole  # noqa: E402
from jaxonomy.simulation import ResultsMode, ResultsOptions  # noqa: E402

DT = 0.01
UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
Q = np.diag([10.0, 10.0, 1.0, 1.0])
R = np.array([[0.1]])


def plant(x0: np.ndarray) -> Any:
    return CartPole(x0=jnp.asarray(x0), m_c=1.0, m_p=0.1, L=0.5, full_state_output=True)


def zoh() -> tuple[np.ndarray, np.ndarray]:
    """The upright cartpole's ``(A, B)``, discretized at :data:`DT`."""
    upright = plant(UPRIGHT)
    with upright.input_ports[0].fixed(jnp.zeros(1)):
        lin = jaxonomy.linearize(upright, upright.create_context())
    disc = jaxonomy.discretize(lin, DT)
    return np.asarray(disc.A), np.asarray(disc.B)


def controller(force_limit: float) -> Any:
    """State in, force ``(1,)`` out: ``-K (x - upright)``, limited."""
    a, b = zoh()
    builder = jaxonomy.DiagramBuilder()
    upright = builder.add(lib.Constant(jnp.asarray(UPRIGHT), name="upright"))
    error = builder.add(lib.Adder(2, operators="+-", name="error"))
    lqr = builder.add(
        lib.DiscreteTimeLinearQuadraticRegulator(a, b, Q, R, DT, name="lqr")
    )
    limit = builder.add(
        lib.Saturate(upper_limit=force_limit, lower_limit=-force_limit, name="limit")
    )
    builder.connect(upright.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], lqr.input_ports[0])
    builder.connect(lqr.output_ports[0], limit.input_ports[0])
    builder.export_input(error.input_ports[0])
    builder.export_output(limit.output_ports[0])
    return builder.build(name="controller")


def closed_loop(
    force_limit: float, offset: np.ndarray, t_end: float
) -> tuple[np.ndarray, np.ndarray]:
    """The state and the force, sampled at :data:`DT`, from ``UPRIGHT + offset``."""
    builder = jaxonomy.DiagramBuilder()
    cart = builder.add(plant(UPRIGHT + offset))
    ctl = builder.add(controller(force_limit))
    builder.connect(cart.output_ports[0], ctl.input_ports[0])
    builder.connect(ctl.output_ports[0], cart.input_ports[0])
    loop = builder.build(name="loop")
    res = jaxonomy.simulate(
        loop,
        loop.create_context(),
        (0.0, t_end),
        recorded_signals={"x": cart.output_ports[0], "u": ctl.output_ports[0]},
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=DT
        ),
    )
    return np.asarray(res.outputs["x"]), np.asarray(res.outputs["u"]).reshape(-1)
