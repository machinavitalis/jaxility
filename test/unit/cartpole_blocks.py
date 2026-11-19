# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A cart-pole drawn as jaxonomy blocks (test helper).

The physics of jaxonomy's ``CartPole`` (cart ``M_C``, pole ``M_P``,
half-length ``L``), written the way a block diagram writes it: the state in
an ``Integrator``, split by a ``Demux``, and every product of signals a
``Product`` block (seven of them, one of three terms). The force is the
diagram's one input port, a scalar; its output is the state.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

M_C, M_P, L, G = 1.0, 0.1, 0.5, 9.81
UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
PRODUCTS = (
    "sin squared",
    "theta dot squared",
    "sin swing",
    "cart acceleration",
    "force cos theta",
    "spin term",
    "pole factor",
)


def plant(x0: np.ndarray = UPRIGHT, *, extra: Any = None) -> Any:
    """The cart-pole diagram. ``extra(builder, theta)`` may add a block on
    the pole angle whose output is added to the pole's torque (to plant an
    operation in the dynamics)."""
    b = jaxonomy.DiagramBuilder()
    state = b.add(lib.Integrator(jnp.asarray(x0), name="cart and pole state"))
    split = b.add(lib.Demux(4, name="split state"))
    sin = b.add(lib.Trigonometric("sin", name="sin theta"))
    cos = b.add(lib.Trigonometric("cos", name="cos theta"))
    sin2 = b.add(lib.Product(2, name="sin squared"))
    mp_sin2 = b.add(lib.Gain(M_P, name="m_p sin squared"))
    mass = b.add(lib.Offset(M_C, name="total mass term"))
    inv_mass = b.add(lib.Reciprocal(name="mass factor"))
    w2 = b.add(lib.Product(2, name="theta dot squared"))
    l_w2 = b.add(lib.Gain(L, name="L theta dot squared"))
    g_cos = b.add(lib.Gain(G, name="g cos theta"))
    swing = b.add(lib.Adder(2, name="swing term"))
    sin_swing = b.add(lib.Product(2, name="sin swing"))
    mp_sin_swing = b.add(lib.Gain(M_P, name="m_p sin swing"))
    force = b.add(lib.Gain(1.0, name="force"))
    cart_sum = b.add(lib.Adder(2, name="cart force sum"))
    cart_acc = b.add(lib.Product(2, name="cart acceleration"))
    f_cos = b.add(lib.Product(2, name="force cos theta"))
    spin = b.add(lib.Product(3, name="spin term"))
    mpl_spin = b.add(lib.Gain(M_P * L, name="m_p L spin"))
    grav = b.add(lib.Gain((M_C + M_P) * G, name="gravity torque"))
    n_torques = 3 if extra is None else 4
    pole_sum = b.add(
        lib.Adder(n_torques, operators="-" * n_torques, name="pole torque sum")
    )
    pole_fac = b.add(lib.Product(2, name="pole factor"))
    pole_acc = b.add(lib.Gain(1.0 / L, name="pole acceleration"))
    deriv = b.add(lib.Mux(4, name="state derivative"))

    c = b.connect
    c(state.output_ports[0], split.input_ports[0])
    c(split.output_ports[1], sin.input_ports[0])
    c(split.output_ports[1], cos.input_ports[0])
    c(sin.output_ports[0], sin2.input_ports[0])
    c(sin.output_ports[0], sin2.input_ports[1])
    c(sin2.output_ports[0], mp_sin2.input_ports[0])
    c(mp_sin2.output_ports[0], mass.input_ports[0])
    c(mass.output_ports[0], inv_mass.input_ports[0])
    c(split.output_ports[3], w2.input_ports[0])
    c(split.output_ports[3], w2.input_ports[1])
    c(w2.output_ports[0], l_w2.input_ports[0])
    c(cos.output_ports[0], g_cos.input_ports[0])
    c(l_w2.output_ports[0], swing.input_ports[0])
    c(g_cos.output_ports[0], swing.input_ports[1])
    c(sin.output_ports[0], sin_swing.input_ports[0])
    c(swing.output_ports[0], sin_swing.input_ports[1])
    c(sin_swing.output_ports[0], mp_sin_swing.input_ports[0])
    c(force.output_ports[0], cart_sum.input_ports[0])
    c(mp_sin_swing.output_ports[0], cart_sum.input_ports[1])
    c(cart_sum.output_ports[0], cart_acc.input_ports[0])
    c(inv_mass.output_ports[0], cart_acc.input_ports[1])
    c(force.output_ports[0], f_cos.input_ports[0])
    c(cos.output_ports[0], f_cos.input_ports[1])
    c(w2.output_ports[0], spin.input_ports[0])
    c(cos.output_ports[0], spin.input_ports[1])
    c(sin.output_ports[0], spin.input_ports[2])
    c(spin.output_ports[0], mpl_spin.input_ports[0])
    c(sin.output_ports[0], grav.input_ports[0])
    c(f_cos.output_ports[0], pole_sum.input_ports[0])
    c(mpl_spin.output_ports[0], pole_sum.input_ports[1])
    c(grav.output_ports[0], pole_sum.input_ports[2])
    if extra is not None:
        c(extra(b, split.output_ports[1]), pole_sum.input_ports[3])
    c(pole_sum.output_ports[0], pole_fac.input_ports[0])
    c(inv_mass.output_ports[0], pole_fac.input_ports[1])
    c(pole_fac.output_ports[0], pole_acc.input_ports[0])
    c(split.output_ports[2], deriv.input_ports[0])
    c(split.output_ports[3], deriv.input_ports[1])
    c(cart_acc.output_ports[0], deriv.input_ports[2])
    c(pole_acc.output_ports[0], deriv.input_ports[3])
    c(deriv.output_ports[0], state.input_ports[0])
    b.export_input(force.input_ports[0], name="force")
    b.export_output(state.output_ports[0], name="state")
    return b.build(name="cartpole")


def dynamics(system: Any) -> tuple[Callable[[Any, Any], Any], np.ndarray]:
    """``(f, x0)``: the diagram's ``f(x, u) -> dx/dt`` with ``u`` of shape
    ``(1,)``, closed over its own context, and its initial state."""
    with system.input_ports[0].fixed(jnp.zeros(())):
        ctx = system.create_context()
    x0, unravel = ravel_pytree(ctx.continuous_state)

    def f(x: Any, u: Any) -> Any:
        c = ctx.with_continuous_state(unravel(x))
        with system.input_ports[0].fixed(u[0]):
            return ravel_pytree(system.eval_time_derivatives(c))[0]

    return f, np.asarray(x0)
