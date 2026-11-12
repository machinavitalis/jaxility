# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Host closed-loop reference for the acados Cartpole controller (T-034).

The controller + dynamics live in :mod:`jaxility.bench.cartpole` (shared with the
benchmark CLI); this module adds the test-only *reference* closed loop: the
acados OCP solver (in Python) computes the control and a JAX ERK4 integrator
advances the plant. The generated on-target binary runs the same control with
the acados sim-solver plant; the HIL parity check compares the two. The
plant-model mismatch (JAX ERK4 vs acados sim) is the dominant, deliberate source
of divergence — measured ~1e-14 (ULP), so it is well inside the documented
`cortex-a76` x float64 bounds.
"""

from __future__ import annotations

from jaxility.bench.cartpole import (
    INITIAL_STATE,
    MODEL_NAME,
    PLANT_DT,
    build_cartpole_controller,
    cartpole_dynamics,
)
from jaxility.hil import ocp_closed_loop_reference, rk4_step
from jaxility.testing.equivalence import Trajectory

__all__ = [
    "INITIAL_STATE",
    "MODEL_NAME",
    "PLANT_DT",
    "build_cartpole_lqr",
    "closed_loop_reference",
]


def build_cartpole_lqr(work_dir):
    """Build the Cartpole LQR controller for the host; return the BuildBundle."""
    return build_cartpole_controller(work_dir)


def _rk4_step(x, u, dt: float):
    """One ERK4 step of the Cartpole dynamics (matches acados' ERK integrator)."""
    return rk4_step(cartpole_dynamics, x, u, dt)


def closed_loop_reference(solver, n_steps: int, seed: int) -> Trajectory:
    """Run the host closed loop: acados control + JAX ERK4 plant.

    The library call (:func:`jaxility.hil.ocp_closed_loop_reference`) with the
    Cartpole layout (`joint_position`/`joint_velocity` 2-vectors,
    `actuator_torque` 1-vector), matching jaxility.hil.CARTPOLE_LQR_SCHEMA and
    the generated binary's trace.
    """
    return ocp_closed_loop_reference(
        solver,
        cartpole_dynamics,
        initial_state=INITIAL_STATE,
        plant_dt=PLANT_DT,
        n_steps=n_steps,
        seed=seed,
    )
