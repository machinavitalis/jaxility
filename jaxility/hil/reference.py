# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The host reference of a HIL comparison, as one call.

:func:`run_hil` compares a target's trace with a reference trajectory; for an
OCP controller that reference is the closed loop the generated HIL binary
runs, computed on the host: the acados solver (from Python) gives the
control, an explicit RK4 step of the JAX dynamics advances the plant, and the
trace carries the same slices of state and control as the binary's
(:class:`~jaxility.hil.TraceQuantity`). :func:`ocp_closed_loop_reference`
is that loop, with the binary's seed perturbation, so the two line up step
for step.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from ..errors import HILError
from ..testing.equivalence import Trajectory
from .controller import CARTPOLE_LQR_TRACE, TraceQuantity


def rk4_step(
    dynamics: Callable[[Any, Any], Any], x: np.ndarray, u: np.ndarray, dt: float
) -> np.ndarray:
    """One classical RK4 step of ``dx/dt = dynamics(x, u)`` (acados' ERK4)."""
    import jax.numpy as jnp

    xj, uj = jnp.asarray(x), jnp.asarray(u)
    k1 = dynamics(xj, uj)
    k2 = dynamics(xj + 0.5 * dt * k1, uj)
    k3 = dynamics(xj + 0.5 * dt * k2, uj)
    k4 = dynamics(xj + dt * k3, uj)
    return np.asarray(xj + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), dtype=np.float64)


def ocp_closed_loop_reference(
    solver: Any,
    dynamics: Callable[[Any, Any], Any],
    *,
    initial_state: Sequence[float],
    plant_dt: float,
    n_steps: int,
    seed: int = 0,
    seed_index: int = 0,
    seed_step: float = 0.01,
    trace: tuple[TraceQuantity, ...] = CARTPOLE_LQR_TRACE,
    reset: bool = True,
) -> Trajectory:
    """The host closed loop of an acados OCP controller, in the HIL trace layout.

    Mirrors :func:`~jaxility.hil.generate_controller_hil_source`: start from
    ``initial_state`` with ``seed * seed_step`` added at ``seed_index``; at each
    cycle pin the OCP's initial state to the plant state, solve, record the
    trace quantities, and advance the plant one RK4 step of ``plant_dt``.

    Args
    ----
    solver
        The host ``AcadosOcpSolver`` (``BuildBundle.solver``).
    dynamics
        The plant's JAX right-hand side ``f(x, u) -> dx/dt`` (the function the
        controller was built from, or a different plant to plant a mismatch).
    initial_state, plant_dt, n_steps, seed, seed_index, seed_step
        As given to the HIL binary.
    trace
        The quantities the binary emits (default: the Cartpole layout).
    reset
        Reset the solver first; the binary's solver starts cold.

    Returns
    -------
    Trajectory
        ``quantity -> (n_steps, length)``, ready for :func:`run_hil`.

    Raises
    ------
    HILError
        An acados solve fails, or a trace slice falls outside the state or
        control.
    """
    if reset:
        solver.reset()
    x = np.array(initial_state, dtype=np.float64)
    x[seed_index] += seed_step * float(seed)
    out = {q.name: np.empty((n_steps, q.length), dtype=np.float64) for q in trace}
    for i in range(n_steps):
        solver.set(0, "lbx", x)
        solver.set(0, "ubx", x)
        status = solver.solve()
        if status != 0:
            raise HILError(
                f"reference acados solve failed at step {i} (status {status})"
            )
        u = np.atleast_1d(np.asarray(solver.get(0, "u"), dtype=np.float64))
        buffers = {"x": x, "u": u}
        for q in trace:
            source = buffers.get(q.buffer)
            if source is None or q.start + q.length > source.size:
                raise HILError(
                    f"trace quantity {q.name!r} reads {q.buffer}[{q.start}:"
                    f"{q.start + q.length}], outside the {q.buffer!r} buffer"
                )
            out[q.name][i] = source[q.start : q.start + q.length]
        x = rk4_step(dynamics, x, u, plant_dt)
    return out


__all__ = ["ocp_closed_loop_reference", "rk4_step"]
