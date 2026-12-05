# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The closed-form free rigid body shared by the zoo's quadrotor entries.

Private to :mod:`jaxility.zoo`. It stays inside the smooth-op subset
(arithmetic and products, no branches), so it lowers to CasADi (ADR-016).
"""

from __future__ import annotations


def reduced_params(robot) -> dict:
    """The scalars that parameterise the closed form: mass, principal inertia,
    gravity, read from the Robot.

    For a robot that is one rigid body with a diagonal inertia tensor about a
    centre of mass at the body origin, so the principal inertia is the diagonal
    ``(Ixx, Iyy, Izz)``.
    """
    import numpy as np

    link = robot.links[0]
    inertia = np.asarray(link.inertia)
    return {
        "m": float(link.mass),
        "I": (float(inertia[0, 0]), float(inertia[1, 1]), float(inertia[2, 2])),
        "g": float(robot.gravity),
    }


def quadrotor_ode(p):
    """Newton-Euler ``f(state, control) -> dstate`` of a free rigid body from the
    reduced scalars ``p = {m, I, g}``.

    State layout matches the free joint of Jaxterity's quadrotors
    (``thrust_dynamics``)::

        state   = [ pos(3), quat_wxyz(4), v_world(3), omega_body(3) ]   # 13
        control = [ thrust, Mx, My, Mz ]                    # 4 (body frame)
        dstate  = [ pos_dot(3), quat_dot(4), v_world_dot(3), omega_body_dot(3) ]

    Thrust acts along body ``+z``.
    """
    import jax.numpy as jnp

    m, g = p["m"], p["g"]
    ix, iy, iz = p["I"]

    def quadrotor(state, control):
        qw, qx, qy, qz = state[3], state[4], state[5], state[6]
        v_world = state[7:10]
        wx, wy, wz = state[10], state[11], state[12]
        thrust, mx, my, mz = control[0], control[1], control[2], control[3]

        # Body +z axis in the world frame (third column of R(quat)) — the same
        # expression the upstream ``control_to_generalized_force`` uses.
        z_body_world = jnp.array(
            [
                2.0 * (qx * qz + qw * qy),
                2.0 * (qy * qz - qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ]
        )

        # Configuration derivative: position and unit-quaternion kinematics
        # q_dot = 0.5 * q ⊗ (0, omega_body).
        pos_dot = v_world
        quat_dot = 0.5 * jnp.array(
            [
                -(qx * wx + qy * wy + qz * wz),
                qw * wx + qy * wz - qz * wy,
                qw * wy - qx * wz + qz * wx,
                qw * wz + qx * wy - qy * wx,
            ]
        )

        # Translational: m * v_dot = thrust along body +z, in world, plus gravity.
        v_world_dot = thrust * z_body_world / m + jnp.array([0.0, 0.0, -g])

        # Rotational (Euler, diagonal inertia): I * omega_dot = M - omega x (I omega).
        omega_body_dot = jnp.array(
            [
                (mx - (wy * (iz * wz) - wz * (iy * wy))) / ix,
                (my - (wz * (ix * wx) - wx * (iz * wz))) / iy,
                (mz - (wx * (iy * wy) - wy * (ix * wx))) / iz,
            ]
        )

        return jnp.concatenate([pos_dot, quat_dot, v_world_dot, omega_body_dot])

    return quadrotor
