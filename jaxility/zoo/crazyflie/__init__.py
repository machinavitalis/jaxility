# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Crazyflie — closed-form quadrotor dynamics on mock-cortex-m (zoo entry).

Source: Jaxterity zoo (real mesh-free Crazyflie 2.0 MJCF). Target:
mock-cortex-m. Controller template: TrackingMPC. See :doc:`README.md`
for source URL, license, and remaining work.

Like the Cartpole entry, the deployed plant is a **closed-form** rigid-body
model, not MJX: MJX exposes the dynamics through a constraint-solver
``while_loop`` that cannot be lowered to acados' fixed-size SQP graph
(ADR-016 — *"closed-form per-robot dynamics is the contract"*). A quadrotor is
a single free rigid body, so its closed form is the Newton-Euler equations of a
floating base, and it stays inside the smooth-op subset (arithmetic + products,
no branches) so it lowers to CasADi.

To keep it faithful to *this* robot, the scalars ``(m, I, g)`` are read from the
upstream Robot (:func:`_reduced_params`; the equations are shared with the X500
entry, :mod:`jaxility.zoo._rigid_body`) rather than hardcoded — calibrating a
mass or inertia now propagates into the lowered binary, so the attestation
handle (:func:`_source`) and the deployed dynamics move together. The closed
form assumes the body COM sits at the free-joint frame origin (true for the
vendored ``cf2.xml``; ``links[0].com == [0, 0, 0]``); a calibration that offsets
the COM would need the parallel-axis term added here.
"""

from __future__ import annotations

from ...targets import MOCK_CORTEX_M
from ...testing import JaxteritySource, Source
from .. import ZooDeploymentConfig
from .._rigid_body import quadrotor_ode as _quadrotor_ode
from .._rigid_body import reduced_params as _reduced_params


def _load_robot():
    """Load the upstream Jaxterity Crazyflie Robot (floating base, ``nq == 7``).

    The *same* deterministic robot anchors both the attestation handle
    (:func:`_source`) and the lowered dynamics' scalars
    (:func:`_dynamics_factory`), so the manifest's provenance and the deployed
    plant describe one object (Jaxterity Invariant 1, "one model, one truth").
    """
    from jaxterity.zoo import load

    return load("crazyflie")


def _source() -> Source:
    # Zoo robots currently arrive UNCALIBRATED; SKILL.md advertises the
    # production compiler will refuse uncalibrated robots. A later change
    # tightens this to ``require_calibration_state="CALIBRATED"`` once the
    # sysid recipe lands upstream in Jaxterity.
    return JaxteritySource.from_robot(
        _load_robot(), dim=6, require_calibration_state=None
    )


def _dynamics_factory():
    """Closed-form quadrotor dynamics (smooth-op subset), parameterised by the Robot.

    Returns ``(f, state_shape, control_shape)`` where ``f(state, control) ->
    dstate`` over the 13-state floating base and the 4-vector body wrench.
    """
    return _quadrotor_ode(_reduced_params(_load_robot())), (13,), (4,)


def config() -> ZooDeploymentConfig:
    return ZooDeploymentConfig(
        name="crazyflie",
        source_factory=_source,
        target=MOCK_CORTEX_M,
        template="TrackingMPC",
        dtype="float32",
        n_steps=30,
        description=(
            "Crazyflie 2.0 nano-quadrotor, single free rigid body (13-state "
            "floating base). The deployed plant is the closed-form Newton-Euler "
            "dynamics sourced from the calibrated Robot; STM32H7 / Cortex-M7 is "
            "the launch-second target."
        ),
        license="MIT (Jaxterity zoo + Jaxility zoo entry).",
        upstream_status="real-robot",
        remaining_work=(
            "Large-attitude quaternion MPC (T-110b): the current tracking MPC "
            "penalizes quaternion error in the tangent (Euclidean) sense, valid "
            "for hover / small attitude; a geodesic quaternion cost + unit-norm "
            "handling would generalize it to aggressive maneuvers.",
            "Cortex-M7 cross-compilation lane + linker scripts (T-051/T-052).",
            "FVP-driven HIL parity (T-053).",
        ),
        jax_dynamics_factory=_dynamics_factory,
        # Hover-regulating tracking MPC (T-110b). State = [pos(3), quat_wxyz(4),
        # v_world(3), omega_body(3)]; control = [thrust, Mx, My, Mz]. The
        # reference is hover at the origin with identity attitude; the quaternion
        # is penalized in the Euclidean/tangent sense — correct near identity
        # (hover). ``input_reference`` is the weight-cancelling hover thrust
        # (MASS·g = 0.027·9.81 N).
        template_options={
            "Q": (
                10.0,
                10.0,
                10.0,  # position
                5.0,
                5.0,
                5.0,
                5.0,  # quaternion (near-identity tangent penalty)
                1.0,
                1.0,
                1.0,  # world velocity
                1.0,
                1.0,
                1.0,  # body angular rate
            ),
            "R": (0.1, 0.1, 0.1, 0.1),
            "initial_state": (
                0.1,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            "reference_trajectory": (
                (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            ),
            "input_reference": (0.026487, 0.0, 0.0, 0.0),  # MASS·g hover thrust
            "input_bounds": ((0.0, -0.05, -0.05, -0.05), (0.6, 0.05, 0.05, 0.05)),
            "horizon_steps": 20,
            "time_horizon_s": 1.0,
        },
    )
