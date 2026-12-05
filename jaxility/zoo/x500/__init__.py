# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""X500 — a 2 kg quadrotor with its four rotors as the controls (zoo entry).

Source: Jaxterity zoo (``x500``, a PX4 development quadrotor), nominal values,
not calibrated. Target: mock-cortex-a in the registry; ``jaxility build`` takes
``host`` or ``pi5``. Controller template: TrackingMPC. See :doc:`README.md`.

The deployed plant is the closed-form rigid body the Crazyflie entry uses
(:mod:`jaxility.zoo._rigid_body`; ADR-016) behind one linear map: the controls
are the four rotor thrusts [N], in PX4 "Quadrotor X" order, and the rotor
geometry turns them into collective thrust and body moments::

    state   = [ pos(3), quat_wxyz(4), v_world(3), omega_body(3) ]   # 13
    control = [ T1, T2, T3, T4 ]                                    # N

So the solver bounds each rotor between zero and ``k_f`` times its highest
speed squared. The build also writes ``x500_controller.c``
(:mod:`._controller`), whose step returns the four rotor speed commands on
every call: it limits the setpoint it tracks, and answers a call with no solve
from the last plan, then from a law that needs no solver.

Not modelled by the controller: the motors' speed lag, rotor drag, wind and the
battery.

``jaxterity.zoo.x500`` is newer than jaxterity 1.4.0. The registry loads without
it; building the entry then raises one sentence saying so.
"""

from __future__ import annotations

import importlib.util

from ...errors import TargetError
from ...targets import MOCK_CORTEX_A
from ...testing import JaxteritySource, Source
from .. import ZooDeploymentConfig
from .._rigid_body import quadrotor_ode, reduced_params
from ._controller import controller_sources

# Jaxterity's nominal MASS, K_F, MAX_SPEED and gravity for the X500, written
# here so that the registry loads with a jaxterity that has no X500. A test
# holds them to Jaxterity's.
_MASS = 2.0643076923076924
_K_F = 8.54858e-06
_MAX_SPEED = 1000.0
_GRAVITY = 9.81

_MAX_THRUST = _K_F * _MAX_SPEED**2  # N, one rotor
_HOVER_THRUST = _MASS * _GRAVITY / 4.0  # N, one rotor


def _upstream():
    """``jaxterity.zoo.x500``.

    Raises
    ------
    TargetError
        The installed jaxterity has none.
    """
    if importlib.util.find_spec("jaxterity.zoo.x500") is None:
        import jaxterity

        raise TargetError(
            "the x500 entry needs a jaxterity newer than 1.4.0: the installed "
            f"jaxterity {jaxterity.__version__} has no zoo.x500."
        )
    from jaxterity.zoo import x500

    return x500


def _load_robot():
    """The upstream X500 Robot: one object for the attestation handle and the
    dynamics' mass and inertia."""
    return _upstream().load()


def _source() -> Source:
    # The robot is uncalibrated, as the other zoo robots are.
    return JaxteritySource.from_robot(
        _load_robot(), dim=6, require_calibration_state=None
    )


def _mixer(rotors):
    """The ``(4, 4)`` matrix from rotor thrusts [N] to ``[T, Mx, My, Mz]``.

    Jaxterity's matrix is in squared speeds; thrust is ``k_f`` times those.
    """
    import numpy as np
    from jaxterity.actuators import thrust_moment_matrix

    return np.asarray(thrust_moment_matrix(rotors), dtype=np.float64) / np.asarray(
        rotors.k_f, dtype=np.float64
    )


def _rotor_ode(params, mixer):
    """``f(state, thrusts) -> dstate``: the rigid body driven by four rotors."""
    import jax.numpy as jnp

    body = quadrotor_ode(params)

    def x500(state, thrusts):
        return body(state, jnp.asarray(mixer) @ thrusts)

    return x500


def _dynamics_factory():
    """Closed-form X500 dynamics: ``(f, (13,), (4,))`` with rotor thrusts [N]."""
    upstream = _upstream()
    f = _rotor_ode(reduced_params(upstream.load()), _mixer(upstream.rotors()))
    return f, (13,), (4,)


class _X500Config(ZooDeploymentConfig):
    """The entry, plus the C a build of it writes beside the solver's."""

    def controller_sources(self, spec) -> dict[str, str]:
        """``x500_controller.c`` and ``.h`` for the solver built from ``spec``."""
        import numpy as np

        upstream = _upstream()
        vehicle = reduced_params(upstream.load())
        return controller_sources(
            model=spec.name,
            k_f=float(upstream.K_F),
            max_speed=float(upstream.MAX_SPEED),
            input_reference=spec.input_reference,
            state_reference=spec.state_reference,
            stage_s=spec.time_horizon_s / spec.horizon_steps,
            mass=vehicle["m"],
            inertia=vehicle["I"],
            gravity=vehicle["g"],
            allocation=np.linalg.inv(_mixer(upstream.rotors())).tolist(),
        )


_HOVER_AT_ORIGIN = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def config() -> ZooDeploymentConfig:
    return _X500Config(
        name="x500",
        source_factory=_source,
        target=MOCK_CORTEX_A,
        template="TrackingMPC",
        dtype="float64",
        n_steps=50,
        description=(
            "X500-class quadrotor, 2.06 kg, 13-state floating base driven by "
            "four rotor thrusts, each bounded. Nominal values, not calibrated. "
            "Generated code, exercised in simulation only."
        ),
        license=(
            "MIT (Jaxility zoo entry); the robot model in Jaxterity's zoo is "
            "BSD-3-Clause (PX4/PX4-gazebo-models)."
        ),
        upstream_status="real-robot",
        remaining_work=(
            "Large-attitude cost: quaternion error is penalised component by "
            "component, which holds near level.",
            "Motor speed lag and rotor drag in the controller's model.",
            "Values calibrated from a vehicle: these are the model's nominal ones.",
            "Run on a board and on a vehicle: neither has been done.",
        ),
        jax_dynamics_factory=_dynamics_factory,
        # Stage cost on y = [x; u]; the input cost is about the hover thrusts.
        template_options={
            "Q": (
                (20.0, 20.0, 20.0)  # position
                + (5.0, 5.0, 5.0, 5.0)  # quaternion
                + (2.0, 2.0, 2.0)  # world velocity
                + (0.5, 0.5, 0.5)  # body rate
            ),
            "R": (0.1, 0.1, 0.1, 0.1),
            "initial_state": (0.1,) + _HOVER_AT_ORIGIN[1:],
            "reference_trajectory": (_HOVER_AT_ORIGIN,),
            "input_reference": (_HOVER_THRUST,) * 4,
            "input_bounds": ((0.0,) * 4, (_MAX_THRUST,) * 4),
            "horizon_steps": 20,
            "time_horizon_s": 1.0,
        },
    )
