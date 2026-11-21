# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Every shipped template's host build passes its translation validation.

The host stage judges by the ``acados-c-host`` rows (``test/EQUIVALENCE.md``),
set from what the compiled C achieves. Each template is built for the host on
the plant its own tests use and validated over the default sweep of initial
states: the LQR and the tracking MPC on a cart-pole, the WBC on a 2-DOF
manipulator, the centroidal MPC on a double integrator under gravity, the
multi-contact centroidal MPC on a two-contact single rigid body.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_for_target
from jaxility.lowering import translate
from jaxility.targets import current_host_target
from jaxility.templates import (
    WBCTask,
    centroidal_mpc,
    lqr,
    multi_contact_centroidal_mpc,
    set_reference_trajectory,
    tracking_mpc,
    wbc,
)
from jaxility.testing import index_quantities, validate_translation

jax.config.update("jax_enable_x64", True)


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


pytestmark = pytest.mark.skipif(
    not _tera_available(), reason="t_renderer required for host build"
)


def _cartpole(state, control):
    g, mp, mc, length = 9.81, 0.1, 1.0, 0.5
    theta, x_dot, theta_dot = state[1], state[2], state[3]
    sin_t, cos_t = jnp.sin(theta), jnp.cos(theta)
    denom = mc + mp * sin_t * sin_t
    x_ddot = (control[0] + mp * sin_t * (length * theta_dot**2 + g * cos_t)) / denom
    theta_ddot = (
        -control[0] * cos_t
        - mp * length * theta_dot**2 * cos_t * sin_t
        - (mc + mp) * g * sin_t
    ) / (length * denom)
    return jnp.array([x_dot, theta_dot, x_ddot, theta_ddot])


def _manipulator(state, control):
    return jnp.array([state[2], state[3], control[0], control[1]])


def _centroidal(state, wrench):
    return jnp.array(
        [state[3], state[4], state[5], wrench[0], wrench[1], wrench[2] - 9.81]
    )


_MASS = 40.0
_P0 = jnp.array([0.1, 0.05, 0.0])
_P1 = jnp.array([-0.1, -0.05, 0.0])
_G = jnp.array([0.0, 0.0, -9.81])


def _srbd2(state, u):
    c, cdot, f0, f1 = state[0:3], state[3:6], u[0:3], u[3:6]
    ldot = jnp.cross(_P0 - c, f0) + jnp.cross(_P1 - c, f1)
    return jnp.concatenate([cdot, (f0 + f1) / _MASS + _G, ldot])


def _lqr(cf: Any) -> Any:
    return lqr(
        cf,
        Q=(10.0, 10.0, 1.0, 1.0),
        R=(0.1,),
        initial_state=(0.0, 0.2, 0.0, 0.0),
        input_bounds=((-20.0,), (20.0,)),
        name="tv_lqr",
        horizon_steps=20,
        time_horizon_s=1.0,
    )


REFERENCE = [(0.5, 0.0, 0.0, 0.0)] * 21


def _tracking(cf: Any) -> Any:
    return tracking_mpc(
        cf,
        Q=(10.0, 10.0, 1.0, 1.0),
        R=(0.1,),
        initial_state=(0.0, 0.0, 0.0, 0.0),
        reference_trajectory=REFERENCE,
        input_bounds=((-20.0,), (20.0,)),
        name="tv_tracking",
        horizon_steps=20,
        time_horizon_s=1.0,
    )


def _wbc(cf: Any) -> Any:
    zero4, zero2 = (0.0,) * 4, (0.0,) * 2
    tasks = [
        WBCTask(
            name="stabilise",
            priority=10.0,
            state_weight=(1.0, 1.0, 0.0, 0.0),
            input_weight=zero2,
            state_reference=zero4,
            input_reference=zero2,
        ),
        WBCTask(
            name="damp",
            priority=1.0,
            state_weight=(0.0, 0.0, 1.0, 1.0),
            input_weight=(0.05, 0.05),
            state_reference=zero4,
            input_reference=zero2,
        ),
    ]
    return wbc(
        cf,
        tasks=tasks,
        initial_state=(0.5, -0.3, 0.0, 0.0),
        horizon_steps=10,
        time_horizon_s=0.5,
        input_bounds=((-5.0, -5.0), (5.0, 5.0)),
        name="tv_wbc",
    )


def _centroidal_mpc(cf: Any) -> Any:
    return centroidal_mpc(
        cf,
        Q=(100.0, 100.0, 100.0, 10.0, 10.0, 10.0),
        R=(0.001, 0.001, 0.001),
        initial_com_state=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        target_com_state=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        wrench_reference=(0.0, 0.0, 9.81),
        wrench_bounds=((-50.0, -50.0, 0.0), (50.0, 50.0, 100.0)),
        horizon_steps=15,
        time_horizon_s=0.5,
        name="tv_centroidal",
    )


def _multi_contact(cf: Any) -> Any:
    return multi_contact_centroidal_mpc(
        cf,
        Q=(10.0,) * 9,
        R=(0.01,) * 6,
        initial_com_state=(0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        target_com_state=(0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        force_reference=(0.0, 0.0, _MASS * 9.81 / 2) * 2,
        contact_active=(True, True),
        horizon_steps=10,
        time_horizon_s=0.5,
        name="tv_multi_contact",
    )


# (name, dynamics, shapes, spec, position indices, velocity indices)
TEMPLATES: list[tuple[str, Callable, tuple, Callable, tuple, tuple]] = [
    ("lqr", _cartpole, ((4,), (1,)), _lqr, (0, 1), (2, 3)),
    ("tracking_mpc", _cartpole, ((4,), (1,)), _tracking, (0, 1), (2, 3)),
    ("wbc", _manipulator, ((4,), (2,)), _wbc, (0, 1), (2, 3)),
    (
        "centroidal_mpc",
        _centroidal,
        ((6,), (3,)),
        _centroidal_mpc,
        (0, 1, 2),
        (3, 4, 5),
    ),
    (
        "multi_contact_centroidal_mpc",
        _srbd2,
        ((9,), (6,)),
        _multi_contact,
        (0, 1, 2),
        (3, 4, 5),
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "f", "shapes", "make_spec", "position", "velocity"),
    TEMPLATES,
    ids=[t[0] for t in TEMPLATES],
)
def test_every_shipped_template_passes_its_translation_validation(
    tmp_path: Path, name, f, shapes, make_spec, position, velocity
) -> None:
    cf = translate(f, in_shapes=shapes, name=f"tv_{name}")
    spec = make_spec(cf)
    bundle = build_for_target(
        dynamics=cf,
        spec=spec,
        target=current_host_target(),
        source_attestation_handle=bytes.fromhex("5d" * 32),
        work_dir=tmp_path / "build",
        build_timestamp_utc=0,
    )
    if name == "tracking_mpc":
        set_reference_trajectory(bundle.solver, REFERENCE)
    report = validate_translation(
        bundle,
        f,
        cf,
        source_model="blake3:" + "5d" * 32,
        n_steps=spec.horizon_steps,
        dt_s=spec.time_horizon_s / spec.horizon_steps,
        quantities=index_quantities(position=position, velocity=velocity),
    )
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    assert len(report.sweep) == 1 + 2 * len(spec.initial_state)
    assert np.all([s.judged for s in report.sweep])
