# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The ``x500`` entry's generated rotor speed controller, run in closed loop.

The project the build exports is compiled with ``make`` and its C functions are
called with the state of Jaxterity's ``rotor_dynamics``, which has the rotor
drag the controller's model leaves out. Nominal values, simulation only.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

if find_spec("jaxterity") is None or find_spec("jaxterity.zoo.x500") is None:
    pytest.skip(
        "installed jaxterity predates the X500 zoo entry (no zoo.x500)",
        allow_module_level=True,
    )

PERIOD_S = 0.02  # one controller step
SUBSTEPS = 10  # RK4 steps of the plant per controller step

_STATE = ctypes.POINTER(ctypes.c_double)
HOVER = np.array([0.0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0])


def _array(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


def _ptr(array: np.ndarray):
    return array.ctypes.data_as(_STATE)


class _Controller:
    """One ``x500_controller`` object of the compiled project."""

    def __init__(self, lib: ctypes.CDLL, reference=HOVER) -> None:
        self.lib = lib
        self.handle = lib.x500_controller_create()
        assert self.handle
        assert self.set_reference(reference) == 0

    def set_reference(self, reference) -> int:
        return self.lib.x500_controller_set_reference(
            self.handle, _ptr(_array(reference))
        )

    def step(self, state, speeds: np.ndarray | None = None):
        speeds = np.full(4, -7.0) if speeds is None else speeds
        status = self.lib.x500_controller_step(
            self.handle, _ptr(_array(state)), _ptr(speeds)
        )
        return status, speeds

    def __del__(self) -> None:
        if getattr(self, "handle", None):
            self.lib.x500_controller_free(self.handle)


def _build_and_load(root: Path, **build_options):
    """The host build under ``root``, its exported project compiled and loaded."""
    from jaxility import build, export_project
    from jaxility.acados_env import ensure_acados
    from jaxility.errors import ToolchainError

    try:
        ensure_acados()
    except ToolchainError as exc:
        pytest.skip(f"acados is not usable: {exc}")
    if shutil.which("make") is None:
        pytest.skip("make is required to compile the exported project")
    bundle = build("x500", target="host", work_dir=root / "build", **build_options)
    project = export_project(bundle, root / "project")
    done = subprocess.run(
        ["make", "-C", str(project.project_dir), project.library_name],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "warning" not in done.stderr.lower(), done.stderr

    lib = ctypes.CDLL(str(Path(project.project_dir) / project.library_name))
    if "x500_controller.c" in os.listdir(Path(project.project_dir) / "src"):
        lib.x500_controller_create.restype = ctypes.c_void_p
        lib.x500_controller_set_reference.argtypes = [ctypes.c_void_p, _STATE]
        lib.x500_controller_step.argtypes = [ctypes.c_void_p, _STATE, _STATE]
        lib.x500_controller_free.argtypes = [ctypes.c_void_p]
    return bundle, lib


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    return _build_and_load(tmp_path_factory.mktemp("x500"))


@pytest.fixture(scope="module")
def plant():
    """``plant(state, speeds)``: the state one controller period later."""
    import jax
    import jax.numpy as jnp
    from jaxterity.zoo import x500

    jax.config.update("jax_enable_x64", True)
    f = x500.rotor_dynamics()
    h = PERIOD_S / SUBSTEPS

    def substep(_, state_and_speeds):
        x, w = state_and_speeds
        k1 = f(x, w)
        k2 = f(x + h / 2 * k1, w)
        k3 = f(x + h / 2 * k2, w)
        k4 = f(x + h * k3, w)
        y = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y.at[3:7].set(y[3:7] / jnp.linalg.norm(y[3:7])), w

    period = jax.jit(lambda x, w: jax.lax.fori_loop(0, SUBSTEPS, substep, (x, w))[0])
    return lambda x, w: np.asarray(period(jnp.asarray(x), jnp.asarray(w)))


def _fly(lib, plant, *, reference=HOVER, start=HOVER, seconds=6.0):
    """States ``(n + 1, 13)`` and rotor speed commands ``(n, 4)`` of a flight."""
    controller = _Controller(lib, reference)
    states, commands = [np.array(start, dtype=float)], []
    for _ in range(round(seconds / PERIOD_S)):
        status, speeds = controller.step(states[-1])
        assert status == 0
        commands.append(speeds)
        states.append(plant(states[-1], speeds))
    return np.array(states), np.array(commands)


def _last_outside(error: np.ndarray, band: float) -> float:
    """The time after which ``error`` stays within ``band``, s."""
    outside = np.nonzero(error > band)[0]
    return 0.0 if outside.size == 0 else float(outside[-1] + 1) * PERIOD_S


def test_hover_is_held_at_the_hover_speeds(built, plant) -> None:
    from jaxterity.zoo import x500

    states, commands = _fly(built[1], plant, seconds=2.0)

    assert np.abs(states[:, :3]).max() < 1e-6
    np.testing.assert_allclose(
        commands, float(x500.hover_rotor_speeds()[0]), rtol=0.0, atol=1e-3
    )


def test_hover_is_recovered_from_a_disturbance(built, plant) -> None:
    """0.3 m off, rolled 10 degrees and moving: within 5 cm from 1.5 s on,
    and then no rotor near either bound."""
    from jaxterity.zoo import x500

    start = HOVER.copy()
    start[:3] = (0.2, -0.2, 0.1)
    start[3:5] = (np.cos(np.radians(5.0)), np.sin(np.radians(5.0)))
    start[7] = 0.3
    states, commands = _fly(built[1], plant, start=start)

    distance = np.linalg.norm(states[:, :3], axis=1)
    assert _last_outside(distance, 0.05) <= 1.5
    assert distance[-1] < 1e-3
    hovering = commands[round(1.5 / PERIOD_S) :]
    assert hovering.min() > 0.25 * x500.MAX_SPEED
    assert hovering.max() < 0.95 * x500.MAX_SPEED


@pytest.mark.parametrize("axis", [0, 2], ids=["x", "z"])
def test_one_metre_step_settles(built, plant, axis: int) -> None:
    """Within 5 % from 1.5 s on, overshoot under 2 %, then no steady error."""
    from jaxterity.zoo import x500

    reference = HOVER.copy()
    reference[axis] = 1.0
    states, commands = _fly(built[1], plant, reference=reference)

    along = states[:, axis]
    assert along.max() < 1.02
    assert _last_outside(np.abs(along - 1.0), 0.05) <= 1.5
    assert abs(along[-1] - 1.0) < 1e-3
    assert np.abs(np.delete(states[:, :3], axis, axis=1)).max() < 0.1
    assert commands.min() >= 0.0 and commands.max() <= x500.MAX_SPEED
    hovering = commands[round(3.0 / PERIOD_S) :]
    assert hovering.min() > 0.25 * x500.MAX_SPEED
    assert hovering.max() < 0.95 * x500.MAX_SPEED


@pytest.mark.parametrize(
    "index,value,expected",
    [(2, 100.0, 1000.0), (2, -100.0, 0.0)],
    ids=["far above", "far below"],
)
def test_a_demand_no_rotor_set_meets_ends_at_the_bounds(
    built, index: int, value: float, expected: float
) -> None:
    reference = HOVER.copy()
    reference[index] = value
    controller = _Controller(built[1], reference)

    for _ in range(3):
        status, speeds = controller.step(HOVER)
        assert status == 0
        assert speeds.min() >= 0.0 and speeds.max() <= 1000.0
        np.testing.assert_allclose(speeds, expected, rtol=0.0, atol=1e-2)


def test_a_spin_no_rotor_set_stops_at_once_stays_within_bounds(built) -> None:
    spinning = HOVER.copy()
    spinning[12] = 50.0  # rad/s about body z
    status, speeds = _Controller(built[1]).step(spinning)

    assert status == 0
    assert speeds.min() >= 0.0 and speeds.max() <= 1000.0
    # The counter-clockwise rotors, whose reaction torque opposes the spin.
    np.testing.assert_allclose(speeds[:2], 1000.0, rtol=0.0, atol=1e-2)
    assert speeds[2:].max() < 900.0


def test_the_solver_holds_each_rotor_s_thrust_bounds(built) -> None:
    """The acados solver itself, whose controls are the thrusts."""
    from jaxterity.zoo import x500

    solver = built[0].solver
    nodes = solver.ocp.solver_options.N_horizon
    reference = HOVER.copy()
    reference[12] = 50.0
    solver.set(0, "lbx", reference)
    solver.set(0, "ubx", reference)
    assert solver.solve() == 0
    thrusts = np.array([solver.get(k, "u") for k in range(nodes)])

    highest = x500.K_F * x500.MAX_SPEED**2
    assert thrusts.min() >= -1e-6 and thrusts.max() <= highest + 1e-6
    assert thrusts.max() > highest - 1e-6  # a bound is active


def test_a_quaternion_s_sign_and_length_do_not_matter(built) -> None:
    reference = HOVER.copy()
    reference[0] = 0.5
    tilted = HOVER.copy()
    tilted[3:7] = (np.cos(0.1), np.sin(0.1), 0.0, 0.0)
    commands = []
    for scale in (1.0, -1.0, 3.0):
        state = tilted.copy()
        state[3:7] *= scale
        status, speeds = _Controller(built[1], reference).step(state)
        assert status == 0
        commands.append(speeds)

    np.testing.assert_allclose(commands[1], commands[0], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(commands[2], commands[0], rtol=0.0, atol=1e-6)


def test_a_build_reference_of_the_other_quaternion_sign(built, tmp_path: Path) -> None:
    """A build whose own reference is hover written as ``-q`` commands, before
    any ``set_reference``, what the ordinary build does (another model name, so
    its library is its own)."""
    negated = HOVER.copy()
    negated[3] = -1.0
    _, lib = _build_and_load(
        tmp_path,
        template_options={
            "reference_trajectory": (tuple(negated),),
            "name": "x500_negated",
        },
    )
    lib.x500_negated_controller_create.restype = ctypes.c_void_p
    lib.x500_negated_controller_step.argtypes = [ctypes.c_void_p, _STATE, _STATE]
    lib.x500_negated_controller_free.argtypes = [ctypes.c_void_p]
    tilted = HOVER.copy()
    tilted[3:5] = (np.cos(0.1), np.sin(0.1))
    handle = lib.x500_negated_controller_create()
    speeds = np.zeros(4)
    status = lib.x500_negated_controller_step(handle, _ptr(tilted), _ptr(speeds))
    lib.x500_negated_controller_free(handle)
    ordinary_status, ordinary = _Controller(built[1]).step(tilted)

    assert status == 0 and ordinary_status == 0
    np.testing.assert_allclose(speeds, ordinary, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    "index,value",
    [(0, np.nan), (12, np.inf), (3, 0.0)],
    ids=["nan", "inf", "no quaternion"],
)
def test_a_state_that_cannot_be_used_gives_no_command(
    built, index: int, value: float
) -> None:
    controller = _Controller(built[1])
    state = HOVER.copy()
    state[index] = value

    status, speeds = controller.step(state)
    assert status == -1
    assert speeds.tolist() == [-7.0] * 4  # untouched
    assert controller.set_reference(state) == -1
    # The reference is unchanged and the next good state is flown.
    status, speeds = controller.step(HOVER)
    assert status == 0
    np.testing.assert_allclose(speeds, 769.5635, rtol=0.0, atol=1e-2)


def test_a_failed_solve_gives_no_command(built, plant) -> None:
    """A setpoint 100 m away is more than this linearised solver takes: the QP
    fails, the caller gets the status and the commands are left alone."""
    from jaxterity.zoo import x500

    reference = HOVER.copy()
    reference[0] = 100.0
    controller = _Controller(built[1], reference)
    state, speeds = HOVER.copy(), np.full(4, -7.0)
    for _ in range(round(3.0 / PERIOD_S)):
        before = speeds.copy()
        status, speeds = controller.step(state, speeds)
        if status != 0:
            break
        state = plant(state, speeds)

    assert status > 0
    np.testing.assert_array_equal(speeds, before)
    # Given a near setpoint again, the same object solves from the hover state.
    assert controller.set_reference(HOVER) == 0
    status, speeds = controller.step(HOVER)
    assert status == 0
    np.testing.assert_allclose(
        speeds, float(x500.hover_rotor_speeds()[0]), rtol=0.0, atol=1.0
    )
