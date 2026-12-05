# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The ``x500`` entry's generated rotor speed controller, run in closed loop.

The project the build exports is compiled with ``make`` and its C functions are
called with the state of Jaxterity's ``rotor_dynamics``, which has the rotor
drag the controller's model leaves out. Nominal values, simulation only.

A solve is made to fail from here by crossing the solver's own thrust bounds,
leaving its quadratic program no iterations, or making its step not a number:
each needs the controller object's first member to be the solver's capsule.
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
HOVER_SPEED = 769.5635  # rad/s, each rotor
# Where a command came from, as the header numbers them.
SOLVER, PLAN, FALLBACK, BLIND = 0, 1, 2, 3


def _array(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


def _ptr(array: np.ndarray):
    return array.ctypes.data_as(_STATE)


def _at(position=(0, 0, 0), q=(1, 0, 0, 0), velocity=(0, 0, 0), rate=(0, 0, 0)):
    """A state, or a setpoint."""
    return _array([*position, *q, *velocity, *rate])


def _about(axis: int, angle: float) -> tuple[float, ...]:
    """The quaternion of a turn of ``angle`` rad about x, y or z (0, 1, 2)."""
    q = [np.cos(angle / 2), 0.0, 0.0, 0.0]
    q[1 + axis] = np.sin(angle / 2)
    return tuple(q)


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

    def source(self) -> int:
        self.lib.x500_controller_source.argtypes = [ctypes.c_void_p]
        return self.lib.x500_controller_source(self.handle)

    def _solver_part(self, name: str) -> int:
        capsule = ctypes.cast(self.handle, ctypes.POINTER(ctypes.c_void_p))[0]
        get = getattr(self.lib, f"x500_acados_get_nlp_{name}")
        get.argtypes, get.restype = [ctypes.c_void_p], ctypes.c_void_p
        return get(capsule)

    def break_solver(self, broken: bool = True) -> None:
        """A lowest thrust above the highest: no solve succeeds until undone."""
        parts = [self._solver_part(n) for n in ("config", "dims", "in", "out")]
        lowest = np.full(4, 100.0 if broken else 0.0)
        set_ = self.lib.ocp_nlp_constraints_model_set
        set_.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_char_p, _STATE]
        set_(*parts, 0, b"lbu", _ptr(lowest))

    def _set_option(self, name: bytes, value) -> None:
        parts = [self._solver_part(n) for n in ("config", "opts")]
        set_ = self.lib.ocp_nlp_solver_opts_set
        set_.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_char_p, ctypes.c_void_p]
        set_(*parts, name, ctypes.byref(value))

    def limit_qp_iterations(self, most: int) -> None:
        """The quadratic program may take ``most`` iterations (built with 50)."""
        self._set_option(b"qp_iter_max", ctypes.c_int(most))

    def set_step_length(self, length: float) -> None:
        """The share of the quadratic program's step a solve takes (built: 1)."""
        self._set_option(b"globalization_fixed_step_length", ctypes.c_double(length))

    def multipliers(self) -> np.ndarray:
        """The solver's multipliers, every stage."""
        parts = [self._solver_part(n) for n in ("config", "dims", "out")]
        get = self.lib.ocp_nlp_out_get
        get.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_char_p, _STATE]
        values = []
        for stage in range(21):
            for name in (b"lam",) if stage == 20 else (b"lam", b"pi"):
                held = np.zeros(34)  # the longest, stage 0's bounds
                get(*parts, stage, name, _ptr(held))
                values.append(held)
        return np.array(values)

    def planned_speeds(self, stage: int) -> np.ndarray:
        """The rotor speeds of ``stage`` of the solver's present plan."""
        from jaxterity.zoo import x500

        parts = [self._solver_part(n) for n in ("config", "dims", "out")]
        thrusts = np.zeros(4)
        get = self.lib.ocp_nlp_out_get
        get.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_char_p, _STATE]
        get(*parts, stage, b"u", _ptr(thrusts))
        return np.minimum(np.sqrt(np.maximum(thrusts, 0) / x500.K_F), x500.MAX_SPEED)

    def tracked_reference(self) -> np.ndarray:
        """What the last step gave the solver to track: state, then thrusts."""
        parts = [self._solver_part(n) for n in ("config", "dims", "in")]
        reference = np.zeros(17)
        get = self.lib.ocp_nlp_cost_model_get
        get.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_char_p, _STATE]
        get(*parts, 0, b"yref", _ptr(reference))
        return reference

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
        assert (status, controller.source()) == (0, SOLVER)
        commands.append(speeds)
        states.append(plant(states[-1], speeds))
    return np.array(states), np.array(commands)


def _tilt(states: np.ndarray) -> np.ndarray:
    """The angle between the body's z axis and the world's, rad."""
    up = 1 - 2 * (states[..., 4] ** 2 + states[..., 5] ** 2)
    return np.arccos(np.clip(up, -1.0, 1.0))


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
def test_a_far_demand_stays_within_the_rotor_bounds(
    built, plant, index: int, value: float, expected: float
) -> None:
    """The first second of a climb or a descent of 100 m reaches a bound and
    passes neither."""
    reference = HOVER.copy()
    reference[index] = value
    _, commands = _fly(built[1], plant, reference=reference, seconds=1.0)

    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert np.abs(commands - expected).min() < 1e-2


# setpoint, seconds flown, time by which it stays within 5 cm
FAR_STEPS = {
    "10 m ahead": ((10, 0, 0), 15.0, 8.0),
    "20 m ahead": ((20, 0, 0), 22.0, 15.0),
    "50 m ahead": ((50, 0, 0), 42.0, 36.0),
    "10 m up": ((0, 0, 10), 12.0, 7.0),
    "10 m down": ((0, 0, -10), 12.0, 7.0),
}


@pytest.mark.parametrize("name", FAR_STEPS)
def test_a_far_step_arrives_and_settles(built, plant, name: str) -> None:
    """No failed solve, no rotor bound passed; the height lost and the
    overshoot under 2 cm, the tilt under 35 degrees, the speed under 2.5 m/s."""
    target, seconds, by = FAR_STEPS[name]
    target = np.array(target, dtype=float)
    length = np.linalg.norm(target)
    states, commands = _fly(  # _fly asserts the status of every call
        built[1], plant, reference=_at(target), seconds=seconds
    )

    position = states[:, :3]
    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert position[:, 2].min() > min(target[2], 0.0) - 0.02  # height lost
    assert (position @ target / length).max() < length + 0.02  # overshoot
    distance = np.linalg.norm(position - target, axis=1)
    assert _last_outside(distance, 0.05) <= by
    assert distance[-1] < 1e-2
    assert _tilt(states).max() < np.radians(35.0)
    assert np.linalg.norm(states[:, 7:10], axis=1).max() < 2.5
    # Half of the rate guard's 8 rad/s, roll and pitch together.
    assert np.hypot(states[:, 10], states[:, 11]).max() < 4.0


def test_a_far_setpoint_with_another_heading_is_reached(built, plant) -> None:
    target = _at((10, 0, 3), _about(2, np.pi))
    states, commands = _fly(built[1], plant, reference=target, seconds=15.0)

    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert np.linalg.norm(states[-1, :3] - target[:3]) < 1e-2
    assert abs(states[-1, 6]) > np.cos(np.radians(0.5))  # half a turn about z
    assert _tilt(states).max() < np.radians(35.0)


def test_a_setpoint_far_in_every_part_is_flown_at_the_limits(built, plant) -> None:
    wild = _at((1e6, -1e6, 1e6), (0.1, 0.7, -0.5, 0.3), (1e3, 1e3, -1e3), (50,) * 3)
    states, commands = _fly(built[1], plant, reference=wild, seconds=10.0)

    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert _tilt(states).max() < np.radians(35.0)
    assert np.linalg.norm(states[:, 7:10], axis=1).max() < 4.0


# name: (setpoint beyond a limit, the same at the limit, the same short of it)
_FROM = _at((3.0, -2.0, 5.0))
_P = _FROM[:3]
LIMITS = {
    "reach, horizontal": (
        _at(_P + (30, 40, 0)),
        _at(_P + (0.6, 0.8, 0)),
        _at(_P + (0.54, 0.72, 0)),
    ),
    "reach, up": (_at(_P + (0, 0, 30)), _at(_P + (0, 0, 1)), _at(_P + (0, 0, 0.9))),
    "reach, down": (_at(_P - (0, 0, 30)), _at(_P - (0, 0, 1)), _at(_P - (0, 0, 0.9))),
    "speed, horizontal": (
        _at(_P, velocity=(30, 40, 0)),
        _at(_P, velocity=(1.2, 1.6, 0)),
        _at(_P, velocity=(1.08, 1.44, 0)),
    ),
    "speed, up": (
        _at(_P, velocity=(0, 0, 30)),
        _at(_P, velocity=(0, 0, 2.0)),
        _at(_P, velocity=(0, 0, 1.8)),
    ),
    "speed, down": (
        _at(_P, velocity=(0, 0, -30)),
        _at(_P, velocity=(0, 0, -2.0)),
        _at(_P, velocity=(0, 0, -1.8)),
    ),
    "tilt": (
        _at(_P, _about(0, 2.0)),
        _at(_P, _about(0, 0.45)),
        _at(_P, _about(0, 0.4)),
    ),
    "heading": (
        _at(_P, _about(2, 2.5)),
        _at(_P, _about(2, 0.8)),
        _at(_P, _about(2, 0.7)),
    ),
    "body rate": (
        _at(_P, rate=(50, -50, 50)),
        _at(_P, rate=(1.5, -1.5, 1.5)),
        _at(_P, rate=(1.35, -1.35, 1.35)),
    ),
}


# From rest, a 1 m climb or descent asks for more than the rotors have: these
# two start on their way, so that the limit shows in the command.
VERTICAL_SPEED = {"reach, up": 1.5, "reach, down": -1.5}


@pytest.mark.parametrize("name", LIMITS)
def test_a_setpoint_beyond_a_limit_is_tracked_at_the_limit(built, name: str) -> None:
    state = _FROM.copy()
    state[9] = VERTICAL_SPEED.get(name, 0.0)
    commands = []
    for setpoint in LIMITS[name]:
        status, speeds = _Controller(built[1], setpoint).step(state)
        assert status == 0
        commands.append(speeds)
    beyond, at, short = commands

    np.testing.assert_allclose(beyond, at, rtol=0.0, atol=1e-6)
    assert np.abs(short - at).max() > 0.5  # rad/s: the limit is not lower


LIMIT_DEFAULTS = {
    "REACH_XY_M": 1.0,
    "REACH_UP_M": 1.0,
    "REACH_DOWN_M": 1.0,
    "SPEED_XY_M_S": 2.0,
    "SPEED_Z_M_S": 2.0,
    "TILT_RAD": 0.45,
    "YAW_REACH_RAD": 0.8,
    "RATE_RAD_S": 1.5,
    "PERIOD_S": 0.02,
    "PLAN_CALLS": 10,
    "FALLBACK_TILT_RAD": 0.35,
    "DESCENT_M_S": 0.7,
    "GUARD_TILT_RAD": 1.2,
    "GUARD_RATE_RAD_S": 8.0,
    "RESUME_TILT_RAD": 0.6,
    "RESUME_RATE_RAD_S": 2.0,
    "RESUME_SINK_M_S": 1.3,
    "RESUME_WAIT_S": 1.0,
    "LIFT_MIN": 0.6,
    "LIFT_MAX": 1.0,
    "LIFT_TIME_S": 0.5,
    "RESUME_YAW_LIFT": 0.9,
    "RESUME_YAW_RAD_S": 1.0,
    "RESUME_YAW_WAIT_S": 2.0,
}


def test_each_limit_is_named_with_its_unit_in_the_header_and_readme(built) -> None:
    import re

    import jaxility.zoo.x500

    header = built[0].solver.ocp.code_gen_opts.code_export_directory
    header = (Path(header) / "x500_controller.h").read_text()
    readme = (Path(jaxility.zoo.x500.__file__).parent / "README.md").read_text()
    for name, value in LIMIT_DEFAULTS.items():
        macro = f"X500_CONTROLLER_{name}"
        line = re.search(rf"#define {macro} (\S+) /\* .+ \*/", header)
        assert line, macro
        assert float(line.group(1)) == value, macro
        assert macro in readme, macro


def test_the_tracked_attitude_is_on_the_state_s_side(unguarded) -> None:
    """q and -q are one attitude, and the componentwise cost goes the short way
    only to the nearer of the two: nearly inverted, that is not the one the
    setpoint was written with. The default guard keeps the solver from such a
    state; a guard set higher does not."""
    state = _at(q=_about(0, np.radians(170)))
    controller = _Controller(unguarded, _at(q=_about(0, -0.4)))
    controller.step(state)

    tracked = controller.tracked_reference()
    assert tracked[3:7] @ state[3:7] > 0.0
    np.testing.assert_allclose(tracked[3:7], np.negative(_about(0, -0.4)), atol=1e-12)


def test_a_flipped_quaternion_sign_between_calls_changes_nothing(built) -> None:
    state = _at((0.2, -0.1, 0.1), _about(0, 0.1))
    flipped = state.copy()
    flipped[3:7] *= -1
    commands = []
    for second in (state, flipped):
        controller = _Controller(built[1])
        assert controller.step(state)[0] == 0
        status, speeds = controller.step(second)
        assert status == 0
        commands.append(speeds)

    np.testing.assert_allclose(commands[1], commands[0], rtol=0.0, atol=1e-6)


@pytest.fixture(scope="module")
def windy():
    """``windy(state, speeds, wind)``: one controller period later, in wind."""
    import jax
    import jax.numpy as jnp
    from jaxterity.zoo import x500

    jax.config.update("jax_enable_x64", True)
    f = x500.rotor_dynamics()
    h = PERIOD_S / SUBSTEPS

    @jax.jit
    def period(x, w, wind):
        for _ in range(SUBSTEPS):
            k1 = f(x, w, wind)
            k2 = f(x + h / 2 * k1, w, wind)
            k3 = f(x + h / 2 * k2, w, wind)
            k4 = f(x + h * k3, w, wind)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            x = x.at[3:7].set(x[3:7] / jnp.linalg.norm(x[3:7]))
        return x

    return lambda x, w, wind: np.asarray(period(x, w, jnp.asarray(wind)))


# wind in world axes [m/s], time by which it is within 2 cm of the setpoint
WINDS = {
    "3 ahead": ((3.0, 0, 0), 6.0),
    "6 ahead": ((6.0, 0, 0), 6.0),
    "6 side": ((0, -6.0, 0), 6.0),
    "12 ahead": ((12.0, 0, 0), 9.0),
}


@pytest.mark.parametrize("name", WINDS)
def test_a_steady_wind_is_taken_up(built, windy, name: str) -> None:
    wind, by = WINDS[name]
    controller = _Controller(built[1])
    state, distance = HOVER, []
    for _ in range(round(12.0 / PERIOD_S)):
        status, speeds = controller.step(state)
        assert (status, controller.source()) == (0, SOLVER)
        state = windy(state, speeds, np.array(wind, dtype=float))
        distance.append(np.linalg.norm(state[:3]))
        assert np.hypot(state[10], state[11]) < 4.0  # rad/s

    assert max(distance) < 0.3  # the push itself, before it is taken up
    assert _last_outside(np.array(distance), 0.02) <= by
    assert distance[-1] < 0.01


@pytest.mark.parametrize("size", [0.05, 0.2, 0.4])
@pytest.mark.parametrize("axis", [0, 2], ids=["x", "z"])
def test_a_short_step_is_not_taken_for_a_push(built, plant, axis, size) -> None:
    """From rest, as a 1 m step: no more than 2 mm past."""
    reference = HOVER.copy()
    reference[axis] = size
    states, _ = _fly(built[1], plant, reference=reference)

    assert states[:, axis].max() < size + 0.002
    assert _last_outside(np.abs(states[:, axis] - size), 0.05 * size) <= 1.5


def _hold(controller, state, calls: int, setpoint=None) -> None:
    for _ in range(calls):
        if setpoint is not None:
            assert controller.set_reference(setpoint) == 0
        assert controller.step(state)[0] == 0


def test_the_trim_is_bounded(built) -> None:
    """A vehicle held 0.2 m short for 20 s: 0.3 m more is tracked, no more."""
    controller = _Controller(built[1], _at((0, 0, 0.2)))
    _hold(controller, HOVER, 1000)

    np.testing.assert_allclose(controller.tracked_reference()[:3], (0, 0, 0.5))


def test_the_trim_waits_for_a_second_of_holding_one_setpoint(built) -> None:
    """Setting the same setpoint on every call does not restart the wait; a
    new one does, and what was summed stays."""
    controller = _Controller(built[1], _at((0, 0, 0.2)))
    _hold(controller, HOVER, 50, setpoint=_at((0, 0, 0.2)))
    np.testing.assert_allclose(controller.tracked_reference()[:3], (0, 0, 0.2))
    _hold(controller, HOVER, 10, setpoint=_at((0, 0, 0.2)))
    summed = controller.tracked_reference()[2] - 0.2
    assert 0.02 < summed < 0.05  # nine calls of 20 ms, 0.2 m short, 1 /s

    _hold(controller, HOVER, 50, setpoint=_at((0, 0, 0.1)))
    # The new height plus the ten calls' worth summed before it, no more.
    kept = controller.tracked_reference()[2]
    assert kept == pytest.approx(0.1 + summed + 0.004, abs=1e-9)


@pytest.mark.parametrize(
    "state",
    [_at((-0.6, 0, 0)), _at(velocity=(0.2, 0, 0))],
    ids=["far from it", "moving"],
)
def test_no_trim_away_from_the_setpoint_or_on_the_move(built, state) -> None:
    controller = _Controller(built[1], _at((0, 0.1, 0)))
    _hold(controller, state, 150)

    np.testing.assert_allclose(controller.tracked_reference()[:3], (0, 0.1, 0))


def _compiled_with(built, copy: Path, flags: str) -> ctypes.CDLL:
    """The built project copied to ``copy`` and compiled with ``flags``."""
    shutil.copytree(Path(built[1]._name).parent, copy)
    for target in ("clean", Path(built[1]._name).name):
        done = subprocess.run(
            ["make", "-C", str(copy), target],
            capture_output=True,
            text=True,
            env={**os.environ, "CPPFLAGS": flags},
            timeout=600,
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
    lib = ctypes.CDLL(str(copy / Path(built[1]._name).name))
    lib.x500_controller_create.restype = ctypes.c_void_p
    lib.x500_controller_set_reference.argtypes = [ctypes.c_void_p, _STATE]
    lib.x500_controller_step.argtypes = [ctypes.c_void_p, _STATE, _STATE]
    lib.x500_controller_free.argtypes = [ctypes.c_void_p]
    return lib


@pytest.fixture(scope="module")
def overridden(built, tmp_path_factory: pytest.TempPathFactory):
    """The same project compiled with two limits given to the compiler."""
    copy = tmp_path_factory.mktemp("x500_overridden") / "project"
    flags = "-DX500_CONTROLLER_REACH_XY_M=0.5 -DX500_CONTROLLER_DESCENT_M_S=0.0"
    return _compiled_with(built, copy, flags)


@pytest.fixture(scope="module")
def unguarded(built, tmp_path_factory: pytest.TempPathFactory):
    """The same project with the guard set past any tilt and rate: the solver
    alone."""
    copy = tmp_path_factory.mktemp("x500_unguarded") / "project"
    flags = (
        "-DX500_CONTROLLER_GUARD_TILT_RAD=4.0 -DX500_CONTROLLER_GUARD_RATE_RAD_S=1e9"
    )
    return _compiled_with(built, copy, flags)


def test_a_limit_given_to_the_compiler_is_the_one_used(built, overridden) -> None:
    _, beyond = _Controller(overridden, _at((10, 0, 0))).step(HOVER)
    _, half = _Controller(built[1], _at((0.5, 0, 0))).step(HOVER)

    np.testing.assert_allclose(beyond, half, rtol=0.0, atol=1e-6)


def test_with_no_descent_speed_the_fallback_holds_the_height(overridden, plant) -> None:
    controller = _Controller(overridden)
    controller.break_solver()
    state = _at(velocity=(0, 0, 1.0))
    for _ in range(round(4.0 / PERIOD_S)):
        _, speeds = controller.step(state)
        assert controller.source() == FALLBACK
        state = plant(state, speeds)

    assert abs(state[9]) < 0.01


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
def test_a_state_that_cannot_be_used_still_has_a_command(
    built, index: int, value: float
) -> None:
    """With no plan yet, the hover speed on all four; with one, the plan."""
    controller = _Controller(built[1])
    state = HOVER.copy()
    state[index] = value

    status, speeds = controller.step(state)
    assert (status, controller.source()) == (-1, BLIND)
    np.testing.assert_allclose(speeds, HOVER_SPEED, rtol=0.0, atol=1e-2)
    assert controller.set_reference(state) == -1
    # The setpoint is unchanged and the next good state is flown.
    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (0, SOLVER)
    np.testing.assert_allclose(speeds, HOVER_SPEED, rtol=0.0, atol=1e-2)

    status, speeds = controller.step(state)
    assert (status, controller.source()) == (-1, PLAN)
    np.testing.assert_allclose(speeds, HOVER_SPEED, rtol=0.0, atol=1e-2)
    # The plan runs out, and with no state there is nothing to steer by.
    for _ in range(10):
        status, speeds = controller.step(state)
    assert (status, controller.source()) == (-1, BLIND)


def test_a_failed_solve_is_answered_from_the_plan_then_the_fallback(built) -> None:
    controller = _Controller(built[1], _at((3, 0, 1)))
    assert controller.step(HOVER)[0] == 0
    # Stages are 50 ms apart and calls 20 ms: call n gets stage floor(0.4 n).
    stages = [0, 0, 1, 1, 2, 2, 2, 3, 3, 4]
    planned = [controller.planned_speeds(k) for k in range(5)]
    assert np.abs(planned[4] - planned[0]).max() > 1.0  # the plan moves
    controller.break_solver()

    for stage in stages:
        status, speeds = controller.step(HOVER)
        assert status > 0 and controller.source() == PLAN
        np.testing.assert_allclose(speeds, planned[stage], rtol=0.0, atol=1e-6)
    for _ in range(20):
        status, speeds = controller.step(HOVER)
        assert status > 0 and controller.source() == FALLBACK
        assert speeds.min() >= 0.0 and speeds.max() <= 1000.0
        # Level and at rest, to start down: below hover, all four alike.
        assert 600.0 < speeds.min() and speeds.max() < 700.0
        assert np.ptp(speeds) < 1e-6

    controller.break_solver(False)
    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (0, SOLVER)
    _, fresh = _Controller(built[1], _at((3, 0, 1))).step(HOVER)
    np.testing.assert_allclose(speeds, fresh, rtol=0.0, atol=1e-6)
    # The count starts again: the next failure is answered from the new plan.
    controller.break_solver()
    controller.step(HOVER)
    assert controller.source() == PLAN


def _fly_without_solver(controller, plant, state, seconds: float):
    """States and commands of a flight on which no solve succeeds."""
    controller.break_solver()
    states, commands = [state], []
    for _ in range(round(seconds / PERIOD_S)):
        status, speeds = controller.step(states[-1])
        assert status != 0  # failed, or past the guard and not tried
        commands.append(speeds)
        states.append(plant(states[-1], speeds))
    controller.break_solver(False)
    return np.array(states), np.array(commands)


def test_the_fallback_levels_stops_and_descends_and_the_solver_returns(
    built, plant
) -> None:
    """The solver is lost 1 s into a step, for 6 s, then comes back."""
    controller = _Controller(built[1], _at((3, 0, 0)))
    state = HOVER.copy()
    for _ in range(50):
        status, speeds = controller.step(state)
        assert status == 0
        state = plant(state, speeds)
    assert state[7] > 1.0  # under way

    states, commands = _fly_without_solver(controller, plant, state, 6.0)
    assert controller.source() == FALLBACK
    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    end = states[-1]
    assert _tilt(states).max() < np.radians(35.0)
    assert _tilt(end) < np.radians(1.0)
    assert np.hypot(*end[7:9]) < 0.05
    assert abs(end[9] + 0.7) < 0.01

    state = end
    for _ in range(round(8.0 / PERIOD_S)):
        status, speeds = controller.step(state)
        assert (status, controller.source()) == (0, SOLVER)
        state = plant(state, speeds)
    assert np.linalg.norm(state[:3] - (3, 0, 0)) < 0.05


def test_the_fallback_brakes_at_its_tilt(built, plant) -> None:
    """It asks for 0.35 rad (20 degrees); rotor drag, from 10 m/s, adds a few
    that nothing integrates away."""
    start = _at(velocity=(8, -6, 0))
    states, _ = _fly_without_solver(_Controller(built[1]), plant, start, 3.0)

    assert np.radians(18.0) < _tilt(states).max() < np.radians(25.0)


@pytest.mark.parametrize(
    "start",
    [
        _at(q=_about(0, np.pi)),
        _at(q=_about(1, np.radians(120)), velocity=(3, 3, -3), rate=(8, -8, 5)),
        _at(q=_about(2, 2.0), velocity=(8, -6, 3)),
    ],
    ids=["inverted", "tumbling", "yawed and fast"],
)
def test_the_fallback_rights_the_vehicle(built, plant, start) -> None:
    """With no plan: level within 5 degrees, nearly stopped and descending
    4 s on, the rotors inside their bounds."""
    controller = _Controller(built[1])
    states, commands = _fly_without_solver(controller, plant, start, 5.0)

    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    after = states[round(4.0 / PERIOD_S) :]
    assert _tilt(after).max() < np.radians(5.0)
    assert np.hypot(after[:, 7], after[:, 8]).max() < 0.2
    assert np.abs(after[:, 9] + 0.7).max() < 0.05


def _flight(controller, plant, state, seconds: float):
    """States, statuses, sources and commands of a flight, however answered."""
    states, statuses, sources, commands = [np.array(state, dtype=float)], [], [], []
    for _ in range(round(seconds / PERIOD_S)):
        status, speeds = controller.step(states[-1])
        statuses.append(status)
        sources.append(controller.source())
        commands.append(speeds)
        states.append(plant(states[-1], speeds))
    return tuple(np.array(a) for a in (states, statuses, sources, commands))


def _changes(sources: np.ndarray) -> int:
    return int(np.count_nonzero(np.diff(sources)))


@pytest.mark.parametrize("degrees,recovers", [(140, True), (150, False), (170, False)])
def test_the_solver_alone_is_good_to_140_degrees_only(
    unguarded, plant, degrees: int, recovers: bool
) -> None:
    """What the guard's limit is chosen from. From rest, rolled 140 degrees the
    solver rights the vehicle within 1.5 m of height; rolled further it loses
    over 20 m, every solve a success."""
    start = _at(q=_about(0, np.radians(degrees)))
    states, statuses, _, _ = _flight(_Controller(unguarded), plant, start, 6.0)

    assert not statuses.any()
    if recovers:
        assert states[:, 2].min() > -1.5
        assert _last_outside(_tilt(states), np.radians(5.0)) < 2.0
    else:
        assert states[:, 2].min() < -20.0


# name: (start, most changes of path, most height lost below the start [m],
# time from which it is within 5 degrees of level [s])
UPSETS = {
    f"{word} {degrees}": (_at(q=_about(axis, np.radians(degrees))), 1, 2.0, 2.0)
    for axis, word in enumerate(("rolled", "pitched"))
    for degrees in (90, 120, 150, 170, 180)
}
UPSETS["tumbling, inverted"] = (
    _at(q=_about(0, np.radians(170)), velocity=(1, -1, -1), rate=(5, -4, 3)),
    1,
    3.0,
    2.0,
)
# Upright and spinning: past the rate guard, so never given to the solver first.
UPSETS["tumbling, upright"] = (_at(rate=(0, 15, 0)), 1, 2.0, 2.5)


@pytest.mark.parametrize("name", UPSETS)
def test_an_upset_is_righted_and_handed_back(built, plant, name: str) -> None:
    """Level and not far below the start, then back at the setpoint on the
    solver, no command from a plan on the way."""
    start, most, height, level_by = UPSETS[name]
    states, statuses, sources, commands = _flight(
        _Controller(built[1]), plant, start, 8.0
    )

    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert _last_outside(_tilt(states), np.radians(5.0)) <= level_by
    assert states[:, 2].min() > -height
    assert 1 <= _changes(sources) <= most
    assert not (sources == PLAN).any()
    # Every call that was not a solve says so, and none after the hand-back.
    assert ((statuses != 0) == (sources != SOLVER)).all()
    assert (sources[-round(4.0 / PERIOD_S) :] == SOLVER).all()
    assert np.linalg.norm(states[-1, :3]) < 0.05


def test_an_upset_in_flight_goes_straight_to_the_fallback(built, plant) -> None:
    """Knocked to 150 degrees 1 s into a step: not a call of the old plan."""
    controller = _Controller(built[1], _at((3, 0, 0)))
    state = HOVER.copy()
    for _ in range(50):
        status, speeds = controller.step(state)
        assert status == 0
        state = plant(state, speeds)
    state = state.copy()
    state[3:7] = _about(0, np.radians(150))
    knocked_at = state[2]

    states, statuses, sources, _ = _flight(controller, plant, state, 12.0)

    assert sources[0] == FALLBACK and not (sources == PLAN).any()
    assert (statuses[sources != SOLVER] == -1).all()
    assert _changes(sources) == 1  # fallback, then solver
    assert _last_outside(_tilt(states), np.radians(5.0)) <= 2.0
    assert states[:, 2].min() > knocked_at - 2.0
    assert np.linalg.norm(states[-1, :3] - (3, 0, 0)) < 0.05


def _rolled_at_heading(yaw: float, roll: float) -> np.ndarray:
    c, s = np.cos(yaw / 2), np.sin(yaw / 2)
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    return _at(q=(c * cr, c * sr, s * sr, s * cr))


def test_the_solver_is_given_back_only_inside_the_lower_tilt(built) -> None:
    """Past 1.2 rad no solve is made until the tilt is back under 0.6 rad, at
    any heading."""
    controller = _Controller(built[1])
    for tilt, solved in (
        (1.15, True),
        (1.25, False),
        (1.15, False),
        (0.65, False),
        (0.55, True),
        (1.15, True),
        (-1.25, False),
    ):
        status, _ = controller.step(_rolled_at_heading(2.5, tilt))
        assert (status, controller.source() == SOLVER) == (0 if solved else -1, solved)


def test_a_tilt_trip_never_writes_a_plan_command(built) -> None:
    """The plan in hand, whole or half played, is dropped for good."""
    over = _rolled_at_heading(0.0, 1.3)
    _, law = _Controller(built[1]).step(over)  # with no plan to drop
    controller = _Controller(built[1], _at((3, 0, 1)))
    assert controller.step(HOVER)[0] == 0

    status, speeds = controller.step(over)
    assert (status, controller.source()) == (-1, FALLBACK)
    np.testing.assert_allclose(speeds, law, rtol=0.0, atol=1e-6)
    # No state now, and no old plan to go back to.
    status, _ = controller.step(_at((np.nan, 0, 0)))
    assert (status, controller.source()) == (-1, BLIND)
    # Level again and the solve fails: still none.
    controller.break_solver()
    status, _ = controller.step(HOVER)
    assert status > 0 and controller.source() == FALLBACK

    # A new solve makes a new plan; a trip half way through it drops it too.
    controller.break_solver(False)
    assert controller.step(HOVER)[0] == 0
    controller.break_solver()
    controller.step(HOVER)
    assert controller.source() == PLAN
    status, _ = controller.step(over)
    assert (status, controller.source()) == (-1, FALLBACK)
    status, _ = controller.step(HOVER)
    assert status > 0 and controller.source() == FALLBACK


def _height_lost(states: np.ndarray) -> float:
    return float(states[0, 2] - states[:, 2].min())


def _assert_recovered(states, sources, commands, level_by: float) -> None:
    """Level in time, no plan played, and at the end the solver holding the
    setpoint."""
    assert commands.min() >= 0.0 and commands.max() <= 1000.0
    assert _last_outside(_tilt(states), np.radians(5.0)) <= level_by
    assert not (sources == PLAN).any()
    assert (sources[-round(2.0 / PERIOD_S) :] == SOLVER).all()
    assert np.linalg.norm(states[-1, :3]) < 0.05


def test_random_tumbles_lose_little_height(built, plant) -> None:
    """200 of them: any attitude, up to 8 rad/s about each body axis and 3 m/s
    along each world axis. The worst loses under 7 m and nine in ten under
    3.3 m, level within 4.5 s, the path changing at most three times."""
    rng = np.random.default_rng(5)
    lost = []
    for _ in range(200):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        rate = rng.uniform(-8.0, 8.0, 3)
        start = _at(q=q, rate=rate, velocity=rng.uniform(-3.0, 3.0, 3))
        states, _, sources, commands = _flight(_Controller(built[1]), plant, start, 8.0)
        _assert_recovered(states, sources, commands, 4.5)
        assert _changes(sources) <= 3
        lost.append(_height_lost(states))

    assert max(lost) < 7.0
    assert np.percentile(lost, 90) < 3.3


@pytest.mark.parametrize("rate", [15, 18, 21])
def test_a_fast_spin_is_stopped_and_levelled(built, plant, rate: int) -> None:
    """Upright and spinning in roll, pitch or both, either way: the law has it
    from the first call, loses under 2.5 m, is level within 3 s and hands it
    back once."""
    for axis in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0.7071, 0.7071, 0)):
        start = _at(rate=np.multiply(rate, axis))
        states, statuses, sources, commands = _flight(
            _Controller(built[1]), plant, start, 8.0
        )
        _assert_recovered(states, sources, commands, 3.0)
        assert (statuses[0], sources[0]) == (-1, FALLBACK)
        assert _changes(sources) == 1
        assert _height_lost(states) < 2.5, axis


def test_an_upset_while_yawing_fast_is_recovered(built, plant) -> None:
    """Yawing at 8, 12 and 18 rad/s, with up to 12 rad/s of roll and pitch and
    80 degrees of tilt: under 4.5 m of height lost and level within 5 s."""
    axis = np.array((1.0, 0.4, 0.0))
    axis /= np.linalg.norm(axis)
    for yaw_rate in (8, 12, 18):
        for rate in (0, 6, 12):
            for degrees in (0, 40, 80):
                half = np.radians(degrees) / 2
                start = _at(
                    q=(np.cos(half), *(np.sin(half) * axis)),
                    rate=(rate, -rate / 2, yaw_rate),
                )
                states, _, sources, commands = _flight(
                    _Controller(built[1]), plant, start, 8.0
                )
                _assert_recovered(states, sources, commands, 5.0)
                assert _changes(sources) <= 5
                assert _height_lost(states) < 4.5, (yaw_rate, rate, degrees)


def _answered(controller, rate=(0, 0, 0), sink: float = 0.0) -> bool:
    """Whether one call with a level state, so turning and sinking, is solved."""
    status, _ = controller.step(_at(velocity=(0, 0, -sink), rate=rate))
    solved = controller.source() == SOLVER
    assert status == (0 if solved else -1)
    return solved


def test_the_rate_guard_and_what_gives_the_solver_back(built) -> None:
    """Past 8 rad/s of roll and pitch together no solve is made until they are
    under 2 rad/s and the fall is slower than 2 m/s (1.3 m/s beyond the
    fallback's descent)."""
    controller = _Controller(built[1])
    assert _answered(controller, rate=(7.9, 0, 0))
    assert not _answered(controller, rate=(0, -8.1, 0))
    assert not _answered(controller, rate=(2.1, 0, 0))
    assert _answered(controller, rate=(1.9, 0, 0))
    assert _answered(controller, rate=(0, 0, 20))  # yaw is not counted
    assert not _answered(controller, rate=(6, 6, 0))  # the two together
    assert not _answered(controller, sink=2.1)  # still falling
    assert not _answered(controller, rate=(2.1, 0, 0), sink=1.9)  # turning
    assert _answered(controller, sink=1.9)
    assert _answered(controller, sink=5.0)  # a fall alone is not an upset


def test_the_sink_the_solver_is_given_back_at_follows_the_descent(
    overridden,
) -> None:
    """With no descent speed the fall has to be under 1.3 m/s."""
    controller = _Controller(overridden)
    assert not _answered(controller, rate=(9, 0, 0))
    assert not _answered(controller, sink=1.4)
    assert _answered(controller, sink=1.2)


def test_a_fall_the_law_cannot_slow_is_waited_for_one_second(built) -> None:
    """Level, not turning, still falling at 5 m/s: the solver is given back on
    the 51st such call, and the count starts again at the next upset."""
    controller = _Controller(built[1])
    for _ in range(2):
        assert not _answered(controller, rate=(9, 0, 0))
        assert not any(_answered(controller, sink=5.0) for _ in range(50))
        assert _answered(controller, sink=5.0)


def test_with_less_thrust_than_nominal_the_solver_still_comes_back(
    built, plant
) -> None:
    """Rotors that give 70 % of their nominal thrust, knocked to 150 degrees:
    the law cannot slow the fall enough, and the solver gets the vehicle back
    all the same and stops it, under 8 m of height lost."""
    start = _at(q=_about(0, np.radians(150)))
    controller = _Controller(built[1])
    states, sources = [start], []
    for _ in range(round(10.0 / PERIOD_S)):
        _, speeds = controller.step(states[-1])
        sources.append(controller.source())
        states.append(plant(states[-1], np.sqrt(0.7) * speeds))
    states, sources = np.array(states), np.array(sources)

    assert _changes(sources) == 1 and sources[-1] == SOLVER
    assert np.argmax(sources == SOLVER) * PERIOD_S < 2.0
    assert _height_lost(states) < 8.0
    assert abs(states[-1, 9]) < 0.5


def _roll_moment(speeds: np.ndarray) -> float:
    """Left rotors' thrust less the right ones', as rotor speeds squared."""
    squared = speeds**2
    return float(squared[1] + squared[2] - squared[0] - squared[3])


@pytest.mark.parametrize(
    "degrees,rate,yaw_rate,goes_on",
    [
        (120, 15.0, 0.0, True),
        (-120, -15.0, 0.0, True),
        (120, 7.0, 0.0, False),
        (120, 15.0, 5.0, False),
        (60, 15.0, 0.0, False),
    ],
    ids=["past 90", "other way", "slowly", "yawing", "short of 90"],
)
def test_a_fast_turn_past_90_degrees_is_finished(
    built, degrees: int, rate: float, yaw_rate: float, goes_on: bool
) -> None:
    """Rolled that far and rolling on away from level: past 90 degrees, faster
    than 8 rad/s and yawing under 4 rad/s the law drives the turn on round;
    otherwise it turns the vehicle back."""
    controller = _Controller(built[1])
    start = _at(q=_about(0, np.radians(degrees)), rate=(rate, 0, yaw_rate))
    status, speeds = controller.step(start)

    assert (status, controller.source()) == (-1, FALLBACK)
    assert (_roll_moment(speeds) * rate > 0) == goes_on


def test_the_fallback_slows_a_fall_with_half_again_the_weight(built) -> None:
    from jaxterity.zoo import x500

    controller = _Controller(built[1])
    controller.break_solver()
    _, speeds = controller.step(_at(velocity=(0, 0, -8)))

    weights = x500.K_F * (speeds**2).sum() / (x500.MASS * 9.81)
    assert controller.source() == FALLBACK
    assert 1.45 < weights < 1.51


@pytest.fixture(scope="module")
def laden():
    """``laden(state, speeds, share, extra)``: the plant with rotors giving
    ``share`` of their nominal thrust and a mass ``extra`` kg above nominal,
    held at the centre of mass."""
    import jax
    import jax.numpy as jnp
    from jaxterity.zoo import x500

    jax.config.update("jax_enable_x64", True)
    f = x500.rotor_dynamics()
    h = PERIOD_S / SUBSTEPS
    down = jnp.array([0.0, 0.0, 9.81])

    def derivative(x, w, share, extra):
        d = f(x, w * jnp.sqrt(share))
        scale = x500.MASS / (x500.MASS + extra)
        return d.at[7:10].set((d[7:10] + down) * scale - down)

    def substep(_, carried):
        x, w, share, extra = carried
        k1 = derivative(x, w, share, extra)
        k2 = derivative(x + h / 2 * k1, w, share, extra)
        k3 = derivative(x + h / 2 * k2, w, share, extra)
        k4 = derivative(x + h * k3, w, share, extra)
        y = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return y.at[3:7].set(y[3:7] / jnp.linalg.norm(y[3:7])), w, share, extra

    period = jax.jit(
        lambda *carried: jax.lax.fori_loop(0, SUBSTEPS, substep, carried)[0]
    )
    return lambda x, w, share, extra: np.asarray(
        period(jnp.asarray(x), jnp.asarray(w), share, extra)
    )


@pytest.fixture(scope="module")
def estimate_off(built, tmp_path_factory: pytest.TempPathFactory):
    """The same project with the lift held at 1."""
    copy = tmp_path_factory.mktemp("x500_estimate_off") / "project"
    flags = "-DX500_CONTROLLER_LIFT_MIN=1.0 -DX500_CONTROLLER_LIFT_MAX=1.0"
    return _compiled_with(built, copy, flags)


def _flown(controller, laden, state, share, extra, seconds):
    """The state after ``seconds`` on the solver, on the laden plant."""
    for _ in range(round(seconds / PERIOD_S)):
        status, speeds = controller.step(state)
        assert (status, controller.source()) == (0, SOLVER)
        state = laden(state, speeds, share, extra)
    return state


def _hovered(lib, laden, share=1.0, extra=0.0, seconds=6.0):
    """A controller that has flown the hover that long, and the state."""
    controller = _Controller(lib)
    return controller, _flown(controller, laden, HOVER, share, extra, seconds)


def _lift(controller) -> float:
    """The lift the law divides by, read off its command for a level vehicle at
    rest, where it asks for 9.81 - 3 x 0.7 m/s^2 of thrust. Nothing is learned
    after a call with no solve, so reading does not move it."""
    from jaxterity.zoo import x500

    controller.step(_at((np.nan, 0, 0)))
    controller.break_solver()
    for _ in range(10):  # the plan first, where there is one
        _, speeds = controller.step(HOVER)
    assert controller.source() == FALLBACK
    controller.break_solver(False)
    asked = x500.K_F * (speeds**2).sum() / x500.MASS
    return float((9.81 - 3.0 * 0.7) / asked)


@pytest.mark.parametrize(
    "share,extra,lift",
    [
        (1.0, 0.0, 1.0),
        (0.65, 0.0, 0.65),
        (0.85, 0.0, 0.85),
        (1.0, 0.5, 0.805),  # 2.064 kg of thrust for 2.564 kg
        (0.5, 0.0, 0.6),  # LIFT_MIN
        (1.15, 0.0, 1.0),  # LIFT_MAX
        (1.0, -0.5, 1.0),
    ],
)
def test_the_lift_is_learned_while_the_solver_flies(
    built, laden, share: float, extra: float, lift: float
) -> None:
    """Hovering with drag: the thrust got over the thrust asked for, within
    its bounds."""
    controller, _ = _hovered(built[1], laden, share, extra, seconds=4.0)

    assert _lift(controller) == pytest.approx(lift, abs=0.003)


def test_the_lift_comes_within_a_second_or_two(built, laden) -> None:
    """From a cold start on 65 %: 0.70 after 1 s, 0.65 after 2 s."""
    for seconds, lift in ((1.0, 0.70), (2.0, 0.656)):
        controller, _ = _hovered(built[1], laden, 0.65, seconds=seconds)
        assert _lift(controller) == pytest.approx(lift, abs=0.005)


def test_the_lift_is_read_along_the_rotors_axis(built, laden) -> None:
    """0.3 s into a 10 m step, tilted some 25 degrees and moving: gravity
    counts only as far as the axis is upright, and drag acts across it."""
    controller, state = _hovered(built[1], laden, 0.75)
    assert controller.set_reference(_at((10, 0, 0))) == 0
    state = _flown(controller, laden, state, 0.75, 0.0, 0.3)
    assert _tilt(state) > np.radians(20.0) and state[7] > 0.8

    assert _lift(controller) == pytest.approx(0.75, abs=0.003)


def test_ordinary_flight_off_nominal_stays_with_the_solver(built, laden) -> None:
    """Steps of 1 m up and down and 3 m along, short of thrust: every call a
    solve, and the lift stays what it is."""
    for share, extra, lift in ((0.65, 0.0, 0.65), (1.0, 0.5, 0.805)):
        controller, state = _hovered(built[1], laden, share, extra)
        for target in ((0, 0, 1), (0, 0, 0), (3, 0, 0), (0, 0, 0)):
            assert controller.set_reference(_at(target)) == 0
            state = _flown(controller, laden, state, share, extra, 4.0)
        assert _lift(controller) == pytest.approx(lift, abs=0.003)


def test_the_lift_moves_only_after_a_solved_command(built, laden) -> None:
    """Velocities no thrust made, in an upset or with no solve: not read."""
    controller, state = _hovered(built[1], laden, 0.75)

    over = _at(state[:3], q=_about(0, 2.0))
    for k in range(50):
        over[9] = -10.0 if k % 2 == 0 else 10.0
        assert controller.step(over)[0] == -1
    assert _lift(controller) == pytest.approx(0.75, abs=0.002)

    state = _flown(controller, laden, state, 0.75, 0.0, 2.0)
    controller.break_solver()
    controller.step(state)  # the last solved command's answer: read
    for k in range(50):
        status, _ = controller.step(_at(velocity=(0, 0, -10.0 if k % 2 else 0.0)))
        assert status > 0
    controller.break_solver(False)
    assert _lift(controller) == pytest.approx(0.75, abs=0.002)


def test_one_knock_moves_the_lift_little(built, laden) -> None:
    """2 m/s of downward speed appears between two calls: the reading counts
    for 0.25 at most, and 0.04 of that is taken."""
    controller, state = _hovered(built[1], laden)
    state = state.copy()
    state[9] -= 2.0
    assert controller.step(state)[0] == 0

    assert _lift(controller) == pytest.approx(0.99, abs=0.002)


def test_a_command_too_small_to_read_the_lift_from(built, laden) -> None:
    """Under 0.3 of the weight asked for, as in braking a climb: whatever the
    vehicle does next says nothing about its thrust."""
    from jaxterity.zoo import x500

    controller, _ = _hovered(built[1], laden, 0.75)
    assert controller.set_reference(_at((0, 0, -100))) == 0
    climbing = _at(velocity=(0, 0, 8))
    controller.step(_at((np.nan, 0, 0)))  # the jump to this state is not read
    status, speeds = controller.step(climbing)
    assert (status, controller.source()) == (0, SOLVER)
    assert x500.K_F * (speeds**2).sum() < 0.3 * x500.MASS * 9.81
    climbing[9] -= 0.5  # the next state is 25 m/s^2 slower upwards
    controller.step(climbing)

    assert _lift(controller) == pytest.approx(0.75, abs=0.002)


def _yaw_moment(speeds: np.ndarray) -> float:
    """Front-left and rear-right's thrust less the other two's, as speeds
    squared."""
    squared = speeds**2
    return float(squared[2] + squared[3] - squared[0] - squared[1])


def _law(controller, state) -> np.ndarray:
    """The law's command for ``state``, learning nothing on the way."""
    controller.step(_at((np.nan, 0, 0)))
    controller.break_solver()
    for _ in range(10):
        _, speeds = controller.step(state)
    assert controller.source() == FALLBACK
    return speeds


def test_the_law_asks_more_of_rotors_that_give_less(built, laden) -> None:
    """With 0.75 learned: the same attitude and turn draw a third more moment,
    a fast fall takes all four rotors, and nothing is left to brake sideways
    with."""
    leaning = _at(q=_about(0, 0.2), rate=(0, 0, 0.1))
    short = _law(_hovered(built[1], laden, 0.75)[0], leaning)
    nominal = _law(_Controller(built[1]), leaning)
    for moment in (_roll_moment, _yaw_moment):
        assert moment(short) / moment(nominal) == pytest.approx(1 / 0.75, abs=0.01)

    falling = _at(velocity=(5, 0, -2))
    short = _law(_hovered(built[1], laden, 0.75)[0], falling)
    nominal = _law(_Controller(built[1]), falling)
    np.testing.assert_allclose(short, 1000.0)
    # Nominal rotors have thrust to spare, and brake: nose up.
    assert nominal[[0, 2]].min() > nominal[[1, 3]].max() + 1.0


def test_with_no_estimate_an_upset_is_flown_as_at_nominal(
    built, estimate_off, laden
) -> None:
    """A cold start straight into an upset, rotors at 70 %: command for command
    that of the build with the estimate off, until the solver is back."""
    start = _at(q=_about(0, np.radians(150)))
    flights = []
    for lib in (built[1], estimate_off):
        controller, state, commands = _Controller(lib), start, []
        while True:
            _, speeds = controller.step(state)
            if controller.source() == SOLVER:
                break
            commands.append(speeds)
            state = laden(state, speeds, 0.7, 0.0)
        flights.append(np.array(commands))

    assert len(flights[0]) > 50
    np.testing.assert_allclose(flights[0], flights[1], rtol=0.0, atol=1e-9)
    # And with the estimate off nothing is ever learned.
    assert _lift(_hovered(estimate_off, laden, 0.7)[0]) == pytest.approx(1.0)


def test_short_of_thrust_the_yaw_has_to_stop_too(built, laden) -> None:
    """With 0.75 learned, and level, slow in roll and pitch and no longer
    falling fast: not given back while yawing faster than 1 rad/s, for two
    seconds at most. A calm yaw is waited for no longer than before."""
    controller, _ = _hovered(built[1], laden, 0.75)

    assert not _answered(controller, rate=(9, 0, 0))
    assert not _answered(controller, rate=(0, 0, 1.1))
    assert _answered(controller, rate=(0, 0, 0.9))

    controller, _ = _hovered(built[1], laden, 0.75)
    assert not _answered(controller, rate=(9, 0, 0))
    assert not any(_answered(controller, rate=(0, 0, -5)) for _ in range(100))
    assert _answered(controller, rate=(0, 0, -5))  # the 101st such call

    # Falling too fast: one second with the yaw calm, as with nominal thrust,
    # and the calls spent yawing count towards it.
    controller, _ = _hovered(built[1], laden, 0.75)
    assert not _answered(controller, rate=(9, 0, 0))
    assert not any(_answered(controller, sink=5.0) for _ in range(50))
    assert _answered(controller, sink=5.0)

    controller, _ = _hovered(built[1], laden, 0.75)
    assert not _answered(controller, rate=(9, 0, 0))
    assert not any(_answered(controller, rate=(0, 0, 5), sink=5.0) for _ in range(60))
    assert _answered(controller, sink=5.0)

    # With the thrust it should have, the yaw is not looked at.
    controller, _ = _hovered(built[1], laden, 0.95)
    assert not _answered(controller, rate=(9, 0, 0))
    assert _answered(controller, rate=(0, 0, 5))


# name: (share of the rotors' nominal thrust, attitude, body rate [rad/s],
# velocity [m/s], most height lost [m]), drawn at random
YAWING_SHORT = {
    "65 %, first": (
        0.65,
        (0.903, -0.188, -0.018, 0.385),
        (5.55, 7.55, 2.22),
        (1.49, -1.13, -0.9),
        5.0,
    ),
    "65 %, second": (
        0.65,
        (0.932, -0.314, 0.083, -0.162),
        (7.96, -5.69, 2.94),
        (-1.82, 1.6, -1.25),
        4.5,
    ),
    "70 %, first": (
        0.70,
        (0.474, 0.836, -0.243, -0.133),
        (7.82, -1.79, -2.5),
        (-1.55, -0.98, -0.88),
        11.0,
    ),
    "70 %, second": (
        0.70,
        (0.644, -0.596, -0.04, -0.478),
        (4.51, -6.18, -2.49),
        (-1.74, 1.54, -0.63),
        4.0,
    ),
}


@pytest.mark.parametrize("name", YAWING_SHORT)
def test_short_of_thrust_a_yawing_upset_is_recovered(built, laden, name: str) -> None:
    """Handed back while it still yawed, the solver, on nominal values, spent on
    the turn the thrust the fall needed, and each of these lost 45 m or more."""
    share, q, rate, velocity, most = YAWING_SHORT[name]
    controller, state = _hovered(built[1], laden, share, seconds=4.0)
    state = state.copy()
    state[3:7] = np.array(q) / np.linalg.norm(q)
    state[7:10], state[10:13] = velocity, rate
    states, sources = [state], []
    for _ in range(round(8.0 / PERIOD_S)):
        _, speeds = controller.step(states[-1])
        sources.append(controller.source())
        states.append(laden(states[-1], speeds, share, 0.0))
    states, sources = np.array(states), np.array(sources)

    assert _changes(sources) == 1 and sources[-1] == SOLVER
    assert _height_lost(states) < most
    assert abs(states[-1, 9]) < 2.0


# name: ((share of the rotors' nominal thrust, kg added), most height lost [m]
# knocked from the hover to 100, 150 and 180 degrees, and to 150 degrees 1 s
# into a 3 m step)
OFF_NOMINAL = {
    "thrust 65 %": ((0.65, 0.0), (3.4, 7.7, 10.4, 8.0)),
    "thrust 70 %": ((0.70, 0.0), (1.9, 4.15, 5.7, 4.24)),
    "thrust 75 %": ((0.75, 0.0), (1.4, 2.8, 3.8, 2.9)),
    "thrust 85 %": ((0.85, 0.0), (0.9, 1.75, 2.45, 1.9)),
    "thrust 115 %": ((1.15, 0.0), (0.7, 1.1, 1.5, 1.2)),
    "parcel on": ((1.0, 0.5), (0.9, 1.75, 2.4, 1.85)),
    "parcel off": ((1.0, -0.5), (0.7, 1.1, 1.5, 1.2)),
}


@pytest.mark.parametrize("name", OFF_NOMINAL)
def test_an_upset_off_nominal_thrust(built, laden, name: str) -> None:
    """Knocked over in flight with the lift learned: the law has it from the
    first call, hands it back once, and it is level within 3.5 s, the height
    lost inside the bound and the vehicle back near its setpoint."""
    (share, extra), bounds = OFF_NOMINAL[name]
    cases = ((100, False), (150, False), (180, False), (150, True))
    for (degrees, moving), most in zip(cases, bounds, strict=True):
        controller, state = _hovered(built[1], laden, share, extra)
        target = np.array((3.0, 0.0, 0.0) if moving else (0.0, 0.0, 0.0))
        assert controller.set_reference(_at(target)) == 0
        if moving:
            state = _flown(controller, laden, state, share, extra, 1.0)
        state = state.copy()
        state[3:7] = _about(0, np.radians(degrees))
        states, sources = [state], []
        for _ in range(round(12.0 / PERIOD_S)):
            _, speeds = controller.step(states[-1])
            sources.append(controller.source())
            states.append(laden(states[-1], speeds, share, extra))
        states, sources = np.array(states), np.array(sources)

        assert sources[0] == FALLBACK and not (sources == PLAN).any()
        assert _changes(sources) == 1 and sources[-1] == SOLVER
        assert _last_outside(_tilt(states), np.radians(5.0)) <= 3.5
        assert _height_lost(states) < most, (degrees, moving)
        # At 65 % the trim's 0.3 m on an axis does not take up all of the sag.
        assert np.linalg.norm(states[-1, :3] - target) < 0.4


def test_a_quadratic_program_at_its_iteration_limit_is_not_used(built) -> None:
    """acados calls such a solve a success; the controller answers it as a
    failed one, status 2."""
    controller = _Controller(built[1], _at((3, 0, 1)))
    assert controller.step(HOVER)[0] == 0
    planned = controller.planned_speeds(0)
    controller.limit_qp_iterations(0)

    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (2, PLAN)
    np.testing.assert_allclose(speeds, planned, rtol=0.0, atol=1e-6)
    for _ in range(10):
        status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (2, FALLBACK)

    controller.limit_qp_iterations(50)
    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (0, SOLVER)


def test_an_answer_that_is_not_a_number_is_not_used(built) -> None:
    """The solve itself succeeds; the controller returns -1 and a command from
    the plan, then the fallback, and clears the solver of it."""
    controller = _Controller(built[1], _at((3, 0, 1)))
    assert controller.step(HOVER)[0] == 0
    planned = controller.planned_speeds(0)
    controller.set_step_length(np.nan)

    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (-1, PLAN)
    np.testing.assert_allclose(speeds, planned, rtol=0.0, atol=1e-6)
    assert not np.isfinite(controller.planned_speeds(0)).all()  # it was one
    for _ in range(10):
        status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (-1, FALLBACK)
    assert speeds.min() >= 0.0 and speeds.max() <= 1000.0

    controller.set_step_length(1.0)
    status, speeds = controller.step(HOVER)
    assert (status, controller.source()) == (0, SOLVER)
    _, fresh = _Controller(built[1], _at((3, 0, 1))).step(HOVER)
    np.testing.assert_allclose(speeds, fresh, rtol=0.0, atol=1e-6)
    assert np.isfinite(controller.multipliers()).all()
