# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A vector state's run bound between steps, by the loop's own map.

A fed-back state whose elements feed each other was bounded element by
element between steps: a damped rotation by 0.1 rad a step (spectral radius
0.99, ranges of +-20) grew by about 9 % a step, the absolute row sums of its
matrix, until it reached its format's limit (about 54 after 300 steps)
though the loop contracts. Its error is linear in the state's between
steps, ``e' = J e + f``, so the bound carries that form across steps: over a
block of ``m`` steps whose ``|J**m|`` contracts, the state's bound stops
growing, close to the largest error a sequence of roundings can drive the
loop to.

A loop whose state passes a limit (the back-calculation PI's ``clip``) is not
linear there and keeps the element-by-element bound, never looser than
before.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.lowering import propose_word_lengths, to_fixed_point

jax.config.update("jax_enable_x64", True)

THETA, RADIUS = 0.1, 0.99
ROTATION = RADIUS * np.array(
    [[np.cos(THETA), -np.sin(THETA)], [np.sin(THETA), np.cos(THETA)]]
)


def _rotation(x: Any) -> tuple[Any]:
    return (jnp.asarray(ROTATION) @ x,)


def _rotation_controller(word_length: int) -> Any:
    return to_fixed_point(
        _rotation,
        in_ranges=[(-20.0, 20.0)],
        in_shapes=[(2,)],
        word_length=word_length,
        feedback={0: 0},
        input_names=("state",),
        output_names=("next_state",),
    )


def _rotation_run_worst(ctrl: Any, n_steps: int) -> np.ndarray:
    """The integer run's worst state error after each step, over starts on
    three circles inside the +-20 box (a rotation keeps them there)."""
    worst = np.zeros(n_steps)
    for angle in np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False):
        for radius in (20.0, 13.7, 7.1):
            x = radius * np.array([np.cos(angle), np.sin(angle)])
            raw = ctrl.quantize_input(0, x)
            for k in range(n_steps):
                raw = ctrl.step_int(raw)[0]
                x = ROTATION @ x
                err = np.max(np.abs(ctrl.dequantize_output(0, raw) - x))
                worst[k] = max(worst[k], float(err))
    return worst


@pytest.mark.unit
def test_a_damped_rotation_is_bounded_by_its_own_contraction() -> None:
    ctrl = _rotation_controller(32)
    lsb = ctrl.input_formats[0].lsb
    bounds = [b[0] for b in ctrl._running_bounds(3000)]
    elementwise = [b[0] for b in ctrl._running_bounds(300, across_steps=False)]
    # element by element the bound reaches the format's limit by 300 steps
    assert elementwise[-1] > 50.0
    # by the loop's own map it stays within about 150 of its LSBs
    assert bounds[299] < 150 * lsb
    assert bounds[299] < elementwise[-1] * 1e-6
    # and it levels off: the loop contracts, a block of steps at a time
    assert bounds[2999] <= bounds[999] * (1 + 1e-3)
    assert bounds[2999] - bounds[1999] <= 1e-6 * bounds[2999]
    assert max(bounds) < 150 * lsb
    # never looser than the element-by-element bound, at any step
    assert all(b <= e for b, e in zip(bounds, elementwise))
    # it holds, and within an order of magnitude and a half of the run
    measured = _rotation_run_worst(ctrl, 300)
    assert np.all(measured <= np.asarray(bounds[:300]))
    assert bounds[299] < 20 * measured.max()


@pytest.mark.unit
def test_a_damped_rotation_certifies_at_16_bits() -> None:
    proposal = propose_word_lengths(
        _rotation,
        tolerances={"next_state": 0.2},
        n_steps=3000,
        in_ranges=[(-20.0, 20.0)],
        in_shapes=[(2,)],
        feedback={0: 0},
        input_names=("state",),
        output_names=("next_state",),
    )
    assert proposal.word_lengths == {"state": 16, "next_state": 16}
    assert proposal.bounds["next_state"] <= 0.2
    worst = _rotation_run_worst(proposal.controller, 300)
    assert worst.max() <= proposal.bounds["next_state"]


# A resonant controller (50 Hz at 1 kHz, lightly damped) with a measured
# input and a limited output: the state's path is linear, the output's clip
# is not on it.
RESONANCE = 0.98 * np.array(
    [[np.cos(0.314), -np.sin(0.314)], [np.sin(0.314), np.cos(0.314)]]
)
GAIN_IN = np.array([0.05, 0.0])
GAIN_OUT = np.array([0.0, 4.0])


def _resonant(x: Any, y: Any) -> tuple[Any, Any]:
    x_next = jnp.asarray(RESONANCE) @ x + jnp.asarray(GAIN_IN) * y
    u = jnp.clip(jnp.dot(jnp.asarray(GAIN_OUT), x) + 0.5 * y, -1.0, 1.0)
    return x_next, u


@pytest.fixture(scope="module")
def resonant_run() -> tuple[list[tuple[Any, Any]], np.ndarray]:
    t = np.arange(3000) * 1e-3
    y = 0.8 * np.sin(2 * np.pi * 50 * t) + 0.15 * np.sin(2 * np.pi * 7 * t)
    fn = jax.jit(_resonant)
    x, records = np.zeros(2), []
    for v in y:
        records.append((x.copy(), np.array(v)))
        x = np.asarray(fn(x, v)[0])
    return records, y


@pytest.mark.unit
def test_a_state_space_controller_is_bounded_across_steps(resonant_run) -> None:
    records, y = resonant_run
    ctrl = to_fixed_point(
        _resonant,
        recorded=records,
        word_length=16,
        feedback={0: 0},
        input_names=("state", "measurement"),
        output_names=("next_state", "command"),
    )
    bounds = list(ctrl._running_bounds(3000))
    elementwise = list(ctrl._running_bounds(3000, across_steps=False))
    state, command = bounds[-1]
    # element by element the state's bound grows past its format's reach
    assert elementwise[-1][0] > 100 * state
    assert elementwise[-1][1] > 100 * command
    for new, old in zip(bounds, elementwise):
        assert new[0] <= old[0] and new[1] <= old[1]
    # the integer run stays inside the bound at every step
    fn = jax.jit(_resonant)
    raw, x = ctrl.quantize_input(0, np.zeros(2)), np.zeros(2)
    for k, v in enumerate(y):
        raw, u_raw = ctrl.step_int(raw, ctrl.quantize_input(1, v))
        x, u = fn(x, v)
        x_err = np.max(np.abs(ctrl.dequantize_output(0, raw) - np.asarray(x)))
        u_err = abs(float(ctrl.dequantize_output(1, u_raw)) - float(u))
        assert x_err <= bounds[k][0] and u_err <= bounds[k][1]


# The same resonant controller with back-calculation anti-windup: the clipped
# command's shortfall fed back into the state, so the state's way back passes
# a clip.
ANTI_WINDUP = np.array([0.0, 0.1])


def _resonant_anti_windup(x: Any, y: Any) -> tuple[Any, Any]:
    u = jnp.dot(jnp.asarray(GAIN_OUT), x) + 0.5 * y
    v = jnp.clip(u, -1.0, 1.0)
    x_next = (
        jnp.asarray(RESONANCE) @ x
        + jnp.asarray(GAIN_IN) * y
        + jnp.asarray(ANTI_WINDUP) * (v - u)
    )
    return x_next, v


@pytest.mark.unit
def test_a_contracting_loop_through_a_clip_is_bounded_across_steps() -> None:
    """A clip, min, max or abs on the state's way back scales its error by a
    factor of at most one, so the loop's map lies between its vertices'; when
    one quadratic norm contracts at every vertex the state is bounded across
    steps, near the integer run, where element by element it reached its
    formats' limits."""
    t = np.arange(3000) * 1e-3
    y = 1.6 * np.sin(2 * np.pi * 50 * t)  # drives the command into its limit
    fn = jax.jit(_resonant_anti_windup)
    x, records = np.zeros(2), []
    for v in y:
        records.append((x.copy(), np.array(v)))
        x = np.asarray(fn(x, v)[0])
    ctrl = to_fixed_point(
        _resonant_anti_windup,
        recorded=records,
        word_length=16,
        feedback={0: 0},
        input_names=("state", "measurement"),
        output_names=("next_state", "command"),
    )
    bounds = list(ctrl._running_bounds(3000))
    elementwise = list(ctrl._running_bounds(3000, across_steps=False))
    raw, x = ctrl.quantize_input(0, np.zeros(2)), np.zeros(2)
    worst_x = worst_u = 0.0
    for k, v in enumerate(y):
        raw, u_raw = ctrl.step_int(raw, ctrl.quantize_input(1, v))
        x, u = fn(x, v)
        x_err = float(np.max(np.abs(ctrl.dequantize_output(0, raw) - np.asarray(x))))
        u_err = abs(float(ctrl.dequantize_output(1, u_raw)) - float(u))
        assert x_err <= bounds[k][0] and u_err <= bounds[k][1]
        worst_x, worst_u = max(worst_x, x_err), max(worst_u, u_err)
    for new, old in zip(bounds, elementwise):
        assert new[0] <= old[0] and new[1] <= old[1]
    # element by element the state's bound reached its format's limit (1.56)
    assert elementwise[-1][0] > 50 * bounds[-1][0]
    # across steps it levels off, about 1 / (1 - rho) of the step's own error
    # (rho 0.9926 in the norm found): within 200 times the integer run's worst
    assert bounds[-1][0] <= bounds[999][0] * (1 + 1e-3)
    assert bounds[-1][0] < 200 * worst_x and bounds[-1][1] < 200 * worst_u


@pytest.fixture(scope="module")
def back_calc_pi() -> tuple[Any, list[tuple[Any, ...]]]:
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility import lowering

    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05,
        ki=0.5,
        kd=0.0,
        dt=1e-3,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.1,
        name="speed_pi",
    )
    step = lowering.discrete_step(pid, input_shapes=((), ()))
    fn = jax.jit(step.fn)
    t = np.arange(3000) * 1e-3
    speed = 44.3 * (1.0 - np.exp(-t / 0.5))
    x, records = np.asarray(step.initial_state), []
    for v in speed:
        records.append((x.copy(), np.array(40.0), np.array(v)))
        x = np.asarray(fn(x, 40.0, v)[0])
    return step, records


@pytest.mark.unit
def test_a_back_calculation_pi_bound_is_never_looser(back_calc_pi) -> None:
    """The PI's state passes its limit's ``clip`` and is an integrator while
    the command is inside it: no norm contracts at that vertex, so its bound is
    the element-by-element one, step for step."""
    step, records = back_calc_pi
    for word_length in (16, 32):
        ctrl = to_fixed_point(step, recorded=records, word_length=word_length)
        assert list(ctrl._running_bounds(3000)) == list(
            ctrl._running_bounds(3000, across_steps=False)
        )
