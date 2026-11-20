# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A fed-back state's run bound, and the run a refused tolerance holds over.

The controller is a speed PI with back-calculation anti-windup, sampled at
1 kHz over three seconds. Its recorded run never saturates, so the
anti-windup term ``u - clip(u)`` is analysed at zero and its format is a few
least significant bits wide: whatever error reaches it, the value stays in
that format, so its error is capped there. The state's error then grows by a
fixed amount a step (the integrator's own gain of one), not by a fixed
factor, and the whole run certifies a 10-bit PWM step at the 12 V limit.

:func:`jaxility.lowering.propose_word_lengths` refuses a tolerance that the
run bound misses over ``n_steps`` even with every signal at 32 bits. The
refusal then gives the two numbers a person chooses between: the run bound
each output has over the whole run at 32 bits (the tightest tolerance that
run certifies), and the longest run over which every stated tolerance holds
(the samples a shorter certificate covers).
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from jaxility import lowering
from jaxility.errors import CoverageError, FixedPointBoundError
from jaxility.lowering import propose_word_lengths, to_fixed_point

jax.config.update("jax_enable_x64", True)

DT = 1e-3
STEPS = 3000  # three seconds at 1 kHz, the suite's length
REFERENCE = 40.0  # rad/s
VOLT_TOL = 12.0 / 1024  # one step of a 10-bit PWM at the 12 V limit
FINE_TOL = 12.0 / 2**20  # one step of a 20-bit converter at the 12 V limit
NAMES: dict[str, Any] = {
    "input_names": ("state", "reference", "speed"),
    "output_names": ("next_state", "voltage"),
}


@pytest.fixture(scope="module")
def pi() -> tuple[Any, list[tuple[Any, ...]], np.ndarray]:
    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=0.05,
        ki=0.5,
        kd=0.0,
        dt=DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.1,
        name="speed_pi",
    )
    step = lowering.discrete_step(pid, input_shapes=((), ()))
    fn = jax.jit(step.fn)
    t = np.arange(STEPS) * DT
    speed = 44.3 * (1.0 - np.exp(-t / 0.5))  # a rise that overshoots 40 rad/s
    x, records = np.asarray(step.initial_state), []
    for y in speed:
        records.append((x.copy(), np.array(REFERENCE), np.array(y)))
        x = np.asarray(fn(x, REFERENCE, y)[0])
    return step, records, speed


def _worst_voltage_error(ctrl: Any, step: Any, speed: np.ndarray) -> float:
    """The integer run against the float one, the state fed back in each."""
    fn = jax.jit(step.fn)
    raw, x = ctrl.quantize_input(0, step.initial_state), np.asarray(step.initial_state)
    worst = 0.0
    for y in speed:
        raw, u_raw = ctrl.step_int(
            raw, ctrl.quantize_input(1, REFERENCE), ctrl.quantize_input(2, y)
        )
        x, u = fn(x, REFERENCE, y)
        worst = max(worst, abs(float(ctrl.dequantize_output(1, u_raw)) - float(u)))
    return worst


def _refusal(step: Any, records: list[Any], n_steps: int) -> FixedPointBoundError:
    with pytest.raises(FixedPointBoundError) as info:
        propose_word_lengths(
            step,
            tolerances={"voltage": FINE_TOL},
            n_steps=n_steps,
            recorded=records,
            **NAMES,
        )
    return info.value


@pytest.mark.unit
def test_a_fed_back_state_bound_grows_by_a_fixed_amount_a_step(pi) -> None:
    step, records, speed = pi
    ctrl = to_fixed_point(step, recorded=records, word_length=32, **NAMES)
    voltage = [ctrl.error_bound_over(n)[1] for n in (1000, 2000, 3000)]
    # each thousand steps adds the same to the bound: it grows linearly, as
    # the integrator's own error does, not by a factor a step
    first, second = voltage[1] - voltage[0], voltage[2] - voltage[1]
    assert second == pytest.approx(first, rel=1e-3)
    assert voltage[2] == pytest.approx(3 * voltage[0], rel=1e-2)
    # volts over the whole run at 32 bits, as KNOWN_GAPS.md quotes
    assert voltage[2] == pytest.approx(3.4e-5, rel=0.05)
    # and it holds: the integer run stays within it at every step
    assert _worst_voltage_error(ctrl, step, speed) <= voltage[2]


@pytest.mark.unit
def test_the_whole_run_certifies_a_10_bit_pwm_step(pi) -> None:
    step, records, speed = pi
    proposal = propose_word_lengths(
        step,
        tolerances={"voltage": VOLT_TOL},
        n_steps=STEPS,
        recorded=records,
        **NAMES,
    )
    assert proposal.n_steps == STEPS
    assert proposal.bounds["voltage"] <= VOLT_TOL
    # the integrator state takes 32 bits, the voltage stays at 16
    assert proposal.word_lengths["state"] == 32
    assert proposal.word_lengths["voltage"] == 16
    worst = _worst_voltage_error(proposal.controller, step, speed)
    assert worst <= proposal.bounds["voltage"]


@pytest.mark.unit
def test_a_refused_run_states_its_32_bit_bound_and_the_run_that_holds(pi) -> None:
    step, records, _ = pi
    err = _refusal(step, records, STEPS)
    assert isinstance(err, CoverageError)
    assert err.op == "fixed-point[tolerance]"
    assert err.n_steps == STEPS
    assert err.tolerances == {"voltage": FINE_TOL}
    # the bound the whole run certifies at 32 bits, per output
    assert set(err.bounds) == {"next_state", "voltage"}
    assert FINE_TOL < err.bounds["voltage"] < 1e-4
    # and the samples over which the stated tolerance still holds
    assert 0 < err.certified_steps < STEPS
    assert err.certified_steps == 1021
    message = str(err)
    assert f"{err.certified_steps} steps" in message
    assert f"{err.bounds['voltage']:.3g}" in message
    assert f"n_steps={err.certified_steps}" in err.suggestion


@pytest.mark.unit
def test_the_run_a_refusal_names_is_the_longest_that_certifies(pi) -> None:
    step, records, _ = pi
    n = _refusal(step, records, STEPS).certified_steps
    proposal = propose_word_lengths(
        step,
        tolerances={"voltage": FINE_TOL},
        n_steps=n,
        recorded=records,
        **NAMES,
    )
    assert proposal.n_steps == n
    assert proposal.bounds["voltage"] <= FINE_TOL
    # one sample more is refused, and names the same run
    assert _refusal(step, records, n + 1).certified_steps == n


@pytest.mark.unit
def test_a_tolerance_no_step_holds_says_so(pi) -> None:
    step, records, _ = pi
    with pytest.raises(FixedPointBoundError) as info:
        propose_word_lengths(
            step,
            tolerances={"voltage": 1e-12},
            n_steps=STEPS,
            recorded=records,
            **NAMES,
        )
    err = info.value
    assert err.certified_steps == 0
    assert "not even over one step" in str(err)
    assert "n_steps" not in err.suggestion
