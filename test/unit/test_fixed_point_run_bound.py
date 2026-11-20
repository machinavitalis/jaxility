# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A tolerance no word lengths certify over a run names the run that holds.

:func:`jaxility.lowering.propose_word_lengths` refuses a tolerance that the
run bound misses over ``n_steps`` even with every signal at 32 bits. The
refusal then gives the two numbers a person chooses between: the run bound
each output has over the whole run at 32 bits (the tightest tolerance that
run certifies), and the longest run over which every stated tolerance holds
(the samples a shorter certificate covers).

The controller is a speed PI with back-calculation anti-windup, sampled at
1 kHz, whose state's run bound grows by a fixed factor each step: over three
seconds the bound is far past any useful tolerance, while the first few
hundred samples certify a 10-bit PWM step at the 12 V limit.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from jaxility import lowering
from jaxility.errors import CoverageError, FixedPointBoundError
from jaxility.lowering import propose_word_lengths

jax.config.update("jax_enable_x64", True)

DT = 1e-3
STEPS = 3000  # three seconds at 1 kHz, the suite's length
VOLT_TOL = 12.0 / 1024  # one step of a 10-bit PWM at the 12 V limit
NAMES: dict[str, Any] = {
    "input_names": ("state", "reference", "speed"),
    "output_names": ("next_state", "voltage"),
}


@pytest.fixture(scope="module")
def pi() -> tuple[Any, list[tuple[Any, ...]]]:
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
        records.append((x.copy(), np.array(40.0), np.array(y)))
        x = np.asarray(fn(x, 40.0, y)[0])
    return step, records


def _refusal(step: Any, records: list[Any], n_steps: int) -> FixedPointBoundError:
    with pytest.raises(FixedPointBoundError) as info:
        propose_word_lengths(
            step,
            tolerances={"voltage": VOLT_TOL},
            n_steps=n_steps,
            recorded=records,
            **NAMES,
        )
    return info.value


@pytest.mark.unit
def test_a_refused_run_states_its_32_bit_bound_and_the_run_that_holds(pi) -> None:
    step, records = pi
    err = _refusal(step, records, STEPS)
    assert isinstance(err, CoverageError)
    assert err.op == "fixed-point[tolerance]"
    assert err.n_steps == STEPS
    assert err.tolerances == {"voltage": VOLT_TOL}
    # the bound the whole run certifies at 32 bits, per output
    assert set(err.bounds) == {"next_state", "voltage"}
    assert err.bounds["voltage"] > VOLT_TOL
    # and the samples over which the stated tolerance still holds; the bound
    # grows by a fixed factor per step, as KNOWN_GAPS.md quotes
    assert 0 < err.certified_steps < STEPS
    assert err.certified_steps == 930
    assert err.bounds["voltage"] > 1e14
    message = str(err)
    assert f"{err.certified_steps} steps" in message
    assert f"{err.bounds['voltage']:.3g}" in message
    assert f"n_steps={err.certified_steps}" in err.suggestion


@pytest.mark.unit
def test_the_run_a_refusal_names_is_the_longest_that_certifies(pi) -> None:
    step, records = pi
    n = _refusal(step, records, STEPS).certified_steps
    proposal = propose_word_lengths(
        step,
        tolerances={"voltage": VOLT_TOL},
        n_steps=n,
        recorded=records,
        **NAMES,
    )
    assert proposal.n_steps == n
    assert proposal.bounds["voltage"] <= VOLT_TOL
    # one sample more is refused, and names the same run
    assert _refusal(step, records, n + 1).certified_steps == n


@pytest.mark.unit
def test_a_tolerance_no_step_holds_says_so(pi) -> None:
    step, records = pi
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
