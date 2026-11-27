# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Word lengths proposed per signal for a stated output precision.

:func:`jaxility.lowering.propose_word_lengths` chooses 16 or 32 bits for every
input and output of a controller so that the run bound of the fixed-point
controller (:meth:`FixedPointController.error_bound_over`) is within the
stated tolerance of each named output. The bound is a certificate: it holds
at every step of every scenario whose float signals stay inside the analyzed
ranges, here the ranges recorded from the suite itself. These tests run the
suite of a limited PID (two sines and a step), check the measured error of
every scenario against the certified bound and the bound against the
tolerance, and check that no widened signal can be narrowed.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from jaxility import build_fixed_point, lowering
from jaxility.errors import CoverageError
from jaxility.lowering import WordLengthProposal, propose_word_lengths, to_fixed_point

jax.config.update("jax_enable_x64", True)

DT = 1e-3
STEPS = 400
VOLT_TOL = 12.0 / 1024  # one step of a 10-bit PWM at the 12 V limit
NAMES: dict[str, Any] = {
    "input_names": ("state", "reference", "speed"),
    "output_names": ("next_state", "voltage"),
}


def _step() -> Any:
    jaxonomy = pytest.importorskip("jaxonomy")
    pid = jaxonomy.library.PIDController2DOF(
        kp=2.0,
        ki=6.0,
        kd=0.0,
        dt=DT,
        output_min=-12.0,
        output_max=12.0,
        anti_windup_method="back_calc",
        anti_windup_gain=0.1 / 6.0,
        name="pid",
    )
    return lowering.discrete_step(pid, input_shapes=((), ()))


def _suite() -> dict[str, np.ndarray]:
    t = np.arange(STEPS) * DT
    return {
        "sine_small": 5.0 * np.sin(2 * np.pi * 7.0 * t),
        "sine_large": 50.0 * np.sin(2 * np.pi * 40.0 * t),
        "step": (t >= 0.1005).astype(np.float64),
    }


def _float_runs(step: Any) -> tuple[list[tuple[Any, ...]], dict[str, list[float]]]:
    fn = jax.jit(step.fn)
    records, outs = [], {}
    for name, errors in _suite().items():
        x, volts = np.asarray(step.initial_state), []
        for e in errors:
            records.append((x.copy(), np.array(e), np.array(0.0)))
            x_next, u = fn(x, e, 0.0)
            volts.append(float(u))
            x = np.asarray(x_next)
        outs[name] = volts
    return records, outs


def _worst(ctrl: Any, step: Any, errors: np.ndarray, volts: list[float]) -> float:
    x = ctrl.quantize_input(0, step.initial_state)
    worst = 0.0
    for e, want in zip(errors, volts):
        x, u = ctrl.step_int(x, ctrl.quantize_input(1, e), ctrl.quantize_input(2, 0.0))
        worst = max(worst, abs(float(ctrl.dequantize_output(1, u)) - want))
    return worst


@pytest.fixture(scope="module")
def case() -> tuple[Any, list[Any], dict[str, list[float]], WordLengthProposal]:
    step = _step()
    records, volts = _float_runs(step)
    proposal = propose_word_lengths(
        step,
        tolerances={"voltage": VOLT_TOL},
        n_steps=STEPS,
        recorded=records,
        name="speed_fx",
        **NAMES,
    )
    return step, records, volts, proposal


@pytest.mark.unit
def test_proposed_word_lengths_certify_the_tolerance_on_every_scenario(case) -> None:
    step, _, volts, proposal = case
    assert set(proposal.word_lengths) == {
        "state",
        "reference",
        "speed",
        "next_state",
        "voltage",
    }
    assert set(proposal.word_lengths.values()) <= {16, 32}
    # the all-16 controller does not meet the tolerance: the integrator state
    # and the reference it integrates are widened, the rest stay at 16
    assert proposal.word_lengths == {
        "state": 32,
        "next_state": 32,
        "reference": 32,
        "speed": 16,
        "voltage": 16,
    }
    assert proposal.bounds["voltage"] <= VOLT_TOL
    assert proposal.bounds["voltage"] < 3e-4  # volts: the bound CLAIMS.md quotes
    assert proposal.n_steps == STEPS
    ctrl = proposal.controller
    io = dict(zip(ctrl.input_names, ctrl.input_formats)) | dict(
        zip(ctrl.output_names, ctrl.output_formats)
    )
    assert {n: f.word_length for n, f in io.items()} == proposal.word_lengths
    # a fed-back output takes its input's width
    assert proposal.word_lengths["next_state"] == proposal.word_lengths["state"]
    for name, errors in _suite().items():
        worst = _worst(ctrl, step, errors, volts[name])
        assert worst <= proposal.bounds["voltage"], (name, worst, proposal.bounds)


@pytest.mark.unit
def test_no_widened_signal_can_be_narrowed_and_keep_the_certificate(case) -> None:
    _, records, _, proposal = case
    wide = [
        n
        for n, w in proposal.word_lengths.items()
        if w == 32 and n != "next_state"  # follows the state
    ]
    assert wide
    for name in wide:
        narrowed = {**proposal.word_lengths, name: 16}
        if name == "state":
            narrowed["next_state"] = 16
        ctrl = to_fixed_point(
            _step(),
            recorded=records,
            word_lengths={k: v for k, v in narrowed.items() if k != "next_state"},
            **NAMES,
        )
        assert ctrl.error_bound_over(STEPS)[1] > VOLT_TOL, name


@pytest.mark.unit
def test_a_trial_that_breaks_the_tolerance_is_not_bounded_past_that_step(
    case, monkeypatch
) -> None:
    # Each step's bound is the running maximum, so a trial whose bound breaks a
    # tolerance at a step never meets it again: the search stops bounding it
    # there, and proposes what it proposed when it bounded every trial in full.
    step, records, _, proposal = case
    runs: list[list[float]] = []
    running = lowering.FixedPointController._running_bounds

    def counted(self, n_steps, *args, **kwargs):
        voltages: list[float] = []
        runs.append(voltages)
        for bounds in running(self, n_steps, *args, **kwargs):
            voltages.append(bounds[1])
            yield bounds

    monkeypatch.setattr(lowering.FixedPointController, "_running_bounds", counted)
    again = propose_word_lengths(
        step,
        tolerances={"voltage": VOLT_TOL},
        n_steps=STEPS,
        recorded=records,
        name="speed_fx",
        **NAMES,
    )
    assert again.word_lengths == proposal.word_lengths
    assert again.bounds == proposal.bounds
    stopped = [r for r in runs if len(r) < STEPS]
    assert stopped, [len(r) for r in runs]  # the all-16 controller, at least
    for voltages in stopped:
        assert voltages[-1] > VOLT_TOL >= max(voltages[:-1], default=0.0)
    for voltages in runs:
        assert voltages == sorted(voltages)  # a running maximum


@pytest.mark.unit
def test_a_tolerance_met_at_16_bits_keeps_every_signal_at_16(case) -> None:
    step, records, _, _ = case
    loose = propose_word_lengths(
        step, tolerances={"voltage": 12.0}, n_steps=STEPS, recorded=records, **NAMES
    )
    assert set(loose.word_lengths.values()) == {16}
    assert loose.bounds["voltage"] <= 12.0


@pytest.mark.unit
def test_a_tolerance_no_word_length_meets_is_refused_with_the_32_bit_bound(
    case,
) -> None:
    step, records, _, _ = case
    with pytest.raises(CoverageError, match=r"voltage.*32 bits") as info:
        propose_word_lengths(
            step,
            tolerances={"voltage": 1e-12},
            n_steps=STEPS,
            recorded=records,
            **NAMES,
        )
    assert info.value.op == "fixed-point[tolerance]"


@pytest.mark.unit
def test_a_tolerance_must_name_an_output(case) -> None:
    step, records, _, _ = case
    with pytest.raises(CoverageError, match="speed"):
        propose_word_lengths(
            step, tolerances={"speed": 1.0}, n_steps=STEPS, recorded=records, **NAMES
        )
    with pytest.raises(CoverageError, match="positive"):
        propose_word_lengths(
            step, tolerances={"voltage": 0.0}, n_steps=STEPS, recorded=records, **NAMES
        )


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
def test_build_fixed_point_takes_the_proposal_and_records_its_bound(
    case, tmp_path: Path
) -> None:
    _, _, _, proposal = case
    built = build_fixed_point(proposal, target="host", out_dir=tmp_path)
    entries = built.manifest.toolchain_versions
    assert (
        entries["fixed-point:voltage"]
        == (proposal.controller.manifest_entries()["fixed-point:voltage"])
    )
    bound = entries["fixed-point-bound:voltage"]
    assert bound == (
        f"{proposal.bounds['voltage']!r} <= {VOLT_TOL!r} over {STEPS} steps"
    )
    assert built.c_path.read_text() == proposal.controller.c_source
