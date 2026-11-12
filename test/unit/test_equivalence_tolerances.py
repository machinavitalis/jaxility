# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Tolerances per signal, a row for every target family.

``compare`` on a speed controller's own signals ("speed", "voltage") or on
family ``cortex-m4`` used to raise ``KeyError`` and send the user to edit the
library's table. A caller now states a tolerance per signal, every target
profile's family has a row, and a failed report names what it measured.
"""

from __future__ import annotations

import numpy as np
import pytest

from jaxility.errors import EquivalenceError
from jaxility.targets import ALL_TARGETS
from jaxility.testing import Tolerance, compare
from jaxility.testing.tolerances import lookup_tolerance, quantities_for

ROBOT_QUANTITIES = {"joint_position", "joint_velocity", "actuator_torque"}


def _speed_loop(n: int = 100) -> dict[str, np.ndarray]:
    t = np.arange(n) * 1e-3
    return {
        "speed": 60.0 * (1 - np.exp(-t / 0.05)),
        "voltage": 12.0 * np.exp(-t / 0.05),
    }


def test_compare_takes_a_tolerance_stated_per_signal() -> None:
    source = _speed_loop()
    candidate = {k: v + 1e-12 for k, v in source.items()}
    report = compare(
        source,
        candidate,
        target_family="host-darwin",
        dtype="float64",
        tolerances={
            "speed": Tolerance(abs_tol=1e-9, rel_tol=1e-9),
            "voltage": (1e-9, 1e-9),
        },
    )
    assert report.overall_passed
    used = {q.quantity: q.tolerance for q in report.per_quantity}
    assert used["speed"].abs_tol == 1e-9 and used["voltage"].rationale == (
        "stated by the caller"
    )


def test_stated_tolerance_catches_a_planted_error_at_its_step() -> None:
    source = _speed_loop()
    candidate = {k: v.copy() for k, v in source.items()}
    candidate["voltage"][37:] *= 1.02
    report = compare(
        source,
        candidate,
        target_family="cortex-m4",
        dtype="float64",
        tolerances={"speed": (1e-9, 1e-9), "voltage": (1e-9, 1e-9)},
    )
    voltage = next(q for q in report.per_quantity if q.quantity == "voltage")
    assert not voltage.passed and voltage.first_violation_step == 37
    with pytest.raises(
        EquivalenceError, match="'voltage' first exceeds its bound at step 37"
    ):
        report.assert_passed()


def test_a_signal_without_a_tolerance_says_how_to_state_one() -> None:
    source = _speed_loop()
    with pytest.raises(KeyError, match=r"tolerances=\{'voltage': Tolerance"):
        compare(
            source,
            source,
            target_family="host-darwin",
            dtype="float64",
            tolerances={"speed": (1e-9, 1e-9)},
        )


def test_a_tolerance_for_a_signal_not_compared_is_refused() -> None:
    source = _speed_loop()
    with pytest.raises(EquivalenceError, match="torque"):
        compare(
            source,
            source,
            target_family="host-darwin",
            dtype="float64",
            tolerances={"speed": (1, 1), "voltage": (1, 1), "torque": (1, 1)},
        )


def test_every_target_family_has_a_row() -> None:
    families = {t.family for t in ALL_TARGETS.values()}
    for family in families:
        covered = set(quantities_for(family, "float64")) | set(
            quantities_for(family, "float32")
        )
        assert ROBOT_QUANTITIES <= covered, (family, covered)


def test_unmeasured_family_rows_say_they_mirror_cortex_a76() -> None:
    for dtype in ("float32", "float64"):
        for quantity in ROBOT_QUANTITIES:
            row = lookup_tolerance("cortex-m4", dtype, quantity)
            base = lookup_tolerance("cortex-a76", dtype, quantity)
            assert (row.abs_tol, row.rel_tol, row.grade) == (
                base.abs_tol,
                base.rel_tol,
                base.grade,
            )
            assert "not measured on cortex-m4" in row.rationale


def test_compare_on_cortex_m4_family_does_not_raise() -> None:
    traj = {q: np.zeros((10, 1)) for q in ROBOT_QUANTITIES}
    assert compare(
        traj, traj, target_family="cortex-m4", dtype="float32"
    ).overall_passed


def test_suggestion_names_only_what_the_comparison_measured() -> None:
    """A plant mismatch on the force reads as a measurement, not a guess."""
    n = 60
    source = {q: np.zeros((n, 1)) for q in ROBOT_QUANTITIES}
    candidate = {q: v.copy() for q, v in source.items()}
    candidate["actuator_torque"][12:, 0] = 1e-6 * np.exp(np.arange(n - 12) / 8.0)
    report = compare(source, candidate, target_family="cortex-a76", dtype="float64")
    force = next(q for q in report.per_quantity if q.quantity == "actuator_torque")
    text = force.suggestion or ""
    assert "step 12" in text and f"at step {n - 1}" in text and "grows" in text
    for guess in ("actuator block", "template", "integrator", "dtype", "friction"):
        assert guess not in text
