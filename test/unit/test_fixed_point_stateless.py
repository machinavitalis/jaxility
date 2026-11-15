# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A controller with no state converts to fixed point.

A cartpole held upright by an LQR with a force limit computes its force from
the measured state alone, so ``discrete_step`` gives it a zero-size state.
``propose_word_lengths`` chooses a word length for every signal with a run
bound on the force that certifies the tolerance; the empty state needs no
range and has no format to record; ``build_fixed_point`` builds it for the
host, whose C matches the bit-accurate model, and for a Cortex-M4.
"""

from __future__ import annotations

import ctypes
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_fixed_point
from jaxility.lowering import discrete_step, propose_word_lengths, to_fixed_point

cartpole_lqr = pytest.importorskip("cartpole_lqr")

jax.config.update("jax_enable_x64", True)

FORCE_LIMIT = 20.0
FORCE_TOL_N = 0.05
STEPS = 300
SPAN = np.array([1.0, 0.5, 2.0, 2.0])  # |x - upright| the analysis covers
NAMES = {"input_names": ("state", "x"), "output_names": ("next_state", "force")}


@pytest.fixture(scope="module")
def case():
    step = discrete_step(cartpole_lqr.controller(FORCE_LIMIT), input_shapes=((4,),))
    assert step.in_shapes[0] == (0,)  # stateless
    x, u = cartpole_lqr.closed_loop(
        FORCE_LIMIT, np.array([0.3, 0.1, 0.0, 0.0]), STEPS * cartpole_lqr.DT
    )
    assert np.all(np.abs(x - cartpole_lqr.UPRIGHT) <= SPAN)
    proposal = propose_word_lengths(
        step,
        tolerances={"force": FORCE_TOL_N},
        n_steps=STEPS,
        in_ranges=[None, (cartpole_lqr.UPRIGHT - SPAN, cartpole_lqr.UPRIGHT + SPAN)],
        name="cartpole_fx",
        **NAMES,
    )
    return step, x, u, proposal


def test_a_stateless_lqr_gets_word_lengths_with_a_certified_force_bound(
    case,
) -> None:
    step, x, u, proposal = case
    assert set(proposal.word_lengths) == {"state", "x", "next_state", "force"}
    bound = proposal.bounds["force"]
    assert 0.0 < bound <= FORCE_TOL_N
    fx = proposal.controller
    empty = np.zeros(0)
    worst = max(
        float(np.max(np.abs(fx(empty, xk)[1] - np.asarray(step.fn(empty, xk)[1]))))
        for xk in x
    )
    assert worst <= bound
    assert np.max(np.abs(u)) < FORCE_LIMIT  # inside the analyzed ranges
    entries = proposal.manifest_entries()
    assert "fixed-point:state" not in entries  # nothing to format
    assert "fixed-point:next_state" not in entries
    assert entries["fixed-point:force"].endswith("/nearest/saturate")
    assert entries["fixed-point-bound:force"].endswith(f"over {STEPS} steps")


def test_an_empty_state_needs_no_range_and_takes_recorded_signals(case) -> None:
    step, x, _, proposal = case
    recorded = to_fixed_point(step, recorded=[(np.zeros(0), xk) for xk in x], **NAMES)
    assert recorded.report.ranges["state"] == (0.0, 0.0)
    stated = to_fixed_point(
        step,
        in_ranges=[
            (0.0, 0.0),
            (cartpole_lqr.UPRIGHT - SPAN, cartpole_lqr.UPRIGHT + SPAN),
        ],
        word_lengths=proposal.word_lengths,
        name="cartpole_fx",
        **NAMES,
    )
    assert stated.c_source == proposal.controller.c_source


@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
def test_a_stateless_lqr_builds_in_fixed_point_and_its_c_is_the_model(
    case, tmp_path: Path
) -> None:
    _, x, _, proposal = case
    fx = proposal.controller
    built = build_fixed_point(proposal, target="host", out_dir=tmp_path)
    assert "float" not in fx.c_source and "double" not in fx.c_source
    lib = ctypes.CDLL(str(built.artifact_path))
    step_c = getattr(lib, fx.name)
    step_c.restype = None
    dtypes = [np.dtype(f.ctype.removesuffix("_t")) for f in fx.input_formats]
    out_dtypes = [np.dtype(f.ctype.removesuffix("_t")) for f in fx.output_formats]
    for xk in x[::7]:
        raw_x = fx.quantize_input(1, xk)
        ins = [np.zeros(1, dtypes[0]), np.ascontiguousarray(raw_x, dtypes[1])]
        outs = [np.zeros(1, out_dtypes[0]), np.zeros(1, out_dtypes[1])]
        step_c(*(a.ctypes.data_as(ctypes.c_void_p) for a in (*ins, *outs)))
        want = fx.step_int(np.zeros(0, dtypes[0]), raw_x)[1]
        assert int(outs[1][0]) == int(np.asarray(want).reshape(-1)[0])
    assert (
        built.manifest.toolchain_versions["fixed-point-bound:force"]
        == (proposal.manifest_entries()["fixed-point-bound:force"])
    )


@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None, reason="arm-none-eabi-gcc required"
)
def test_a_stateless_lqr_builds_in_fixed_point_for_a_cortex_m4(
    case, tmp_path: Path
) -> None:
    _, _, _, proposal = case
    built = build_fixed_point(proposal, target="cortex-m4", out_dir=tmp_path)
    head = built.artifact_path.read_bytes()[:20]
    assert head[:4] == b"\x7fELF" and int.from_bytes(head[18:20], "little") == 40


def test_the_float_step_and_the_model_agree_on_a_zero_state() -> None:
    step = discrete_step(cartpole_lqr.controller(FORCE_LIMIT), input_shapes=((4,),))
    out = step.fn(jnp.zeros(0), jnp.asarray(cartpole_lqr.UPRIGHT))
    assert float(np.asarray(out[1]).reshape(-1)[0]) == 0.0
