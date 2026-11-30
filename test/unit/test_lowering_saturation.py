# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Saturation lowers: ``jnp.clip`` / ``jnp.minimum`` / ``jnp.maximum``.

A controller's command saturation, anti-windup clamp and rate limits are
written with these. They trace to the ``max`` / ``min`` primitives; if
those do not lower, the limit has to live in the host loop and the
generated C is not the controller the model checked.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.lowering import translate

jax.config.update("jax_enable_x64", True)

LIMIT = 12.0


def _saturated(e):
    return jnp.clip(2.0 * e, -LIMIT, LIMIT)


def _same(a: float, b: float) -> bool:
    """Equal including NaN-ness and the sign of zero."""
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    return a == b and np.signbit(a) == np.signbit(b)


@pytest.mark.unit
def test_clip_lowers_and_matches_jax_on_both_sides_of_each_bound() -> None:
    cf = translate(_saturated, in_shapes=((),))
    assert {"max", "min"} <= cf.primitives_used
    eps = np.finfo(np.float64).eps
    probes = []
    for bound in (-LIMIT / 2, LIMIT / 2):  # e at which 2e hits each bound
        probes += [bound, bound * (1 - 4 * eps), bound * (1 + 4 * eps)]
    probes += [0.0, -0.0, 3.0, -3.0, 1e6, -1e6, np.inf, -np.inf]
    for e in probes:
        got = float(cf(np.array(e))[0])
        want = float(_saturated(jnp.asarray(e)))
        assert _same(got, want), (e, got, want)


@pytest.mark.unit
def test_maximum_minimum_match_jax_on_nan_inf_and_signed_zero() -> None:
    cf = translate(
        lambda a, b: (jnp.maximum(a, b), jnp.minimum(a, b)), in_shapes=((), ())
    )
    vals = [np.nan, -np.inf, -1.0, -0.0, 0.0, 1.0, np.inf]
    for a in vals:
        for b in vals:
            got = [float(v) for v in cf(np.array(a), np.array(b))]
            want = [float(jnp.maximum(a, b)), float(jnp.minimum(a, b))]
            for g, w in zip(got, want):
                assert _same(g, w), (a, b, got, want)


def _returning_at_a_zero_tie(ca, fn, operand):
    """``fn`` (fmax or fmin) returning ``operand(a, b)``'s zero at a tie of
    -0 and +0, as C allows; every other result as ``fn``'s."""

    def tied(a, b):
        m = fn(a, b)
        tie = (a == b) * (m == 0)
        sign = ca.copysign(1.0, m) * (1 - tie) + ca.copysign(1.0, operand(a, b)) * tie
        return ca.copysign(m, sign)

    return tied


@pytest.mark.unit
@pytest.mark.parametrize("tie", ["first", "second"])
def test_signed_zero_matches_jax_whichever_zero_the_c_library_returns(
    tie: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C lets fmax(-0, +0) and fmin(-0, +0) return either zero; the lowered
    max, min, clip and reductions match JAX with a library that returns
    the first operand at a tie and with one that returns the second."""
    import casadi as ca

    operand = (lambda a, b: a) if tie == "first" else (lambda a, b: b)
    for name in ("fmax", "fmin"):
        fn = _returning_at_a_zero_tie(ca, getattr(ca, name), operand)
        monkeypatch.setattr(ca, name, fn)
        x, y = ca.SX.sym("x"), ca.SX.sym("y")
        at = ca.Function(name, [x, y], [fn(x, y)])
        for a, b in ((-0.0, 0.0), (0.0, -0.0)):
            assert _same(float(at(a, b)), operand(a, b)), (name, tie, a, b)

    def f(a, b, c):
        pair = jnp.stack([a, b])
        return (
            jnp.maximum(a, b),
            jnp.minimum(a, b),
            jnp.clip(c, a, b),
            jnp.max(pair),
            jnp.min(pair),
        )

    cf = translate(f, in_shapes=((), (), ()))
    vals = [np.nan, -np.inf, -1.0, -0.0, 0.0, 1.0, np.inf]
    for a in vals:
        for b in vals:
            for c in (-0.0, 0.0, 2.0):
                got = [float(v) for v in cf(np.array(a), np.array(b), np.array(c))]
                want = [float(v) for v in f(*map(jnp.asarray, (a, b, c)))]
                for g, w in zip(got, want):
                    assert _same(g, w), (tie, a, b, c, got, want)


@pytest.mark.unit
def test_maximum_lowers_elementwise_on_vectors() -> None:
    def f(x, y):
        return jnp.maximum(x, y) - jnp.minimum(x, 0.5)

    cf = translate(f, in_shapes=((4,), (4,)))
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal(4), rng.standard_normal(4)
    np.testing.assert_array_equal(
        cf(x, y)[0], np.asarray(f(jnp.asarray(x), jnp.asarray(y)))
    )


@pytest.mark.unit
def test_max_min_derivative_at_a_tie_matches_jax() -> None:
    import casadi as ca

    def f(v):
        return jnp.stack([jnp.maximum(v[0], v[1]), jnp.minimum(v[0], v[1])])

    cf = translate(f, in_shapes=((2,),))
    (x,) = cf.sx_inputs
    jac = ca.Function("tie_jacobian", [x], [ca.jacobian(cf.sx_outputs[0], x)])
    for point in ([1.0, 1.0], [2.0, -3.0], [-3.0, 2.0]):
        got = np.asarray(jac(np.array(point)))
        want = np.asarray(jax.jacobian(f)(jnp.asarray(point)))
        np.testing.assert_array_equal(got, want)


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("cc") is None, reason="no host C compiler")
def test_saturated_controller_c_holds_its_limit(tmp_path: Path) -> None:
    """The limit lives in the generated C: compiled, it saturates like JAX."""
    import casadi as ca

    def pi_law(e, integ):
        # Saturated PI command with a clamped (anti-windup) integrator.
        integ_next = jnp.clip(integ + 1e-3 * e, -2.0, 2.0)
        return jnp.clip(4.0 * e + 3.0 * integ_next, -LIMIT, LIMIT), integ_next

    cf = translate(pi_law, in_shapes=((), ()), name="pi_law")
    gen = ca.CodeGenerator("pi_law.c")
    gen.add(cf.fn)
    gen.generate(f"{tmp_path}/")
    c_file = tmp_path / "pi_law.c"
    source = c_file.read_text()
    assert "fmax" in source and "fmin" in source
    lib = tmp_path / "pi_law.so"
    subprocess.run(
        ["cc", "-O2", "-shared", "-fPIC", str(c_file), "-o", str(lib), "-lm"],
        check=True,
        capture_output=True,
    )
    compiled = ca.external("pi_law", str(lib))
    for e in (-1e3, -3.1, -3.0, -2.9, 0.0, 2.9, 3.0, 3.1, 1e3):
        for integ in (-5.0, -2.0, 0.0, 2.0, 5.0):
            u_c, i_c = (float(v) for v in compiled(e, integ))
            u_j, i_j = (float(v) for v in pi_law(jnp.asarray(e), jnp.asarray(integ)))
            assert _same(u_c, u_j) and _same(i_c, i_j), (e, integ, u_c, u_j)
            assert -LIMIT <= u_c <= LIMIT
            assert -2.0 <= i_c <= 2.0
