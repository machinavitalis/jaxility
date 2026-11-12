# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""One attempt names every unsupported operation in a function.

A ``CoverageError`` lists every operation the translator cannot lower,
with a count and the source line JAX recorded for each, and
:func:`jaxility.lowering.find_unsupported` returns the same list without
building anything.
"""

from __future__ import annotations

import inspect

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import COVERAGE_TABLE, find_unsupported, translate

jax.config.update("jax_enable_x64", True)


def _three_unsupported(e):
    s = jnp.sign(e)
    f = jnp.floor(e)
    return jnp.sum(s * f)


def _line_of(fn, offset: int) -> int:
    return inspect.getsourcelines(fn)[1] + offset


@pytest.mark.unit
def test_coverage_error_names_every_unsupported_primitive_with_count_and_line() -> None:
    with pytest.raises(CoverageError) as excinfo:
        translate(_three_unsupported, in_shapes=((3,),))
    err = excinfo.value
    msg = str(err)
    assert "3 operations" in msg
    for prim in ("sign", "floor", "reduce_sum"):
        assert repr(prim) in msg, msg
    assert [u.primitive for u in err.unsupported] == ["sign", "floor", "reduce_sum"]
    for u, offset in zip(err.unsupported, (1, 2, 3)):
        assert u.source is not None
        assert u.source.endswith(
            f"test_coverage_report.py:{_line_of(_three_unsupported, offset)}"
        )
        assert u.source in msg
    # The first failure keeps the structured fields callers already read.
    assert err.op == "sign"


@pytest.mark.unit
def test_find_unsupported_lists_the_same_ops_without_building() -> None:
    listed = find_unsupported(_three_unsupported, in_shapes=((3,),))
    with pytest.raises(CoverageError) as excinfo:
        translate(_three_unsupported, in_shapes=((3,),))
    assert listed == excinfo.value.unsupported
    assert find_unsupported(lambda x: jnp.sin(x) * 2.0, in_shapes=((3,),)) == ()


@pytest.mark.unit
def test_saturated_tanh_abs_law_lowers_with_nothing_left() -> None:
    def law(e):
        return jnp.tanh(jnp.abs(jnp.clip(e, -1.0, 1.0)))

    assert find_unsupported(law, in_shapes=((),)) == ()
    cf = translate(law, in_shapes=((),))
    for e in (-3.0, -1.0, -0.4, 0.0, 0.4, 1.0, 3.0):
        np.testing.assert_allclose(
            float(cf(np.array(e))[0]), float(law(jnp.asarray(e))), rtol=1e-15, atol=0
        )


@pytest.mark.unit
def test_every_failure_downstream_of_a_failure_is_still_named() -> None:
    def law(x):
        y = jnp.floor(x)  # unsupported; its result is unknown to the walk
        return jnp.sum(jnp.sign(y) * x)  # both still named

    names = [u.primitive for u in find_unsupported(law, in_shapes=((3,),))]
    assert names == ["floor", "sign", "reduce_sum"]


@pytest.mark.unit
def test_where_over_a_comparison_that_does_not_lower_is_named() -> None:
    def dead_band(e):
        return jnp.where(jnp.abs(e) < 0.05, 0.0, e)

    ops = [u.op for u in find_unsupported(dead_band, in_shapes=((),))]
    assert ops == ["lt", "jnp.where[traced]"]


@pytest.mark.unit
def test_rejected_control_flow_is_named_with_the_ops_inside_it() -> None:
    def law(x):
        return lax.cond(x[0] > 0, lambda v: jnp.floor(v), lambda v: v, x)

    ops = [u.op for u in find_unsupported(law, in_shapes=((3,),))]
    assert "lax.cond[traced]" in ops
    assert "floor" in ops


@pytest.mark.unit
def test_while_loop_headline_survives_aggregation() -> None:
    def law(x):
        y = jnp.floor(x)
        return lax.while_loop(lambda v: v[0] > 0, lambda v: v - 0.1, y)

    with pytest.raises(CoverageError) as excinfo:
        translate(law, in_shapes=((3,),))
    err = excinfo.value
    assert err.op == "lax.while_loop"
    assert "MJX" in err.suggestion or "closed-form" in err.suggestion
    assert "floor" in [u.primitive for u in err.unsupported]


# ---------------------------------------------------------------------------
# New element-wise handlers match JAX.
# ---------------------------------------------------------------------------

_ELEMENTWISE = [
    ("jnp.abs", jnp.abs, (-2.0, 2.0)),
    ("jnp.tanh", jnp.tanh, (-3.0, 3.0)),
    ("jnp.sinh", jnp.sinh, (-3.0, 3.0)),
    ("jnp.cosh", jnp.cosh, (-3.0, 3.0)),
    ("jnp.arcsin", jnp.arcsin, (-0.99, 0.99)),
    ("jnp.arccos", jnp.arccos, (-0.99, 0.99)),
    ("jnp.arctan", jnp.arctan, (-5.0, 5.0)),
    ("jnp.arcsinh", jnp.arcsinh, (-5.0, 5.0)),
    ("jnp.arccosh", jnp.arccosh, (1.01, 5.0)),
    ("jnp.log1p", jnp.log1p, (-0.9, 5.0)),
    ("jnp.expm1", jnp.expm1, (-3.0, 3.0)),
    ("jax.nn.sigmoid", jax.nn.sigmoid, (-30.0, 30.0)),
    ("jnp.square", jnp.square, (-3.0, 3.0)),
]


@pytest.mark.unit
@pytest.mark.parametrize(
    "row,fn,domain", _ELEMENTWISE, ids=[r for r, _, _ in _ELEMENTWISE]
)
def test_new_elementwise_handler_matches_jax(row, fn, domain) -> None:
    cf = translate(fn, in_shapes=((64,),))
    x = np.linspace(*domain, 64)
    np.testing.assert_allclose(
        cf(x)[0], np.asarray(fn(jnp.asarray(x))), rtol=1e-15, atol=1e-300
    )
    assert (row, "float64", "mock-cortex-a") in COVERAGE_TABLE


@pytest.mark.unit
def test_arctan2_handler_matches_jax() -> None:
    cf = translate(jnp.arctan2, in_shapes=((8,), (8,)))
    rng = np.random.default_rng(7)
    y, x = rng.standard_normal(8), rng.standard_normal(8)
    np.testing.assert_allclose(
        cf(y, x)[0], np.asarray(jnp.arctan2(jnp.asarray(y), jnp.asarray(x))), rtol=1e-15
    )


@pytest.mark.unit
def test_a_handler_crash_is_named_as_an_unsupported_op(monkeypatch) -> None:
    from jaxility.lowering import jax_to_casadi

    def crashing_sin(ca, xs, params):
        raise ValueError("operand layout not covered")

    monkeypatch.setitem(jax_to_casadi._PRIMITIVE_HANDLERS, "sin", crashing_sin)
    with pytest.raises(CoverageError) as excinfo:
        translate(lambda x: jnp.sin(x) + jnp.floor(x), in_shapes=((3,),))
    assert [u.op for u in excinfo.value.unsupported] == ["sin", "floor"]
    assert (
        "ValueError: operand layout not covered" in excinfo.value.unsupported[0].message
    )
