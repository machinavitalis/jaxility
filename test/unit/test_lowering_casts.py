# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Casts and shape ops lower with JAX's semantics, never as the identity.

CasADi has one numeric type (double), so a dtype conversion or a shape
change can look like a no-op to the translator. Each test here pins a
case where passing the value through would differ from JAX.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import translate

jax.config.update("jax_enable_x64", True)

_FLOATS = [
    2.7,
    -2.7,
    0.5,
    -0.5,
    -0.0,
    255.9,
    256.0,
    3e9,
    -3e9,
    2147483647.5,
    -2147483648.9,
    1e19,
    -1e19,
    np.nan,
    np.inf,
    -np.inf,
]


def _roundtrip(int_dtype):
    return lambda x: x.astype(int_dtype).astype(jnp.float64)


@pytest.mark.unit
def test_float_to_int32_cast_truncates_toward_zero_like_jax() -> None:
    f = _roundtrip(jnp.int32)
    cf = translate(f, in_shapes=((),))
    assert float(cf(np.array(2.7))[0]) == float(f(jnp.array(2.7))) == 2.0
    assert float(cf(np.array(-2.7))[0]) == float(f(jnp.array(-2.7))) == -2.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "int_dtype", [jnp.int8, jnp.int32, jnp.int64, jnp.uint8, jnp.uint32]
)
def test_float_to_int_cast_saturates_and_maps_nan_to_zero_like_jax(int_dtype) -> None:
    f = _roundtrip(int_dtype)
    cf = translate(f, in_shapes=((),))
    for x in _FLOATS:
        got = float(cf(np.array(x))[0])
        want = float(f(jnp.asarray(x)))
        # An integer has no negative zero.
        assert got == want and (got != 0 or not np.signbit(got)), (
            int_dtype,
            x,
            got,
            want,
        )


@pytest.mark.unit
def test_float_to_int_cast_on_a_vector_matches_jax() -> None:
    f = _roundtrip(jnp.int16)
    cf = translate(f, in_shapes=((len(_FLOATS),),))
    x = np.array(_FLOATS)
    np.testing.assert_array_equal(cf(x)[0], np.asarray(f(jnp.asarray(x))))


@pytest.mark.unit
def test_float_to_bool_cast_matches_jax() -> None:
    def f(x):
        return x.astype(jnp.bool_).astype(jnp.float64)

    cf = translate(f, in_shapes=((),))
    for x in (0.0, -0.0, 1e-300, -2.0, np.nan, np.inf):
        assert float(cf(np.array(x))[0]) == float(f(jnp.asarray(x))), x


@pytest.mark.unit
def test_cast_of_a_constant_matches_jax() -> None:
    def f(x):
        return x + jnp.asarray([2.7, -2.7, 300.0]).astype(jnp.int8).astype(jnp.float64)

    cf = translate(f, in_shapes=((3,),))
    np.testing.assert_array_equal(cf(np.zeros(3))[0], np.asarray(f(jnp.zeros(3))))


@pytest.mark.unit
def test_float64_to_float32_cast_is_refused_by_name() -> None:
    def f(x):
        return x.astype(jnp.float32).astype(jnp.float64)

    with pytest.raises(CoverageError) as excinfo:
        translate(f, in_shapes=((),))
    assert excinfo.value.op == "convert_element_type[float64->float32]"


@pytest.mark.unit
def test_narrowing_int_cast_wraps_as_jax_does() -> None:
    # JAX wraps a value modulo the narrower type (two's complement); the double
    # the lowering holds is exact for these integers, and so is the wrap.
    def f(x):
        return x.astype(jnp.int32).astype(jnp.int8).astype(jnp.float64)

    cf = translate(f, in_shapes=((),))
    for x in (-300.0, -129.0, -128.0, -1.0, 0.0, 127.0, 128.0, 255.0, 256.0, 1000.7):
        assert float(cf(x)[0]) == float(f(jnp.asarray(x))), x


@pytest.mark.unit
def test_integer_division_is_refused_by_name() -> None:
    def f(x):
        return jax.lax.div(x.astype(jnp.int32), jnp.int32(2)).astype(jnp.float64)

    with pytest.raises(CoverageError) as excinfo:
        translate(f, in_shapes=((),))
    assert excinfo.value.op == "div[int32]"


@pytest.mark.unit
def test_widening_casts_are_exact() -> None:
    def f(x):
        return x.astype(jnp.int8).astype(jnp.int32).astype(jnp.float64) + x.astype(
            jnp.float64
        )

    cf = translate(f, in_shapes=((),), dtype="float32")
    for x in (2.7, -130.5, 1e3):
        x32 = np.float32(x)
        assert float(cf(np.array(x32))[0]) == float(f(jnp.asarray(x32))), x


# ---------------------------------------------------------------------------
# Shape ops CasADi treats differently from JAX.
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_squeeze_of_a_row_yields_a_column() -> None:
    def f(x):
        row = x[None, :]
        return jnp.concatenate([jnp.squeeze(row, 0) * x, x])

    cf = translate(f, in_shapes=((3,),))
    x = np.array([1.0, -2.0, 3.0])
    np.testing.assert_array_equal(cf(x)[0], np.asarray(f(jnp.asarray(x))))


@pytest.mark.unit
def test_broadcast_of_a_size_one_vector_tiles() -> None:
    def f(x):
        return jnp.concatenate([jnp.broadcast_to(x[0:1], (3,)), x])

    cf = translate(f, in_shapes=((3,),))
    x = np.array([1.0, -2.0, 3.0])
    np.testing.assert_array_equal(cf(x)[0], np.asarray(f(jnp.asarray(x))))


@pytest.mark.unit
@pytest.mark.parametrize(
    "in_shape,out_shape",
    [
        ((2, 3), (6,)),
        ((2, 3), (3, 2)),
        ((6,), (2, 3)),
        ((6,), (3, 2)),
        ((3, 2), (1, 6)),
    ],
)
def test_reshape_is_row_major_like_jax(in_shape, out_shape) -> None:
    def f(m):
        return m.reshape(out_shape)

    cf = translate(f, in_shapes=(in_shape,))
    m = np.arange(6.0).reshape(in_shape) + 0.5
    got = cf(m)[0]
    want = np.asarray(f(jnp.asarray(m)))
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


@pytest.mark.unit
def test_where_over_a_constant_mixed_mask_selects_elementwise() -> None:
    mask = jnp.array([True, False, True])

    def f(x):
        return jnp.where(mask, x, -x)

    cf = translate(f, in_shapes=((3,),))
    x = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(cf(x)[0], np.asarray(f(jnp.asarray(x))))
