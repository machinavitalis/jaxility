# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Operations that are a static rewrite of what already lowers.

A sum, a largest or a smallest over a static number of terms is a chain of
``add``, ``max`` or ``min``; ``iota`` is a constant; static padding and a
gather at constant indices only move elements; ``copy`` is the identity; and
a jitted function's own constants are constants. jaxonomy's public plants
hit each of these (the quadcopter's ``jnp.sum`` and ``jnp.diag``, ``MinMax``,
``SumOfElements``, ``Slice``, a ``Product`` with a divisor).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.lowering import COVERAGE_TABLE, find_unsupported, translate
from jaxility.lowering.coverage import _real_families

jax.config.update("jax_enable_x64", True)


def _signed(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.choice([-1.0, 1.0], shape) * 10.0 ** rng.uniform(-3, 3, shape)


@pytest.mark.unit
@pytest.mark.parametrize(
    "reduce", [jnp.sum, jnp.max, jnp.min], ids=["sum", "max", "min"]
)
@pytest.mark.parametrize(
    "shape,axis",
    [((1,), None), ((7,), None), ((32,), None), ((32, 3), 0), ((3, 32), 1)],
)
def test_a_reduction_over_one_axis_is_bit_exact_with_jax(reduce, shape, axis) -> None:
    def fn(x):
        return reduce(x, axis=axis)

    cf = translate(fn, in_shapes=(shape,), target_family="host-darwin")
    rng = np.random.default_rng(shape[0])
    for _ in range(20):
        x = _signed(rng, shape)
        assert np.array_equal(cf(x)[0], np.asarray(fn(jnp.asarray(x))))


@pytest.mark.unit
def test_a_sum_over_more_terms_or_both_axes_is_within_rounding() -> None:
    eps = np.finfo(np.float64).eps
    for shape in ((100,), (4, 8), (6, 5)):
        n = int(np.prod(shape))
        cf = translate(jnp.sum, in_shapes=(shape,))
        rng = np.random.default_rng(n)
        for _ in range(20):
            x = _signed(rng, shape)
            want = float(jnp.sum(jnp.asarray(x)))
            assert abs(float(cf(x)[0]) - want) <= 2 * (n - 1) * eps * np.abs(x).sum()


@pytest.mark.unit
def test_max_and_min_propagate_nan_and_empty_results_are_jaxs() -> None:
    x = np.array([1.0, np.nan, -2.0])
    for reduce in (jnp.max, jnp.min):
        assert np.isnan(translate(reduce, in_shapes=((3,),))(x)[0])
    cases = [
        (lambda v, y: jnp.sum(v) + y, 3.0),
        (lambda v, y: jnp.max(v, initial=-jnp.inf) + y, -np.inf),
        (lambda v, y: jnp.min(v, initial=jnp.inf) + y, np.inf),
    ]
    for fn, want in cases:
        assert float(translate(fn, in_shapes=((0,), ()))(np.zeros(0), 3.0)[0]) == want


@pytest.mark.unit
def test_jaxonomys_minmax_and_sum_of_elements_lower() -> None:
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility.lowering import discrete_step

    lib = jaxonomy.library
    for block, shapes in (
        (lib.MinMax(3, "max"), ((), (), ())),
        (lib.MinMax(2, "min"), ((), ())),
        (lib.SumOfElements(), ((4,),)),
        (lib.Slice("1:3"), ((4,),)),
    ):
        step = discrete_step(block, input_shapes=shapes)
        assert find_unsupported(step.fn, in_shapes=step.in_shapes) == (), block
        cf = translate(step.fn, in_shapes=step.in_shapes)
        args = [
            np.linspace(-1.0, 2.0, int(np.prod(s))).reshape(s) + i
            for i, s in enumerate(shapes)
        ]
        want = np.asarray(step.fn(jnp.zeros(0), *args)[1])
        assert np.array_equal(cf(np.zeros(0), *args)[1].reshape(want.shape), want), (
            block
        )


@pytest.mark.unit
def test_iota_folds_to_a_constant() -> None:
    def fn(x):
        return jnp.eye(3) @ x + jnp.arange(3.0) * x[0]

    cf = translate(fn, in_shapes=((3,),))
    x = np.array([2.0, -1.0, 0.5])
    assert np.array_equal(cf(x)[0], np.asarray(fn(jnp.asarray(x))))
    assert "iota" in cf.primitives_used


@pytest.mark.unit
@pytest.mark.parametrize(
    "fn,shape",
    [
        (lambda x, c: jnp.diag(x), (3,)),
        (lambda x, c: jnp.pad(x, (1, 2), constant_values=c), (3,)),
        (lambda x, c: jax.lax.pad(x, c, ((0, 0, 2),)), (3,)),
        (lambda x, c: jax.lax.pad(x, c, ((-1, 1, 0),)), (3,)),
        (lambda x, c: jnp.pad(x, ((1, 0), (0, 2)), constant_values=c), (2, 3)),
        (lambda x, c: jax.lax.pad(x, 0.0, ((0, 1, 1), (1, -1, 0))), (2, 3)),
    ],
    ids=["diag", "pad", "interior", "crop", "matrix", "matrix-interior-crop"],
)
def test_static_padding_places_the_elements(fn, shape) -> None:
    cf = translate(fn, in_shapes=(shape, ()))
    x = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    want = np.asarray(fn(jnp.asarray(x), jnp.asarray(-7.0)))
    assert np.array_equal(cf(x, -7.0)[0].reshape(want.shape), want)


@pytest.mark.unit
@pytest.mark.parametrize(
    "fn,shape",
    [
        (lambda x: x[jnp.array([2, 0, 2])], (3,)),
        (lambda x: jnp.take(x, jnp.array([1, 0]), axis=0), (3, 2)),
        (lambda x: jnp.take(x, jnp.array([2, 0]), axis=1), (2, 3)),
        (lambda x: x[jnp.array([1, -1])], (3,)),
    ],
    ids=["vector", "rows", "columns", "negative"],
)
def test_a_gather_at_constant_indices_picks_the_elements(fn, shape) -> None:
    cf = translate(fn, in_shapes=(shape,))
    x = np.arange(1.0, 1.0 + np.prod(shape)).reshape(shape)
    want = np.asarray(fn(jnp.asarray(x)))
    assert np.array_equal(cf(x)[0].reshape(want.shape), want)


@pytest.mark.unit
def test_a_product_with_a_divisor_lowers() -> None:
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility.lowering import discrete_step

    step = discrete_step(
        jaxonomy.library.Product(3, operators="**/"), input_shapes=((2,), (2,), (2,))
    )
    assert find_unsupported(step.fn, in_shapes=step.in_shapes) == ()
    cf = translate(step.fn, in_shapes=step.in_shapes)
    a, b, c = np.array([1.5, -2.0]), np.array([0.25, 3.0]), np.array([-4.0, 0.5])
    want = np.asarray(step.fn(jnp.zeros(0), a, b, c)[1])
    assert np.array_equal(cf(np.zeros(0), a, b, c)[1], want)


@pytest.mark.unit
def test_a_gather_at_a_traced_or_out_of_range_index_is_refused() -> None:
    traced = find_unsupported(  # an unsigned index: no negative-index check
        lambda x, i: jnp.take(
            x, jnp.stack([i.astype(jnp.uint32), jnp.uint32(0)]), mode="clip"
        ),
        in_shapes=((3,), ()),
    )
    assert "dynamic_slice[traced]" in {u.row for u in traced}
    outside = find_unsupported(
        lambda x: jnp.take(x, jnp.array([0, 5]), mode="fill"), in_shapes=((3,),)
    )
    assert [u.op for u in outside] == ["gather[out-of-bounds]"]


@pytest.mark.unit
def test_a_jitted_function_with_its_own_constants_lowers() -> None:
    weights = jnp.array([1.0, -2.0, 0.5])

    @jax.jit
    def weighted(x):
        return x * weights + jnp.array([0.25, 0.5, 0.75])

    cf = translate(lambda x: weighted(x) * 2.0, in_shapes=((3,),))
    x = np.array([2.0, 1.0, -4.0])
    assert np.array_equal(cf(x)[0], np.asarray(weighted(jnp.asarray(x)) * 2.0))


@pytest.mark.unit
def test_every_new_primitive_has_its_row_on_every_real_family() -> None:
    for family in _real_families():
        for prim in (
            "reduce_sum",
            "reduce_max",
            "reduce_min",
            "iota",
            "pad",
            "gather",
            "copy",
        ):
            assert COVERAGE_TABLE[(prim, "float64", family)].supported, (prim, family)
    for op in ("jnp.sum", "jnp.max", "jnp.min"):
        assert COVERAGE_TABLE[(op, "float64", "mock-cortex-a")].supported
