# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The step lane's table lookups, first-true searches and fixed loops.

What a traced chart steps through, each checked against JAX on the same values:
an ``argmax`` (the first true guard; ties to the first, a NaN as the largest),
an ``any`` or ``all`` over a vector, a gather at a traced index from a table of
static shape (rank 2 or 3, the index clamped as JAX clamps it), a ``scan`` of a
fixed length (unrolled, as C runs it), and a value of rank 3 on the way.
A selected ``-0.0`` keeps its sign.
"""

from __future__ import annotations

import math
import shutil
import struct
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import CoverageError
from jaxility.lowering import translate

jax.config.update("jax_enable_x64", True)
_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _bits(x: float) -> bytes:
    return struct.pack("<d", float(x))


def _same(got, want) -> None:
    got = np.asarray(got, dtype=np.float64).ravel()
    want = np.asarray(want, dtype=np.float64).ravel()
    assert got.shape == want.shape, (got.shape, want.shape)
    assert [_bits(g) for g in got] == [_bits(w) for w in want], (got, want)


def _check(fn, in_shapes, samples) -> set[str]:
    # Against JAX run op by op, as C runs it: compiled, XLA fuses some
    # operations (a multiply and an add), a last bit apart.
    cf = translate(fn, in_shapes=in_shapes, lane="step")
    for args in samples:
        got = cf(*[np.asarray(a, dtype=np.float64) for a in args])
        with jax.disable_jit():
            want = fn(*[jnp.asarray(a) for a in args])
        want = want if isinstance(want, tuple) else (want,)
        assert len(got) == len(want)
        for g, w in zip(got, want):
            _same(g, w)
    return cf.primitives_used


RNG = np.random.default_rng(7)


@pytest.mark.unit
def test_an_argmax_picks_the_first_largest_as_jax_does() -> None:
    def first_true(x):
        return jnp.argmax(x > 0.0)

    samples = [
        (v,)
        for v in ([-1.0, 2.0, 3.0, -4.0], [0.0, 0.0, 0.0, 0.0], [5.0, 5.0, -1.0, 9.0])
    ]
    samples += [(RNG.normal(size=4),) for _ in range(50)]
    assert "argmax[step]" in _check(first_true, ((4,),), samples)
    # ties to the first, a NaN as the largest (the first NaN), over floats too
    floats = [
        (v,)
        for v in (
            [1.0, 3.0, 3.0, 2.0],
            [1.0, np.nan, 7.0, np.nan],
            [-np.inf, -np.inf, -5.0, -np.inf],
        )
    ]
    _check(jnp.argmax, ((4,),), floats + [(RNG.normal(size=4),) for _ in range(50)])
    # along an axis of a matrix
    _check(
        lambda m: jnp.argmax(m, axis=1),
        ((3, 4),),
        [(RNG.integers(-2, 3, size=(3, 4)).astype(float),) for _ in range(20)],
    )
    _check(
        lambda m: jnp.argmax(m, axis=0),
        ((3, 4),),
        [(RNG.integers(-2, 3, size=(3, 4)).astype(float),) for _ in range(20)],
    )


@pytest.mark.unit
def test_any_and_all_reduce_as_jax_does() -> None:
    samples = [(RNG.integers(-1, 2, size=(3, 2)).astype(float),) for _ in range(30)]
    used = _check(
        lambda m: (
            jnp.any(m > 0.0),
            jnp.all(m > -1.0),
            jnp.any(m > 0.0, axis=0),
            jnp.all(m < 1.0, axis=1),
        ),
        ((3, 2),),
        samples,
    )
    assert {"reduce_or[step]", "reduce_and[step]"} <= used, sorted(used)


TABLE2 = np.array([[3.5, -1.0, 2.0], [0.25, 7.0, -0.0], [9.0, 4.0, 1.0]])
TABLE3 = np.arange(24, dtype=np.float64).reshape(4, 3, 2) * 0.5 - 3.0


@pytest.mark.unit
def test_a_table_row_is_gathered_at_a_traced_index() -> None:
    indices = [(float(i),) for i in (-2, -1, 0, 1, 2, 3, 7)]

    def choose2(i):
        return jnp.choose(jnp.array([i.astype(jnp.int32)]), TABLE2, mode="clip")

    def choose3(i):
        return jnp.choose(jnp.array([i.astype(jnp.int32)]), TABLE3, mode="clip")

    def take(i):
        return jnp.take(TABLE2, i.astype(jnp.int32), axis=0, mode="clip")

    def index(i):
        return jnp.asarray(TABLE3)[
            i.astype(jnp.int32)
        ]  # an index past either end is clamped

    used = _check(choose2, ((),), indices)
    assert "gather[step]" in used, sorted(used)
    _check(choose3, ((),), indices)
    _check(take, ((),), indices)
    _check(index, ((),), indices)


@pytest.mark.unit
def test_a_traced_vector_is_gathered_at_a_traced_index() -> None:
    def pick(x, i):
        return x[i.astype(jnp.int32)], jnp.take(x, i.astype(jnp.int32) + 1, mode="clip")

    samples = [(RNG.normal(size=5), float(i)) for i in (-3, 0, 2, 4, 9)]
    _check(pick, ((5,), ()), samples)


@pytest.mark.unit
def test_a_scan_of_fixed_length_is_unrolled_as_jax_runs_it() -> None:
    def running(x, a):
        def body(carry, xs):
            total, top = carry
            total = total * a + xs
            top = jnp.where(xs > top, xs, top)
            return (total, top), total - top

        (total, top), ys = jax.lax.scan(
            body, (jnp.zeros(()), jnp.full((), -jnp.inf)), x
        )
        return total, top, ys

    def backwards(x):
        return jax.lax.scan(lambda c, v: (c + v * v, c), jnp.zeros(()), x, reverse=True)

    samples = [(RNG.normal(size=6), float(a)) for a in (0.5, -1.25, 1.0)]
    used = _check(running, ((6,), ()), samples)
    assert "scan[step]" in used, sorted(used)
    _check(backwards, ((6,),), [(RNG.normal(size=6),) for _ in range(5)])


@pytest.mark.unit
def test_a_rank_3_value_on_the_way_lowers() -> None:
    def fn(x, i):
        cube = jnp.broadcast_to(x[:, None, None], (4, 3, 2)) * TABLE3 + 1.0
        sliced = cube[i.astype(jnp.int32)]
        return sliced.sum(), jnp.where(cube > 0.0, cube, 0.0)[1]

    _check(fn, ((4,), ()), [(RNG.normal(size=4), float(i)) for i in (0, 2, 3, 5)])


@pytest.mark.unit
def test_the_ocp_lane_refuses_them_naming_the_step_lane() -> None:
    for fn, shapes in (
        (lambda x: jnp.argmax(x), ((3,),)),
        (lambda x: jax.lax.scan(lambda c, v: (c + v, c), 0.0, x)[0], ((3,),)),
    ):
        with pytest.raises(CoverageError) as excinfo:
            translate(fn, in_shapes=shapes)
        assert any("step" in row.suggestion for row in excinfo.value.unsupported), (
            excinfo.value
        )


SIGNED = [-0.0, 0.0, -1.5, 2.0, np.inf, -np.inf]


def _selects(x, y):
    return (
        jnp.where(x > 0.0, x, -0.0),
        jnp.where(y > 0.0, -0.0, y),
        jax.lax.switch(
            jnp.clip(y, 0, 2).astype(jnp.int32),
            [lambda v: v, lambda v: -v, lambda v: v * 0.5],
            x,
        ),
        jax.lax.cond(x < y, lambda: x, lambda: y),
    )


@pytest.mark.unit
def test_a_zero_the_branch_selects_keeps_its_sign() -> None:
    # A select keeps the selected value bit for bit, a -0.0 with its sign.
    samples = [(x, y) for x in SIGNED for y in SIGNED]
    _check(_selects, ((), ()), samples)
    cf = translate(lambda x: jnp.where(x > 0.0, x, -0.0), in_shapes=((),), lane="step")
    got = float(cf(-1.0)[0])
    assert got == 0.0 and math.copysign(1.0, got) == -1.0


@pytest.mark.unit
@_CC
def test_the_built_c_keeps_a_selected_zero_s_sign(tmp_path: Path) -> None:
    built = build_function(
        _selects,
        in_shapes=((), ()),
        target="host",
        name="selects",
        out_dir=tmp_path,
        build_timestamp_utc=1,
    )
    run = built.load()
    for x in SIGNED:
        for y in SIGNED:
            got = run(np.float64(x), np.float64(y))
            with jax.disable_jit():
                want = _selects(jnp.asarray(x), jnp.asarray(y))
            for g, w in zip(got, want):
                _same(g, w)
