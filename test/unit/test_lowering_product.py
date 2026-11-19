# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A product over a static number of terms lowers.

``jnp.prod`` (and jaxonomy's ``Product`` block, which multiplies its inputs
as a product over them stacked) traces to ``reduce_prod``. Over a static
number of terms it is a chain of multiplications, in XLA's order, so a plant
drawn with ``Product`` blocks takes an OCP template. A product over a number
of terms known only at run time stays refused.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.lowering import COVERAGE_TABLE, find_unsupported, translate
from jaxility.lowering.coverage import _real_families

jax.config.update("jax_enable_x64", True)

EPS = np.finfo(np.float64).eps


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


def _terms(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Signed values over six decades, so a reordering would show."""
    return rng.choice([-1.0, 1.0], shape) * 10.0 ** rng.uniform(-3, 3, shape)


@pytest.mark.unit
@pytest.mark.parametrize(
    "shape,axis",
    [
        *(((n,), None) for n in (1, 2, 3, 7, 32)),
        ((32, 3), 0),
        ((3, 32), 1),
        ((5, 1), 0),
    ],
)
def test_reduce_prod_over_one_axis_is_bit_exact_with_jax_to_32_terms(
    shape, axis
) -> None:
    def prod(x):
        return jnp.prod(x, axis=axis)

    cf = translate(prod, in_shapes=(shape,), target_family="host-darwin")
    assert "reduce_prod" in cf.primitives_used
    rng = np.random.default_rng(len(shape) * 100 + shape[0])
    for _ in range(20):
        x = _terms(rng, shape)
        want = np.asarray(prod(jnp.asarray(x)))
        got = cf(x)[0]
        assert got.shape == want.shape
        assert np.array_equal(got, want), (got, want)


@pytest.mark.unit
@pytest.mark.parametrize("shape", [(33,), (64,), (100,), (4, 8), (6, 5)])
def test_reduce_prod_over_more_terms_or_both_axes_is_within_rounding(shape) -> None:
    n = int(np.prod(shape))
    cf = translate(jnp.prod, in_shapes=(shape,))
    rng = np.random.default_rng(n)
    for _ in range(20):
        x = rng.uniform(0.5, 2.0, shape) * rng.choice([-1.0, 1.0], shape)
        want = float(jnp.prod(jnp.asarray(x)))
        # Each multiplication rounds once, in either association.
        assert abs(float(cf(x)[0]) - want) <= 2 * (n - 1) * EPS * abs(want)


@pytest.mark.unit
def test_an_empty_product_is_one() -> None:
    cf = translate(lambda x, y: jnp.prod(x) * y, in_shapes=((0,), ()))
    assert float(cf(np.zeros(0), np.array(3.0))[0]) == 3.0


@pytest.mark.unit
def test_a_product_block_lowers_and_matches_jaxonomy() -> None:
    jaxonomy = pytest.importorskip("jaxonomy")
    from jaxility.lowering import discrete_step

    step = discrete_step(
        jaxonomy.library.Product(3, name="p"), input_shapes=((2,), (2,), (2,))
    )
    assert find_unsupported(step.fn, in_shapes=step.in_shapes) == ()
    cf = translate(step.fn, in_shapes=step.in_shapes)
    a, b, c = np.array([1.5, -2.0]), np.array([0.25, 3.0]), np.array([-4.0, 0.5])
    want = np.asarray(step.fn(jnp.zeros(0), a, b, c)[1])
    assert np.array_equal(cf(np.zeros(0), a, b, c)[1], want)


@pytest.mark.unit
@pytest.mark.parametrize(
    "law,row,hint",
    [
        (  # a loop to a count known at run time
            lambda x, n: lax.fori_loop(
                0, n.astype(jnp.int32), lambda i, acc: acc * x[i], 1.0
            ),
            "lax.while_loop",
            "bound the loop statically",
        ),
        (  # the terms picked at run time
            lambda x, n: jnp.prod(x, where=jnp.arange(4) < n),
            "jnp.where[traced]",
            "smoothing approximation",
        ),
    ],
    ids=["traced-count", "traced-mask"],
)
def test_a_product_over_a_traced_number_of_terms_stays_refused(law, row, hint) -> None:
    listed = find_unsupported(law, in_shapes=((4,), ()), target_family="cortex-m4")
    refused = [u for u in listed if u.row == row]
    assert refused, listed
    assert hint in refused[0].suggestion


@pytest.mark.unit
def test_reduce_prod_has_a_row_for_every_target_family() -> None:
    for family in _real_families():
        for dtype, grade in (("float64", "ulp-bounded"), ("float32", "approximate")):
            row = COVERAGE_TABLE[("reduce_prod", dtype, family)]
            assert row.supported and row.grade == grade, (family, dtype)
            assert any("32 terms" in issue for issue in row.known_issues)
    for family in ("mock-cortex-a", "mock-cortex-m"):
        assert COVERAGE_TABLE[("jnp.prod", "float32", family)].supported


# ---------------------------------------------------------------------------
# A cart-pole drawn with Product blocks takes the LQR template.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cartpole():
    return pytest.importorskip("cartpole_blocks")


@pytest.mark.unit
def test_the_cartpole_drawn_with_products_is_jaxonomys_cartpole(cartpole) -> None:
    from jaxonomy.models import CartPole

    f, _ = cartpole.dynamics(cartpole.plant())
    model = CartPole(m_c=cartpole.M_C, m_p=cartpole.M_P, L=cartpole.L, g=cartpole.G)
    rng = np.random.default_rng(3)
    for _ in range(10):
        x, u = rng.uniform(-3.0, 3.0, 4), rng.uniform(-20.0, 20.0, 1)
        with model.input_ports[0].fixed(jnp.asarray(u)):
            ctx = model.create_context().with_continuous_state(jnp.asarray(x))
            want = np.asarray(model.eval_time_derivatives(ctx))
        np.testing.assert_allclose(np.asarray(f(x, u)), want, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_the_cartpole_drawn_with_products_lowers_for_every_target_family(
    cartpole,
) -> None:
    f, _ = cartpole.dynamics(cartpole.plant())
    for family in [*_real_families(), "mock-cortex-a"]:
        assert find_unsupported(f, in_shapes=((4,), (1,)), target_family=family) == ()
    cf = translate(f, in_shapes=((4,), (1,)), target_family="host-darwin")
    assert "reduce_prod" in cf.primitives_used
    rng = np.random.default_rng(5)
    for _ in range(20):
        x, u = rng.uniform(-3.0, 3.0, 4), rng.uniform(-20.0, 20.0, 1)
        np.testing.assert_allclose(
            cf(x, u)[0], np.asarray(f(jnp.asarray(x), jnp.asarray(u))), rtol=1e-15
        )


@pytest.mark.unit
@pytest.mark.skipif(not _tera_available(), reason="t_renderer required for host build")
def test_the_cartpole_drawn_with_products_takes_the_lqr_template(
    cartpole, tmp_path: Path
) -> None:
    from jaxility import build_for_target
    from jaxility.targets import current_host_target
    from jaxility.templates import lqr
    from jaxility.testing import index_quantities, validate_translation

    f, _ = cartpole.dynamics(cartpole.plant())
    cf = translate(f, in_shapes=((4,), (1,)), name="cartpole_products")
    n_steps, horizon_s = 20, 1.0
    spec = lqr(
        cf,
        Q=(10.0, 10.0, 1.0, 1.0),
        R=(0.1,),
        initial_state=tuple(cartpole.UPRIGHT + np.array([0.0, -0.1, 0.0, 0.0])),
        state_reference=tuple(cartpole.UPRIGHT),
        input_bounds=((-20.0,), (20.0,)),
        name="cartpole_products",
        horizon_steps=n_steps,
        time_horizon_s=horizon_s,
        # Solved to convergence: one real-time iteration from a cold start is
        # linearised about the zero guess (the pole hanging), and its states
        # are not yet the controls' trajectory.
        nlp_solver_type="SQP",
    )
    bundle = build_for_target(
        dynamics=cf,
        spec=spec,
        target=current_host_target(),
        source_attestation_handle=bytes.fromhex("5d" * 32),
        work_dir=tmp_path / "build",
        build_timestamp_utc=0,
    )
    report = validate_translation(
        bundle,
        f,
        cf,
        source_model="blake3:" + "5d" * 32,
        n_steps=n_steps,
        dt_s=horizon_s / n_steps,
        quantities=index_quantities(position=(0, 1), velocity=(2, 3)),
    )
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    for stage in report.stages:
        for qd in stage.equivalence.per_quantity:
            assert qd.max_abs_error <= qd.tolerance.abs_tol, (stage.stage, qd)
