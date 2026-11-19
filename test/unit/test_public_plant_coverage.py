# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The coverage report over jaxonomy's public plants a template could take.

Each public model with continuous state and an input, through
``continuous_dynamics``: the ones that lower do so for every target family
and match JAX; the ones that do not name what they still refuse, by block,
as ``KNOWN_GAPS.md`` ("Plants in jaxonomy's public models") lists them; and
the workarounds it gives lower.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import continuous_dynamics, find_unsupported, translate
from jaxility.lowering.coverage import _real_families

jax.config.update("jax_enable_x64", True)

jaxonomy = pytest.importorskip("jaxonomy")
models = pytest.importorskip("jaxonomy.models")


def _quadcopter():
    from jaxonomy.models.quadcopter.quadcopter import Quadcopter

    return Quadcopter(name="quadcopter")


LOWERS = {
    "cartpole": (lambda: models.CartPole(name="cartpole"), (1,)),
    "pendulum": (lambda: models.Pendulum(input_port=True, name="pendulum"), (1,)),
    "planar quadrotor": (lambda: models.PlanarQuadrotor(name="planar quadrotor"), (2,)),
    "van der pol": (lambda: models.VanDerPol(input_port=True, name="van der pol"), ()),
    "quadcopter": (_quadcopter, (4,)),
}

_SOLVE = {"lu", "custom_linear_solve", "stop_gradient"}
_INTERP = {"lax.scan", "lt_to", "lt", "gt", "jnp.where[traced]"}
REFUSED = {
    "acrobot": (lambda: models.Acrobot(name="acrobot"), (1,), _SOLVE),
    "qube servo": (
        lambda: jaxonomy.library.QubeServoModel(name="qube servo"),
        (),
        _SOLVE,
    ),
    "battery": (lambda: models.Battery(name="battery"), (), _INTERP),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(LOWERS))
def test_these_public_plants_lower_and_match_jax(name) -> None:
    make, shape = LOWERS[name]
    dyn = continuous_dynamics(make(), input_shapes=(shape,))
    for family in [*_real_families(), "mock-cortex-a"]:
        assert (
            find_unsupported(dyn.fn, in_shapes=dyn.in_shapes, target_family=family)
            == ()
        )
    cf = translate(dyn.fn, in_shapes=dyn.in_shapes)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.uniform(-2.0, 2.0, dyn.in_shapes[0])
        u = rng.uniform(-5.0, 5.0, dyn.in_shapes[1])
        np.testing.assert_allclose(
            cf(x, u)[0], np.asarray(dyn.fn(x, u)), rtol=1e-14, atol=1e-15
        )


@pytest.mark.unit
@pytest.mark.parametrize("name", list(REFUSED))
def test_these_public_plants_name_what_they_still_refuse_by_block(name) -> None:
    make, shape, ops = REFUSED[name]
    dyn = continuous_dynamics(make(), input_shapes=(shape,))
    listed = find_unsupported(
        dyn.fn, in_shapes=dyn.in_shapes, target_family="cortex-a76"
    )
    assert {u.op for u in listed} == ops
    assert {u.block for u in listed} == {name}
    assert all(u.row for u in listed)


@pytest.mark.unit
def test_the_compact_ev_is_not_a_continuous_plant() -> None:
    with pytest.raises(CoverageError) as excinfo:
        continuous_dynamics(models.CompactEV(name="ev"), input_shapes=((),))
    assert excinfo.value.op == "jaxonomy[discrete-state]"
    assert "ev" in str(excinfo.value)


@pytest.mark.unit
def test_a_small_inverse_in_closed_form_lowers() -> None:
    def solve2(m, v):  # the acrobot's mass matrix is 2 x 2
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        return jnp.array([[d, -b], [-c, a]]) @ v / (a * d - b * c)

    assert find_unsupported(solve2, in_shapes=((2, 2), (2,))) == ()
    cf = translate(solve2, in_shapes=((2, 2), (2,)))
    m, v = np.array([[2.0, 0.3], [0.3, 1.0]]), np.array([1.0, -2.0])
    np.testing.assert_allclose(cf(m, v)[0], np.linalg.solve(m, v), rtol=1e-15)


@pytest.mark.unit
def test_a_table_as_clipped_ramps_lowers_and_matches_interp() -> None:
    xp = np.linspace(0.0, 1.0, 11)
    fp = 5.0 + np.sin(3.0 * xp)
    slopes, widths = np.diff(fp) / np.diff(xp), np.diff(xp)

    def table(x):
        return fp[0] + jnp.sum(slopes * jnp.clip(x - xp[:-1], 0.0, widths))

    assert find_unsupported(table, in_shapes=((),)) == ()
    cf = translate(table, in_shapes=((),))
    for x in np.linspace(-0.2, 1.2, 141):
        want = float(jnp.interp(x, xp, fp))
        assert abs(float(cf(np.array(x))[0]) - want) <= 1e-14
