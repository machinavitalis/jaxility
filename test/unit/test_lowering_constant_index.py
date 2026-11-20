# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""An index known at trace time lowers; a comparison of a traced value does not.

An index held as a JAX array is traced as a comparison (``lt``, the
negative-index check), a ``select_n`` on it and a ``dynamic_slice``. Every
operand is a constant, so the lowering folds the comparison and the select and
slices at the index. jaxonomy's ``Demultiplexer`` indexes by a Python int, a
static slice: a cartpole LQR whose one-element force goes through one lowers,
builds and matches the model it came from. A comparison of a traced value, and
a ``jnp.where`` on it, are still named.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.lowering import discrete_step, find_unsupported, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402
from jaxonomy.models import CartPole  # noqa: E402
from jaxonomy.simulation import ResultsMode, ResultsOptions  # noqa: E402

jax.config.update("jax_enable_x64", True)

_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

DT = 0.01
UPRIGHT = np.array([0.0, np.pi, 0.0, 0.0])
FORCE_LIMIT = 2.5  # reached from the offset the parity run starts at
PARITY_TOL_N = 1e-9


def _plant(x0: np.ndarray):
    return CartPole(x0=jnp.asarray(x0), m_c=1.0, m_p=0.1, L=0.5, full_state_output=True)


def _controller(a: np.ndarray, b: np.ndarray):
    """The LQR's ``(1,)`` force taken to a scalar by a ``Demultiplexer``."""
    builder = jaxonomy.DiagramBuilder()
    upright = builder.add(lib.Constant(jnp.asarray(UPRIGHT), name="upright"))
    error = builder.add(lib.Adder(2, operators="+-", name="error"))
    lqr = builder.add(
        lib.DiscreteTimeLinearQuadraticRegulator(
            a, b, np.diag([10.0, 10.0, 1.0, 1.0]), np.array([[0.1]]), DT, name="lqr"
        )
    )
    force = builder.add(lib.Demultiplexer(1, name="force"))
    limit = builder.add(
        lib.Saturate(upper_limit=FORCE_LIMIT, lower_limit=-FORCE_LIMIT, name="limit")
    )
    builder.connect(upright.output_ports[0], error.input_ports[1])
    builder.connect(error.output_ports[0], lqr.input_ports[0])
    builder.connect(lqr.output_ports[0], force.input_ports[0])
    builder.connect(force.output_ports[0], limit.input_ports[0])
    builder.export_input(error.input_ports[0])
    builder.export_output(limit.output_ports[0])
    return builder.build(name="controller")


def _zoh() -> tuple[np.ndarray, np.ndarray]:
    plant = _plant(UPRIGHT)
    with plant.input_ports[0].fixed(jnp.zeros(1)):
        lin = jaxonomy.linearize(plant, plant.create_context())
    zoh = jaxonomy.discretize(lin, DT)
    return np.asarray(zoh.A), np.asarray(zoh.B)


@_CC
def test_demultiplexer_controller_lowers_builds_and_matches_its_model(
    tmp_path: Path,
) -> None:
    a, b = _zoh()
    step = discrete_step(_controller(a, b), input_shapes=((4,),))
    for family in ("host-darwin", "cortex-m4"):
        listed = find_unsupported(
            step.fn, in_shapes=step.in_shapes, target_family=family
        )
        assert listed == ()
    built = build_function(step, target="host", out_dir=tmp_path, name="cartpole_ctl")
    host = built.load()

    builder = jaxonomy.DiagramBuilder()
    plant = builder.add(_plant(UPRIGHT + np.array([0.3, 0.1, 0.0, 0.0])))
    ctl = builder.add(_controller(a, b))
    to_plant = builder.add(lib.Multiplexer(1, name="to_plant"))  # (1,) for CartPole
    builder.connect(plant.output_ports[0], ctl.input_ports[0])
    builder.connect(ctl.output_ports[0], to_plant.input_ports[0])
    builder.connect(to_plant.output_ports[0], plant.input_ports[0])
    loop = builder.build(name="loop")
    res = jaxonomy.simulate(
        loop,
        loop.create_context(),
        (0.0, 3.0),
        recorded_signals={"x": plant.output_ports[0], "u": ctl.output_ports[0]},
        results_options=ResultsOptions(
            mode=ResultsMode.fixed_interval, fixed_results_interval=DT
        ),
    )
    x, u = np.asarray(res.outputs["x"]), np.asarray(res.outputs["u"])
    assert np.max(np.abs(u)) == pytest.approx(FORCE_LIMIT)  # the limit is reached
    code = np.array([float(host(step.initial_state, xk)[1]) for xk in x])
    assert np.max(np.abs(code - u.reshape(-1))) <= PARITY_TOL_N


def test_each_element_a_demultiplexer_takes_lowers_to_its_slice() -> None:
    builder = jaxonomy.DiagramBuilder()
    gain = builder.add(lib.Gain(2.0, name="gain"))
    split = builder.add(lib.Demultiplexer(3, name="split"))
    builder.connect(gain.output_ports[0], split.input_ports[0])
    builder.export_input(gain.input_ports[0])
    for port in split.output_ports:
        builder.export_output(port)
    step = discrete_step(builder.build(name="c"), input_shapes=((3,),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="split3")
    v = np.array([1.5, -2.0, 7.25])
    _, *outs = cf(step.initial_state, v)
    assert [float(o) for o in outs] == [3.0, -4.0, 14.5]


def test_an_index_held_as_an_array_lowers_negative_or_not() -> None:
    def take(x):
        return x[jnp.asarray(1)] + 10.0 * x[jnp.asarray(-1)]

    assert find_unsupported(take, in_shapes=((3,),)) == ()
    cf = translate(take, in_shapes=((3,),))
    # traced as a comparison, a select on it and a slice, each folded
    assert {"lt", "select_n", "dynamic_slice"} <= cf.primitives_used
    v = np.array([1.0, 2.0, 3.0])
    assert float(cf(v)[0]) == float(take(jnp.asarray(v))) == 32.0


def test_constant_comparisons_fold_like_jax() -> None:
    k = jnp.asarray([0.5, np.nan, -1.0])

    def law(x):
        return (
            jnp.where(k > 0.0, x, -x)
            + jnp.where(k == k, 1.0, 0.0)
            + jnp.where(k <= -1.0, 2.0 * x, 0.0)
        )

    cf = translate(law, in_shapes=((3,),))
    v = np.array([1.0, 2.0, 3.0])
    np.testing.assert_array_equal(np.asarray(cf(v)[0]).reshape(-1), law(v))


def test_a_comparison_of_a_traced_value_is_still_named() -> None:
    def law(x):
        return jnp.where(x[jnp.asarray(0)] > 0.0, x, 0.0 * x)

    ops = [(u.primitive, u.op) for u in find_unsupported(law, in_shapes=((2,),))]
    assert ops == [("gt", "gt"), ("select_n", "jnp.where[traced]")]
