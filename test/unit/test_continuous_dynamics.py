# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A jaxonomy plant as the dynamics of an OCP, each refusal naming its block.

``continuous_dynamics`` turns a jaxonomy system with continuous state into
``f(x, u)``, the dynamics an OCP template takes. Where ``translate`` refuses
the plant, each unsupported operation names the block it comes from
(``UnsupportedOp.block``), as ``discrete_step`` does for a step; a plain
function closed over the same diagram names none.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import continuous_dynamics, find_unsupported, translate

jax.config.update("jax_enable_x64", True)

jaxonomy = pytest.importorskip("jaxonomy")
cb = pytest.importorskip("cartpole_blocks")
lib = jaxonomy.library


def _planted(*kinds: str):
    """``extra`` for the cart-pole: blocks on the pole angle, summed."""

    makers = {
        "quantised": lambda name: lib.Quantizer(0.01, name=name),
        "sign": lambda name: lib.FeedthroughBlock(jnp.sign, name=name),
        "table": lambda name: lib.LookupTable1d(
            np.linspace(0.0, 4.0, 5), np.zeros(5), "linear", name=name
        ),
    }

    def extra(builder, theta):
        total = builder.add(lib.Adder(len(kinds), name="planted sum"))
        for i, kind in enumerate(kinds):
            block = builder.add(makers[kind.split(" ")[0]](kind))
            builder.connect(theta, block.input_ports[0])
            builder.connect(block.output_ports[0], total.input_ports[i])
        return total.output_ports[0]

    return extra


@pytest.mark.unit
def test_the_dynamics_are_the_plants_own_derivatives() -> None:
    plant = cb.plant()
    dyn = continuous_dynamics(plant, input_shapes=((),))
    f, x0 = cb.dynamics(plant)
    assert dyn.in_shapes == ((4,), (1,))
    assert np.array_equal(dyn.initial_state, x0)
    assert dyn.state_names == tuple(f"cart and pole state[{i}]" for i in range(4))
    rng = np.random.default_rng(1)
    for _ in range(5):
        x, u = rng.uniform(-3, 3, 4), rng.uniform(-20, 20, 1)
        assert np.array_equal(np.asarray(dyn.fn(x, u)), np.asarray(f(x, u)))
    cf = translate(dyn.fn, in_shapes=dyn.in_shapes)
    np.testing.assert_allclose(cf(x, u)[0], np.asarray(f(x, u)), rtol=1e-15)


@pytest.mark.unit
def test_a_template_plants_refusals_name_their_blocks() -> None:
    plant = cb.plant(extra=_planted("quantised angle", "sign of angle"))
    closure, _ = cb.dynamics(plant)
    unnamed = find_unsupported(closure, in_shapes=((4,), (1,)))
    assert unnamed and all(u.block is None for u in unnamed)

    dyn = continuous_dynamics(plant, input_shapes=((),))
    for family in ("host-darwin", "cortex-m4", "cortex-a76"):
        listed = find_unsupported(dyn.fn, in_shapes=dyn.in_shapes, target_family=family)
        assert [u.op for u in listed] == [u.op for u in unnamed]
        by_block = {
            u.block: {v.op for v in listed if v.block == u.block} for u in listed
        }
        assert by_block == {
            "quantised angle": {"round", "stop_gradient"},
            "sign of angle": {"sign"},
        }
    with pytest.raises(CoverageError) as excinfo:
        translate(dyn.fn, in_shapes=dyn.in_shapes)
    assert "in block quantised angle" in str(excinfo.value)
    assert "in block sign of angle" in str(excinfo.value)


@pytest.mark.unit
def test_two_blocks_of_one_kind_are_both_named() -> None:
    plant = cb.plant(extra=_planted("quantised angle", "quantised again"))
    dyn = continuous_dynamics(plant, input_shapes=((),))
    blocks = {u.block for u in find_unsupported(dyn.fn, in_shapes=dyn.in_shapes)}
    assert blocks == {"quantised angle or quantised again"}


@pytest.mark.unit
def test_a_model_s_own_derivative_names_the_model() -> None:
    from jaxonomy.models import Acrobot

    dyn = continuous_dynamics(Acrobot(name="acrobot"), input_shapes=((1,),))
    listed = find_unsupported(dyn.fn, in_shapes=dyn.in_shapes)
    assert "lu" in {u.op for u in listed}
    assert {u.block for u in listed} == {"acrobot"}
    assert dyn.state_names == tuple(f"acrobot[{i}]" for i in range(4))


@pytest.mark.unit
def test_the_inputs_are_the_ports_one_after_the_other() -> None:
    builder = jaxonomy.DiagramBuilder()
    gain = builder.add(lib.Gain(2.0, name="gain"))
    total = builder.add(lib.Adder(2, name="sum"))
    split = builder.add(lib.Demux(2, name="split"))
    mux = builder.add(lib.Mux(2, name="mux"))
    state = builder.add(lib.Integrator(jnp.zeros(2), name="state"))
    builder.connect(split.output_ports[0], total.input_ports[1])
    builder.connect(gain.output_ports[0], total.input_ports[0])
    builder.connect(total.output_ports[0], mux.input_ports[0])
    builder.connect(split.output_ports[1], mux.input_ports[1])
    builder.connect(mux.output_ports[0], state.input_ports[0])
    builder.export_input(gain.input_ports[0], name="a")
    builder.export_input(split.input_ports[0], name="b")
    plant = builder.build(name="two inputs")
    dyn = continuous_dynamics(plant, input_shapes=((), (2,)))
    assert dyn.in_shapes == ((2,), (3,))
    out = np.asarray(dyn.fn(np.zeros(2), np.array([1.5, 10.0, -4.0])))
    assert out.tolist() == [2.0 * 1.5 + 10.0, -4.0]


def _integrator_plant(*, extra=None, **integrator):
    builder = jaxonomy.DiagramBuilder()
    gain = builder.add(lib.Gain(1.0, name="drive"))
    state = builder.add(lib.Integrator(0.0, name="state", **integrator))
    source = gain
    if extra is not None:
        source = extra(builder, gain)
    builder.connect(source.output_ports[0], state.input_ports[0])
    builder.export_input(gain.input_ports[0])
    return builder.build(name="plant")


def _delayed(builder, gain):
    delay = builder.add(lib.UnitDelay(0.1, 0.0, name="sampled drive"))
    builder.connect(gain.output_ports[0], delay.input_ports[0])
    return delay


def _held(builder, gain):
    """A sample-and-hold, whose held value is no discrete state of its own."""
    hold = builder.add(lib.ZeroOrderHold(dt=0.1, name="held drive"))
    builder.connect(gain.output_ports[0], hold.input_ports[0])
    return hold


def _clocked(builder, gain):
    clock = builder.add(lib.Clock(name="clock"))
    total = builder.add(lib.Adder(2, name="drive plus time"))
    builder.connect(gain.output_ports[0], total.input_ports[0])
    builder.connect(clock.output_ports[0], total.input_ports[1])
    return total


@pytest.mark.unit
@pytest.mark.parametrize(
    "make,shapes,op,named",
    [
        (lambda: object(), (), "jaxonomy-system", None),
        (lambda: _integrator_plant(), ((), ()), "jaxonomy[input-shapes]", None),
        (lambda: lib.Gain(1.0), ((),), "jaxonomy[no-continuous-state]", None),
        (
            lambda: _integrator_plant(extra=_delayed),
            ((),),
            "jaxonomy[discrete-state]",
            "sampled drive",
        ),
        (
            lambda: _integrator_plant(extra=_held),
            ((),),
            "jaxonomy[discrete-state]",
            "held drive",
        ),
        (
            lambda: _integrator_plant(enable_limits=True, upper_limit=1.0),
            ((),),
            "jaxonomy[zero-crossing]",
            "state",
        ),
        (
            lambda: _integrator_plant(extra=_clocked),
            ((),),
            "jaxonomy[time-varying]",
            None,
        ),
    ],
    ids=[
        "not-a-system",
        "shapes",
        "no-state",
        "sampled",
        "sample-and-hold",
        "limits",
        "clock",
    ],
)
def test_what_is_not_a_continuous_plant_is_refused_by_name(make, shapes, op, named):
    with pytest.raises(CoverageError) as excinfo:
        continuous_dynamics(make(), input_shapes=shapes)
    assert excinfo.value.op == op
    assert "jaxonomy plants as OCP dynamics" in excinfo.value.suggestion
    if named is not None:
        assert named in str(excinfo.value)
    if op in ("jaxonomy[discrete-state]", "jaxonomy[zero-crossing]"):
        # each refused block is a row of its own, as translate's are
        rows = excinfo.value.unsupported
        assert [(r.op, r.block) for r in rows] == [(op, named)]


class _Switching(jaxonomy.framework.LeafSystem):
    """dx/dt = -x where x > 0, else u: a refusal that reads the block's state."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.declare_input_port()
        self.declare_continuous_state(default_value=jnp.zeros(1), ode=self._ode)
        self.declare_continuous_state_output()

    def _ode(self, time, state, u, **params):
        x = state.continuous_state
        return jnp.where(x > 0.0, -x, u)


@pytest.mark.unit
def test_a_refusal_that_reads_the_blocks_own_state_names_it() -> None:
    builder = jaxonomy.DiagramBuilder()
    gain = builder.add(lib.Gain(2.0, name="drive"))
    switch = builder.add(_Switching(name="switch"))
    builder.connect(gain.output_ports[0], switch.input_ports[0])
    builder.export_input(gain.input_ports[0])
    for plant in (builder.build(name="plant"), _Switching(name="switch")):
        dyn = continuous_dynamics(plant, input_shapes=((),))
        listed = find_unsupported(dyn.fn, in_shapes=dyn.in_shapes)
        assert {u.op for u in listed} == {"gt", "jnp.where[traced]"}
        assert {u.block for u in listed} == {"switch"}
