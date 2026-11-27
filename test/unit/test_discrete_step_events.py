# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""``discrete_step`` takes stateless event blocks; errors name the block.

A block with zero-crossing events but no state and no mode (jaxonomy's
``DeadZone``) gives the same outputs at every sample, so a step function of a
law that holds one is exact; a block with a mode (``Relay``) can switch
between samples and is still refused, by its name path. When ``translate``
refuses a diagram's step, each unsupported operation names the block it comes
from, not the jaxonomy library line alone.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.errors import CoverageError
from jaxility.lowering import discrete_step, find_unsupported, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

DT = 1e-3
N = 60


class _Clamp(lib.FeedthroughBlock):
    """A stateless limit that declares a zero crossing, as a hard limit
    feeding an integrator does."""

    def __init__(self, **kwargs):
        super().__init__(lambda u: jnp.clip(2.0 * u, -1.0, 1.0), **kwargs)

    def initialize_static_data(self, context):
        if not self.has_zero_crossing_events:
            self.declare_zero_crossing(self._guard, direction="crosses_zero")
        return super().initialize_static_data(context)

    def _guard(self, _time, _state, u, **_params):
        return 2.0 * u - 1.0


def _law(shaper, name="law"):
    """``shaper -> PID``: a stateless block ahead of a 1 kHz PID."""
    b = jaxonomy.DiagramBuilder()
    s = b.add(shaper)
    pid = b.add(lib.PIDController2DOF(kp=2.0, ki=8.0, kd=0.0, dt=DT, name="pid"))
    zero = b.add(lib.Constant(0.0, name="zero"))
    b.connect(s.output_ports[0], pid.input_ports[0])
    b.connect(zero.output_ports[0], pid.input_ports[1])
    b.export_input(s.input_ports[0])
    b.export_output(pid.output_ports[0])
    return b.build(name=name)


def _nested(law):
    """The law as a submodel of an outer diagram, so its blocks have a path."""
    b = jaxonomy.DiagramBuilder()
    inner = b.add(law)
    b.export_input(inner.input_ports[0])
    b.export_output(inner.output_ports[0])
    return b.build(name="controller")


def _simulated(law_factory) -> np.ndarray:
    """The law's output at each sample under a sine, from a jaxonomy run."""
    b = jaxonomy.DiagramBuilder()
    src = b.add(lib.Sine(amplitude=1.5, frequency=40.0, name="src"))
    law = b.add(law_factory())
    b.connect(src.output_ports[0], law.input_ports[0])
    diagram = b.build()
    res = jaxonomy.simulate(
        diagram,
        diagram.create_context(),
        (0.0, (N - 1) * DT + DT / 4),
        recorded_signals={"u": law.output_ports[0]},
    )
    t, u = np.asarray(res.time), np.asarray(res.outputs["u"])
    return np.asarray(
        [
            u[np.flatnonzero(np.isclose(t, k * DT, rtol=0, atol=1e-12))[-1]]
            for k in range(N)
        ]
    )


def _stepped(call, x0) -> np.ndarray:
    x, us = np.asarray(x0), []
    for k in range(N):
        out = call(x, np.array(1.5 * np.sin(40.0 * k * DT)))
        x, u = np.asarray(out[0]).reshape(x.shape), float(np.asarray(out[1]).ravel()[0])
        us.append(u)
    return np.asarray(us)


def test_stateless_block_with_events_lowers_and_matches_the_simulation() -> None:
    law = _law(_Clamp(name="clamp"))
    with law.input_ports[0].fixed(jnp.zeros(())):
        law.create_context()
    assert any(leaf.zero_crossing_events.num_events for leaf in law.leaf_systems)
    step = discrete_step(law, input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="clamped_pid")
    assert {"max", "min"} <= cf.primitives_used
    np.testing.assert_allclose(
        _stepped(cf, step.initial_state),
        _simulated(lambda: _law(_Clamp(name="clamp"))),
        rtol=0,
        atol=1e-12,
    )


def test_dead_zone_law_steps_like_the_simulation() -> None:
    """``DeadZone`` declares zero crossings: the step is taken and exact."""
    law = _law(lib.DeadZone(half_range=0.4, name="dead_zone"))
    step = discrete_step(law, input_shapes=((),))
    np.testing.assert_allclose(
        _stepped(
            lambda x, e: step.fn(jnp.asarray(x), jnp.asarray(e)), step.initial_state
        ),
        _simulated(lambda: _law(lib.DeadZone(half_range=0.4, name="dead_zone"))),
        rtol=0,
        atol=1e-12,
    )


def test_block_with_a_mode_and_events_is_refused_by_name() -> None:
    relay = lib.Relay(
        on_threshold=0.5,
        off_threshold=-0.5,
        on_value=1.0,
        off_value=-1.0,
        initial_state=-1.0,
        name="relay",
    )
    with pytest.raises(CoverageError, match=r"law\.relay \(a mode\)") as info:
        discrete_step(_nested(_law(relay)), input_shapes=((),))
    assert info.value.op == "jaxonomy[zero-crossing]"


def test_lowering_error_names_the_block_path_in_the_diagram() -> None:
    # A floor has no lowering in any lane (a dead zone's branch lowers in a step).
    step = discrete_step(
        _nested(_law(lib.FeedthroughBlock(jnp.floor, name="quantize"))),
        input_shapes=((),),
    )
    with pytest.raises(CoverageError) as info:
        translate(step.fn, in_shapes=step.in_shapes)
    ops = info.value.unsupported
    assert ops and all(op.block == "law.quantize" for op in ops)
    assert "in block law.quantize" in str(info.value)
    # find_unsupported carries the same names without building
    assert {op.block for op in find_unsupported(step.fn, in_shapes=step.in_shapes)} == {
        "law.quantize"
    }


def test_operations_outside_a_diagram_have_no_block() -> None:
    with pytest.raises(CoverageError) as info:
        translate(lambda x: jnp.where(x > 0, x, 0.0), in_shapes=((),))
    assert all(op.block is None for op in info.value.unsupported)
