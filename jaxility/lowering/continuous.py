# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A jaxonomy continuous-time plant as the dynamics an OCP template takes.

An OCP template (:func:`~jaxility.templates.lqr`, ...) steers the dynamics
``f(x, u) -> dx/dt`` that :func:`~jaxility.lowering.translate` lowers. A
jaxonomy plant is a system with continuous state and input ports, not a
function. :func:`continuous_dynamics` turns one into ``f(x, u)``, built from
jaxonomy's public API only: the state is set with ``with_continuous_state``,
the inputs held by ``InputPort.fixed`` and the derivatives read by
``eval_time_derivatives``, as a jaxonomy simulation evaluates them.

When :func:`~jaxility.lowering.translate` refuses the plant, each
:class:`~jaxility.lowering.UnsupportedOp` names the block it comes from
(``UnsupportedOp.block``), as for :func:`~jaxility.lowering.discrete_step`.
What is refused, and why, is in ``KNOWN_GAPS.md`` ("jaxonomy plants as OCP
dynamics").
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from .discrete import DiscreteStep, _live_invars, _locator, _refuse, _StepFunction

_SECTION = "jaxonomy plants as OCP dynamics"


@dataclass(frozen=True)
class ContinuousDynamics:
    """A continuous-time jaxonomy plant as ``f(x, u) -> dx/dt``.

    ``x`` is the plant's continuous state flattened to one vector (in
    :func:`jax.flatten_util.ravel_pytree` order; :attr:`unravel` maps it
    back) and ``u`` its input ports, each flattened, one after the other in
    port order. Every parameter and any other state is fixed at its value in
    the context the dynamics were built from.
    """

    fn: Callable[[Any, Any], Any]
    """``f(x, u)``; pass it to :func:`jaxility.lowering.translate`."""

    in_shapes: tuple[tuple[int, ...], ...]
    """``((nx,), (nu,))``, ready for ``translate``."""

    initial_state: np.ndarray
    """The flattened continuous state of the context."""

    unravel: Callable[[Any], Any]
    """Maps a flat state vector back to jaxonomy's continuous-state pytree."""

    state_names: tuple[str, ...]
    """Each element of ``x``: the name path of the block it belongs to, with
    ``[i]`` when the block holds more than one."""

    input_shapes: tuple[tuple[int, ...], ...]
    """Each input port's shape, in port order, as ``u`` concatenates them."""

    system: Any = field(default=None, repr=False, compare=False)
    """The jaxonomy system the dynamics were built from."""


def continuous_dynamics(
    system: Any,
    *,
    input_shapes: tuple[tuple[int, ...], ...],
    context: Any = None,
) -> ContinuousDynamics:
    """Turn a jaxonomy plant into the dynamics ``f(x, u)`` of an OCP.

    Args
    ----
    system
        A jaxonomy ``LeafSystem`` or ``Diagram`` with continuous state (a
        model, or a diagram of blocks around an ``Integrator``). Its input
        ports, in order, make up ``u``.
    input_shapes
        The shape of each input port, in port order (jaxonomy ports carry
        no static shape).
    context
        The context whose parameter values the dynamics use and whose
        continuous state is :attr:`ContinuousDynamics.initial_state`;
        defaults to ``system.create_context()``.

    Returns
    -------
    ContinuousDynamics
        ``translate(dyn.fn, in_shapes=dyn.in_shapes)`` lowers it; when it
        refuses, each operation names its block.

    Raises
    ------
    CoverageError
        The system is not a jaxonomy system; ``input_shapes`` does not match
        its input ports; it has no continuous state; a block holds discrete
        state, or has zero-crossing events and state or a mode (each named);
        or its derivatives read the time.
    """
    for attr in ("create_context", "eval_time_derivatives", "input_ports"):
        if not hasattr(type(system), attr):
            raise _refuse(
                f"{type(system).__name__} is not a jaxonomy system",
                "jaxonomy-system",
                "pass a jaxonomy LeafSystem or Diagram.",
                _SECTION,
            )
    name = getattr(system, "name", type(system).__name__)
    n_inputs = len(system.input_ports)
    if len(input_shapes) != n_inputs:
        raise _refuse(
            f"{name!r} has {n_inputs} input ports, got {len(input_shapes)} "
            "input shapes",
            "jaxonomy[input-shapes]",
            "give one shape per input port, in port order.",
            _SECTION,
        )
    shapes = tuple(tuple(int(n) for n in s) for s in input_shapes)
    if context is None:
        with ExitStack() as stack:
            for port, shape in zip(system.input_ports, shapes):
                stack.enter_context(port.fixed(jnp.zeros(shape)))
            context = system.create_context()
    ctx = context

    raveled, unravel = ravel_pytree(ctx.continuous_state)
    if not raveled.size:
        raise _refuse(
            f"{name!r} has no continuous state; an OCP steers continuous dynamics",
            "jaxonomy[no-continuous-state]",
            "a discrete-time system is a step function: "
            "jaxility.lowering.discrete_step(system, input_shapes=...).",
            _SECTION,
        )
    leaves = list(getattr(system, "leaf_systems", None) or [system])
    # A sampled block holds its value between samples whether or not it has
    # discrete state of its own (jaxonomy's ZeroOrderHold holds it in its
    # periodic update): f(x, u) would hold it fixed, or not hold it at all.
    discrete = [
        leaf.name_path_str
        for leaf in leaves
        if ravel_pytree(ctx[leaf.system_id].discrete_state)[0].size
        or leaf.periodic_events.num_events
    ]
    if discrete:
        raise _refuse(
            f"{name!r} has blocks with discrete state or sampled updates, which "
            f"f(x, u) would hold fixed: {', '.join(discrete)}",
            "jaxonomy[discrete-state]",
            "take the sampled blocks out of the plant (a controller's blocks "
            "are what the template replaces), or model them in continuous "
            "time.",
            _SECTION,
            tuple(discrete),
        )
    switching = [
        leaf.name_path_str
        for leaf in leaves
        if leaf.zero_crossing_events.num_events
        and (
            ravel_pytree(ctx[leaf.system_id].continuous_state)[0].size
            or ctx[leaf.system_id].has_mode
        )
    ]
    if switching:
        raise _refuse(
            f"{name!r} has zero-crossing events on blocks with state or a "
            f"mode, which can reset or switch it: {', '.join(switching)}",
            "jaxonomy[zero-crossing]",
            "remove the reset, the limits or the mode from the plant, or "
            "smooth them with a named sharpness factor.",
            _SECTION,
            tuple(switching),
        )

    sizes = [int(np.prod(s, dtype=np.int64)) for s in shapes]
    nu = sum(sizes)

    def inputs_of(u: Any) -> list[Any]:
        values, start = [], 0
        for shape, size in zip(shapes, sizes):
            values.append(u[start : start + size].reshape(shape))
            start += size
        return values

    def f_at(time: Any, x: Any, u: Any) -> Any:
        c = ctx.with_time(time).with_continuous_state(unravel(x))
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs_of(u)):
                stack.enter_context(port.fixed(value))
            return ravel_pytree(system.eval_time_derivatives(c))[0]

    x0 = np.asarray(raveled, dtype=np.float64)
    closed = jax.make_jaxpr(f_at)(jnp.asarray(0.0), jnp.zeros(x0.shape), jnp.zeros(nu))
    if _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))[0]:
        raise _refuse(
            f"{name!r} reads the time in its derivatives",
            "jaxonomy[time-varying]",
            "an OCP's dynamics have no clock; feed the time in as an input "
            "port, or take the time-varying source out of the plant.",
            _SECTION,
        )
    time0 = ctx.time

    def fn(x: Any, u: Any) -> Any:
        return f_at(time0, x, u)

    def leaf_state(leaf: Any) -> Any:
        return (ctx if leaf is system else ctx[leaf.system_id]).continuous_state

    def state_shapes(leaf: Any) -> tuple[tuple[int, ...], ...]:
        size = int(ravel_pytree(leaf_state(leaf))[0].size)
        return ((size,),) if size else ()

    def own(leaf: Any) -> Callable[..., Any]:
        """The leaf's outputs and derivatives, its inputs and state traced."""
        n_in = len(leaf.input_ports)
        _, unravel_leaf = ravel_pytree(leaf_state(leaf))

        def computed(*args: Any) -> tuple[Any, ...]:
            c = ctx
            if args[n_in:]:
                state = unravel_leaf(args[n_in])
                c = (
                    ctx.with_continuous_state(state)
                    if leaf is system
                    else ctx.with_subcontext(
                        leaf.system_id,
                        ctx[leaf.system_id].with_continuous_state(state),
                    )
                )
            with ExitStack() as stack:
                for port, value in zip(leaf.input_ports, args[:n_in]):
                    stack.enter_context(port.fixed(value))
                outputs = [port.eval(c) for port in leaf.output_ports]
                if args[n_in:]:
                    outputs.append(leaf.eval_time_derivatives(c))
            return tuple(outputs)

        return computed

    by_id = {leaf.system_id: leaf for leaf in leaves}
    subcontexts = getattr(ctx, "continuous_subcontexts", None) or [ctx]
    names: list[str] = []
    for sub in subcontexts:
        leaf = by_id.get(sub.system_id, system)
        size = int(ravel_pytree(sub.continuous_state)[0].size)
        label = getattr(leaf, "name_path_str", None) or name
        names += [label] if size == 1 else [f"{label}[{i}]" for i in range(size)]

    return ContinuousDynamics(
        fn=_StepFunction(fn, _locator(system, leaves, ctx, shapes, own, state_shapes)),
        in_shapes=(tuple(x0.shape), (nu,)),
        initial_state=x0,
        unravel=unravel,
        state_names=tuple(names),
        input_shapes=shapes,
        system=system,
    )


INTEGRATION_METHODS = ("euler", "rk4")
"""The fixed-step methods :func:`integrated_step` integrates with."""


@dataclass(frozen=True)
class IntegratedStep(DiscreteStep):
    """A continuous-time plant integrated at a fixed step, as a step function.

    A :class:`~jaxility.lowering.DiscreteStep` whose ``state`` is the plant's
    continuous state (:attr:`unravel` maps it to jaxonomy's continuous-state
    pytree) and whose :attr:`period` is the integration step. Each call
    takes one step of :attr:`method` with the inputs held over it, and its
    outputs are the plant's at the state it starts from.
    """

    method: str = "rk4"
    """``"rk4"`` (classic four-stage Runge-Kutta) or ``"euler"`` (explicit)."""

    state_names: tuple[str, ...] = ()
    """Each element of the state, as :attr:`ContinuousDynamics.state_names`."""

    context: Any = field(default=None, repr=False, compare=False)
    """The context the plant's parameters and initial state come from."""


def integrated_step(
    system: Any,
    *,
    input_shapes: tuple[tuple[int, ...], ...],
    step_s: float,
    method: str = "rk4",
    context: Any = None,
) -> IntegratedStep:
    """Turn a jaxonomy plant into a step function at a fixed integration step.

    ``fn(state, *inputs)`` returns ``(next_state, *outputs)``::

        y[n]   = g(x[n], u[n])              # the plant's output ports
        x[n+1] = x[n] + step_s * Phi(x[n], u[n])   # one step of ``method``

    with ``f(x, u)`` from :func:`continuous_dynamics` and the inputs held over
    the step, so it is refused, naming the blocks, wherever that is: discrete
    state, a reset or a mode, a clock. The integration is fixed and stated
    (:attr:`IntegratedStep.method`, :attr:`IntegratedStep.period`); how far
    it is from the engine's own run is the caller's to measure
    (:func:`jaxility.fmu.export_fmu` does, and refuses a step that does not
    hold).

    Args
    ----
    system
        A jaxonomy plant, as for :func:`continuous_dynamics`. Its output
        ports are the step's outputs.
    input_shapes
        The shape of each input port, in port order.
    step_s
        The integration step in seconds, positive.
    method
        One of :data:`INTEGRATION_METHODS`.
    context
        As for :func:`continuous_dynamics`.

    Raises
    ------
    CoverageError
        As :func:`continuous_dynamics`, and when an output reads the time.
    ValueError
        ``step_s`` is not positive or ``method`` is not one of
        :data:`INTEGRATION_METHODS`.
    """
    if method not in INTEGRATION_METHODS:
        raise ValueError(
            f"method must be one of {INTEGRATION_METHODS}; got {method!r}."
        )
    h = float(step_s)
    if not (np.isfinite(h) and h > 0.0):
        raise ValueError(
            f"step_s must be a positive number of seconds; got {step_s!r}."
        )
    shapes = tuple(tuple(int(n) for n in s) for s in input_shapes)
    if context is None and len(shapes) == len(getattr(system, "input_ports", ())):
        with ExitStack() as stack:
            for port, shape in zip(system.input_ports, shapes):
                stack.enter_context(port.fixed(jnp.zeros(shape)))
            context = system.create_context()
    dyn = continuous_dynamics(system, input_shapes=shapes, context=context)
    ctx = context
    f = dyn.fn
    name = getattr(system, "name", type(system).__name__)

    def flat(inputs: tuple[Any, ...]) -> Any:
        parts = [jnp.ravel(jnp.asarray(v, dtype=jnp.float64)) for v in inputs]
        return jnp.concatenate(parts) if parts else jnp.zeros(0)

    def outputs_at(time: Any, x: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        c = ctx.with_time(time).with_continuous_state(dyn.unravel(x))
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            values = tuple(port.eval(c) for port in system.output_ports)
        return values

    x0 = dyn.initial_state
    zeros = tuple(jnp.zeros(s) for s in shapes)
    closed = jax.make_jaxpr(outputs_at)(jnp.asarray(0.0), jnp.zeros(x0.shape), zeros)
    if _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))[0]:
        raise _refuse(
            f"{name!r} reads the time in its outputs",
            "jaxonomy[time-varying]",
            "a step function has no clock; feed the time in as an input port.",
            _SECTION,
        )
    time0 = ctx.time

    def advance(x: Any, u: Any) -> Any:
        if method == "euler":
            return x + h * f(x, u)
        k1 = f(x, u)
        k2 = f(x + (0.5 * h) * k1, u)
        k3 = f(x + (0.5 * h) * k2, u)
        k4 = f(x + h * k3, u)
        return x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def fn(state: Any, *inputs: Any) -> tuple[Any, ...]:
        return (advance(state, flat(inputs)), *outputs_at(time0, state, inputs))

    return IntegratedStep(
        fn=_StepFunction(fn, cast(_StepFunction, f).locate_unsupported),
        in_shapes=(tuple(x0.shape), *shapes),
        initial_state=x0,
        unravel=dyn.unravel,
        period=h,
        param_names=(),
        param_values=(),
        system=system,
        method=method,
        state_names=dyn.state_names,
        context=ctx,
    )
