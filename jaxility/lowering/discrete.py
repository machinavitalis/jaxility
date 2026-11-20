# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A jaxonomy discrete-time system as a pure step function.

:func:`translate` takes a pure JAX function. A jaxonomy discrete block (a
PID, a discrete LQR, a unit delay) or a diagram of them is a system with
state, ports and periodic events, not a function. :func:`discrete_step`
turns one into ``step(state, *inputs, *params) -> (next_state, *outputs)``,
so the generated C is the model's own update and output, not a copy of
them written by hand.

The step is built from jaxonomy's public API only: the system's
``periodic_events`` are applied by ``handle_discrete_update`` to a context
built with ``create_context`` / ``with_discrete_state`` /
``with_parameter``, with the inputs held by ``InputPort.fixed`` and the
outputs read by ``OutputPort.eval``. That is the update a jaxonomy
simulation applies at each sample time ``t[n]``::

    x[n+1] = f(t[n], x[n], u[n])
    y[n]   = g(t[n], x[n], u[n])     # the sample held until t[n+1]

What is refused, and why, is in ``KNOWN_GAPS.md`` ("jaxonomy systems as
step functions"): continuous state, zero-crossing events on a block with
state or a mode, more than one rate, and an update or output that reads the
time. A block with zero-crossing events and neither state nor a mode
(jaxonomy's ``DeadZone``) gives the same outputs at every sample, so it is
taken. When :func:`~jaxility.lowering.translate` refuses the step, each
:class:`~jaxility.lowering.UnsupportedOp` names the block it comes from
(``UnsupportedOp.block``, the block's name path in the diagram).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Var
from jax.flatten_util import ravel_pytree

from ..errors import CoverageError


@dataclass(frozen=True)
class DiscreteStep:
    """A discrete-time jaxonomy system as a pure step function.

    ``fn(state, *inputs, *params)`` returns ``(next_state, *outputs)``:
    ``state`` is the system's discrete state flattened to one vector (in
    :func:`jax.flatten_util.ravel_pytree` order; :attr:`unravel` maps it
    back), ``inputs`` are the system's input ports in order, ``params`` the
    parameters named in :attr:`param_names`, and ``outputs`` the output
    ports in order, as held from this sample to the next.
    """

    fn: Callable[..., tuple[Any, ...]]
    """The step function; pass it to :func:`jaxility.lowering.translate`."""

    in_shapes: tuple[tuple[int, ...], ...]
    """``(state, *inputs, *params)`` shapes, ready for ``translate``."""

    initial_state: np.ndarray
    """The flattened discrete state of the context the step was built from."""

    unravel: Callable[[Any], Any]
    """Maps a flat state vector back to jaxonomy's discrete-state pytree."""

    period: float | None
    """The one sample period of the system's periodic events; ``None`` when
    it has none (a stateless, purely combinational system)."""

    param_names: tuple[str, ...]
    """Parameters taken as step arguments; every other parameter is fixed at
    its value in the context."""

    param_values: tuple[np.ndarray, ...]
    """The context's values of :attr:`param_names`, in order."""

    system: Any = field(default=None, repr=False, compare=False)
    """The jaxonomy system the step was built from."""

    def block_operations(self) -> dict[str, dict[str, int]]:
        """Each block's own operations, by its name path in the diagram.

        For every leaf block of :attr:`system`: the JAX primitives its outputs
        and periodic updates compute (inputs held, nothing upstream), with how
        many times each occurs, walking into ``jit`` bodies and ``cond``
        branches. This is the trace from the generated function back to the
        model's blocks; a block that computes nothing (a constant) maps to an
        empty dict.
        """
        trace = getattr(self.fn, "block_operations", None)
        return trace() if callable(trace) else {}


def _primitives(jaxpr: Jaxpr, counts: Counter[str]) -> None:
    for eqn in jaxpr.eqns:
        counts[eqn.primitive.name] += 1
        for value in eqn.params.values():
            for sub in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(sub, ClosedJaxpr):
                    _primitives(sub.jaxpr, counts)
                elif isinstance(sub, Jaxpr):
                    _primitives(sub, counts)


class _StepFunction:
    """The step, plus a way for the translator to name the block an
    unsupported operation comes from (jaxonomy records the library's source
    line, not the user's block), and each block's own operations."""

    def __init__(
        self,
        fn: Callable[..., Any],
        locate: Callable[..., Any],
        trace: Callable[[], dict[str, dict[str, int]]] | None = None,
    ) -> None:
        self._fn = fn
        self._locate = locate
        self._trace = trace
        self.__name__ = "step"

    def block_operations(self) -> dict[str, dict[str, int]]:
        """Each block's own primitives and their counts, by name path."""
        return self._trace() if self._trace is not None else {}

    def __call__(self, *args: Any) -> Any:
        return self._fn(*args)

    def locate_unsupported(
        self, failures: tuple[Any, ...], *, dtype: str, target_family: str
    ) -> tuple[Any, ...]:
        """Fill each failure's ``block`` with the name path of its block."""
        return tuple(self._locate(failures, dtype=dtype, target_family=target_family))


def _refuse(
    message: str,
    op: str,
    suggestion: str,
    section: str = "jaxonomy systems as step functions",
    blocks: tuple[str, ...] = (),
) -> CoverageError:
    """A refusal; ``blocks`` (name paths) become its ``unsupported`` rows, one
    per block, so a caller can mark each block without reading the message."""
    from .jax_to_casadi import UnsupportedOp

    hint = suggestion + f" See KNOWN_GAPS.md, '{section}'."
    rows = tuple(
        UnsupportedOp(
            primitive=op, op=op, source=None, message=message, suggestion=hint, block=b
        )
        for b in blocks
    )
    return CoverageError(
        message,
        op=op,
        dtype="float64",
        target_family="host",
        suggestion=hint,
        unsupported=rows,
    )


def _locator(
    system: Any,
    leaves: list[Any],
    ctx: Any,
    input_shapes: tuple[tuple[int, ...], ...],
    own: Callable[[Any], Callable[..., Any]],
    extra_shapes: Callable[[Any], tuple[tuple[int, ...], ...]] | None = None,
) -> Callable[..., Any]:
    """``locate(failures, dtype=, target_family=)``: each failure with the
    name path of the block it comes from, found by running
    :func:`find_unsupported` on ``own(leaf)`` (the leaf's own computation,
    its inputs held, then any arguments of ``extra_shapes(leaf)``) for every
    leaf, with the system's inputs held at zero."""

    def locate(failures: tuple[Any, ...], *, dtype: str, target_family: str) -> Any:
        from .jax_to_casadi import find_unsupported

        owners: dict[tuple[str, str | None], list[str]] = {}
        with ExitStack() as stack:
            for port, shape in zip(system.input_ports, input_shapes):
                stack.enter_context(port.fixed(jnp.zeros(shape)))
            for leaf in leaves:
                try:
                    values = [port.eval(ctx) for port in leaf.input_ports]
                    extra = extra_shapes(leaf) if extra_shapes is not None else ()
                    found = find_unsupported(
                        own(leaf),
                        in_shapes=(*(tuple(np.shape(v)) for v in values), *extra),
                        dtype=dtype,  # type: ignore[arg-type]
                        target_family=target_family,
                    )
                except Exception:  # noqa: BLE001 - attribution is best effort
                    continue
                for op in found:
                    owners.setdefault((op.op, op.source), [])
                    if leaf.name_path_str not in owners[(op.op, op.source)]:
                        owners[(op.op, op.source)].append(leaf.name_path_str)
        return tuple(
            replace(f, block=" or ".join(owners[(f.op, f.source)]))
            if (f.op, f.source) in owners
            else f
            for f in failures
        )

    return locate


def _live_invars(jaxpr: Jaxpr, live_out: list[bool]) -> list[bool]:
    """Which of ``jaxpr``'s inputs the live outputs depend on.

    Follows ``jit`` bodies and the selected branch of a ``cond`` whose index
    is a literal (how jaxonomy gates an active event); any other equation
    counts all its operands as used.
    """
    live = {
        v for v, keep in zip(jaxpr.outvars, live_out) if keep and isinstance(v, Var)
    }
    for eqn in reversed(jaxpr.eqns):
        outs = [isinstance(v, Var) and v in live for v in eqn.outvars]
        if not any(outs):
            continue
        name = eqn.primitive.name
        if name in ("pjit", "jit"):
            ins = _live_invars(eqn.params["jaxpr"].jaxpr, outs)
        elif name == "cond" and isinstance(eqn.invars[0], Literal):
            branches: tuple[ClosedJaxpr, ...] = eqn.params["branches"]
            index = int(np.clip(int(eqn.invars[0].val), 0, len(branches) - 1))
            ins = [False, *_live_invars(branches[index].jaxpr, outs)]
        else:
            ins = [True] * len(eqn.invars)
        for v, keep in zip(eqn.invars, ins):
            if keep and isinstance(v, Var):
                live.add(v)
    return [v in live for v in jaxpr.invars]


def discrete_step(
    system: Any,
    *,
    input_shapes: tuple[tuple[int, ...], ...],
    context: Any = None,
    params: tuple[str, ...] = (),
) -> DiscreteStep:
    """Turn a jaxonomy discrete-time system into a pure step function.

    Args
    ----
    system
        A jaxonomy ``LeafSystem`` with discrete state (``PIDController2DOF``,
        ``DiscreteTimeLinearQuadraticRegulator``, ...) or a ``Diagram`` whose
        blocks update at one rate. Its input ports are the step's inputs, its
        output ports the step's outputs.
    input_shapes
        The shape of each input port, in port order (jaxonomy ports carry
        no static shape).
    context
        The context whose parameter values and discrete state the step uses;
        defaults to ``system.create_context()``.
    params
        Names of dynamic parameters to take as step arguments (after the
        inputs) rather than fix at their context values, so the generated C
        takes them at run time (gains, say).

    Returns
    -------
    DiscreteStep
        ``translate(step.fn, in_shapes=step.in_shapes)`` lowers it.

    Raises
    ------
    CoverageError
        The system is not a jaxonomy system; it has continuous state, or
        zero-crossing events on a block with state or a mode (named); its
        periodic events run at more than one rate
        or start after t = 0; its update or outputs read the time; or
        ``input_shapes`` does not match its input ports.
    """
    for attr in ("create_context", "periodic_events", "handle_discrete_update"):
        # On the type: ``periodic_events`` needs the context built first.
        if not hasattr(type(system), attr):
            raise _refuse(
                f"{type(system).__name__} is not a jaxonomy system",
                "jaxonomy-system",
                "pass a jaxonomy LeafSystem or Diagram.",
            )
    name = getattr(system, "name", type(system).__name__)
    n_inputs = len(system.input_ports)
    if len(input_shapes) != n_inputs:
        raise _refuse(
            f"{name!r} has {n_inputs} input ports, got {len(input_shapes)} "
            "input shapes",
            "jaxonomy[input-shapes]",
            "give one shape per input port, in port order.",
        )
    if context is None:
        # A diagram's exported inputs are unconnected; hold them while the
        # context (and the dependency graph the events need) is built.
        with ExitStack() as stack:
            for port, shape in zip(system.input_ports, input_shapes):
                stack.enter_context(port.fixed(jnp.zeros(shape)))
            context = system.create_context()
    ctx = context

    continuous, _ = ravel_pytree(ctx.continuous_state)
    if continuous.size:
        raise _refuse(
            f"{name!r} has continuous state; a step function is discrete-time",
            "jaxonomy[continuous-state]",
            "discretise the dynamics into a discrete block (or lower the "
            "continuous dynamics as an OCP model: continuous_dynamics(), then "
            "translate()).",
        )
    leaves = list(getattr(system, "leaf_systems", None) or [system])
    stateful = []
    for leaf in leaves:
        if not leaf.zero_crossing_events.num_events:
            continue
        sub = ctx[leaf.system_id]
        held = [
            what
            for what, value in (
                ("discrete state", sub.discrete_state),
                ("continuous state", sub.continuous_state),
            )
            if ravel_pytree(value)[0].size
        ]
        if sub.has_mode:
            held.append("a mode")
        if held:
            stateful.append(f"{leaf.name_path_str} ({' and '.join(held)})")
    if stateful:
        # A block with no state and no mode gives the same outputs at every
        # sample whatever its events do between samples; one with state or a
        # mode can switch between samples, which a step function cannot.
        raise _refuse(
            f"{name!r} has zero-crossing events on blocks with state or a mode, "
            f"which can switch between samples: {', '.join(stateful)}",
            "jaxonomy[zero-crossing]",
            "express the switching as a discrete update at the sample rate.",
        )
    events = system.periodic_events
    timings = {
        (float(e.event_data.period), float(e.event_data.offset)) for e in events.events
    }
    if len({period for period, _ in timings}) > 1:
        raise _refuse(
            f"{name!r} updates at more than one rate: (period, offset) pairs "
            f"{sorted(timings)}",
            "jaxonomy[multi-rate]",
            "lower each rate's subsystem as its own step function.",
        )
    if any(offset != 0.0 for _, offset in timings):
        raise _refuse(
            f"{name!r} has a periodic event offset from t = 0 (jaxonomy's "
            f"UnitDelay updates first at t = dt): (period, offset) pairs "
            f"{sorted(timings)}. A step function applies every event at every "
            "sample, so its first samples would differ from the simulation",
            "jaxonomy[offset]",
            "use blocks whose events start at t = 0, or start the deployed loop "
            "at the first sample where every event is active.",
        )
    period = next(iter(timings))[0] if timings else None

    raveled, unravel = ravel_pytree(ctx.discrete_state)
    flat_state = np.asarray(raveled, dtype=np.float64)
    param_values = tuple(np.asarray(ctx.parameters[p]) for p in params)
    active = events.mark_all_active()

    def step_at(time: Any, state: Any, *args: Any) -> tuple[Any, ...]:
        inputs, values = args[:n_inputs], args[n_inputs:]
        c = ctx.with_time(time).with_discrete_state(unravel(state))
        for p, value in zip(params, values):
            c = c.with_parameter(p, value)
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            c = system.handle_discrete_update(active, c)
            outputs = tuple(port.eval(c) for port in system.output_ports)
        return (ravel_pytree(c.discrete_state)[0], *outputs)

    sample = [jnp.zeros(flat_state.shape), *(jnp.zeros(s) for s in input_shapes)]
    sample += [jnp.asarray(v, dtype=jnp.float64) for v in param_values]
    closed = jax.make_jaxpr(step_at)(jnp.asarray(0.0), *sample)
    if _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))[0]:
        raise _refuse(
            f"{name!r} reads the time in its update or outputs",
            "jaxonomy[time-varying]",
            "a step function has no clock; feed the time in as an input port.",
        )

    time0 = ctx.time

    def fn(state: Any, *args: Any) -> tuple[Any, ...]:
        return step_at(time0, state, *args)

    def blocks_of(leaf: Any) -> Callable[..., Any]:
        """The leaf's own outputs and updates, its inputs held: nothing upstream."""

        def own(*values: Any) -> tuple[Any, ...]:
            with ExitStack() as stack:
                for port, value in zip(leaf.input_ports, values):
                    stack.enter_context(port.fixed(value))
                outputs = [port.eval(ctx) for port in leaf.output_ports]
                updates = [e.callback(ctx) for e in leaf.periodic_events.events]
            return (*outputs, *updates)

        return own

    locate = _locator(system, leaves, ctx, input_shapes, blocks_of)

    def trace() -> dict[str, dict[str, int]]:
        found: dict[str, dict[str, int]] = {}
        with ExitStack() as stack:
            for port, shape in zip(system.input_ports, input_shapes):
                stack.enter_context(port.fixed(jnp.zeros(shape)))
            for leaf in leaves:
                values = [port.eval(ctx) for port in leaf.input_ports]
                counts: Counter[str] = Counter()
                _primitives(jax.make_jaxpr(blocks_of(leaf))(*values).jaxpr, counts)
                found[leaf.name_path_str] = dict(sorted(counts.items()))
        return found

    return DiscreteStep(
        fn=_StepFunction(fn, locate, trace),
        in_shapes=(
            tuple(flat_state.shape),
            *(tuple(s) for s in input_shapes),
            *(tuple(v.shape) for v in param_values),
        ),
        initial_state=flat_state,
        unravel=unravel,
        period=period,
        param_names=tuple(params),
        param_values=param_values,
        system=system,
    )
