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

A diagram whose blocks update at more than one rate becomes one step at the
fastest rate, by the single-tasking norm of embedded code generators: a tick
count kept as the state's last element says which rates hit at each step
(:class:`SampleClock`), and the step applies only their events, as the
simulation does at that time. The time an update or output reads is the
count's, ``t = k * dt``, and an event that starts after ``t = 0`` waits for
its start count. Such a step carries the whole context state (each block's
discrete state and its held outputs), since a slower block holds its outputs
between its hits. A signal that crosses rates must go through a rate
transition at the slower rate: a ``ZeroOrderHold`` or a ``UnitDelay`` there,
or jaxonomy's ``RateTransition``.

A block whose zero crossings switch a state or a mode (jaxonomy's
``Relay``) is taken on a sample, when its guards read only what the samples
hold (a ``ZeroOrderHold`` before it): it then switches at the samples, and
the step tests its crossings across each sample's update as jaxonomy's own
handler does, its mode in the step's state. A block with zero-crossing events
and neither state nor a mode (jaxonomy's ``DeadZone``) gives the same outputs
at every sample, so it is taken.

What is refused, and why, is in ``KNOWN_GAPS.md`` ("jaxonomy systems as
step functions"): continuous state, zero crossings that switch a block
between samples (their guards read the time or the step's input directly),
a rate crossing without a rate transition, a rate that is no whole multiple
of the fastest, and a counted step from a context whose time is not 0.
When :func:`~jaxility.lowering.translate` refuses the step, each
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
class SampleClock:
    """The tick count a multi-rate (or timed) step keeps, and what it rules.

    The count ``k`` is the state's element :attr:`index`; the step at ``k`` is
    the time ``t = k * period`` (computed as jaxonomy's integer time is, so it
    is the simulation's to the bit), and each ``(period, offset)`` pair of the
    system's events is active there when ``k >= start`` and
    ``(k - start) % every == 0``.
    """

    period: float
    """The base period: the fastest rate, the step's own."""

    index: int
    """The count's position in the flat state (its last element)."""

    rates: tuple[tuple[float, float, int, int], ...]
    """``(period, offset, every, start)`` for each pair of the system's
    events: it hits every ``every`` base periods from the ``start``-th."""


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
    """The step's sample period: the system's one rate, or its fastest when
    it has several (:attr:`clock`); ``None`` when it has none (a stateless,
    purely combinational system)."""

    param_names: tuple[str, ...]
    """Parameters taken as step arguments; every other parameter is fixed at
    its value in the context."""

    param_values: tuple[np.ndarray, ...]
    """The context's values of :attr:`param_names`, in order."""

    system: Any = field(default=None, repr=False, compare=False)
    """The jaxonomy system the step was built from."""

    held_outputs: bool = False
    """Whether the state holds the context's held block outputs (its cache)
    with the discrete state: a one-rate step does when its next sample reads
    one before rewriting it (a hold read by the block after it), as the
    simulation carries them; otherwise its state is the discrete state alone.
    A held output whose first value the step's own context inferred (no
    default given, the inputs then held at zero) is inferred again from the
    first sample's inputs, as a context made with its sources infers it: a
    one-rate step's state then ends in a flag, 1 until that sample, 0 after."""

    clock: SampleClock | None = None
    """The tick count of a step that needs one: more than one rate, an event
    that starts after ``t = 0``, or an update or output that reads the time.
    Its state is then the whole context state (:attr:`unravel` maps all but
    the count back to it) with the count last; ``None`` for a one-rate step,
    whose state is the discrete state alone."""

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
        tick_count: tuple[int, int] | None = None,
        lane: str = "ocp",
        max_iterations: int | None = None,
    ) -> None:
        self._fn = fn
        self._locate = locate
        self._trace = trace
        self.tick_count = tick_count
        """``(argument, element)`` of the tick count, for a counted step: a
        branch on it alone is a sample hit."""
        self.lane = lane
        """The translator's lane: ``"step"`` for a step function built as C
        (``discrete_step``'s), whose branches (a Switch, a mode) lower exactly;
        ``"ocp"`` for dynamics an OCP's solver differentiates."""
        self.max_iterations = max_iterations
        """The bound a ``lax.while_loop`` of the step with none of its own is
        lowered with (``discrete_step(..., max_iterations=)``)."""
        self.__name__ = "step"

    def block_operations(self) -> dict[str, dict[str, int]]:
        """Each block's own primitives and their counts, by name path."""
        return self._trace() if self._trace is not None else {}

    def __call__(self, *args: Any) -> Any:
        return self._fn(*args)

    def locate_unsupported(
        self,
        failures: tuple[Any, ...],
        *,
        dtype: str,
        target_family: str,
        lane: str = "ocp",
        max_iterations: int | None = None,
    ) -> tuple[Any, ...]:
        """Fill each failure's ``block`` with the name path of its block, each
        block walked alone in the lane (and with the bound) the step was."""
        return tuple(
            self._locate(
                failures,
                dtype=dtype,
                target_family=target_family,
                lane=lane,
                max_iterations=max_iterations,
            )
        )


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

    def locate(
        failures: tuple[Any, ...],
        *,
        dtype: str,
        target_family: str,
        lane: str = "ocp",
        max_iterations: int | None = None,
    ) -> Any:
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
                        lane=lane,  # type: ignore[arg-type]
                        max_iterations=max_iterations,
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


def _leaf_source(sys: Any, port: int) -> tuple[Any, int]:
    """The leaf output a diagram's output port (or a leaf's own) comes from."""
    while getattr(sys, "nodes", None) is not None:
        inner = {index: loc for loc, index in sys.exported_output_ports.items()}
        sys, port = inner[port]
    return sys, port


def _leaf_readers(sys: Any, port: int) -> list[tuple[Any, int]]:
    """The leaf inputs a diagram's input port (or a leaf's own) feeds."""
    if getattr(sys, "nodes", None) is None:
        return [(sys, port)]
    found = []
    for (inner, inner_port), index in sys.exported_input_ports.items():
        if index == port:
            found += _leaf_readers(inner, inner_port)
    return found


def _leaf_wires(system: Any) -> list[tuple[Any, Any]]:
    """``(source leaf, reading leaf)`` for every wire between two leaves, at
    every level of nesting (a wire into or out of a subsystem is followed to
    the leaves at its ends). The system's own inputs are no wire."""
    wires, stack = [], [system]
    while stack:
        diagram = stack.pop()
        nodes = getattr(diagram, "nodes", None)
        if nodes is None:
            continue
        stack += list(nodes)
        for (dst, dst_port), (src, src_port) in diagram.connection_map.items():
            source, _ = _leaf_source(src, src_port)
            wires += [(source, reader) for reader, _ in _leaf_readers(dst, dst_port)]
    return wires


def _own_period(leaf: Any) -> float | None:
    events = leaf.periodic_events.events if leaf.periodic_events.has_events else ()
    periods = {float(e.event_data.period) for e in events}
    return min(periods) if periods else None


def _rate_crossings(
    system: Any, leaves: list[Any]
) -> list[tuple[Any, Any, float, float]]:
    """Each wire between blocks of two rates that no rate transition bridges.

    A block with no periodic event of its own and inputs (a gain, an adder)
    takes the fastest rate it reads, as jaxonomy's rate report does; one that
    reads nothing with a rate (a constant, the system's inputs) has none and
    crosses nothing. A crossing is bridged by a rate transition at the slower
    rate, by the single-tasking norm: the block at the crossing's slower end
    is a ``ZeroOrderHold`` (fast to slow: it samples the fast signal) or a
    ``UnitDelay`` (slow to fast: it holds the slow one), with that block's own
    period the slower one; or either end is jaxonomy's ``RateTransition`` or
    ``Decimator``.
    """
    from jaxonomy import library

    wires = _leaf_wires(system)
    sources: dict[Any, list[Any]] = {}
    for src, dst in wires:
        sources.setdefault(dst.system_id, []).append(src)
    rate: dict[Any, float | None] = {}

    def rate_of(leaf: Any, seen: frozenset[Any] = frozenset()) -> float | None:
        if leaf.system_id in rate:
            return rate[leaf.system_id]
        own = _own_period(leaf)
        if own is None and leaf.system_id not in seen:
            read = [
                rate_of(s, seen | {leaf.system_id})
                for s in sources.get(leaf.system_id, [])
            ]
            own = min((r for r in read if r is not None), default=None)
        rate[leaf.system_id] = own
        return own

    holds = (library.ZeroOrderHold, library.UnitDelay)
    found = []
    for src, dst in wires:
        a, b = rate_of(src), rate_of(dst)
        if a is None or b is None or a == b:
            continue
        if any(getattr(x, "_jaxonomy_rate_transition", False) for x in (src, dst)):
            continue
        slower = src if a > b else dst
        if isinstance(slower, holds) and _own_period(slower) == max(a, b):
            continue
        found.append((src, dst, a, b))
    return found


def _int_time(seconds: float) -> int:
    """``seconds`` as jaxonomy's integer time at its default scale, as its
    simulation converts a period or an offset (truncated toward zero)."""
    from jaxonomy.framework.event import DEFAULT_TIME_SCALE

    return int(np.asarray(seconds * (1.0 / DEFAULT_TIME_SCALE), dtype=np.int64))


def _flat(tree: Any) -> tuple[np.ndarray, Callable[[Any], Any]]:
    """``tree`` raveled as the step's float64 state, and its unravel.

    ``ravel_pytree`` keeps the leaves' common dtype: a chart's state index and
    Boolean outputs ravel to integers. The step's state is float64 (as its C
    holds it), cast to that dtype to unravel, exact for every integer a double
    holds; a float state unravels as it is."""
    raveled, unravel = ravel_pytree(tree)
    dtype = raveled.dtype
    if jnp.issubdtype(dtype, jnp.floating):
        return np.asarray(raveled, dtype=np.float64), unravel

    def from_float(state: Any) -> Any:
        return unravel(jnp.asarray(state).astype(dtype))

    return np.asarray(raveled, dtype=np.float64), from_float


def _float_state(tree: Any) -> Any:
    """``tree`` raveled as the step's state: a float one as it is, an integer
    or Boolean one as float64."""
    raveled = ravel_pytree(tree)[0]
    if jnp.issubdtype(raveled.dtype, jnp.floating):
        return raveled
    return raveled.astype(jnp.float64)


def _caches(ctx: Any) -> Any:
    """The block outputs the context holds (each leaf's ``cache``), by system."""
    state = ctx.state
    if hasattr(state, "cache"):
        return state.cache
    return {sid: leaf.cache for sid, leaf in state.items()}


def _with_caches(c: Any, caches: Any) -> Any:
    state = c.state
    if hasattr(state, "cache"):
        return c.with_state(replace(state, cache=caches))
    return c.with_state(
        {sid: replace(leaf, cache=caches[sid]) for sid, leaf in state.items()}
    )


def _reads_held_outputs(
    system: Any,
    ctx: Any,
    params: tuple[str, ...],
    n_inputs: int,
    input_shapes: tuple[tuple[int, ...], ...],
    param_values: tuple[np.ndarray, ...],
) -> bool:
    """Whether the next sample's outputs or discrete state read a block output
    the context holds (its cache) before the update rewrites it. Then a step
    keeping only the discrete state would read the first context's held value
    at every sample: a hold whose output the block after it reads, say."""
    held, held_def = jax.tree_util.tree_flatten(_caches(ctx))
    if not held:
        return False
    raveled, unravel = _flat(ctx.discrete_state)
    active = system.periodic_events.mark_all_active()

    def probe(state: Any, *args: Any) -> tuple[Any, ...]:
        leaves, rest = args[: len(held)], args[len(held) :]
        inputs, values = rest[:n_inputs], rest[n_inputs:]
        c = ctx.with_discrete_state(unravel(state))
        c = _with_caches(c, jax.tree_util.tree_unflatten(held_def, leaves))
        for p, value in zip(params, values):
            c = c.with_parameter(p, value)
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            c = system.handle_discrete_update(active, c)
            outputs = tuple(port.eval(c) for port in system.output_ports)
        return (_float_state(c.discrete_state), *outputs)

    sample = [jnp.zeros(np.shape(raveled)), *(jnp.asarray(v) for v in held)]
    sample += [jnp.zeros(s) for s in input_shapes]
    sample += [jnp.asarray(v, dtype=jnp.float64) for v in param_values]
    closed = jax.make_jaxpr(probe)(*sample)
    live = _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))
    return any(live[1 : 1 + len(held)])


def _guards_read(
    system: Any,
    ctx: Any,
    leaves: list[Any],
    ids: set[Any],
    input_shapes: tuple[tuple[int, ...], ...],
) -> tuple[bool, list[int]]:
    """Whether the zero-crossing guards of the blocks with state or a mode read
    the time, and which of the step's inputs they read directly: what moves
    between samples. Found by which of the guard's arguments its values use."""
    raveled, unravel = _flat(ctx.state)

    def probe(time: Any, state: Any, *inputs: Any) -> tuple[Any, ...]:
        c = ctx.with_time(time).with_state(unravel(state))
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            c = c.refresh_port_cache()
            values = tuple(
                event.guard(c)
                for leaf in leaves
                if leaf.system_id in ids
                for event in leaf.zero_crossing_events.events
            )
        return values

    sample = [
        jnp.asarray(0.0),
        jnp.zeros(raveled.shape),
        *(jnp.zeros(s) for s in input_shapes),
    ]
    closed = jax.make_jaxpr(probe)(*sample)
    live = _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))
    return bool(live[0]), [i for i in range(len(input_shapes)) if live[2 + i]]


def _update(system: Any, events: Any, c: Any, crossings: bool) -> Any:
    """The simulation's update at a sample: the periodic events, and, for a
    step with sampled zero crossings, the crossings that update makes, tested
    across it and applied as jaxonomy's own handler does (no crossing is
    looked for between samples, where nothing the guards read moves)."""
    if not crossings:
        return system.handle_discrete_update(events, c)
    from jaxonomy.simulation.zero_crossing_handler import ZeroCrossingHandler

    c, _ = ZeroCrossingHandler(system, 0).check_after_discrete_update(c, events)
    return c


Holds = list[tuple[Any, list[Any]]]
"""Each leaf with the cached callbacks whose first value a context infers as
it is made (no default given), in the diagram's order."""


def _inferred_holds(leaves: list[Any]) -> Holds:
    """The held block outputs a context infers as it is made: read before the
    step's own context is, which infers them from no source (its inputs held
    at zero)."""
    holds = []
    for leaf in leaves:
        cache = getattr(leaf, "_default_cache", None) or []
        inferred = [
            cb
            for cb in leaf.callbacks
            if cb.cache_index is not None and cache[cb.cache_index] is None
        ]
        if inferred:
            holds.append((leaf, inferred))
    return holds


def _first_holds(c: Any, holds: Holds, first: Any) -> Any:
    """At the first sample, ``c`` with the inferred held outputs inferred again
    from the step's inputs (held by the caller), each leaf in order, as a
    context made with its sources infers them (jaxonomy's
    ``initialize_static_data``); otherwise ``c``."""
    from jaxonomy.framework.port import OutputPort
    from jaxonomy.framework.system_base import UpstreamEvalError

    fresh = c
    for leaf, callbacks in holds:
        for cb in callbacks:
            i = cb.cache_index
            evaluate = cb.event.callback if isinstance(cb, OutputPort) else cb.eval
            try:
                value = evaluate(fresh).cache[i]
            except UpstreamEvalError:
                continue
            local = fresh[leaf.system_id].with_cached_value(i, value)
            fresh = fresh.with_subcontext(leaf.system_id, local)
    state = jax.tree_util.tree_map(
        lambda new, old: jnp.where(first, jnp.asarray(new, jnp.result_type(old)), old),
        fresh.state,
        c.state,
    )
    return c.with_state(state)


def _carried(
    system: Any,
    ctx: Any,
    params: tuple[str, ...],
    n_inputs: int,
    crossings: bool = False,
    holds: Holds | None = None,
) -> tuple[np.ndarray, Callable[[Any], Any], Callable[..., Any]]:
    """A one-rate step holding the whole context state (its held block outputs
    and modes with its discrete state), every event applied at every sample.
    With held outputs the context inferred (``holds``), its state's last
    element is 1 at the first sample, when they are inferred from its inputs,
    and 0 after."""
    raveled, unravel_state = _flat(ctx.state)
    index = int(raveled.shape[0])
    flat = np.concatenate([raveled, [1.0]]) if holds else raveled
    active = system.periodic_events.mark_all_active()
    time0 = ctx.time

    def fn(state: Any, *args: Any) -> tuple[Any, ...]:
        inputs, values = args[:n_inputs], args[n_inputs:]
        c = ctx.with_time(time0).with_state(unravel_state(state[:index]))
        for p, value in zip(params, values):
            c = c.with_parameter(p, value)
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            if holds:
                c = _first_holds(c, holds, state[index] == 1.0)
            c = _update(system, active, c, crossings)
            outputs = tuple(port.eval(c) for port in system.output_ports)
        if holds:
            return (jnp.concatenate([_float_state(c.state), jnp.zeros(1)]), *outputs)
        return (_float_state(c.state), *outputs)

    return flat, lambda state: unravel_state(state[:index]), fn


def _counted(
    system: Any,
    ctx: Any,
    name: str,
    timings: list[tuple[float, float]],
    params: tuple[str, ...],
    n_inputs: int,
    crossings: bool = False,
    holds: Holds | None = None,
) -> tuple[SampleClock, np.ndarray, Callable[[Any], Any], Callable[..., Any]]:
    """The step at the base rate with a tick count as its state's last element.

    At count ``k`` the step applies the events whose pair hits there, to a
    context at ``t = k * dt`` holding the whole context state (each block's
    held outputs included), exactly as the simulation's update at that time.
    Returns the clock, the initial state, its unravel and the step.
    """
    from jaxonomy.framework.event import DEFAULT_TIME_SCALE, is_event_data

    if float(ctx.time) != 0.0:
        raise _refuse(
            f"{name!r}'s context is at t = {float(ctx.time)!r}; a step with a tick "
            "count starts its count, and its time, at t = 0",
            "jaxonomy[start-time]",
            "build the step from a context at t = 0 (the default context is).",
        )
    ints = [(_int_time(p), _int_time(o)) for p, o in timings]
    base = min(p for p, _ in ints)
    fastest = min(p for p, _ in timings)
    off = [
        pair for pair, (p, o) in zip(timings, ints) if base <= 0 or p % base or o % base
    ]
    if off:
        raise _refuse(
            f"{name!r} has an event whose period or offset is no whole multiple of "
            f"its fastest period, {fastest!r} s: (period, offset) pairs {off}. One "
            "step at the fastest rate cannot hit it",
            "jaxonomy[rate-ratio]",
            "make every period and offset a whole multiple of the fastest period "
            "(the step's own), or lower each rate's subsystem as its own step.",
        )
    rates = tuple(
        (p, o, pi // base, oi // base) for (p, o), (pi, oi) in zip(timings, ints)
    )
    hits = {(p, o): (every, start) for p, o, every, start in rates}
    raveled, unravel_state = _flat(ctx.state)
    flat = np.concatenate([raveled, [0.0]])
    index = int(flat.shape[0] - 1)
    events = system.periodic_events

    def fn(state: Any, *args: Any) -> tuple[Any, ...]:
        inputs, values = args[:n_inputs], args[n_inputs:]
        k = state[index]
        # A pair that hits at every tick from the first is active as a
        # constant: the fastest rate's events stay unconditional.
        on = {
            pair: True
            if (every, start) == (1, 0)
            else (k >= start) & (jnp.fmod(k - start, float(every)) == 0.0)
            for pair, (every, start) in hits.items()
        }
        marked = jax.tree_util.tree_map(
            lambda d: replace(d, active=on[(float(d.period), float(d.offset))]),
            events,
            is_leaf=is_event_data,
        )
        # jaxonomy's integer time at the count, as a float: the simulation's.
        time = (k * float(base)) * DEFAULT_TIME_SCALE
        c = ctx.with_time(time).with_state(unravel_state(state[:index]))
        for p, value in zip(params, values):
            c = c.with_parameter(p, value)
        with ExitStack() as stack:
            for port, value in zip(system.input_ports, inputs):
                stack.enter_context(port.fixed(value))
            if holds:  # the first sample, count 0, infers them from its inputs
                c = _first_holds(c, holds, k == 0.0)
            c = _update(system, marked, c, crossings)
            outputs = tuple(port.eval(c) for port in system.output_ports)
        return (jnp.concatenate([_float_state(c.state), (k + 1.0)[None]]), *outputs)

    clock = SampleClock(period=fastest, index=index, rates=rates)
    return clock, flat, lambda state: unravel_state(state[:index]), fn


def discrete_step(
    system: Any,
    *,
    input_shapes: tuple[tuple[int, ...], ...],
    context: Any = None,
    params: tuple[str, ...] = (),
    max_iterations: int | None = None,
) -> DiscreteStep:
    """Turn a jaxonomy discrete-time system into a pure step function.

    Args
    ----
    system
        A jaxonomy ``LeafSystem`` with discrete state (``PIDController2DOF``,
        ``DiscreteTimeLinearQuadraticRegulator``, ...) or a ``Diagram`` of
        discrete blocks, at one rate or several (then one step at the fastest,
        with a tick count: :attr:`DiscreteStep.clock`). Its input ports are the
        step's inputs, its output ports the step's outputs.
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
    max_iterations
        The bound a ``lax.while_loop`` of the step with none of its own (no
        counter tested against a constant) is lowered with: the step stops at
        it, and a flag output says where it did with the loop's condition
        still true (``translate``'s ``max_iterations``).

    Returns
    -------
    DiscreteStep
        ``translate(step.fn, in_shapes=step.in_shapes)`` lowers it.

    Raises
    ------
    CoverageError
        The system is not a jaxonomy system; it has continuous state, or
        zero-crossing events on a block with state or a mode whose guards
        read the time or the step's input directly (named, with what they
        read); a
        signal crosses rates with no rate transition at the slower rate (both
        blocks named); a period or offset is no whole multiple of the fastest
        period; a step with a tick count is asked from a context not at
        t = 0; or ``input_shapes`` does not match its input ports.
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
    holds: Holds = []
    if context is None:
        # Inferred as the context is made, from no source: inferred again from
        # the first sample's inputs (a context the caller gives is its own).
        holds = _inferred_holds(list(getattr(system, "leaf_systems", None) or [system]))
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
    switching: set[Any] = set()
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
            switching.add(leaf.system_id)
    sampled_crossings = False
    if stateful:
        # A block with no state and no mode gives the same outputs at every
        # sample whatever its events do between samples; one with state or a
        # mode can switch. On a sample (its guards read only what the samples
        # hold) it switches at the samples, as generated code for a
        # discrete-time model runs it: its crossings are tested across each
        # sample's update. On a signal that moves between samples it switches
        # between them, which a step function cannot.
        reads_time, inputs_read = _guards_read(
            system, ctx, leaves, switching, input_shapes
        )
        if reads_time or inputs_read:
            what = " and ".join(
                part
                for part in (
                    "the time" if reads_time else "",
                    "the step's input "
                    + ", ".join(repr(system.input_ports[i].name) for i in inputs_read)
                    + " directly"
                    if inputs_read
                    else "",
                )
                if part
            )
            raise _refuse(
                f"{name!r} has zero-crossing events on blocks with state or a mode "
                f"whose guards read {what}, so they switch between samples: "
                f"{', '.join(stateful)}",
                "jaxonomy[zero-crossing]",
                "feed the block from a sample (a ZeroOrderHold at the step's rate "
                "before it, or a discrete block): it then switches at the samples, "
                "as generated code for a discrete-time model does; or express the "
                "switching as a discrete update at the sample rate.",
            )
        sampled_crossings = True
    events = system.periodic_events
    timings = sorted(
        {
            (float(e.event_data.period), float(e.event_data.offset))
            for e in events.events
        }
    )
    periods = sorted({period for period, _ in timings})
    if len(periods) > 1:
        crossings = _rate_crossings(system, leaves)
        if crossings:
            listed = "; ".join(
                f"{src.name!r} (every {a!r} s) feeds {dst.name!r} (every {b!r} s)"
                for src, dst, a, b in crossings
            )
            named = tuple(
                dict.fromkeys(
                    path
                    for src, dst, *_ in crossings
                    for path in (src.name_path_str, dst.name_path_str)
                )
            )
            raise _refuse(
                f"{name!r} has a signal that crosses rates with no rate transition: "
                f"{listed}",
                "jaxonomy[rate-crossing]",
                "put a rate transition at the slower rate on the wire: a "
                "ZeroOrderHold at the slower rate where a fast signal goes to a "
                "slower block, a UnitDelay at the slower rate where a slow signal "
                "goes to a faster one (or jaxonomy's RateTransition).",
                blocks=named,
            )

    flat_state, unravel = _flat(ctx.discrete_state)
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
        return (_float_state(c.discrete_state), *outputs)

    sample = [jnp.zeros(flat_state.shape), *(jnp.zeros(s) for s in input_shapes)]
    sample += [jnp.asarray(v, dtype=jnp.float64) for v in param_values]
    closed = jax.make_jaxpr(step_at)(jnp.asarray(0.0), *sample)
    reads_time = _live_invars(closed.jaxpr, [True] * len(closed.jaxpr.outvars))[0]

    clock: SampleClock | None = None
    held_outputs = False
    if len(periods) > 1 or any(offset != 0.0 for _, offset in timings) or reads_time:
        clock, flat_state, unravel, fn = _counted(
            system, ctx, name, timings, params, n_inputs, sampled_crossings, holds
        )
        period: float | None = clock.period
    else:
        period = periods[0] if periods else None
        # A sampled crossing switches a mode, which the context state holds.
        held_outputs = sampled_crossings or _reads_held_outputs(
            system, ctx, params, n_inputs, input_shapes, param_values
        )
        if held_outputs:
            flat_state, unravel, fn = _carried(
                system, ctx, params, n_inputs, sampled_crossings, holds
            )
        else:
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
        fn=_StepFunction(
            fn,
            locate,
            trace,
            tick_count=None if clock is None else (0, clock.index),
            lane="step",
            max_iterations=max_iterations,
        ),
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
        held_outputs=held_outputs or clock is not None,
        clock=clock,
    )
