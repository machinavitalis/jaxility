# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A loop with a static bound lowers in the step-function lane.

By the norm of embedded code generators (a While Iterator takes a maximum
number of iterations), a ``lax.while_loop`` lowers in the step lane when its
iteration count has a bound known before it runs: proven from the loop (a
counter it counts up from a constant, tested against a constant in its
condition) or given by the caller (``max_iterations=``). It runs as its C does,
up to the bound, each iteration applied while the condition holds. A loop
bounded by its own counter stops as JAX's does; one bounded by the caller and
stopped there with its condition still true says so, in a flag output after
the function's own, and never runs on. A loop with no bound is refused, saying
how to give one.

A controller that solves its command by Newton's method, inside a jaxonomy
block, gives the float64 values of jaxonomy's simulation, run op by op, at
every one of 1,200 samples, through CasADi and through its built C.

So does a loop jaxonomy solves implicitly (``ImplicitLoopSolve``), each Newton
step a linear solve of one unknown, held against its step's jaxpr run one
operation at a time: the simulation runs that Newton loop compiled
(``lax.custom_root`` traces it), where XLA fuses a multiply and an add, and is
held within 1e-15. A system of more unknowns is refused by name.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility import build_function
from jaxility.errors import CoverageError
from jaxility.lowering import discrete_step, translate

jaxonomy = pytest.importorskip("jaxonomy")
from jaxonomy import library as lib  # noqa: E402

jax.config.update("jax_enable_x64", True)

DT = 1e-3
N = 1200
TOL = 1e-12
_CC = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")


def _newton(r, u0, counted: bool = True, limit: int = 30):
    """The command u with u**3 + 2 u = r, by Newton's method from u0: while the
    residual is over the tolerance (and, counted, at most ``limit`` steps)."""

    def residual(u):
        return u * u * u + 2.0 * u - r

    def going(c):
        u, i = c
        big = jnp.abs(residual(u)) > TOL
        return jnp.logical_and(big, i < limit) if counted else big

    def step(c):
        u, i = c
        return u - residual(u) / (3.0 * u * u + 2.0), i + 1

    u, _ = jax.lax.while_loop(going, step, (u0, jnp.asarray(0, dtype=jnp.int32)))
    return u


class _Solver(jaxonomy.LeafSystem):
    """A controller whose command solves u**3 + 2 u = r for its reference r by
    Newton's method each sample, from its last command."""

    def __init__(self, counted: bool = True, name: str = "solver") -> None:
        super().__init__(name=name)
        self._counted = counted
        self.declare_input_port(name="r")
        self.declare_discrete_state(default_value=jnp.array(0.0))
        self.declare_periodic_update(self._next, period=DT, offset=0.0)
        self.declare_output_port(self._command, requires_inputs=False)

    def _next(self, _time, state, r, **_params):
        return _newton(r, state.discrete_state, self._counted)

    @staticmethod
    def _command(_time, state, **_params):
        return state.discrete_state


def _solver(counted: bool = True):
    b = jaxonomy.DiagramBuilder()
    s = b.add(_Solver(counted))
    b.export_input(s.input_ports[0], "r")
    b.export_output(s.output_ports[0], "u")
    return b.build(name="newton")


def _simulated(counted: bool = True, n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """jaxonomy's simulation driven by a sine reference, op by op: the reference
    and the command at each sample, as recorded at the sample (after its update)."""
    b = jaxonomy.DiagramBuilder()
    c = b.add(_solver(counted))
    x = b.add(lib.Sine(amplitude=3.0, frequency=20.0, bias=0.5, name="x"))
    b.connect(x.output_ports[0], c.input_ports[0])
    d = b.build()
    with jax.disable_jit():
        res = jaxonomy.simulate(
            d,
            d.create_context(),
            (0.0, (n - 1) * DT + DT / 4),
            recorded_signals={"y": c.output_ports[0], "x": x.output_ports[0]},
        )
    t = np.asarray(res.time)
    last = [
        np.flatnonzero(np.isclose(t, k * DT, rtol=0, atol=1e-12))[-1] for k in range(n)
    ]
    xs, ys = np.asarray(res.outputs["x"]), np.asarray(res.outputs["y"])
    return xs[last].astype(np.float64), ys[last].astype(np.float64)


def _stepped(call, x0, xs: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    state, got = np.asarray(x0), []
    for x in xs:
        out = call(state, np.array(x))
        state = np.asarray(out[0]).reshape(np.shape(x0))
        got.append([float(np.asarray(y).ravel()[0]) for y in out[1:]])
    return np.asarray(got)


@pytest.mark.unit
def test_a_newton_solve_bounded_by_its_counter_lowers_bit_for_bit() -> None:
    step = discrete_step(_solver(counted=True), input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="newton_step")
    assert "while[step]" in cf.primitives_used, sorted(cf.primitives_used)
    assert cf.flags == ()  # its own counter bounds it: it stops as JAX's does
    xs, want = _simulated(counted=True)
    got = _stepped(cf, step.initial_state, xs)
    np.testing.assert_array_equal(got[:, 0], want)
    assert np.ptp(want) > 1.0  # the command moves with its reference


@pytest.mark.unit
@_CC
def test_the_built_c_of_a_newton_solve_matches_and_verifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    step = discrete_step(_solver(counted=True), input_shapes=((),))
    built = build_function(
        step, target="host", name="newton", out_dir=tmp_path, build_timestamp_utc=1
    )
    xs, want = _simulated(counted=True)
    _, (u,) = built.run_steps(step.initial_state, [(x,) for x in xs])
    np.testing.assert_array_equal(np.asarray(u).ravel(), want)
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    capsys.readouterr()
    assert code == 0


@pytest.mark.unit
def test_a_loop_with_no_bound_is_refused_saying_how_to_give_one() -> None:
    step = discrete_step(_solver(counted=False), input_shapes=((),))
    with pytest.raises(CoverageError) as excinfo:
        translate(step.fn, in_shapes=step.in_shapes)
    ops = {row.op for row in excinfo.value.unsupported}
    assert "lax.while_loop[unbounded]" in ops, ops
    said = " ".join(row.suggestion for row in excinfo.value.unsupported)
    assert "max_iterations" in said and "counter" in said


@pytest.mark.unit
def test_a_bound_the_caller_gives_lowers_and_flags_a_sample_it_cuts_short() -> None:
    # Given a bound of 40 the uncounted solve converges first at every sample: the
    # command is the simulation's, and the flag (the function's last output) is 0.
    step = discrete_step(_solver(counted=False), input_shapes=((),), max_iterations=40)
    cf = translate(step.fn, in_shapes=step.in_shapes, name="newton_step")
    assert cf.flags == ("loop_bound_reached",) and len(cf.output_shapes) == 3
    xs, want = _simulated(counted=False)
    got = _stepped(cf, step.initial_state, xs)
    np.testing.assert_array_equal(got[:, 0], want)
    assert set(got[:, 1]) == {0.0}
    # Given a bound of 1, a large jump in the reference is cut short: the flag is 1
    # there, and the command is one Newton step from the last one, never more.
    short = translate(
        lambda u0, r: _newton(r, u0, counted=False),
        in_shapes=((), ()),
        lane="step",
        max_iterations=1,
    )
    u, flag = short(np.array(0.0), np.array(3.0))
    assert float(flag) == 1.0
    assert float(u) == float(0.0 - (0.0 - 3.0) / 2.0)
    u, flag = short(np.array(1.0), np.array(3.0))  # 1 + 2 = 3: already converged
    assert float(flag) == 0.0 and float(u) == 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "condition",
    ["i < 7", "7 > i", "i <= 6", "(i < 7) and big", "big and (7 > i)"],
)
def test_a_counter_tested_against_a_constant_bounds_its_loop(condition: str) -> None:
    def fn(x):
        def going(c):
            v, i = c
            big = jnp.abs(v) > 1e-9
            return {
                "i < 7": i < 7,
                "7 > i": 7 > i,
                "i <= 6": i <= 6,
                "(i < 7) and big": jnp.logical_and(i < 7, big),
                "big and (7 > i)": jnp.logical_and(big, 7 > i),
            }[condition]

        v, i = jax.lax.while_loop(
            going, lambda c: (c[0] * 0.5, c[1] + 1), (x, jnp.asarray(0, jnp.int32))
        )
        return v, i

    cf = translate(fn, in_shapes=((),), lane="step")
    assert cf.flags == ()
    for x in (0.0, 1e-12, 3.0, -250.0):
        with jax.disable_jit():
            want = fn(jnp.asarray(x))
        got = cf(np.array(x))
        assert [float(g) for g in got] == [float(w) for w in want], (condition, x)


@pytest.mark.unit
def test_a_counter_from_a_traced_start_proves_no_bound() -> None:
    def fn(x, n):
        return jax.lax.while_loop(
            lambda c: c[1] < 5,
            lambda c: (c[0] + 1.0, c[1] + 1),
            (x, n.astype(jnp.int32)),
        )[0]

    with pytest.raises(CoverageError) as excinfo:
        translate(fn, in_shapes=((), ()), lane="step")
    assert "lax.while_loop[unbounded]" in {row.op for row in excinfo.value.unsupported}


@pytest.mark.unit
def test_the_ocp_lane_still_refuses_a_loop() -> None:
    with pytest.raises(CoverageError) as excinfo:
        translate(lambda x: _newton(x, 0.0), in_shapes=((),))
    assert "lax.while_loop" in {row.op for row in excinfo.value.unsupported}


def _looped():
    """A PI on an error shaped by an algebraic loop: e = r - 0.2 e**3, which
    jaxonomy solves implicitly each sample (``ImplicitLoopSolve``: Newton's
    method, at most 50 steps, a 1x1 linear solve each). A cubic, not a tanh:
    XLA's tanh is its own approximation, not C's, so a loop through it matches
    within an ulp, never bit for bit. One Power block, not a product of three
    copies: each copy would be a cycle of its own, which the engine solves
    inside the first one's residual, nested."""
    from jaxonomy.framework.diagram import ImplicitLoopSolve

    b = jaxonomy.DiagramBuilder()
    hold = b.add(lib.ZeroOrderHold(dt=DT, name="r sample"))
    error = b.add(lib.Adder(2, operators="+-", name="error"))
    soft = b.add(lib.Power(3, name="cube"))
    gain = b.add(lib.Gain(0.2, name="fifth"))
    pi = b.add(lib.PIDDiscrete(dt=DT, kp=1.0, ki=2.0, kd=0.0, name="pi"))
    b.connect(hold.output_ports[0], error.input_ports[0])
    b.connect(error.output_ports[0], soft.input_ports[0])
    b.connect(soft.output_ports[0], gain.input_ports[0])
    b.connect(gain.output_ports[0], error.input_ports[1])
    b.connect(error.output_ports[0], pi.input_ports[0])
    b.export_input(hold.input_ports[0], "r")
    b.export_output(pi.output_ports[0], "u")
    return b.build(name="looped", implicit_loops=ImplicitLoopSolve())


def _looped_simulated(n: int = N) -> tuple[np.ndarray, np.ndarray]:
    """The looped controller in jaxonomy's simulation under a sine from 0: its
    reference and command at each sample (after its update), compiled (its loop
    solve runs compiled either way). From 0: a context made with the sine holds
    the hold's first value from it, and the step's own context from zero; a sine
    from 0 starts both alike."""
    b = jaxonomy.DiagramBuilder()
    c = b.add(_looped())
    x = b.add(lib.Sine(amplitude=3.0, frequency=20.0, name="x"))
    b.connect(x.output_ports[0], c.input_ports[0])
    d = b.build()
    res = jaxonomy.simulate(
        d,
        d.create_context(),
        (0.0, (n - 1) * DT + DT / 4),
        recorded_signals={"y": c.output_ports[0], "x": x.output_ports[0]},
    )
    t = np.asarray(res.time)
    last = [
        np.flatnonzero(np.isclose(t, k * DT, rtol=0, atol=1e-12))[-1] for k in range(n)
    ]
    xs, ys = np.asarray(res.outputs["x"]), np.asarray(res.outputs["y"])
    return xs[last].astype(np.float64), ys[last].astype(np.float64)


def _op_by_op(closed, *args):
    """A jaxpr run one operation at a time: each primitive bound alone, its
    loops, branches and calls evaluated here, so every operation rounds once.
    ``jax.disable_jit`` does not give that for jaxonomy's loop solve:
    ``lax.custom_root`` traces its solve, and the ``while`` in it then runs as
    one compiled XLA loop, which may fuse a multiply and an add."""

    def run(jaxpr, consts, values):
        env = dict(zip(jaxpr.constvars, consts))
        env.update(zip(jaxpr.invars, values))

        def read(v):
            return v.val if type(v).__name__ == "Literal" else env[v]

        for eqn in jaxpr.eqns:
            ins = [read(v) for v in eqn.invars]
            name, p = eqn.primitive.name, eqn.params
            if name == "while":
                nc, nb = p["cond_nconsts"], p["body_nconsts"]
                cc, bc, carry = ins[:nc], ins[nc : nc + nb], ins[nc + nb :]
                cj, bj = p["cond_jaxpr"], p["body_jaxpr"]
                while bool(run(cj.jaxpr, cj.consts, [*cc, *carry])[0]):
                    carry = run(bj.jaxpr, bj.consts, [*bc, *carry])
                outs = carry
            elif name == "cond":
                branch = p["branches"][int(ins[0])]
                outs = run(branch.jaxpr, branch.consts, ins[1:])
            elif name == "custom_linear_solve":
                n = p["const_lengths"]
                start = n.matvec + n.vecmat
                solve = p["jaxprs"].solve
                consts = ins[start : start + n.solve]
                outs = run(solve.jaxpr, solve.consts, [*consts, *ins[sum(n) :]])
            elif "jaxpr" in p or "call_jaxpr" in p:
                inner = p.get("jaxpr", p.get("call_jaxpr"))
                outs = run(inner.jaxpr, inner.consts, ins)
            else:
                out = eqn.primitive.bind(*ins, **p)
                outs = out if eqn.primitive.multiple_results else [out]
            env.update(zip(eqn.outvars, outs))
        return [read(v) for v in jaxpr.outvars]

    return run(closed.jaxpr, closed.consts, list(args))


def _looped_by_op(step, xs: np.ndarray) -> np.ndarray:
    closed = jax.make_jaxpr(step.fn)(*(jnp.zeros(s) for s in step.in_shapes))
    return _stepped(
        lambda state, x: _op_by_op(closed, jnp.asarray(state), jnp.asarray(x)),
        step.initial_state,
        xs,
    )[:, 0]


@pytest.mark.unit
def test_a_loop_solved_implicitly_inside_a_controller_lowers_bit_for_bit() -> None:
    # jaxonomy's implicit loop solve is a Newton while_loop bounded by its own
    # counter, each step a 1x1 linear solve (its LU the matrix, two triangular
    # solves), lowered in the step lane as XLA computes them (b * (1 / a)). The
    # step gives the bits of its own jaxpr run op by op at all 1,200 samples.
    # The simulation runs the Newton loop compiled (custom_root's solve), where
    # XLA fuses r - 0.2 e**3 into one multiply-add: within 1e-15 of it.
    step = discrete_step(_looped(), input_shapes=((),))
    cf = translate(step.fn, in_shapes=step.in_shapes, name="looped_step")
    lowered = {"while[step]", "custom_linear_solve[step]", "lu", "triangular_solve"}
    assert lowered <= cf.primitives_used, sorted(cf.primitives_used)
    assert cf.flags == ()
    xs, simulated = _looped_simulated()
    got = _stepped(cf, step.initial_state, xs)[:, 0]
    np.testing.assert_array_equal(got, _looped_by_op(step, xs))
    np.testing.assert_allclose(got, simulated, rtol=0, atol=1e-15)
    assert np.ptp(simulated) > 3.0  # the command moves with its reference


@pytest.mark.unit
@_CC
def test_the_built_c_of_a_loop_solved_implicitly_matches_and_verifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxility.cli import main as cli_main

    step = discrete_step(_looped(), input_shapes=((),))
    built = build_function(
        step, target="host", name="looped", out_dir=tmp_path, build_timestamp_utc=1
    )
    xs, _ = _looped_simulated()
    _, (u,) = built.run_steps(step.initial_state, [(x,) for x in xs])
    np.testing.assert_array_equal(np.asarray(u).ravel(), _looped_by_op(step, xs))
    code = cli_main(
        ["verify", str(built.manifest_path), "--artifact", str(built.artifact_path)]
    )
    capsys.readouterr()
    assert code == 0


@pytest.mark.unit
def test_a_linear_solve_lowers_for_one_unknown_only_and_in_the_step_lane() -> None:
    one = lambda a, b: jnp.linalg.solve(a.reshape(1, 1), b.reshape(1))  # noqa: E731
    two = lambda a, b: jnp.linalg.solve(a, b)  # noqa: E731
    with pytest.raises(CoverageError) as excinfo:
        translate(two, in_shapes=((2, 2), (2,)), lane="step")
    assert {("lu[n x n]", "linear_solve[n x n]")} <= {
        (row.op, row.row) for row in excinfo.value.unsupported
    }
    with pytest.raises(CoverageError) as excinfo:
        translate(one, in_shapes=((), ()))
    rows = {(row.op, row.row) for row in excinfo.value.unsupported}
    assert {
        ("lu", "linear_solve[ocp]"),
        ("custom_linear_solve", "linear_solve[ocp]"),
    } <= rows
    solves = [r for r in excinfo.value.unsupported if r.row == "linear_solve[ocp]"]
    assert solves and all("lane='step'" in r.suggestion for r in solves)
    cf = translate(one, in_shapes=((), ()), lane="step")
    rng = np.random.default_rng(5)
    for a, b in zip(
        rng.normal(size=300) * 10 ** rng.uniform(-3, 3, 300), rng.normal(size=300)
    ):
        with jax.disable_jit():
            want = float(np.asarray(one(jnp.asarray(a), jnp.asarray(b)))[0])
        got = float(np.asarray(cf(np.array(a), np.array(b))[0]).ravel()[0])
        assert np.float64(got).view(np.int64) == np.float64(want).view(np.int64), (
            a,
            b,
            got,
            want,
        )
