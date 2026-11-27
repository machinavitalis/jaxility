# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""The coverage table has rows for every real target, generated from the lowering.

Every target family a build can name (``host-darwin``, ``cortex-a76``,
``cortex-m4``, ...) has a row for each primitive the translator lowers, named
as :attr:`CasadiFunction.primitives_used` names it, and a refused row for
each kind of refusal :func:`find_unsupported` reports
(:attr:`UnsupportedOp.row`). The rows come from the translator's handlers,
so a handler added or removed changes the table with it. A controller that
does not lower has every operation named before the build, with its block,
by the table and by ``find_unsupported`` alike.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from jaxility.lowering import (
    COVERAGE_TABLE,
    coverage,
    coverage_markdown,
    discrete_step,
    find_unsupported,
    lookup,
    translate,
)
from jaxility.lowering import jax_to_casadi as j2c
from jaxility.targets import ALL_TARGETS
from jaxility.targets.registry import is_mock

jax.config.update("jax_enable_x64", True)

REAL_FAMILIES = sorted({t.family for t in ALL_TARGETS.values() if not is_mock(t)})
LOWERED = {
    *j2c._PRIMITIVE_HANDLERS,
    *j2c._SHAPED_HANDLERS,
    "cond[static]",
    *j2c.SAMPLE_HIT_FORMS,
    *j2c.STEP_FORMS,
}


def _rows(family: str, dtype: str = "float64") -> dict[str, object]:
    return {
        op: entry
        for (op, dt, fam), entry in COVERAGE_TABLE.items()
        if fam == family and dt == dtype
    }


@pytest.mark.parametrize("family", REAL_FAMILIES)
def test_every_real_family_has_a_row_per_lowered_primitive(family: str) -> None:
    for dtype in ("float64", "float32"):
        rows = _rows(family, dtype)
        supported = {op for op, e in rows.items() if e.supported}  # type: ignore[attr-defined]
        assert supported == LOWERED, (family, dtype, supported ^ LOWERED)
        refused = {op for op, e in rows.items() if not e.supported}  # type: ignore[attr-defined]
        assert refused == set(coverage.REFUSAL_ROWS), (family, dtype)


def test_the_rows_follow_the_handlers(monkeypatch: pytest.MonkeyPatch) -> None:
    def floor_handler(ca, xs, params):
        return [ca.floor(xs[0])]

    monkeypatch.setitem(j2c._PRIMITIVE_HANDLERS, "floor", floor_handler)
    rows = coverage.lowering_rows(j2c.lowered_primitives())
    assert rows[("floor", "float64", "cortex-m4")].supported
    assert ("floor", "float64", "cortex-m4") not in COVERAGE_TABLE


def test_coverage_for_a_real_target_prints_its_rows() -> None:
    md = coverage_markdown("cortex-m4")
    assert "## `cortex-m4` × `float64`" in md
    for op in (
        "dot_general",
        "max",
        "lt",
        "jnp.where[traced]",
        "primitive[no handler]",
    ):
        assert f"| `{op}` |" in md


def test_every_unsupported_operation_is_named_by_the_table_and_the_walk() -> None:
    jaxonomy = pytest.importorskip("jaxonomy")
    lib = jaxonomy.library

    def build():
        # Two paths from one input, so a refusal on one does not hide the other's
        # (an operation downstream of a refusal is not evaluated).
        builder = jaxonomy.DiagramBuilder()
        split = builder.add(lib.Gain(1.0, name="split"))
        band = builder.add(lib.DeadZone(half_range=0.05, name="band"))
        floor = builder.add(lib.FeedthroughBlock(jnp.floor, name="quantize"))
        loop = builder.add(
            lib.FeedthroughBlock(
                lambda v: lax.while_loop(lambda c: c > 1.0, lambda c: c / 2.0, v),
                name="halve",
            )
        )
        cast = builder.add(
            lib.FeedthroughBlock(lambda v: v.astype(jnp.float32), name="narrow")
        )
        total = builder.add(lib.Adder(2, name="total"))
        limit = builder.add(lib.Saturate(upper_limit=1.0, lower_limit=-1.0, name="lim"))
        builder.connect(split.output_ports[0], band.input_ports[0])
        builder.connect(band.output_ports[0], floor.input_ports[0])
        builder.connect(split.output_ports[0], loop.input_ports[0])
        builder.connect(split.output_ports[0], cast.input_ports[0])
        builder.connect(floor.output_ports[0], total.input_ports[0])
        builder.connect(cast.output_ports[0], total.input_ports[1])
        builder.connect(total.output_ports[0], limit.input_ports[0])
        builder.export_input(split.input_ports[0])
        builder.export_output(limit.output_ports[0])
        builder.export_output(loop.output_ports[0])
        return builder.build(name="law")

    step = discrete_step(build(), input_shapes=((),))
    # The step lane takes the dead zone's branch, and refuses the loop only for
    # want of a bound; the OCP lane refuses both.
    for lane, branch, loop in (
        ("step", set(), "lax.while_loop[unbounded]"),
        ("ocp", {"compare[traced]", "jnp.where[traced]"}, "lax.while_loop"),
    ):
        for family in ("cortex-m4", "cortex-a76", "host-darwin"):
            listed = find_unsupported(
                step.fn, in_shapes=step.in_shapes, target_family=family, lane=lane
            )
            assert listed
            for u in listed:
                assert u.block in {"band", "quantize", "halve", "narrow"}, u
                assert u.row is not None
                row = lookup(u.row, "float64", family)
                assert not row.supported and row.target_family == family
                assert row.suggestion
            rows = {u.row for u in listed}
            assert {
                *branch,
                "primitive[no handler]",
                loop,
                "convert_element_type[narrowing]",
            } <= rows
            assert not (rows & {"compare[traced]", "jnp.where[traced]"}) - branch
            blocks = {"quantize", "halve", "narrow"} | ({"band"} if branch else set())
            assert {u.block for u in listed} == blocks


def test_what_lowers_is_in_the_table_of_the_target() -> None:
    gain = jnp.asarray([[1.0, -2.0, 0.5]])

    def law(x, k):
        y = jnp.clip(k @ x, -1.0, 1.0)
        return jnp.tanh(y) + x[jnp.asarray(1)] * jnp.where(gain[0, 0] > 0, 1.0, 0.0)

    cf = translate(law, in_shapes=((3,), (1, 3)), target_family="cortex-m4", name="law")
    rows = _rows("cortex-m4")
    for prim in cf.primitives_used:
        assert rows[prim].supported, prim  # type: ignore[attr-defined]


def test_each_refusal_kind_maps_to_its_row() -> None:
    cases = {
        "operands[unsupported]": lambda x: x[::2],
        "lax.scan": lambda x: lax.scan(lambda c, v: (c + v, v), 0.0, x)[0],
        "div[integer]": lambda x: (x.astype(jnp.int32) // 2).astype(jnp.float64),
        "dynamic_slice[traced]": lambda x: lax.dynamic_slice(  # no negative check
            x, (x[0].astype(jnp.uint32),), (1,)
        ),
    }
    for row, fn in cases.items():
        listed = find_unsupported(fn, in_shapes=((4,),), target_family="cortex-m4")
        assert row in {u.row for u in listed}, (row, listed)
        assert not lookup(row, "float64", "cortex-m4").supported
    assert np.all(
        [
            not lookup(r, "float32", "mock-cortex-m").supported
            for r in coverage.REFUSAL_ROWS
        ]
    )
