# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The NaN guards in the generated C are clean under float-conversion warnings.

``max`` / ``min`` lower to C's ``fmax`` / ``fmin`` plus a guard that puts a
NaN operand back (JAX propagates it, C drops it), and a float-to-integer cast
maps NaN to 0. Both guards used to come out as doubles used as Booleans and a
``float`` ``INFINITY`` promoted to ``double``, which ``-Wfloat-conversion``
and ``-Wdouble-promotion`` report: a limited controller's C then had to
justify them as deviations. These tests build the C with both warnings as
errors, with the host compiler and, when installed, the pinned Cortex-M
compiler (whose FPU is single precision, where a promotion costs most).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxility.builder_cross import cflags_for_family
from jaxility.builder_function import generate_c
from jaxility.lowering import translate
from jaxility.targets import CORTEX_M4

jax.config.update("jax_enable_x64", True)

WARNINGS_AS_ERRORS = (
    "-std=c99",
    "-Wfloat-conversion",
    "-Wdouble-promotion",
    "-Werror=float-conversion",
    "-Werror=double-promotion",
)


def _limited_pi(e, integ):
    """A PI with its command limited and its integrator clamped."""
    integ_next = jnp.clip(integ + 1e-3 * e, -2.0, 2.0)
    return jnp.clip(4.0 * e + 3.0 * integ_next, -12.0, 12.0), integ_next


def _quantized(x):
    """A float-to-integer cast, as an ADC count or a PWM duty is computed."""
    return jnp.astype(jnp.astype(100.0 * x, jnp.int32), jnp.float64)


def _compilers() -> list[tuple[str, tuple[str, ...]]]:
    found: list[tuple[str, tuple[str, ...]]] = []
    if shutil.which("cc") is not None:
        found.append(("cc", ()))
    if shutil.which(CORTEX_M4.toolchain.name) is not None:
        flags = tuple(
            f for f in cflags_for_family(CORTEX_M4.family) if f.startswith("-m")
        )
        found.append((CORTEX_M4.toolchain.name, flags))
    return found


def _build(c_path: Path, compiler: str, flags: tuple[str, ...]) -> str:
    done = subprocess.run(
        [compiler, *flags, *WARNINGS_AS_ERRORS, "-c", str(c_path), "-o", "/dev/null"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, f"{compiler}: {done.stderr[-3000:]}"
    return done.stderr


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fn", "in_shapes"),
    [(_limited_pi, ((), ())), (_quantized, ((),))],
    ids=["max-min-guard", "float-to-int-guard"],
)
def test_nan_guards_build_with_float_conversion_and_double_promotion_as_errors(
    tmp_path: Path, fn, in_shapes
) -> None:
    compilers = _compilers()
    if not compilers:
        pytest.skip("no C compiler on this host")
    cf = translate(fn, in_shapes=in_shapes, name="guarded")
    c_path = generate_c(cf, tmp_path)
    for compiler, flags in compilers:
        stderr = _build(c_path, compiler, flags)
        assert "float-conversion" not in stderr and "double-promotion" not in stderr


@pytest.mark.unit
def test_rewritten_float_to_int_guard_still_matches_jax() -> None:
    """NaN to 0, truncation toward zero and saturation at the type's bounds."""
    cf = translate(_quantized, in_shapes=((),))
    for x in (np.nan, -np.inf, np.inf, -1e12, 1e12, -0.0, 0.0, -0.015, 0.015, 2.5):
        got = float(cf(np.array(x))[0])
        want = float(_quantized(jnp.asarray(x)))
        assert got == want and np.signbit(got) == np.signbit(want), (x, got, want)
