# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Static checks and fixed-point formats travel with the build.

``build_function(..., static_check=...)`` runs the checkers on the generated C
before compiling, fails the build on an unjustified finding, and records each
checker's name and version and every finding (with its justification) in the
manifest. ``build_fixed_point`` builds a ``to_fixed_point`` controller and
records every signal's format there.
"""

from __future__ import annotations

import ctypes
import re
import shutil
from pathlib import Path

import jax
import numpy as np
import pytest

from jaxility import build_fixed_point, build_function
from jaxility.builder_function import generate_c
from jaxility.errors import ToolchainError
from jaxility.lowering import to_fixed_point, translate

jax.config.update("jax_enable_x64", True)

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

CASADI_JUSTIFICATIONS = {
    "-Wunused-parameter": "CasADi's generated entry points keep their full signature",
    "-Wmissing-prototypes": "the prototypes are in the generated header",
}


def _pi(x, e):
    return x + 0.003 * e, 0.8 * e + x


def test_an_unjustified_finding_fails_the_build(tmp_path: Path) -> None:
    with pytest.raises(ToolchainError, match="unjustified static-check finding"):
        build_function(
            _pi,
            in_shapes=((), ()),
            name="pi_step",
            out_dir=tmp_path,
            static_check=True,
        )
    assert not list(tmp_path.glob("libpi_step.*"))  # nothing was compiled


def test_justified_findings_and_checker_versions_are_in_the_manifest(
    tmp_path: Path,
) -> None:
    built = build_function(
        _pi,
        in_shapes=((), ()),
        name="pi_step",
        out_dir=tmp_path,
        static_check=True,
        justifications=CASADI_JUSTIFICATIONS,
    )
    entries = built.manifest.toolchain_versions
    ran = [r for r in built.static_check.checkers if r.status == "ran"]
    assert ran and all(entries[f"static-check:{r.name}"] == r.version for r in ran)
    findings = [v for k, v in entries.items() if k.startswith("static-check-finding:")]
    assert findings and all(" | justified: " in v for v in findings)
    assert built.manifest.artifact_content_hash == built.artifact.content_hash


def test_ports_with_one_sparsity_share_one_case(tmp_path: Path) -> None:
    """Inputs (or outputs) with the same sparsity are stacked case labels
    over one return in the generated C, not consecutive identical branches
    (clang-tidy's ``bugprone-branch-clone``)."""
    c_source = generate_c(translate(_pi, in_shapes=((), ())), tmp_path).read_text()
    cases = [re.match(r"\s*case \d+: return (.+);$", ln) for ln in c_source.split("\n")]
    assert not any(
        this and after and this.group(1) == after.group(1)
        for this, after in zip(cases, cases[1:])
    )
    assert re.search(r"case 0:\n\s*case 1: return casadi_s0;", c_source)


def test_fixed_point_build_records_formats_and_passes_the_checks(
    tmp_path: Path,
) -> None:
    fx = to_fixed_point(
        _pi, in_ranges=((-10.0, 10.0), (-5.0, 5.0)), word_length=16, name="pi_fx"
    )
    built = build_fixed_point(fx, target="host", out_dir=tmp_path, static_check=True)
    assert not built.static_check.findings and built.static_check.passed
    entries = built.manifest.toolchain_versions
    assert {k: v for k, v in entries.items() if k.startswith("fixed-point:")} == (
        fx.manifest_entries()
    )
    assert not re.search(r"\b(float|double)\b", built.c_path.read_text())
    # the built library computes what the bit-accurate model computes
    lib = ctypes.CDLL(str(built.artifact_path))
    step = lib.pi_fx
    i16 = ctypes.c_int16
    x, e = fx.quantize_input(0, 1.25), fx.quantize_input(1, -0.7)
    out = (i16 * 1)(), (i16 * 1)()
    step(ctypes.byref(i16(int(x))), ctypes.byref(i16(int(e))), out[0], out[1])
    want = fx.step_int(x, e)
    assert [int(o[0]) for o in out] == [int(np.asarray(w)) for w in want]


@pytest.mark.skipif(
    shutil.which("arm-none-eabi-gcc") is None, reason="arm-none-eabi-gcc required"
)
def test_fixed_point_builds_for_cortex_m4_with_its_formats(tmp_path: Path) -> None:
    fx = to_fixed_point(
        _pi, in_ranges=((-10.0, 10.0), (-5.0, 5.0)), word_length=16, name="pi_fx"
    )
    built = build_fixed_point(fx, target="cortex-m4", out_dir=tmp_path)
    head = built.artifact_path.read_bytes()[:20]
    assert head[:4] == b"\x7fELF" and int.from_bytes(head[18:20], "little") == 40
    assert built.manifest.toolchain_versions["arm-none-eabi-gcc"] == "15.2.1"
    assert built.manifest.toolchain_versions["fixed-point:out1"].startswith("Q")
