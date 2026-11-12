# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Bare-metal (M-profile) cross-compiles: one object per source.

``gcc -c -o out.o a.c b.c`` is refused by GCC, so an M-profile plan
compiles each source to its own object and partial-links them into the
one relocatable ``.o`` the runtime project links. An OCP controller,
which needs acados libraries that do not exist for bare metal yet, is
refused before anything compiles.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from jaxility import execute_cross_compile, plan_cross_compile
from jaxility.errors import TargetError
from jaxility.targets import CORTEX_M4, ETHOS_U55, PI5

_HAS_EABI = shutil.which("arm-none-eabi-gcc") is not None


def _two_sources(d: Path) -> None:
    (d / "m_a.c").write_text("int a(void){return 1;}\n")
    (d / "m_b.c").write_text("int b(void){return 2;}\n")


@pytest.mark.unit
def test_m_profile_plan_compiles_each_source_to_its_own_object(tmp_path: Path) -> None:
    _two_sources(tmp_path)
    plan = plan_cross_compile(
        target=CORTEX_M4,
        c_source_dir=tmp_path,
        output_path=tmp_path / "m.o",
        model_name="m",
    )
    assert len(plan.compile_steps) == len(plan.sources) == 2
    objects = []
    for step, src in zip(plan.compile_steps, plan.sources):
        assert step[0] == "arm-none-eabi-gcc"
        assert "-c" in step and "-mcpu=cortex-m4" in step
        assert step[-1] == str(src)
        out = step[step.index("-o") + 1]
        assert out.endswith(".o")
        objects.append(out)
    assert len(set(objects)) == 2
    # The final step partial-links the objects into the one output object.
    link = plan.compiler_argv
    assert link[0] == "arm-none-eabi-gcc"
    assert "-r" in link and "-c" not in link
    assert link[link.index("-o") + 1] == str(tmp_path / "m.o")
    assert all(o in link for o in objects)


@pytest.mark.unit
def test_a_profile_plan_stays_one_shared_object_step(tmp_path: Path) -> None:
    _two_sources(tmp_path)
    plan = plan_cross_compile(
        target=PI5, c_source_dir=tmp_path, output_path=tmp_path / "m.so", model_name="m"
    )
    assert plan.compile_steps == ()
    assert "-shared" in plan.compiler_argv


@pytest.mark.unit
@pytest.mark.skipif(not _HAS_EABI, reason="arm-none-eabi-gcc not installed")
@pytest.mark.parametrize("target", [CORTEX_M4, ETHOS_U55], ids=lambda t: t.name)
def test_m_profile_multi_source_cross_build_succeeds(target, tmp_path: Path) -> None:
    _two_sources(tmp_path)
    out = tmp_path / "m.o"
    result = execute_cross_compile(
        plan_cross_compile(
            target=target, c_source_dir=tmp_path, output_path=out, model_name="m"
        )
    )
    assert result == out
    payload = out.read_bytes()
    assert payload.startswith(b"\x7fELF")
    assert payload[4] == 1  # ELFCLASS32: a 32-bit Arm object
    # Both functions made it into the one relocatable object.
    assert b"a\x00" in payload and b"b\x00" in payload


@pytest.mark.unit
def test_m_profile_plan_does_not_compile_a_hosted_main(tmp_path: Path) -> None:
    _two_sources(tmp_path)
    (tmp_path / "main_m.c").write_text(
        "#include <stdio.h>\nint main(void){return 0;}\n"
    )
    (tmp_path / "main_sim_m.c").write_text("int main(void){return 0;}\n")
    plan = plan_cross_compile(
        target=CORTEX_M4,
        c_source_dir=tmp_path,
        output_path=tmp_path / "m.o",
        model_name="m",
    )
    assert sorted(s.name for s in plan.sources) == ["m_a.c", "m_b.c"]


@pytest.mark.unit
def test_m_profile_plan_refuses_an_ocp_controller_naming_the_gap(
    tmp_path: Path,
) -> None:
    _two_sources(tmp_path)
    (tmp_path / "acados_solver_m.c").write_text("/* solver glue */\n")
    with pytest.raises(TargetError) as excinfo:
        plan_cross_compile(
            target=CORTEX_M4,
            c_source_dir=tmp_path,
            output_path=tmp_path / "m.o",
            model_name="m",
        )
    msg = str(excinfo.value)
    assert "KNOWN_GAPS.md" in msg and "OCP controllers on bare-metal Cortex-M" in msg


@pytest.mark.unit
def test_cross_build_for_target_refuses_bare_metal_before_compiling(
    tmp_path: Path,
) -> None:
    """The OCP cross-build stops before codegen, toolchain checks or compiling."""
    from jaxility import cross_build_for_target

    work_dir = tmp_path / "build"
    with pytest.raises(TargetError) as excinfo:
        cross_build_for_target(
            dynamics=None,  # type: ignore[arg-type]  # never reached
            spec=None,  # type: ignore[arg-type]
            target=CORTEX_M4,
            source_attestation_handle=bytes(32),
            work_dir=work_dir,
        )
    msg = str(excinfo.value)
    assert "acados" in msg and "bare-metal" in msg
    assert "KNOWN_GAPS.md" in msg and "OCP controllers on bare-metal Cortex-M" in msg
    assert not work_dir.exists()


@pytest.mark.unit
def test_known_gaps_has_the_section_the_refusal_names() -> None:
    text = (Path(__file__).resolve().parents[2] / "KNOWN_GAPS.md").read_text()
    assert "### OCP controllers on bare-metal Cortex-M" in text
