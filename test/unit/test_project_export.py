# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""The OCP controller's C project builds from its own files, anywhere.

acados' generated Makefile includes acados' headers and links its libraries
from the absolute path of the install that built it. ``export_project`` writes
a project that carries those headers and libraries, a Makefile with relative
paths only, a lock of every file, and a manifest that records what it vendored.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
from pathlib import Path

import blake3
import pytest

from jaxility.acados_env import resolve_acados_root

pytestmark = pytest.mark.skipif(
    not (resolve_acados_root()[0] / "bin" / "t_renderer").exists()
    or shutil.which("make") is None
    or shutil.which("cc") is None,
    reason="acados (with bin/t_renderer), make and a host cc required",
)

_ACADOS_VARS = (
    "ACADOS_SOURCE_DIR",
    "JAXILITY_ACADOS_DIR",
    "DYLD_LIBRARY_PATH",
    "LD_LIBRARY_PATH",
    "CPATH",
    "C_INCLUDE_PATH",
    "LIBRARY_PATH",
)


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory):
    from jaxility import build, export_project

    work = tmp_path_factory.mktemp("project")
    bundle = build("cartpole", work_dir=work / "build", build_timestamp_utc=1)
    return bundle, export_project(bundle, work / "a", build_timestamp_utc=1)


def test_project_builds_and_runs_from_a_copy_with_no_acados_environment(
    exported, tmp_path: Path
) -> None:
    _, project = exported
    copy = tmp_path / "elsewhere" / "project"
    shutil.copytree(project.project_dir, copy, symlinks=True)
    hidden = project.project_dir.with_name("a_hidden")
    project.project_dir.rename(hidden)  # the copy cannot lean on the original
    try:
        env = {k: v for k, v in os.environ.items() if k not in _ACADOS_VARS}
        made = subprocess.run(
            ["make", "-C", str(copy)],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        assert made.returncode == 0, made.stderr[-1500:]
        assert (copy / project.library_name).is_file()
        ran = subprocess.run(
            [str(copy / project.example_name)],
            capture_output=True,
            text=True,
            env=env,
            cwd=str(tmp_path),
            timeout=60,
        )
        assert ran.returncode == 0, (ran.stdout[-800:], ran.stderr[-800:])
    finally:
        hidden.rename(project.project_dir)


def test_project_build_file_has_no_absolute_path(exported) -> None:
    _, project = exported
    makefile = (project.project_dir / "Makefile").read_text()
    acados_root = str(resolve_acados_root()[0])
    assert acados_root not in makefile and str(Path.home()) not in makefile
    for token in makefile.replace("\\\n", " ").split():
        for flag in ("-I", "-L"):
            if token.startswith(flag):
                assert not token[len(flag) :].startswith("/"), token
    assert "@loader_path/" in makefile or "$$ORIGIN/" in makefile
    sources = list((project.project_dir / "src").rglob("*.[ch]"))
    assert sources and not any(acados_root in s.read_text() for s in sources)


def test_manifest_records_what_the_project_vendored(exported, capsys) -> None:
    from jaxility.cli import main as cli_main
    from jaxility.manifest import canonical_dumps

    _, project = exported
    entries = project.manifest.toolchain_versions
    lib_entries = {
        k: v for k, v in entries.items() if k.startswith("vendored:vendor/acados/lib/")
    }
    assert any("libacados" in k for k in lib_entries)
    for key, digest in lib_entries.items():
        path = project.project_dir / key.removeprefix("vendored:")
        expected = (
            f"symlink:{os.readlink(path)}"
            if path.is_symlink()
            else blake3.blake3(path.read_bytes()).hexdigest()
        )
        assert digest == expected, key
    lock = json.loads((project.project_dir / "jaxility.lock.json").read_text())
    include = [e for e in lock["files"] if e[0].startswith("vendor/acados/include/")]
    assert len(include) > 50
    assert (
        entries["vendored:vendor/acados/include"]
        == blake3.blake3(canonical_dumps({"files": include})).hexdigest()
    )
    every = {
        p.relative_to(project.project_dir).as_posix()
        for p in project.project_dir.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    assert every - {"jaxility.lock.json", "manifest.json"} == {
        e[0] for e in lock["files"]
    }
    code = cli_main(
        [
            "verify",
            str(project.manifest_path),
            "--artifact",
            str(project.project_dir / "jaxility.lock.json"),
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["artifact_hash_matches"] is True


def test_export_is_deterministic(exported, tmp_path: Path) -> None:
    from jaxility import export_project

    bundle, project = exported
    again = export_project(bundle, tmp_path / "b", build_timestamp_utc=1)
    assert again.lock == project.lock
    assert again.manifest.content_hash() == project.manifest.content_hash()


def test_export_asks_a_cross_target_bundle_for_its_dependency_build(
    exported, tmp_path: Path
) -> None:
    """A Cortex-A project vendors the archives its build linked, so it needs
    that dependency build (test/hil/test_project_export_in_image.py builds
    one); a bare-metal target has no OCP project."""
    from jaxility import export_project
    from jaxility.errors import TargetError
    from jaxility.targets import PI5, resolve_target

    bundle, _ = exported
    with pytest.raises(TargetError, match="deps="):
        export_project(dataclasses.replace(bundle, target=PI5), tmp_path / "c")
    m4 = resolve_target("cortex-m4")
    with pytest.raises(TargetError, match="bare-metal"):
        export_project(dataclasses.replace(bundle, target=m4), tmp_path / "d")


def test_cli_build_writes_the_project(tmp_path: Path, capsys) -> None:
    from jaxility.cli import main as cli_main

    code = cli_main(
        [
            "build",
            "cartpole",
            "--work-dir",
            str(tmp_path / "w"),
            "--project",
            str(tmp_path / "p"),
        ]
    )
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    payload = json.loads(lines[-1])
    assert code == 0, payload
    assert Path(payload["project_manifest_path"]).is_file()
    assert (Path(payload["project_dir"]) / "Makefile").is_file()
