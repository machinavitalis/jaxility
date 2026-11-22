# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A cache of acados' cross-built libraries.

A Cortex-A build cross-builds acados, blasfeo and hpipm from source; the
cache keys an install by the pinned toolchain, the acados source's hash and
the target's flags. A hit is copied in and checked against the entry's own
hashes before anything links it; an entry whose archives no longer hash as
recorded is rebuilt, never linked. CMake's configure and build are replaced
here by a stand-in that writes the archives, so the test needs no cross
compiler.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jaxility import builder_deps as bd
from jaxility.targets import PI5


@pytest.fixture
def fake_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict:
    """The cmake steps write each archive; the calls are counted."""
    calls: dict = {"configure": 0, "build+install": 0}

    def run(argv, *, stage, timeout_s):  # noqa: ARG001
        calls[stage] += 1
        if stage == "build+install":
            prefix = Path(
                next(
                    a
                    for a in calls["plan"].configure_argv
                    if a.startswith("-DCMAKE_INSTALL_PREFIX=")
                ).split("=", 1)[1]
            )
            (prefix / "include" / "acados").mkdir(parents=True, exist_ok=True)
            (prefix / "include" / "acados" / "ocp_nlp.h").write_text("/* header */\n")
            for path in calls["plan"].archive_paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"!<arch>\n{path.name} built\n".encode())

    monkeypatch.setattr(bd, "_run_or_raise", run)
    monkeypatch.setattr(bd, "_make_archive_deterministic", lambda *a, **k: None)
    monkeypatch.setattr(bd.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("jaxility.toolchain_image.image_for", lambda cc: None)
    source = tmp_path / "acados"
    (source / "external" / "blasfeo").mkdir(parents=True)
    (source / "CMakeLists.txt").write_text("project(acados)\n")
    (source / "external" / "blasfeo" / "kernel.c").write_text("int k;\n")
    toolchain = tmp_path / "toolchain.cmake"
    toolchain.write_text("set(CMAKE_C_FLAGS -mcpu=cortex-a76)\n")
    monkeypatch.setenv(bd.DEPS_CACHE_ENV, str(tmp_path / "cache"))
    calls.update(source=source, toolchain=toolchain, root=tmp_path)
    return calls


def _build(calls: dict, name: str) -> bd.CrossBuiltDeps:
    plan = bd.plan_dep_build(
        target=PI5,
        acados_source_dir=calls["source"],
        build_dir=calls["root"] / name / "build",
        install_prefix=calls["root"] / name / "deps",
        toolchain_file=calls["toolchain"],
    )
    calls["plan"] = plan
    return bd.execute_dep_build(plan)


@pytest.mark.unit
def test_a_second_build_takes_its_libraries_from_the_cache(fake_build) -> None:
    first = _build(fake_build, "one")
    assert fake_build["build+install"] == 1
    assert first.cache_hit is False and first.cache_entry
    second = _build(fake_build, "two")
    assert fake_build["build+install"] == 1, "the second build did not rebuild"
    assert second.cache_hit is True and second.cache_entry == first.cache_entry
    assert second.archive_hashes == first.archive_hashes
    # The libraries are copied into this build's prefix, headers with them.
    prefix = fake_build["root"] / "two" / "deps"
    assert (prefix / "lib" / "libacados.a").read_bytes() == (
        fake_build["root"] / "one" / "deps" / "lib" / "libacados.a"
    ).read_bytes()
    assert (prefix / "include" / "acados" / "ocp_nlp.h").is_file()


@pytest.mark.unit
def test_an_entry_that_no_longer_hashes_as_recorded_is_rebuilt_not_linked(
    fake_build,
) -> None:
    first = _build(fake_build, "one")
    entry = Path(fake_build["root"] / "cache" / first.cache_entry)
    (entry / "lib" / "libhpipm.a").write_bytes(b"!<arch>\nsomething else\n")
    again = _build(fake_build, "two")
    assert fake_build["build+install"] == 2
    assert again.cache_hit is False and "libhpipm.a" in (again.cache_note or "")
    assert again.archive_hashes == first.archive_hashes


@pytest.mark.unit
def test_the_key_names_the_toolchain_the_source_and_the_flags(fake_build) -> None:
    first = _build(fake_build, "one")
    assert set(first.cache_inputs) >= {
        "toolchain",
        "acados_source",
        "flags",
        "toolchain_file",
    }
    (fake_build["source"] / "external" / "blasfeo" / "kernel.c").write_text("int k2;\n")
    changed_source = _build(fake_build, "two")
    assert (
        changed_source.cache_entry != first.cache_entry and not changed_source.cache_hit
    )
    fake_build["toolchain"].write_text("set(CMAKE_C_FLAGS -mcpu=cortex-a72)\n")
    changed_flags = _build(fake_build, "three")
    assert changed_flags.cache_entry not in (
        first.cache_entry,
        changed_source.cache_entry,
    )
    assert fake_build["build+install"] == 3


@pytest.mark.unit
def test_the_cache_is_off_when_its_variable_says_so(fake_build, monkeypatch) -> None:
    monkeypatch.setenv(bd.DEPS_CACHE_ENV, "off")
    first = _build(fake_build, "one")
    second = _build(fake_build, "two")
    assert fake_build["build+install"] == 2
    assert first.cache_entry is None and second.cache_entry is None


_IMAGE = "jaxility-cross-aarch64"


def _have_image(name: str) -> bool:
    import shutil
    import subprocess

    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(
            ["docker", "image", "inspect", name], capture_output=True
        ).returncode
        == 0
    )


@pytest.mark.slow
@pytest.mark.skipif(not _have_image(_IMAGE), reason=f"needs the local {_IMAGE!r} image")
def test_a_pi5_build_from_the_cache_writes_the_manifest_a_build_from_source_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`jaxility build cartpole --target pi5` in the toolchain image, twice with
    one cache: the first builds acados from source and stores it, the second
    copies the entry and checks it, each build saying which. The manifests name
    the entry and are the same but for the build's time: whether the libraries
    came from the cache is the build's to say, not the manifest's, so a build
    from the cache is byte for byte the build from source. The times are
    printed with the load."""
    import json
    import os
    import time

    pytest.importorskip("jaxterity")
    from jaxility.cli import main as cli_main
    from jaxility.manifest import Manifest

    monkeypatch.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
    monkeypatch.setenv(bd.DEPS_CACHE_ENV, str(tmp_path / "cache"))
    seen = []
    for run in ("first", "second"):
        load = os.getloadavg()[0]
        started = time.monotonic()
        code = cli_main(
            ["build", "cartpole", "--target", "pi5", "--work-dir", str(tmp_path / run)]
        )
        took = time.monotonic() - started
        out = capsys.readouterr().out
        assert code == 0, out
        said = json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])
        manifest = Manifest.model_validate_json(
            (tmp_path / run / "manifest.json").read_text()
        )
        seen.append((manifest, said, took, load, os.getloadavg()[0]))
    (first, said1, t1, l1a, l1b), (second, said2, t2, l2a, l2b) = seen
    assert (
        said1["dependency_cache_hit"] is False and said2["dependency_cache_hit"] is True
    )
    entry = said1["dependency_cache_entry"]
    assert said2["dependency_cache_entry"] == entry
    assert second.toolchain_versions["dep-cache-entry"] == entry
    assert first.content_hash() == second.content_hash()
    stamp = {"build_timestamp_utc"}
    assert first.model_dump(exclude=stamp) == second.model_dump(exclude=stamp)
    with capsys.disabled():
        print(
            json.dumps(
                {
                    "pi5_build_s": {
                        "from_source": round(t1, 1),
                        "from_cache": round(t2, 1),
                    },
                    "load": {
                        "from_source": [round(l1a, 1), round(l1b, 1)],
                        "from_cache": [round(l2a, 1), round(l2b, 1)],
                    },
                    "cores": os.cpu_count(),
                }
            )
        )
