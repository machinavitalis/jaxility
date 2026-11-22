# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Cross-build orchestrator for the acados / blasfeo / hpipm static
archives a deployment artifact links against (T-031 follow-up).

The structural cross-compile wrapper (:mod:`jaxility.builder_cross`)
compiles the acados-generated controller C for an Arm target, but the
resulting objects reference acados / hpipm / blasfeo symbols. On the
host those live in the shared libraries acados builds by default; for a
cross target they do not exist until they are cross-built *as static
archives* and fed into the link step through the ``extra_link_args`` /
``extra_include_dirs`` seam in :func:`~jaxility.builder_cross.plan_cross_compile`.

This module closes that gap by **building the dependencies from
source** for the target, rather than vendoring prebuilt binary blobs
(ADR-018). It reuses the acados upstream CMake build the host path
already depends on, routed through the same Arm GNU toolchain via a
CMake toolchain file (``cmake/toolchains/``), with three deltas from
the host configure:

* ``-DBUILD_SHARED_LIBS=OFF`` — emit ``.a`` archives, not ``.so`` /
  ``.dylib``. (The host default is shared; that is precisely why the
  cross archives don't exist yet.)
* ``-DBLASFEO_TARGET=<per-family>`` — pin blasfeo's micro-arch kernel
  selection to the deployment CPU (Cortex-A76 for the Pi 5).
* ``-DCMAKE_TOOLCHAIN_FILE=<target toolchain file>`` — route every
  compiler invocation through the cross toolchain.

The module mirrors the plan/execute split used everywhere in Jaxility:

* :class:`DepBuildPlan` — pure data; constructing it does no I/O and
  needs no toolchain. The configure / build argv, install prefix,
  expected archive paths, include dirs, and link args are all
  derivable structurally, so the composition is tested on any host.
* :func:`plan_dep_build` — composes the plan.
* :func:`link_args_for_prefix` — the consumer-facing helper: given an
  install prefix, returns ``(include_dirs, link_args)`` ready to pass
  into :func:`~jaxility.builder_cross.plan_cross_compile` or
  :func:`~jaxility.builder_cross.cross_build_for_target`.
* :func:`execute_dep_build` / :func:`build_cross_deps` — subprocess
  bound; run cmake configure + build + install. Tier-B (skipped unless
  both the cross toolchain and an acados source tree are present).

The static-archive link order matters: acados depends on hpipm which
depends on blasfeo, and the three have mutual references that GNU ld
resolves only inside a ``--start-group`` / ``--end-group`` wrapper.
:func:`link_args_for_prefix` emits that wrapper.

Provenance: :class:`CrossBuiltDeps` carries a BLAKE3 content hash per
archive so the deployment manifest can record exactly which dependency
binaries an artifact linked against. Upstream acados/blasfeo build their
``.a`` with non-``D``-mode ``ar`` (embedding member timestamps), so
:func:`execute_dep_build` normalizes each archive with ``objcopy
--enable-deterministic-archives`` before hashing (T-113); a rebuild from
identical inputs then yields byte-identical archives and hashes.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import blake3

from .errors import TargetError, ToolchainError
from .targets import Target

# Default ``cmake --build --parallel`` width. Fixed (not derived from
# ``os.cpu_count()``) so :class:`DepBuildPlan` is host-independent and
# the plan-composition tests are stable.
DEPS_CACHE_ENV = "JAXILITY_DEPS_CACHE"
"""Where cross-built dependency installs are cached (a directory), or ``off``;
default ``~/.cache/jaxility/deps``."""
DEFAULT_DEPS_CACHE = Path("~/.cache/jaxility/deps")
_CACHE_ENTRY = "entry.json"

DEFAULT_BUILD_JOBS = 4

# ---------------------------------------------------------------------------
# Per-family blasfeo micro-arch target
# ---------------------------------------------------------------------------

# blasfeo selects hand-tuned linear-algebra kernels by ``TARGET``. The
# names are blasfeo's, verified against external/blasfeo/CMakeLists.txt
# in the pinned acados checkout. Adding a family is an explicit row —
# no silent ``GENERIC`` fallback (invariant 7); a wrong guess would
# silently ship slow kernels.
_BLASFEO_TARGET_FOR_FAMILY: dict[str, str] = {
    "cortex-a76": "ARMV8A_ARM_CORTEX_A76",
}


def blasfeo_target_for_family(family: str) -> str:
    """Return the blasfeo ``TARGET`` kernel selection for ``family``.

    Raises
    ------
    TargetError
        Family has no registered blasfeo target. Add a row to
        ``_BLASFEO_TARGET_FOR_FAMILY`` (the value must be one of the
        ``TARGET`` options in ``external/blasfeo/CMakeLists.txt``).
    """
    try:
        return _BLASFEO_TARGET_FOR_FAMILY[family]
    except KeyError:
        known = ", ".join(sorted(_BLASFEO_TARGET_FOR_FAMILY)) or "(none)"
        raise TargetError(
            f"no blasfeo TARGET registered for target family {family!r}; "
            "add a row to jaxility.builder_deps._BLASFEO_TARGET_FOR_FAMILY "
            "(value must be a blasfeo TARGET from external/blasfeo/"
            f"CMakeLists.txt). Known families: {known}."
        ) from None


# ---------------------------------------------------------------------------
# CMake toolchain-file discovery
# ---------------------------------------------------------------------------

# The toolchain files live at the repo root under ``cmake/toolchains/``,
# discovered by walking up from this file (same pattern as
# ``jaxility.runtime.c_runtime.runtime_root``). ``$JAXILITY_CMAKE_DIR``
# overrides the search for out-of-tree installs.

_TOOLCHAIN_FILE_FOR_BINARY: dict[str, str] = {
    "aarch64-none-linux-gnu-gcc": "aarch64-none-linux-gnu.cmake",
}


def _discover_cmake_dir() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        candidate = parent / "cmake" / "toolchains"
        if candidate.is_dir():
            return candidate
    raise TargetError(
        "could not locate cmake/toolchains/ by walking up from "
        f"{here}; the CMake toolchain files are required to cross-build "
        "the acados dependencies. Re-clone the repository or set "
        "$JAXILITY_CMAKE_DIR."
    )


def cmake_toolchains_dir() -> Path:
    """Return the absolute path to the ``cmake/toolchains/`` directory."""
    env = os.environ.get("JAXILITY_CMAKE_DIR")
    if env:
        return Path(env).expanduser()
    return _discover_cmake_dir()


def toolchain_file_for_target(target: Target) -> Path:
    """Return the CMake toolchain file for ``target``'s cross toolchain.

    Raises
    ------
    TargetError
        No toolchain file registered for the target's compiler, or the
        registered file does not exist on disk.
    """
    binary = target.toolchain.name
    try:
        filename = _TOOLCHAIN_FILE_FOR_BINARY[binary]
    except KeyError:
        known = ", ".join(sorted(_TOOLCHAIN_FILE_FOR_BINARY)) or "(none)"
        raise TargetError(
            f"no CMake toolchain file registered for cross toolchain "
            f"{binary!r}; add a row to jaxility.builder_deps."
            f"_TOOLCHAIN_FILE_FOR_BINARY and ship the file under "
            f"cmake/toolchains/. Known toolchains: {known}."
        ) from None
    path = (cmake_toolchains_dir() / filename).resolve()
    if not path.exists():
        raise TargetError(
            f"CMake toolchain file {path} for {binary!r} is missing; the "
            "cmake/toolchains/ tree is incomplete. Re-clone the repository."
        )
    return path


# ---------------------------------------------------------------------------
# Archive set
# ---------------------------------------------------------------------------

# Core acados static archives, in *link order* (dependents before their
# dependencies): acados → hpipm → blasfeo. qpOASES_e is appended only
# when built (it is a C++ archive and drags in libstdc++; the Pi 5
# launch controllers use HPIPM, so it is OFF by default).
_CORE_ARCHIVES: tuple[str, ...] = ("acados", "hpipm", "blasfeo")

# acados installs headers under include/{acados,acados_c}, and blasfeo's and
# hpipm's under include/{blasfeo,hpipm}/include. The generated controller C
# includes e.g. ``acados_c/ocp_nlp_interface.h``, and hpipm's headers include
# ``<blasfeo_target.h>`` bare; the include root plus the per-lib subdirs
# cover every spelling.
_INCLUDE_SUBDIRS: tuple[str, ...] = (
    "",
    "acados",
    "acados_c",
    "blasfeo",
    "hpipm",
    "blasfeo/include",
    "hpipm/include",
)


def link_args_for_prefix(
    install_prefix: Path, *, with_qpoases: bool = False
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Return ``(include_dirs, link_args)`` for an acados install prefix.

    The result plugs directly into the ``extra_include_dirs`` /
    ``extra_link_args`` parameters of
    :func:`~jaxility.builder_cross.plan_cross_compile` /
    :func:`~jaxility.builder_cross.cross_build_for_target`.

    The static archives are interdependent, so the link args wrap them
    in a GNU ``--start-group`` / ``--end-group`` so the linker iterates
    to a fixed point regardless of command-line order. ``-lm`` follows
    the group (blasfeo / hpipm call into libm).

    This is pure path arithmetic — it does not check the archives exist
    (planning is I/O-free; :func:`execute_dep_build` verifies presence).
    """
    install_prefix = install_prefix.resolve()
    lib_dir = install_prefix / "lib"
    include_root = install_prefix / "include"
    include_dirs = tuple(
        (include_root / sub).resolve() if sub else include_root
        for sub in _INCLUDE_SUBDIRS
    )

    archive_libs = list(_CORE_ARCHIVES)
    if with_qpoases:
        archive_libs.append("qpOASES_e")

    group = [
        "-Wl,--start-group",
        *(f"-l{name}" for name in archive_libs),
        "-Wl,--end-group",
    ]
    link_args: tuple[str, ...] = (f"-L{lib_dir}", *group, "-lm")
    if with_qpoases:
        # qpOASES_e is C++; pull in the C++ runtime after the group.
        link_args = (*link_args, "-lstdc++")
    return include_dirs, link_args


def _expected_archive_paths(
    install_prefix: Path, *, with_qpoases: bool
) -> tuple[Path, ...]:
    lib_dir = (install_prefix / "lib").resolve()
    names = list(_CORE_ARCHIVES)
    if with_qpoases:
        names.append("qpOASES_e")
    return tuple(lib_dir / f"lib{name}.a" for name in names)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DepBuildPlan:
    """A composed, deterministic plan to cross-build the acados deps.

    Pure data: constructing it does no I/O and does not require cmake or
    the cross toolchain. ``configure_argv`` / ``build_argv`` are stable
    for a fixed set of inputs.
    """

    target: Target
    """Deployment target the archives are built for."""

    acados_source_dir: Path
    """Root of the acados source checkout (with blasfeo / hpipm
    submodules under ``external/``)."""

    build_dir: Path
    """CMake build directory (out-of-source)."""

    install_prefix: Path
    """``-DACADOS_INSTALL_DIR``; archives land under ``<prefix>/lib``,
    headers under ``<prefix>/include``."""

    toolchain_file: Path
    """``-DCMAKE_TOOLCHAIN_FILE``; routes every compile through the
    cross toolchain."""

    blasfeo_target: str
    """blasfeo ``TARGET`` kernel selection for the deployment CPU."""

    with_qpoases: bool
    """Whether the qpOASES_e solver is built (and linked)."""

    configure_argv: tuple[str, ...]
    """``cmake -S ... -B ... -G 'Unix Makefiles' -D...`` argv."""

    build_argv: tuple[str, ...]
    """``cmake --build ... --target install --parallel N`` argv."""

    archive_paths: tuple[Path, ...]
    """Expected ``.a`` outputs, in link order (acados, hpipm, blasfeo
    [, qpOASES_e])."""

    include_dirs: tuple[Path, ...]
    """Header search roots for the consumer's cross-compile."""

    link_args: tuple[str, ...]
    """Link args (``-L`` + ``--start-group`` archive group + ``-lm``)
    for the consumer's cross-compile."""


def plan_dep_build(
    *,
    target: Target,
    acados_source_dir: Path,
    build_dir: Path,
    install_prefix: Path,
    toolchain_file: Path | None = None,
    with_qpoases: bool = False,
    jobs: int = DEFAULT_BUILD_JOBS,
) -> DepBuildPlan:
    """Compose a :class:`DepBuildPlan` to cross-build acados deps for ``target``.

    Args
    ----
    target : Target
        Deployment target. Its ``family`` selects the blasfeo kernel
        target; its ``toolchain.name`` selects the CMake toolchain file.
    acados_source_dir : Path
        acados source checkout root (must contain ``CMakeLists.txt`` and
        the blasfeo / hpipm submodules under ``external/``).
    build_dir : Path
        Out-of-source CMake build directory.
    install_prefix : Path
        Where the archives + headers install.
    toolchain_file : Path | None
        Override the CMake toolchain file. Defaults to the one
        registered for ``target.toolchain.name``.
    with_qpoases : bool
        Build + link the qpOASES_e solver. Default ``False`` — the Pi 5
        launch controllers use HPIPM and qpOASES_e drags in libstdc++.
    jobs : int
        ``cmake --build --parallel`` width. Fixed default keeps the plan
        host-independent.

    Raises
    ------
    TargetError
        Unknown family / toolchain, missing toolchain file, or the
        acados source dir has no ``CMakeLists.txt``.
    """
    if jobs < 1:
        raise TargetError(f"jobs must be >= 1, got {jobs}.")

    acados_source_dir = acados_source_dir.resolve()
    if not (acados_source_dir / "CMakeLists.txt").exists():
        raise TargetError(
            f"acados source dir {acados_source_dir} has no CMakeLists.txt; "
            "point at a recursive acados checkout (blasfeo / hpipm under "
            "external/). See AGENTS/TOOLCHAINS.md 'acados (T-021+)'."
        )
    build_dir = build_dir.resolve()
    install_prefix = install_prefix.resolve()
    blasfeo_target = blasfeo_target_for_family(target.family)
    if toolchain_file is None:
        toolchain_file = toolchain_file_for_target(target)
    else:
        toolchain_file = toolchain_file.resolve()

    configure_argv: tuple[str, ...] = (
        "cmake",
        "-S",
        str(acados_source_dir),
        "-B",
        str(build_dir),
        "-G",
        "Unix Makefiles",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain_file}",
        f"-DACADOS_INSTALL_DIR={install_prefix}",
        f"-DCMAKE_INSTALL_PREFIX={install_prefix}",
        "-DBUILD_SHARED_LIBS=OFF",
        f"-DBLASFEO_TARGET={blasfeo_target}",
        f"-DACADOS_WITH_QPOASES={'ON' if with_qpoases else 'OFF'}",
        "-DACADOS_SILENT=ON",
        "-DCMAKE_BUILD_TYPE=Release",
    )
    build_argv: tuple[str, ...] = (
        "cmake",
        "--build",
        str(build_dir),
        "--target",
        "install",
        "--parallel",
        str(jobs),
    )

    include_dirs, link_args = link_args_for_prefix(
        install_prefix, with_qpoases=with_qpoases
    )

    return DepBuildPlan(
        target=target,
        acados_source_dir=acados_source_dir,
        build_dir=build_dir,
        install_prefix=install_prefix,
        toolchain_file=toolchain_file,
        blasfeo_target=blasfeo_target,
        with_qpoases=with_qpoases,
        configure_argv=configure_argv,
        build_argv=build_argv,
        archive_paths=_expected_archive_paths(
            install_prefix, with_qpoases=with_qpoases
        ),
        include_dirs=include_dirs,
        link_args=link_args,
    )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DependencyCacheUse:
    """Which cached install of a cross build's dependencies it used, and how.

    The build says this (:attr:`jaxility.BuildBundle.dependency_cache`, the
    command line's JSON); the manifest names only the entry
    (``toolchain_versions``' ``dep-cache-entry``, in its content hash), so a
    build from the cache writes the manifest a build from source does.
    """

    entry: str
    """The cache entry's key (BLAKE3 hex)."""
    hit: bool
    """Copied from the entry, each archive checked against its hash."""
    note: str | None = None
    """Why a present entry was not used, when it was not."""


@dataclass(frozen=True)
class CrossBuiltDeps:
    """Output of :func:`execute_dep_build` — the cross-built archives.

    Carries the include dirs + link args to feed into the controller
    cross-compile, plus a BLAKE3 content hash per archive so the
    deployment manifest can record dependency-binary provenance.
    """

    target: Target
    install_prefix: Path
    include_dirs: tuple[Path, ...]
    link_args: tuple[str, ...]
    archive_hashes: tuple[tuple[str, bytes], ...]
    """``(archive filename, blake3 digest)`` pairs, in link order."""
    cache_entry: str | None = None
    """The cache entry's key (BLAKE3 of :attr:`cache_inputs`), or ``None``
    with the cache off."""
    cache_hit: bool = False
    """The install was copied from the cache entry, its archives checked
    against the entry's own hashes, rather than built."""
    cache_inputs: dict[str, str] = field(default_factory=dict)
    """What the key covers: the pinned toolchain (and the image it runs in),
    the acados source's hash, the toolchain file's and the target's flags."""
    cache_note: str | None = None
    """Why a present entry was not used (an archive that no longer hashes as
    recorded), when one was not."""


# ---------------------------------------------------------------------------
# Execute
# ---------------------------------------------------------------------------


def _run_or_raise(argv: tuple[str, ...], *, stage: str, timeout_s: float) -> None:
    try:
        completed = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except OSError as exc:
        raise ToolchainError(
            f"acados dep build {stage} failed to launch {argv[0]!r}: {exc}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolchainError(
            f"acados dep build {stage} timed out after {timeout_s}s "
            f"running {argv[0]!r}."
        ) from exc
    if completed.returncode != 0:
        raise ToolchainError(
            f"acados dep build {stage} failed with exit code "
            f"{completed.returncode}.\nargv: {argv!r}\n"
            f"stderr:\n{completed.stderr}"
        )


def _make_archive_deterministic(
    archive: Path, cc: str, image: str | None = None
) -> None:
    """Rewrite a static archive with zeroed member metadata (T-113).

    Upstream acados / blasfeo / hpipm invoke ``ar`` without the ``D``
    (deterministic) modifier, so each ``.a`` embeds the build's member
    timestamps / uid / gid / mode — two builds from identical inputs then
    hash differently. ``objcopy --enable-deterministic-archives`` (shipped
    beside the cross ``gcc``) rewrites the archive with those fields zeroed, so
    a rebuild yields byte-identical archives (invariant 5). Loud-fails if the
    tool is missing rather than silently shipping a non-reproducible archive.
    With ``image``, the toolchain image's ``objcopy`` runs.
    """
    from .toolchain_image import in_image

    objcopy = f"{cc[:-3]}objcopy" if cc.endswith("gcc") else f"{cc}-objcopy"
    if image is None and shutil.which(objcopy) is None:
        raise ToolchainError(
            f"{objcopy!r} not found on PATH; cannot make {archive.name} "
            "byte-deterministic (it ships with the Arm GNU toolchain)."
        )
    normalized = archive.with_name(archive.name + ".det")
    argv = (objcopy, "--enable-deterministic-archives", str(archive), str(normalized))
    _run_or_raise(
        argv if image is None else tuple(in_image(image, argv)),
        stage="normalize-archive",
        timeout_s=120.0,
    )
    normalized.replace(archive)


_IMAGE_ACADOS_DIR = "/jaxility/acados"
"""Where a toolchain image's dep build sees its copy of the acados source."""

# Left out of that copy: version control, the host build's own outputs, and
# what the static libraries' configure never reads (options OFF).
_STAGE_SKIP_TOP = frozenset({"build", "bin", "lib", "docs", "examples", "test"})
_STAGE_SKIP_INTERFACES = frozenset({"acados_template", "acados_matlab_octave"})


def _stage_acados_source(source: Path, build_dir: Path) -> Path:
    """Copy what the static archives' build reads of ``source`` into
    ``build_dir`` (file times kept, so a rebuild is incremental)."""
    staged = build_dir / "acados-source"

    def skip(directory: str, names: list[str]) -> set[str]:
        here = Path(directory)
        out = {n for n in names if n == ".git"}
        if here == source:
            out |= _STAGE_SKIP_TOP & set(names)
        elif here == source / "interfaces":
            out |= _STAGE_SKIP_INTERFACES & set(names)
        return out

    shutil.copytree(
        source, staged, ignore=skip, dirs_exist_ok=True, ignore_dangling_symlinks=True
    )
    (staged / "lib").mkdir(exist_ok=True)
    return staged


def _cache_root() -> Path | None:
    value = os.environ.get(DEPS_CACHE_ENV)
    if value is not None and value.strip().lower() in ("off", "0", "no", ""):
        return None
    return Path(value).expanduser() if value else DEFAULT_DEPS_CACHE.expanduser()


def _source_hash(source: Path) -> str:
    """BLAKE3 over what the archives' build reads of the acados source (the
    staged copy's files): each relative path, its size and its bytes."""
    digest = blake3.blake3()
    for here, dirs, files in os.walk(source):
        at = Path(here)
        skip = {".git"}
        if at == source:
            skip |= _STAGE_SKIP_TOP
        elif at == source / "interfaces":
            skip |= _STAGE_SKIP_INTERFACES
        dirs[:] = sorted(d for d in dirs if d not in skip)
        for name in sorted(files):
            path = at / name
            if path.is_symlink() or not path.is_file():
                continue
            data = path.read_bytes()
            digest.update(str(path.relative_to(source)).encode() + b"\0")
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
    return digest.hexdigest()


def dep_cache_key(plan: DepBuildPlan, image: str | None) -> tuple[str, dict[str, str]]:
    """The cache key of ``plan``'s install: BLAKE3 of the pinned toolchain
    (and the image's id when the compiler runs in one), the acados source's
    hash, the toolchain file's bytes and the configure flags (paths taken
    out), and the inputs it covers."""
    from .toolchain_image import image_id

    pin = plan.target.toolchain
    paths = {
        str(plan.acados_source_dir): "<source>",
        str(plan.build_dir): "<build>",
        str(plan.install_prefix): "<prefix>",
        str(plan.toolchain_file): "<toolchain-file>",
    }
    flags = [
        "=".join(paths.get(part, part) for part in arg.split("=", 1))
        if "=" in arg
        else paths.get(arg, arg)
        for arg in plan.configure_argv
    ]
    inputs = {
        "toolchain": f"{pin.name} {pin.version} sha256:{pin.expected_sha256}",
        "toolchain_image": image_id(image) if image is not None else "",
        "acados_source": _source_hash(plan.acados_source_dir),
        "toolchain_file": blake3.blake3(plan.toolchain_file.read_bytes()).hexdigest(),
        "flags": " ".join(flags),
        "target_family": plan.target.family,
    }
    key = blake3.blake3(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    return key, inputs


def _from_cache(
    plan: DepBuildPlan, entry: Path
) -> tuple[tuple[tuple[str, bytes], ...] | None, str | None]:
    """Copy ``entry``'s install into the plan's prefix and check each archive
    there against the entry's recorded hash; ``(hashes, None)`` on a match,
    ``(None, why)`` otherwise (the copy is then discarded)."""
    try:
        recorded = json.loads((entry / _CACHE_ENTRY).read_text())["archives"]
    except (OSError, ValueError, KeyError) as exc:
        return None, f"cache entry {entry.name} has no readable {_CACHE_ENTRY}: {exc}"
    for sub in ("lib", "include"):
        if (entry / sub).is_dir():
            shutil.copytree(entry / sub, plan.install_prefix / sub, dirs_exist_ok=True)
    hashes = []
    for path in plan.archive_paths:
        if not path.exists():
            return None, f"cache entry {entry.name} lacks {path.name}"
        digest = blake3.blake3(path.read_bytes()).digest()
        if recorded.get(path.name) != digest.hex():
            return None, (
                f"cache entry {entry.name}'s {path.name} hashes to {digest.hex()}, "
                f"not the {recorded.get(path.name)} it recorded: rebuilt, not linked"
            )
        hashes.append((path.name, digest))
    return tuple(hashes), None


def _to_cache(
    plan: DepBuildPlan,
    root: Path,
    key: str,
    inputs: dict[str, str],
    hashes: tuple[tuple[str, bytes], ...],
) -> None:
    """Store the plan's install as entry ``key`` (written aside, then renamed
    into place, so a reader sees a whole entry or none)."""
    import tempfile

    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{key[:12]}-", dir=root))
    for sub in ("lib", "include"):
        if (plan.install_prefix / sub).is_dir():
            shutil.copytree(plan.install_prefix / sub, staging / sub)
    (staging / _CACHE_ENTRY).write_text(
        json.dumps(
            {"key": key, "inputs": inputs, "archives": {n: h.hex() for n, h in hashes}},
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    entry = root / key
    if entry.exists():
        shutil.rmtree(entry, ignore_errors=True)
    try:
        staging.rename(entry)
    except OSError:  # another build stored it first: theirs stands
        shutil.rmtree(staging, ignore_errors=True)


def execute_dep_build(
    plan: DepBuildPlan, *, timeout_s: float = 1800.0
) -> CrossBuiltDeps:
    """Run ``plan``: cmake configure + build + install the cross archives.

    The cross toolchain and ``cmake`` must be on PATH, or the cross
    toolchain's local image named (``JAXILITY_TOOLCHAIN_IMAGE``,
    :mod:`jaxility.toolchain_image`): with the compiler not on PATH, the
    configure, the build and the archives' normalization run in that image
    (its own ``cmake``), never pulled, the source itself and the toolchain
    file mounted read-only. Either way the configure reads a copy of the
    acados source under the build dir (``acados-source``), since it writes
    into its source tree, so a source tree that is the host's own acados
    install is left as it was. The build dir is created if needed; an
    existing one is reused (CMake handles incremental reconfigure).

    The install is cached (:data:`DEPS_CACHE_ENV`, default
    ``~/.cache/jaxility/deps``; ``off`` to disable) under the key
    :func:`dep_cache_key` gives it: a later build with the same pinned
    toolchain, acados source and flags copies the entry's archives and headers
    into its prefix and checks each archive against the entry's recorded hash
    before anything links it; an archive that no longer hashes as recorded
    sends the build back to source (``cache_note`` says why).

    Raises
    ------
    ToolchainError
        ``cmake`` or the cross toolchain missing (and no image named), or the
        image not on this machine; configure / build / install returned
        non-zero; or an expected archive is absent after a
        reported-successful install.
    """
    from .toolchain_image import ENV, image_for, image_id, in_image

    cc = plan.target.toolchain.name
    image = image_for(cc)
    if image is not None:
        image_id(image)
    elif shutil.which(cc) is None:
        raise ToolchainError(
            f"acados dep build for target {plan.target.name!r} requires "
            f"{cc!r} on PATH (not found). Install Arm GNU Toolchain "
            f"{plan.target.toolchain.version} from "
            f"{plan.target.toolchain.download_url}, or set {ENV} to a local "
            "container image that holds it."
        )
    elif shutil.which("cmake") is None:
        raise ToolchainError(
            "acados dep build requires 'cmake' on PATH (not found). "
            "Install CMake >= 3.x."
        )

    plan.build_dir.mkdir(parents=True, exist_ok=True)
    plan.install_prefix.mkdir(parents=True, exist_ok=True)

    root = _cache_root()
    key: str | None = None
    inputs: dict[str, str] = {}
    note: str | None = None
    if root is not None:
        key, inputs = dep_cache_key(plan, image)
        entry = root / key
        if (entry / _CACHE_ENTRY).is_file():
            cached, note = _from_cache(plan, entry)
            if cached is not None:
                return CrossBuiltDeps(
                    target=plan.target,
                    install_prefix=plan.install_prefix,
                    include_dirs=plan.include_dirs,
                    link_args=plan.link_args,
                    archive_hashes=cached,
                    cache_entry=key,
                    cache_hit=True,
                    cache_inputs=inputs,
                )
            for path in plan.archive_paths:  # never link the copy that failed
                path.unlink(missing_ok=True)

    # acados' configure writes into its source tree (blasfeo's
    # blasfeo_target.h, lib/link_libs.json, lib/git_commit_hash), which a
    # host install reads: both routes configure a copy under the build dir.
    # In the image the copy sits at one path whatever the build directory,
    # so the archives do not depend on it.
    staged = _stage_acados_source(plan.acados_source_dir, plan.build_dir)
    binds: dict[Path | str, str] = {}
    if image is not None:
        binds[staged] = _IMAGE_ACADOS_DIR
    source = str(plan.acados_source_dir)
    copy = _IMAGE_ACADOS_DIR if image is not None else str(staged)
    configure = tuple(copy if a == source else a for a in plan.configure_argv)

    def where(argv: tuple[str, ...]) -> tuple[str, ...]:
        if image is None:
            return argv
        return tuple(
            in_image(
                image,
                argv,
                mounts=(plan.build_dir, plan.install_prefix),
                read_only=(plan.acados_source_dir, plan.toolchain_file.parent),
                binds=binds,
            )
        )

    _run_or_raise(where(configure), stage="configure", timeout_s=timeout_s)
    _run_or_raise(where(plan.build_argv), stage="build+install", timeout_s=timeout_s)

    missing = [p for p in plan.archive_paths if not p.exists()]
    if missing:
        raise ToolchainError(
            f"acados dep build reported success but these archives are "
            f"absent: {[str(p) for p in missing]}. Expected under "
            f"{plan.install_prefix / 'lib'}; the configure may have "
            "silently disabled a component (check that BUILD_SHARED_LIBS "
            "is OFF and the blasfeo / hpipm submodules are present)."
        )

    # T-113: normalize each archive to byte-determinism *before* hashing, so a
    # rebuild from identical inputs produces identical dep-archive hashes — the
    # manifest's dependency provenance is reproducible, not merely recorded.
    for archive in plan.archive_paths:
        _make_archive_deterministic(archive, cc, image)

    hashes = tuple(
        (p.name, blake3.blake3(p.read_bytes()).digest()) for p in plan.archive_paths
    )
    if root is not None and key is not None:
        _to_cache(plan, root, key, inputs, hashes)
    return CrossBuiltDeps(
        target=plan.target,
        install_prefix=plan.install_prefix,
        include_dirs=plan.include_dirs,
        link_args=plan.link_args,
        archive_hashes=hashes,
        cache_entry=key,
        cache_hit=False,
        cache_inputs=inputs,
        cache_note=note,
    )


def build_cross_deps(
    *,
    target: Target,
    acados_source_dir: Path,
    build_dir: Path,
    install_prefix: Path,
    toolchain_file: Path | None = None,
    with_qpoases: bool = False,
    jobs: int = DEFAULT_BUILD_JOBS,
    timeout_s: float = 1800.0,
) -> CrossBuiltDeps:
    """Plan + execute the acados dep cross-build in one call.

    Convenience wrapper over :func:`plan_dep_build` +
    :func:`execute_dep_build`. See those for the argument semantics and
    the exceptions raised.
    """
    plan = plan_dep_build(
        target=target,
        acados_source_dir=acados_source_dir,
        build_dir=build_dir,
        install_prefix=install_prefix,
        toolchain_file=toolchain_file,
        with_qpoases=with_qpoases,
        jobs=jobs,
    )
    return execute_dep_build(plan, timeout_s=timeout_s)
