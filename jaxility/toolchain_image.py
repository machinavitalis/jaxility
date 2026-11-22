# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A pinned cross toolchain run from a local container image.

Some pinned cross compilers have no build for the machine at hand: Arm
publishes ``aarch64-none-linux-gnu-gcc`` for Linux hosts, not for macOS on
Apple silicon. ``JAXILITY_TOOLCHAIN_IMAGE`` names a container image, already
on this machine, that holds the pinned compiler on its ``PATH``
(``docker/cross-aarch64.Dockerfile`` builds one). When a target's compiler is
not on the host's ``PATH`` and the variable is set, the compiler's version
check and every compile run inside that image:

``docker run --rm --pull=never --network=none -v <dir>:<dir> ... <image> <argv>``

Every directory the command names is mounted at its own path, so the argv,
the flags recorded in the manifest and the bytes are the same as a host
install would give. The image is never pulled or built here: one that is not
on this machine is a :class:`~jaxility.errors.ToolchainError` naming it and
the command that builds it. A compiler on ``PATH`` always wins.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from .errors import ToolchainError

__all__ = [
    "ENV",
    "image_for",
    "image_id",
    "image_platform",
    "in_image",
    "manifest_entries",
]

ENV = "JAXILITY_TOOLCHAIN_IMAGE"
"""The environment variable naming the local toolchain image."""

_BUILD_HINT = (
    "build it from the repository with "
    "'docker build -f docker/cross-aarch64.Dockerfile -t jaxility-cross-aarch64 .'"
)


def image_for(binary: str) -> str | None:
    """The image to run ``binary`` in: ``JAXILITY_TOOLCHAIN_IMAGE`` when
    ``binary`` is not on ``PATH``, else ``None`` (the host's own runs)."""
    if shutil.which(binary) is not None:
        return None
    return os.environ.get(ENV) or None


def image_id(image: str, *, timeout_s: float = 30.0) -> str:
    """The local image's id (``"sha256:..."``); never pulls.

    Raises
    ------
    ToolchainError
        Docker is not installed or not running, or the image is not on this
        machine.
    """
    if shutil.which("docker") is None:
        raise ToolchainError(
            f"{ENV}={image!r} names a container image, but docker is not on PATH."
        )
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ToolchainError(f"docker did not answer for image {image!r}: {exc}")
    if done.returncode != 0 or not done.stdout.strip():
        raise ToolchainError(
            f"the toolchain image {image!r} ({ENV}) is not on this machine and "
            f"is not pulled; {_BUILD_HINT}. docker said: "
            f"{(done.stderr or done.stdout).strip()[:300]}"
        )
    return done.stdout.strip()


def image_platform(image: str, *, timeout_s: float = 30.0) -> str:
    """The local image's ``"<os>/<architecture>"`` (``"linux/arm64"``); never
    pulls. Raises :class:`~jaxility.errors.ToolchainError` as :func:`image_id`."""
    image_id(image, timeout_s=timeout_s)
    done = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", image],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return done.stdout.strip() or "linux"


def _outermost(paths: set[Path]) -> list[Path]:
    return sorted(d for d in paths if not any(o in d.parents for o in paths))


def _mounts(
    argv: Sequence[str],
    extra: Iterable[Path],
    read_only: Iterable[Path] = (),
    inside: Iterable[Path] = (),
) -> list[str]:
    """``-v`` flags for every absolute directory ``argv`` names (and
    ``extra``), outermost only, each mounted at the path as named (on macOS
    ``/var`` is a link to ``/private/var``; the container sees the name).
    ``read_only`` directories are mounted read-only, and a directory ``argv``
    names inside one is read through it; one under an ``inside`` path (a
    bind's path in the image) is not the host's."""

    def under(path: Path, roots: Iterable[Path]) -> bool:
        return any(path == o or o in path.parents for o in roots)

    asked: set[Path] = {Path(os.path.abspath(p)) for p in extra}
    named = set(asked)
    binds = [Path(p) for p in inside]
    for arg in argv:
        for prefix in ("-I", "-L", "-Wl,-rpath,", ""):
            rest = arg[len(prefix) :]
            if arg.startswith(prefix) and rest.startswith("/"):
                path = Path(os.path.abspath(rest))
                if not under(path, binds):
                    named.add(path if path.is_dir() else path.parent)
                break
    sealed = _outermost({Path(os.path.abspath(p)) for p in read_only})
    named = {d for d in named if d in asked or not under(d, sealed)}
    flags: list[str] = []
    for d in sealed:
        flags += ["-v", f"{d.resolve()}:{d}:ro"]
    for d in _outermost(named):
        flags += ["-v", f"{d.resolve()}:{d}"]
    return flags


def in_image(
    image: str,
    argv: Sequence[str],
    *,
    cwd: Path | str | None = None,
    mounts: Iterable[Path | str] = (),
    read_only: Iterable[Path | str] = (),
    binds: Mapping[Path | str, str] | None = None,
    interactive: bool = False,
) -> list[str]:
    """``argv`` as a ``docker run`` in ``image``: no pull, no network, the
    directories it names (``mounts`` and ``cwd`` too) mounted at their own
    paths, ``read_only`` ones read-only, each of ``binds`` (a host directory
    to a path in the image) where it says, run as this user; ``interactive``
    keeps the container's stdin open (``-i``), for a step server."""
    extra = [Path(m) for m in mounts]
    work = Path(os.path.abspath(cwd)) if cwd is not None else None
    if work is not None:
        extra.append(work)
    head = ["docker", "run", "--rm", "--pull=never", "--network=none"]
    if interactive:
        head.append("-i")
    if hasattr(os, "getuid"):
        head += ["--user", f"{os.getuid()}:{os.getgid()}"]
    binds = binds or {}
    head += _mounts(
        argv, extra, [Path(m) for m in read_only], [Path(v) for v in binds.values()]
    )
    for host, path in binds.items():
        head += ["-v", f"{Path(host).resolve()}:{path}"]
    if work is not None:
        head += ["-w", str(work)]
    return [*head, image, *argv]


def manifest_entries(binary: str) -> dict[str, str]:
    """``{"toolchain-image:<binary>": "<image>@<id>"}`` when ``binary`` runs
    from a local image (:func:`image_for`), else nothing."""
    image = image_for(binary)
    if image is None:
        return {}
    return {f"toolchain-image:{binary}": f"{image}@{image_id(image)}"}
