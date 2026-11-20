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
from collections.abc import Iterable, Sequence
from pathlib import Path

from .errors import ToolchainError

__all__ = ["ENV", "image_for", "image_id", "in_image"]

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


def _mounts(argv: Sequence[str], extra: Iterable[Path]) -> list[str]:
    """``-v`` flags for every absolute directory ``argv`` names (and
    ``extra``), outermost only, each mounted at the path as named (on macOS
    ``/var`` is a link to ``/private/var``; the container sees the name)."""
    named: set[Path] = {Path(os.path.abspath(p)) for p in extra}
    for arg in argv:
        for prefix in ("-I", "-L", "-Wl,-rpath,", ""):
            rest = arg[len(prefix) :]
            if arg.startswith(prefix) and rest.startswith("/"):
                path = Path(os.path.abspath(rest))
                named.add(path if path.is_dir() else path.parent)
                break
    outer = sorted(d for d in named if not any(o in d.parents for o in named))
    flags: list[str] = []
    for d in outer:
        flags += ["-v", f"{d.resolve()}:{d}"]
    return flags


def in_image(
    image: str,
    argv: Sequence[str],
    *,
    cwd: Path | str | None = None,
    mounts: Iterable[Path | str] = (),
) -> list[str]:
    """``argv`` as a ``docker run`` in ``image``: no pull, no network, the
    directories it names (``mounts`` and ``cwd`` too) mounted at their own
    paths, run as this user."""
    extra = [Path(m) for m in mounts]
    work = Path(os.path.abspath(cwd)) if cwd is not None else None
    if work is not None:
        extra.append(work)
    head = ["docker", "run", "--rm", "--pull=never", "--network=none"]
    if hasattr(os, "getuid"):
        head += ["--user", f"{os.getuid()}:{os.getgid()}"]
    head += _mounts(argv, extra)
    if work is not None:
        head += ["-w", str(work)]
    return [*head, image, *argv]
