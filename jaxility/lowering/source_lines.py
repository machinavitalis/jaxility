# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The user-code line JAX recorded for a jaxpr equation.

Refusals name the ``path:line`` an operation was traced from, and the
discrete lane matches a refusal to the block that traced it by that line.
The line is the innermost frame of the equation's traceback that is not
JAX's own code nor the Python standard library.

JAX's ``source_info_util.summarize`` makes the same choice, but it treats
every file under the standard-library directory as library code. Where an
interpreter keeps ``site-packages`` inside that directory (a system or
toolcache Python, a conda base environment), that hides every frame of a
pip-installed package such as jaxonomy, so here a file under a
``site-packages`` or ``dist-packages`` directory always counts as user
code.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sysconfig
from collections.abc import Iterable
from typing import Any

import jax

_PACKAGE_DIR_NAMES = frozenset({"site-packages", "dist-packages"})


def _dir_prefix(path: str) -> str:
    return path.rstrip(os.sep) + os.sep


@functools.cache
def _jax_dirs() -> tuple[str, ...]:
    """The directories holding JAX's own Python code."""
    dirs = [_dir_prefix(os.path.dirname(jax.__file__))]
    try:
        import jaxlib
    except ImportError:  # pragma: no cover - jax always ships with jaxlib
        pass
    else:
        if jaxlib.__file__ is not None:
            dirs.append(_dir_prefix(os.path.dirname(jaxlib.__file__)))
    return tuple(dirs)


@functools.cache
def _stdlib_dirs() -> tuple[str, ...]:
    """The directories holding the Python standard library."""
    dirs = {_dir_prefix(os.path.dirname(contextlib.__file__))}
    stdlib = sysconfig.get_path("stdlib")
    if stdlib:
        dirs.add(_dir_prefix(stdlib))
    return tuple(sorted(dirs))


def is_user_file(
    path: str, *, jax_dirs: Iterable[str], stdlib_dirs: Iterable[str]
) -> bool:
    """Whether a frame in ``path`` is user code rather than JAX's or the
    standard library's: a file under a ``site-packages`` or
    ``dist-packages`` directory is user code even when that directory sits
    inside the standard library's."""
    if any(path.startswith(d) for d in jax_dirs):
        return False
    if _PACKAGE_DIR_NAMES.intersection(path.split(os.sep)):
        return True
    return not any(path.startswith(d) for d in stdlib_dirs)


def user_source_line(source_info: Any) -> str | None:
    """``path:line`` of the innermost user frame of ``source_info``'s
    traceback (an equation's ``source_info``), or ``None`` when it has
    none."""
    traceback = getattr(source_info, "traceback", None)
    if traceback is None:
        return None
    jax_dirs, stdlib_dirs = _jax_dirs(), _stdlib_dirs()
    for frame in traceback.frames:
        if is_user_file(frame.file_name, jax_dirs=jax_dirs, stdlib_dirs=stdlib_dirs):
            return f"{frame.file_name}:{frame.line_num}"
    return None
