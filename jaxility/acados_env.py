# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Locate the acados install and make its libraries loadable.

An OCP build needs three things from acados: its headers and libraries
(``include/``, ``lib/``), its template renderer (``bin/t_renderer``), and a
dynamic loader that can resolve ``libacados``'s siblings (``libhpipm``,
``libblasfeo``, ``libqpOASES_e``) when the generated solver is loaded. From a
plain macOS shell the last one fails ("Library not loaded:
@rpath/libqpOASES_e.dylib"): the libraries refer to each other through
``@rpath`` and System Integrity Protection strips ``DYLD_LIBRARY_PATH`` from
the processes acados starts. :func:`ensure_acados` resolves the install, checks
it, loads the siblings by absolute path (once a library is in the process, a
later ``dlopen`` finds it), and exports ``ACADOS_SOURCE_DIR`` for
``acados_template``. A missing piece raises a :class:`ToolchainError` naming
the variable or the install step that fixes it.

Resolution order: ``JAXILITY_ACADOS_DIR``, then ``ACADOS_SOURCE_DIR``, then the
tree the installed ``acados_template`` package sits in, then ``~/Dev/acados``.
A variable that is set but wrong is an error, never a fall-through.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

from .errors import ToolchainError

JAXILITY_ACADOS_DIR_ENV = "JAXILITY_ACADOS_DIR"
ACADOS_SOURCE_DIR_ENV = "ACADOS_SOURCE_DIR"
DEFAULT_ACADOS_DIR = Path.home() / "Dev" / "acados"

# Load order matters: each library's dependencies first.
ACADOS_LIBRARIES = ("blasfeo", "hpipm", "qpOASES_e", "acados")

INSTALL_HINT = (
    "Install acados from source and point Jaxility at it: "
    "`git clone --recursive https://github.com/acados/acados.git`, build it with "
    "`cmake -DACADOS_WITH_QPOASES=ON .. && make install` in its build/ directory, "
    "build bin/t_renderer (`cargo build --release` in "
    "interfaces/acados_template/tera_renderer, then copy the binary to bin/), "
    "`pip install -e interfaces/acados_template`, and set ACADOS_SOURCE_DIR "
    "(or JAXILITY_ACADOS_DIR) to the clone."
)

_LOADED: set[Path] = set()


def library_filename(name: str) -> str:
    """The platform's file name for acados library ``name`` (``libacados.dylib``)."""
    return f"lib{name}.dylib" if sys.platform == "darwin" else f"lib{name}.so"


def _template_tree() -> Path | None:
    """The acados tree the installed ``acados_template`` package belongs to."""
    try:
        import acados_template  # noqa: PLC0415 - optional extra
    except ImportError:
        return None
    module_file = getattr(acados_template, "__file__", None)
    if not module_file:
        return None
    # <root>/interfaces/acados_template/acados_template/__init__.py
    root = Path(module_file).resolve().parents[3]
    return root if (root / "lib").is_dir() and (root / "include").is_dir() else None


def resolve_acados_root() -> tuple[Path, str]:
    """Return ``(root, how)``: the acados install and where it came from.

    ``how`` names the source (``"JAXILITY_ACADOS_DIR"``, ``"ACADOS_SOURCE_DIR"``,
    ``"acados_template"`` or ``"default"``). Never checks the tree; see
    :func:`ensure_acados`.
    """
    for var in (JAXILITY_ACADOS_DIR_ENV, ACADOS_SOURCE_DIR_ENV):
        raw = os.environ.get(var)
        if raw:
            return Path(raw).expanduser(), var
    tree = _template_tree()
    if tree is not None:
        return tree, "acados_template"
    return DEFAULT_ACADOS_DIR, "default"


def _missing(root: Path, how: str, what: str) -> ToolchainError:
    holding = "the directory holding include/, lib/ and bin/"
    if how in (JAXILITY_ACADOS_DIR_ENV, ACADOS_SOURCE_DIR_ENV):
        where = f"{how}={str(root)!r}"
        fix = f"Set {how} to the acados install ({holding})."
    else:
        where = f"{root} (found via {how}; ACADOS_SOURCE_DIR is not set)"
        fix = f"Set ACADOS_SOURCE_DIR to the acados install ({holding})."
    return ToolchainError(f"acados not usable at {where}: {what}. {fix} {INSTALL_HINT}")


def ensure_acados(*, need_renderer: bool = True) -> Path:
    """Check the acados install, load its libraries, export ``ACADOS_SOURCE_DIR``.

    Args
    ----
    need_renderer : bool
        Also require ``bin/t_renderer`` (code generation renders templates with
        it; acados would otherwise download a prebuilt one, which Jaxility does
        not allow).

    Returns
    -------
    Path
        The acados root.

    Raises
    ------
    ToolchainError
        The install is missing a directory, a library or the renderer, or a
        library does not load; the message names the variable to set and the
        install steps.
    """
    root, how = resolve_acados_root()
    for sub in ("include", "lib"):
        if not (root / sub).is_dir():
            raise _missing(root, how, f"no {sub}/ directory")
    paths = [root / "lib" / library_filename(name) for name in ACADOS_LIBRARIES]
    absent = [p.name for p in paths if not p.exists()]
    if absent:
        raise _missing(root, how, f"lib/ lacks {', '.join(absent)}")
    if need_renderer and not (root / "bin" / "t_renderer").exists():
        raise _missing(root, how, "bin/t_renderer is missing")
    for path in paths:
        if path in _LOADED:
            continue
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
        except OSError as exc:
            raise _missing(root, how, f"{path.name} does not load ({exc})") from exc
        _LOADED.add(path)
    os.environ.setdefault(ACADOS_SOURCE_DIR_ENV, str(root))
    return root


__all__ = [
    "ACADOS_LIBRARIES",
    "ACADOS_SOURCE_DIR_ENV",
    "DEFAULT_ACADOS_DIR",
    "INSTALL_HINT",
    "JAXILITY_ACADOS_DIR_ENV",
    "ensure_acados",
    "library_filename",
    "resolve_acados_root",
]
