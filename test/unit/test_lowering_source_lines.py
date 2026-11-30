# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A refusal names the line of the package that traced it, wherever the
interpreter keeps its installed packages.

A system or toolcache Python keeps ``site-packages`` inside its
standard-library directory. A refusal from a package installed there still
names that package's line, not the line of the jaxility code that traced
it: the discrete lane finds the refused block by that line.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest
from jax.extend import source_info_util

from jaxility.lowering import find_unsupported, source_lines

_STDLIB = os.sep + os.path.join("opt", "python", "lib", "python3.11") + os.sep
_SITE = _STDLIB + "site-packages" + os.sep
_JAX = (_SITE + "jax" + os.sep, _SITE + "jaxlib" + os.sep)


@pytest.mark.parametrize(
    ("path", "user"),
    [
        (_SITE + os.path.join("jaxonomy", "library", "math_ops.py"), True),
        (_STDLIB + os.path.join("dist-packages", "plant", "model.py"), True),
        (os.sep + os.path.join("home", "me", "plant.py"), True),
        ("<string>", True),
        (_STDLIB + "contextlib.py", False),
        (_SITE + os.path.join("jax", "_src", "core.py"), False),
        (_SITE + os.path.join("jaxlib", "xla_client.py"), False),
    ],
)
def test_installed_packages_are_user_code_inside_the_stdlib_dir(
    path: str, user: bool
) -> None:
    assert (
        source_lines.is_user_file(path, jax_dirs=_JAX, stdlib_dirs=(_STDLIB,)) is user
    )


def test_a_refusal_names_the_line_of_a_package_inside_the_stdlib_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdlib = tmp_path / "lib" / "python3.11"
    module = stdlib / "site-packages" / "plant" / "model.py"
    module.parent.mkdir(parents=True)
    module.write_text(
        "import jax.numpy as jnp\n\n\ndef step(x):\n    return jnp.floor(x)\n"
    )
    spec = importlib.util.spec_from_file_location("plant_model", module)
    assert spec is not None and spec.loader is not None
    plant = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plant)

    # The interpreter layout of a toolcache Python, as JAX and jaxility see it.
    source_info_util.register_exclusion(str(stdlib))
    monkeypatch.setattr(source_lines, "_stdlib_dirs", lambda: (str(stdlib) + os.sep,))

    (refusal,) = find_unsupported(plant.step, in_shapes=((1,),))

    assert refusal.op == "floor"
    assert refusal.source == f"{module}:5"
