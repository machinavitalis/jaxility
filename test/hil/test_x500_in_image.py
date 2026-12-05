# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The ``x500`` rotor speed controller, cross-built for the Pi 5 in its image.

The project of a ``pi5`` build is compiled in the toolchain image's container
and its generated C controller called there: hover commands the hover speeds,
a setpoint far below is tracked as one 1 m below, and a solve that fails is
answered by the fallback law. The container is not a Cortex-A76 and nothing
here has run on a board.

Skips without Docker and the local ``jaxility-cross-aarch64`` image, with the
Pi 5's compiler on ``PATH``, without acados' ``t_renderer``, or with a
jaxterity that has no X500.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from importlib.util import find_spec
from pathlib import Path

import pytest

_IMAGE = "jaxility-cross-aarch64"


def _have_image(image: str) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


pytestmark = [
    pytest.mark.unit,
    pytest.mark.slow,
    pytest.mark.skipif(
        shutil.which("aarch64-none-linux-gnu-gcc") is not None
        or not _have_image(_IMAGE)
        or not _tera_available()
        or find_spec("jaxterity") is None
        or find_spec("jaxterity.zoo.x500") is None,
        reason=(
            f"needs the local {_IMAGE!r} image with the Pi 5's compiler not on "
            "PATH, acados' t_renderer and jaxterity's X500"
        ),
    ),
]

_CALLER = r"""
#include <stdio.h>
#include "x500_controller.h"

/* One step of a fresh controller: status, source, four speeds. */
static int once(const double *setpoint, const double *state)
{
    double speed[4];
    int i, status;
    x500_controller *c = x500_controller_create();
    if (c == NULL) return 1;
    if (setpoint != NULL && x500_controller_set_reference(c, setpoint) != 0)
        return 2;
    status = x500_controller_step(c, state, speed);
    printf("%d %d", status, x500_controller_source(c));
    for (i = 0; i < 4; i++) printf(" %.6f", speed[i]);
    printf("\n");
    x500_controller_free(c);
    return 0;
}

int main(void)
{
    double x[13] = {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    double near_below[13] = {0, 0, -1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    double far_below[13] = {0, 0, -100, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    /* A speed no solve copes with: the fallback law answers. */
    double hopeless[13] = {0, 0, 0, 1, 0, 0, 0, 1e8, 0, 0, 0, 0, 0};
    /* Upside down: not given to the solver. */
    double inverted[13] = {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
    return once(NULL, x) || once(near_below, x) || once(far_below, x) ||
           once(NULL, hopeless) || once(NULL, inverted);
}
"""


def test_the_pi5_project_s_controller_runs_in_the_image(tmp_path: Path) -> None:
    from jaxility import build, export_project
    from jaxility.toolchain_image import in_image

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JAXILITY_TOOLCHAIN_IMAGE", _IMAGE)
        bundle = build("x500", target="pi5", work_dir=tmp_path / "build")
    versions = bundle.manifest.toolchain_versions
    assert any(key.startswith("toolchain-image:") for key in versions), versions
    project = export_project(
        bundle, tmp_path / "project", deps=tmp_path / "build" / "deps"
    ).project_dir
    (project / "caller.c").write_text(_CALLER)

    def run(*argv: str) -> str:
        done = subprocess.run(
            in_image(_IMAGE, list(argv), mounts=(project,)),
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, (done.returncode, done.stderr[-1500:])
        return done.stdout

    run("make", "-C", str(project))
    run(
        "aarch64-none-linux-gnu-gcc",
        "-Wall",
        "-Werror",
        f"-I{project / 'src'}",
        str(project / "caller.c"),
        "-o",
        str(project / "caller"),
        f"-L{project}",
        "-l:libacados_ocp_solver_x500.so",
        f"-Wl,-rpath,{project}",
        "-lm",
    )
    hover, near, far, failed, inverted = (
        [float(v) for v in line.split()]
        for line in run(str(project / "caller")).strip().splitlines()[-5:]
    )

    assert hover == pytest.approx([0, 0] + [769.5635] * 4, abs=1e-2)
    assert far == pytest.approx(near, abs=1e-6)
    assert max(far[2:]) < 700.0  # and it is a descent
    status, source, *speeds = failed
    assert status > 0 and source == 2  # X500_CONTROLLER_FALLBACK
    assert all(0.0 <= speed <= 1000.0 for speed in speeds)
    status, source, *speeds = inverted
    assert (status, source) == (-1, 2)  # no solve, the fallback
    assert all(0.0 <= speed <= 1000.0 for speed in speeds)
