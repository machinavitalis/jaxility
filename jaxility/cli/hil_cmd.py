# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility hil <robot> --target <host|pi5>``: step-locked HIL parity.

``--target pi5`` runs on the tethered board (``JAXILITY_HIL_SSH_HOST``); with
no board named and the Pi 5's toolchain image named
(``JAXILITY_TOOLCHAIN_IMAGE``), the controller built for the Pi 5 in the
image runs its closed loop in that image's container, and the report's
``where`` says it is the container's, not a Cortex-A76's.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_SUPPORTED_ROBOTS = ("cartpole",)
_SUPPORTED_TARGETS = ("host", "pi5")
_SSH_OPTS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=8")

HIL_FAMILY = "cortex-a76"
"""Tolerance family of the comparison: the Pi 5's. ``--target host`` runs the
same check on the host, as the stand-in for the on-silicon gate."""


_NO_SSH_HOST = (
    "target 'pi5' needs JAXILITY_HIL_SSH_HOST set to the tethered Pi "
    "(e.g. pi@raspberrypi.local), with acados installed on it "
    "(JAXILITY_HIL_ACADOS, default $HOME/acados on the Pi); or, off the board, "
    "JAXILITY_TOOLCHAIN_IMAGE naming a local image of the Pi 5's pinned "
    "compiler, whose container then runs the parity (not a Cortex-A76)."
)


def _pi5_image() -> str | None:
    """The toolchain image the Pi 5's build runs in, when no board is named
    and the image is (its compiler not on PATH); else ``None``."""
    from ..targets import PI5
    from ..toolchain_image import image_for

    if os.environ.get("JAXILITY_HIL_SSH_HOST"):
        return None
    return image_for(PI5.toolchain.name)


def _pi5_image_runner(root: Path, source: str, image: str):  # type: ignore[no-untyped-def]
    """The cartpole controller built for the Pi 5 in ``image`` (acados,
    blasfeo and hpipm from a copy of the acados source), its closed-loop HIL
    program linked against that build's shared object, run in the image's
    container: off the board, the container's numbers."""
    from ..acados_env import ensure_acados
    from ..bench import cartpole as cp
    from ..builder_cross import cross_build_for_target
    from ..builder_deps import build_cross_deps
    from ..hil import ContainerRunner, cross_build_controller_hil_binary
    from ..targets import PI5

    deps = build_cross_deps(
        target=PI5,
        acados_source_dir=ensure_acados(),
        build_dir=root / "deps-build",
        install_prefix=root / "deps",
    )
    cf, spec = cp.cartpole_spec()
    bundle = cross_build_for_target(
        dynamics=cf,
        spec=spec,
        target=PI5,
        source_attestation_handle=bytes.fromhex("34" * 32),
        work_dir=root / "pi5",
        deps=deps,
    )
    exe = cross_build_controller_hil_binary(bundle, deps=deps, source=source)
    return ContainerRunner(exe, image=image, target_family=PI5.family)


def _emit(payload: dict) -> None:
    print(json.dumps(payload), file=sys.stdout)


def _pi5_runner(gen_dir: Path, model_name: str, source: str):  # type: ignore[no-untyped-def]
    from ..errors import HILError
    from ..hil import build_controller_on_target

    host = os.environ.get("JAXILITY_HIL_SSH_HOST")
    if not host:
        raise HILError(_NO_SSH_HOST)
    acados = os.environ.get("JAXILITY_HIL_ACADOS")
    if not acados:
        probe = subprocess.run(
            ["ssh", *_SSH_OPTS, host, "echo $HOME/acados"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        acados = probe.stdout.strip() if probe.returncode == 0 else ""
    if not acados:
        raise HILError(
            "could not resolve the Pi's acados install; set JAXILITY_HIL_ACADOS."
        )
    return build_controller_on_target(
        host=host,
        generated_code_dir=gen_dir,
        model_name=model_name,
        source=source,
        source_name=f"{model_name}_hil_main.c",
        remote_dir="/tmp/jaxility-hil",
        remote_acados=acados,
    )


def run_hil_cmd(
    *,
    robot: str,
    target_name: str,
    n_steps: int,
    seed: int,
    work_dir: str | None,
) -> int:
    """Build the controller, run its HIL binary, compare with the host reference.

    Prints the :class:`~jaxility.hil.HILReport` as JSON. Exit codes: ``0``
    parity holds, ``2`` invalid arguments, ``20`` toolchain (acados, cc),
    ``30`` parity fails (the report names each quantity and its first
    violating step), ``60`` HIL transport error. A built bundle's directory
    in place of ``robot`` runs that build (:mod:`jaxility.cli.bundle_cmd`).
    """
    from .bundle_cmd import hil_bundle, is_bundle_path

    if robot not in _SUPPORTED_ROBOTS and is_bundle_path(robot):
        return hil_bundle(
            robot,
            target_name=target_name,
            n_steps=n_steps,
            seed=seed,
            work_dir=work_dir,
        )
    if robot not in _SUPPORTED_ROBOTS:
        _emit(
            {
                "ok": False,
                "reason": f"unknown robot {robot!r}; supported: "
                f"{', '.join(_SUPPORTED_ROBOTS)}, or a built bundle's directory",
            }
        )
        return 2
    if target_name not in _SUPPORTED_TARGETS:
        _emit(
            {
                "ok": False,
                "reason": f"unknown target {target_name!r}; hil supports "
                f"{', '.join(_SUPPORTED_TARGETS)}",
            }
        )
        return 2
    if n_steps < 1:
        _emit({"ok": False, "reason": "--steps must be >= 1"})
        return 2
    image = _pi5_image() if target_name == "pi5" else None
    if (
        target_name == "pi5"
        and not os.environ.get("JAXILITY_HIL_SSH_HOST")
        and image is None
    ):
        # Before minutes of build: the run reaches neither a board nor an image.
        _emit({"ok": False, "reason": _NO_SSH_HOST, "error": "HILError"})
        return 60

    from ..bench import cartpole as cp
    from ..errors import HILError, ToolchainError
    from ..hil import (
        CARTPOLE_LQR_SCHEMA,
        CARTPOLE_LQR_TRACE,
        LocalRunner,
        build_controller_hil_binary,
        generate_controller_hil_source,
        ocp_closed_loop_reference,
        run_hil,
    )

    with tempfile.TemporaryDirectory(prefix="jaxility-hil-") as tmp:
        root = Path(work_dir).expanduser() if work_dir else Path(tmp)
        try:
            bundle = cp.build_cartpole_controller(root / "build")
            gen_dir = bundle.shared_library_path.parent
            source = generate_controller_hil_source(
                model_name=cp.MODEL_NAME,
                nx=cp.NX,
                nu=cp.NU,
                trace=CARTPOLE_LQR_TRACE,
                initial_state=cp.INITIAL_STATE,
            )
            if target_name == "host":
                runner: object = LocalRunner(
                    build_controller_hil_binary(
                        generated_code_dir=gen_dir,
                        model_name=cp.MODEL_NAME,
                        source=source,
                        out_path=gen_dir / f"{cp.MODEL_NAME}_hil",
                    )
                )
            elif image is not None:
                runner = _pi5_image_runner(root, source, image)
            else:
                runner = _pi5_runner(gen_dir, cp.MODEL_NAME, source)
            reference = ocp_closed_loop_reference(
                bundle.solver,
                cp.cartpole_dynamics,
                initial_state=cp.INITIAL_STATE,
                plant_dt=cp.PLANT_DT,
                n_steps=n_steps,
                seed=seed,
            )
            report = run_hil(
                reference,
                runner,  # type: ignore[arg-type]
                target_family=HIL_FAMILY,
                dtype="float64",
                schema=CARTPOLE_LQR_SCHEMA,
                n_steps=n_steps,
                seed=seed,
            )
        except ToolchainError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "ToolchainError"})
            return 20
        except HILError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "HILError"})
            return 60
    print(report.model_dump_json(), file=sys.stdout)
    return 0 if report.passed else 30


__all__ = ["HIL_FAMILY", "run_hil_cmd"]
