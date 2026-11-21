# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility hil <dir>`` and ``jaxility bench <dir>``: a built bundle's directory.

The directory a build wrote (``bundle.json``, :mod:`jaxility.bundle_dir`):

* an OCP controller's (``jaxility build``): ``hil`` runs its closed loop (the
  controller and the acados sim plant the build generated) and compares it
  with the host closed loop of the build's own solver and dynamics; ``bench``
  times its solve;
* a fixed law's (:func:`jaxility.build_function`): ``hil`` steps the built C
  over a seeded input sequence, its state fed back, against the function the
  build saved; ``bench`` times its step (:func:`jaxility.bench_step`).

``--target`` must be the build's: ``host`` for a host build, ``pi5`` for a Pi
5 build, which runs on the tethered board (``JAXILITY_HIL_SSH_HOST``) or, with
none named and the toolchain image named (``JAXILITY_TOOLCHAIN_IMAGE``), in
that image's container, said to be the container's, not a Cortex-A76's. What
the directory lacks is refused by name (exit ``2``).
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HIL_FAMILY = "cortex-a76"
"""The comparison's tolerance family: the Pi 5's (as ``jaxility hil cartpole``)."""


def is_bundle_path(robot: str) -> bool:
    """A directory (or a path) rather than a zoo robot's name."""
    return os.sep in robot or Path(robot).expanduser().is_dir()


def _emit(payload: dict) -> None:
    print(json.dumps(payload), file=sys.stdout)


def _check_target(built: Any, target_name: str) -> None:
    from ..bundle_dir import BundleError
    from ..targets import is_host

    built_for = built.target
    wanted_host = target_name == "host"
    if (wanted_host and is_host(built_for)) or (built_for.name == target_name):
        return
    raise BundleError(
        f"{built.root} was built for {built_for.name}; --target {target_name} needs "
        f"a {target_name} build of it (jaxility build --target {target_name})"
    )


def _pi5_image() -> str | None:
    from .hil_cmd import _pi5_image as image

    return image()


def _no_board_nor_image() -> Any:
    from ..errors import HILError
    from .hil_cmd import _NO_SSH_HOST

    return HILError(_NO_SSH_HOST)


def _ocp_runner(
    built: Any, target_name: str, source: str, work: Path, what: str
) -> Any:
    """The runner of an OCP build's generated program ``source`` (HIL or bench)."""
    from ..hil import (
        ContainerRunner,
        LocalRunner,
        build_controller_hil_binary,
        cross_build_controller_hil_binary,
    )

    d = built.description
    gen = built.file("generated_code")
    if target_name == "host":
        return LocalRunner(
            build_controller_hil_binary(
                generated_code_dir=gen,
                model_name=d.name,
                source=source,
                out_path=work / f"{d.name}_{what}",
            )
        )
    image = _pi5_image()
    if image is not None:
        exe = cross_build_controller_hil_binary(
            built.cross_bundle(),
            deps=built.file("deps"),
            source=source,
            generated_code_dir=gen,
            out_dir=work / what,
        )
        return ContainerRunner(exe, image=image, target_family=built.target.family)
    if not os.environ.get("JAXILITY_HIL_SSH_HOST"):
        raise _no_board_nor_image()
    from .hil_cmd import _pi5_runner

    return _pi5_runner(gen, d.name, source)


def _hil_ocp(built: Any, target_name: str, n_steps: int, seed: int, work: Path) -> Any:
    from ..bundle_dir import ocp_trace, trace_schema
    from ..hil import generate_controller_hil_source, ocp_closed_loop_reference, run_hil

    d = built.description
    assert d.nx is not None and d.nu is not None and d.initial_state is not None
    trace = ocp_trace(d.nx, d.nu)
    dynamics = built.dynamics()
    source = generate_controller_hil_source(
        model_name=d.name,
        nx=d.nx,
        nu=d.nu,
        trace=trace,
        initial_state=tuple(d.initial_state),
    )
    runner = _ocp_runner(built, target_name, source, work, "hil")
    reference = ocp_closed_loop_reference(
        built.ocp_solver(),
        dynamics,
        initial_state=d.initial_state,
        plant_dt=float(d.period_s or 0.0),
        n_steps=n_steps,
        seed=seed,
        trace=trace,
    )
    return run_hil(
        reference,
        runner,
        target_family=HIL_FAMILY,
        dtype="float64",
        schema=trace_schema(trace),
        n_steps=n_steps,
        seed=seed,
    )


def _hil_function(
    built: Any, target_name: str, n_steps: int, seed: int, work: Path
) -> Any:
    """The built step against the step the build saved, over a seeded input
    sequence, the state fed back and the parameters at their values."""
    from ..bundle_dir import BundleError
    from ..hil import HILReport
    from ..testing import compare, lookup_tolerance

    d = built.description
    if d.initial_state is None:
        raise BundleError(
            f"{d.name} in {built.root} is a function with no state fed back: hil "
            "steps a controller (a discrete_step build); jaxility bench times it"
        )
    build = built.function_build()
    image = None
    if target_name != "host":
        image = _pi5_image()
        if image is None:
            raise BundleError(
                f"{d.name} is a {d.target} build of a fixed law: off the board it "
                "steps in the toolchain image (JAXILITY_TOOLCHAIN_IMAGE), which is "
                "not named; on the board it is not wired"
            )
    shapes = build.function.input_shapes
    n_params = len(d.param_names)
    params = tuple(build.source.param_values)
    free = shapes[1 : len(shapes) - n_params]
    rng = np.random.default_rng(seed)
    samples = [
        tuple(
            rng.standard_normal(s) if s else float(rng.standard_normal()) for s in free
        )
        + params
        for _ in range(n_steps)
    ]
    states, outputs = build.run_steps(
        build.source.initial_state, samples, work_dir=work
    )
    state = np.asarray(build.source.initial_state, dtype=np.float64)
    ref_states = [state]
    ref_outs: list[list[np.ndarray]] = [[] for _ in build.function.output_shapes[1:]]
    for sample in samples:
        result = build.function(state, *sample)
        state = np.asarray(result[0], dtype=np.float64)
        ref_states.append(state)
        for k, value in enumerate(result[1:]):
            ref_outs[k].append(np.asarray(value))

    def _trajectory(st: Any, outs: Any) -> dict[str, np.ndarray]:
        traj = {"state": np.asarray(st, dtype=np.float64).reshape(len(st), -1)[1:]}
        for k, o in enumerate(outs):
            traj[f"output_{k}"] = np.asarray(o, dtype=np.float64).reshape(n_steps, -1)
        return traj

    row = lookup_tolerance(HIL_FAMILY, "float64", "joint_position")
    reference, candidate = (
        _trajectory(ref_states, ref_outs),
        _trajectory(states, outputs),
    )
    equivalence = compare(
        reference,
        candidate,
        target_family=HIL_FAMILY,
        dtype="float64",
        tolerances={q: row for q in reference},
    )
    where = None
    label = f"local:{build.artifact_path.name}"
    if image is not None:
        from ..toolchain_image import image_platform

        label = f"container:{image}"
        where = (
            f"the {image} image's {image_platform(image)} container on this build "
            f"host, not a {built.target.family}"
        )
    return HILReport(
        runner_label=label,
        where=where,
        n_steps=n_steps,
        seed=seed,
        equivalence=equivalence,
    )


def hil_bundle(
    path: str, *, target_name: str, n_steps: int, seed: int, work_dir: str | None
) -> int:
    """``jaxility hil <dir>``: exit ``0`` parity, ``2`` what the directory lacks,
    ``20`` toolchain, ``30`` parity fails, ``60`` HIL transport."""
    from ..bundle_dir import BundleError, read_bundle
    from ..errors import HILError, ToolchainError

    with tempfile.TemporaryDirectory(prefix="jaxility-hil-") as tmp:
        work = Path(work_dir).expanduser() if work_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        try:
            built = read_bundle(path)
            _check_target(built, target_name)
            if built.description.lane == "ocp":
                report = _hil_ocp(built, target_name, n_steps, seed, work)
            else:
                report = _hil_function(built, target_name, n_steps, seed, work)
        except BundleError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "BundleError"})
            return 2
        except ToolchainError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "ToolchainError"})
            return 20
        except HILError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "HILError"})
            return 60
    print(report.model_dump_json(), file=sys.stdout)
    return 0 if report.passed else 30


def bench_bundle(
    path: str,
    *,
    target_name: str,
    n_cycles: int,
    n_warmup: int,
    seed: int,
    out: str | None,
) -> int:
    """``jaxility bench <dir>``: exit ``0`` timed, ``2`` what the directory
    lacks, ``1`` a benchmark failure."""
    from ..bench import bench_step
    from ..bench.controller_bench import (
        generate_controller_bench_source,
        run_controller_bench,
    )
    from ..bundle_dir import BundleError, read_bundle
    from ..errors import JaxilityError

    with tempfile.TemporaryDirectory(prefix="jaxility-bench-") as tmp:
        work = Path(tmp)
        try:
            built = read_bundle(path)
            _check_target(built, target_name)
            d = built.description
            if d.lane == "ocp":
                assert d.nx is not None and d.nu is not None and d.initial_state
                source = generate_controller_bench_source(
                    model_name=d.name,
                    nx=d.nx,
                    nu=d.nu,
                    initial_state=tuple(d.initial_state),
                    n_warmup=n_warmup,
                )
                runner = _ocp_runner(built, target_name, source, work, "bench")
                record = run_controller_bench(
                    runner,
                    robot=d.name,
                    target_family=built.target.family,
                    target_name=built.target.name,
                    n_cycles=n_cycles,
                    n_warmup=n_warmup,
                    seed=seed,
                    source_manifest_hash=built.manifest().content_hash().hex(),
                )
            else:
                passes = 5
                record = bench_step(
                    built.function_build(),
                    n_steps=max(1, math.ceil(n_cycles / passes)),
                    passes=passes,
                    n_warmup=n_warmup,
                    work_dir=work,
                )
        except BundleError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        except JaxilityError as exc:
            print(f"benchmark failed: {exc}", file=sys.stderr)
            return 1
    payload = record.model_dump_json(indent=2)
    if out is not None:
        Path(out).expanduser().write_text(payload + "\n")
    else:
        print(payload, file=sys.stdout)
    return 0


__all__ = ["bench_bundle", "hil_bundle", "is_bundle_path"]
