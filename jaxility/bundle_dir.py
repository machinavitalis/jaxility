# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""A build directory, described: what ``jaxility hil`` and ``jaxility bench`` read.

``jaxility build`` (:func:`jaxility.api.build_spec`) and
:func:`jaxility.build_function` write ``bundle.json`` beside the manifest: the
lane (an OCP controller, or a fixed-law function), the target, the sizes a run
needs, and the files it reads, each by its path in the directory. The
controller's dynamics (an OCP's) or the function itself is saved in CasADi's
own format beside it, so a host reference needs no source code.

:func:`read_bundle` reads a directory back and refuses, by name, what it
lacks: no ``bundle.json``, a file the description names that is gone, or a
lane or target a command does not take.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .errors import JaxilityError

BUNDLE_FILENAME = "bundle.json"
BUNDLE_SCHEMA_V0 = 0


class BundleError(JaxilityError):
    """A build directory lacks what a command needs; the message names it."""


class BundleDescription(BaseModel):
    """What a build directory holds (``bundle.json``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["jaxility.bundle"] = "jaxility.bundle"
    schema_version: int = Field(default=BUNDLE_SCHEMA_V0, ge=0)
    lane: Literal["ocp", "function"]
    name: str
    """The OCP's model name, or the function's."""
    target: str
    """The target profile it was built for."""
    files: dict[str, str]
    """Role -> path relative to the directory."""
    initial_state: list[float] | None = None
    """The OCP's pinned start, or a fed-back step's initial state."""
    period_s: float | None = None
    """The OCP's shooting interval, or a step's period."""
    nx: int | None = None
    nu: int | None = None
    horizon_steps: int | None = None
    input_shapes: list[list[int]] | None = None
    output_shapes: list[list[int]] | None = None
    param_names: list[str] = Field(default_factory=list)
    param_values: list[list[float]] = Field(default_factory=list)
    """A step's parameters, each flattened, at the values it was built with."""


def _relative(path: Path, root: Path) -> str:
    return str(Path(path).resolve().relative_to(root.resolve()))


def describe_ocp_build(
    bundle: Any, dynamics: Any, spec: Any, out: Path, *, deps_dir: Path | None
) -> Path:
    """Write ``bundle.json`` and ``dynamics.casadi`` for an OCP build in ``out``."""
    out = Path(out)
    dynamics.fn.save(str(out / "dynamics.casadi"))
    gen = out / "c_generated_code"
    files = {
        "manifest": "manifest.json",
        "generated_code": _relative(gen, out),
        "solver_json": f"{spec.name}.json",
        "dynamics": "dynamics.casadi",
        "library": _relative(bundle.shared_library_path, out),
    }
    if deps_dir is not None:
        files["deps"] = _relative(deps_dir, out)
    description = BundleDescription(
        lane="ocp",
        name=spec.name,
        target=bundle.target.name,
        files=files,
        initial_state=[float(v) for v in spec.initial_state],
        period_s=spec.time_horizon_s / spec.horizon_steps,
        nx=len(spec.initial_state),
        nu=len(spec.input_cost),
        horizon_steps=spec.horizon_steps,
    )
    path = out / BUNDLE_FILENAME
    path.write_text(description.model_dump_json(indent=2) + "\n")
    return path


def describe_function_build(build: Any, out: Path) -> Path:
    """Write ``bundle.json`` and ``<name>.casadi`` for a function build in ``out``."""
    from .lowering import DiscreteStep

    out = Path(out)
    cf = build.function
    cf.fn.save(str(out / f"{cf.name}.casadi"))
    step = build.source if isinstance(build.source, DiscreteStep) else None
    description = BundleDescription(
        lane="function",
        name=cf.name,
        target=build.target.name,
        files={
            "manifest": _relative(build.manifest_path, out),
            "function": f"{cf.name}.casadi",
            "c": _relative(build.c_path, out),
            "artifact": _relative(build.artifact_path, out),
        },
        initial_state=(
            None
            if step is None
            else [float(v) for v in np.asarray(step.initial_state).ravel()]
        ),
        period_s=None if step is None or step.period is None else float(step.period),
        input_shapes=[list(s) for s in cf.input_shapes],
        output_shapes=[list(s) for s in cf.output_shapes],
        param_names=[] if step is None else list(step.param_names),
        param_values=(
            []
            if step is None
            else [[float(v) for v in np.asarray(p).ravel()] for p in step.param_values]
        ),
    )
    path = out / BUNDLE_FILENAME
    path.write_text(description.model_dump_json(indent=2) + "\n")
    return path


@dataclass(frozen=True)
class BuildDirectory:
    """A build directory read back: its description and where it is."""

    root: Path
    description: BundleDescription

    def file(self, role: str) -> Path:
        """The file the description names for ``role``; refused by name when
        the description names none or it is gone."""
        name = self.description.files.get(role)
        if name is None:
            raise BundleError(
                f"{self.root} names no {role!r} file in {BUNDLE_FILENAME}: a "
                f"{self.description.lane} build for {self.description.target} has "
                f"{', '.join(sorted(self.description.files))}"
            )
        path = self.root / name
        if not path.exists():
            raise BundleError(f"{self.root} lacks {name} (its {role}); rebuild it")
        return path

    @property
    def target(self) -> Any:
        from .targets import resolve_target

        return resolve_target(self.description.target)

    def manifest(self) -> Any:
        from .manifest import Manifest

        return Manifest.model_validate_json(self.file("manifest").read_text())

    def dynamics(self) -> Any:
        """The OCP's dynamics, as the build saved them: ``f(x, u) -> dx/dt``."""
        import casadi

        fn = casadi.Function.load(str(self.file("dynamics")))

        def f(x: Any, u: Any) -> np.ndarray:
            return np.asarray(
                fn(np.asarray(x), np.asarray(u)), dtype=np.float64
            ).reshape(-1)

        return f

    def ocp_solver(self) -> Any:
        """The build's host-compiled acados solver, loaded from its JSON (no
        generation, no build). For a Cortex-A build it is the host-side solver
        acados compiled from the same generated C."""
        from acados_template import AcadosOcpSolver

        from .acados_env import ensure_acados

        ensure_acados(need_renderer=False)
        spec = json.loads(self.file("solver_json").read_text())
        spec["code_gen_opts"]["code_export_directory"] = str(
            self.file("generated_code").resolve()
        )
        # acados reads the export directory from the JSON: point it here, so a
        # directory that moved since its build still loads its own code.
        moved = (
            Path(tempfile.mkdtemp(prefix="jaxility-bundle-"))
            / self.file("solver_json").name
        )
        moved.write_text(json.dumps(spec))
        return AcadosOcpSolver(
            None, json_file=str(moved), generate=False, build=False, verbose=False
        )

    def cross_bundle(self) -> Any:
        """What :func:`~jaxility.hil.cross_build_controller_hil_binary` reads of
        a Cortex-A OCP build: its shared object, manifest and target."""
        return SimpleNamespace(
            shared_library_path=self.file("library"),
            manifest=self.manifest(),
            target=self.target,
        )

    def function_build(self) -> Any:
        """The function build, read back as a :class:`~jaxility.FunctionBuild`."""
        import casadi

        from .builder_function import FunctionBuild
        from .lowering import CasadiFunction, DiscreteStep
        from .manifest import Artifact

        d = self.description
        fn = casadi.Function.load(str(self.file("function")))
        sx_in = tuple(fn.sx_in())
        cf = CasadiFunction(
            name=d.name,
            fn=fn,
            input_shapes=tuple(tuple(s) for s in d.input_shapes or ()),
            output_shapes=tuple(tuple(s) for s in d.output_shapes or ()),
            primitives_used=frozenset(),
            sx_inputs=sx_in,
            sx_outputs=tuple(fn.call(list(sx_in))),
        )
        step = None
        if d.initial_state is not None:
            shapes = cf.input_shapes
            n_params = len(d.param_names)
            step = DiscreteStep(
                fn=lambda *args: tuple(cf(*args)),
                in_shapes=shapes,
                initial_state=np.asarray(d.initial_state).reshape(shapes[0]),
                unravel=lambda x: x,
                period=d.period_s,
                param_names=tuple(d.param_names),
                param_values=tuple(
                    np.asarray(v).reshape(s)
                    for v, s in zip(d.param_values, shapes[len(shapes) - n_params :])
                ),
            )
        artifact_path = self.file("artifact")
        manifest = self.manifest()
        return FunctionBuild(
            function=cf,
            target=self.target,
            c_path=self.file("c"),
            artifact_path=artifact_path,
            artifact=Artifact.build(
                payload=artifact_path.read_bytes(),
                source_manifest_hash=manifest.content_hash(),
                target_profile_hash=manifest.target_profile_hash,
            ),
            manifest=manifest,
            manifest_path=self.file("manifest"),
            source=step,
        )


def read_bundle(path: Path | str) -> BuildDirectory:
    """Read a build directory's ``bundle.json``; refused by name when it is
    not one."""
    root = Path(path).expanduser()
    if not root.is_dir():
        raise BundleError(f"{root} is not a directory")
    described = root / BUNDLE_FILENAME
    if not described.is_file():
        raise BundleError(
            f"{root} has no {BUNDLE_FILENAME}: it is not a jaxility build directory "
            "(`jaxility build` and jaxility.build_function write one)"
        )
    try:
        description = BundleDescription.model_validate_json(described.read_text())
    except ValueError as exc:
        raise BundleError(f"{described} cannot be read: {exc}") from None
    return BuildDirectory(root=root.resolve(), description=description)


def ocp_trace(nx: int, nu: int) -> tuple[Any, ...]:
    """The HIL trace of an OCP build: the first half of the state (rounded up)
    as positions, the rest as velocities, the control as torque."""
    from .hil import TraceQuantity

    half = (nx + 1) // 2
    trace = [TraceQuantity("joint_position", "x", 0, half)]
    if nx > half:
        trace.append(TraceQuantity("joint_velocity", "x", half, nx - half))
    trace.append(TraceQuantity("actuator_torque", "u", 0, nu))
    return tuple(trace)


def trace_schema(trace: Sequence[Any]) -> Any:
    from .hil import StateSchema

    return StateSchema(quantities=tuple((q.name, (q.length,)) for q in trace))


__all__ = [
    "BUNDLE_FILENAME",
    "BuildDirectory",
    "BundleDescription",
    "BundleError",
    "describe_function_build",
    "describe_ocp_build",
    "ocp_trace",
    "read_bundle",
    "trace_schema",
]
