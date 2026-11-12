# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Build a lowered function's C for a target, with its manifest.

The fixed-law lane (a control law that needs no acados runtime: a PI, a
discrete LQR gain, a :func:`~jaxility.lowering.discrete_step` controller)
lowers through :func:`~jaxility.lowering.translate` to a CasADi function whose
generated C includes only ``<math.h>``. :func:`build_function` takes that
function to a built artifact in one call:

1. CasADi writes ``<name>.c`` (and ``<name>.h``) into ``out_dir`` (no change of
   working directory);
2. the target's compiler builds it: the host compiler into a shared library;
   a Cortex-A target's pinned Arm GNU toolchain into a shared object; a
   bare-metal target's into a relocatable object (both through
   :func:`plan_cross_compile`, so the flags are the family's);
3. a manifest binds the source handle, the detected compiler version, CasADi's
   version, the target profile and the artifact's BLAKE3, and is written as
   ``manifest.json`` beside the artifact for ``jaxility verify``.

On the host, :meth:`FunctionBuild.load` returns a :class:`HostFunction`: the
compiled C, loaded with ``casadi.external``, callable like the
:class:`~jaxility.lowering.CasadiFunction` it came from, with
:meth:`HostFunction.run_steps` to step a ``step(state, *inputs)`` controller
over an input sequence. :func:`build_host` is the one-call form.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import blake3
import numpy as np

from .errors import TargetError, ToolchainError
from .lowering import CasadiFunction, DiscreteStep, translate
from .manifest import SCHEMA_VERSION_V0, Artifact, BuildLogEntry, Manifest
from .targets import Target
from .targets.registry import is_bare_metal, is_host, is_mock, resolve_target

DEFAULT_HANDLE = bytes(32)
"""The chain anchor when the caller supplies none: 32 zero bytes, which a
verifier reads as "no upstream source"."""

HOST_CFLAGS = ("-O2", "-std=c99", "-fPIC", "-shared")


def _as_casadi(
    fn: Any,
    *,
    in_shapes: tuple[tuple[int, ...], ...] | None,
    name: str | None,
    target_family: str,
) -> CasadiFunction:
    if isinstance(fn, CasadiFunction):
        return fn
    if isinstance(fn, DiscreteStep):
        return translate(
            fn.fn,
            in_shapes=fn.in_shapes,
            target_family=target_family,
            name=name or "step",
        )
    if in_shapes is None:
        raise TargetError(
            "build_function needs in_shapes for a JAX function (or pass a "
            "CasadiFunction from translate(), or a DiscreteStep)."
        )
    return translate(
        fn, in_shapes=in_shapes, target_family=target_family, name=name or "f"
    )


def generate_c(cf: CasadiFunction, out_dir: Path) -> Path:
    """Write ``cf``'s CasADi C (``<name>.c`` and ``<name>.h``) into ``out_dir``."""
    import casadi

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = casadi.CodeGenerator(f"{cf.name}.c", {"with_header": True})
    gen.add(cf.fn)
    gen.generate(f"{out_dir}/")
    return out_dir / f"{cf.name}.c"


def _host_compiler_version(target: Target) -> str:
    binary = target.toolchain.detect_command[0]
    if shutil.which(binary) is None:
        raise ToolchainError(
            f"host compiler {binary!r} not found on PATH (target {target.name!r}). "
            f"Install it ({target.toolchain.download_url})."
        )
    done = subprocess.run(
        list(target.toolchain.detect_command),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    match = re.search(target.toolchain.version_regex, done.stdout + done.stderr)
    if match is None:
        raise ToolchainError(
            f"{binary!r} ran but its version did not match "
            f"{target.toolchain.version_regex!r}"
        )
    return match.group(1) if match.groups() else match.group(0)


@dataclass(frozen=True)
class HostFunction:
    """A lowered function's C, compiled for the host and loaded.

    Call it like the :class:`~jaxility.lowering.CasadiFunction` it was built
    from: numeric inputs in, a list of arrays in the JAX output shapes out.
    """

    name: str
    library_path: Path
    c_path: Path
    input_shapes: tuple[tuple[int, ...], ...]
    output_shapes: tuple[tuple[int, ...], ...]
    fn: Any
    """The ``casadi.external`` function over :attr:`library_path`."""

    def __call__(self, *args: Any) -> list[np.ndarray]:
        raw = self.fn(*args)
        if not isinstance(raw, (list, tuple)):
            raw = [raw]
        return [
            np.asarray(value).reshape(shape)
            for value, shape in zip(raw, self.output_shapes)
        ]

    def run_steps(
        self, initial_state: Any, inputs: Sequence[Any] | np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Step a ``step(state, *inputs) -> (next_state, *outputs)`` function.

        ``inputs`` holds one entry per sample: a tuple of the step's inputs
        after the state, or a single value when it takes one. Returns the
        states visited (``(n + 1, *state_shape)``, starting with
        ``initial_state``) and each output stacked over the samples
        (``(n, *output_shape)``).
        """
        state = np.asarray(initial_state, dtype=np.float64)
        states = [state]
        outs: list[list[np.ndarray]] = [[] for _ in self.output_shapes[1:]]
        for sample in inputs:
            args = sample if isinstance(sample, tuple) else (sample,)
            result = self(state, *args)
            state = np.asarray(result[0], dtype=np.float64)
            states.append(state)
            for k, value in enumerate(result[1:]):
                outs[k].append(value)
        return np.stack(states), [np.stack(o) for o in outs]


@dataclass(frozen=True)
class FunctionBuild:
    """A lowered function built for a target (see :func:`build_function`)."""

    function: CasadiFunction
    target: Target
    c_path: Path
    artifact_path: Path
    artifact: Artifact
    manifest: Manifest
    manifest_path: Path

    def load(self) -> HostFunction:
        """Load the compiled C (host builds only).

        Raises
        ------
        TargetError
            The artifact was built for another target.
        """
        import casadi

        if not is_host(self.target):
            raise TargetError(
                f"{self.target.name!r} artifacts do not run on this host; "
                "load() takes a host build."
            )
        return HostFunction(
            name=self.function.name,
            library_path=self.artifact_path,
            c_path=self.c_path,
            input_shapes=self.function.input_shapes,
            output_shapes=self.function.output_shapes,
            fn=casadi.external(self.function.name, str(self.artifact_path)),
        )


def build_function(
    fn: CasadiFunction | DiscreteStep | Callable[..., Any],
    *,
    target: str | Target = "host",
    out_dir: Path | str,
    in_shapes: tuple[tuple[int, ...], ...] | None = None,
    name: str | None = None,
    source_attestation_handle: bytes = DEFAULT_HANDLE,
    build_timestamp_utc: int | None = None,
    extra_toolchain_versions: dict[str, str] | None = None,
    timeout_s: float = 120.0,
) -> FunctionBuild:
    """Generate, compile and attest a lowered function for ``target``.

    Args
    ----
    fn
        A :class:`~jaxility.lowering.CasadiFunction`, a
        :class:`~jaxility.lowering.DiscreteStep`, or a JAX function (then
        ``in_shapes`` is required); the last two are translated for the
        target's family.
    target
        ``"host"`` (or a host target), a Cortex-A target (``"pi5"``: a
        shared object) or a bare-metal one (``"cortex-m4"``: an object file).
    out_dir
        Directory for the C, the artifact and ``manifest.json``.
    in_shapes, name
        For a JAX function or a step: the input shapes and the C function's
        name.
    source_attestation_handle
        The chain anchor (a source's BLAKE3); 32 zero bytes when omitted.
    build_timestamp_utc
        Manifest timestamp override (excluded from the content hash).
    extra_toolchain_versions
        Entries merged into the manifest's ``toolchain_versions`` (a fixed-
        point format, a static-check result, ...).
    timeout_s
        Compiler timeout.

    Returns
    -------
    FunctionBuild

    Raises
    ------
    ToolchainError
        The target's compiler is missing (the message names the pinned
        version and where to get it) or the compile fails.
    TargetError
        A mock target, or a JAX function without ``in_shapes``.
    CoverageError
        The function does not lower.
    """
    from .builder_cross import (
        execute_cross_compile,
        plan_cross_compile,
        verify_toolchain_installed,
    )
    from .manifest.toolchain_detect import detect_casadi_version

    resolved = resolve_target(target)
    if is_mock(resolved):
        raise TargetError(f"{resolved.name!r} is a mock profile; it builds nothing.")
    cf = _as_casadi(fn, in_shapes=in_shapes, name=name, target_family=resolved.family)
    out = Path(out_dir)
    if is_host(resolved):
        version = _host_compiler_version(resolved)
    else:
        version = verify_toolchain_installed(resolved)
    c_path = generate_c(cf, out)

    if is_host(resolved):
        ext = "dylib" if sys.platform == "darwin" else "so"
        artifact_path = out / f"lib{cf.name}.{ext}"
        argv = [
            resolved.toolchain.detect_command[0],
            *HOST_CFLAGS,
            str(c_path),
            "-o",
            str(artifact_path),
            "-lm",
        ]
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout_s, check=False
        )
        if done.returncode != 0:
            raise ToolchainError(
                f"host compile of {c_path.name} failed ({done.returncode}):\n"
                f"{done.stderr[-2000:]}"
            )
        flags = " ".join(HOST_CFLAGS)
    else:
        suffix = ".o" if is_bare_metal(resolved) else ".so"
        stem = cf.name if is_bare_metal(resolved) else f"lib{cf.name}"
        plan = plan_cross_compile(
            target=resolved,
            c_source_dir=out,
            output_path=out / f"{stem}{suffix}",
            model_name=cf.name,
        )
        artifact_path = execute_cross_compile(plan, timeout_s=timeout_s)
        flags = " ".join(plan.compiler_argv[1:])
        flags = flags.replace(str(out) + "/", "")

    payload = artifact_path.read_bytes()
    toolchain_versions = {
        resolved.toolchain.name: version,
        "casadi": detect_casadi_version(),
        **(extra_toolchain_versions or {}),
    }
    manifest = Manifest(
        schema_version=SCHEMA_VERSION_V0,
        source_attestation_handle=source_attestation_handle,
        toolchain_versions=toolchain_versions,
        target_profile_hash=resolved.hash,
        artifact_content_hash=blake3.blake3(payload).digest(),
        build_timestamp_utc=(
            build_timestamp_utc
            if build_timestamp_utc is not None
            else int(time.time() * 1_000_000)
        ),
    )
    log = (
        BuildLogEntry(
            offset_us=0,
            stage="compile",
            level="info",
            message=f"built {cf.name} for {resolved.name} with "
            f"{resolved.toolchain.name} {version}",
            detail={"flags": flags, "c_source": c_path.name},
        ),
    )
    artifact = Artifact.build(
        payload=payload,
        source_manifest_hash=manifest.content_hash(),
        target_profile_hash=resolved.hash,
        build_log=log,
    )
    manifest_path = out / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n")
    return FunctionBuild(
        function=cf,
        target=resolved,
        c_path=c_path,
        artifact_path=artifact_path,
        artifact=artifact,
        manifest=manifest,
        manifest_path=manifest_path,
    )


def build_host(
    fn: CasadiFunction | DiscreteStep | Callable[..., Any],
    *,
    work_dir: Path | str,
    in_shapes: tuple[tuple[int, ...], ...] | None = None,
    name: str | None = None,
) -> HostFunction:
    """Build a lowered function's C for the host and return it as a callable.

    The one-call form of ``build_function(fn, target="host", ...).load()``.
    """
    return build_function(
        fn, target="host", out_dir=work_dir, in_shapes=in_shapes, name=name
    ).load()


__all__ = [
    "DEFAULT_HANDLE",
    "FunctionBuild",
    "HostFunction",
    "build_function",
    "build_host",
    "generate_c",
]
