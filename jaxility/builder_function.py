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
2. the target's compiler builds it: the host compiler into a shared library
   that names itself by ``@rpath`` (its ``SONAME`` on Linux) rather than by
   the path it was written to, so its bytes do not depend on ``out_dir``;
   a Cortex-A target's pinned Arm GNU toolchain into a shared object; a
   bare-metal target's into a relocatable object (both through
   :func:`plan_cross_compile`, so the flags are the family's);
3. a manifest binds the source handle, the detected compiler version, CasADi's
   version, the target profile and the artifact's BLAKE3, and is written as
   ``manifest.json`` beside the artifact for ``jaxility verify``; ``bundle.json``
   and the function in CasADi's format (``<name>.casadi``) describe the
   directory for ``jaxility hil`` and ``jaxility bench``
   (:mod:`jaxility.bundle_dir`).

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
from collections.abc import Callable, Mapping, Sequence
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
    max_iterations: int | None = None,
) -> CasadiFunction:
    if isinstance(fn, CasadiFunction):
        return fn
    if isinstance(fn, DiscreteStep):
        return translate(
            fn.fn,
            in_shapes=fn.in_shapes,
            target_family=target_family,
            name=name or "step",
            max_iterations=max_iterations,
        )
    if in_shapes is None:
        raise TargetError(
            "build_function needs in_shapes for a JAX function (or pass a "
            "CasadiFunction from translate(), or a DiscreteStep)."
        )
    # A fixed law built as plain C: the step lane, whose branches lower.
    return translate(
        fn,
        in_shapes=in_shapes,
        target_family=target_family,
        name=name or "f",
        lane="step",
        max_iterations=max_iterations,
    )


_CASE_RETURN = re.compile(r"^(\s*case \d+:) return (.+);$")


def _stacked_cases(c_source: str) -> str:
    """``c_source`` with each run of consecutive ``case N: return X;`` lines
    that return the same ``X`` written as stacked labels over one return.

    CasADi writes one case per port, so ports with the same sparsity return
    the same pattern from consecutive cases, which clang-tidy reports as
    cloned branches. Each label keeps its line, so findings keep theirs.
    """
    lines = c_source.split("\n")
    for i in range(len(lines) - 1):
        this, after = _CASE_RETURN.match(lines[i]), _CASE_RETURN.match(lines[i + 1])
        if this and after and this.group(2) == after.group(2):
            lines[i] = this.group(1)
    return "\n".join(lines)


def generate_c(cf: CasadiFunction, out_dir: Path) -> Path:
    """Write ``cf``'s CasADi C (``<name>.c`` and ``<name>.h``) into ``out_dir``."""
    import casadi

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = casadi.CodeGenerator(f"{cf.name}.c", {"with_header": True})
    gen.add(cf.fn)
    gen.generate(f"{out_dir}/")
    c_path = out_dir / f"{cf.name}.c"
    c_path.write_text(_stacked_cases(c_path.read_text()))
    return c_path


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
    static_check: Any = None
    """The :class:`~jaxility.lowering.StaticCheckReport`, when one ran."""
    source: Any = None
    """The :class:`~jaxility.lowering.DiscreteStep` it was built from, when it
    was given one, to trace the code to its blocks."""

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

    def run_steps(
        self,
        initial_state: Any,
        inputs: Sequence[Any] | np.ndarray,
        *,
        work_dir: Path | str | None = None,
        timeout_s: float = 120.0,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Step the built C over ``inputs``, the state fed back.

        A host build steps through :meth:`load` (:meth:`HostFunction.run_steps`).
        A Cortex-A build whose compiler runs from a local toolchain image
        (``JAXILITY_TOOLCHAIN_IMAGE``) steps in that image
        (:func:`jaxility.stepping.run_steps_in_image`): the same bytes on an
        arm64 Linux container on this machine, not the target. Either way
        the result is the states visited and each output stacked over the
        samples; ``work_dir`` keeps the image run's program and files.

        Raises
        ------
        TargetError
            A build for a target that only runs there (a bare-metal object,
            or a Cortex-A build with its compiler on ``PATH``).
        """
        if is_host(self.target):
            return self.load().run_steps(initial_state, inputs)
        from .stepping import run_steps_in_image

        return run_steps_in_image(
            self, initial_state, inputs, work_dir=work_dir, timeout_s=timeout_s
        )


def _host_library_name(name: str) -> str:
    """The host library's file name: ``lib<name>.dylib`` or ``lib<name>.so``."""
    return f"lib{name}.dylib" if sys.platform == "darwin" else f"lib{name}.so"


def _host_library_id(name: str) -> str:
    """The linker flag that names the library by itself, not by its path.

    Left alone, macOS' linker records the output path as the library's install
    name, so the bytes (and the manifest's artifact hash) would depend on the
    build directory; ``@rpath/lib<name>.dylib`` (the ``SONAME``
    ``lib<name>.so`` on Linux) does not. Loading the file by its path is
    unaffected; a program linked against it finds it through its rpath.
    """
    if sys.platform == "darwin":
        return f"-Wl,-install_name,@rpath/{_host_library_name(name)}"
    return f"-Wl,-soname,{_host_library_name(name)}"


def _compile(
    c_path: Path, name: str, resolved: Target, out: Path, timeout_s: float
) -> tuple[Path, str]:
    """Compile ``c_path`` for ``resolved``; return ``(artifact, flags)``."""
    from .builder_cross import execute_cross_compile, plan_cross_compile

    if is_host(resolved):
        artifact_path = out / _host_library_name(name)
        host_flags = (*HOST_CFLAGS, _host_library_id(name))
        argv = [
            resolved.toolchain.detect_command[0],
            *host_flags,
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
        return artifact_path, " ".join(host_flags)
    suffix = ".o" if is_bare_metal(resolved) else ".so"
    stem = name if is_bare_metal(resolved) else f"lib{name}"
    plan = plan_cross_compile(
        target=resolved,
        c_source_dir=out,
        output_path=out / f"{stem}{suffix}",
        model_name=name,
    )
    artifact_path = execute_cross_compile(plan, timeout_s=timeout_s)
    flags = " ".join(plan.compiler_argv[1:]).replace(str(out) + "/", "")
    flags = flags.replace(str(out), ".")
    return artifact_path, flags


def _check(
    c_path: Path,
    out: Path,
    static_check: bool,
    justifications: Mapping[str, str] | None,
) -> Any:
    """Run the static checks a build asked for; fail on an unjustified finding."""
    if not static_check:
        return None
    from .lowering.static_check import check_generated_c

    report = check_generated_c(
        c_path,
        include_dirs=(out,),
        justifications=justifications,
    )
    report.assert_clean()
    return report


def _attest(
    *,
    name: str,
    resolved: Target,
    version: str,
    c_path: Path,
    artifact_path: Path,
    flags: str,
    out: Path,
    versions: dict[str, str],
    source_attestation_handle: bytes,
    build_timestamp_utc: int | None,
) -> tuple[Artifact, Manifest, Path]:
    payload = artifact_path.read_bytes()
    manifest = Manifest(
        schema_version=SCHEMA_VERSION_V0,
        source_attestation_handle=source_attestation_handle,
        toolchain_versions={resolved.toolchain.name: version, **versions},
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
            message=f"built {name} for {resolved.name} with "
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
    return artifact, manifest, manifest_path


def _toolchain(resolved: Target) -> str:
    from .builder_cross import verify_toolchain_installed

    if is_host(resolved):
        return _host_compiler_version(resolved)
    return verify_toolchain_installed(resolved)


def _toolchain_image(resolved: Target) -> dict[str, str]:
    """``{"toolchain-image:<compiler>": "<image>@<id>"}`` when the target's
    compiler runs from a local image (:mod:`jaxility.toolchain_image`)."""
    from .toolchain_image import manifest_entries

    if is_host(resolved):
        return {}
    return manifest_entries(resolved.toolchain.detect_command[0])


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
    static_check: bool = False,
    justifications: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
    max_iterations: int | None = None,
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
        Entries merged into the manifest's ``toolchain_versions``.
    static_check
        Run :func:`jaxility.lowering.check_generated_c` on the generated C
        before compiling: every checker's name and version and every
        finding go into the manifest, and an unjustified finding fails the
        build.
    justifications
        Key -> justification, for ``static_check``: one finding
        (``"<rule>:<file>:<line>"``, whichever checker reports it, or
        ``"<checker>:<rule>:<file>:<line>"``), or a rule (``"<rule>"``,
        ``"<checker>:<rule>"``), as :func:`~jaxility.lowering.check_generated_c`
        takes them.
    timeout_s
        Compiler timeout.

    Returns
    -------
    FunctionBuild

    Raises
    ------
    ToolchainError
        The target's compiler is missing (the message names the pinned
        version and where to get it), the compile fails, or a static check
        finds something unjustified.
    TargetError
        A mock target, or a JAX function without ``in_shapes``.
    CoverageError
        The function does not lower.
    """
    from .manifest.toolchain_detect import detect_casadi_version

    resolved = resolve_target(target)
    if is_mock(resolved):
        raise TargetError(f"{resolved.name!r} is a mock profile; it builds nothing.")
    cf = _as_casadi(
        fn,
        in_shapes=in_shapes,
        name=name,
        target_family=resolved.family,
        max_iterations=max_iterations,
    )
    out = Path(out_dir)
    version = _toolchain(resolved)
    c_path = generate_c(cf, out)
    report = _check(c_path, out, static_check, justifications)
    artifact_path, flags = _compile(c_path, cf.name, resolved, out, timeout_s)
    artifact, manifest, manifest_path = _attest(
        name=cf.name,
        resolved=resolved,
        version=version,
        c_path=c_path,
        artifact_path=artifact_path,
        flags=flags,
        out=out,
        versions={
            "casadi": detect_casadi_version(),
            **_toolchain_image(resolved),
            **(report.manifest_entries() if report is not None else {}),
            **(extra_toolchain_versions or {}),
        },
        source_attestation_handle=source_attestation_handle,
        build_timestamp_utc=build_timestamp_utc,
    )
    built = FunctionBuild(
        function=cf,
        target=resolved,
        c_path=c_path,
        artifact_path=artifact_path,
        artifact=artifact,
        manifest=manifest,
        manifest_path=manifest_path,
        static_check=report,
        source=fn if isinstance(fn, DiscreteStep) else None,
    )
    # What `jaxility hil` and `jaxility bench` read of this directory.
    from .bundle_dir import describe_function_build

    describe_function_build(built, out)
    return built


@dataclass(frozen=True)
class FixedPointBuild:
    """A fixed-point controller built for a target (see :func:`build_fixed_point`)."""

    controller: Any
    """The :class:`~jaxility.lowering.FixedPointController`."""
    target: Target
    c_path: Path
    artifact_path: Path
    artifact: Artifact
    manifest: Manifest
    manifest_path: Path
    static_check: Any = None


def build_fixed_point(
    controller: Any,
    *,
    target: str | Target = "host",
    out_dir: Path | str,
    source_attestation_handle: bytes = DEFAULT_HANDLE,
    build_timestamp_utc: int | None = None,
    static_check: bool = False,
    justifications: Mapping[str, str] | None = None,
    timeout_s: float = 120.0,
) -> FixedPointBuild:
    """Compile and attest a :func:`~jaxility.lowering.to_fixed_point` controller.

    Writes its integer-only C as ``<name>.c``, compiles it as
    :func:`build_function` does, and records every signal's Q format (with
    the word length, rounding and overflow) in the manifest
    (``fixed-point:<signal>``), plus the static checks when asked.
    ``controller`` may also be a
    :class:`~jaxility.lowering.WordLengthProposal`: its controller is built
    and each certified run bound is recorded too
    (``fixed-point-bound:<output>``).
    """
    entries = controller.manifest_entries()
    controller = getattr(controller, "controller", controller)
    resolved = resolve_target(target)
    if is_mock(resolved):
        raise TargetError(f"{resolved.name!r} is a mock profile; it builds nothing.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    version = _toolchain(resolved)
    c_path = out / f"{controller.name}.c"
    c_path.write_text(controller.c_source)
    report = _check(c_path, out, static_check, justifications)
    artifact_path, flags = _compile(c_path, controller.name, resolved, out, timeout_s)
    artifact, manifest, manifest_path = _attest(
        name=controller.name,
        resolved=resolved,
        version=version,
        c_path=c_path,
        artifact_path=artifact_path,
        flags=flags,
        out=out,
        versions={
            **entries,
            **_toolchain_image(resolved),
            **(report.manifest_entries() if report is not None else {}),
        },
        source_attestation_handle=source_attestation_handle,
        build_timestamp_utc=build_timestamp_utc,
    )
    return FixedPointBuild(
        controller=controller,
        target=resolved,
        c_path=c_path,
        artifact_path=artifact_path,
        artifact=artifact,
        manifest=manifest,
        manifest_path=manifest_path,
        static_check=report,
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
    "FixedPointBuild",
    "FunctionBuild",
    "HostFunction",
    "build_fixed_point",
    "build_function",
    "build_host",
    "generate_c",
]
