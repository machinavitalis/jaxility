# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility.build``: the Python mirror of ``jaxility build``.

One call takes a zoo robot, a target name and a controller template, runs the
lane that reaches that target, validates the controller against its source
(:func:`~jaxility.testing.validate_translation`, written as
``validation.json``) and writes the manifest ``jaxility verify`` reads, naming
that report. The command line is a thin wrapper over it (ADR-013), so the two
cannot drift.

Lanes by target:

* the host (``host``, ``host-darwin``, ``host-linux``): acados generates and
  compiles the OCP solver with the host compiler (:func:`build_for_target`);
* a Cortex-A profile (``pi5``, ``cortex-a55``, ...): the pinned Arm GNU
  toolchain is checked first, acados' libraries are cross-built for the
  target (ADR-018) and the solver is cross-compiled
  (:func:`cross_build_for_target`);
* a bare-metal profile (``cortex-m4``, ``ethos-u55``, ``ethos-u65``): refused
  with a :class:`TargetError` naming KNOWN_GAPS "OCP controllers on bare-metal
  Cortex-M" (a fixed control law reaches them through
  :func:`jaxility.build_function`);
* a mock profile: refused (a Python stub toolchain builds nothing).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import blake3

from .builder import BuildBundle, build_for_target
from .errors import CoverageError, TargetError
from .manifest import Manifest, ValidationRecord
from .targets import Target
from .targets.registry import is_bare_metal, is_host, is_mock, resolve_target

TEMPLATES: dict[str, str] = {
    "lqr": "LQR",
    "trackingmpc": "TrackingMPC",
    "tracking_mpc": "TrackingMPC",
    "wbc": "WBC",
    "centroidalmpc": "CentroidalMPC",
    "centroidal_mpc": "CentroidalMPC",
}
"""Accepted ``template`` spellings (case-insensitive) → template name."""

MANIFEST_FILENAME = "manifest.json"
VALIDATION_FILENAME = "validation.json"
"""The translation-validation report a build writes beside its manifest."""


def write_manifest(manifest: Manifest, path: Path) -> Path:
    """Write ``manifest`` as the JSON ``jaxility verify`` reads; return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n")
    return path


def canonical_template(name: str) -> str:
    """Map a template spelling (``lqr``, ``LQR``, ``tracking_mpc``) to its name.

    Raises
    ------
    TargetError
        Unknown template; the message lists the four.
    """
    key = name.replace("-", "_").lower()
    if key in TEMPLATES:
        return TEMPLATES[key]
    raise TargetError(
        f"unknown template {name!r}; templates: LQR, TrackingMPC, WBC, CentroidalMPC."
    )


def template_spec(entry: Any, dynamics: Any, template: str | None = None) -> Any:
    """The OCP spec for zoo ``entry`` from its ``template_options``.

    ``template`` overrides the entry's own template. Missing option keys fall
    back to the template's defaults.
    """
    from .templates import WBCTask, centroidal_mpc, lqr, tracking_mpc, wbc

    chosen = canonical_template(template) if template else entry.template
    options = dict(entry.template_options)
    options.setdefault("name", entry.name)

    if chosen == "LQR":
        return lqr(dynamics, **options)
    if chosen == "TrackingMPC":
        return tracking_mpc(dynamics, **options)
    if chosen == "WBC":
        # One regulation task from Q / R when no explicit tasks are given.
        if "tasks" not in options:
            Q = options.pop("Q")
            R = options.pop("R")
            options["tasks"] = [
                WBCTask(
                    name="regulate",
                    priority=1.0,
                    state_weight=Q,
                    input_weight=R,
                    state_reference=tuple([0.0] * len(Q)),
                    input_reference=tuple([0.0] * len(R)),
                )
            ]
        return wbc(dynamics, **options)
    if chosen == "CentroidalMPC":
        if "initial_com_state" not in options:
            options["initial_com_state"] = options.pop("initial_state")
        return centroidal_mpc(dynamics, **options)
    raise TargetError(f"unknown template {chosen!r} on zoo entry {entry.name!r}.")


def zoo_dynamics(entry: Any) -> Any:
    """The translated (or generated) dynamics of zoo ``entry``.

    Raises
    ------
    TargetError
        The entry has no dynamics factory (a stub entry).
    """
    from .lowering import translate

    if entry.casadi_dynamics_factory is not None:
        return entry.casadi_dynamics_factory()
    if entry.jax_dynamics_factory is None:
        raise TargetError(
            f"zoo entry {entry.name!r} has no dynamics factory "
            f"(upstream_status={entry.upstream_status!r}); a build needs real "
            "dynamics (a JAX function or a generated CasADi function)."
        )
    jax_fn, state_shape, control_shape = entry.jax_dynamics_factory()
    return translate(jax_fn, in_shapes=(state_shape, control_shape), name=entry.name)


def source_handle(entry: Any) -> tuple[bytes, str | None]:
    """The zoo source's 32-byte attestation handle, or a self-explaining marker.

    Returns ``(handle, warning)``: when the source cannot be built or carries
    no handle, the handle is BLAKE3 of a ``source-unavailable:...`` marker and
    ``warning`` is that marker, so a verifier sees the gap.
    """
    try:
        source = entry.source_factory()
    except Exception as exc:  # noqa: BLE001 - surfaced as the marker
        marker = f"source-unavailable:source_factory:{type(exc).__name__}:{exc}"
        return blake3.blake3(marker.encode("utf-8")).digest(), marker
    attestation = getattr(source, "attestation_handle", None)
    if isinstance(attestation, bytes) and len(attestation) == 32:
        return attestation, None
    marker = f"source-unavailable:no-attestation-handle:{type(source).__name__}"
    return blake3.blake3(marker.encode("utf-8")).digest(), marker


def _zoo_entry(robot: Any) -> Any:
    from .zoo import ZooDeploymentConfig
    from .zoo import load as load_zoo

    if isinstance(robot, ZooDeploymentConfig):
        return robot
    if isinstance(robot, str):
        try:
            return load_zoo(robot)
        except KeyError as exc:
            raise TargetError(str(exc.args[0])) from None
    raise CoverageError(
        f"build() takes a zoo entry (a name such as 'cartpole', or a "
        f"ZooDeploymentConfig), not a {type(robot).__name__}",
        op="robot-source",
        dtype="float64",
        target_family="host",
        suggestion=(
            "a Jaxterity Robot's MJX dynamics do not lower (ADR-016): register "
            "closed-form dynamics as a zoo entry, or translate them yourself and "
            "call build_for_target / cross_build_for_target."
        ),
    )


def build(
    robot: Any,
    *,
    target: str | Target = "host",
    template: str | None = None,
    template_options: Mapping[str, Any] | None = None,
    work_dir: Path | str | None = None,
    build_timestamp_utc: int | None = None,
    source_attestation_handle: bytes | None = None,
) -> BuildBundle:
    """Build zoo ``robot``'s controller for ``target`` and write its manifest.

    Args
    ----
    robot
        A zoo entry: its name (``"cartpole"``; see ``jaxility.zoo.available()``)
        or a :class:`~jaxility.zoo.ZooDeploymentConfig`.
    target
        A target name (``"host"``, ``"pi5"``, ``"cortex-m4"``, ...; see
        ``jaxility targets``) or a :class:`Target`.
    template
        ``"LQR"``, ``"TrackingMPC"``, ``"WBC"`` or ``"CentroidalMPC"``
        (any case); defaults to the entry's own.
    template_options
        Merged over the entry's ``template_options`` (``Q``, ``R``, ...).
    work_dir
        Where the build writes; defaults to
        ``~/.cache/jaxility/builds/<robot>/<target>``.
    build_timestamp_utc
        Manifest timestamp override (excluded from the content hash).
    source_attestation_handle
        The chain anchor; defaults to the zoo source's ``attestation_handle``
        (or a ``source-unavailable:...`` marker's hash, see
        :func:`source_handle`).

    Returns
    -------
    BuildBundle
        With :attr:`~BuildBundle.manifest_path` set to the written
        ``manifest.json``.

    Raises
    ------
    TargetError
        Unknown robot, template or target; a mock target; a bare-metal target
        (no OCP runtime, see KNOWN_GAPS).
    ToolchainError
        acados or the target's pinned toolchain is missing; the message names
        the variable or install step that fixes it.
    CoverageError
        ``robot`` is not a zoo entry, or its dynamics do not lower.
    """
    entry = _zoo_entry(robot)
    resolved = _resolve(target)
    if template_options:
        entry = dataclasses.replace(
            entry, template_options={**entry.template_options, **template_options}
        )
    dynamics = zoo_dynamics(entry)
    spec = template_spec(entry, dynamics, template)
    if source_attestation_handle is None:
        source_attestation_handle, _ = source_handle(entry)
    if work_dir is None:
        work_dir = (
            Path("~/.cache/jaxility/builds").expanduser() / entry.name / (resolved.name)
        )
    bundle = build_spec(
        dynamics,
        spec,
        target=resolved,
        source_attestation_handle=source_attestation_handle,
        work_dir=work_dir,
        build_timestamp_utc=build_timestamp_utc,
        source=zoo_source(entry),
        source_model=entry.name,
    )
    write_entry_sources(entry, spec, bundle)
    return bundle


def write_entry_sources(entry: Any, spec: Any, bundle: BuildBundle) -> None:
    """Write the C that zoo ``entry`` adds beside the solver's generated code.

    An entry that has any (the ``x500``'s rotor speed controller) provides
    ``controller_sources(spec)``; the project export picks the files up.
    """
    emit = getattr(entry, "controller_sources", None)
    if emit is None:
        return
    from .project import _generated_dir

    for name, text in emit(spec).items():
        (_generated_dir(bundle) / name).write_text(text)


def zoo_source(entry: Any) -> Callable[[Any, Any], Any] | None:
    """The JAX dynamics ``f(x, u)`` zoo ``entry`` is lowered from, or ``None``
    for an entry generated as CasADi (no JAX source)."""
    if entry.casadi_dynamics_factory is not None or entry.jax_dynamics_factory is None:
        return None
    fn: Callable[[Any, Any], Any] = entry.jax_dynamics_factory()[0]
    return fn


def _resolve(target: str | Target) -> Target:
    try:
        resolved = resolve_target(target)
    except KeyError as exc:
        raise TargetError(str(exc.args[0])) from None
    if is_mock(resolved):
        raise TargetError(
            f"target {resolved.name!r} is a mock profile (a Python stub toolchain); "
            "it builds nothing. Pick a host or Arm target (`jaxility targets`)."
        )
    return resolved


def build_spec(
    dynamics: Any,
    spec: Any,
    *,
    target: str | Target,
    source_attestation_handle: bytes,
    work_dir: Path | str,
    build_timestamp_utc: int | None = None,
    source: Callable[[Any, Any], Any] | None = None,
    source_model: str | None = None,
    validate: bool = True,
) -> BuildBundle:
    """Build an OCP ``spec`` over ``dynamics`` by the lane that reaches ``target``.

    The lane dispatch under :func:`build`, for dynamics and a spec of your own
    (from :func:`~jaxility.lowering.translate` and a template factory): the
    host builds with acados and the host compiler; a Cortex-A target checks
    its pinned toolchain, cross-builds acados' libraries (ADR-018) and
    cross-compiles; a bare-metal or mock target is refused. Writes
    ``manifest.json`` into ``work_dir``.

    With ``validate`` (the default) the controller is checked against its
    source (:func:`~jaxility.testing.validate_translation`, over its default
    sweep of initial states; positions the first half of the state, rounded
    up, velocities the rest) and the report written as ``validation.json`` beside the
    manifest, which names its hash and whether it passed
    (:class:`~jaxility.manifest.ValidationRecord`). ``source`` is the JAX
    dynamics ``dynamics`` was translated from; without it the compiled stage
    is judged against ``dynamics`` and the translation stage is not covered.
    A cross build is validated on its host-side solver (the same generated C
    compiled for the host) and, when a toolchain image is named, on its
    cross-compiled C run in that image's container.

    Raises
    ------
    TargetError
        Unknown, mock or bare-metal target.
    ToolchainError
        acados or the target's pinned toolchain is missing.
    """
    from .acados_env import ensure_acados

    resolved = _resolve(target)
    out = Path(work_dir).expanduser()
    deps = None
    if is_host(resolved):
        ensure_acados()
        bundle = build_for_target(
            dynamics=dynamics,
            spec=spec,
            target=resolved,
            source_attestation_handle=source_attestation_handle,
            work_dir=out,
            build_timestamp_utc=build_timestamp_utc,
        )
    else:
        from .builder_cross import cross_build_for_target, verify_toolchain_installed
        from .builder_deps import build_cross_deps

        if not is_bare_metal(resolved):
            # Fail on a missing pinned toolchain before minutes of dep builds.
            verify_toolchain_installed(resolved)
            root = ensure_acados()
            deps = build_cross_deps(
                target=resolved,
                acados_source_dir=root,
                build_dir=out / "deps-build",
                install_prefix=out / "deps",
            )
        bundle = cross_build_for_target(
            dynamics=dynamics,
            spec=spec,
            target=resolved,
            source_attestation_handle=source_attestation_handle,
            work_dir=out,
            deps=deps,
            build_timestamp_utc=build_timestamp_utc,
        )
    manifest = bundle.manifest
    if validate and bundle.solver is not None:
        record = write_validation(
            bundle,
            dynamics,
            spec,
            out / VALIDATION_FILENAME,
            source=source,
            source_model=source_model
            or ("blake3:" + bundle.manifest.source_attestation_handle.hex()),
            cross_deps=deps,
        )
        manifest = manifest.model_copy(update={"validation": record})
    manifest_path = write_manifest(manifest, out / MANIFEST_FILENAME)
    bundle = dataclasses.replace(bundle, manifest=manifest, manifest_path=manifest_path)
    # What `jaxility hil` and `jaxility bench` read of this directory.
    from .bundle_dir import describe_ocp_build

    describe_ocp_build(
        bundle, dynamics, spec, out, deps_dir=None if deps is None else out / "deps"
    )
    return bundle


def write_validation(
    bundle: BuildBundle,
    dynamics: Any,
    spec: Any,
    path: Path,
    *,
    source: Callable[[Any, Any], Any] | None,
    source_model: str,
    cross_deps: Any = None,
) -> ValidationRecord:
    """Validate ``bundle`` against its source and write the report to ``path``.

    ``cross_deps``, a Cortex-A build's dependency build, lets the report run
    the cross-compiled C in the toolchain image when one is named
    (:func:`~jaxility.testing.validate_translation`).

    Returns the record the manifest carries: the report's hash, whether it
    passed, its stages; or, when acados failed at the spec's start (nothing
    to compare), no report and the error.
    """
    from .errors import EquivalenceError
    from .testing import index_quantities, validate_translation

    nx = len(spec.initial_state)
    half = (nx + 1) // 2  # a quaternion pose (7) before its rates (6)
    quantities = index_quantities(position=range(half), velocity=range(half, nx))
    try:
        report = validate_translation(
            bundle,
            source,
            dynamics,
            source_model=source_model,
            n_steps=spec.horizon_steps,
            dt_s=spec.time_horizon_s / spec.horizon_steps,
            quantities=quantities,
            cross_deps=cross_deps,
        )
    except EquivalenceError as exc:
        return ValidationRecord(
            file=path.name, report_hash=None, passed=False, error=str(exc)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n")
    return ValidationRecord(
        file=path.name,
        report_hash=report.content_hash(),
        passed=report.overall_passed,
        stages_covered=report.stages_covered,
        stages_not_covered=report.stages_not_covered,
    )


__all__ = [
    "MANIFEST_FILENAME",
    "VALIDATION_FILENAME",
    "TEMPLATES",
    "build",
    "build_spec",
    "canonical_template",
    "source_handle",
    "template_spec",
    "write_manifest",
    "write_validation",
    "zoo_dynamics",
    "zoo_source",
]
