# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility build`` subcommand implementation (T-026 + dynamics adapter)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from ..targets import Target


def _select_target(name: str) -> Target:
    from ..targets import resolve_target

    try:
        return resolve_target(name)
    except KeyError as exc:
        raise SystemExit(str(exc.args[0])) from None


def _select_template_spec(zoo_entry, dynamics, template: str | None = None):
    """The template spec for a zoo entry (:func:`jaxility.api.template_spec`)."""
    from ..api import template_spec

    return template_spec(zoo_entry, dynamics, template)


def _emit(payload: dict) -> None:
    # Resolve sys.stdout at call time, not at definition time — acados
    # subprocess invocations and pytest's capsys both replace stdout
    # mid-test, and a default-argument capture would point at a stale
    # handle by the second build in the same process.
    print(json.dumps(payload), file=sys.stdout)


def run_build(
    *,
    zoo_name: str,
    target_name: str,
    work_dir: str | None,
    template: str | None = None,
    project: str | None = None,
) -> int:
    """Implement ``jaxility build <zoo_name> --target <target> [--template <name>]``.

    The command-line face of :func:`jaxility.build`: names are checked first
    (exit ``2``), dynamics and template next (exit ``1``, naming which), then
    :func:`jaxility.api.build_spec` runs and its manifest is written beside it; the
    JSON report on stdout carries ``manifest_path`` for ``jaxility verify``.
    ``project`` also writes a self-contained C project
    (:func:`jaxility.export_project`).
    Exit codes (PATTERNS §8.3): ``0`` built, ``1`` other failure, ``2``
    unknown robot / target / template, ``10`` coverage, ``20`` toolchain
    (acados or the target's pinned compiler), ``50`` target (a mock or a
    bare-metal target has no OCP lane).
    """
    from ..api import (
        build_spec,
        canonical_template,
        source_handle,
        template_spec,
        write_entry_sources,
        zoo_dynamics,
        zoo_source,
    )
    from ..errors import (
        CoverageError,
        JaxilityError,
        ManifestError,
        TargetError,
        ToolchainError,
    )
    from ..zoo import load as load_zoo

    try:
        entry = load_zoo(zoo_name)
    except KeyError as exc:
        _emit({"ok": False, "reason": str(exc.args[0])})
        return 2
    try:
        target = _select_target(target_name)
        if template is not None:
            canonical_template(template)
    except (SystemExit, TargetError) as exc:
        _emit({"ok": False, "reason": str(exc)})
        return 2
    if entry.casadi_dynamics_factory is None and entry.jax_dynamics_factory is None:
        _emit(
            {
                "ok": False,
                "reason": (
                    f"zoo entry {zoo_name!r} has no dynamics factory "
                    f"(upstream_status={entry.upstream_status!r}); the build "
                    "needs real dynamics (a JAX function or a generated CasADi "
                    "function). Promote upstream first or supply a factory."
                ),
            }
        )
        return 1

    # Generator-sourced entries hand back a CasadiFunction; the others have
    # their JAX dynamics translated.
    try:
        dynamics = zoo_dynamics(entry)
    except TargetError as exc:
        # What the entry needs is not installed: its own sentence says what.
        _emit({"ok": False, "reason": str(exc), "error": "TargetError"})
        return 1
    except Exception as exc:  # noqa: BLE001 - reported, never an uncaught crash
        what = (
            "generate dynamics"
            if entry.casadi_dynamics_factory is not None
            else "extract JAX dynamics"
        )
        _emit({"ok": False, "reason": f"failed to {what}: {exc!r}"})
        return 1
    handle, warning = source_handle(entry)
    if warning is not None:
        _emit({"warning": warning})
    try:
        spec = template_spec(entry, dynamics, template)
    except Exception as exc:  # noqa: BLE001 - reported, never an uncaught crash
        # The dynamics lower, yet the template is not wired for this entry.
        _emit(
            {
                "ok": False,
                "reason": (
                    f"zoo entry {zoo_name!r} is not yet end-to-end buildable: "
                    f"{type(exc).__name__}: {exc}. The dynamics lower, but the "
                    f"{template or entry.template!r} template is not wired for "
                    "this entry — see the entry's remaining_work."
                ),
            }
        )
        return 1

    if work_dir is None:
        out = Path("~/.cache/jaxility/builds").expanduser() / zoo_name / target.name
    else:
        out = Path(work_dir).expanduser()
    try:
        bundle = build_spec(
            dynamics,
            spec,
            target=target,
            source_attestation_handle=handle,
            work_dir=out,
            source=zoo_source(entry),
            source_model=zoo_name,
        )
        write_entry_sources(entry, spec, bundle)
    except ToolchainError as exc:
        _emit({"ok": False, "reason": str(exc), "error": "ToolchainError"})
        return 20
    except TargetError as exc:
        _emit({"ok": False, "reason": str(exc), "error": "TargetError"})
        return 50
    except CoverageError as exc:
        _emit({"ok": False, "reason": str(exc), "error": "CoverageError"})
        return 10
    except JaxilityError as exc:
        _emit({"ok": False, "reason": str(exc), "error": type(exc).__name__})
        return 1

    project_report: dict[str, str] = {}
    if project is not None:
        from ..project import export_project
        from ..targets import is_host

        try:
            exported = export_project(
                bundle,
                Path(project).expanduser(),
                deps=None if is_host(target) else out / "deps",
            )
        except TargetError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "TargetError"})
            return 50
        except ManifestError as exc:
            _emit({"ok": False, "reason": str(exc), "error": "ManifestError"})
            return 40
        project_report = {
            "project_dir": str(exported.project_dir),
            "project_manifest_path": str(exported.manifest_path),
        }

    _emit(
        {
            "ok": True,
            "zoo_name": zoo_name,
            "target": target.name,
            "template": template or entry.template,
            "artifact_content_hash_hex": bundle.artifact.content_hash.hex(),
            "manifest_content_hash_hex": bundle.manifest.content_hash().hex(),
            # The chain anchor: a real Source handle or a self-explaining marker.
            "source_attestation_handle_hex": handle.hex(),
            "shared_library_path": str(bundle.shared_library_path),
            "manifest_path": str(bundle.manifest_path),
            "payload_bytes": len(bundle.artifact.payload),
            **_validation_report(bundle),
            **_dependency_cache(bundle),
            **project_report,
        }
    )
    return 0


def _dependency_cache(bundle: Any) -> dict[str, Any]:
    """Which cached install of acados' libraries a cross build used."""
    use = getattr(bundle, "dependency_cache", None)
    if use is None:
        return {}
    said: dict[str, Any] = {
        "dependency_cache_entry": use.entry,
        "dependency_cache_hit": use.hit,
    }
    if use.note:
        said["dependency_cache_note"] = use.note
    return said


def _validation_report(bundle: Any) -> dict[str, Any]:
    """What the build's translation validation found, for the JSON report."""
    record = bundle.manifest.validation
    if record is None:
        return {}
    said: dict[str, Any] = {
        "validation_passed": record.passed,
        "validation_stages_covered": record.stages_covered,
    }
    if record.report_hash is not None:
        said["validation_path"] = str(Path(bundle.manifest_path).parent / record.file)
        said["validation_hash_hex"] = record.report_hash.hex()
    if record.error is not None:
        said["validation_error"] = record.error
    return said


__all__ = ["run_build", "_select_target", "_select_template_spec"]
