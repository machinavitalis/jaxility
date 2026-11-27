# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""The MCP server's worker: a command line or an API call, in its own process.

``python -m jaxility.mcp.worker cli <argv...>`` runs ``jaxility <argv...>``.
``python -m jaxility.mcp.worker api`` reads one JSON request on stdin,

``{"call": "build_function" | "export_fmu", "reference": "package.module:attr",
"factory": false, "args": {...}}``

imports what the reference names (with ``factory``, calls it with no
arguments and takes what it returns), runs that Python API call on it
(:func:`jaxility.build_function`, :func:`jaxility.fmu.export_fmu`) with
``args``, and prints what it returned as one JSON line on stdout (its paths,
its manifest and its hashes), with the command line's exit codes (PATTERNS
§8.3): ``0``
done, ``1`` another failure, ``2`` a bad request (a reference that does not
import, an argument the call does not take), ``10`` coverage, ``20``
toolchain, ``30`` equivalence, ``40`` manifest, ``50`` target, ``60`` HIL,
``70`` benchmark. Whatever the call itself prints goes to stderr, so stdout
carries the answer alone.

Either way each program the process starts (a compiler, ``make``,
``docker``, ``ssh``) is written to stderr as a stage line, prefixed
:data:`STAGE`, as is each step of an API call; the server relays them as
progress and keeps them out of the stderr it answers with.

Only the standard library is imported at module level: the server imports
:data:`STAGE` from here.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import shlex
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

STAGE = "jaxility-mcp-stage: "
"""The prefix of a stage line on the worker's stderr."""

_COMMAND_CHARS = 200
"""The most of a program's command line a stage line carries."""


class _BadRequest(Exception):
    """The request names something that does not exist or is not callable."""


def stage(message: str) -> None:
    """Write ``message`` to stderr as a stage line."""
    sys.stderr.write(STAGE + message.replace("\n", " ") + "\n")
    sys.stderr.flush()


def _command(argv: Any) -> str:
    if isinstance(argv, (str, bytes, os.PathLike)):
        text = os.fsdecode(argv)
    else:
        text = shlex.join(os.fsdecode(a) for a in argv)
    if len(text) > _COMMAND_CHARS:
        text = text[: _COMMAND_CHARS - 3] + "..."
    return text


def report_programs() -> None:
    """Report each program this process starts (``subprocess``,
    ``os.system``) as a stage line, through an audit hook."""

    def hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "subprocess.Popen":
            argv = args[1]
        elif event == "os.system":
            argv = args[0]
        else:
            return
        try:
            stage("runs " + _command(argv))
        except Exception:  # a stage line never stops the work it reports
            pass

    sys.addaudithook(hook)


def _resolve(reference: str, factory: bool) -> Any:
    """The object ``"package.module:attr"`` names (``attr`` may be dotted);
    with ``factory``, what calling it with no arguments returns."""
    module_name, sep, attr = reference.partition(":")
    if not sep or not module_name or not attr:
        raise _BadRequest(
            f"{reference!r} is not an importable reference 'package.module:attr'"
        )
    stage(f"imports {reference}")
    try:
        obj: Any = importlib.import_module(module_name)
    except Exception as exc:
        raise _BadRequest(
            f"cannot import {module_name!r}: {type(exc).__name__}: {exc}"
        ) from exc
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise _BadRequest(f"{module_name!r} has no attribute {attr!r}") from None
    if factory:
        if not callable(obj):
            raise _BadRequest(f"{reference!r} is not callable; it is no factory")
        stage(f"calls {reference}()")
        obj = obj()
    return obj


def _shapes(value: Any) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(n) for n in shape) for shape in value)


def _manifest(manifest: Any) -> dict[str, Any]:
    """The manifest as JSON, as ``manifest.json`` holds it."""
    doc: dict[str, Any] = json.loads(manifest.model_dump_json())
    return doc


def _function_build(built: Any) -> dict[str, Any]:
    """A :class:`~jaxility.FunctionBuild` as JSON: its paths and hashes."""
    from ..bundle_dir import BUNDLE_FILENAME

    report = built.static_check
    return {
        "name": built.function.name,
        "target": built.target.name,
        "input_shapes": [list(s) for s in built.function.input_shapes],
        "output_shapes": [list(s) for s in built.function.output_shapes],
        "c_path": str(built.c_path),
        "artifact_path": str(built.artifact_path),
        "manifest_path": str(built.manifest_path),
        "bundle_path": str(Path(built.manifest_path).parent / BUNDLE_FILENAME),
        "artifact_content_hash_hex": built.manifest.artifact_content_hash.hex(),
        "manifest_content_hash_hex": built.manifest.content_hash().hex(),
        "source_attestation_handle_hex": (
            built.manifest.source_attestation_handle.hex()
        ),
        "payload_bytes": len(built.artifact.payload),
        "manifest": _manifest(built.manifest),
        "static_check": (
            None
            if report is None
            else {"passed": report.passed, **json.loads(report.model_dump_json())}
        ),
    }


def _build_function(fn: Any, args: dict[str, Any]) -> dict[str, Any]:
    from .. import build_function

    if "in_shapes" in args:
        args["in_shapes"] = _shapes(args["in_shapes"])
    if "source_attestation_handle" in args:
        try:
            args["source_attestation_handle"] = bytes.fromhex(
                args["source_attestation_handle"]
            )
        except (TypeError, ValueError) as exc:
            raise _BadRequest(f"source_attestation_handle is not hex: {exc}") from exc
    stage(f"build_function for {args.get('target', 'host')} into {args['out_dir']}")
    built = build_function(fn, **args)
    stage(f"built {built.artifact_path}")
    return _function_build(built)


def _export_fmu(source: Any, args: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    from ..fmu import export_fmu

    if "input_shapes" in args:
        args["input_shapes"] = _shapes(args["input_shapes"])
    out_dir = args.pop("out_dir")
    stage(f"export_fmu into {out_dir}")
    exported = export_fmu(source, out_dir, **args)
    stage(f"wrote {exported.path}")
    return {
        "path": str(exported.path),
        "name": exported.name,
        "guid": exported.guid,
        "fmi_version": exported.fmi_version,
        "period_s": exported.period_s,
        "members": list(exported.members),
        "variables": [asdict(v) for v in exported.variables],
        "binary_hash": exported.binary_hash,
        "platforms": [asdict(p) for p in exported.platforms],
        "manifest_path": str(exported.manifest_path),
        "artifact_content_hash_hex": exported.manifest.artifact_content_hash.hex(),
        "manifest_content_hash_hex": exported.manifest.content_hash().hex(),
        "manifest": _manifest(exported.manifest),
        "parity": None if exported.parity is None else exported.parity.to_json(),
        "build": _function_build(exported.build),
    }


def _api_signature(call: str) -> inspect.Signature:
    if call == "build_function":
        from .. import build_function

        return inspect.signature(build_function)
    from ..fmu import export_fmu

    return inspect.signature(export_fmu)


_CALLS: dict[str, tuple[str, Callable[[Any, dict[str, Any]], dict[str, Any]]]] = {
    "build_function": ("fn", _build_function),
    "export_fmu": ("source", _export_fmu),
}
"""Each API call the worker runs: the parameter its reference fills, and how."""


def _exit_code(exc: BaseException) -> int:
    from ..errors import (
        BenchmarkError,
        CoverageError,
        EquivalenceError,
        HILError,
        ManifestError,
        TargetError,
        ToolchainError,
    )

    codes: tuple[tuple[type[BaseException], int], ...] = (
        (CoverageError, 10),
        (ToolchainError, 20),
        (EquivalenceError, 30),
        (ManifestError, 40),
        (TargetError, 50),
        (HILError, 60),
        (BenchmarkError, 70),
    )
    for kind, code in codes:
        if isinstance(exc, kind):
            return code
    return 1


def _check(request: Any) -> tuple[str, str, bool, dict[str, Any]]:
    """The call, the reference, whether it is a factory, and the arguments of
    a well-formed request ``{"call", "reference", "factory", "args"}``."""
    if not isinstance(request, dict) or request.get("call") not in _CALLS:
        raise _BadRequest(f"a request names a call, one of {sorted(_CALLS)}")
    call = request["call"]
    reference = request.get("reference")
    args = request.get("args") or {}
    if not isinstance(reference, str) or not isinstance(args, dict):
        raise _BadRequest(f"{call} takes a reference (a string) and its args")
    taken = set(_api_signature(call).parameters) - {_CALLS[call][0]}
    unknown = sorted(set(args) - taken)
    if unknown:
        raise _BadRequest(f"{call} takes {sorted(taken)}, not {unknown}")
    if "out_dir" not in args:
        raise _BadRequest(f"{call} needs out_dir")
    return call, reference, bool(request.get("factory", False)), dict(args)


def _call(request: Any) -> tuple[int, dict[str, Any]]:
    """Run one request; its exit code and its answer."""
    from ..errors import JaxilityError

    try:
        call, reference, factory, args = _check(request)
        return 0, {"ok": True, **_CALLS[call][1](_resolve(reference, factory), args)}
    except _BadRequest as exc:
        return 2, {"ok": False, "reason": str(exc)}
    except JaxilityError as exc:
        return _exit_code(exc), {
            "ok": False,
            "reason": str(exc),
            "error": type(exc).__name__,
        }
    except Exception as exc:  # reported, never an uncaught crash
        traceback.print_exc(file=sys.stderr)
        return 1, {
            "ok": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "error": type(exc).__name__,
        }


def _api() -> int:
    """Run the request on stdin; the answer is the only thing on stdout."""
    sys.stdout.flush()
    answer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what the call (or a library under it) prints goes to stderr
    try:
        request = json.loads(sys.stdin.read())
    except ValueError as exc:
        code, said = 2, {"ok": False, "reason": f"the request is not JSON: {exc}"}
    else:
        code, said = _call(request)
    sys.stdout.flush()
    answer.write(json.dumps(said, default=str) + "\n")
    answer.close()
    return code


def main(argv: list[str] | None = None) -> int:
    """``cli <argv...>`` (the command line) or ``api`` (a request on stdin)."""
    argv = sys.argv[1:] if argv is None else argv
    report_programs()
    if argv[:1] == ["cli"]:
        from ..cli import main as cli_main

        return cli_main(argv[1:])
    if argv == ["api"]:
        return _api()
    print("usage: python -m jaxility.mcp.worker cli <argv...> | api", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
