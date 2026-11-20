# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""Static checks on generated C, with the checkers this host already has.

:func:`check_generated_c` runs every checker it finds on ``PATH`` over a set
of C translation units and parses what each one reports into
:class:`StaticFinding` records. Nothing is downloaded or installed; a
checker that is absent is recorded as skipped, with the reason, and never
fails the call.

Checkers, in report order:

``clang-analyzer``
    ``clang --analyze`` (the Clang static analyzer, default checker set).
``gcc-analyzer``
    ``gcc -fanalyzer`` with the first real GCC among :data:`GCC_CANDIDATES`.
    On macOS ``/usr/bin/gcc`` is Clang; a candidate counts as GCC only when
    its ``--version`` says so.
``clang-warnings`` / ``gcc-warnings``
    A strict-warnings compile (:data:`STRICT_WARNING_FLAGS`). Clang runs it
    with ``-fsyntax-only``; GCC compiles at ``-O2`` because its flow-based
    warnings (``-Wmaybe-uninitialized``, ``-Wnull-dereference``,
    ``-Warray-bounds``) only run in the optimiser.
``cppcheck``
    Its ``information`` messages (configuration notes, not code findings)
    are dropped.
``clang-tidy``
    The ``clang-analyzer-*`` and ``bugprone-*`` checks, less the
    parameter-naming heuristic ``bugprone-easily-swappable-parameters``.

Each checker's version (the first line of its ``--version`` output that
carries a version number), argv and status (``ran`` / ``skipped``) is
recorded in :class:`CheckerRun`.

Justifications
--------------
``justifications`` maps a key to the reason a finding is accepted. A
finding is justified by the first of these keys present, most specific
first:

1. ``"<checker>:<rule>:<file>:<line>"`` — one checker's report of a finding
   (:attr:`StaticFinding.key`, e.g.
   ``"gcc-warnings:-Wunused-parameter:pi_step.c:53"``);
2. ``"<rule>:<file>:<line>"`` — the finding at that line, whichever checker
   reports it (:attr:`StaticFinding.location`, e.g.
   ``"-Wmissing-prototypes:pi_step.c:141"``, which both compilers report);
3. ``"<checker>:<rule>"`` — every finding of that rule from that checker;
4. ``"<rule>"`` — every finding of that rule from any checker (e.g.
   ``"-Wmissing-prototypes"``).

So each finding can have a sentence of its own, and one sentence can still
cover a rule. ``file`` is the basename. Keys that match no finding are listed
in :attr:`StaticCheckReport.unused_justifications` so stale ones show up.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict

from ..errors import ToolchainError

__all__ = [
    "CHECKERS",
    "GCC_CANDIDATES",
    "STRICT_WARNING_FLAGS",
    "CheckerRun",
    "StaticCheckReport",
    "StaticFinding",
    "check_generated_c",
]

PathLike = Union[str, os.PathLike[str]]

CHECKERS: tuple[str, ...] = (
    "clang-analyzer",
    "gcc-analyzer",
    "clang-warnings",
    "gcc-warnings",
    "cppcheck",
    "clang-tidy",
)
"""Every checker :func:`check_generated_c` knows, in report order."""

GCC_CANDIDATES: tuple[str, ...] = (
    "gcc-16",
    "gcc-15",
    "gcc-14",
    "gcc-13",
    "gcc",
    "arm-none-eabi-gcc",
)
"""Programs probed, in order, for a real GCC (the first one found is used)."""

STRICT_WARNING_FLAGS: tuple[str, ...] = (
    "-std=c99",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wconversion",
    "-Wshadow",
    "-Wcast-qual",
    "-Wdouble-promotion",
    "-Wstrict-prototypes",
    "-Wundef",
    "-Wmissing-prototypes",
    "-Wvla",
    "-Wnull-dereference",
)
"""The strict-warnings compile's flags (both compilers accept all of them)."""

_CLANG_TIDY_CHECKS = (
    "-*,clang-analyzer-*,bugprone-*,-bugprone-easily-swappable-parameters"
)
_CPPCHECK_TEMPLATE = "{file}:{line}:{column}: {severity}: {message} [{id}]"
_VERSION_PROBE_TIMEOUT_S = 10.0

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


class CheckerRun(BaseModel):
    """One checker's provenance: what it is, how it ran, or why it did not."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    """One of :data:`CHECKERS`."""

    status: Literal["ran", "skipped"]
    program: str | None = None
    """The program name found on ``PATH`` (``"gcc-16"``, ``"clang"``)."""

    version: str | None = None
    """The first line of ``<program> --version`` that carries a version."""

    argv: tuple[str, ...] = ()
    """The command that ran (empty when skipped)."""

    returncode: int | None = None
    reason: str | None = None
    """Why the checker was skipped (``None`` when it ran)."""


class StaticFinding(BaseModel):
    """One diagnostic a checker reported."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checker: str
    file: str
    """Basename of the file the diagnostic points at."""

    line: int
    column: int
    """``0`` when the checker gave no column."""

    severity: str
    """``warning`` / ``error``, or cppcheck's ``style`` / ``portability`` / ..."""

    rule: str
    """The flag or check that fired (``-Wconversion``, ``core.NullDereference``,
    ``-Wanalyzer-null-dereference``); the severity when the checker named none."""

    message: str
    justification: str | None = None

    @property
    def key(self) -> str:
        """``"<checker>:<rule>:<file>:<line>"`` — the key that justifies this
        checker's report of the finding."""
        return f"{self.checker}:{self.rule}:{self.file}:{self.line}"

    @property
    def location(self) -> str:
        """``"<rule>:<file>:<line>"`` — the key that justifies the finding at
        this line, whichever checker reports it."""
        return f"{self.rule}:{self.file}:{self.line}"

    @property
    def justified(self) -> bool:
        return self.justification is not None


class StaticCheckReport(BaseModel):
    """What :func:`check_generated_c` ran and found."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checkers: tuple[CheckerRun, ...]
    findings: tuple[StaticFinding, ...]
    """Every finding, justified or not, in checker order then file/line."""

    unused_justifications: tuple[str, ...] = ()
    """Justification keys that matched no finding."""

    @property
    def ran(self) -> tuple[CheckerRun, ...]:
        """The checkers that ran."""
        return tuple(c for c in self.checkers if c.status == "ran")

    @property
    def unjustified(self) -> tuple[StaticFinding, ...]:
        """The findings no justification covers."""
        return tuple(f for f in self.findings if not f.justified)

    @property
    def passed(self) -> bool:
        """No unjustified finding, and at least one checker ran."""
        return bool(self.ran) and not self.unjustified

    def assert_clean(self) -> None:
        """Raise unless :attr:`passed`; how a build fails on a finding.

        Raises
        ------
        ToolchainError
            No checker ran, or some finding is unjustified (each is listed
            with the key that would justify it).
        """
        if not self.ran:
            reasons = "; ".join(f"{c.name}: {c.reason}" for c in self.checkers)
            raise ToolchainError(
                "no static checker ran on the generated C "
                f"({reasons or 'none requested'})."
            )
        bad = self.unjustified
        if bad:
            lines = "\n".join(
                f"  {f.checker} {f.file}:{f.line}:{f.column}: [{f.rule}] {f.message}"
                f"  (key {f.location!r}, or {f.key!r} for this checker alone)"
                for f in bad
            )
            raise ToolchainError(
                f"{len(bad)} unjustified static-check finding(s) in the generated "
                f"C:\n{lines}\nFix the code, or pass a justification keyed by the "
                "finding's key, '<checker>:<rule>', or the bare rule."
            )

    def manifest_entries(self) -> dict[str, str]:
        """Deterministic ``toolchain_versions`` entries for the build manifest.

        * ``"static-check:<checker>"`` → its version, or ``"skipped: <reason>"``;
        * ``"static-check-findings:<checker>"`` → the finding count (ran only);
        * ``"static-check-finding:<checker>:<i>"`` →
          ``"<file>:<line>: [<rule>] <message>[ | justified: <text>]"`` for the
          checker's ``i``-th finding (from 0, in report order).

        Files are basenames; no entry carries an absolute path.
        """
        entries: dict[str, str] = {}
        for run in self.checkers:
            if run.status != "ran":
                entries[f"static-check:{run.name}"] = f"skipped: {run.reason}"
                continue
            entries[f"static-check:{run.name}"] = run.version or "unknown"
            mine = [f for f in self.findings if f.checker == run.name]
            entries[f"static-check-findings:{run.name}"] = str(len(mine))
            for i, f in enumerate(mine):
                text = f"{f.file}:{f.line}: [{f.rule}] {f.message}"
                if f.justification is not None:
                    text += f" | justified: {f.justification}"
                entries[f"static-check-finding:{run.name}:{i}"] = text
        return dict(sorted(entries.items()))


# ---------------------------------------------------------------------------
# Running the checkers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tool:
    program: str
    path: str
    version: str


def check_generated_c(
    paths: PathLike | Iterable[PathLike],
    *,
    include_dirs: Sequence[PathLike] = (),
    justifications: Mapping[str, str] | None = None,
    checkers: Sequence[str] | None = None,
    timeout_s: float = 120.0,
) -> StaticCheckReport:
    """Run the static checkers this host has over generated C.

    Args
    ----
    paths
        One ``.c`` translation unit or several (headers go through
        ``include_dirs``).
    include_dirs
        ``-I`` directories for every checker.
    justifications
        Accepted findings, keyed as the module docstring describes.
    checkers
        A subset of :data:`CHECKERS` to run (default: all). An absent one is
        reported skipped.
    timeout_s
        Per-checker timeout.

    Returns
    -------
    StaticCheckReport
        Call :meth:`StaticCheckReport.assert_clean` to fail on a finding.

    Raises
    ------
    ToolchainError
        Unknown checker name; a path that is missing or not a ``.c``
        file; an empty justification; a checker that ran but failed
        without a diagnostic (crash, timeout, unparseable error).
    """
    sources = _resolve_sources(paths)
    includes = tuple(str(Path(d).resolve()) for d in include_dirs)
    wanted = _resolve_checkers(checkers)
    justify = dict(justifications or {})
    for key, text in justify.items():
        if not isinstance(text, str) or not text.strip():
            raise ToolchainError(f"justification for {key!r} is empty.")

    runs: list[CheckerRun] = []
    findings: list[StaticFinding] = []
    probe_cache: dict[str, _Tool | str] = {}
    strip_dirs = sorted({str(Path(s).parent) for s in sources} | set(includes))

    for name in wanted:
        tool = _tool_for(name, probe_cache)
        if isinstance(tool, str):
            runs.append(CheckerRun(name=name, status="skipped", reason=tool))
            continue
        argv = _argv_for(name, tool, sources, includes)
        with tempfile.TemporaryDirectory(prefix="jaxility-static-check-") as cwd:
            completed = _run_checker(name, argv, cwd=cwd, timeout_s=timeout_s)
            output = (completed.stdout or "") + "\n" + (completed.stderr or "")
            found = _parse_diagnostics(
                output, checker=name, strip_dirs=(*strip_dirs, cwd)
            )
        if name == "cppcheck":
            found = [f for f in found if f.severity != "information"]
        if completed.returncode != 0 and not any(f.severity == "error" for f in found):
            raise ToolchainError(
                f"static checker {name!r} ({tool.program}) exited with code "
                f"{completed.returncode} without reporting a diagnostic.\n"
                f"argv: {argv!r}\nstderr:\n{completed.stderr}"
            )
        runs.append(
            CheckerRun(
                name=name,
                status="ran",
                program=tool.program,
                version=tool.version,
                argv=argv,
                returncode=completed.returncode,
            )
        )
        findings.extend(found)

    order = {name: i for i, name in enumerate(CHECKERS)}
    unique = {
        (f.checker, f.file, f.line, f.column, f.severity, f.rule, f.message): f
        for f in findings
    }
    ordered = sorted(
        unique.values(),
        key=lambda f: (order[f.checker], f.file, f.line, f.column, f.rule, f.message),
    )
    used: set[str] = set()
    justified: list[StaticFinding] = []
    for f in ordered:
        for key in (f.key, f.location, f"{f.checker}:{f.rule}", f.rule):
            if key in justify:
                used.add(key)
                f = f.model_copy(update={"justification": justify[key]})
                break
        justified.append(f)

    return StaticCheckReport(
        checkers=tuple(runs),
        findings=tuple(justified),
        unused_justifications=tuple(sorted(set(justify) - used)),
    )


def _resolve_sources(paths: PathLike | Iterable[PathLike]) -> tuple[str, ...]:
    items: list[PathLike]
    if isinstance(paths, (str, os.PathLike)):
        items = [paths]
    else:
        items = list(paths)
    if not items:
        raise ToolchainError("check_generated_c needs at least one .c file.")
    resolved = []
    for item in items:
        p = Path(item)
        if p.suffix != ".c":
            raise ToolchainError(
                f"{p.name!r} is not a .c translation unit; pass headers through "
                "include_dirs."
            )
        if not p.is_file():
            raise ToolchainError(f"generated C file {str(p)!r} does not exist.")
        resolved.append(str(p.resolve()))
    return tuple(resolved)


def _resolve_checkers(checkers: Sequence[str] | None) -> tuple[str, ...]:
    if checkers is None:
        return CHECKERS
    if isinstance(checkers, str):
        checkers = (checkers,)
    unknown = [c for c in checkers if c not in CHECKERS]
    if unknown:
        raise ToolchainError(
            f"unknown static checker(s) {unknown!r}; known: {list(CHECKERS)!r}."
        )
    return tuple(c for c in CHECKERS if c in checkers)


def _tool_for(name: str, cache: dict[str, _Tool | str]) -> _Tool | str:
    """The program behind a checker, or why it is unavailable."""
    family = {
        "clang-analyzer": "clang",
        "clang-warnings": "clang",
        "gcc-analyzer": "gcc",
        "gcc-warnings": "gcc",
    }.get(name, name)
    if family not in cache:
        cache[family] = _find_gcc() if family == "gcc" else _probe(family)
    return cache[family]


def _probe(program: str) -> _Tool | str:
    path = shutil.which(program)
    if path is None:
        return "not found on PATH"
    output = _version_output(path)
    if output is None:
        return f"{program} --version failed"
    return _Tool(program=program, path=path, version=_version_line(output))


def _find_gcc() -> _Tool | str:
    rejected: list[str] = []
    for program in GCC_CANDIDATES:
        path = shutil.which(program)
        if path is None:
            continue
        output = _version_output(path)
        if output is None:
            rejected.append(f"{program} --version failed")
            continue
        if "clang" in output.lower() or not (
            "GCC" in output or "Free Software Foundation" in output
        ):
            rejected.append(f"{program} is not GCC")
            continue
        return _Tool(program=program, path=path, version=_version_line(output))
    detail = f" ({'; '.join(rejected)})" if rejected else ""
    return f"no GCC found on PATH among {', '.join(GCC_CANDIDATES)}{detail}"


def _version_output(path: str) -> str | None:
    try:
        completed = subprocess.run(
            [path, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=_VERSION_PROBE_TIMEOUT_S,
            env=_checker_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    return (completed.stdout or "") + (completed.stderr or "")


_VERSION_NUMBER = re.compile(r"\d+\.\d+")


def _version_line(output: str) -> str:
    for line in output.splitlines():
        if _VERSION_NUMBER.search(line):
            return line.strip()
    first = output.strip().splitlines()
    return first[0].strip() if first else "unknown"


def _checker_env() -> dict[str, str]:
    # English, uncoloured diagnostics whatever the caller's locale: the
    # parser reads "warning:" / "error:".
    env = dict(os.environ)
    env.update({"LC_ALL": "C", "LANG": "C", "LC_MESSAGES": "C"})
    env.pop("GCC_COLORS", None)
    return env


def _argv_for(
    name: str,
    tool: _Tool,
    sources: tuple[str, ...],
    includes: tuple[str, ...],
) -> tuple[str, ...]:
    inc = tuple(f"-I{d}" for d in includes)
    clang_plain = ("-fno-color-diagnostics", "-fno-caret-diagnostics")
    if name == "clang-analyzer":
        return (
            tool.path,
            "--analyze",
            "--analyzer-output",
            "text",
            "-std=c99",
            *clang_plain,
            *inc,
            *sources,
        )
    if name == "gcc-analyzer":
        return (
            tool.path,
            "-fanalyzer",
            "-std=c99",
            "-fdiagnostics-plain-output",
            "-c",
            *inc,
            *sources,
        )
    if name == "clang-warnings":
        return (
            tool.path,
            *STRICT_WARNING_FLAGS,
            *clang_plain,
            "-fsyntax-only",
            *inc,
            *sources,
        )
    if name == "gcc-warnings":
        return (
            tool.path,
            *STRICT_WARNING_FLAGS,
            "-O2",
            "-fdiagnostics-plain-output",
            "-c",
            *inc,
            *sources,
        )
    if name == "cppcheck":
        return (
            tool.path,
            "--enable=warning,style,performance,portability",
            "--std=c99",
            "--inline-suppr",
            "--quiet",
            "--error-exitcode=0",
            f"--template={_CPPCHECK_TEMPLATE}",
            *inc,
            *sources,
        )
    # clang-tidy
    return (
        tool.path,
        "--quiet",
        f"--checks={_CLANG_TIDY_CHECKS}",
        *sources,
        "--",
        "-std=c99",
        *inc,
    )


def _run_checker(
    name: str, argv: tuple[str, ...], *, cwd: str, timeout_s: float
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(argv),
            cwd=cwd,
            env=_checker_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except OSError as exc:
        raise ToolchainError(
            f"failed to launch static checker {name!r}: {exc}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ToolchainError(
            f"static checker {name!r} timed out after {timeout_s}s.\nargv: {argv!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

_DIAGNOSTIC = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+)(?::(?P<column>\d+))?: "
    r"(?P<severity>fatal error|error|warning|style|performance|portability"
    r"|information): (?P<body>.*)$"
)
_TRAILING_TAG = re.compile(r"\s*\[(?P<tag>[^\[\]]+)\]\s*$")


def _parse_diagnostics(
    output: str, *, checker: str, strip_dirs: Sequence[str] = ()
) -> list[StaticFinding]:
    """Read ``file:line[:col]: severity: message [rule]`` lines; notes are dropped.

    GCC/Clang/clang-tidy print this form; cppcheck is given a template that
    does. The rule is the last bracketed tag (``[-Wshadow]``,
    ``[core.NullDereference]``, ``[CWE-476] [-Wanalyzer-null-dereference]``
    gives ``-Wanalyzer-null-dereference`` and keeps ``[CWE-476]`` in the
    message); a combined ``[-Werror,-Wshadow]`` gives its last part.
    """
    prefixes = sorted({d.rstrip("/\\") + os.sep for d in strip_dirs if d}, key=len)
    found: list[StaticFinding] = []
    for raw in output.splitlines():
        match = _DIAGNOSTIC.match(raw.strip())
        if match is None:
            continue
        body = match.group("body").strip()
        severity = match.group("severity")
        if severity == "fatal error":
            severity = "error"
        rule = severity
        tag = _TRAILING_TAG.search(body)
        if tag is not None:
            rule = tag.group("tag").split(",")[-1].strip()
            body = body[: tag.start()].rstrip()
        for prefix in reversed(prefixes):
            body = body.replace(prefix, "")
        found.append(
            StaticFinding(
                checker=checker,
                file=Path(match.group("file")).name,
                line=int(match.group("line")),
                column=int(match.group("column") or 0),
                severity=severity,
                rule=rule,
                message=body,
            )
        )
    return found
