# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""Static checks on generated C run with whatever checkers the host has.

:func:`jaxility.lowering.check_generated_c` runs the compilers' own
analyzers, a strict-warnings compile, and cppcheck / clang-tidy when
installed; a missing checker is reported skipped, never an error. The tests
plant one bug of each kind and assert every checker that ran and can see it
names it, and that a finding fails :meth:`StaticCheckReport.assert_clean`
until it is justified.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jaxility import lowering
from jaxility.errors import ToolchainError
from jaxility.lowering import StaticCheckReport, check_generated_c
from jaxility.lowering.static_check import CHECKERS, _parse_diagnostics

CLEAN_C = """\
#include <stdint.h>

int32_t saturate_add(int32_t a, int32_t b);

int32_t saturate_add(int32_t a, int32_t b)
{
    int64_t sum = (int64_t)a + (int64_t)b;
    int32_t result;
    if (sum > (int64_t)INT32_MAX) {
        result = INT32_MAX;
    } else if (sum < (int64_t)INT32_MIN) {
        result = INT32_MIN;
    } else {
        result = (int32_t)sum;
    }
    return result;
}
"""

PLANTED_C = """\
#include <stddef.h>

int read_null(void);
int read_uninit(int flag);
int shadowed(int x);
short narrow(int x);

int read_null(void)
{
    int *p = NULL;
    return *p;
}

int read_uninit(int flag)
{
    int v;
    if (flag) {
        v = 1;
    }
    return v;
}

int shadowed(int x)
{
    int y = x;
    {
        int x = 2;
        y += x;
    }
    return y;
}

short narrow(int x)
{
    short s = x;
    return s;
}
"""

SHADOW_C = """\
int shadowed(int x);

int shadowed(int x)
{
    int y = x;
    {
        int x = 2;
        y += x;
    }
    return y;
}
"""

# bug -> (function it is planted in, {checker: rules that name it})
PLANTED = {
    "null-dereference": (
        "read_null",
        {
            "clang-analyzer": {"core.NullDereference"},
            "gcc-analyzer": {"-Wanalyzer-null-dereference"},
        },
    ),
    "uninitialized-read": (
        "read_uninit",
        {
            "clang-analyzer": {"core.uninitialized.UndefReturn"},
            "gcc-analyzer": {"-Wanalyzer-use-of-uninitialized-value"},
            "clang-warnings": {"-Wsometimes-uninitialized", "-Wuninitialized"},
        },
    ),
    "shadowed-variable": (
        "shadowed",
        {"clang-warnings": {"-Wshadow"}, "gcc-warnings": {"-Wshadow"}},
    ),
    "narrowing-conversion": (
        "narrow",
        {
            "clang-warnings": {"-Wimplicit-int-conversion", "-Wconversion"},
            "gcc-warnings": {"-Wconversion"},
        },
    ),
}


def _write(directory: Path, name: str, text: str) -> Path:
    path = directory / name
    path.write_text(text)
    return path


def _lines_of(source: str, function: str) -> range:
    """The 1-based line span of ``function``'s definition in ``source``."""
    lines = source.splitlines()
    start = next(
        i
        for i, line in enumerate(lines, 1)
        if f" {function}(" in line and not line.endswith(";")
    )
    end = next(i for i, line in enumerate(lines, 1) if i > start and line == "}")
    return range(start, end + 1)


def _ran(report: StaticCheckReport) -> set[str]:
    return {c.name for c in report.ran}


def _require_ran(report: StaticCheckReport, wanted: set[str] | None = None) -> None:
    ran = _ran(report)
    if not ran or (wanted is not None and not ran & wanted):
        pytest.skip("no C compiler checker (clang or GCC) is installed on this host")


@pytest.fixture(scope="module")
def planted_report(tmp_path_factory: pytest.TempPathFactory) -> StaticCheckReport:
    src = _write(tmp_path_factory.mktemp("planted"), "bugs.c", PLANTED_C)
    return check_generated_c(src)


@pytest.mark.unit
def test_clean_file_passes_with_each_available_checker_versioned(
    tmp_path: Path,
) -> None:
    report = check_generated_c(_write(tmp_path, "clean.c", CLEAN_C))
    _require_ran(report)

    assert [c.name for c in report.checkers] == list(CHECKERS)
    assert report.findings == ()
    assert report.passed
    report.assert_clean()
    for run in report.checkers:
        if run.status == "ran":
            assert run.version and any(ch.isdigit() for ch in run.version)
            assert run.program and run.argv and run.reason is None
        else:
            assert run.reason and run.version is None and run.argv == ()


@pytest.mark.unit
@pytest.mark.parametrize("bug", sorted(PLANTED))
def test_planted_bug_is_named_by_each_checker_that_sees_it(
    planted_report: StaticCheckReport, bug: str
) -> None:
    function, expected = PLANTED[bug]
    _require_ran(planted_report, set(expected))
    span = _lines_of(PLANTED_C, function)

    for checker, rules in expected.items():
        if checker not in _ran(planted_report):
            continue
        hits = [
            f
            for f in planted_report.findings
            if f.checker == checker
            and f.rule in rules
            and f.file == "bugs.c"
            and f.line in span
        ]
        reported = [
            (f.rule, f.line) for f in planted_report.findings if f.checker == checker
        ]
        assert hits, (
            f"{checker} did not report {bug} ({sorted(rules)}) in {function}(); "
            f"it reported {reported}"
        )
    assert not planted_report.passed


@pytest.mark.unit
def test_unjustified_finding_makes_assert_clean_raise(tmp_path: Path) -> None:
    src = _write(tmp_path, "shadow.c", SHADOW_C)
    report = check_generated_c(src, checkers=("clang-warnings", "gcc-warnings"))
    _require_ran(report)

    assert report.unjustified and not report.passed
    with pytest.raises(ToolchainError) as exc_info:
        report.assert_clean()
    message = str(exc_info.value)
    for finding in report.unjustified:
        assert finding.key in message
        assert finding.rule == "-Wshadow"


@pytest.mark.unit
def test_justified_finding_passes_by_key_or_by_bare_rule(tmp_path: Path) -> None:
    src = _write(tmp_path, "shadow.c", SHADOW_C)
    first = check_generated_c(src, checkers=("clang-warnings", "gcc-warnings"))
    _require_ran(first)

    by_key = {f.key: "inner x is a deliberate local copy" for f in first.findings}
    keyed = check_generated_c(
        src,
        checkers=("clang-warnings", "gcc-warnings"),
        justifications={**by_key, "gcc-warnings:-Wvla:shadow.c:1": "stale"},
    )
    assert keyed.passed
    keyed.assert_clean()
    assert all(f.justification for f in keyed.findings)
    assert keyed.unused_justifications == ("gcc-warnings:-Wvla:shadow.c:1",)

    by_rule = check_generated_c(
        src,
        checkers=("clang-warnings", "gcc-warnings"),
        justifications={"-Wshadow": "accepted in generated scopes"},
    )
    assert by_rule.passed
    assert {f.justification for f in by_rule.findings} == {
        "accepted in generated scopes"
    }


@pytest.mark.unit
def test_absent_checker_is_reported_skipped_not_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = _write(tmp_path, "clean.c", CLEAN_C)
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    report = check_generated_c(
        src, checkers=("cppcheck", "clang-tidy", "clang-analyzer", "gcc-analyzer")
    )

    assert [c.name for c in report.checkers] == [
        "clang-analyzer",
        "gcc-analyzer",
        "cppcheck",
        "clang-tidy",
    ]
    assert all(c.status == "skipped" for c in report.checkers)
    by_name = {c.name: c for c in report.checkers}
    assert by_name["cppcheck"].reason == "not found on PATH"
    assert by_name["clang-tidy"].reason == "not found on PATH"
    assert "no GCC found on PATH" in (by_name["gcc-analyzer"].reason or "")
    # Nothing ran, so nothing passed — and the manifest says why.
    assert not report.passed
    with pytest.raises(ToolchainError, match="no static checker ran"):
        report.assert_clean()
    assert report.manifest_entries()["static-check:cppcheck"] == (
        "skipped: not found on PATH"
    )


@pytest.mark.unit
def test_manifest_entries_carry_name_version_and_every_finding(
    planted_report: StaticCheckReport, tmp_path: Path
) -> None:
    _require_ran(planted_report)
    entries = planted_report.manifest_entries()

    assert list(entries) == sorted(entries)
    for run in planted_report.checkers:
        if run.status == "skipped":
            assert entries[f"static-check:{run.name}"] == f"skipped: {run.reason}"
            continue
        assert entries[f"static-check:{run.name}"] == run.version
        mine = [f for f in planted_report.findings if f.checker == run.name]
        assert entries[f"static-check-findings:{run.name}"] == str(len(mine))
        for i, finding in enumerate(mine):
            assert entries[f"static-check-finding:{run.name}:{i}"] == (
                f"bugs.c:{finding.line}: [{finding.rule}] {finding.message}"
            )
    n_finding_entries = sum(k.startswith("static-check-finding:") for k in entries)
    assert n_finding_entries == len(planted_report.findings) > 0
    source_dir = str(Path(planted_report.ran[0].argv[-1]).parent)
    assert not any(source_dir in v for v in entries.values())

    # A justification travels into the entry.
    src = _write(tmp_path, "shadow.c", SHADOW_C)
    justified = check_generated_c(
        src,
        checkers=("gcc-warnings", "clang-warnings"),
        justifications={"-Wshadow": "ok"},
    )
    finding_values = [
        v
        for k, v in justified.manifest_entries().items()
        if k.startswith("static-check-finding:")
    ]
    assert finding_values
    for value in finding_values:
        assert value.startswith("shadow.c:") and "[-Wshadow]" in value
        assert value.endswith(" | justified: ok")


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"checkers": ("lint",)}, "unknown static checker"),
        ({"justifications": {"-Wshadow": " "}}, "justification"),
    ],
)
def test_bad_arguments_raise_toolchain_error(
    tmp_path: Path, kwargs: dict[str, object], match: str
) -> None:
    src = _write(tmp_path, "clean.c", CLEAN_C)
    with pytest.raises(ToolchainError, match=match):
        check_generated_c(src, **kwargs)  # type: ignore[arg-type]


@pytest.mark.unit
def test_missing_or_non_c_path_raises(tmp_path: Path) -> None:
    with pytest.raises(ToolchainError, match="does not exist"):
        check_generated_c(tmp_path / "absent.c")
    header = _write(tmp_path, "pi_step.h", "int f(void);\n")
    with pytest.raises(ToolchainError, match="include_dirs"):
        check_generated_c(header)


@pytest.mark.unit
def test_parser_reads_each_checker_output_form() -> None:
    output = "\n".join(
        [
            "/abs/gen/bugs.c: In function 'read_null':",
            "/abs/gen/bugs.c:11:12: warning: dereference of NULL 'p' [CWE-476] "
            "[-Wanalyzer-null-dereference]",
            "/abs/gen/bugs.c:10:10: note: (1) 'p' is NULL",
            "/abs/gen/bugs.c:27:13: warning: declaration shadows a local variable "
            "[-Werror,-Wshadow]",
            # cppcheck through the template check_generated_c gives it
            "/abs/gen/bugs.c:20:12: error: Uninitialized variable: v [uninitvar]",
            "/abs/gen/bugs.c:35:0: style: The scope of the variable 'k' can be "
            "reduced. [variableScope]",
            # clang-tidy
            "/abs/gen/bugs.c:11:12: warning: Dereference of null pointer "
            "[clang-analyzer-core.NullDereference]",
            # no column, no rule
            "/abs/gen/bugs.c:3: fatal error: /abs/gen/missing.h: No such file",
            "2 warnings generated.",
        ]
    )
    found = _parse_diagnostics(output, checker="gcc-analyzer", strip_dirs=("/abs/gen",))

    assert [(f.line, f.column, f.severity, f.rule) for f in found] == [
        (11, 12, "warning", "-Wanalyzer-null-dereference"),
        (27, 13, "warning", "-Wshadow"),
        (20, 12, "error", "uninitvar"),
        (35, 0, "style", "variableScope"),
        (11, 12, "warning", "clang-analyzer-core.NullDereference"),
        (3, 0, "error", "error"),
    ]
    assert found[0].message == "dereference of NULL 'p' [CWE-476]"
    assert found[-1].message == "missing.h: No such file"
    assert {f.file for f in found} == {"bugs.c"}


@pytest.mark.unit
def test_casadi_generated_c_check_completes_and_records_checkers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("casadi")
    from jaxility.lowering import translate

    cf = translate(lambda e, x: (x + 0.001 * e, 2.0 * e + x), in_shapes=((), ()))
    monkeypatch.chdir(tmp_path)
    cf.fn.generate("pi_step.c")

    report = lowering.check_generated_c("pi_step.c")

    assert [c.name for c in report.checkers] == list(CHECKERS)
    for run in report.checkers:
        assert (run.status == "ran") == (run.version is not None)
    assert {f.file for f in report.findings} <= {"pi_step.c"}
