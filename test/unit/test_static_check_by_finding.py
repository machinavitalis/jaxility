# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors
"""A justification names one finding, or a whole rule.

CasADi's generated C draws one ``-Wmissing-prototypes`` finding per function,
reported once by each compiler that runs. A justification keyed
``"<rule>:<file>:<line>"`` names one finding whichever compiler reports it,
so each function gets its own sentence while the rule-wide form
(``"-Wunused-parameter"``) still covers every finding of a rule.
"""

from __future__ import annotations

import shutil
from collections import defaultdict
from pathlib import Path

import pytest

from jaxility import build_function
from jaxility.errors import ToolchainError
from jaxility.lowering import StaticCheckReport, check_generated_c

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="host cc required")

WARNINGS = ("clang-warnings", "gcc-warnings")


def _pi(x, e):
    return x + 0.003 * e, 0.8 * e + x


def _generated(tmp_path: Path) -> Path:
    pytest.importorskip("casadi")
    from jaxility.lowering import translate

    cf = translate(_pi, in_shapes=((), ()), name="pi_step")
    out = tmp_path / "gen"
    out.mkdir()
    cf.fn.generate("pi_step.c", {"with_header": True})
    Path("pi_step.c").rename(out / "pi_step.c")
    Path("pi_step.h").rename(out / "pi_step.h")
    return out / "pi_step.c"


def _by_location(report: StaticCheckReport, rule: str) -> dict[str, list]:
    found: dict[str, list] = defaultdict(list)
    for f in report.findings:
        if f.rule == rule:
            found[f.location].append(f)
    return dict(found)


@pytest.mark.unit
def test_a_justification_names_one_finding_whichever_compiler_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    src = _generated(tmp_path)
    first = check_generated_c(src, checkers=WARNINGS)
    ran = {r.name for r in first.ran}
    if not ran:
        pytest.skip("no strict-warnings compiler on this host")
    protos = _by_location(first, "-Wmissing-prototypes")
    assert len(protos) >= 2
    for location, findings in protos.items():
        # one finding per compiler that ran, at one location
        assert sorted(f.checker for f in findings) == sorted(ran), location
        assert location == "-Wmissing-prototypes:{0.file}:{0.line}".format(findings[0])

    kept, *named = sorted(protos)
    sentences = {loc: f"{loc} is declared in the generated header" for loc in named}
    report = check_generated_c(
        src,
        checkers=WARNINGS,
        justifications={
            **sentences,
            "-Wunused-parameter": "CasADi's entry points keep their full signature",
            "-Wmissing-prototypes:pi_step.c:1": "stale",
        },
    )

    for f in report.findings:
        if f.rule == "-Wunused-parameter":
            assert f.justification == "CasADi's entry points keep their full signature"
        elif f.location in sentences:
            assert f.justification == sentences[f.location]
    # the one finding left out stays unjustified, from every compiler
    left = [f for f in report.unjustified]
    assert left and {f.location for f in left} == {kept}
    assert sorted(f.checker for f in left) == sorted(ran)
    with pytest.raises(ToolchainError) as info:
        report.assert_clean()
    assert kept in str(info.value)
    assert report.unused_justifications == ("-Wmissing-prototypes:pi_step.c:1",)

    # a finding's own key, naming its checker, is more specific still
    one = protos[named[0]][0]
    overridden = check_generated_c(
        src,
        checkers=WARNINGS,
        justifications={**sentences, one.key: "this compiler's report, apart"},
    )
    texts = {
        f.checker: f.justification
        for f in overridden.findings
        if f.location == named[0]
    }
    assert texts[one.checker] == "this compiler's report, apart"
    assert all(t == sentences[named[0]] for c, t in texts.items() if c != one.checker)


@pytest.mark.unit
def test_a_build_records_each_findings_own_justification(tmp_path: Path) -> None:
    probe = build_function(
        _pi,
        in_shapes=((), ()),
        name="pi_step",
        out_dir=tmp_path / "probe",
        static_check=True,
        justifications={"-Wmissing-prototypes": "x", "-Wunused-parameter": "y"},
    )
    protos = _by_location(probe.static_check, "-Wmissing-prototypes")
    if not protos:
        pytest.skip("no strict-warnings compiler on this host")
    sentences = {loc: f"{loc}: its prototype is in the header" for loc in protos}
    built = build_function(
        _pi,
        in_shapes=((), ()),
        name="pi_step",
        out_dir=tmp_path / "build",
        static_check=True,
        justifications={**sentences, "-Wunused-parameter": "kept signature"},
    )
    values = [
        v
        for k, v in built.manifest.toolchain_versions.items()
        if k.startswith("static-check-finding:") and "[-Wmissing-prototypes]" in v
    ]
    assert len(values) == sum(len(v) for v in protos.values())
    for value in values:
        where = value.split(":", 2)[:2]  # "<file>", "<line>"
        location = f"-Wmissing-prototypes:{where[0]}:{where[1]}"
        assert value.endswith(f" | justified: {sentences[location]}")
