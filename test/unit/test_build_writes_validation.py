# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The Jaxility Authors

"""``jaxility build`` writes the translation-validation report.

The build validates the controller it built against its source (the zoo
entry's JAX dynamics) and writes the report beside the manifest as
``validation.json``; the manifest names the report's hash, whether it passed
and its stages. The record sits outside the manifest's content hash (the
report binds to that hash), and ``jaxility verify`` checks the report against
both.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import jax
import pytest

from jaxility.cli import main as cli_main
from jaxility.manifest.models import Manifest
from jaxility.testing import TranslationValidationReport

jax.config.update("jax_enable_x64", True)


def _tera_available() -> bool:
    root = os.environ.get("ACADOS_SOURCE_DIR")
    if root and (Path(root) / "bin" / "t_renderer").exists():
        return True
    return shutil.which("t_renderer") is not None


pytestmark = pytest.mark.skipif(
    not _tera_available(), reason="t_renderer required for host build"
)


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    pytest.importorskip("jaxterity")
    out = tmp_path_factory.mktemp("cartpole-host")
    import contextlib
    import io

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = cli_main(
            ["build", "cartpole", "--target", "host", "--work-dir", str(out)]
        )
    assert code == 0, buffer.getvalue()
    return json.loads(buffer.getvalue().strip().splitlines()[-1]), out


@pytest.mark.unit
def test_the_build_writes_its_validation_report_beside_the_manifest(built) -> None:
    said, out = built
    report_path = Path(said["validation_path"])
    assert report_path == out / "validation.json" and report_path.is_file()
    report = TranslationValidationReport.model_validate_json(report_path.read_text())
    assert report.overall_passed, report.model_dump_json(indent=2)
    assert report.stages_covered == ["jax_to_casadi", "casadi_to_acados_c_host"]
    assert said["validation_passed"] is True
    assert said["validation_hash_hex"] == report.content_hash().hex()


@pytest.mark.unit
def test_the_manifest_names_the_reports_hash_and_whether_it_passed(built) -> None:
    said, out = built
    manifest = Manifest.model_validate_json((out / "manifest.json").read_text())
    report = TranslationValidationReport.model_validate_json(
        (out / "validation.json").read_text()
    )
    record = manifest.validation
    assert record is not None
    assert record.file == "validation.json"
    assert record.report_hash == report.content_hash()
    assert record.passed is True
    assert record.stages_covered == report.stages_covered
    # The report binds to the manifest's content hash, which the record is outside.
    assert report.manifest_content_hash == manifest.content_hash()
    assert manifest.content_hash().hex() == said["manifest_content_hash_hex"]


@pytest.mark.unit
def test_verify_checks_the_report_against_the_manifest(
    built, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out = built
    assert cli_main(["verify", str(out / "manifest.json")]) == 0
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["ok"] is True and verdict["validation_matches"] is True

    # A report changed after the build no longer matches the manifest.
    copy = tmp_path / "copy"
    shutil.copytree(out, copy, ignore=shutil.ignore_patterns("c_generated_code"))
    changed = json.loads((copy / "validation.json").read_text())
    changed["overall_passed"] = not changed["overall_passed"]
    (copy / "validation.json").write_text(json.dumps(changed))
    assert cli_main(["verify", str(copy / "manifest.json")]) == 40
    verdict = json.loads(capsys.readouterr().out)
    assert verdict["ok"] is False and verdict["validation_matches"] is False
    assert "validation.json" in verdict["reason"]


@pytest.mark.unit
def test_generated_dynamics_are_judged_without_a_translation_stage(
    tmp_path: Path,
) -> None:
    """With no JAX source (dynamics generated as CasADi), the compiled stage is
    judged against the CasADi function and the translation stage is said not
    covered, with why."""
    import jax.numpy as jnp

    from jaxility.api import build_spec
    from jaxility.lowering import translate
    from jaxility.templates import lqr

    def msd(x, u):
        return jnp.array([x[1], (u[0] - 0.4 * x[1] - 2.0 * x[0]) / 2.0])

    cf = translate(msd, in_shapes=((2,), (1,)), name="msd_generated")
    spec = lqr(
        cf, Q=(10.0, 1.0), R=(0.1,), initial_state=(0.1, 0.0), name="msd_generated"
    )
    bundle = build_spec(
        cf, spec, target="host", source_attestation_handle=bytes(32), work_dir=tmp_path
    )
    report = TranslationValidationReport.model_validate_json(
        (tmp_path / "validation.json").read_text()
    )
    assert report.stages_covered == ["casadi_to_acados_c_host"]
    assert "jax_to_casadi" in report.stages_not_covered
    assert "no JAX source" in report.not_covered_why["jax_to_casadi"]
    assert report.overall_passed
    assert bundle.manifest.validation is not None and bundle.manifest.validation.passed
