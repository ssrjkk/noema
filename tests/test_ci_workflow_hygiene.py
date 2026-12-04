"""Static gates over the CI workflows and the log scanner wired into them.

The Codecov step ran in every matrix job and always failed: the API answers
``Token required - not valid tokenless upload``, and this repository has no Actions
secrets at all (``GET /repos/ssrjkk/noema/actions/secrets`` -> ``total_count: 0``),
yet ``fail_ci_if_error: false`` made the step report success. Measured over all 12
job logs of run 47379342554: 6 of 6 ``Tests (...)`` logs carry that error line and
every one of them ends with ``outcome=success``. Nothing consumed the reports — no
``codecov.yml``, no badge in either README — so the uploader is gone rather than
broken. These gates keep the same shape of failure from coming back.
"""

from __future__ import annotations

import importlib.util
import pathlib
import zipfile

import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def _workflow_texts() -> dict[str, str]:
    texts = {
        path.name: path.read_text(encoding="utf-8") for path in sorted(WORKFLOWS.glob("*.y*ml"))
    }
    assert texts, f"no workflow files found under {WORKFLOWS}"
    return texts


def _scanner():
    spec = importlib.util.spec_from_file_location(
        "check_ci_log_hygiene", ROOT / "scripts" / "check_ci_log_hygiene.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_codecov_uploader_in_any_workflow():
    hits = [
        f"{name}:{number}"
        for name, text in _workflow_texts().items()
        for number, line in enumerate(text.splitlines(), start=1)
        if "codecov" in line.lower()
    ]
    assert not hits, (
        'Codecov rejects every upload from this repository ("Token required - not valid '
        f'tokenless upload") because no secret is configured, so the step only prints an '
        f"error and exits 0. Offending lines: {hits}"
    )


def test_no_step_is_told_to_ignore_its_own_failure():
    masked = [
        f"{name}:{number}"
        for name, text in _workflow_texts().items()
        for number, line in enumerate(text.splitlines(), start=1)
        if "fail_ci_if_error: false" in line
    ]
    assert not masked, (
        "a step that swallows its own failure turns a rejected upload into a green check "
        f"list. Offending lines: {masked}"
    )


def test_coverage_report_still_reaches_an_artifact():
    ci = _workflow_texts()["ci.yml"]
    assert "--cov-report=html" in ci, "coverage must still be measured by the matrix"
    assert "htmlcov/" in ci, "the readable report must still be uploaded for every OS"


def test_log_scanner_reads_every_job_of_the_run():
    jobs = yaml.safe_load(_workflow_texts()["ci.yml"])["jobs"]
    guard = jobs.get("ci-log-guard")
    assert guard, "ci-log-guard job is missing from ci.yml"
    uncovered = set(jobs) - {"ci-log-guard"} - set(guard["needs"])
    assert not uncovered, (
        "the scanner can only read logs of jobs that finished before it started, so a "
        f"job outside its needs makes the OK below the check list a lie: {sorted(uncovered)}"
    )
    assert guard.get("if") == "always()", (
        "gate is skipped on push runs; without always() the guard is skipped with it "
        "and the check list silently shows no guard"
    )
    runs = " ".join(str(step.get("run", "")) for step in guard["steps"])
    assert "/logs" not in runs, (
        "the run-wide log archive answers 404 until the whole run is over, so the guard "
        "must let the script fetch per-job logs instead of a logs URL"
    )
    assert "check_ci_log_hygiene.py --run" in runs, "the guard job must invoke the scanner"
    assert "actions: read" in yaml.dump(guard.get("permissions")), (
        "the job log endpoints are unreachable without actions:read"
    )


def test_scanner_flags_a_masked_upload_failure(tmp_path):
    marker_line = (
        "2026-12-04T16:49:05.522Z error - -- Upload queued for processing failed: "
        '{"message":"Token required - not valid tokenless upload"}'
    )
    archive = tmp_path / "logs.zip"
    with zipfile.ZipFile(archive, "w") as writer:
        writer.writestr("0_test/logs.txt", marker_line + "\n")
        writer.writestr("1_lint/logs.txt", "nothing to see\n")
    scanner = _scanner()
    texts = scanner.log_texts(archive)
    assert len(texts) == 2, "the scanner must read every log in the archive"
    assert scanner.find_ignored_failures(texts) == [f"0_test/logs.txt: {scanner.MARKERS[0]}"]


def test_scanner_stays_quiet_on_a_clean_run(tmp_path):
    archive = tmp_path / "logs.zip"
    with zipfile.ZipFile(archive, "w") as writer:
        writer.writestr("0_test/logs.txt", "6 passed\n")
    scanner = _scanner()
    assert scanner.find_ignored_failures(scanner.log_texts(archive)) == []
    assert scanner.main(["check_ci_log_hygiene", str(archive)]) == 0


def test_scanner_reports_an_empty_archive(tmp_path):
    archive = tmp_path / "empty.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    scanner = _scanner()
    assert scanner.main(["check_ci_log_hygiene", str(archive)]) == 1, (
        "a scan that read no logs proves nothing and must not pass silently"
    )
