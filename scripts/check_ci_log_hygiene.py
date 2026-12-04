"""Fail a run whose logs contain an upload rejection that its step ignored.

Codecov uploads in this repository printed ``Token required - not valid tokenless
upload`` in all six matrix jobs while every step stayed green, because the action
ran with ``fail_ci_if_error: false``. The check list cannot see that, so this script
reads the logs of a run and fails when a rejected upload is hidden inside them.

Usage::

    python scripts/check_ci_log_hygiene.py --run <run-id>              # from CI
    python scripts/check_ci_log_hygiene.py <run-logs.zip | extracted-dir>

``--run`` needs ``GITHUB_TOKEN`` (the job's ``secrets.GITHUB_TOKEN``, which the
guard job scopes to ``actions: read``) and reads ``GITHUB_API_URL`` and
``GITHUB_REPOSITORY``, both set by the runner. It pulls each finished job's own log
rather than the run-wide archive because that archive only exists once the *whole*
run is over: in run 47392075618 the guard started at 18:02:23 with all six matrix
jobs already completed (17:59:13-18:02:21) and still got ``404`` on six attempts,
while a single job log is readable the moment that job ends (job 145248260082:
``BlobNotFound`` at 17:58:55 while it ran, ``Last-Modified 18:00:09`` - exactly its
``completed_at`` - afterwards).

Exactly one job in the run cannot have a log while the guard runs: the guard itself, for
the same reason - run 47396493270 died on ``job 145268901856 ... The specified blob does
not exist``, which is the job doing the reading. That one is skipped; more than one
unfinished job is an error, because the guard's ``needs`` covers every other job.

Exit code is 1 when a marker is found, when a finished job has no readable log, when more
than one job is still running, or when no log text could be read at all (an empty scan
proves nothing), 0 otherwise.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
import zipfile

# Verbatim tail of the Codecov CLI line: the step printed this and exited 0.
MARKERS = ("Token required - not valid tokenless upload",)

# A job log blob appears when the job ends; allow for the write lag between the
# dependency finishing and this job starting. Four tries over 15s per job keeps the
# whole scan inside the job's timeout-minutes.
LOG_ATTEMPTS = 4
LOG_RETRY_SECONDS = 5


def log_texts(target: pathlib.Path) -> list[tuple[str, str]]:
    """Every readable log inside ``target``, as ``(source name, text)`` pairs."""
    if target.is_dir():
        return [
            (str(path.relative_to(target)), path.read_text(encoding="utf-8", errors="replace"))
            for path in sorted(target.rglob("*"))
            if path.is_file()
        ]
    with zipfile.ZipFile(target) as archive:
        return [
            (name, archive.read(name).decode("utf-8", "replace"))
            for name in sorted(archive.namelist())
            if not name.endswith("/")
        ]


def find_ignored_failures(texts: list[tuple[str, str]]) -> list[str]:
    """Return ``"<log>: <marker>"`` for every rejected upload found in ``texts``."""
    return [f"{name}: {marker}" for name, text in texts for marker in MARKERS if marker in text]


def _require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"FAIL  {name} is not set, so the run logs cannot be authenticated")
    return value


def _headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "noema-ci-log-guard",
    }


def _get(url: str, token: str) -> bytes:
    request = urllib.request.Request(url, headers=_headers(token))
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


class _StopAtRedirect(urllib.request.HTTPRedirectHandler):
    """Hand back the Location header instead of following it."""

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def _log_body(url: str, token: str) -> bytes:
    """Read one job log. The API redirects to blob storage, which rejects the
    runner's bearer token with ``401``, so the redirect target is fetched without it."""
    request = urllib.request.Request(url, headers=_headers(token))
    try:
        with urllib.request.build_opener(_StopAtRedirect).open(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        location = exc.headers.get("Location", "")
    if not location:
        raise OSError(f"{url} returned no redirect target")
    with urllib.request.urlopen(location, timeout=60) as response:
        return response.read()


def _job_texts(api: str, repo: str, token: str, run_id: str) -> list[tuple[str, str]]:
    jobs: list[dict] = []
    page = 1
    while True:
        payload = json.loads(
            _get(f"{api}/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100&page={page}", token)
        )
        jobs.extend(payload["jobs"])
        if len(jobs) >= payload["total_count"]:
            break
        page += 1

    texts: list[tuple[str, str]] = []
    unfinished = [job for job in jobs if job["status"] != "completed"]
    for job in unfinished:
        print(f"  no log yet for {job['name']} (job {job['id']}): status={job['status']}")
    if len(unfinished) > 1:
        raise SystemExit(
            f"FAIL  {len(unfinished)} jobs had not finished when this scan ran, so the run "
            "could not be read whole; a job missing from the guard's needs is the reason"
        )
    for job in jobs:
        name = f"{job['name']} (job {job['id']})"
        if job["status"] != "completed":
            continue
        if job["conclusion"] == "skipped":
            print(f"  skipped job wrote no log: {name}")
            continue
        for _ in range(LOG_ATTEMPTS):
            try:
                body = _log_body(f"{api}/repos/{repo}/actions/jobs/{job['id']}/logs", token)
            except OSError as exc:
                print(f"  {name}: log not readable ({exc}), retrying in {LOG_RETRY_SECONDS}s")
                time.sleep(LOG_RETRY_SECONDS)
            else:
                texts.append((name, body.decode("utf-8", "replace")))
                break
        else:
            raise SystemExit(
                f"FAIL  {name} finished but its log stayed unreadable; a scan that "
                "misses a job proves nothing"
            )
    return texts


def run_job_logs(run_id: str) -> list[tuple[str, str]]:
    """Every log the API has for ``run_id``, as ``(job name, text)`` pairs."""
    token = _require_env("GITHUB_TOKEN")
    repo = _require_env("GITHUB_REPOSITORY")
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    return _job_texts(api, repo, token, run_id)


def main(argv: list[str]) -> int:
    args = argv[1:]
    if args[:1] == ["--run"] and len(args) == 2:
        target = f"run {args[1]}"
        texts = run_job_logs(args[1])
    elif len(args) == 1:
        target = args[0]
        path = pathlib.Path(target)
        if not path.exists():
            print(f"FAIL  {target} does not exist")
            return 1
        texts = log_texts(path)
    else:
        print(__doc__)
        return 2
    if not texts:
        print(f"FAIL  {target} held no log files, so nothing was checked")
        return 1
    failures = find_ignored_failures(texts)
    if failures:
        print(f"FAIL  {len(failures)} ignored upload failure(s) across {len(texts)} log file(s):")
        for failure in failures:
            print(f"  {failure}")
        print(
            "A step reported success while the service rejected its payload. Drop the dead "
            "uploader or give it real credentials; do not silence it a third time."
        )
        return 1
    print(f"OK  {len(texts)} log file(s) scanned, no ignored upload failures")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
