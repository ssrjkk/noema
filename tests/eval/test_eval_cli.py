import json
import sys
from unittest.mock import AsyncMock

import pytest

from tests.eval import run_eval


@pytest.mark.parametrize(
    ("passed", "smoke", "expected"),
    [(True, False, 0), (False, False, 1), (False, True, 0)],
)
async def test_exit_status_and_report(tmp_path, monkeypatch, passed, smoke, expected):
    tasks = tmp_path / "tasks.json"
    tasks.write_text('[{"id":"test","task":"check"}]', encoding="utf-8")
    output = tmp_path / "result.json"
    argv = ["eval", "--tasks", str(tasks), "--output", str(output)]
    if smoke:
        argv.append("--smoke-only")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run_eval, "NoemaEngine", lambda **kwargs: AsyncMock())
    result = {
        "passed": passed,
        "judge_overall": float(passed),
        "duration_sec": 0,
        "red_flags_found": [],
    }
    monkeypatch.setattr(run_eval, "run_single_eval", AsyncMock(return_value=result))

    assert await run_eval.main() == expected
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["mode"] == ("smoke" if smoke else "quality")
    assert report["failed"] == int(not passed)


async def test_empty_smoke_run_fails(tmp_path, monkeypatch):
    tasks = tmp_path / "empty.json"
    tasks.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["eval", "--tasks", str(tasks), "--smoke-only"])
    with pytest.raises(SystemExit) as exc:
        await run_eval.main()
    assert exc.value.code == 2
