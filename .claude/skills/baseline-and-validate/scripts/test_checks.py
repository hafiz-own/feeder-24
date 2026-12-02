import json

import checks
import pandas as pd
import pytest


def test_log_appends_rows_and_refuses_smoke(tmp_path):
    notes = tmp_path / "NOTES.md"
    notes.write_text(f"## Scores\n\n{checks.HEADER}\n|---|---|---|---|---|\n| | | | | |\n\n## Next\n")
    run = tmp_path / "base-v1"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"smoke": False, "split": "group", "cv": {"auc": 0.9}}))
    for change in ("first", "second | piped"):
        checks.main(["log", str(run), "--change", change, "--notes", str(notes)])
    lines = notes.read_text().splitlines()
    assert "| | | | | |" not in lines
    assert "first" in lines[4] and "second / piped" in lines[5] and "auc 0.9 (group split)" in lines[5]
    assert lines[-1] == "## Next"
    (run / "metrics.json").write_text(json.dumps({"smoke": True, "cv": {}}))
    with pytest.raises(SystemExit):
        checks.main(["log", str(run), "--change", "x", "--notes", str(notes)])


def test_submission_problems():
    sample = pd.DataFrame({"id": [1, 2, 3], "y": [0.0, 0.0, 0.0]})
    assert checks.submission_problems(sample.assign(y=[0.1, 0.2, 0.3]), sample) == []
    for bad in (sample.iloc[:2], sample.rename(columns={"y": "z"}), sample.iloc[::-1],
                sample.assign(y=[0.1, None, 0.3]), sample.assign(y=[float("inf"), 0, 0]),
                sample.assign(y=["a", "b", "c"]), sample.assign(id=[1, 1, 3])):
        assert checks.submission_problems(bad, sample), bad
