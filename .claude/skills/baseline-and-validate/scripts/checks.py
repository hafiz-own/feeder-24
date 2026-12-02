"""Log a run's score to NOTES.md, or check a submission file before uploading it.

checks.py log outputs/runs/NAME-TIME --change "added date parts" [--leaderboard 0.81] [--keep yes]
checks.py submission SUBMISSION.csv data/sample_submission.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HEADER = "| Run name | Change | CV score | Leaderboard | Keep? |"


def log_score(run, change, leaderboard, keep, notes):
    result = json.loads((run / "metrics.json").read_text())
    if result["smoke"]:
        sys.exit("this is a smoke run, its score means nothing")
    score = ", ".join(f"{k} {v}" for k, v in result["cv"].items()) + f" ({result.get('split', '?')} split)"
    cells = [str(c).replace("|", "/").replace("\n", " ") for c in (run.name, change, score, leaderboard, keep)]
    row = "| " + " | ".join(cells) + " |"
    lines = notes.read_text().splitlines()
    if HEADER not in lines:
        sys.exit(f"score table not found in {notes}, expected the line: {HEADER}")
    end = lines.index(HEADER) + 2
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    if lines[end - 1].replace("|", "").strip() == "":  # the empty placeholder row
        end -= 1
        del lines[end]
    lines.insert(end, row)
    notes.write_text("\n".join(lines) + "\n")
    print(row)


def submission_problems(submission, sample):
    if list(submission.columns) != list(sample.columns):
        return [f"columns are {list(submission.columns)}, expected {list(sample.columns)}"]
    if len(submission) != len(sample):
        return [f"{len(submission)} rows, expected {len(sample)}"]
    problems = []
    key = sample.columns[0]
    if submission[key].duplicated().any():
        problems.append(f"duplicate values in {key}")
    if not np.array_equal(submission[key].astype(str).to_numpy(), sample[key].astype(str).to_numpy()):
        same = set(submission[key].astype(str)) == set(sample[key].astype(str))
        problems.append(f"{key}: {'same values in a different order' if same else 'values differ from the sample'}")
    for c in sample.columns[1:]:
        if submission[c].isna().any():
            problems.append(f"{c}: {submission[c].isna().sum()} empty values")
        if pd.api.types.is_numeric_dtype(sample[c]):
            if not pd.api.types.is_numeric_dtype(submission[c]):
                problems.append(f"{c}: not numeric")
            elif np.isinf(submission[c]).any():
                problems.append(f"{c}: infinite values")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    log = commands.add_parser("log")
    log.add_argument("run", type=Path)
    log.add_argument("--change", required=True)
    log.add_argument("--leaderboard", default="")
    log.add_argument("--keep", default="")
    log.add_argument("--notes", type=Path, default=Path("NOTES.md"))
    check = commands.add_parser("submission")
    check.add_argument("file", type=Path)
    check.add_argument("sample", type=Path)
    args = parser.parse_args(argv)
    if args.command == "log":
        log_score(args.run, args.change, args.leaderboard, args.keep, args.notes)
        return
    submission, sample = pd.read_csv(args.file), pd.read_csv(args.sample)
    problems = submission_problems(submission, sample)
    if problems:
        sys.exit("NOT READY\n- " + "\n- ".join(problems))
    print(f"format matches: {len(submission)} rows")
    for c in sample.columns[1:]:
        print(f"{c}: yours {submission[c].nunique()} distinct, e.g. {submission[c].head(3).tolist()}; "
              f"sample e.g. {sample[c].head(3).tolist()}")
    print("Check by eye: labels or probabilities, as the metric requires.")


if __name__ == "__main__":
    main()
