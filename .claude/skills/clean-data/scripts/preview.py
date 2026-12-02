"""Show what the cleaning settings in src/train.py do to the data, without changing the data.

uv run python .claude/skills/clean-data/scripts/preview.py [--write]
--write saves cleaned copies to outputs/clean/ for browsing or another EDA run.
"""
import argparse
import importlib.util
import sys
from pathlib import Path


def load_module(path):
    spec = importlib.util.spec_from_file_location("train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def changes(raw, new):
    """Lines describing every column that changed, flagging values that turned into missing."""
    lines = []
    for c in raw.columns:
        if c not in new.columns:
            lines.append(f"REMOVED {c}")
            continue
        lost = raw[c].notna() & new[c].isna()
        changed = (raw[c].astype(str) != new[c].astype(str)) & new[c].notna()
        if lost.any() or changed.any() or raw[c].dtype != new[c].dtype:
            line = f"{c}: {raw[c].dtype} -> {new[c].dtype}, {changed.sum()} values rewritten"
            if lost.any():
                examples = raw.loc[lost, c].astype(str).unique()[:5].tolist()
                line += f", {lost.sum()} became MISSING, e.g. {examples}"
            lines.append(line)
    lines += [f"ADDED {c}: {new[c].isna().mean():.1%} missing" for c in new.columns if c not in raw.columns]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--script", type=Path, default=Path("src/train.py"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    train = load_module(args.script)
    if train.TRAIN_FILE is None:
        sys.exit(f"set TRAIN_FILE in {args.script} first")
    for label, frame in zip(("train", "test"), train.load()):
        if frame is None:
            continue
        new = train.clean(frame)
        print(f"\n## {label}: {len(frame)} rows, {frame.shape[1]} -> {new.shape[1]} columns")
        for line in changes(frame, new) or ["no changes"]:
            print(f"- {line}")
        if label == "train" and train.DROP_DUPLICATE_ROWS:
            rest = [c for c in frame.columns if c != train.ID_COLUMN]
            print(f"- {frame[rest].duplicated().sum()} duplicate rows will be dropped in training")
        if args.write:
            out = Path("outputs/clean")
            out.mkdir(parents=True, exist_ok=True)
            new.to_csv(out / f"{label}_clean.csv", index=False)
            print(f"- saved {(out / f'{label}_clean.csv').resolve()}")


if __name__ == "__main__":
    main()
