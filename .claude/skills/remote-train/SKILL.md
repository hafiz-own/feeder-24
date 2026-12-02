---
name: remote-train
description: Train on a Kaggle GPU from the terminal - local smoke test, private job, live progress, results downloaded. Use whenever a model has to be trained or a training run checked.
---

# Remote training on Kaggle

Training runs on Kaggle. Locally, only the smoke test runs.

```bash
uv run python .claude/skills/remote-train/scripts/remote.py src/train.py --name baseline-v1 --competition SLUG
```

Run it in the background, tell the user it started, and report the latest `[remote mm:ss]` line when asked
or when it ends. `--attach` reconnects to a run without sending it again. `--no-gpu` saves quota.

Results land in `outputs/runs/<name>-<time>/`: `metrics.json`, `bundle.json` with `model_*.json` (used by
the app through `predict()`), `oof.npy`, `tuning.csv` and `submission.csv` when produced.
Read `metrics.json`; do not read whole logs.

## Setting up for a problem

1. Edit the block at the top of `src/train.py`: files, target, ID column, task.
2. Check `uv run python src/train.py --smoke` with the data in `data/`.
3. Use a new `--name` for each experiment, and record name, change and CV score in `NOTES.md`.

`train.py` must stay one self-contained file that accepts `--smoke` and writes `metrics.json`.
Kaggle uploads only that file. The built-in model is for tables; replace it for images or text.
Preinstalled Kaggle libraries are used, so do not install the local environment there.

## Data

- Kaggle competition: pass `--competition SLUG` (the user must have accepted its rules).
- Data from elsewhere: it has to be uploaded as a **private** dataset. Ask the user first and check
  the competition rules. `uv run kaggle datasets init -p data`, edit the metadata,
  `uv run kaggle datasets create -p data -r zip`, then pass `--dataset OWNER/SLUG`.

## Ask before

Submitting to a competition, uploading data, making anything public, or deleting anything on Kaggle.
Check GPU time with `uv run kaggle quota`.
