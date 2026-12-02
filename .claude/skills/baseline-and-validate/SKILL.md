---
name: baseline-and-validate
description: Choose the validation split, run the first baseline, log CV and leaderboard scores, and check a submission file. Use after EDA, before improving any model, and before every submission.
---

# Baseline and validation

## 1. Choose the split (ask the user, then record it in NOTES.md)

| Question | Setting in `src/train.py` |
|---|---|
| Is the test set later in time than training? | `TIME_COLUMN` |
| Do rows share a person, device, site, or source that is new in the test set? | `GROUP_COLUMN` |
| Neither | leave both `None` (stratified or random) |

Exactly one split is used for every run, so scores stay comparable. If it changes, rerun the baseline.

## 2. Baseline

Set files, target, ID column and task at the top of `src/train.py`. No feature work yet.

```bash
uv run python src/train.py --smoke
uv run python .claude/skills/remote-train/scripts/remote.py src/train.py --name baseline-v1 --competition SLUG
```

`metrics.json` holds `cv`, `train` and `no_skill` scores: accuracy, F1, log loss, AUC, or RMSE, MSE,
MAE, R2. If the competition metric is another one, add it to `score()` first.
A near-perfect score means leakage until shown otherwise. `train` far better than `cv` means
overfitting (shallower trees, more regularisation); `cv` close to `no_skill` means underfitting or
features with no signal.

## Alternative and tuning (the judges ask for both)

- Compare at least one other model family on the same split (linear or logistic regression, or
  LightGBM) and record both scores and why one was chosen, in `NOTES.md`.
- After features settle, set `TUNE_TRIALS` (about 30) once. `tuning.csv` is the evidence. Tuning
  uses the same folds, so say the tuned score is slightly optimistic. Do not tune against test results.

## 3. Log every run

```bash
uv run python .claude/skills/baseline-and-validate/scripts/checks.py log outputs/runs/RUN --change "what changed" --keep yes
```

One change per run. Keep it only if CV improves by more than the usual run-to-run noise.
If CV and leaderboard disagree, suspect the split before the model.

## 4. Before submitting

```bash
uv run python .claude/skills/baseline-and-validate/scripts/checks.py submission outputs/runs/RUN/submission.csv data/sample_submission.csv
```

`train.py` writes class labels. For AUC or log loss, change it to write probabilities.
Do not change thresholds after seeing test or leaderboard results.
Submit only after the user says yes.
