# Technoverse 5.0 ML hackathon (6-hour build, 90-minute evaluation)

Read `NOTES.md` first. It holds the problem, decisions, scores and the next step.

**This event: FEEDER-24** (`ML Problem Statement.pdf` is the authority). Where this file conflicts:
- Submissions go through the Google Classroom form (max 6, user submits), not Kaggle. The `kaggle` commands below do not apply.
- The timeline and plan in `NOTES.md` replace the generic timeline below.
- Pipeline is multi-table: shared code in `src/feeder.py`, used by training and `app.py`. `src/train.py` is not the pipeline.
- Training runs on the laptop CPU (data is 24 MB) unless the user decides otherwise.
- Also due by 18:00: code zip and `MODEL_CARD.md`.

## What wins

**A working end-to-end MVP that uses the trained model. A model or a score alone does not qualify.**
Teams of 1 to 3. AI tools are allowed. No discussion with other teams.

| Judges check | What we show | Where it comes from |
|---|---|---|
| MVP works and solves the problem | Live demo on this laptop | `app.py` |
| Model is integrated into a usable workflow | Raw input to decision or action in the app | `predict()` in `src/train.py` |
| Accuracy, F1, ROC-AUC, or MSE, RMSE, R2 | CV scores | `metrics.json` `cv` |
| No overfitting or underfitting | Train vs CV vs no-skill guess | `metrics.json` `train`, `no_skill` |
| Appropriate model, justified | Comparison with at least one alternative | `NOTES.md` justification |
| Proper hyperparameter tuning | Search history and chosen values | `TUNE_TRIALS`, `tuning.csv` |
| No oversized model | Model size and why it is enough | `metrics.json` `model_kb` |
| No threshold tuning after test results | Default thresholds, or chosen on CV only, before predicting test | `NOTES.md` decisions |

Ties on accuracy go to fewer submissions and shorter time: submit only when CV clearly improves.
Being absent at the evaluation disqualifies the team.

## How to work with the user

- When a problem arrives: interview first (goal, metric, data, deliverables, deadline, rules), write the
  answers to `NOTES.md`, then give a numbered, timed plan the user can follow.
- One step at a time. Say what you are about to do, what you found, and what the user should look at
  (with the full path).
- Ask before: submitting, uploading data, making anything public, deleting data or Kaggle items, adding dependencies.
- The user assesses the data and makes the final calls.

## Timeline

The demo is built early with a rough model, then the model improves underneath it.

| Time | Step | Done when |
|---|---|---|
| 0:00 to 0:30 | Intake, data into `data/`, sketch the MVP: user, input, output, action | `NOTES.md` filled in |
| 0:30 to 1:10 | EDA (`messy-data-eda`) | User has reviewed the report |
| 1:10 to 1:45 | Split, baseline, first submission (`baseline-and-validate`) | CV score logged |
| 1:45 to 2:45 | **Walking MVP**: app loads the baseline model and predicts (`developing-with-streamlit`) | Input to output works end to end |
| 2:45 to 4:00 | Cleaning (`clean-data`), features, alternative model, tuning: one change at a time | Each run logged |
| 4:00 to 4:45 | Final model into the app, finish the workflow, handle bad input | Demo runs with no internet |
| 4:45 to 5:30 | Freeze the model. Final submission, justification, slides if wanted | Submitted |
| 5:30 to 6:00 | Rehearse the demo twice from a fresh start, keep screenshots as backup, commit | Rehearsed |

Behind schedule: keep the current model, finish the MVP. The MVP outranks any score gain.
Before evaluation: charger, app already running, backup internet, judge questions rehearsed.

## Prototype rules

- `app.py` is Streamlit and runs locally. Nothing in the demo may depend on Kaggle or a remote service.
- Copy the chosen run to `models/final/` and load it with `from train import predict` (add `src/` to the path).
  Never rewrite cleaning or encoding in the app.
- Design around the user's decision, not the model: what goes in, what comes out, what they do next.
- Support one typed or uploaded real example end to end first, then batch upload, then explanations.
- Validate input and show a readable message instead of a traceback.
- Keep ready-made example inputs for the demo.

## Commands

```bash
uv run kaggle competitions download -c SLUG -p data          # then unzip inside data/
uv run python .claude/skills/messy-data-eda/scripts/eda.py data/train.csv --target COL --test data/test.csv --open
uv run python src/train.py --smoke
uv run python .claude/skills/remote-train/scripts/remote.py src/train.py --name NAME --competition SLUG
uv run kaggle quota
uv run python .claude/skills/clean-data/scripts/preview.py --write
uv run python .claude/skills/baseline-and-validate/scripts/checks.py log outputs/runs/RUN --change "..."
uv run python .claude/skills/baseline-and-validate/scripts/checks.py submission FILE data/sample_submission.csv
uv run kaggle competitions submit -c SLUG -f FILE -m "NAME"  # ask first
mkdir -p models/final && cp -r outputs/runs/RUN/. models/final/   # model used by the app
uv run streamlit run app.py
```

## Data and modeling rules

- Never edit raw files in `data/`. Cleaning is code that writes new files.
- Choose the split before cleaning: grouped if rows share an entity, by time if the test set is later.
- Fit imputers, encoders, scalers and feature selection on the training fold only.
- A surprisingly high score means: check for leakage first.
- Training runs on Kaggle (Colab or another platform is allowed). Locally only smoke tests and app
  predictions. If a GPU job stays queued, use `--no-gpu` for tables.

## Saving context and tokens

- Never print raw data, `report.html` or full logs. Read `report.md`, `metrics.json` and log tails.
- Long runs go in the background; report the latest progress line.
- Main session: decisions, code edits, small checks.
- Use a subagent only for research on approaches, long documentation or wide file searches. Give it a
  narrow question, a cheaper model, and ask for a summary of at most 15 lines. Never two for one question.
- Load a skill only when its step starts.
- After each timeline step update `NOTES.md`, then suggest the user run `/clear`.
