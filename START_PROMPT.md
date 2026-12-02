The competition has started. Build time is 12:00 PM to 6:00 PM PKT, 28 November 2026. Check the clock
with `date` and plan from the time that is actually left.

Your job in this session is to understand the problem thoroughly, inspect the data, and give me the best
plan to follow. Do not build models or the app until I approve the plan.

## Read first

1. `ML Problem Statement.pdf` (all 4 pages). It is the authority. Where it disagrees with this prompt,
   `CLAUDE.md` or `NOTES.md`, the PDF wins, and tell me about the disagreement.
2. `CLAUDE.md`, `NOTES.md`.
3. `src/train.py` and the `SKILL.md` of the project skills you intend to use. Load each only when needed.

## What I know about it (verify, do not trust)

- Three outputs: A trip risk per feeder and 6-hour block (ROC-AUC and F1), B hourly demand (RMSE),
  C shedding plan (replayed cost with station limits, pick-up load and penalties).
- 15 test windows, each 7 days of history plus 1 target day, July to October 2026. Training ends
  30 June 2026. `data/test/` has sample submissions: A 2400 rows, B and C 14400 rows.
- `train/meter_readings.csv` has about 457,000 rows, so run EDA with `--limit 0`.
- At most 6 submissions, made by one team member through a form. The public board uses 5 windows, final
  scores the other 10. Fewer submissions and earlier time break ties.
- Also due by 6 PM: code zip or link, and `MODEL_CARD.md`.
- The MVP must accept a new folder laid out like `data/test`, run the saved models with no manual steps,
  show forecast, trip risk and shedding plan per station and day, and export the three CSVs.

## Suspected traps: test each against the data and report confirmed, rejected or unclear

1. Meter `ts` is UTC, other files are PKT. Check the joins and the day boundaries.
2. `load` may change unit or scale per feeder or over time (meter replaced or reconfigured).
3. Gaps, duplicates, stuck values, zeros and spikes from dropped links.
4. Load recorded during shedding or trips is not demand. Pick-up load after outages inflates the next hour.
   Think about how to build a correct demand target.
5. Hand-typed logs: date formats (shedding dates look like dd/mm/yyyy), overlaps, midnight crossings,
   duplicates, inconsistent feeder IDs and causes.
6. Rearranged feeders: load moving between feeders, changes of station, commissioning dates.
7. `complaints_24h` in training comes from an archive, in test from a 00:00 snapshot. Check whether the
   training values contain complaints caused by the trip being predicted (leakage). Compare distributions.
8. Weather `source` column: observed in history, forecast on the target day? Check for the difference.
9. Any column or file in test that would let information from the target day leak into features.

Also look for traps that are not on this list.

## Think through before planning

- Validation that mimics the test: rolling windows of 7 days history and 1 target day, using only what is
  available at 00:00. Consider the July to October season, for which training has only 2025.
- One feature pipeline shared by training and the app, working on any new folder.
- The F1 cut-off, chosen on validation only.
- Task C: a replay simulator that implements all six rules, tested on small cases, then the optimiser and
  the safety margin for demand uncertainty. Compare candidate methods (greedy, integer programme,
  dynamic programming per station) for gain against build time. Say which of A, B or C gives the most
  ranking value per hour.
- Model choice with one alternative to compare, tuning, model size and run time, since judges ask.
- Where to train. The data is about 24 MB, so local CPU may be faster than Kaggle. `CLAUDE.md` says to
  train on Kaggle: recommend one and let me decide. Ask before uploading data anywhere.
- What to reuse: `src/train.py` handles a single table, so say honestly what must be written new. No
  external data. No new dependencies without asking.
- Never tune against the scoreboard. No hand-edited or hardcoded predictions.

## How to work

- Never print raw data or full reports. Write short scripts that print summaries.
- Do the reading and analysis yourself. Use a subagent only if it clearly saves time.
- Spend at most 20 minutes before showing me the plan.

## Deliver

1. A short summary of the problem and how each task is scored.
2. Data findings that change what we do, with the evidence, and which plots I should open (full paths).
3. A numbered plan with clock times up to 6:00 PM: an early valid submission of all three files, a rough
   end-to-end MVP early, then improvements ranked by expected gain. For each step: what gets built, how
   we know it works, what I decide, and what we drop if late.
4. A submission schedule that uses few of the 6 attempts.
5. Risks and your questions for me (at most 4, one batch).

Save the competition facts, findings and plan to `NOTES.md`, start `MODEL_CARD.md`, update `CLAUDE.md`
where it no longer fits this problem, then stop and wait for my approval.
