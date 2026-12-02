---
name: clean-data
description: Turn EDA findings into repeatable, leakage-safe cleaning that runs identically locally and on Kaggle. Use after EDA when data needs fixing (messy text, numbers or dates stored as text, placeholders, duplicates, leak columns).
---

# Clean data

Cleaning lives in `src/train.py` (settings block and `clean()`), because Kaggle receives only that file.
Raw files in `data/` are never edited.

## Steps

1. Read `outputs/eda/<name>/report.md`. List each problem with a proposed fix, and let the user decide.
2. Apply the fixes:

| Finding | Setting |
|---|---|
| Missing written as text | `MISSING_TOKENS` (remove a token that is a real category, such as "none") |
| Numbers stored as text, including numeric columns holding "?" | `NUMBER_COLUMNS` (check decimal commas: "1,5" becomes missing) |
| Values differ only by case | `LOWERCASE_COLUMNS` |
| Dates stored as text | `DATE_COLUMNS`, `DAYFIRST` |
| Placeholder values | `PLACEHOLDERS` |
| Leak or constant columns | `DROP_COLUMNS` |
| Duplicate rows | `DROP_DUPLICATE_ROWS` |

3. Preview, and show the user every `became MISSING` line:

```bash
uv run python .claude/skills/clean-data/scripts/preview.py --write
```

4. Run the model once and log it, so the effect of cleaning is measured.
5. Record each decision in `NOTES.md`.

## Other fixes

- A fix specific to this data (parsing a field, mapping spellings): add it to `clean()`.
- `clean()` must stay row-by-row. Anything learned from many rows (fill with the mean, scaling, target
  encoding, rare-category grouping) is fitted inside the fold loop on the training rows only.
- XGBoost handles missing values itself, so do not fill them without a reason.
- Outliers are not errors by default. Ask before removing rows, and never remove test rows.
