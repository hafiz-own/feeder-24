"""Cross-validated XGBoost for tables: baseline, tuning, saved model. Runs locally and on Kaggle.

Kaggle uploads ONLY this file and passes no arguments, so keep everything in it.
Local quick check:  uv run python src/train.py --smoke
The app calls predict(rows, run_folder) from this file, so it cleans data exactly as training did.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
)

# ---- edit these for the competition ----
TRAIN_FILE = None  # e.g. "train.csv"; None runs a built-in demo to test the pipeline
TEST_FILE = None
TARGET = "target"
ID_COLUMN = None
TASK = None  # "classification", "regression", or None to guess from the target
FOLDS = 5
ROUNDS = 2000
SEED = 42
PARAMS = {"learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8}
TUNE_TRIALS = 0  # e.g. 30 to search around PARAMS with Optuna on the same folds
# validation split: set at most one (see the baseline-and-validate skill)
GROUP_COLUMN = None  # rows sharing a value stay in the same fold
TIME_COLUMN = None  # earlier rows train, later rows validate
# cleaning (see the clean-data skill)
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing"}
NUMBER_COLUMNS = []  # numbers stored as text, e.g. "$1,200"
LOWERCASE_COLUMNS = []
DATE_COLUMNS = []  # replaced by year, month, day, weekday
DAYFIRST = False  # True when 03/04 means 3 April
PLACEHOLDERS = {}  # fake values that mean missing, e.g. {"age": [-999]}
DROP_COLUMNS = []  # leaks and constants
DROP_DUPLICATE_ROWS = False  # training rows only
# ----------------------------------------

ON_KAGGLE = Path("/kaggle/working").exists()
START = time.monotonic()


def log(message):
    print(f"[train {time.monotonic() - START:6.1f}s] {message}", flush=True)


def find(name):
    root = Path("/kaggle/input" if ON_KAGGLE else "data")
    matches = sorted(root.rglob(name))
    if len(matches) != 1:
        raise SystemExit(f"need exactly one {name!r} under {root}, found {[str(m) for m in matches]}")
    return matches[0]


def load():
    if TRAIN_FILE is None:
        from sklearn.datasets import load_breast_cancer

        log("TRAIN_FILE is not set: using the built-in demo data")
        return load_breast_cancer(as_frame=True).frame, None
    train = pd.read_csv(find(TRAIN_FILE))
    named = [TARGET, ID_COLUMN, GROUP_COLUMN, TIME_COLUMN, *NUMBER_COLUMNS, *LOWERCASE_COLUMNS, *DATE_COLUMNS,
             *PLACEHOLDERS, *DROP_COLUMNS]
    unknown = sorted({c for c in named if c} - set(train.columns))
    if unknown:
        raise SystemExit(f"settings name columns that are not in {TRAIN_FILE}: {unknown}")
    return train, pd.read_csv(find(TEST_FILE)) if TEST_FILE else None


def clean(frame):
    """Row-by-row fixes only. Nothing is learned from the data, so it is safe before splitting."""
    frame = frame.copy()
    keep = {TARGET, ID_COLUMN, GROUP_COLUMN}
    for c in frame.columns:
        if c not in keep and not pd.api.types.is_numeric_dtype(frame[c]):
            text = frame[c].astype("string").str.strip()
            frame[c] = text.mask(text.str.lower().isin(MISSING_TOKENS))
    for c in frame.columns.intersection(NUMBER_COLUMNS):
        text = frame[c].astype("string").str.replace(r"[$€£%\s]|,(?=\d{3}(?:\D|$))", "", regex=True)
        frame[c] = pd.to_numeric(text, errors="coerce").astype("float64")
    for c in frame.columns.intersection(LOWERCASE_COLUMNS):
        frame[c] = frame[c].str.lower()
    for c in frame.columns.intersection(list(PLACEHOLDERS)):
        frame[c] = frame[c].mask(frame[c].isin(PLACEHOLDERS[c]))
    for c in frame.columns.intersection(DATE_COLUMNS):
        when = pd.to_datetime(frame[c], errors="coerce", format="mixed", dayfirst=DAYFIRST)
        for part in ("year", "month", "day", "dayofweek"):
            frame[f"{c}_{part}"] = getattr(when.dt, part)
    gone = {*DROP_COLUMNS, *DATE_COLUMNS} - {TARGET, TIME_COLUMN, GROUP_COLUMN, ID_COLUMN}
    return frame.drop(columns=[c for c in gone if c in frame.columns])


def in_time_order(frame):
    values = frame[TIME_COLUMN]
    if not pd.api.types.is_numeric_dtype(values):
        values = pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=DAYFIRST)
    if values.isna().any():
        raise SystemExit(f"{values.isna().sum()} rows have no readable {TIME_COLUMN!r}, fix before a time split")
    return frame.iloc[np.argsort(values.to_numpy(), kind="stable")].reset_index(drop=True)


def split_folds(x, y, groups, folds, regression):
    """Return the split name and a list of (train rows, validation rows)."""
    if TIME_COLUMN and GROUP_COLUMN:
        raise SystemExit("set only one of TIME_COLUMN and GROUP_COLUMN")
    if TIME_COLUMN:
        # shortcut: splits by row position, so rows sharing a timestamp can straddle a boundary
        return "time", list(TimeSeriesSplit(folds).split(x))
    if GROUP_COLUMN:
        splitter = GroupKFold(folds) if regression else StratifiedGroupKFold(folds, shuffle=True, random_state=SEED)
        return "group", list(splitter.split(x, y, groups))
    splitter = (KFold if regression else StratifiedKFold)(folds, shuffle=True, random_state=SEED)
    return "random" if regression else "stratified", list(splitter.split(x, y))


def encode(x, categories):
    """Apply the training categories; every other column must be numeric."""
    for c in x.columns:
        if c in categories:
            x[c] = x[c].astype("string").astype(object).astype(pd.CategoricalDtype(categories[c]))
        else:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    return x


def features(train, test):
    """Non-numeric columns become categories shared by train and test."""
    not_features = (TARGET, ID_COLUMN, GROUP_COLUMN, TIME_COLUMN)
    x = train.drop(columns=[c for c in not_features if c in train.columns])
    x_test = None if test is None else test.reindex(columns=x.columns)
    categories = {}
    for c in x.columns:
        if not pd.api.types.is_numeric_dtype(x[c]):
            seen = x[c] if x_test is None else pd.concat([x[c], x_test[c]])
            categories[c] = sorted(seen.dropna().astype(str).unique().tolist())
    return encode(x, categories), None if x_test is None else encode(x_test, categories), categories


def score(truth, preds, classes):
    if classes is None:
        mse = mean_squared_error(truth, preds)
        result = {"rmse": mse**0.5, "mse": mse, "mae": mean_absolute_error(truth, preds), "r2": r2_score(truth, preds)}
    else:
        if preds.ndim == 2:
            preds = preds / preds.sum(1, keepdims=True)  # float32 rows are a hair off 1
        labels = preds.argmax(1) if preds.ndim == 2 else (preds > 0.5).astype(int)
        result = {"accuracy": accuracy_score(truth, labels),
                  "f1_macro": f1_score(truth, labels, average="macro"),
                  "logloss": log_loss(truth, preds, labels=range(len(classes)))}
        if len(np.unique(truth)) == len(classes):
            if len(classes) == 2:
                result |= {"f1": f1_score(truth, labels), "auc": roc_auc_score(truth, preds)}
            else:
                result["auc"] = roc_auc_score(truth, preds, multi_class="ovr")
    return {k: round(float(v), 5) for k, v in result.items()}


def cross_validate(params, x, y, parts, rounds, shape, quiet=False):
    """Out-of-fold predictions, one model per fold (cut at its best round), and mean validation loss."""
    oof, models, losses = np.full(shape, np.nan), [], []
    for number, (fit, hold) in enumerate(parts, 1):
        fit_matrix = xgb.DMatrix(x.iloc[fit], y[fit], enable_categorical=True)
        hold_matrix = xgb.DMatrix(x.iloc[hold], y[hold], enable_categorical=True)
        # shortcut: early stopping uses the scored fold, so scores are slightly optimistic
        model = xgb.train(params, fit_matrix, rounds, evals=[(hold_matrix, "valid")],
                          early_stopping_rounds=50, verbose_eval=False)
        losses.append(model.best_score)
        model = model[: model.best_iteration + 1]
        oof[hold] = model.predict(hold_matrix)
        models.append(model)
        if not quiet:
            log(f"fold {number}/{len(parts)} done, {model.num_boosted_rounds()} rounds, valid {losses[-1]:.5f}")
    return oof, models, float(np.mean(losses))


def tune(base, x, y, parts, rounds, shape, trials, out):
    """TPE search that minimises mean validation loss, starting from PARAMS."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        found = {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                 "max_depth": trial.suggest_int("max_depth", 2, 10),
                 "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 20, log=True),
                 "subsample": trial.suggest_float("subsample", 0.5, 1),
                 "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1),
                 "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 10, log=True)}
        return cross_validate(base | found, x, y, parts, rounds, shape, quiet=True)[2]

    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({"min_child_weight": 1.0, "reg_lambda": 1.0} | PARAMS)
    study.optimize(objective, n_trials=trials, callbacks=[lambda s, t: log(
        f"trial {t.number + 1}/{trials}: loss {t.value:.5f}, best {s.best_value:.5f}")])
    study.trials_dataframe().to_csv(out / "tuning.csv", index=False)
    return study.best_params


def predict(rows, run):
    """Used by the app: raw rows in, predictions out, using the models saved in a run folder."""
    run = Path(run)
    bundle = json.loads((run / "bundle.json").read_text())
    ready = clean(rows)
    missing = [c for c in bundle["features"] if c not in ready.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    matrix = xgb.DMatrix(encode(ready[bundle["features"]].copy(), bundle["categories"]), enable_categorical=True)
    preds = np.mean([xgb.Booster(model_file=str(run / name)).predict(matrix) for name in bundle["models"]], axis=0)
    classes = bundle["classes"]
    if classes is None:
        return pd.DataFrame({"prediction": preds}, index=rows.index)
    table = preds if preds.ndim == 2 else np.column_stack([1 - preds, preds])
    result = pd.DataFrame(table, columns=[f"probability_{c}" for c in classes], index=rows.index)
    result.insert(0, "prediction", np.array(classes, dtype=object)[table.argmax(1)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small sample, 2 folds, few rounds")
    smoke = parser.parse_known_args()[0].smoke
    out = Path("/kaggle/working" if ON_KAGGLE else "outputs/smoke" if smoke else "outputs/train")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if ON_KAGGLE and shutil.which("nvidia-smi") else "cpu"
    log(f"{'Kaggle' if ON_KAGGLE else 'local'} run on {device}")

    train, test = load()
    train = train.dropna(subset=[TARGET]).reset_index(drop=True)
    if DROP_DUPLICATE_ROWS:
        before = len(train)
        train = train.drop_duplicates(subset=[c for c in train.columns if c != ID_COLUMN]).reset_index(drop=True)
        log(f"dropped {before - len(train)} duplicate training rows")
    train = clean(train)
    test = None if test is None else clean(test)
    if TIME_COLUMN:
        train = in_time_order(train)
    task = TASK or ("regression" if pd.api.types.is_numeric_dtype(train[TARGET]) and train[TARGET].nunique() > 20
                    else "classification")
    if task == "classification":
        y, classes = pd.factorize(train[TARGET], sort=True)
    else:
        y, classes = train[TARGET].to_numpy(dtype=float), None
    x, x_test, categories = features(train, test)
    groups = train[GROUP_COLUMN].astype(str).to_numpy() if GROUP_COLUMN else None
    folds, rounds, trials = FOLDS, ROUNDS, TUNE_TRIALS
    if smoke:
        keep = np.sort(np.random.default_rng(SEED).permutation(len(x))[:500])  # sorted keeps time order
        x, y, folds, rounds = x.iloc[keep].reset_index(drop=True), y[keep], 2, 20
        groups, trials = None if groups is None else groups[keep], min(trials, 2)
    log(f"{task}: {len(x)} rows, {x.shape[1]} features, {folds} folds")

    base = {"device": device, "seed": SEED}
    if classes is None:
        base["objective"], shape = "reg:squarederror", (len(x),)
    elif len(classes) == 2:
        base |= {"objective": "binary:logistic", "eval_metric": "logloss"}
        shape = (len(x),)
    else:
        base |= {"objective": "multi:softprob", "eval_metric": "mlogloss", "num_class": len(classes)}
        shape = (len(x), len(classes))

    split, parts = split_folds(x, y, groups, folds, classes is None)
    log(f"{split} split")
    params = PARAMS | (tune(base, x, y, parts, rounds, shape, trials, out) if trials else {})
    oof, models, _ = cross_validate(base | params, x, y, parts, rounds, shape)

    # a time split never validates the earliest rows, so only predicted rows are scored
    scored = ~np.isnan(oof if oof.ndim == 1 else oof[:, 0])
    metrics = score(y[scored], oof[scored], classes)
    # the same metrics on each model's own training rows (overfitting) and for a no-features guess (underfitting)
    fitted, guess = [], np.full(shape, np.nan)
    for model, (fit, hold) in zip(models, parts):
        fitted.append(score(y[fit], model.predict(xgb.DMatrix(x.iloc[fit], enable_categorical=True)), classes))
        if classes is None:
            guess[hold] = y[fit].mean()
        else:
            share = np.bincount(y[fit], minlength=len(classes)) / len(fit)
            guess[hold] = share[1] if len(shape) == 1 else share
    train_metrics = {k: round(float(np.mean([f[k] for f in fitted if k in f])), 5) for k in fitted[0]}

    names = [f"model_{n}.json" for n in range(1, len(models) + 1)]
    for model, name in zip(models, names):
        model.save_model(out / name)
    bundle = {"task": task, "classes": None if classes is None else classes.tolist(), "features": list(x.columns),
              "categories": categories, "models": names}
    (out / "bundle.json").write_text(json.dumps(bundle))
    summary = {"task": task, "split": split, "smoke": smoke, "device": device, "rows": len(x), "folds": folds,
               "seconds": round(time.monotonic() - START, 1), "cv": metrics, "train": train_metrics,
               "no_skill": score(y[scored], guess[scored], classes), "trials": trials, "params": params,
               "model_kb": round(sum((out / name).stat().st_size for name in names) / 1024)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    np.save(out / "oof.npy", oof)

    if x_test is not None:
        matrix = xgb.DMatrix(x_test, enable_categorical=True)
        mean = np.mean([model.predict(matrix) for model in models], axis=0)
        # writes class labels; submit `mean` instead when the metric needs probabilities (AUC, log loss)
        if classes is not None:
            mean = classes[mean.argmax(1) if mean.ndim == 2 else (mean > 0.5).astype(int)]
        ids = test[ID_COLUMN] if ID_COLUMN else np.arange(len(test))
        pd.DataFrame({ID_COLUMN or "id": ids, TARGET: mean}).to_csv(out / "submission.csv", index=False)
    log(f"RESULT {json.dumps(summary)}")


if __name__ == "__main__":
    main()
