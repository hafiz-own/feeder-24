"""Step 7: Optuna on the season folds for A and B, logistic / Ridge alternatives, keep rule applied in code.

    uv run python src/tune.py --trials 20
Writes outputs/runs/tune_v1/: tuning.csv (every trial), alternatives.json, best_params.json (kept tasks only).
Then: uv run python src/fit.py --name tuned_v1 --params outputs/runs/tune_v1/best_params.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from feeder import load_folder  # noqa: E402
from fit import b_target, best_cutoff, cv_a, cv_b, rmse  # noqa: E402
from pipeline import FEATURES_A, FEATURES_B, build_features, folds, hour_shape  # noqa: E402

# Keep rule, fixed at 15:05 before any trial (NOTES.md Decisions)
KEEP_A_AUC, KEEP_A_FOLD_DROP = 0.774, 0.005
KEEP_B_RMSE, KEEP_B_FOLDS_BETTER = 0.390, 2
TIMEOUT = 900  # seconds per study, safety stop


def space(trial):
    return {"num_leaves": trial.suggest_int("num_leaves", 8, 64, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 400, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "bagging_freq": 1,
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10, log=True)}


def study(task, run_cv, score_key, train_key, direction, trials, log, out):
    def objective(trial):
        t0, p = time.monotonic(), space(trial)
        r = run_cv(p)
        fold = {f"{k}_{name}": v for name, d in r["per_fold"].items() for k, v in d.items() if "rule" not in k}
        log.append({"task": task, "trial": trial.number, score_key: round(r[score_key], 4),
                    "train": round(r[train_key], 4), **fold, **p, "seconds": round(time.monotonic() - t0, 1)})
        pd.DataFrame(log).to_csv(out / "tuning.csv", index=False)  # written every trial, survives a stop
        print(f"{task} trial {trial.number}: {score_key} {r[score_key]:.4f} train {r[train_key]:.4f}", flush=True)
        return r[score_key]
    s = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=0))
    s.optimize(objective, n_trials=trials, timeout=TIMEOUT)
    return {**s.best_params, "bagging_freq": 1}


def linear_pipe(X, est):
    """One-hot categories, median fill + scaling for numbers; fitted inside each fold only."""
    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or c in ("block", "dow", "hour")]
    nums = [c for c in X.columns if c not in cats]
    ct = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), cats),
                                 (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums))
    return make_pipeline(ct, est)


def prep(X):
    X = X.copy()
    for c in X.columns:
        X[c] = X[c].astype(str) if isinstance(X[c].dtype, pd.CategoricalDtype) else X[c].astype(float)
    return X


def alternatives(fa, fb):
    """Logistic regression (A) and Ridge (B) on the same folds and features as LightGBM."""
    X, y = prep(fa[FEATURES_A]), fa.trip.astype(int).to_numpy()
    oof, scored, fold_a, tr = np.full(len(fa), np.nan), np.zeros(len(fa), bool), {}, []
    for name, trn, val in folds(fa.date):
        m = linear_pipe(X, LogisticRegression(C=1.0, max_iter=2000)).fit(X[trn], y[trn])
        oof[val] = m.predict_proba(X[val])[:, 1]
        scored |= val
        tr.append(roc_auc_score(y[trn], m.predict_proba(X[trn])[:, 1]))
        fold_a[name] = round(roc_auc_score(y[val], oof[val]), 4)
    cut = best_cutoff(y[scored], oof[scored])
    a = {"model": "logistic regression C=1", "cv_auc": round(roc_auc_score(y[scored], oof[scored]), 4),
         "cv_f1": round(f1_score(y[scored], oof[scored] >= cut), 4), "cutoff": round(cut, 4),
         "train_auc": round(float(np.mean(tr)), 4), "per_fold_auc": fold_a}

    base, yb, known, ok, ratio = b_target(fb)
    Xb = prep(fb[FEATURES_B])
    pb, rows, fold_b, tr = np.full(len(fb), np.nan), np.zeros(len(fb), bool), {}, []
    for name, trn, val in folds(fb.date):
        t, v = trn & ok, val & known
        m = linear_pipe(Xb, Ridge(alpha=1.0)).fit(Xb[t], ratio[t], ridge__sample_weight=base[t] ** 2)
        pb[val] = np.clip(base[val] * m.predict(Xb[val]), 0, None)
        rows |= v
        tr.append(rmse(yb[t], np.clip(base[t] * m.predict(Xb[t]), 0, None)))
        fold_b[name] = round(rmse(yb[v], pb[v]), 4)
    b = {"model": "Ridge alpha=1 on demand / 7-day mean, weight base^2", "cv_rmse": round(rmse(yb[rows], pb[rows]), 4),
         "train_rmse": round(float(np.mean(tr)), 4), "per_fold_rmse": fold_b}
    return {"a": a, "b": b}


def keep(task, default, tuned):
    """The keep rule from the plan, applied to default vs best-trial CV results."""
    if task == "a":
        drops = [default["per_fold"][f]["auc_a"] - tuned["per_fold"][f]["auc_a"] for f in default["per_fold"]]
        return tuned["auc"] >= KEEP_A_AUC and max(drops) <= KEEP_A_FOLD_DROP
    better = sum(tuned["per_fold"][f]["rmse_b"] < default["per_fold"][f]["rmse_b"] for f in default["per_fold"])
    return tuned["rmse"] <= KEEP_B_RMSE and better >= KEEP_B_FOLDS_BETTER


def main():
    global KEEP_B_RMSE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--out", default="outputs/runs/tune_v1")
    ap.add_argument("--skip", choices=["a", "b"], help="task to leave at defaults (time)")
    ap.add_argument("--smooth", action="store_true", help="B on the smoothed base (hour_shape from train)")
    ap.add_argument("--no-alt", action="store_true", help="skip logistic / Ridge alternatives")
    ap.add_argument("--ref", help="params JSON whose a/b settings are the reference instead of defaults")
    ap.add_argument("--keep-b-rmse", type=float, default=KEEP_B_RMSE)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    fa, fb = build_features(load_folder("data/train"))
    alt = {} if args.no_alt else alternatives(fa, fb)
    if alt:
        (out / "alternatives.json").write_text(json.dumps(alt, indent=2))
        print("alternatives", json.dumps(alt), flush=True)
    shape = hour_shape(fb) if args.smooth else None
    ref = json.loads(Path(args.ref).read_text()) if args.ref else {}
    KEEP_B_RMSE = args.keep_b_rmse

    log, kept, summary = [], {}, {}
    for task, run_cv, key, train_key, direction in [("a", lambda p: cv_a(fa, p), "auc", "train_auc", "maximize"),
                                                    ("b", lambda p: cv_b(fb, p, shape), "rmse", "train_rmse", "minimize")]:
        if task == args.skip:
            continue
        default = run_cv(ref.get(task))  # reference: defaults, or the --ref settings
        best = study(task, run_cv, key, train_key, direction, args.trials, log, out)
        tuned = run_cv(best)
        ok = keep(task, default, tuned)
        summary[task] = {"default": round(default[key], 4), "default_train": round(default[train_key], 4),
                         "tuned": round(tuned[key], 4), "tuned_train": round(tuned[train_key], 4),
                         "default_folds": default["per_fold"], "tuned_folds": tuned["per_fold"],
                         "best_params": best, "kept": ok}
        if ok:
            kept[task] = best
    (out / "best_params.json").write_text(json.dumps(kept, indent=2))
    (out / "summary.json").write_text(json.dumps({"keep_rule": {"a_auc": KEEP_A_AUC, "a_fold_drop": KEEP_A_FOLD_DROP,
                                                               "b_rmse": KEEP_B_RMSE, "b_folds_better": KEEP_B_FOLDS_BETTER},
                                                  **summary, "alternatives": alt}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
