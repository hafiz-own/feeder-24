"""Audit step 0: CV once (tuned A, default B), cache features + OOF predictions for every audit module.

    uv run python scratch/audit/common.py        # writes outputs/audit/cache.pkl
Modules: `from common import load` -> dict(fa, fb, te_fa, te_fb, test, params).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from feeder import load_folder  # noqa: E402
from fit import cv_a, cv_b  # noqa: E402
from pipeline import build_features, folds, predict_folder  # noqa: E402

OUT = ROOT / "outputs/audit"
CACHE = OUT / "cache.pkl"
RUN = ROOT / "outputs/runs/tuned_v1"


def fold_labels(dates):
    lab = np.full(len(dates), "", object)
    for name, _, val in folds(dates):
        lab[val] = name
    return lab


def load():
    return pickle.loads(CACHE.read_bytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = json.loads((ROOT / "outputs/runs/tune_v1/best_params.json").read_text())
    train = load_folder(str(ROOT / "data/train"))
    fa, fb = build_features(train)
    a, b = cv_a(fa, params.get("a")), cv_b(fb, params.get("b"))
    print(f"A auc {a['auc']:.4f} (tuned_v1 0.7804)  B rmse {b['rmse']:.4f} (tuned_v1 0.3981)")
    assert abs(a["auc"] - 0.7804) < 5e-4 and abs(b["rmse"] - 0.3981) < 5e-4, "cache does not match tuned_v1"
    fa = fa.assign(oof=a["oof"], fold=fold_labels(fa.date))
    fb = fb.assign(pb=b["pb"], base=b["base"], fold=fold_labels(fb.date), scored=b["rows"], trainable=b["ok"])
    test = load_folder(str(ROOT / "data/test"))
    te_fa, te_fb = build_features(test)
    table = predict_folder(str(ROOT / "data/test"), RUN)
    CACHE.write_bytes(pickle.dumps(dict(fa=fa, fb=fb, te_fa=te_fa, te_fb=te_fb, table=table, test=test,
                                        train_supply=None, params=params,
                                        bundle=json.loads((RUN / "bundle.json").read_text()))))
    print("cache written", CACHE, f"{CACHE.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()


import time as _time
_T0 = _time.monotonic()


def log(msg):
    """Timestamped line, flushed at once, so `tail -f outputs/audit/*.log` shows progress live."""
    print(f"[{_time.strftime('%H:%M:%S')} +{_time.monotonic() - _T0:5.0f}s] {msg}", flush=True)


def progress(it, total, label, every=50):
    """Wrap an iterable: logs done/total, % and estimated time left every `every` items."""
    t0 = _time.monotonic()
    for i, x in enumerate(it, 1):
        yield x
        if i % every == 0 or i == total:
            el = _time.monotonic() - t0
            log(f"{label}: {i}/{total} ({100 * i / total:.0f}%), {el:.0f}s elapsed, ~{el / i * (total - i):.0f}s left")
