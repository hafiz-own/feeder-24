import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import preview
import pytest

TRAIN = Path(__file__).parents[4] / "src" / "train.py"


def data(n=200):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"id": range(n), "price": [f"$1,{i:03d}" for i in range(n)],
                          "city": rng.choice([" Lahore", "lahore", "?"], n), "age": rng.integers(18, 60, n),
                          "day": pd.date_range("2025-01-01", periods=n).strftime("%Y-%m-%d"),
                          "who": rng.integers(0, 20, n), "y": rng.choice(["a", "b"], n)})
    frame.loc[0, "price"], frame.loc[1, "age"] = "ask", -999
    return frame.sample(frac=1, random_state=0)  # not in time order


def settings():
    train = preview.load_module(TRAIN)
    train.TRAIN_FILE, train.TEST_FILE, train.TARGET, train.ID_COLUMN = "train.csv", "test.csv", "y", "id"
    train.NUMBER_COLUMNS, train.LOWERCASE_COLUMNS, train.DATE_COLUMNS = ["price"], ["city"], ["day"]
    train.PLACEHOLDERS, train.ROUNDS = {"age": [-999]}, 20
    return train


def test_clean_and_report():
    train, raw = settings(), data()
    new = train.clean(raw)
    assert new.price.isna().sum() == 1 and new.price.max() == 1199
    assert set(new.city.dropna()) == {"lahore"} and new.age.isna().sum() == 1
    assert "day" not in new and {"day_year", "day_dayofweek"} <= set(new.columns)
    assert any("became MISSING, e.g. ['ask']" in line for line in preview.changes(raw, new))
    assert raw.price.eq("ask").sum() == 1, "input must not be modified"
    assert "price" not in train.clean(raw.drop(columns="price")), "train-only columns are skipped in test"


def test_misspelled_column_stops(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    data().to_csv("data/train.csv", index=False)
    train = settings()
    train.TEST_FILE, train.DROP_COLUMNS = None, ["typo"]
    with pytest.raises(SystemExit, match="typo"):
        train.load()


@pytest.mark.parametrize(("group", "time", "split"), [(None, None, "stratified"), ("who", None, "group"),
                                                      (None, "day", "time")])
def test_every_split_trains(tmp_path, monkeypatch, group, time, split):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    frame = data()
    frame.to_csv("data/train.csv", index=False)
    frame.drop(columns="y").to_csv("data/test.csv", index=False)
    train = settings()
    train.GROUP_COLUMN, train.TIME_COLUMN = group, time
    for argv in (["train.py"], ["train.py", "--smoke"]):
        monkeypatch.setattr(sys, "argv", argv)
        train.main()
    assert f'"split": "{split}"' in (tmp_path / "outputs/train/metrics.json").read_text()
    assert len(pd.read_csv("outputs/train/submission.csv")) == 200
    # the saved model must give the app the same answers as the submission, from raw rows
    served = train.predict(pd.read_csv("data/test.csv"), "outputs/train")
    assert served.prediction.tolist() == pd.read_csv("outputs/train/submission.csv").y.tolist()
    with pytest.raises(ValueError, match="age"):
        train.predict(pd.read_csv("data/test.csv").drop(columns="age"), "outputs/train")


@pytest.mark.parametrize(("target", "metric"), [("age_next", "r2"), ("kind", "f1_macro")])
def test_regression_multiclass_and_tuning(tmp_path, monkeypatch, target, metric):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    frame = data().drop(columns="y")
    frame["age_next"] = frame.age * 2.0 + frame.who
    frame["kind"] = np.array(["p", "q", "r"])[frame.who % 3]
    frame = frame.drop(columns="kind" if target == "age_next" else "age_next")
    frame.to_csv("data/train.csv", index=False)
    train = settings()
    train.TARGET, train.TEST_FILE, train.TUNE_TRIALS = target, None, 3
    train.PLACEHOLDERS = {}
    monkeypatch.setattr(sys, "argv", ["train.py"])
    train.main()
    result = json.loads((tmp_path / "outputs/train/metrics.json").read_text())
    assert metric in result["cv"] and metric in result["train"] and metric in result["no_skill"]
    assert result["trials"] == 3 and len(pd.read_csv("outputs/train/tuning.csv")) == 3
    assert len(train.predict(frame.head(4), "outputs/train")) == 4


def test_splits_do_not_leak():
    train = settings()
    x, y, who = np.zeros((100, 1)), np.arange(100) % 2, np.repeat(np.arange(20), 5)
    train.GROUP_COLUMN = "who"
    for fit, hold in train.split_folds(x, y, who, 5, False)[1]:
        assert not set(who[fit]) & set(who[hold])
    train.GROUP_COLUMN, train.TIME_COLUMN = None, "day"
    for fit, hold in train.split_folds(x, y, None, 5, False)[1]:
        assert fit.max() < hold.min()
    ordered = train.in_time_order(data())
    assert ordered.day.is_monotonic_increasing
