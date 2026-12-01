import json
from datetime import date
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest

from demand_inventory import freshretail_phase3_data
from demand_inventory.freshretail_forecasting import baseline_paths
from demand_inventory.freshretail_phase3 import choose_trials, prediction_records
from demand_inventory.freshretail_phase3_data import MarchData, load_config
from demand_inventory.global_forecasting import predict, read_model, save_model, train


def test_locked_configuration_forbids_outside_outcomes_before_materialization(tmp_path, monkeypatch):
    cfg, _ = load_config()
    cfg["assessment_origin"] = "2025-06-02"
    test_config = tmp_path / "config.json"
    test_config.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(freshretail_phase3_data, "CONFIG", test_config)
    with pytest.raises(ValueError, match="March-only"):
        load_config()


def test_label_maturity_and_join_validation():
    data = object.__new__(MarchData)
    data.config = {"resources": {"max_train_rows_per_target": 100}}
    date_type = "datetime64[D]"
    data.origins = np.array(["2025-03-10", "2025-03-17", "2025-03-24"], dtype=date_type)
    data.x = np.zeros((3, 1))
    data.sample = np.array([True, False, True])
    with duckdb.connect() as db:
        data.db = db
        db.execute("""
            CREATE TABLE labels AS
            SELECT 1 AS id, DATE '2025-03-17' AS origin, 'protection' AS kind, 3 AS h,
                DATE '2025-03-17' AS label_start, DATE '2025-03-19' AS label_end,
                DATE '2025-03-20' AS available_on, 0.0 AS y, true AS daytime_clear
        """)
        y, available, clear = data.target("protection", 3)
        assert np.isnan(y[[0, 2]]).all()
        assert y[1] == 0 and clear[1]
        assert data.fit_rows(available, date(2025, 3, 20), sample=False).tolist() == [1]
        with pytest.raises(ValueError, match="row count"):
            data.fit_rows(available, date(2025, 3, 19), sample=False)
        with pytest.raises(ValueError, match="row count"):
            data.fit_rows(available, date(2025, 3, 24), sample=True)
        db.execute("UPDATE labels SET available_on = DATE '2025-03-19'")
        with pytest.raises(ValueError, match="target dates"):
            data.target("protection", 3)
        db.execute("UPDATE labels SET id = -1")
        with pytest.raises(ValueError, match="feature row"):
            data.target("protection", 3)


def test_calendar_baselines_and_ses_skip_missing_dates():
    history = np.full((1, 56), np.nan)
    history[0, [-15, -8, -3, -1]] = [8, 4, 0, 3]
    paths = baseline_paths(history, np.array([np.nan]), alpha=.5)
    assert paths["last"][0, 0] == 3
    assert paths["mean7"][0, 0] == 1.5
    assert paths["mean28"][0, 0] == 3.75
    assert paths["ses"][0, 0] == 3
    assert paths["seasonal"][0, -1] == 3
    history[0, -1] = np.nan
    paths = baseline_paths(history, np.array([np.nan]), alpha=.5)
    assert paths["seasonal"][0, -1] == 6
    assert paths["availability_mean"][0, 0] == 4


@pytest.mark.parametrize("algorithm", ["ridge", "boost"])
def test_model_artifacts_and_unchanged_inference(tmp_path, algorithm):
    cfg, key = load_config()
    train_x = np.arange(12, dtype=np.float32).reshape(-1, 1)
    train_x[1] = np.nan
    train_x = np.column_stack((train_x[:, 0], np.full(12, np.nan)))
    y = np.arange(12, dtype=float)
    candidate = {"penalty": .01} if algorithm == "ridge" else {"iterations": 4, "num_leaves": 4}
    fixed = cfg["boost_fixed"] | {"min_data_in_leaf": 2}
    names = ("prior_sales", "missing_covariate")
    model = train(algorithm, train_x, y, names, candidate, fixed)
    study = np.array([[2, np.nan], [5, 9], [np.nan, np.nan], [-100, 1]], dtype=np.float32)
    path = tmp_path / algorithm
    meta = save_model(path, model, {
        "algorithm": algorithm, "configuration_id": key, "feature_names": list(names),
    })
    pred = predict(model, study)
    assert (pred >= 0).all()
    assert np.array_equal(pred, predict(read_model(path, key, meta), study))
    assert predict(model, study[:1])[0] == pytest.approx(pred[0])
    with pytest.raises(ValueError, match="Infinite"):
        predict(model, np.array([[1, np.inf]], dtype=np.float32))
    (path / meta["model_file"]).write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        read_model(path, key, meta)


def test_prediction_key_coverage_and_dates():
    cases = SimpleNamespace(ids=np.array([1, 2]), store=np.array([4, 7]),
                            product=np.array([3, 3]))
    date_ = date(2025, 3, 24)
    pred = {"r": np.array([0., 1.5])}
    result = prediction_records(pred, cases, date_, "protection", 3, "id", {"r": "standard"})
    assert result["target_date"].to_pylist() == [date(2025, 3, 26)] * 2
    assert result["protection_period"].to_pylist() == [3, 3]
    with pytest.raises(ValueError, match="coverage"):
        prediction_records({"r": np.array([0.])}, cases, date_, "day", 1, "id", {"r": "standard"})
    cases.store[1] = 4
    with pytest.raises(ValueError, match="Duplicate"):
        prediction_records(pred, cases, date_, "day", 1, "id", {"r": "standard"})


def test_selection_rejects_incomplete_trials_and_uses_order_for_ties():
    cfg = {"selection_origins": ["a", "b"], "tuning_targets": ["day_1"]}
    trials = []
    for family in ("ridge", "boost"):
        for arm in ("standard", "stockout"):
            for choice in (0, 1, 2):
                for origin in ("a", "b"):
                    record = {"algorithm": family, "arm": arm, "option": choice,
                              "target": "day_1", "candidate": {"p": choice}, "origin": origin}
                    if choice != 0 or origin == "a":
                        record["score"] = {"abs_error": 1, "observed": 2}
                    trials.append(record)
    chosen, summaries = choose_trials(trials, cfg)
    assert {row["option"] for row in chosen.values()} == {1}
    assert all(r["selection_score"] is None for r in summaries if r["option"] == 0)
