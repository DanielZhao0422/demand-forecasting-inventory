import json
from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from demand_inventory import freshretail_phase4_data
from demand_inventory.decision_policies import (
    cost_details,
    forecast_replay,
    issued_plans,
    paired_store_interval,
    quantile_column,
)
from demand_inventory.final_protocol import (
    OFFICIAL_START,
    approved_forecast_fields,
    official_score,
    released_history,
    validate_final,
    verify_official_keys,
)
from demand_inventory.forecast_metrics import pinball
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.freshretail_phase4_data import (
    dense_history,
    historical_quantiles,
    load_config,
    targets_for_keys,
)
from demand_inventory.freshretail_phase4_models import raw_quantile_model
from demand_inventory.global_forecasting import read_model, save_model, train
from demand_inventory.inventory import SCENARIOS, Scenario, replay_scores
from demand_inventory.probabilistic import (
    check_levels,
    critical_fractile,
    crossing,
    distribution_scores,
    rearrange,
    residual_fit,
    residual_predict,
)


def test_calibration_uses_signed_out_of_sample_errors_and_complete_windows(tmp_path):
    config, _ = load_config()
    options = config["residual"] | {"minimum_group_cases": 2, "minimum_group_dates": 2}
    levels = np.array([.1, .5, .9])
    origins = np.array(["2024-12-02", "2024-12-03", "2024-12-04"], dtype="datetime64[D]")
    cal = (date(2024, 12, 2), date(2024, 12, 5))
    y = np.array([0., 2., 3.])
    pred = np.array([1., 1., 1.])
    vol = np.array([0., 0., 3.])
    cutoff = date(2024, 12, 2)
    state = residual_fit(y, pred, vol, origins, cutoff, cal, 2, levels, options)
    assert state["raw"] == [-1., 1., 2.]
    assert set(state["groups"]) == {"0"}
    assert state["latest_label_end"] == "2024-12-05"
    assert residual_predict(state, "pooled_additive", pred, vol, 2)[0].tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="chronological"):
        residual_fit(y, pred, vol, origins, date(2024, 12, 3), cal, 2, levels, options)
    with pytest.raises(ValueError, match="chronological"):
        residual_fit(y, pred, vol, origins, cutoff, cal, 3, levels, options)
    with pytest.raises(ValueError, match="alignment"):
        residual_fit(y, pred[:2], vol, origins, cutoff, cal, 2, levels, options)
    with pytest.raises(ValueError, match="horizon"):
        residual_predict(state, "volume_scaled_grouped", pred, vol, 3)
    artifact = tmp_path / "calibration.json"
    artifact.write_text(json.dumps(state), encoding="utf-8")
    reload = json.loads(artifact.read_text(encoding="utf-8"))
    assert np.array_equal(
        residual_predict(reload, "volume_scaled_grouped", pred, vol, 2),
        residual_predict(state, "volume_scaled_grouped", pred, vol, 2),
    )


def test_empirical_cumulative_keeps_zero_and_rejects_gaps():
    history = np.array([[0., 2., np.nan, 4., 6.]])
    q, count = historical_quantiles(history, 2, np.array([.3, .8]))
    assert np.array_equal(count, [2])
    assert np.array_equal(q, [[2, 10]])


def test_arrow_history_and_exact_target_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(freshretail_phase4_data, "INPUTS", tmp_path)
    out = dense_history(pa.array([[2., None, 0.], [3.], []]).slice(1))
    assert out.shape == (2, 56)
    assert out[0, -1] == 3 and np.isnan(out[0, :-1]).all() and np.isnan(out[1]).all()
    when = np.array(["2025-01-01", "2025-01-02", "2025-01-04", "2025-01-03"],
                    dtype="datetime64[D]")
    pq.write_table(pa.table({
        "store_id": [1, 1, 1, 1], "product_id": [1, 1, 1, 2],
        "day": pa.array(when, type=pa.date32()), "y": [0., 2., 6., 10.],
        "flags": [0, 1, 0, 0],
    }), tmp_path / "observed.parquet")
    y, clear = targets_for_keys(np.ones(4, dtype=int), np.array([1, 1, 2, 1]), when, 2)
    assert y[0] == 2 and np.isnan(y[1:]).all()
    assert not clear.any()


def test_forecast_distributions_pinball_sharpness_and_tied_coverage():
    levels = np.array([.1, .5, .9])
    stats = distribution_scores(np.array([0., 2.]), np.array([[0., 0., 1.], [0., 1., 3.]]), levels)
    assert stats["mean_pinball"] == pytest.approx(.15)
    assert stats["fraction_below"] == [0., 0., 1.]
    assert stats["fraction_at_or_below"] == [.5, .5, 1.]
    assert stats["interval_width"] == stats["interval_score"] == 2
    assert stats["interval_coverage"] == 1
    raw = np.array([[3., -1., 2.]])
    assert crossing(raw)["max_adjacent_inversion"] == 4
    assert crossing(rearrange(raw))["crossing_cases"] == 0
    assert rearrange(raw).tolist() == [[0, 2, 3]]
    with pytest.raises(ValueError, match="strictly"):
        check_levels(np.array([.8, .8, 1.]))


def test_newsvendor_scaled_pinball_and_registered_fractile():
    q, y = np.array([1., 3., 4.]), np.array([0., 5., 2.])
    tau = critical_fractile(1, 4)
    assert tau == .8
    assert quantile_column(np.array([.5, 2/3, .8]), 1, 2) == 1
    costs = cost_details(y, q, 1, 4)
    assert costs["total_loss"] == 11
    assert costs["total_overage_penalty"] + costs["total_underage_penalty"] == 11
    assert costs["mean_loss"] == pytest.approx(5 * pinball(y, q, tau).mean())
    with pytest.raises(ValueError, match="exact registered"):
        quantile_column(np.array([.5, .8]), 1, 9)


def test_forecast_policy_integration_uses_only_issued_targets():
    levels = np.array([.5, .8])
    plan = issued_plans({"mean": np.full(4, 5.)},
                        {"residual__mean": np.tile([5., 7.], (4, 1))},
                        levels, 1., 1., 4.)
    protected = np.array([[4., 1., 5., 4.]])
    p = plan["residual__mean"].reshape(1, 4)
    sc = Scenario(2, 1)
    ledger = forecast_replay(protected, p, 3, np.array([2.]), sc, incoming=np.array([[1., 2.]]))
    assert ledger.orders.tolist() == [[2., 3., 1., 3.]]
    assert ledger.receipts.tolist() == [[1., 2., 2., 3.]]
    assert ledger.terminal_pipeline.tolist() == [[1., 3.]]
    assert replay_scores(ledger, sc, 1)["total_cost"] == 13
    mutated = protected.copy()
    mutated[0, 2:] = 1000
    other = forecast_replay(mutated, p, 3, np.array([2.]), sc, incoming=np.array([[1., 2.]]))
    assert np.array_equal(ledger.orders[:, :3], other.orders[:, :3])
    assert np.allclose(ledger.fulfilled + ledger.lost, protected)
    with pytest.raises(ValueError, match="lead plus review"):
        forecast_replay(protected, p, 2, np.array([2.]), sc)


def test_registered_scenario_grid_and_store_bootstrap():
    assert len(set(SCENARIOS)) == 13
    assert {s.protection for s in SCENARIOS} == {1, 2, 3, 5}
    v, s = np.array([1., 1., -1., -1.]), np.array([1, 1, 2, 2])
    a = paired_store_interval(v, s, 29, 1000)
    assert a == paired_store_interval(v, s, 29, 1000)
    assert a["descriptive_95_interval"] == [-1., 1.]


def test_direct_quantile_round_trip(tmp_path):
    cfg, key = load_config()
    x = np.arange(20, dtype=np.float32)[:, None]
    y = x[:, 0] / 2
    model = train("boost", x, y, ("history",), {"num_leaves": 5, "iterations": 8}, {
        "objective": "quantile", "alpha": .8, "min_data_in_leaf": 2, "num_threads": 2,
        "verbosity": -1, "seed": cfg["seed"],
    })
    path = tmp_path / "native"
    meta = save_model(path, model, {"algorithm": "boost", "configuration_id": key,
                                   "feature_names": ["history"]})
    assert np.array_equal(raw_quantile_model(model, x),
                          raw_quantile_model(read_model(path, key, meta), x))


def test_phase4_and_phase5_guards_fail_before_data_mount(tmp_path):
    cfg, key = load_config()
    cfg["assessment"] = ["2025-06-02", "2025-07-13"]
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="boundary"):
        load_config(p)
    receipt = tmp_path / "proposed.sha256"
    receipt.write_text("wrong", encoding="ascii")
    with pytest.raises(ValueError, match="digest"):
        validate_final(cfg, key, path=p, receipt=receipt)
    receipt.write_text(digest(p), encoding="ascii")
    final = {"status": "approved"}
    p.write_text(json.dumps(final), encoding="utf-8")
    receipt.write_text(digest(p), encoding="ascii")
    with pytest.raises(ValueError, match="boundaries"):
        validate_final(cfg, key, path=p, receipt=receipt)


def test_official_mask_scope_metrics_and_asof_coverage():
    a, b = (1, 1, OFFICIAL_START), (2, 1, OFFICIAL_START)
    roster = [a, b] + [(1, 1, OFFICIAL_START + timedelta(days=i)) for i in range(1, 7)]
    values = {**dict.fromkeys(roster[2:], 1.), b: 2., a: 0.}
    assert verify_official_keys(roster, values).tolist() == [0, 2] + [1] * 6
    with pytest.raises(ValueError, match="exact unique"):
        verify_official_keys([a, b], {a: 0.})
    with pytest.raises(ValueError, match="unique"):
        verify_official_keys([a, a], {a: 1.})
    score = official_score(np.array([1., 20., 40., 3.]), np.array([3., 0., 0., 2.]),
                           np.array([0., -1., 1., 1.]), np.array([0, 0, 3, 0]))
    assert score == {"required": 4, "scored": 2, "observed": 4., "wape": .75, "wpe": .25,
                     "mae": 1.5, "mse": 2.5}
    assert official_score(np.zeros(1), np.ones(1), np.zeros(1), np.zeros(1))["wape"] is None
    assert "stock_hour6_22_cnt" not in approved_forecast_fields("benchmark-compatible")
    assert "avg_temperature" not in approved_forecast_fields("operational")
    known = [(date(2025, 7, 13), 3.), (OFFICIAL_START, 999.)]
    assert released_history(known, OFFICIAL_START) == known[:1]
