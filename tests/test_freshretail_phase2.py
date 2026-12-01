import json
from datetime import date, timedelta

import duckdb
import numpy as np
import pytest

from demand_inventory.forecast_metrics import interval_scores, pinball, point_scores
from demand_inventory.freshretail_forecasting import (
    Fold,
    baseline_paths,
    build_features,
    build_labels,
)
from demand_inventory.freshretail_phase2 import ridge
from demand_inventory.freshretail_phase4_data import dense_history
from demand_inventory.inventory import Scenario, newsvendor, replay, replay_scores


def test_feature_and_label_boundaries_with_gaps_and_future_mutation():
    t = date(2025, 3, 17)
    origins = [t, t + timedelta(days=7)]
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE daily AS SELECT 1 AS store_id, 2 AS product_id, d::DATE AS day,
                CASE WHEN d::DATE = DATE '2025-03-15' THEN 0 ELSE 2 END::DOUBLE AS sale_amount,
                1 AS stock_hour6_22_cnt, 1 AS activity_flag, .1 AS discount,
                20 AS avg_temperature, 0 AS precpt, 50 AS avg_humidity, 2 AS avg_wind_level,
                2 AS flagged_hours, 1 AS positive_flagged_hours, 15 AS unflagged_daytime_hours,
                1 AS unflagged_daytime_sales
            FROM generate_series(DATE '2025-03-01', DATE '2025-03-30', INTERVAL 1 DAY) r(d)
            WHERE d::DATE NOT IN (DATE '2025-03-16', DATE '2025-03-25')
        """)
        build_features(db, origins)
        before = db.execute("SELECT * FROM features WHERE origin = ?", [t]).fetchone()
        assert db.execute("""
            SELECT lag1, lag7, n28, history56[-2], flags_lag1 FROM features WHERE origin = ?
        """, [t]).fetchone() == (None, 2, 15, 0, None)
        rows = db.execute("""
            SELECT history56, mean7 FROM features WHERE origin = ?
        """, [t]).to_arrow_table()
        history = dense_history(rows["history56"].combine_chunks())
        assert np.isnan(history[0, -1])
        assert history[0, -2] == 0
        assert baseline_paths(history, np.array([np.nan]))["mean7"][0, 0] == 10 / 6
        assert rows["mean7"][0].as_py() == 10 / 6
        db.execute("""
            UPDATE daily SET sale_amount = 999, stock_hour6_22_cnt = 0, avg_temperature = 100
            WHERE day >= ?
        """, [t])
        db.execute("INSERT INTO daily SELECT * REPLACE (3 AS product_id) FROM daily WHERE day >= ?",
                   [origins[1]])
        build_features(db, origins)
        assert db.execute("SELECT * FROM features WHERE origin = ?", [t]).fetchone() == before
        assert db.execute("SELECT DISTINCT product_id FROM features").fetchall() == [(2,)]
        fold = Fold(origins[1], date(2025, 3, 30))
        build_labels(db, fold, fit_at=fold.start)
        assert db.execute("""
            SELECT h FROM labels WHERE kind = 'protection' AND split = 'score'
        """).fetchall() == [(1,)]
        assert db.execute("""
            SELECT h, y, daytime_clear FROM labels WHERE kind = 'day' AND split = 'score'
            ORDER BY h
        """).fetchall() == [(h, 999, True) for h in (1, 3, 4, 5, 6, 7)]
        assert db.execute("""
            SELECT max(label_end), max(available_on), count(*)
            FROM labels WHERE split = 'fit'
        """).fetchone() == (date(2025, 3, 23), fold.start, 13)
        with pytest.raises(ValueError, match="March 30"):
            build_labels(db, Fold(fold.start, date(2025, 3, 31)), fit_at=fold.start)
        with pytest.raises(ValueError, match="March 30"):
            build_features(db, [date(2025, 4, 1)])


def test_metric_identities_and_zeros():
    y = np.array([0., 1., 2.])
    p = np.array([0., 2., 0.])
    scores = point_scores(y, p, np.array([1, 1, 2]), np.array([1., 1., 0.]))
    assert scores["wape"] == 1
    assert scores["wpe"] == pytest.approx(-1 / 3)
    assert scores["series_equal_mae"] == 1.25
    assert scores["series_equal_mase7"] == 0.5
    zero = np.zeros(1)
    assert point_scores(zero, zero, zero, np.array([np.nan]))["wape"] is None
    assert newsvendor(y, p, 1, 4)["mean_loss"] == pytest.approx(5 * pinball(y, p, .8).mean())
    assert interval_scores(y, np.zeros(3), np.ones(3))["coverage"] == pytest.approx(2 / 3)
    target = np.array([5.])
    assert abs(target - 4) < abs(target - 7)
    assert newsvendor(target, np.array([4.]), 1, 4)["mean_loss"] > newsvendor(
        target, np.array([7.]), 1, 4,
    )["mean_loss"]


def test_ridge_fit_only_preprocessing_and_constant_target():
    train = np.array([[0, np.nan], [1, np.nan], [2, np.nan]])
    y = np.array([2., 2., 2.])
    score = np.array([[1, 3], [100, np.nan]])
    assert np.array_equal(ridge(train, y, score), y[:2])
    y = np.array([1., 2., 3.])
    assert ridge(train, y, score[:1])[0] == ridge(train, y, score)[0]


def test_inventory_hand_ledger_incoming_delay_tail_and_runoff():
    d = np.array([[4., 1., 5., 4.]])
    plan = np.full_like(d, 7)
    initial = np.array([2.])
    incoming = np.array([[1., 2.]])
    case = Scenario(lead=2, review=1)
    book = replay(d, plan, initial, case, incoming=incoming)
    assert book.position.tolist() == [[5, 4, 6, 4]]
    assert book.orders.tolist() == [[2, 3, 1, 3]]
    assert book.receipts.tolist() == [[1, 2, 2, 3]]
    assert book.fulfilled.tolist() == [[3, 1, 3, 3]]
    assert book.closing.tolist() == [[0, 1, 0, 0]]
    assert book.terminal_pipeline.tolist() == [[1, 3]]
    assert replay_scores(book, case, 1)["total_cost"] == 13
    assert replay(d, plan, initial, case, incoming=incoming, runoff=2).orders.tolist() == [
        [2, 3, 0, 0],
    ]
    immediate = replay(d, plan, initial, Scenario(0, 2))
    assert immediate.orders.tolist() == [[5, 0, 5, 0]]
    assert immediate.lost.tolist() == [[0, 0, 0, 2]]


@pytest.mark.parametrize("lead", [0, 1, 2])
@pytest.mark.parametrize("review", [1, 3])
def test_ledger_matches_independent_order_event_list(lead, review):
    rng = np.random.default_rng(29)
    demand, targets = rng.integers(0, 10, (2, 3, 11)).astype(float)
    opening = np.array([0., 3., 4.])
    scenario = Scenario(lead, review)
    ledger = replay(demand, targets, opening, scenario)
    for i, history in enumerate(demand):
        on_hand = opening[i]
        scheduled = []
        for day, y in enumerate(history):
            on_hand += sum(q for arrival, q in scheduled if arrival == day)
            outstanding = sum(q for arrival, q in scheduled if arrival > day)
            position = on_hand + outstanding
            order = max(0, targets[i, day] - position) if day % review == 0 else 0
            if lead == 0:
                on_hand += order
            elif order > 0:
                scheduled.append((day + lead, order))
            on_hand, lost = max(0, on_hand - y), max(0, y - on_hand)
            assert ledger.orders[i, day] == order
            assert ledger.position[i, day] == position
            assert ledger.closing[i, day] == on_hand
            assert ledger.lost[i, day] == lost
        assert ledger.terminal_pipeline[i].sum() == sum(
            q for arrival, q in scheduled if arrival >= len(history)
        )
    other = replay(demand, np.zeros_like(targets), opening, scenario)
    assert np.array_equal(ledger.fulfilled + ledger.lost, other.fulfilled + other.lost)


def test_zero_demand_and_serializable_scores():
    zeros = np.zeros((1, 6))
    case = Scenario(0, 3)
    result = replay_scores(replay(zeros, zeros, np.array([0.]), case), case, 1)
    assert result["fill"] is None
    assert result["cycle_service"] == 1
    assert result["positive_demand_cycle_service"] is None
    json.dumps(result, allow_nan=False)
