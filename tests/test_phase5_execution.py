from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from demand_inventory import phase5_official
from demand_inventory.freshretail_phase3_data import digest
from demand_inventory.phase5 import DEVELOPMENT_SHIFT, PROPOSAL, load_freeze
from demand_inventory.phase5_access import (
    HISTORY,
    AccessLog,
    Broker,
    Schedule,
    connection,
    read_bundle,
    read_json,
    write_bundle,
    write_json,
)
from demand_inventory.phase5_official import (
    asset_event,
    official_metrics,
    psd_history,
    roster_contract,
)
from demand_inventory.phase5_scoring import contrasts, paired_interval
from demand_inventory.phase5_worker import (
    STRATA,
    array,
    feature_table,
    fit_data,
    prediction_contract,
    quantile_columns,
    staged_history,
    targets,
    verify_bank,
    verify_calibration,
)


@pytest.fixture
def design():
    config = read_json(PROPOSAL)
    return config, Schedule.from_config(config, DEVELOPMENT_SHIFT)


def observation_fixture(start, days):
    table = {
        "store_id": [1] * len(days),
        "product_id": [2] * len(days),
        "day": [start + timedelta(d) for d in days],
    }
    table |= {c: [0.] * len(days) for c in HISTORY[3:]}
    return pa.table(table)


def test_release_then_features_future_mutation(tmp_path, design):
    _, schedule = design
    origin = schedule.start
    observations = observation_fixture(origin, list(range(-35, 4)))
    with connection() as db:
        db.register("daily", observations)
        broker = Broker(db, tmp_path, "key", schedule, {"file": "synthetic", "sha256": "abc"})
        first = broker.history(origin, tmp_path / "before")
        db.unregister("daily")
        db.register("original", observations)
        db.execute("""CREATE VIEW daily AS SELECT * REPLACE (
            CASE WHEN day>=DATE '2025-01-20' THEN 100. ELSE sale_amount END AS sale_amount,
            CASE WHEN day>=DATE '2025-01-20' THEN 99. ELSE precpt END AS precpt,
            CASE WHEN day>=DATE '2025-01-20' THEN 3. ELSE stock_hour6_22_cnt END AS stock_hour6_22_cnt
            ) FROM original""")
        second = broker.history(origin, tmp_path / "after")
        assert first.read_bytes() == second.read_bytes()
        issued = staged_history(second, "key", origin, "abc")
        assert feature_table(issued, origin)["mean7"].to_pylist() == [0.]
        with pytest.raises(ValueError, match="Future"):
            broker.history(origin, tmp_path / "illegal", last=origin)
        with pytest.raises(ValueError, match="authorized"):
            broker.history(date(2025, 5, 1), tmp_path / "too-late")
        with pytest.raises(ValueError, match="Missing"):
            broker.scoring_labels(tmp_path / "labels", [], reject_missing)
    assert not (tmp_path / "labels").exists()
    assert broker.log.verify()
    assert b'"status":"denied"' in broker.log.path.read_bytes()


def reject_missing(paths, dates):
    if len(paths) != len(dates):
        raise ValueError("Missing predictions")


@pytest.mark.parametrize("future,extra", [(True, False), (False, True)])
def test_forged_release_rejected_by_worker(tmp_path, design, future, extra):
    _, schedule = design
    origin = schedule.start
    obs = observation_fixture(origin, [-1, int(not future) * -2])
    if extra:
        obs = obs.append_column("psd", pa.array([1., 1.]))
    receipt = write_bundle(tmp_path / "input", obs, config="key", kind="history",
                           first=str(origin - timedelta(56)), last=str(origin - timedelta(1)),
                           origin=str(origin), source="abc")
    with pytest.raises(ValueError, match="prohibited|unavailable"):
        staged_history(receipt, "key", origin, "abc")


def test_hash_receipt_and_append_chain(tmp_path):
    receipt = write_bundle(tmp_path / "input", pa.table({"x": [1]}), config="key", kind="predictions")
    with pytest.raises(ValueError, match="configuration"):
        read_bundle(receipt, "wrong", "predictions")
    with (receipt.parent / "data.parquet").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="digest"):
        read_bundle(receipt, "key", "predictions")
    log = AccessLog(tmp_path / "events.jsonl", "execution", "key")
    log.append(stage="history", status="success")
    log.append(stage="score-labels", status="denied")
    assert log.verify()
    log.path.write_bytes(log.path.read_bytes().replace(b"history", b"editing"))
    with pytest.raises(ValueError, match="chain"):
        log.verify()


def test_protected_command_checks_authorization_before_source_access(tmp_path):
    config = read_json(PROPOSAL)
    schedule = Schedule.from_config(config)
    with connection() as db:
        broker = Broker(db, tmp_path, "key", schedule,
                        {"file": "file-must-not-be-opened", "sha256": "abc"}, protected=True)
        with pytest.raises(PermissionError, match="Phase 5B"):
            broker.mount_protected("prepare-banks", schedule.start - timedelta(1))
    assert b'"status":"denied"' in broker.log.path.read_bytes()


def test_cluster_ratios_use_paired_summed_contributions():
    a, b, observed = (np.array(v, dtype=float) for v in ([3, 2, 1], [1, 2, 3], [10, 0, 1]))
    ids = np.array([1, 2, 2])
    result = paired_interval(a, b, observed, ids, draws=1000, seed=20261129)
    assert result == paired_interval(a, b, observed, ids, draws=1000, seed=20261129)
    assert np.allclose(result["absolute_interval"], [-2, .2])
    assert np.allclose(result["relative_interval"], [-.4, 2.])
    empty = paired_interval(a, b, observed * 0, ids)
    assert empty["absolute_interval"] is None and empty["undefined_absolute_draws"] == 1000


def test_registered_primary_contrasts(design):
    config, _ = design
    registry = contrasts(config)
    assert len({r["id"] for r in registry}) == len(registry)
    ranked = [r for r in registry if r["class"] == "primary"]
    assert [(r["candidate"], r["reference"]) for r in ranked] == [
        ("buffered__ridge_stockout", "buffered__conventional"),
        ("residual__boost_stockout", "pooled__conventional"),
    ]
    assert len({row["scenario"] for row in registry if row["section"] == "sequential"}) == 13
    assert load_freeze()[1] == config


def test_later_bank_and_unavailable_calibration_fail_before_model_use(tmp_path, design):
    config, schedule = design
    write_json(tmp_path / "bank.json", {
        "fit_at": str(schedule.start), "config": "key", "source": "abc",
        "registry": config["feature_registry"], "revision": config["source_revision"],
        "bank_id": "final", "permitted": [str(schedule.start), str(schedule.end + timedelta(1))],
    })
    with pytest.raises(ValueError, match="unavailable"):
        verify_bank(tmp_path, config, "key", schedule, schedule.start - timedelta(1), "abc", final=True)
    path = tmp_path / "cal.json"
    state = {"latest_label_end": str(schedule.calibration_end + timedelta(1))}
    write_json(path, {
        "config": "key", "earlier_bank": "earlier", "fit_at": str(schedule.calibration_fit),
        "period": [str(schedule.calibration_start), str(schedule.calibration_end)],
        "selected": config["calibration"]["residual_methods"],
        "horizons": {str(h): {"models": dict.fromkeys(config["models"], state)}
                     for h in config["protection_periods"]},
    })
    with pytest.raises(ValueError, match="unavailable labels"):
        verify_calibration(path, "key", config, schedule, schedule.start, "earlier")


def test_missing_duplicate_or_unregistered_predictions_are_rejected(design):
    config, schedule = design
    origin = schedule.start
    rows = targets(config, daily=False)
    count = len(rows)
    data = {"store_id": [1]*count, "product_id": [2]*count, "origin": [origin]*count,
            "kind": [k for k, _ in rows], "horizon": [h for _, h in rows]}
    data |= {n: [1.]*count for n in (*STRATA, *config["models"])}
    qs = quantile_columns(config)
    data |= {n: pa.nulls(count) for cols in qs.values() for n in cols}
    data |= {f"raw__{n}": pa.nulls(count) for arm, cols in qs.items()
             if arm.startswith("direct") for n in cols}
    table = pa.table(data)

    def validate(value):
        prediction_contract(value, origin, [(1, 2)], config, daily=False,
                            calibrated=False, direct=False)

    validate(table)
    for bad in (table.slice(1), pa.concat_tables([table.slice(0, 1), table.slice(0, count-1)])):
        with pytest.raises(ValueError, match="keys"):
            validate(bad)


def test_official_projection_and_mask_remain_separate():
    start = date(2025, 7, 14)
    table = pa.table({"store_id": [1]*7, "product_id": [2]*7,
                      "day": [start + timedelta(i) for i in range(7)]})
    roster = roster_contract(table, "operational")
    pred = table.append_column("model", pa.array([0., 3., 1., 1., 1., 1., 1.]))
    labels = (table.append_column("sale_amount", pa.array([5., 2., 1., 8., 8., 8., 8.]))
              .append_column("stock_hour6_22_cnt", pa.array([0, 0, 0, 1, 1, 1, 1]))
              .append_column("psd", pa.array([-1., 2., 2., 2., 2., 2., 2.])))
    with pytest.raises(ValueError, match="prohibited"):
        roster_contract(labels, "operational")
    assert official_metrics(pred, labels, roster, ["model"]) == {
        "scored_series": 1, "metrics": {"model": {
            "required": 7, "scored": 2, "observed": 3., "wape": 1/3,
            "wpe": 1/3, "mae": .5, "mse": .5,
        }},
    }
    with pytest.raises(ValueError, match="same sealed keys"):
        official_metrics(pred.slice(1), labels, roster, ["model"])
    zeros = labels.set_column(3, "sale_amount", pa.array([0.]*7))
    with pytest.raises(ValueError, match="cohort"):
        official_metrics(pred, zeros, roster, ["model"])


def test_official_psd_uses_only_recorded_days_in_inclusive_window():
    with connection() as db:
        db.execute("""
            CREATE TABLE daily AS SELECT 1 store_id, 2 product_id, CAST(d AS DATE) AS day, y AS sale_amount
            FROM (VALUES ('2025-06-01', 99.), ('2025-06-02', 0.),
                         ('2025-07-13', 6.), ('2025-07-14', 99.)) t(d,y)
        """)
        assert psd_history(db) == {(1, 2): 3.}


def test_official_label_denial_precedes_asset_access(tmp_path):
    log = AccessLog(tmp_path / "access.jsonl", "fixture", "locked")
    with pytest.raises(PermissionError, match="Phase 5B"):
        with asset_event(log, "official-score-labels", tmp_path / "unavailable", "raw", None, "locked"):
            pytest.fail("Unauthorized stage opened the release gate")
    assert log.events()[0]["status"] == "denied"


def test_fit_rejects_unmatured_labels_even_if_rows_are_present(design):
    config, schedule = design
    first = schedule.earlier_fit - timedelta(2)
    values = observation_fixture(first, list(range(-30, 8)))
    fitted, _ = fit_data(values, [first], schedule.earlier_fit, config)
    assert array(fitted, "protection_2").tolist() == [0.]
    assert np.isnan(array(fitted, "protection_3")[0])
    assert np.isnan(array(fitted, "day_3")[0])


def test_synthetic_official_release_issue_and_score(tmp_path, monkeypatch):
    config = read_json(PROPOSAL)
    schedule = Schedule.from_config(config)
    origin = phase5_official.OFFICIAL_START
    target = pa.table({
        "store_id": [1]*7, "product_id": [2]*7,
        "dt": [str(origin + timedelta(i)) for i in range(7)],
        "sale_amount": [1., 10., 1., 1., 1., 1., 1.],
        "stock_hour6_22_cnt": [0, 1, 0, 0, 0, 0, 0],
    })
    target_path, reference_path = (tmp_path / n for n in ("target.parquet", "reference.parquet"))
    pq.write_table(target, target_path)
    pq.write_table(target.append_column("psd", pa.array([0.]*7)), reference_path)
    authority = tmp_path / "reference.json"
    sources = {
        "target": {"file": str(target_path), "sha256": digest(target_path),
                   "bytes": target_path.stat().st_size, "expected_rows": 7},
        "reference": {"file": str(reference_path)},
        "reference_metadata": {"file": str(authority)},
        "protocol": "synthetic-only",
    }
    write_json(authority, {
        "protocol": sources["protocol"], "train_sha256": "synth-history",
        "eval_sha256": digest(target_path), "reference_sha256": digest(reference_path),
        "psd_start": str(phase5_official.PSD_START), "context_cutoff": str(origin),
        "target_rows": 7, "sample_cnt": 6,
    })
    approval = tmp_path / "synthetic-approval.json"
    write_json(approval, {
        "phase": "5B", "config": "fixture", "execution": tmp_path.name,
        "asset_sha256": digest(target_path), "stages": ["official-roster", "official-score-labels"],
        "approval_reference": "synthetic test fixture only",
    })
    history_table = observation_fixture(origin, list(range(-56, 0)))
    history = write_bundle(tmp_path / "official-history", history_table, kind="history", config="fixture",
                           origin=str(origin), first=str(origin-timedelta(56)),
                           last=str(origin-timedelta(1)), source="synth-history")
    bank = tmp_path / "bank"
    bank.mkdir()
    write_json(bank / "bank.json", {"fixture": True})
    monkeypatch.setattr(phase5_official, "verify_bank", lambda *a, **k: {})
    monkeypatch.setattr(phase5_official, "forecast", lambda *a, **k: pa.table({
        "store_id": [1]*7, "product_id": [2]*7, "kind": ["day"]*7, "horizon": list(range(1, 8)),
        **{name: [2.]*7 for name in config["models"]},
    }))
    with connection() as db:
        db.register("daily", history_table)
        broker = Broker(db, tmp_path, "fixture", schedule,
                        {"file": "synthetic history", "sha256": "synth-history"}, protected=True)
        roster = phase5_official.release_roster(broker, tmp_path, sources, "fixture", approval)
        assert read_bundle(roster, "fixture", "official-roster")[1].column_names == [
            "store_id", "product_id", "day",
        ]
        with pytest.raises(FileNotFoundError):
            phase5_official.score_official(broker, tmp_path, config, sources, "fixture", approval,
                                           digest(bank / "bank.json"))
        assert not (tmp_path / "official-labels").exists()
        issued = phase5_official.issue_official(roster, history, bank, tmp_path / "official-issued",
                                               "fixture", config, schedule, "synth-history")
        frozen = digest(issued)
        phase5_official.score_official(broker, tmp_path, config, sources, "fixture", approval,
                                       digest(bank / "bank.json"))
        assert digest(issued) == frozen
    outcomes = read_json(tmp_path / "official-results.json")
    assert outcomes["metrics"]["conventional"]["scored"] == 6
    assert outcomes["metrics"]["conventional"]["wape"] == 1.
    assert broker.log.events()[-1]["prediction_receipt"] == frozen
