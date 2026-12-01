from datetime import date, datetime, timedelta

import pyarrow as pa
import pytest

from demand_inventory.final_protocol import OFFICIAL_START
from demand_inventory.phase5_access import authorize
from demand_inventory.phase5_official import official_metrics
from demand_inventory.phase5c.official import (
    align,
    checked_labels,
    day_key,
    identifier,
    independent_scores,
    key_index,
)


@pytest.mark.parametrize("value", [
    None, True, -1, 2**63, 1.0, "", "01", "00", " 1", "1 ", "+1", "-0", "1.0",
    "1e0", "１", "1\n", "9223372036854775808",
])
def test_reject_noncanonical_identifiers(value):
    with pytest.raises(ValueError):
        identifier(value)


@pytest.mark.parametrize("value", [
    None, "2025-7-14", "2025-07-14 ", "2025-07-14T00:00:00", "2025-07-21",
    "2025-07-32", datetime(2025, 7, 14),
])
def test_reject_noncanonical_or_out_of_range_dates(value):
    with pytest.raises(ValueError):
        day_key(value)


def test_exact_duplicates_and_normalization_collision_are_different_failures():
    raw = (1, 2, OFFICIAL_START)
    assert key_index([raw, ("1", "2", "2025-07-15")])[(1, 2, date(2025, 7, 15))] == 1
    with pytest.raises(ValueError, match="Duplicate original"):
        key_index([raw, raw])
    with pytest.raises(ValueError, match="normalization collision"):
        key_index([raw, ("1", "2", OFFICIAL_START.isoformat())])


def test_alignment_preserves_original_values_and_rejects_different_key_sets():
    table = pa.table({"store_id": ["10", "2"], "product_id": ["3", "4"],
                      "dt": ["2025-07-14"] * 2, "value": [10., 20.]})
    aligned = align([(2, 4, OFFICIAL_START), (10, 3, OFFICIAL_START)], table)
    assert aligned["store_id"].to_pylist() == ["2", "10"]
    assert aligned["value"].to_pylist() == [20., 10.]
    assert table["store_id"].to_pylist() == ["10", "2"]
    with pytest.raises(ValueError, match="one-to-one"):
        align([(2, 4, OFFICIAL_START), (11, 3, OFFICIAL_START)], table)


@pytest.fixture
def seven_days():
    roster = [(1, 2, OFFICIAL_START + timedelta(days=i)) for i in range(7)]
    target = pa.table({
        "store_id": [1] * 7, "product_id": [2] * 7, "dt": [d.isoformat() for _, _, d in roster],
        "sale_amount": [2., 4., 6., 3., 5., 7., 9.],
        "stock_hour6_22_cnt": [0, 0, 1, 1, 1, 1, 1],
    })
    reference = target.set_column(0, "store_id", pa.array(["1"] * 7)).set_column(
        1, "product_id", pa.array(["2"] * 7),
    ).append_column("psd", pa.array([2.] * 7)).take(pa.array(list(reversed(range(7)))))
    return roster, target, reference


def test_canonical_fixture_matches_frozen_and_independent_metrics(seven_days):
    roster, target, reference = seven_days
    labels = checked_labels(roster, target, reference, {(1, 2): 2.}, 2)
    pred = labels.select(["store_id", "product_id", "day"]).append_column(
        "model", pa.array([4., 3., 0., 0., 0., 0., 0.]),
    )
    observed = official_metrics(pred, labels, roster, ["model"])
    assert observed["scored_series"] == 1
    assert observed["metrics"]["model"] == {
        "required": 7, "scored": 2, "observed": 6., "wape": .5, "wpe": 1/6,
        "mae": 1.5, "mse": 2.5,
    }
    independent_scores(pred, labels, roster, ["model"], observed)


@pytest.mark.parametrize(("name", "values", "error"), [
    ("sale_amount", [4.] * 7, "sales parity"),
    ("stock_hour6_22_cnt", [0] * 7, "stockout-count parity"),
    ("psd", [2. + 1e-10] * 7, "PSD parity"),
])
def test_remaining_parity_rules_fail_closed(seven_days, name, values, error):
    roster, target, reference = seven_days
    changed = reference.set_column(reference.schema.get_field_index(name), name, pa.array(values))
    with pytest.raises(ValueError, match=error):
        checked_labels(roster, target, changed, {(1, 2): 2.}, 2)
    with pytest.raises(ValueError, match="population parity"):
        checked_labels(roster, target, reference, {(1, 2): 2.}, 3)


def test_old_authorization_cannot_authorize_amended_stage(tmp_path):
    path = tmp_path / "approval.json"
    path.write_text('{"phase":"5B","config":"old","execution":"final-v1","asset_sha256":"target",'
                    '"stages":["official-score-labels"],"approval_reference":"fixture"}')
    with pytest.raises(PermissionError):
        authorize(path, "new", "official-score-correction", "final-v1-official-keys-v1", "target")
