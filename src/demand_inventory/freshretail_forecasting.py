"""Date-keyed features, complete labels, and closed-label folds."""

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np

from demand_inventory.freshretail_inspection import CUTOFF

DEVELOPMENT_END = date.fromisoformat(CUTOFF)
PROTECTION_PERIODS = (1, 2, 3, 4, 5, 7)
PLAIN_FEATURES = (
    "lag1", "lag7", "lag14", "lag28", "mean7", "mean28", "sd28", "n28", "zero_share",
    "activity28", "discount28", "temperature7", "rain7", "humidity7", "wind7",
    "origin_weekday_sin", "origin_weekday_cos", "annual_sin", "annual_cos",
)
STOCK_FEATURES = (
    "flag_share28", "daytime_flags28", "flagged_hours7", "positive_flagged28",
    "unflagged_hours28", "sales_per_unflagged_hour28", "flags_lag1", "clear_mean28",
)


@dataclass(frozen=True)
class Fold:
    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("Fold end precedes start")


SELECTION_FOLDS = tuple(
    Fold(date(2025, 3, 31) + timedelta(weeks=i), date(2025, 4, 6) + timedelta(weeks=i))
    for i in range(5)
)
PILOT_FOLD = Fold(date(2025, 3, 24), DEVELOPMENT_END)


def check_development(day: date) -> None:
    if day > DEVELOPMENT_END:
        raise ValueError("This workflow is restricted to outcomes through March 30, 2025")


def build_features(
    db: duckdb.DuckDBPyConnection, origins: list[date], *, sample_modulus: int = 1,
    sample_bucket: int = 0,
) -> None:
    """Use the last 56 calendar days before each issuance, including explicit gaps.

    Expects canonical observations as `daily`. The output has one row per eligible
    pair and origin, with eligibility based on at least one prior-28-day record.
    """
    if origins:
        check_development(max(origins) - timedelta(days=1))
    _build_calendar_features(db, origins, sample_modulus, sample_bucket)


def _build_calendar_features(db, origins: list[date], sample_modulus: int, sample_bucket: int):
    """Shared calculation. Phase 5 calls this only on verified released inputs."""
    if not origins or len(set(origins)) != len(origins) or not 0 <= sample_bucket < sample_modulus:
        raise ValueError("Require distinct origins and a valid sample bucket")
    start = min(origins) - timedelta(days=56)
    stop = max(origins)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE features AS
        WITH origins AS (SELECT unnest(?::DATE[]) AS origin),
        prior AS MATERIALIZED (
            SELECT * FROM daily WHERE day >= ? AND day < ?
            AND md5_number_lower(concat_ws(':', store_id, product_id, 20261129)) % ? = ?
        ), spans AS (
            SELECT store_id, product_id, min(day) AS first, max(day) AS last
            FROM prior GROUP BY 1,2
        ), calendar AS (
            SELECT store_id, product_id, unnest(generate_series(
                greatest(first - 56, ?::DATE), least(last + 28, ?::DATE), INTERVAL 1 DAY
            ))::DATE AS origin
            FROM spans
        ), w AS (
            SELECT c.store_id, c.product_id, c.origin,
                list(sale_amount ORDER BY c.origin) OVER history AS history56,
                lag(sale_amount, 1) OVER dates AS lag1,
                lag(sale_amount, 7) OVER dates AS lag7,
                lag(sale_amount, 14) OVER dates AS lag14,
                lag(sale_amount, 28) OVER dates AS lag28,
                lag(stock_hour6_22_cnt, 1) OVER dates AS flags_lag1,
                avg(sale_amount) OVER week AS mean7,
                avg(sale_amount) OVER month AS mean28,
                stddev_pop(sale_amount) OVER month AS sd28,
                count(sale_amount) OVER month AS n28,
                avg((sale_amount = 0)::INT) OVER month AS zero_share,
                avg(activity_flag) OVER month AS activity28,
                avg(discount) OVER month AS discount28,
                avg(avg_temperature) OVER week AS temperature7,
                avg(precpt) OVER week AS rain7,
                avg(avg_humidity) OVER week AS humidity7,
                avg(avg_wind_level) OVER week AS wind7,
                avg((stock_hour6_22_cnt > 0)::INT) OVER month AS flag_share28,
                avg(stock_hour6_22_cnt) OVER month AS daytime_flags28,
                avg(flagged_hours) OVER week AS flagged_hours7,
                avg(positive_flagged_hours) OVER month AS positive_flagged28,
                sum(unflagged_daytime_hours) OVER month AS unflagged_hours28,
                sum(unflagged_daytime_sales) OVER month
                    / nullif(unflagged_hours28, 0) AS sales_per_unflagged_hour28,
                avg(sale_amount) FILTER (WHERE stock_hour6_22_cnt = 0)
                    OVER month AS clear_mean28
            FROM calendar c LEFT JOIN prior p
                ON (p.store_id, p.product_id, p.day) = (c.store_id, c.product_id, c.origin)
            WINDOW dates AS (PARTITION BY c.store_id, c.product_id ORDER BY c.origin),
                history AS (dates ROWS BETWEEN 56 PRECEDING AND 1 PRECEDING),
                week AS (dates ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING),
                month AS (dates ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING)
        )
        SELECT w.*, sin(2*pi()*isodow(origin)/7) AS origin_weekday_sin,
            cos(2*pi()*isodow(origin)/7) AS origin_weekday_cos,
            sin(2*pi()*dayofyear(origin)/366) AS annual_sin,
            cos(2*pi()*dayofyear(origin)/366) AS annual_cos
        FROM w JOIN origins USING(origin) WHERE n28 > 0
    """, [origins, start, stop, sample_modulus, sample_bucket, start, stop])


def build_labels(
    db: duckdb.DuckDBPyConnection, fold: Fold, *, fit_at: date,
) -> None:
    """Generate separate day and protection labels with explicit date availability."""
    check_development(fold.end)
    check_development(fit_at - timedelta(days=1))
    if fit_at > fold.start:
        raise ValueError("Fit must occur by the first scoring day")
    db.execute("""
        CREATE OR REPLACE TEMP TABLE labels AS
        WITH days AS (
            SELECT f.store_id, f.product_id, f.origin, h,
                f.origin + (h - 1)::INT AS target_day, d.sale_amount, d.stock_hour6_22_cnt
            FROM features f CROSS JOIN range(1, 8) horizons(h)
            LEFT JOIN (
                SELECT * FROM daily WHERE day >= (SELECT min(origin) FROM features)
                    AND day <= ?
            ) d ON (d.store_id, d.product_id, d.day) =
                   (f.store_id, f.product_id, f.origin + (h - 1)::INT)
        ), windows AS (
            SELECT *,
                count(sale_amount) OVER protection AS observed,
                sum(sale_amount ORDER BY h) OVER protection AS total,
                bool_and(stock_hour6_22_cnt = 0) OVER protection AS clear
            FROM days WINDOW protection AS (
                PARTITION BY store_id, product_id, origin ORDER BY h
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        ), labels AS (
            SELECT store_id, product_id, origin, h, target_day AS label_start,
                target_day AS label_end, 'day' AS kind, sale_amount AS y,
                stock_hour6_22_cnt = 0 AS daytime_clear
            FROM days WHERE sale_amount IS NOT NULL
            UNION ALL
            SELECT store_id, product_id, origin, h, origin, target_day, 'protection',
                total, clear
            FROM windows WHERE observed = h AND h IN (SELECT unnest(?::INTEGER[]))
        )
        SELECT *, label_end + 1 AS available_on,
            CASE WHEN label_end < ? THEN 'fit'
                 WHEN origin >= ? AND label_start >= ? AND label_end <= ? THEN 'score'
            END AS split
        FROM labels WHERE split IS NOT NULL
    """, [fold.end, list(PROTECTION_PERIODS), fit_at, fold.start, fold.start, fold.end])


BASELINES = (
    "last", "mean7", "mean28", "seasonal", "weekday", "ses", "availability_mean",
)


def baseline_paths(
    history: np.ndarray, clear_mean: np.ndarray, *, alpha: float = 0.2,
) -> dict[str, np.ndarray]:
    """Forecast a 7-day path from a 56-column matrix of as-of daily histories."""
    if history.ndim != 2 or history.shape[1] != 56 or not 0 < alpha <= 1:
        raise ValueError("Expected 56 calendar columns and an alpha in (0, 1]")
    if len(clear_mean) != len(history) or np.any(np.all(np.isnan(history[:, -28:]), axis=1)):
        raise ValueError("Every eligible series needs an observation in the last 28 days")
    seen = np.isfinite(history)
    positions = np.where(seen, np.arange(56), 0).max(axis=1)
    last = history[np.arange(len(history)), positions]
    average = np.nanmean(history[:, -28:], axis=1)
    n7 = seen[:, -7:].sum(axis=1)
    recent = np.divide(np.nansum(history[:, -7:], axis=1), n7, out=average.copy(), where=n7 > 0)
    weekday_hist = history[:, -28:].reshape(-1, 4, 7)
    count = np.isfinite(weekday_hist).sum(axis=1)
    weekday = np.divide(
        np.nansum(weekday_hist, axis=1), count, out=np.tile(average[:, None], (1, 7)),
        where=count > 0,
    )
    level = np.full(len(history), np.nan)
    for sales in history.T:
        level = np.where(np.isnan(sales), level, np.where(
            np.isnan(level), sales, (1 - alpha) * level + alpha * sales,
        ))
    seasonal = np.where(seen[:, -7:], history[:, -7:], weekday)
    constant_paths = {
        name: np.broadcast_to(levels[:, None], seasonal.shape)
        for name, levels in (
            ("last", last), ("mean7", recent), ("mean28", average), ("ses", level),
            ("availability_mean", np.where(np.isnan(clear_mean), average, clear_mean)),
        )
    }
    return constant_paths | {"seasonal": seasonal, "weekday": weekday}
