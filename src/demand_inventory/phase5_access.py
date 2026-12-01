"""Restricted release broker and hash-linked evaluation receipts."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from demand_inventory.freshretail_analytics import _canonical_tables
from demand_inventory.freshretail_forecasting import DEVELOPMENT_END
from demand_inventory.freshretail_inspection import verify_file
from demand_inventory.freshretail_phase3_data import digest

DAY = timedelta(days=1)
KEY = ("store_id", "product_id", "day")
HISTORY = (*KEY, "sale_amount", "stock_hour6_22_cnt", "activity_flag", "discount",
           "avg_temperature", "precpt", "avg_humidity", "avg_wind_level", "flagged_hours",
           "positive_flagged_hours", "unflagged_daytime_hours", "unflagged_daytime_sales")
LABELS = (*KEY, "sale_amount", "stock_hour6_22_cnt")
ROOT = Path("outputs/phase5a")


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def hash_value(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> str:
    data = canonical(value)
    with path.open("xb") as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def same_schema(table: pa.Table, fields: tuple[str, ...]) -> None:
    if tuple(table.column_names) != fields or any(table[n].null_count for n in fields):
        raise ValueError("Release schema contains missing or prohibited fields or nulls")


def write_bundle(directory: Path, table: pa.Table, **meta) -> Path:
    directory.mkdir()
    payload = directory / "data.parquet"
    pq.write_table(table, payload, compression="zstd")
    receipt = directory / "receipt.json"
    write_json(receipt, meta | {"rows": len(table), "sha256": digest(payload)})
    return receipt


def read_bundle(receipt: Path, config: str, kind: str, fields=None):
    info = read_json(receipt)
    data = receipt.parent / "data.parquet"
    if (info["config"], info["kind"]) != (config, kind) or digest(data) != info["sha256"]:
        raise ValueError("Receipt configuration, purpose or artifact digest mismatch")
    table = pq.read_table(data)
    if len(table) != info["rows"]:
        raise ValueError("Receipt row count mismatch")
    if fields is not None:
        same_schema(table, fields)
    return info, table


class AccessLog:
    """Single writer with a lock file. Hashes detect edits within the retained chain."""

    def __init__(self, path: Path, execution: str, config: str):
        self.path, self.execution, self.config = path, execution, config

    def verify(self) -> str | None:
        events = self.events()
        return events[-1]["event_sha256"] if events else None

    def events(self) -> list[dict]:
        events = []
        previous = None
        if self.path.exists():
            for line in self.path.read_bytes().splitlines():
                event = json.loads(line)
                recorded = event.pop("event_sha256")
                if (event["previous"] != previous or hash_value(event) != recorded
                        or event["execution"] != self.execution or event["config"] != self.config):
                    raise ValueError("Evaluation audit chain is invalid")
                previous = recorded
                events.append(event | {"event_sha256": recorded})
        return events

    def append(self, **details) -> None:
        lock = self.path.with_suffix(".lock")
        with lock.open("xb"):
            pass
        try:
            event = {"timestamp": datetime.now(UTC).isoformat(), "execution": self.execution,
                     "config": self.config, "previous": self.verify()} | details
            with self.path.open("ab") as stream:
                stream.write(canonical(event | {"event_sha256": hash_value(event)}))
        finally:
            lock.unlink()


@dataclass(frozen=True)
class Schedule:
    first_train: date
    last_train: date
    earlier_fit: date
    calibration_end: date
    start: date
    end: date
    monday_origins: tuple[date, ...]

    @property
    def calibration_start(self) -> date:
        return self.earlier_fit

    @property
    def calibration_fit(self) -> date:
        return self.calibration_end + DAY

    @classmethod
    def from_config(cls, config: dict, shift: timedelta = timedelta()) -> "Schedule":
        historical = config["historical"]
        dates = [config["fit"][key] for key in ("first_weekly_origin", "last_weekly_origin")]
        dates += [config["calibration"]["earlier_point_fit_date"],
                  config["calibration"]["period"][1], *historical["dates"]]
        return cls(*(date.fromisoformat(d) + shift for d in dates),
                   tuple(date.fromisoformat(d) + shift for d in historical["point_origins"]))

    def dates(self):
        return [self.start + i * DAY for i in range((self.end - self.start).days + 1)]


def authorize(path: Path | None, config: str, stage: str, execution: str, asset: str) -> None:
    """Approval supplied by the project owner for a named Phase 5B execution."""
    if path is None:
        raise PermissionError(f"Explicit Phase 5B authorization required for {stage}")
    approval = read_json(path)
    if (approval.get("phase"), approval.get("config"), approval.get("execution"),
            approval.get("asset_sha256")) != ("5B", config, execution, asset) or not (
                stage in approval.get("stages", []) and approval.get("approval_reference")
            ):
        raise PermissionError(f"Invalid Phase 5B authorization for {stage}")


class Broker:
    """Only the broker connection has a source. Workers get projected receipts."""

    def __init__(self, db, root: Path, config: str, schedule: Schedule, source: dict,
                 *, protected: bool = False, approval: Path | None = None):
        self.db, self.root, self.config, self.schedule = db, root, config, schedule
        self.source, self.protected, self.approval = source, protected, approval
        self.log = AccessLog(root / "access.jsonl", root.name, config)
        if not protected and schedule.end > DEVELOPMENT_END:
            raise ValueError("Development run exceeds the March 30 boundary")

    @contextmanager
    def access(self, stage: str, first: date, last: date, origin: date | None = None,
               *, prediction_receipt=None, release_receipt=None):
        event = {"stage": stage, "purpose": stage, "asset": self.source["file"],
                 "asset_sha256": self.source["sha256"], "origin": str(origin) if origin else None,
                 "requested": [str(first), str(last)], "released": None,
                 "feature_cutoff": str(origin - DAY) if origin else None,
                 "label_cutoff": str(last) if stage in (
                     "fit", "calibration", "smoke-check", "score-labels",
                 ) else None,
                 "prediction_receipt": prediction_receipt, "release_receipt": release_receipt,
                 "scoring_receipt": None}
        try:
            if self.protected:
                authorize(self.approval, self.config, stage, self.root.name, self.source["sha256"])
            limit = self.schedule.end if self.protected else DEVELOPMENT_END
            if not self.schedule.first_train - 63 * DAY <= first <= last <= limit:
                raise ValueError("Request is beyond authorized release dates")
            yield event
        except Exception as error:
            self.log.append(**event, status="denied", reason=str(error))
            raise
        else:
            self.log.append(**event, status="success")

    def mount_protected(self, stage: str, cutoff: date) -> None:
        """Each authorized stage mounts only its own cutoff inside the broker."""
        schedule = self.schedule
        caps = {"prepare-banks": schedule.start - DAY, "forecast": schedule.end - DAY,
                "historical-score": schedule.end, "official-history": schedule.end}
        if not self.protected or caps.get(stage) != cutoff:
            raise ValueError("Invalid protected mount cutoff")
        with self.access(stage, schedule.first_train - 63 * DAY, cutoff) as event:
            verify_file(Path(self.source["file"]), self.source)
            _canonical_tables(self.db, Path(self.source["file"]), cutoff)
            event["released"] = None  # Mount remains internal to the broker.

    def project(self, first: date, last: date, fields: tuple[str, ...]) -> pa.Table:
        return self.db.execute(
            f"SELECT {', '.join(fields)} FROM daily WHERE day BETWEEN ? AND ? ORDER BY 1,2,3",
            [first, last],
        ).to_arrow_table()

    def history(self, origin: date, destination: Path, *, first: date | None = None,
                last: date | None = None) -> Path:
        first, last = first or origin - 56 * DAY, last or origin - DAY
        with self.access("history", first, last, origin) as event:
            if not (origin - 56 * DAY <= first <= last < origin):
                raise ValueError("Future or out-of-window observations in the feature request")
            if origin not in self.schedule.dates() and not (
                self.schedule.calibration_start <= origin <= self.schedule.start
            ) and origin != self.schedule.end + DAY:
                raise ValueError("Unregistered forecast origin")
            table = self.project(first, last, HISTORY)
            pairs = self.db.execute("""
                SELECT DISTINCT store_id,product_id FROM daily WHERE day BETWEEN ? AND ?
                ORDER BY 1,2
            """, [origin - 28 * DAY, last]).fetchall()
            receipt = write_bundle(destination, table, config=self.config, kind="history",
                                   origin=str(origin), first=str(first), last=str(last),
                                   source=self.source["sha256"], pairs_sha256=hash_value(pairs))
            event.update(released=[str(first), str(last)], release_receipt=digest(receipt))
            return receipt

    def fit(self, fit_at: date, destination: Path) -> Path:
        schedule = self.schedule
        first, last = schedule.first_train - 56 * DAY, fit_at - DAY
        with self.access("fit", first, last, fit_at) as event:
            if fit_at not in (schedule.earlier_fit, schedule.start):
                raise ValueError("Unregistered model-bank fit time")
            receipt = write_bundle(destination, self.project(first, last, HISTORY),
                                   config=self.config, kind="fit", first=str(first), last=str(last),
                                   fit_at=str(fit_at), source=self.source["sha256"])
            event.update(released=[str(first), str(last)], release_receipt=digest(receipt))
            return receipt

    def calibration_labels(self, destination: Path, predictions: list[Path], verify) -> Path:
        return self._label_release("calibration", "calibration-labels", self.schedule.calibration_start,
                                   self.schedule.calibration_end, destination, predictions, verify)

    def smoke_labels(self, destination: Path, predictions: list[Path], verify) -> Path:
        return self._label_release("smoke-check", "smoke-labels", self.schedule.calibration_fit,
                                   self.schedule.start - DAY, destination, predictions, verify)

    def scoring_labels(self, destination: Path, predictions: list[Path], verify) -> Path:
        return self._label_release("score-labels", "score-labels", self.schedule.start,
                                   self.schedule.end, destination, predictions, verify)

    def _label_release(self, stage, kind, first, last, destination, predictions, verify):
        with self.access(stage, first, last) as event:
            chain = verify(predictions, [first + i * DAY for i in range((last-first).days + 1)])
            receipt = write_bundle(destination, self.project(first, last, LABELS),
                                   config=self.config, kind=kind,
                                   first=str(first), last=str(last), predictions=chain)
            event.update(released=[str(first), str(last)], release_receipt=digest(receipt),
                         prediction_receipt=chain)
            return receipt


def check_dates(table: pa.Table, first: date, last: date) -> None:
    same_schema(table, HISTORY)
    day = table["day"].to_numpy()
    if np.any((day < np.datetime64(first)) | (day > np.datetime64(last))):
        raise ValueError("Released data contains unavailable observations")
    for name in HISTORY[3:]:
        if not np.isfinite(table[name].to_numpy()).all():
            raise ValueError(f"Invalid observations in {name}")
    if (table["sale_amount"].to_numpy() < 0).any():
        raise ValueError("Invalid normalized sales")


def connection():
    return duckdb.connect(config={"threads": 4, "memory_limit": "2GB"})
