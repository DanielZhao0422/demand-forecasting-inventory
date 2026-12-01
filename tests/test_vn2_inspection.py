import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from demand_inventory.vn2_inspection import (
    HISTORY,
    RELEASE_NAMES,
    archive_inventory,
    inspect_history,
    read_history,
    sales_kind,
)


def write_fixture(
    path: Path, *, duplicate: bool = False, later_sales: str = "99999", release_names: bool = False
) -> None:
    keys = ["store", "product"]
    weeks = ["2023-01-02", "2023-01-09", "2023-01-16"]
    sales = [
        keys + weeks,
        ["S1", "P1", "0.0", "4.0", later_sales],
        ["S2", "P1", "", "-1", later_sales],
    ]
    if duplicate:
        sales.append(sales[1])
    files = {
        HISTORY[0]: sales,
        HISTORY[1]: [
            keys + weeks + ["2023-01-23"],
            ["S1", "P1", "0", "1", "0", "future-only"],
            ["S3", "P1", "1", "", "1", "future-only"],
        ],
        HISTORY[2]: [keys + ["category"], ["S1", "P1", "A"], ["S2", "P1", "A"]],
        HISTORY[3]: [keys + ["on_hand"], ["S1", "P1", "6"], ["S2", "P1", "0"]],
    }
    with ZipFile(path, "w") as archive:
        for name, rows in files.items():
            buffer = io.StringIO(newline="")
            csv.writer(buffer).writerows(rows)
            member = RELEASE_NAMES.get(name, name) if release_names else name
            archive.writestr(f"official/{member}", buffer.getvalue())
        archive.writestr("official/Week 1 - Sales.csv", b"\xff\x00unreadable payload")
        archive.writestr("official/vn2_play.py", "raise RuntimeError('Never execute this fixture')")


class Vn2InspectionTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = Path(__file__).resolve().parents[1] / "outputs"
        scratch.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "fixture.zip"
        self.args = SimpleNamespace(
            cutoff=date(2023, 1, 9), key_width=2, date_format="%Y-%m-%d",
            encoding="utf-8-sig", delimiter=",",
        )
        write_fixture(self.path)

    def inspect(self) -> dict:
        with ZipFile(self.path) as archive:
            return inspect_history(archive, archive_inventory(archive), self.args)

    def test_manifest_is_deterministic_and_does_not_decode_evaluation_payload(self) -> None:
        command = [sys.executable, "-m", "demand_inventory.vn2_inspection", str(self.path)]
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
        first = subprocess.run(command, capture_output=True, check=True, text=True, env=env).stdout
        second = subprocess.run(command, capture_output=True, check=True, text=True, env=env).stdout
        self.assertEqual(first, second)
        report = json.loads(first)
        self.assertEqual(report["archive_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertFalse(report["holdout_members_opened"])
        self.assertNotIn("history", report)
        self.assertEqual(len(report["members_metadata_only"]), 6)
        schema = subprocess.run(
            [*command, "--schema"], capture_output=True, check=True, text=True, env=env
        )
        headers = json.loads(schema.stdout)["historical_headers"]
        self.assertEqual(set(headers), set(HISTORY))
        self.assertEqual(headers[HISTORY[0]]["columns"][0:2], ["store", "product"])

    def test_history_reads_only_allowlisted_week_zero_members(self) -> None:
        with ZipFile(self.path) as archive, patch.object(
            archive, "open", wraps=archive.open
        ) as opened:
            members = archive_inventory(archive)
            with self.assertRaisesRegex(ValueError, "allowlisted"):
                read_history(
                    archive, members, "Week 1 - Sales.csv", encoding="utf-8", delimiter=","
                )
            inspect_history(archive, members, self.args)
            actual = {Path(call.args[0].filename).name for call in opened.call_args_list}
            self.assertEqual(actual, set(HISTORY))

    def test_panel_preserves_blanks_and_negative_values_and_reconciles_keys(self) -> None:
        report = self.inspect()
        panel = report["development_panel"]
        self.assertEqual(
            panel["sales_cell_types"], {"zero": 1, "positive": 1, "blank": 1, "negative": 1}
        )
        self.assertEqual(panel["max_valid_sales_units"], 4)
        self.assertIn(
            ("[no matching key/week]", "blank", 1), panel["sales_kind_by_availability_token"]
        )
        coverage = report["key_reconciliation"][HISTORY[1]]
        self.assertEqual((coverage["missing_vs_sales"], coverage["extra_vs_sales"]), (1, 1))

    def test_post_cutoff_sales_changes_leave_development_panel_unchanged(self) -> None:
        first = self.inspect()
        write_fixture(self.path, later_sales="non-numeric")
        second = self.inspect()
        self.assertEqual(first["development_panel"], second["development_panel"])
        self.assertNotEqual(
            first["files"][HISTORY[0]]["sha256"], second["files"][HISTORY[0]]["sha256"]
        )

    def test_release_filenames_and_extra_flag_periods_are_handled(self) -> None:
        write_fixture(self.path, release_names=True)
        report = self.inspect()
        self.assertTrue(report["files"][HISTORY[0]]["member"].endswith(RELEASE_NAMES[HISTORY[0]]))
        self.assertEqual(report["availability_only_weeks"], 1)
        self.assertNotIn("future-only", report["development_panel"]["availability_token_counts"])
        with ZipFile(self.path) as archive:
            header, records, _ = read_history(
                archive, archive_inventory(archive), HISTORY[1],
                encoding="utf-8", delimiter=",", cutoff=self.args.cutoff,
            )
        self.assertEqual(header[-1], "2023-01-23")
        self.assertEqual(len(records[0]), 4)

    def test_duplicate_keys_are_reported_and_panel_is_skipped(self) -> None:
        write_fixture(self.path, duplicate=True)
        report = self.inspect()
        self.assertEqual(report["key_reconciliation"][HISTORY[0]]["duplicate_rows"], 1)
        self.assertIn("panel_skipped", report)
        self.assertNotIn("development_panel", report)

    def test_ambiguous_archive_member_names_are_rejected(self) -> None:
        with ZipFile(self.path, "a") as archive:
            archive.writestr("mirror/week 0 - sales.csv", "")
        with ZipFile(self.path) as archive, self.assertRaisesRegex(ValueError, "ambiguous"):
            archive_inventory(archive)

    def test_numeric_classification_distinguishes_missing_and_invalid_cells(self) -> None:
        values = ["  ", "0", "2", "0.5", "-1", "NaN", "missing"]
        kinds = ["blank", "zero", "positive", "noninteger", "negative", "nonfinite", "nonnumeric"]
        self.assertEqual(list(map(sales_kind, values)), kinds)


if __name__ == "__main__":
    unittest.main()
