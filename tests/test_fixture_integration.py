"""Milestone 1 regression check for the published fixture, using the public CLI."""

import csv
from pathlib import Path
import subprocess
import sys


GENERATOR = Path(__file__).resolve().parents[1] / "scripts" / "generate_fixture.py"
SOURCE_FILES = {"active_pairs.csv", "daily_sales.csv", "inventory.csv", "products.csv", "stores.csv"}


def test_fixture_reproducibility_and_missing_feed(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    for run in (first, second):
        subprocess.run(
            [
                sys.executable, str(GENERATOR),
                "--output-dir", str(run / "synthetic"),
                "--labels-path", str(run / "evaluation" / "ground_truth_labels.csv"),
                "--seed", "42", "--scoring-date", "2026-12-06",
            ],
            cwd=tmp_path,
            check=True,
        )

    expected = {Path("synthetic") / name for name in SOURCE_FILES}
    expected.update(Path("evaluation") / name for name in ("ground_truth_labels.csv", "fixture_manifest.json"))
    for run in (first, second):
        assert {p.relative_to(run) for p in run.rglob("*") if p.is_file()} == expected
    for name in sorted(expected):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name

    for name in ("daily_sales.csv", "inventory.csv"):
        with (first / "synthetic" / name).open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 53_880
        for day, expected_count in (("2026-12-04", 120), ("2026-12-05", 0)):
            assert sum(r["store_id"] == "S05" and r["date"] == day for r in rows) == expected_count

    with (first / "evaluation" / "ground_truth_labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = list(csv.DictReader(stream))
    assert len(labels) == 54_000
    calibration = {
        row["observation_date"] for row in labels
        if row["store_id"] == "S01" and row["sku_id"] == "SKU-104" and row["label_phantom"] == "1"
    }
    assert calibration == {"2026-12-03", "2026-12-04", "2026-12-05"}
