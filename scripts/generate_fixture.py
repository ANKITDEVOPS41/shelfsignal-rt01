"""Generate ShelfSignal's synthetic daily feeds and separate evaluation truth."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd


STORES = [f"S{n:02}" for n in range(1, 6)]
SKUS = [f"SKU-{n:03}" for n in range(1, 121)]
HISTORY = 90
VERSION = 1
FEEDS = {
    "daily_sales.csv": ["date", "store_id", "sku_id", "units_sold", "promo_flag", "unit_price", "gross_margin"],
    "inventory.csv": ["date", "store_id", "sku_id", "on_hand_qty"],
    "stores.csv": ["store_id", "store_name", "region", "tier", "timezone"],
    "products.csv": ["sku_id", "sku_name", "category", "unit_price"],
    "active_pairs.csv": ["store_id", "sku_id", "active_from", "active_to"],
}
LABEL_COLUMNS = ["observation_date", "store_id", "sku_id", "label_phantom", "scenario"]
PHANTOM = [q for q in range(92) if q % 10 < 2]
DAY_ONE = PHANTOM[:10]
SLOW = list(range(97, 107))


def build_tables(seed: int, scoring_date: date):
    dates = [scoring_date - timedelta(days=days) for days in range(HISTORY, 0, -1)]
    weekdays = [1.0, 1.05, 1.0, 1.0, 1.2, 1.25, 0.5]
    daily_factors = [weekdays[d.weekday()] for d in dates]
    rng = np.random.default_rng(seed)
    shape = (len(STORES), len(SKUS), HISTORY)
    sold = np.ones(shape, dtype=np.int64)
    promo = np.zeros(shape, dtype=np.int8)
    stock = np.full(shape, 6, dtype=np.int64)
    for store in range(1, len(STORES)):
        for q in range(len(SKUS)):
            rate = 2.5 if q % 10 < 2 else 0.8 if q % 10 < 7 else 0.15
            stock[store, q, :] = 6 + q % 5
            for day, factor in enumerate(daily_factors):
                promoted = rng.random() < 0.05
                promo[store, q, day] = promoted
                sold[store, q, day] = rng.poisson(rate * factor * (1.5 if promoted else 1.0))

    scenarios = np.full(shape, "ordinary", dtype=object)
    sold[0, 103, -3:] = 0
    scenarios[0, 103, -3:] = "calibration"
    sold[1, PHANTOM, -3:] = 0
    scenarios[1, PHANTOM, -3:] = "phantom"
    sold[2, DAY_ONE, -1] = 0
    scenarios[2, DAY_ONE, -1] = "day_one_phantom"

    quiet_original = sold[3, :, -1].copy()
    sold[3, :, -1] = rng.binomial(quiet_original, 0.35)
    scenarios[3, :, -1] = "quiet_day"
    # T-32..T-5 is the complete 28-day history before the four forced zeroes.
    sold[2, SLOW, -32:] = 0
    sold[2, SLOW, -26:-4:7] = 1  # Last sale is T-5, bounding the four-day streak.
    promo[2, SLOW, -32:-4] = 0
    scenarios[2, SLOW, -4:] = "slow_mover"
    scenarios[4, :, -1] = "stale_feed"

    keys = pd.MultiIndex.from_product(
        [STORES, SKUS, [d.isoformat() for d in dates]], names=["store_id", "sku_id", "date"]
    ).to_frame(index=False)
    prices = np.array([40 + 3 * q for q in range(len(SKUS))])
    price_by_row = np.tile(np.repeat(prices, HISTORY), len(STORES))
    sales = keys.assign(units_sold=sold.ravel(), promo_flag=promo.ravel(),
                        unit_price=price_by_row, gross_margin=price_by_row * 0.25)
    inventory = keys.assign(on_hand_qty=stock.ravel())
    positive = np.isin(scenarios, ["calibration", "phantom", "day_one_phantom"])
    labels = keys.rename(columns={"date": "observation_date"}).assign(
        label_phantom=positive.ravel().astype(int), scenario=scenarios.ravel()
    )
    present = (scenarios != "stale_feed").ravel()
    stores = pd.DataFrame({
        "store_id": STORES, "store_name": ["Market Square", "Lake Road", "Hill View", "East Gate", "River Park"],
        "region": ["North", "South", "West", "East", "North"],
        "tier": ["A", "A", "B", "B", "B"], "timezone": "Asia/Kolkata",
    })
    products = pd.DataFrame({
        "sku_id": SKUS, "sku_name": [f"Sample Product {q:03}" for q in range(1, 121)],
        "category": [f"C{1 + q // 10:02}" for q in range(len(SKUS))], "unit_price": prices,
    })
    pairs = keys[["store_id", "sku_id"]].drop_duplicates().assign(active_from=dates[0].isoformat(), active_to="")
    feeds = {"daily_sales.csv": sales.loc[present], "inventory.csv": inventory.loc[present],
             "stores.csv": stores, "products.csv": products, "active_pairs.csv": pairs}
    scenarios_spec = {
        "calibration": {"store": "S01", "skus": ["SKU-104"], "dates": [d.isoformat() for d in dates[-3:]],
                        "operation": "Zero sales, positive stock. All other calibration sales equal one."},
        "phantom": {"store": "S02", "skus": [SKUS[q] for q in PHANTOM],
                    "dates": [d.isoformat() for d in dates[-3:]], "operation": "Zero sales, positive stock."},
        "day_one_phantom": {"store": "S03", "skus": [SKUS[q] for q in DAY_ONE],
                            "date": dates[-1].isoformat(), "operation": "Zero sales, positive stock."},
        "quiet_day": {"store": "S04", "date": dates[-1].isoformat(), "retention_probability": 0.35,
                      "original_units": int(quiet_original.sum()), "observed_units": int(sold[3, :, -1].sum())},
        "slow_mover": {"store": "S03", "skus": [SKUS[q] for q in SLOW], "history_units": 4,
                       "history_days": 28, "one_unit_dates": [d.isoformat() for d in dates[-26:-4:7]],
                       "zero_dates": [d.isoformat() for d in dates[-4:]]},
        "stale_feed": {"store": "S05", "date": dates[-1].isoformat(),
                       "operation": "Remove all sales and inventory observations. Evaluation truth is retained."},
    }
    manifest = {
        "generator": "shelfsignal.fixture", "version": VERSION, "seed": seed, "numpy_version": np.__version__,
        "scoring_date": scoring_date.isoformat(), "first_date": dates[0].isoformat(), "last_date": dates[-1].isoformat(),
        "history_days": len(dates), "synthetic_prices_and_margins": True, "scenarios": scenarios_spec,
        "counts": {"sales_before_removal": len(sales), "inventory_before_removal": len(inventory),
                   "sales_removed": int((~present).sum()), "inventory_removed": int((~present).sum()),
                   **{name: len(table) for name, table in feeds.items()}, "labels": len(labels),
                   "by_scenario": dict(Counter(labels["scenario"])), "positive_labels": int(positive.sum())},
    }
    return feeds, labels, manifest


def validate_written(path: Path, columns: list[str], expected_keys: pd.DataFrame) -> None:
    """Check the serialized schema, exact ordered keys (including dates), and row count."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != columns or len(frame) != len(expected_keys):
        raise ValueError(f"{path.name}: invalid columns or row count")
    keys = list(expected_keys.columns)
    if frame.duplicated(keys).any() or not frame[keys].equals(expected_keys.reset_index(drop=True).astype(str)):
        raise ValueError(f"{path.name}: duplicate, missing, or unexpected key")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(moves: list[tuple[Path, Path, Path]]) -> None:
    # Stage and back up on each destination volume for same-filesystem renames.
    with ExitStack() as rollback:
        for staged, dest, backup in moves:
            if dest.exists():
                dest.replace(backup)
                rollback.callback(backup.replace, dest)
            staged.replace(dest)
            rollback.callback(dest.replace, staged)
        rollback.pop_all()


def generate_fixture(output_dir: Path, labels_path: Path, seed: int = 42,
                     scoring_date: date = date(2026, 12, 6), force: bool = False) -> dict:
    if Path(output_dir).is_symlink() or Path(labels_path).is_symlink():
        raise ValueError("Choose direct destinations for fixture output and labels")
    output = Path(output_dir).resolve()
    labels_file = Path(labels_path).resolve()
    manifest_file = labels_file.parent / "fixture_manifest.json"
    if labels_file.suffix.lower() != ".csv" or labels_file.is_relative_to(output) or output.is_relative_to(labels_file):
        raise ValueError("Set --labels-path to a separate evaluation CSV outside --output-dir")
    if output == manifest_file or manifest_file.is_relative_to(output) or output.is_relative_to(manifest_file):
        raise ValueError("Manifest path conflicts with inference output")
    if Path.cwd().is_relative_to(output) or (output.exists() and not output.is_dir()):
        raise ValueError("--output-dir must be a dedicated data directory")
    if manifest_file.is_symlink():
        raise ValueError("Manifest destination must be a regular file")
    output.parent.mkdir(parents=True, exist_ok=True)
    labels_file.parent.mkdir(parents=True, exist_ok=True)
    # A shared output directory or evaluation manifest permits only one writer.
    lock_paths = {output.parent / f".{output.name}.fixture.lock", manifest_file.with_suffix(".lock")}
    with ExitStack() as locks:
        for path in sorted(lock_paths):
            try:
                path.touch(exist_ok=False)
            except FileExistsError as error:
                raise ValueError(f"Another generation owns the lock at {path}") from error
            locks.callback(path.unlink)
        return _write_fixture(output, labels_file, manifest_file, seed, scoring_date, force)


def _write_fixture(output: Path, labels_file: Path, manifest_file: Path, seed: int, scoring_date: date,
                   force: bool) -> dict:
    existing = set(p.name for p in output.iterdir()) if output.exists() else set()
    for p in [labels_file, manifest_file, *(output / n for n in existing.intersection(FEEDS))]:
        if p.is_symlink() or (p.exists() and not p.is_file()):
            raise ValueError(f"Expected a regular file at {p}")
    if not force and (existing or labels_file.exists() or manifest_file.exists()):
        # Authenticate generated artifacts by their recorded contents before replacing them.
        old = json.loads(manifest_file.read_text(encoding="utf-8")) if manifest_file.is_file() else {}
        trusted = (isinstance(old, dict) and old.get("generator") == "shelfsignal.fixture" and existing == set(FEEDS)
                   and old.get("source_sha256") == {n: digest(output / n) for n in FEEDS}
                   and labels_file.is_file() and digest(labels_file) == old.get("labels_sha256"))
        if not trusted:
            raise ValueError("Destination contains unrecognized data; choose new paths or pass --force explicitly")

    feeds, labels, manifest = build_tables(seed, scoring_date)
    expected_sizes = [53880, 53880, 5, 120, 600]
    if [len(feeds[name]) for name in FEEDS] != expected_sizes or len(labels) != 54000:
        raise ValueError("Unexpected fixture size before publication")
    days = [(scoring_date - timedelta(days=i)).isoformat() for i in range(HISTORY, 0, -1)]
    all_keys = pd.MultiIndex.from_product([STORES, SKUS, days], names=["store_id", "sku_id", "date"]).to_frame(index=False)
    feed_keys = all_keys.loc[~((all_keys.store_id == "S05") & (all_keys.date == days[-1]))]
    keys = {"daily_sales.csv": feed_keys, "inventory.csv": feed_keys,
            "stores.csv": pd.DataFrame({"store_id": STORES}), "products.csv": pd.DataFrame({"sku_id": SKUS}),
            "active_pairs.csv": all_keys[["store_id", "sku_id"]].drop_duplicates()}
    with TemporaryDirectory(dir=output.parent) as source_temp, TemporaryDirectory(dir=labels_file.parent) as eval_temp:
        stage, evaluation = Path(source_temp) / "feeds", Path(eval_temp)
        stage.mkdir()
        for name, table in feeds.items():
            table.to_csv(stage / name, columns=FEEDS[name], index=False, encoding="utf-8", lineterminator="\n")
            validate_written(stage / name, FEEDS[name], keys[name])
        truth = evaluation / "truth"
        labels.to_csv(truth, columns=LABEL_COLUMNS, index=False, encoding="utf-8", lineterminator="\n")
        validate_written(truth, LABEL_COLUMNS, all_keys.rename(columns={"date": "observation_date"}))
        manifest["source_sha256"] = {n: digest(stage / n) for n in FEEDS}
        manifest["labels_sha256"] = digest(truth)
        summary = evaluation / "manifest"
        summary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        if existing.difference(FEEDS):
            # Explicit forced overlay in a mixed directory preserves unrelated user files.
            moves = [(stage / n, output / n, Path(source_temp) / n) for n in FEEDS]
        else:
            moves = [(stage, output, Path(source_temp) / "previous")]
        moves.extend([(truth, labels_file, evaluation / "previous-truth"),
                      (summary, manifest_file, evaluation / "previous-manifest")])
        publish(moves)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--labels-path", type=Path, default=Path("data/evaluation/ground_truth_labels.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scoring-date", type=date.fromisoformat, default=date(2026, 12, 6))
    parser.add_argument("--force", action="store_true", help="Replace conflicting fixture artifacts at explicit paths")
    args = parser.parse_args()
    start = perf_counter()
    try:
        manifest = generate_fixture(args.output_dir, args.labels_path, args.seed, args.scoring_date, args.force)
    except (OSError, ValueError, OverflowError) as error:
        print(f"Fixture generation failed: {error}", file=sys.stderr)
        return 1
    print(f"Synthetic fixture: {manifest['first_date']} through {manifest['last_date']} (seed={args.seed})")
    print(json.dumps(manifest["counts"], sort_keys=True))
    print(f"Inference inputs: {args.output_dir.resolve()}\nEvaluation labels: {args.labels_path.resolve()}")
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}; elapsed {perf_counter() - start:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
