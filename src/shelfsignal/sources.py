"""CSV transport for inference. Field and value validation belongs to the adapter."""

import csv
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
import yaml

from shelfsignal.contracts import ConfigError, SchemaError


class Source(Protocol):
    def read_table(self, name: str, before_date: date) -> pd.DataFrame:
        """Read an inference table, with dated records strictly before before_date."""
        ...


@dataclass(frozen=True)
class TableMapping:
    path: Path
    columns: dict[str, str]
    date_format: str
    encoding: str


_DATE_COLUMN = {
    "sales": "date",
    "inventory": "date",
    "active_pairs": "active_from",
    "promotion_calendar": "date",
}


class LocalCSVSource:
    """Preserve raw headers and string fields. The cutoff column is a business date."""

    def __init__(self, schema_map: str | Path):
        mapping_file = Path(schema_map).resolve()
        with mapping_file.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if not isinstance(config, dict) or config.get("schema_version") != 1:
            raise ConfigError("Expected a version 1 schema map")
        sources = config.get("sources")
        optional = config.get("optional") or {}
        if not isinstance(sources, dict) or not isinstance(optional, dict):
            raise ConfigError("Expected mappings for sources and optional")
        self.business_timezone = config.get("business_timezone", "Asia/Kolkata")
        self.boolean_map = config.get("boolean_map", {})
        self.tables: dict[str, TableMapping] = {}
        # Evaluation inputs are outside the set of selectable inference tables.
        labels = optional.get("labels")
        if isinstance(labels, dict):
            labels = labels.get("path")
        truth_path = (mapping_file.parent / labels).resolve() if labels else None
        for name in ("sales", "inventory", "stores", "products", "active_pairs", "promotion_calendar"):
            spec = optional.get(name) if name == "promotion_calendar" else sources.get(name)
            if spec is None:
                continue
            if not isinstance(spec, dict) or not isinstance(spec.get("path"), str) or not spec["path"]:
                raise ConfigError(f"{name} requires a CSV path")
            columns = spec.get("columns")
            if not isinstance(columns, dict) or not all(
                isinstance(key, str) and (value is None or isinstance(value, str))
                for key, value in columns.items()
            ):
                raise ConfigError(f"{name} requires a canonical-to-raw column mapping")
            columns = {key: value for key, value in columns.items() if value is not None}
            path = (mapping_file.parent / spec["path"]).resolve()
            if path == truth_path or path.name.casefold() == "ground_truth_labels.csv":
                raise ConfigError(f"{name} points to an evaluation input")
            self.tables[name] = TableMapping(
                path, columns, spec.get("date_format", "%Y-%m-%d"), spec.get("encoding", "utf-8")
            )

    def _store_timezones(self, before_date: date) -> dict[str, str]:
        """Read the current store master for offset-aware timestamps."""
        if "stores" not in self.tables:
            return {}
        columns = self.tables["stores"].columns
        store_id = columns.get("store_id")
        timezone = columns.get("timezone")
        if not timezone:
            return {}
        stores = self.read_table("stores", before_date)
        if timezone not in stores:
            return {}
        if store_id not in stores:
            raise SchemaError("stores: missing mapped store_id for timestamp conversion")
        if stores[store_id].str.strip().duplicated().any():
            raise SchemaError("stores: duplicate store_id for timestamp conversion")
        return dict(zip(stores[store_id].str.strip(), stores[timezone].str.strip()))

    def read_table(self, name: str, before_date: date) -> pd.DataFrame:
        if type(before_date) is not date:
            raise TypeError("before_date must be a business date")
        if name not in self.tables:
            raise ConfigError(f"No inference table configured for {name!r}")
        table = self.tables[name]
        date_key = _DATE_COLUMN.get(name)
        date_header = table.columns.get(date_key) if date_key else None
        if date_key and not date_header:
            raise ConfigError(f"{name}: missing column mapping for {date_key}")
        if date_key and "%Z" in table.date_format:
            raise ConfigError(f"{name}: ambiguous timezone abbreviation; use a numeric offset (%z)")
        zones = self._store_timezones(before_date) if date_key and "%z" in table.date_format else {}

        @lru_cache(maxsize=4096)
        def business_date(raw: str, timezone: str) -> date:
            parsed = datetime.strptime(raw, table.date_format)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(ZoneInfo(timezone))
            return parsed.date()

        with table.path.open(encoding=table.encoding, newline="") as stream:
            reader = csv.reader(stream, strict=True)
            headers = next(reader, [])
            if not headers or len(headers) != len(set(headers)):
                raise SchemaError(f"{name}: empty or duplicate CSV headers")
            if date_header and date_header not in headers:
                raise SchemaError(f"{name}: missing mapped date header {date_header!r}")
            date_index = headers.index(date_header) if date_header else None
            store_header = table.columns.get("store_id")
            store_index = headers.index(store_header) if zones and store_header in headers else None
            rows = []
            for values in reader:
                if not values:
                    continue
                if date_index is not None:
                    if date_index >= len(values):
                        raise SchemaError(f"{name} line {reader.line_num}: missing date {date_header!r}")
                    raw = values[date_index]
                    timezone = None
                    if store_index is not None and store_index < len(values):
                        timezone = zones.get(values[store_index].strip())
                    try:
                        day = business_date(raw, timezone or self.business_timezone)
                    except (ValueError, ZoneInfoNotFoundError) as exc:
                        raise SchemaError(f"{name} line {reader.line_num}: invalid date {raw!r} ({exc})") from exc
                    if day >= before_date:
                        continue
                    values[date_index] = day
                if len(values) != len(headers):
                    raise SchemaError(f"{name} line {reader.line_num}: unexpected number of fields")
                rows.append(values)
        return pd.DataFrame.from_records(rows, columns=headers)


class S3CSVSource:
    def read_table(self, name: str, before_date: date) -> pd.DataFrame:
        raise NotImplementedError("S3 source requires the AWS extra and a configured adapter")
