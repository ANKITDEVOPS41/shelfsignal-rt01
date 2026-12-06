"""Canonical ShelfSignal records. Business dates have no time-of-day component."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date, datetime, timedelta
from enum import StrEnum
from math import isfinite
from numbers import Integral, Real
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


class SchemaError(ValueError):
    """A source cannot be interpreted using its declared schema."""


class ConfigError(ValueError):
    """Configuration is missing, malformed, or outside supported bounds."""


class FeedStatus(StrEnum):
    FRESH = "FRESH"
    INCOMPLETE = "INCOMPLETE"
    STALE = "STALE"
    INVALID = "INVALID"


class HistoryQuality(StrEnum):
    GOOD = "GOOD"
    WEAK = "WEAK"


class Verdict(StrEnum):
    STOCK_FOUND = "STOCK_FOUND"
    STOCK_MISSING = "STOCK_MISSING"
    UNVERIFIED = "UNVERIFIED"


def _ids(record: object, *fields: str) -> None:
    for field in fields:
        value = getattr(record, field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a nonempty string")
        object.__setattr__(record, field, value.strip())


def _business_date(field: str, value: Date) -> None:
    if not isinstance(value, Date) or isinstance(value, datetime):
        raise ValueError(f"{field} must be a business date")


def _integer(field: str, value: int, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")


def _amount(field: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative number")


def _promotion(flag: bool, known: bool) -> None:
    if not isinstance(flag, bool) or not isinstance(known, bool) or (flag and not known):
        raise ValueError("promo_flag and promo_known must be booleans; a flagged promotion must be known")


@dataclass(frozen=True, slots=True)
class DailySalesRecord:
    date: Date
    store_id: str
    sku_id: str
    units_sold: int
    promo_flag: bool
    promo_known: bool
    unit_price: float | None = None
    gross_margin: float | None = None

    def __post_init__(self) -> None:
        _business_date("date", self.date)
        _ids(self, "store_id", "sku_id")
        _integer("units_sold", self.units_sold, 0)
        _promotion(self.promo_flag, self.promo_known)
        if self.unit_price is not None:
            _amount("unit_price", self.unit_price)
        if self.gross_margin is not None:
            _amount("gross_margin", self.gross_margin)


@dataclass(frozen=True, slots=True)
class InventorySnapshot:
    date: Date
    store_id: str
    sku_id: str
    on_hand_qty: float

    def __post_init__(self) -> None:
        _business_date("date", self.date)
        _ids(self, "store_id", "sku_id")
        _amount("on_hand_qty", self.on_hand_qty)


@dataclass(frozen=True, slots=True)
class StoreMaster:
    store_id: str
    store_name: str
    region: str | None
    tier: str | None
    timezone: str

    def __post_init__(self) -> None:
        _ids(self, "store_id")
        try:
            ZoneInfo(self.timezone)
        except (TypeError, ValueError, ZoneInfoNotFoundError) as exc:
            raise ValueError(f"unknown IANA timezone {self.timezone!r}") from exc


@dataclass(frozen=True, slots=True)
class ProductMaster:
    sku_id: str
    sku_name: str
    category: str | None
    unit_price: float | None = None

    def __post_init__(self) -> None:
        _ids(self, "sku_id")
        if self.unit_price is not None:
            _amount("unit_price", self.unit_price)


@dataclass(frozen=True, slots=True)
class ActivePair:
    store_id: str
    sku_id: str
    active_from: Date
    active_to: Date | None = None

    def __post_init__(self) -> None:
        _ids(self, "store_id", "sku_id")
        _business_date("active_from", self.active_from)
        if self.active_to is not None:
            _business_date("active_to", self.active_to)
            if self.active_to < self.active_from:
                raise ValueError("active_to must be on or after active_from")


@dataclass(frozen=True, slots=True)
class AlertRecord:
    run_id: str
    scoring_date: Date
    as_of_date: Date
    store_id: str
    sku_id: str
    rank: int
    anomaly_score: float
    zero_prob: float
    streak_days: int
    streak_start: Date
    recorded_on_hand: float
    expected_daily: float
    peer_multiplier: float
    potential_units_at_risk: float | None
    history_quality: HistoryQuality
    feed_status: FeedStatus
    promo_flag: bool
    promo_known: bool
    reason_text: str
    recommended_action: str
    payload_json: str

    def __post_init__(self) -> None:
        _ids(self, "run_id", "store_id", "sku_id")
        for field in ("scoring_date", "as_of_date", "streak_start"):
            _business_date(field, getattr(self, field))
        if not self.streak_start <= self.as_of_date < self.scoring_date:
            raise ValueError("expected streak_start <= as_of_date < scoring_date")
        _integer("rank", self.rank, 1)
        _integer("streak_days", self.streak_days, 1)
        if self.rank > 20:
            raise ValueError("rank must be <= 20")
        for field in ("anomaly_score", "zero_prob", "recorded_on_hand", "expected_daily", "peer_multiplier"):
            _amount(field, getattr(self, field))
        if self.zero_prob > 1 or self.recorded_on_hand == 0:
            raise ValueError("zero_prob must be <= 1 and recorded_on_hand must be positive")
        if not 0.35 <= self.peer_multiplier <= 1.75:
            raise ValueError("peer_multiplier must be between 0.35 and 1.75")
        object.__setattr__(self, "history_quality", HistoryQuality(self.history_quality))
        object.__setattr__(self, "feed_status", FeedStatus(self.feed_status))
        _promotion(self.promo_flag, self.promo_known)
        if self.potential_units_at_risk is not None:
            _amount("potential_units_at_risk", self.potential_units_at_risk)
            if self.history_quality == HistoryQuality.WEAK:
                raise ValueError("weak history requires potential_units_at_risk to be absent")


@dataclass(frozen=True, slots=True)
class InspectionOutcome:
    outcome_id: str
    run_id: str
    store_id: str
    sku_id: str
    verdict: Verdict
    notes: str
    checked_by: str
    checked_at: str

    def __post_init__(self) -> None:
        _ids(self, "outcome_id", "run_id", "store_id", "sku_id")
        object.__setattr__(self, "verdict", Verdict(self.verdict))
        if len(self.notes) > 1000 or len(self.checked_by) > 100:
            raise ValueError("notes and checked_by are limited to 1000 and 100 characters respectively")
        if datetime.fromisoformat(self.checked_at).utcoffset() != timedelta(0):
            raise ValueError("checked_at must be an ISO-8601 UTC timestamp")
