"""Load and validate the model configuration before processing source data."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import TypeVar

import yaml

from shelfsignal.contracts import ConfigError


DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"


def _number(key: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ConfigError(f"{key} must be a finite number")


def _fraction(key: str, value: float) -> None:
    _number(key, value)
    if not 0 <= value <= 1:
        raise ConfigError(f"{key} must be between 0 and 1")


def _clip(key: str, value: object) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ConfigError(f"{key} must contain two limits")
    low, high = value
    _number(key, low)
    _number(key, high)
    if not 0 <= low <= high:
        raise ConfigError(f"{key} limits must be nonnegative and ordered")
    return float(low), float(high)


@dataclass(frozen=True, slots=True)
class ScoringSettings:
    max_checks: int
    history_window_days: int
    min_good_history_days: int
    eb_strength_days: float
    weekday_prior_days: float
    promo_prior_days: float
    min_promo_history_days: int
    gap_clip: tuple[float, float]
    expected_rate_clip: tuple[float, float]
    peer_prior_count: float
    category_peer_weight: float
    min_sibling_peers: int
    peer_clip: tuple[float, float]

    def __post_init__(self) -> None:
        for key in ("max_checks", "history_window_days", "min_good_history_days",
                    "min_promo_history_days", "min_sibling_peers"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ConfigError(f"{key} must be a positive integer")
        if self.max_checks > 20:
            raise ConfigError("max_checks must be <= 20")
        if self.min_good_history_days > self.history_window_days:
            raise ConfigError("min_good_history_days exceeds history_window_days")
        for key in ("eb_strength_days", "weekday_prior_days", "promo_prior_days", "peer_prior_count"):
            value = getattr(self, key)
            _number(key, value)
            if value <= 0:
                raise ConfigError(f"{key} must be positive")
        _fraction("category_peer_weight", self.category_peer_weight)
        for key in ("gap_clip", "expected_rate_clip", "peer_clip"):
            object.__setattr__(self, key, _clip(key, getattr(self, key)))
        if not 0.35 <= self.peer_clip[0] <= 1 <= self.peer_clip[1] <= 1.75:
            raise ConfigError("peer_clip must include 1 and lie within [0.35, 1.75]")


@dataclass(frozen=True, slots=True)
class QualitySettings:
    min_current_coverage: float
    allow_derived_universe: bool

    def __post_init__(self) -> None:
        _fraction("min_current_coverage", self.min_current_coverage)
        if not isinstance(self.allow_derived_universe, bool):
            raise ConfigError("allow_derived_universe must be a boolean")


@dataclass(frozen=True, slots=True)
class MetricsSettings:
    quiet_day_multiplier_lt: float

    def __post_init__(self) -> None:
        _fraction("quiet_day_multiplier_lt", self.quiet_day_multiplier_lt)


@dataclass(frozen=True, slots=True)
class Settings:
    scoring: ScoringSettings
    quality: QualitySettings
    metrics: MetricsSettings


_Section = TypeVar("_Section", ScoringSettings, QualitySettings, MetricsSettings)


def _load_section(name: str, section: object, cls: type[_Section]) -> _Section:
    if not isinstance(section, dict):
        raise ConfigError(f"{name} must be a mapping")
    expected = {field.name for field in fields(cls)}
    missing = expected.difference(section)
    unknown = set(section).difference(expected)
    if missing or unknown:
        raise ConfigError(f"{name} keys: missing={sorted(missing)}, unknown={sorted(map(str, unknown))}")
    return cls(**section)


def load_settings(path: str | Path = DEFAULT_SETTINGS_PATH) -> Settings:
    """Load a complete settings file; the editable checkout supplies the default."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read settings from {path}: {exc}") from exc
    if not isinstance(data, dict) or set(data) != {"scoring", "quality", "metrics"}:
        raise ConfigError(f"{path} must contain scoring, quality and metrics sections")
    return Settings(
        scoring=_load_section("scoring", data["scoring"], ScoringSettings),
        quality=_load_section("quality", data["quality"], QualitySettings),
        metrics=_load_section("metrics", data["metrics"], MetricsSettings),
    )
