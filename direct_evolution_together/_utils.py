"""Tiny shared lucidrains-style helpers used across direct_evolution_together."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import math
from typing import Any, TypeVar

T = TypeVar("T")

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


def exists(val: Any) -> bool:
    return val is not None


def default(val: T | None, d: T | Callable[[], T]) -> T:
    if exists(val):
        return val
    return d() if callable(d) else d


def clamp(val: Any, lo: Any, hi: Any) -> Any:
    return max(lo, min(hi, val))


def parse_bool(val: Any, fallback: bool = False) -> bool:
    if not exists(val):
        return fallback
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return bool(val)
    text = str(val).strip().lower()
    if text in _TRUTHY:
        return True
    if text in _FALSY:
        return False
    return fallback


def safe_finite_float(val: Any, fallback: float | None = None) -> float | None:
    if not exists(val):
        return fallback
    try:
        out = float(val)
    except (TypeError, ValueError):
        return fallback
    return out if math.isfinite(out) else fallback


def safe_clamped_int(val: Any, fallback: int, lo: int, hi: int) -> int:
    try:
        return int(clamp(int(round(float(val))), lo, hi))
    except (TypeError, ValueError):
        return int(clamp(fallback, lo, hi))


def safe_clamped_float(val: Any, fallback: float, lo: float, hi: float) -> float:
    parsed = safe_finite_float(val)
    return float(clamp(default(parsed, fallback), lo, hi))


def signed(val: float, fmt: str = ".1f") -> str:
    clean = 0.0 if abs(float(val)) < 1e-9 else float(val)
    return f"{'+' if clean >= 0 else ''}{format(clean, fmt)}"


def compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def rename_legacy_keys(obj: dict[str, Any], mapping: tuple[tuple[str, str], ...]) -> bool:
    changed = False
    for old_key, new_key in mapping:
        if old_key in obj:
            val = obj.pop(old_key)
            if new_key not in obj:
                obj[new_key] = val
            changed = True
    return changed
