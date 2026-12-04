"""Mise en forme des nombres, durées et dates (à la française)."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any

NBSP = " "  # espace fine insécable (séparateur de milliers)


def _ok(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def num(x: Any, dec: int = 0, sign: bool = False, default: str = "—") -> str:
    """1234.5 -> '1 234,5'."""
    if not _ok(x):
        return default
    s = f"{x:+,.{dec}f}" if sign else f"{x:,.{dec}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", NBSP)


def pct(x: Any, dec: int = 1, sign: bool = False, default: str = "—") -> str:
    """12.34 -> '12,3 %' (x déjà en pourcents)."""
    if not _ok(x):
        return default
    return f"{num(x, dec, sign)}{NBSP}%"


def steps(x: Any, default: str = "—") -> str:
    return num(x, 0, default=default)


def duration(seconds: Any, default: str = "—") -> str:
    """3725 -> '1 h 02 min' ; 250 -> '4 min 10 s' ; 42 -> '42 s'."""
    if not _ok(seconds) or seconds < 0:
        return default
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h} h {m:02d} min"
    if m:
        return f"{m} min {sec:02d} s" if m < 10 else f"{m} min"
    return f"{sec} s"


def short_dt(d: datetime | None, default: str = "—") -> str:
    """Date courte : '04/12 16:35'."""
    if d is None:
        return default
    try:
        return d.astimezone().strftime("%d/%m %H:%M")
    except (ValueError, OSError):
        return d.strftime("%d/%m %H:%M")


def day(d: Any, default: str = "—") -> str:
    """'2024-03-01T05:00:00' ou datetime -> '01/03/2024'."""
    try:
        if isinstance(d, str):
            d = datetime.fromisoformat(d)
        return d.strftime("%d/%m/%Y")
    except (TypeError, ValueError, AttributeError):
        return default


def dataset_label(name: str) -> str:
    """'binance-BTCUSD-1h' -> 'BTCUSD'."""
    parts = str(name).split("-")
    if len(parts) >= 3:
        return "-".join(parts[1:-1])
    return str(name)
