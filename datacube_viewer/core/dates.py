"""The days of a time axis, for a calendar to show and to jump by."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

from .model import AxisInfo


def day_of(label: str) -> date | None:
    """The calendar day an axis label names, or None if it is not a date."""
    try:
        return datetime.fromisoformat(label.strip()).date()
    except ValueError:
        return None


def steps_by_day(axis: AxisInfo, steps: Sequence[int] | None = None) -> dict[date, list[int]]:
    """Which steps fall on each day, in axis order. ``steps`` limits it to a subset.

    Several steps on one day is what a sub-daily axis looks like. Labels that are not
    dates are left out, so an axis that is no calendar gives an empty mapping.
    """
    days: dict[date, list[int]] = {}
    for index in range(axis.size) if steps is None else steps:
        day = day_of(axis.label_at(index))
        if day is not None:
            days.setdefault(day, []).append(index)
    return days


def nearest_day(days: Sequence[date], wanted: date) -> date | None:
    """The day of ``days`` closest to ``wanted``; the earlier one on a tie."""
    return min(days, key=lambda day: (abs((day - wanted).days), day), default=None)
