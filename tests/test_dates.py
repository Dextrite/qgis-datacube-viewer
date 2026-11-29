"""The days of a time axis, as the calendar in the slider panel uses them."""

from __future__ import annotations

from datetime import date

from datacube_viewer.core import AxisInfo
from datacube_viewer.core.dates import nearest_day, steps_by_day

AXIS = AxisInfo(
    "time",
    5,
    labels=(
        "2025-03-01",
        "2025-03-01 12:00:00",
        "2025-03-04",
        "2025-03-10 00:00:00",
        "not a date",
    ),
)


def test_steps_are_grouped_by_day_and_non_dates_dropped() -> None:
    assert steps_by_day(AXIS) == {
        date(2025, 3, 1): [0, 1],
        date(2025, 3, 4): [2],
        date(2025, 3, 10): [3],
    }


def test_a_subset_limits_the_days() -> None:
    assert steps_by_day(AXIS, (2, 3)) == {date(2025, 3, 4): [2], date(2025, 3, 10): [3]}


def test_an_axis_of_numbers_is_no_calendar() -> None:
    assert steps_by_day(AxisInfo("depth", 3, labels=("0", "10", "20"))) == {}


def test_the_nearest_day_wins_and_the_earlier_one_on_a_tie() -> None:
    days = [date(2025, 3, 1), date(2025, 3, 5), date(2025, 3, 9)]
    assert nearest_day(days, date(2025, 3, 4)) == date(2025, 3, 5)
    assert nearest_day(days, date(2025, 3, 3)) == date(2025, 3, 1)
    assert nearest_day([], date(2025, 3, 3)) is None
