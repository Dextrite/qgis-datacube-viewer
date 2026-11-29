"""A calendar button for a time axis: the days that have data, to jump to by click."""

from __future__ import annotations

from datetime import date

from qgis.core import QgsApplication
from qgis.PyQt.QtCore import QDate, Qt, pyqtSignal
from qgis.PyQt.QtGui import QBrush, QFont, QPalette, QTextCharFormat
from qgis.PyQt.QtWidgets import QCalendarWidget, QMenu, QToolButton, QWidget, QWidgetAction

from ..core.dates import nearest_day


class CalendarButton(QToolButton):
    """Opens a calendar of an axis's days. Days with a slice are bold, the others greyed.

    Clicking any day picks it; a day without data gives the nearest one that has some,
    so a click never lands nowhere. :attr:`dayPicked` carries the day to go to.
    """

    dayPicked = pyqtSignal(object)  # datetime.date

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._days: list[date] = []
        icon = QgsApplication.getThemeIcon("/mIconFieldDate.svg")
        if icon.isNull():
            self.setText("Cal")
        else:
            self.setIcon(icon)
        self.setToolTip("Pick a day from a calendar")
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)

        self._calendar = QCalendarWidget()
        self._calendar.setGridVisible(True)
        self._calendar.setVerticalHeaderFormat(
            QCalendarWidget.VerticalHeaderFormat.NoVerticalHeader
        )
        self._calendar.clicked.connect(self._on_clicked)
        menu = QMenu(self)
        action = QWidgetAction(menu)
        action.setDefaultWidget(self._calendar)
        menu.addAction(action)
        self.setMenu(menu)

    def set_days(self, days: list[date], current: date | None = None) -> None:
        """The days that have data, and the one the layer shows now."""
        self._days = sorted(days)
        self.setEnabled(bool(self._days))
        calendar = self._calendar
        calendar.setDateTextFormat(QDate(), QTextCharFormat())  # clear the old ones
        if not self._days:
            return
        calendar.setMinimumDate(QDate(self._days[0].year, 1, 1))
        calendar.setMaximumDate(QDate(self._days[-1].year, 12, 31))
        # Every day is greyed by its weekday (which also takes the red off weekends);
        # the days with data are then set back to the normal text colour.
        palette = calendar.palette()
        none = QTextCharFormat()
        none.setForeground(
            QBrush(palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
        )
        for number in range(1, 8):  # Monday to Sunday
            calendar.setWeekdayTextFormat(Qt.DayOfWeek(number), none)
        has_data = QTextCharFormat()
        has_data.setForeground(QBrush(palette.color(QPalette.ColorRole.Text)))
        has_data.setFontWeight(QFont.Weight.Bold)
        for day in self._days:
            calendar.setDateTextFormat(QDate(day.year, day.month, day.day), has_data)
        self.show_day(current or self._days[0])

    def show_day(self, day: date) -> None:
        """Mark ``day`` as the current one and bring its month into view."""
        self._calendar.setSelectedDate(QDate(day.year, day.month, day.day))

    def _on_clicked(self, qdate: QDate) -> None:
        picked = nearest_day(self._days, date(qdate.year(), qdate.month(), qdate.day()))
        if picked is None:
            return
        self.show_day(picked)
        self.menu().hide()
        self.dayPicked.emit(picked)


__all__ = ["CalendarButton"]
