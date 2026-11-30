"""A line plot of pixel profiles, drawn with QPainter.

Self-drawn rather than borrowed. QGIS 3.40 to 3.44 has ``Qgs2DPlot`` and
``QgsPlotCanvas``, but only as the abstract base of the elevation profile: no
line series, no date axis, no hover readout. Matplotlib or QtCharts would be a
dependency that not every QGIS build ships. A line plot with a shared x axis is
little enough to draw directly, and drawn here it follows the QGIS theme.

Interaction: hover shows a crosshair and every series' value at that step, the
wheel zooms the x axis around the cursor, dragging pans it, and a double click
goes back to the full range. The y axis always fits what is in view.
"""

from __future__ import annotations

import html
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF
from qgis.PyQt.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..core.profile import ScaleKind, format_number, nice_ticks, time_ticks
from .qtcompat import event_global_pos, event_pos


@dataclass(frozen=True)
class Palette:
    """Series colours handed out in order, as (light theme, dark theme) pairs."""

    key: str
    label: str
    #: ``categorical``: neighbours are told apart. ``sequential``: a ramp, so
    #: neighbouring lines are alike and the marker shape is what separates them.
    kind: str
    colours: tuple[tuple[str, str], ...]


def _same(*colours: str) -> tuple[tuple[str, str], ...]:
    return tuple((c, c) for c in colours)


def _ramp(*colours: str) -> tuple[tuple[str, str], ...]:
    """A ramp from dark to light, as lines on a white and on a dark background.

    Each theme drops the end that would vanish into its background: the palest
    colour on white, the darkest on a dark theme.
    """
    return tuple(zip(colours[:-1], colours[1:], strict=True))


_PALETTE_LIST = (
    # Checked for colour-vision-deficiency separation between neighbours in both modes.
    Palette(
        "default",
        "Default",
        "categorical",
        (
            ("#257de0", "#338ced"),  # blue
            ("#f47230", "#e76624"),  # orange
            ("#00b894", "#00a888"),  # aqua
            ("#f2a600", "#d28e05"),  # yellow
            ("#ee7fac", "#e24d8b"),  # magenta
            ("#008a17", "#0aac23"),  # green
            ("#6a4ce2", "#9887ef"),  # violet
            ("#ec4647", "#eb6263"),  # red
        ),
    ),
    Palette(
        "okabe-ito",
        "Colour-blind safe (Okabe–Ito)",
        "categorical",
        (
            ("#0072b2", "#0072b2"),
            ("#e69f00", "#e69f00"),
            ("#009e73", "#009e73"),
            ("#cc79a7", "#cc79a7"),
            ("#56b4e9", "#56b4e9"),
            ("#d55e00", "#d55e00"),
            ("#f0e442", "#f0e442"),
            ("#000000", "#f0f0f0"),
        ),
    ),
    Palette(
        "tableau",
        "Tableau 10",
        "categorical",
        _same(
            "#4e79a7",
            "#f28e2b",
            "#e15759",
            "#76b7b2",
            "#59a14f",
            "#edc948",
            "#b07aa1",
            "#ff9da7",
            "#9c755f",
            "#bab0ac",
        ),
    ),
    Palette(
        "viridis",
        "Viridis",
        "sequential",
        _ramp(
            "#440154",
            "#482878",
            "#3e4989",
            "#31688e",
            "#26828e",
            "#1f9e89",
            "#35b779",
            "#6ece58",
            "#b5de2b",
            "#fde725",
        ),
    ),
    Palette(
        "plasma",
        "Plasma",
        "sequential",
        _ramp(
            "#0d0887",
            "#46039f",
            "#7201a8",
            "#9c179e",
            "#bd3786",
            "#d8576b",
            "#ed7953",
            "#fb9f3a",
            "#fdca26",
            "#f0f921",
        ),
    ),
)
PALETTES: dict[str, Palette] = {p.key: p for p in _PALETTE_LIST}
DEFAULT_PALETTE = "default"

_active = PALETTES[DEFAULT_PALETTE]


def use_palette(key: str) -> str:
    """Colour new and existing series from palette ``key``; returns the key in use.

    An unknown key (a setting from another version) falls back to the default.
    """
    global _active
    _active = PALETTES.get(key, PALETTES[DEFAULT_PALETTE])
    return _active.key


def active_palette() -> Palette:
    return _active


#: Marker shapes, a second cue beside colour.
MARKERS = ("circle", "square", "triangle", "diamond")

_GRID = ("#e7e7e7", "#303030")
_AXIS = ("#c2c2c2", "#474747")
#: Markers are drawn only while neighbouring points are at least this far apart.
_MARKER_SPACING = 10.0
_MARKER_SIZE = 8.0
#: How far (px) from the cursor a series' point may be to appear in the readout.
_HOVER_REACH = 24.0
#: How close (px) the cursor must be to a line to single it out.
_LINE_REACH = 8.0
#: How much larger the emphasised series' line and markers are drawn, and how much
#: the others fade.
_EMPHASIS_WIDTH = 4.0
_EMPHASIS_MARKER = 3.0
_FADED_ALPHA = 110


def is_dark(widget: QWidget) -> bool:
    return widget.palette().color(widget.backgroundRole()).lightness() < 128


def series_colour(slot: int, dark: bool) -> QColor:
    """The colour of ``slot`` in the palette in use, repeating past its end."""
    light, dark_hex = _active.colours[slot % len(_active.colours)]
    return QColor(dark_hex if dark else light)


def series_marker(slot: int) -> str:
    """The marker shape of ``slot``. Shifts by one each time the colours repeat, so
    a repeated colour comes with another shape."""
    lap = slot // len(_active.colours)
    return MARKERS[(slot + lap) % len(MARKERS)]


@dataclass
class PlotSeries:
    """One line: values at x positions, with a label for each step."""

    key: int
    label: str
    slot: int
    positions: np.ndarray = field(repr=False)
    values: np.ndarray = field(repr=False)
    step_labels: tuple[str, ...] = ()
    visible: bool = True
    #: Follows the layer's slider: drawn dashed.
    live: bool = False

    @property
    def marker(self) -> str:
        return series_marker(self.slot)


def draw_marker(painter: QPainter, shape: str, centre: QPointF, size: float) -> None:
    half = size / 2.0
    x, y = centre.x(), centre.y()
    if shape == "square":
        painter.drawRect(QRectF(x - half * 0.85, y - half * 0.85, size * 0.85, size * 0.85))
    elif shape == "triangle":
        painter.drawPolygon(
            QPolygonF(
                [QPointF(x, y - half), QPointF(x + half, y + half), QPointF(x - half, y + half)]
            )
        )
    elif shape == "diamond":
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(x, y - half),
                    QPointF(x + half, y),
                    QPointF(x, y + half),
                    QPointF(x - half, y),
                ]
            )
        )
    else:
        painter.drawEllipse(centre, half, half)


class ProfilePlot(QWidget):
    """Draws :class:`PlotSeries` over one shared x axis."""

    #: The key of the series the cursor is on, or None when it left the lines.
    hovered = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._series: list[PlotSeries] = []
        self._kind: ScaleKind = "number"
        self._x_title = ""
        self._y_title = ""
        self._empty_text = ""
        #: Shown x range; None follows the data.
        self._view: tuple[float, float] | None = None
        self._hover: float | None = None
        self._drag: tuple[float, tuple[float, float]] | None = None
        #: Plot area and x range of the last paint, for mapping the mouse.
        self._last_geometry: tuple[QRectF, float, float] | None = None
        self._last_y: tuple[float, float] | None = None
        #: Keys of the series drawn larger, the rest faded.
        self._emphasis: frozenset[int] = frozenset()

    # ------------------------------------------------------------------ data
    def set_series(
        self,
        series: Sequence[PlotSeries],
        kind: ScaleKind,
        x_title: str = "",
        y_title: str = "",
        keep_view: bool = False,
    ) -> None:
        """Replace what is drawn. ``keep_view`` keeps a zoom on the same axis."""
        if not keep_view or kind != self._kind:
            self._view = None
        self._series = list(series)
        self._kind = kind
        self._x_title = x_title
        self._y_title = y_title
        self._hover = None
        self.update()

    def set_empty_text(self, text: str) -> None:
        self._empty_text = text
        self.update()

    def series(self) -> list[PlotSeries]:
        return list(self._series)

    def _shown(self) -> list[PlotSeries]:
        return [s for s in self._series if s.visible and len(s.positions)]

    def data_range(self) -> tuple[float, float] | None:
        shown = self._shown()
        if not shown:
            return None
        lo = min(float(np.min(s.positions)) for s in shown)
        hi = max(float(np.max(s.positions)) for s in shown)
        if self._kind == "category":
            return lo - 0.5, hi + 0.5
        if hi == lo:
            pad = 86400.0 if self._kind == "time" else (abs(lo) * 0.05 or 0.5)
            return lo - pad, hi + pad
        pad = (hi - lo) * 0.02
        return lo - pad, hi + pad

    def x_range(self) -> tuple[float, float] | None:
        return self._view or self.data_range()

    def reset_view(self) -> None:
        self._view = None
        self.update()

    def _y_range(self, xlo: float, xhi: float) -> tuple[float, float] | None:
        lo, hi = math.inf, -math.inf
        for s in self._shown():
            inside = (s.positions >= xlo) & (s.positions <= xhi) & np.isfinite(s.values)
            if inside.any():
                lo = min(lo, float(np.min(s.values[inside])))
                hi = max(hi, float(np.max(s.values[inside])))
        if not math.isfinite(lo):
            return None
        if hi == lo:
            pad = abs(lo) * 0.05 or 0.5
            return lo - pad, hi + pad
        pad = (hi - lo) * 0.06
        return lo - pad, hi + pad

    # -------------------------------------------------------------- geometry
    def sizeHint(self) -> QSize:
        return QSize(420, 260)

    def _plot_rect(self, y_ticks: Sequence[str]) -> QRectF:
        metrics = self.fontMetrics()
        line = metrics.height()
        widest = max((metrics.horizontalAdvance(t) for t in y_ticks), default=20)
        left = widest + 10 + (line + 4 if self._y_title else 0)
        bottom = line + 8 + (line + 4 if self._x_title else 0)
        return QRectF(
            left,
            line * 0.6,
            max(self.width() - left - 14, 10),
            max(self.height() - bottom - line * 0.6, 10),
        )

    @staticmethod
    def _to_px(value: float, lo: float, hi: float, start: float, length: float) -> float:
        return start + (value - lo) / (hi - lo) * length

    def _x_ticks(self, lo: float, hi: float, width: float) -> list[tuple[float, str]]:
        metrics = self.fontMetrics()
        if self._kind == "time":
            target = max(2, int(width / (metrics.horizontalAdvance("2000-00-00") + 24)))
            return time_ticks(lo, hi, target)
        if self._kind == "number":
            values = nice_ticks(lo, hi, max(2, int(width / 80)))
            step = values[1] - values[0] if len(values) > 1 else None
            return [(v, format_number(v, step)) for v in values]
        labels = self._category_labels()
        first, last = max(0, math.ceil(lo)), min(len(labels) - 1, math.floor(hi))
        if last < first:
            return []
        widest = max(metrics.horizontalAdvance(labels[i]) for i in range(first, last + 1))
        per_px = width / max(hi - lo, 1e-9)
        stride = max(1, math.ceil((widest + 12) / per_px))
        return [(float(i), labels[i]) for i in range(first, last + 1) if (i - first) % stride == 0]

    def _category_labels(self) -> tuple[str, ...]:
        shown = self._shown()
        return max((s.step_labels for s in shown), key=len, default=())

    # -------------------------------------------------------------- painting
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.render_plot(painter)
        painter.end()

    def render_plot(self, painter: QPainter) -> None:
        dark = is_dark(self)
        text = self.palette().color(self.foregroundRole())
        secondary = QColor(text)
        secondary.setAlpha(170)
        painter.fillRect(self.rect(), self.palette().color(self.backgroundRole()))

        xr = self.x_range()
        yr = self._y_range(*xr) if xr else None
        if xr is None or yr is None:
            painter.setPen(secondary)
            painter.drawText(
                QRectF(self.rect()).adjusted(16, 16, -16, -16),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._empty_text if not self._series else "No data in view.",
            )
            return
        xlo, xhi = xr
        y_values = nice_ticks(*yr, max(2, int(self.height() / 60)))
        y_step = y_values[1] - y_values[0] if len(y_values) > 1 else None
        y_labels = [format_number(v, y_step) for v in y_values]
        rect = self._plot_rect(y_labels)
        ylo, yhi = yr
        metrics = self.fontMetrics()

        def px(x: float) -> float:
            return self._to_px(x, xlo, xhi, rect.left(), rect.width())

        def py(y: float) -> float:
            return self._to_px(y, ylo, yhi, rect.bottom(), -rect.height())

        # Grid and tick labels, recessive.
        grid = QPen(QColor(_GRID[dark]), 1)
        for value, label in zip(y_values, y_labels):
            y = py(value)
            painter.setPen(grid)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
            painter.setPen(secondary)
            painter.drawText(
                QRectF(0, y - metrics.height(), rect.left() - 6, 2 * metrics.height()),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        for value, label in self._x_ticks(xlo, xhi, rect.width()):
            x = px(value)
            painter.setPen(grid)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            painter.setPen(secondary)
            half = metrics.horizontalAdvance(label) / 2 + 2
            painter.drawText(
                QRectF(x - half, rect.bottom() + 4, 2 * half, metrics.height()),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                label,
            )
        painter.setPen(QPen(QColor(_AXIS[dark]), 1))
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        painter.drawLine(rect.bottomLeft(), rect.topLeft())

        painter.setPen(secondary)
        if self._x_title:
            painter.drawText(
                QRectF(
                    rect.left(),
                    self.height() - metrics.height() - 2,
                    rect.width(),
                    metrics.height(),
                ),
                Qt.AlignmentFlag.AlignHCenter,
                self._x_title,
            )
        if self._y_title:
            painter.save()
            painter.translate(metrics.height() * 0.2, rect.center().y())
            painter.rotate(-90)
            painter.drawText(
                QRectF(-rect.height() / 2, 0, rect.height(), metrics.height()),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                self._y_title,
            )
            painter.restore()

        # Lines, clipped to the plot area, broken where a value is nodata.
        painter.save()
        painter.setClipRect(rect.adjusted(-_MARKER_SIZE, -_MARKER_SIZE, _MARKER_SIZE, 0))
        surface = self.palette().color(self.backgroundRole())
        # The emphasised series last, on top of the others.
        shown = sorted(self._shown(), key=lambda s: s.key in self._emphasis)
        for s in shown:
            lifted = s.key in self._emphasis
            faded = bool(self._emphasis) and not lifted
            colour = series_colour(s.slot, dark)
            if faded:
                colour.setAlpha(_FADED_ALPHA)
            marker_size = _MARKER_SIZE + (_EMPHASIS_MARKER if lifted else 0.0)
            xs = np.array([px(float(v)) for v in s.positions])
            path = QPainterPath()
            pen_down = False
            singles = []
            finite = np.isfinite(s.values)
            for i, (x, ok) in enumerate(zip(xs, finite)):
                if not ok:
                    pen_down = False
                    continue
                point = QPointF(x, py(float(s.values[i])))
                if pen_down:
                    path.lineTo(point)
                else:
                    path.moveTo(point)
                    pen_down = True
                    if not (i + 1 < len(finite) and finite[i + 1]):
                        singles.append(point)
            painter.setPen(
                QPen(
                    colour,
                    _EMPHASIS_WIDTH if lifted else 2,
                    Qt.PenStyle.DashLine if s.live else Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            visible = (s.positions >= xlo) & (s.positions <= xhi) & finite
            spacing = np.min(np.diff(xs[visible])) if visible.sum() > 1 else math.inf
            painter.setPen(QPen(surface, 1.5))
            painter.setBrush(colour)
            if spacing >= _MARKER_SPACING:
                for i in np.flatnonzero(visible):
                    draw_marker(
                        painter, s.marker, QPointF(xs[i], py(float(s.values[i]))), marker_size
                    )
            else:
                for point in singles:  # an isolated value would otherwise not show
                    draw_marker(painter, s.marker, point, marker_size)
        painter.restore()

        # Hover: a crosshair and each series' point under it.
        if self._hover is not None and xlo <= self._hover <= xhi:
            x = px(self._hover)
            painter.setPen(QPen(QColor(_AXIS[dark]), 1, Qt.PenStyle.DashLine))
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
            for s, index in self._hits(self._hover, px):
                value = float(s.values[index])
                painter.setPen(QPen(surface, 2))
                painter.setBrush(series_colour(s.slot, dark))
                draw_marker(
                    painter,
                    s.marker,
                    QPointF(px(float(s.positions[index])), py(value)),
                    _MARKER_SIZE + 3 + (_EMPHASIS_MARKER if s.key in self._emphasis else 0.0),
                )
        self._last_geometry = (rect, xlo, xhi)
        self._last_y = (ylo, yhi)

    # ------------------------------------------------------------- emphasis
    def emphasis(self) -> frozenset[int]:
        return self._emphasis

    def set_emphasis(self, keys: int | Iterable[int] | None) -> None:
        """Draw the series with these keys larger and fade the rest; None or no keys
        draws all alike."""
        if keys is None:
            wanted: frozenset[int] = frozenset()
        elif isinstance(keys, int):
            wanted = frozenset((keys,))
        else:
            wanted = frozenset(keys)
        if wanted != self._emphasis:
            self._emphasis = wanted
            self.update()

    def series_at(self, pos: QPointF) -> PlotSeries | None:
        """The shown series whose line or points are nearest ``pos``, if close enough."""
        geometry, y_range = self._last_geometry, self._last_y
        if geometry is None or y_range is None:
            return None
        rect, xlo, xhi = geometry
        ylo, yhi = y_range
        if not rect.adjusted(-_LINE_REACH, -_LINE_REACH, _LINE_REACH, _LINE_REACH).contains(pos):
            return None
        best: tuple[float, PlotSeries] | None = None
        with np.errstate(invalid="ignore", divide="ignore"):
            for s in self._shown():
                xs = rect.left() + (s.positions - xlo) / (xhi - xlo) * rect.width()
                ys = rect.bottom() - (s.values - ylo) / (yhi - ylo) * rect.height()
                finite = np.isfinite(s.values)
                nearest = float(
                    np.where(finite, np.hypot(xs - pos.x(), ys - pos.y()), np.inf).min()
                )
                both = finite[:-1] & finite[1:]
                if both.any():
                    ax, ay = xs[:-1][both], ys[:-1][both]
                    dx, dy = xs[1:][both] - ax, ys[1:][both] - ay
                    length = dx * dx + dy * dy
                    t = ((pos.x() - ax) * dx + (pos.y() - ay) * dy) / np.where(
                        length == 0, 1, length
                    )
                    t = np.clip(t, 0.0, 1.0)
                    along = np.hypot(pos.x() - ax - t * dx, pos.y() - ay - t * dy)
                    nearest = min(nearest, float(along.min()))
                if best is None or nearest < best[0]:
                    best = (nearest, s)
        return best[1] if best is not None and best[0] <= _LINE_REACH else None

    def _hover_series(self, pos: QPointF | None) -> None:
        series = self.series_at(pos) if pos is not None else None
        key = series.key if series is not None else None
        if (frozenset() if key is None else frozenset((key,))) != self._emphasis:
            self.set_emphasis(key)
            self.hovered.emit(key)

    # ----------------------------------------------------------------- hover
    def _hits(self, anchor: float, px) -> list[tuple[PlotSeries, int]]:
        """Each shown series' point nearest ``anchor``, if within reach of it."""
        hits = []
        ax = px(anchor)
        for s in self._shown():
            finite = np.flatnonzero(np.isfinite(s.values))
            if not finite.size:
                continue
            nearest = finite[np.argmin(np.abs(s.positions[finite] - anchor))]
            if abs(px(float(s.positions[nearest])) - ax) <= _HOVER_REACH:
                hits.append((s, int(nearest)))
        return hits

    def hover_at(self, x_px: float) -> tuple[float, list[tuple[PlotSeries, int]]] | None:
        """The step under ``x_px`` and the series with a value there, or None."""
        geometry = self._last_geometry
        if geometry is None:
            return None
        rect, xlo, xhi = geometry
        if not rect.left() <= x_px <= rect.right():
            return None
        value = xlo + (x_px - rect.left()) / rect.width() * (xhi - xlo)

        def px(v: float) -> float:
            return self._to_px(v, xlo, xhi, rect.left(), rect.width())

        best = None
        for s in self._shown():
            finite = np.flatnonzero(np.isfinite(s.values))
            if not finite.size:
                continue
            i = finite[np.argmin(np.abs(s.positions[finite] - value))]
            distance = abs(px(float(s.positions[i])) - x_px)
            if best is None or distance < best[0]:
                best = (distance, float(s.positions[i]))
        if best is None or best[0] > _HOVER_REACH:
            return None
        return best[1], self._hits(best[1], px)

    def readout(self, anchor: float, hits: Sequence[tuple[PlotSeries, int]]) -> str:
        """Tooltip HTML: the step, then one row per series. Text in the text colour."""
        dark = is_dark(self)
        first, index = hits[0]
        step = first.step_labels[index] if index < len(first.step_labels) else format_number(anchor)
        rows = [f"<b>{html.escape(step)}</b>"]
        for s, i in hits:
            colour = series_colour(s.slot, dark).name()
            rows.append(
                f"<span style='color:{colour}'>&#9679;</span> {html.escape(s.label)}: "
                f"<b>{html.escape(format_number(float(s.values[i])))}</b>"
            )
        return "<br>".join(rows)

    def mouseMoveEvent(self, event) -> None:
        pos = event_pos(event)
        if self._drag is not None:
            geometry = self._last_geometry
            if geometry is not None:
                rect, _lo, _hi = geometry
                start_px, (lo, hi) = self._drag
                shift = (pos.x() - start_px) / rect.width() * (hi - lo)
                self._view = (lo - shift, hi - shift)
                self.update()
            return
        self._hover_series(QPointF(pos))
        found = self.hover_at(pos.x())
        self._hover = found[0] if found else None
        if found and found[1]:
            QToolTip.showText(event_global_pos(event), self.readout(*found), self)
        else:
            QToolTip.hideText()
        self.update()

    def leaveEvent(self, _event) -> None:
        self._hover = None
        self._hover_series(None)
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.x_range() is not None:
            self._drag = (event_pos(event).x(), self.x_range())  # type: ignore[assignment]
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = None
        self.unsetCursor()

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_view()

    def wheelEvent(self, event) -> None:
        geometry = self._last_geometry
        current = self.x_range()
        if geometry is None or current is None:
            return
        rect, _lo, _hi = geometry
        lo, hi = current
        x = event_pos(event).x()
        anchor = lo + (min(max(x, rect.left()), rect.right()) - rect.left()) / rect.width() * (
            hi - lo
        )
        factor = 0.8 if event.angleDelta().y() > 0 else 1.25
        self.zoom(anchor, factor)

    def zoom(self, anchor: float, factor: float) -> None:
        """Scale the x range by ``factor`` around ``anchor``, within the data."""
        current, full = self.x_range(), self.data_range()
        if current is None or full is None:
            return
        lo, hi = current
        lo, hi = anchor - (anchor - lo) * factor, anchor + (hi - anchor) * factor
        if hi - lo >= full[1] - full[0]:
            self._view = None
        else:
            self._view = (lo, hi)
        self.update()
