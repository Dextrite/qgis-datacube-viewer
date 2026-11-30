"""The Timeseries panel: pixel profiles picked on the map, plotted together.

Right-click a datacube layer on the map, choose *Datacube Viewer: Show Series*
and an axis, and the nearest pixel's values along that axis are added to the plot
here, with a marker on the map in the series' colour and shape. Each pick adds to
what is there; series are removed from the list below the plot. The *Pick* button's
map tool does the same on a left click, along the axis the panel shows.

The other axes are held where the layer's sliders are when the pixel is picked,
and the series says so. Reading runs in a ``QgsTask``: a pixel through a long
time axis touches one chunk per time step, which over HTTP is not instant.
"""

from __future__ import annotations

import contextlib
import csv
import io
import itertools
import json
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qgis.core import (
    Qgis,
    QgsApplication,
    QgsCoordinateTransform,
    QgsMapLayer,
    QgsMessageLog,
    QgsPointXY,
    QgsProject,
    QgsRasterLayer,
    QgsTask,
)
from qgis.gui import QgsDockWidget, QgsMapToolEmitPoint, QgsVertexMarker
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QEvent, QPointF, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor, QGuiApplication, QIcon, QKeySequence, QPainter, QPixmap
from qgis.PyQt.QtWidgets import (
    QAction,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import PLUGIN_NAME, settings
from ..core import AxisInfo, DatacubeError
from ..core.nodes import background_reads
from ..core.profile import AxisScale, PixelProfile, read_profiles
from ..core.reader import ReadProgress
from .axis_panel import axes_for_bands, is_datacube_layer
from .profile_plot import (
    PALETTES,
    PlotSeries,
    ProfilePlot,
    active_palette,
    draw_marker,
    is_dark,
    series_colour,
    use_palette,
)

_ICON = Path(__file__).resolve().parent.parent / "icons" / "timeseries.png"
#: Columns of the series list. The first one cannot be hidden.
SERIES_COLUMNS = ("Series", "Pixel", "Slice", "Valid")
#: Size of a pick's marker on the map, and while its line is emphasised.
MARKER_SIZE = 12
MARKER_SIZE_EMPHASISED = 20
#: How far (px) beyond a marker's edge the cursor still counts as on it.
MARKER_REACH = 4
#: The element in the project file that holds the picks, and its format version.
PROJECT_TAG = "datacubeViewerTimeseries"
PROJECT_FORMAT = 1
PROFILE_TITLE = "Datacube Timeseries"
PROFILE_OBJECT_NAME = "DatacubeViewerTimeseriesDock"
#: The canvas context menu entry.
MENU_TITLE = f"{PLUGIN_NAME}: Show Series"
#: What the menu calls back with: the layer, the axis name and the variable, or None
#: for every variable of the layer.
PickCallback = Callable[[QgsRasterLayer, str, "str | None"], None]
EMPTY_TEXT = (
    f"Right-click a datacube layer on the map and choose “{MENU_TITLE}”, "
    "or press Pick above and click the map. Each pixel picked is added here."
)

#: A pick still reading after this long gets a message with its progress.
SLOW_READ_MS = 5000
SLOW_POLL_MS = 200
#: A series that follows the sliders is read again this long after the last move.
FOLLOW_DELAY_MS = 150
#: Marks the slice of a series that follows the sliders.
FOLLOW_MARK = " \u21bb"
SLOW_READ_TEXT = (
    "Slow timeseries extraction (current chunk size {}). "
    "Consider re-chunking your data for faster access"
)

_VERTEX_ICONS = {
    "circle": QgsVertexMarker.ICON_CIRCLE,
    "square": QgsVertexMarker.ICON_BOX,
    "triangle": QgsVertexMarker.ICON_TRIANGLE,
    "diamond": QgsVertexMarker.ICON_RHOMBUS,
}


# ------------------------------------------------------------------- choosing
def profile_axes(layer: QgsMapLayer | None) -> tuple[AxisInfo, ...]:
    """The axes a profile of ``layer`` can run along: those its bands have."""
    if not is_datacube_layer(layer):
        return ()
    context = getattr(layer.dataProvider(), "context", None)
    if context is None:
        return ()
    return axes_for_bands(context.dataset, tuple(context.view().bands))


def default_axis(axes: Sequence[AxisInfo], preferred: str | None = None) -> AxisInfo | None:
    """``preferred`` if the layer has it, else a time axis, else the first one."""
    for axis in axes:
        if axis.name == preferred:
            return axis
    return next((a for a in axes if a.is_time), axes[0] if axes else None)


def _layer_point(layer: QgsMapLayer, point: QgsPointXY, canvas_crs) -> QgsPointXY | None:
    """``point`` (canvas CRS) in the layer's CRS, or None if it cannot be transformed."""
    if not canvas_crs.isValid() or not layer.crs().isValid() or canvas_crs == layer.crs():
        return QgsPointXY(point)
    try:
        transform = QgsCoordinateTransform(canvas_crs, layer.crs(), QgsProject.instance())
        return transform.transform(point)
    except Exception:
        return None


def candidate_layers(canvas, scope: str, iface=None) -> list[QgsMapLayer]:
    """The layers the right-click menu may offer, by the *layers* setting.

    ``selected``: those selected in the Layers panel; ``visible``: those drawn on
    ``canvas``, top first; ``all``: every layer of the project.
    """
    if scope == "selected":
        view = (
            iface.layerTreeView() if iface is not None and hasattr(iface, "layerTreeView") else None
        )
        return list(view.selectedLayers()) if view is not None else []
    if scope == "all":
        return list(QgsProject.instance().mapLayers().values())
    return list(canvas.layers())


def layers_at(
    canvas,
    point: QgsPointXY,
    active: QgsMapLayer | None = None,
    candidates: Sequence[QgsMapLayer] | None = None,
) -> list[QgsRasterLayer]:
    """Datacube layers that cover ``point`` and have an axis.

    ``candidates`` are the layers to choose from, by default those drawn on
    ``canvas``. Top of the map first, with ``active`` moved to the front when it
    is one of them: the layer someone selected is the one they most likely mean.
    """
    crs = canvas.mapSettings().destinationCrs()
    found = []
    for layer in canvas.layers() if candidates is None else candidates:
        if not profile_axes(layer):
            continue
        local = _layer_point(layer, point, crs)
        if local is not None and layer.extent().contains(local):
            found.append(layer)
    if active is not None and active in found:
        found.remove(active)
        found.insert(0, active)
    return found


def _add_axes(
    menu: QMenu,
    layer: QgsRasterLayer,
    axes: Sequence[AxisInfo],
    variable: str | None,
    on_pick: PickCallback,
) -> None:
    for axis in axes:
        action = menu.addAction(f"Along {axis.name} ({axis.size} steps)")
        action.triggered.connect(
            lambda _=False, lyr=layer, name=axis.name: on_pick(lyr, name, variable)
        )


def populate_menu(
    menu: QMenu,
    layers: Sequence[QgsRasterLayer],
    on_pick: PickCallback,
    levels: str = "joint",
    icon: QIcon | None = None,
) -> QMenu | None:
    """Add the *Show Series* submenu to ``menu``: one entry per layer and axis.

    ``on_pick(layer, axis, variable)`` is called with ``variable`` None, meaning
    every variable of the layer, unless ``levels`` is ``per-variable``.

    ``joint``: with one layer, its axes are the entries; with several, each layer
    gets a section. ``per-variable``: the entries are the variables' names, each
    opening its own submenu with the axes, in a section per layer where several
    layers hold the variable. Returns the submenu, or None when no layer qualifies.
    """
    if not layers:
        return None
    sub = menu.addMenu(MENU_TITLE)
    if icon is not None:
        sub.setIcon(icon)
    if levels == "per-variable":
        holders: dict[str, list[QgsRasterLayer]] = {}
        for layer in layers:
            for variable in layer.dataProvider().context.view().bands:
                holders.setdefault(variable, []).append(layer)
        for variable, owners in holders.items():
            inner = sub.addMenu(variable)
            for layer in owners:
                axes = axes_for_bands(layer.dataProvider().context.dataset, (variable,))
                if not axes:
                    continue
                if len(owners) > 1:
                    inner.addSection(layer.name())
                _add_axes(inner, layer, axes, variable, on_pick)
            if inner.isEmpty():
                sub.removeAction(inner.menuAction())
        return sub
    for layer in layers:
        if len(layers) > 1:
            sub.addSection(layer.name())
        _add_axes(sub, layer, profile_axes(layer), None, on_pick)
    return sub


# ----------------------------------------------------------------------- task
#: Tasks still running. The task manager owns the C++ side, but a Python subclass
#: collected mid-run is a crash, and the dock that started one may be gone (plugin
#: unloaded) before it finishes.
_RUNNING: set[ProfileTask] = set()


class _Cancelled(Exception):
    """Raised between two batches of a read whose task was cancelled."""


class ProfileTask(QgsTask):
    """Reads the profiles of one pick; ``on_done(task, ok)`` on the main thread."""

    def __init__(
        self,
        description: str,
        work: Callable[[ReadProgress], tuple[PixelProfile, ...]],
        on_done,
    ):
        super().__init__(description, QgsTask.CanCancel)
        self._work = work
        self._on_done = on_done
        self.profiles: tuple[PixelProfile, ...] = ()
        self.error = ""
        #: Storage chunk shape of the variable being read, None if unchunked.
        self.chunks: tuple[int, ...] | None = None

    def _progress(self, fraction: float, chunks: tuple[int, ...] | None) -> None:
        if self.isCanceled():
            raise _Cancelled
        self.chunks = chunks
        self.setProgress(100.0 * fraction)

    def run(self) -> bool:
        # Nothing may escape: an exception out of a QgsTask is a crash.
        try:
            # Between batches, the map's reads of a NetCDF file go first.
            with background_reads():
                self.profiles = self._work(self._progress)
            return True
        except _Cancelled:
            pass
        except DatacubeError as exc:
            self.error = exc.detailed
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        return False

    def finished(self, result: bool) -> None:
        _RUNNING.discard(self)
        self._on_done(self, bool(result))


class SlowReadProgress(QProgressBar):
    """The bar in a slow pick's message: busy until there is progress to report.

    Polls the task, and its timer goes with the widget, so it does not matter who
    deletes the message: the user closing it, QGIS, or the dock.
    """

    def __init__(self, task: ProfileTask, parent: QWidget | None = None):
        super().__init__(parent)
        self._task = task
        self.setMaximumWidth(100)
        self._timer = QTimer(self)
        self._timer.setInterval(SLOW_POLL_MS)
        self._timer.timeout.connect(self.poll)
        self._timer.start()
        self.poll()

    def poll(self) -> None:
        percent = self._task.progress()
        if percent <= 0:
            self.setRange(0, 0)  # busy: the first read is not back yet
        else:
            self.setRange(0, 100)
            self.setValue(int(percent))

    def stop(self) -> None:
        """Before the task is gone; the widget itself is only deleted later."""
        self._timer.stop()


# --------------------------------------------------------------------- model
@dataclass
class _Pick:
    """One click on the map: a pixel of one layer, and the marker showing it."""

    number: int
    layer_id: str
    layer_name: str
    crs: object
    point: QgsPointXY
    axis: str
    #: The one variable picked, or None for every variable of the layer.
    variable: str | None = None
    keys: list[int] = field(default_factory=list)
    marker: QgsVertexMarker | None = None
    #: Icon size of ``marker``; QgsVertexMarker has no getter for it.
    marker_size: int = 12
    #: The other axes' indices when it was picked: the slice it holds.
    indices: dict[str, int] = field(default_factory=dict)
    #: Set when the pick is read back from a project: what each of its
    #: variables was named, where it sat in the palette and whether it was shown.
    saved: dict[str, dict] | None = None
    #: Follows the layer's slider on the axes it holds, rather than staying at
    #: ``indices``. None until the first read says which axes it holds.
    follow: bool | None = None
    #: The axes the pick holds, known once it is read.
    held: tuple[str, ...] = ()
    #: Said after the name of its series, e.g. ``sensor=AMSR2`` on a clone.
    suffix: str = ""


@dataclass
class _Series:
    key: int
    pick: _Pick
    profile: PixelProfile
    plot: PlotSeries
    multi_band: bool
    #: The label it was given when picked, for when its name is cleared.
    default_label: str = ""


def _held_text(fixed, labels=None) -> str:
    """``sensor=AMSR2``: the label of each held index, else the index itself."""
    labels = labels or {}
    return ", ".join(f"{k}={labels.get(k, v)}" for k, v in fixed.items())


# ---------------------------------------------------------------------- dock
class ProfileDock(QgsDockWidget):
    """The plot, the list of series under it, and the markers on the map."""

    #: Something to tell the user (the message bar shows it): ``(text, is_error)``.
    message = pyqtSignal(str, bool)

    def __init__(self, iface, parent: QWidget | None = None, task_manager=None):
        super().__init__(PROFILE_TITLE, parent)
        self.setObjectName(PROFILE_OBJECT_NAME)
        self._iface = iface
        self._canvas = iface.mapCanvas() if iface is not None else None
        self._manager = task_manager or QgsApplication.taskManager()
        self._run_inline = False  # tests: read on the calling thread
        self._torn_down = False
        self._slow_after_ms = SLOW_READ_MS
        self._tasks: dict[int, ProfileTask] = {}
        #: The id of the layer each task in ``_tasks`` reads.
        self._task_layers: dict[int, str] = {}
        #: Message bar items of slow picks. QGIS or the user may delete them.
        self._slow_notices: dict[int, QWidget] = {}
        self._series: dict[int, _Series] = {}
        self._picks: list[_Pick] = []
        #: Re-reads of following picks under way: number -> (task, indices).
        self._updates: dict[int, tuple[ProfileTask, dict[str, int]]] = {}
        #: Layers whose slice moved since the last re-read.
        self._follow_layers: set[str] = set()
        self._follow_timer = QTimer(self)
        self._follow_timer.setSingleShot(True)
        self._follow_timer.setInterval(FOLLOW_DELAY_MS)
        self._follow_timer.timeout.connect(self._apply_follow)
        self._keys = itertools.count(1)
        self._last_number = 0
        #: Picks read back from a project that are still being read, and the axis
        #: the panel showed when it was saved.
        self._restore_left = 0
        self._restore_axis: str | None = None
        self._pending_state: dict | None = None

        body = QWidget(self)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 4, 4)

        bar = QHBoxLayout()
        self._tool: ProfileMapTool | None = None
        self._pick_button: QToolButton | None = None
        if self._canvas is not None:
            self._add_pick_button(body, bar)
        bar.addWidget(QLabel("Axis:", body))
        self._axis_combo = QComboBox(body)
        self._axis_combo.setToolTip(
            "Series along this axis are plotted. Series along other axes wait in the list."
        )
        self._axis_combo.currentIndexChanged.connect(self._refresh_plot)
        bar.addWidget(self._axis_combo, 1)
        self._status = QLabel("", body)
        bar.addWidget(self._status)
        for text, tip, slot in (
            ("Remove", "Remove the selected series", self.remove_selected),
            ("Clear", "Remove every series and marker", self.clear),
        ):
            button = QToolButton(body)
            button.setText(text)
            button.setToolTip(tip)
            button.clicked.connect(slot)
            bar.addWidget(button)
        export = QToolButton(body)
        export.setText("Export")
        export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        export_menu = QMenu(export)
        export_menu.addAction("Copy Values", self.copy_values)
        export_menu.addAction("Save as CSV…", self.save_csv)
        export_menu.addAction("Save Plot Image…", self.save_image)
        export.setMenu(export_menu)
        bar.addWidget(export)
        use_palette(settings.series_palette())
        bar.addWidget(self._build_style_button(body))
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Vertical, body)
        self._plot = ProfilePlot(splitter)
        self._plot.set_empty_text(EMPTY_TEXT)
        self._list = QTreeWidget(splitter)
        self._list.setHeaderLabels(list(SERIES_COLUMNS))
        self._apply_hidden_columns()
        header = self._list.header()
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._on_header_menu)
        self._list.setRootIsDecorated(False)
        self._list.setSelectionMode(QTreeWidget.SelectionMode.ExtendedSelection)
        self._list.itemChanged.connect(self._on_item_changed)
        # A series is named by double-clicking its first cell (or F2 on the row).
        self._list.setEditTriggers(QTreeWidget.EditTrigger.NoEditTriggers)
        self._list.itemDoubleClicked.connect(self._on_item_double_clicked)
        rename = QAction("Rename", self._list)
        rename.setShortcut(QKeySequence(Qt.Key.Key_F2))
        rename.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        rename.triggered.connect(self._rename_current)
        self._list.addAction(rename)
        self._rename_action = rename
        # Remove, on Del and in the right-click menu, for the selected rows.
        self._remove_action = QAction("Remove", self._list)
        self._remove_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        self._remove_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self._remove_action.setToolTip("Remove the selected series")
        self._remove_action.triggered.connect(self.remove_selected)
        self._list.addAction(self._remove_action)
        self._list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._list.customContextMenuRequested.connect(self._on_list_menu)
        # Pointing at a row, like pointing at a line, singles it out.
        self._list.setMouseTracking(True)
        self._list.itemEntered.connect(self._on_row_entered)
        self._list.viewport().installEventFilter(self)
        self._plot.hovered.connect(self._emphasise)
        splitter.addWidget(self._plot)
        splitter.addWidget(self._list)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, 1)
        self.setWidget(body)

        # A series goes with its layer. It holds values, not the layer, so it could
        # stay, but a line for a layer that is no longer there has nothing to say.
        QgsProject.instance().layerWillBeRemoved.connect(self._on_layer_removed)
        # The picks are saved with the project and read again when it opens.
        QgsProject.instance().writeProject.connect(self._on_project_write)
        QgsProject.instance().readProject.connect(self._on_project_read)
        QgsProject.instance().layersAdded.connect(self._on_layers_added)
        QgsProject.instance().cleared.connect(self._forget_pending)
        if self._canvas is not None:
            self._canvas.destinationCrsChanged.connect(self._place_markers)
            self._canvas.xyCoordinates.connect(self._on_canvas_move)

    def _build_style_button(self, body: QWidget) -> QToolButton:
        """*Style*: the colour palette of the lines and markers, remembered."""
        button = QToolButton(body)
        button.setText("Style")
        button.setToolTip("Colours of the lines and markers")
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        self._palette_actions: dict[str, QAction] = {}
        for kind, heading in (("categorical", "Categorical"), ("sequential", "Sequential")):
            menu.addSection(heading)
            for palette in PALETTES.values():
                if palette.kind != kind:
                    continue
                action = menu.addAction(_palette_icon(palette.key), palette.label)
                action.setCheckable(True)
                action.setChecked(palette.key == active_palette().key)
                action.triggered.connect(lambda _=False, key=palette.key: self.set_palette(key))
                self._palette_actions[palette.key] = action
        button.setMenu(menu)
        return button

    def set_palette(self, key: str) -> None:
        """Recolour every line, swatch and map marker, and remember the choice."""
        key = use_palette(key)
        settings.set_series_palette(key)
        for name, action in self._palette_actions.items():
            action.setChecked(name == key)
        for pick in self._picks:
            self._style_marker(pick)
        self._rebuild_list()
        self._plot.update()

    def _add_pick_button(self, body: QWidget, bar: QHBoxLayout) -> None:
        """The *Pick* button: the map tool, on until another tool is chosen."""
        canvas = self._canvas
        self._tool = ProfileMapTool(canvas, self)
        action = QAction(QIcon(str(_ICON)) if _ICON.exists() else QIcon(), "Pick", self)
        action.setCheckable(True)
        action.setToolTip(
            "Click a datacube layer on the map to add the pixel's values along the axis "
            "shown. Stays on until another map tool is chosen. Right-click for the "
            "choice of layer and axis."
        )
        action.triggered.connect(
            lambda on: canvas.setMapTool(self._tool) if on else canvas.unsetMapTool(self._tool)
        )
        # Keeps the button checked exactly while the tool is the canvas's.
        self._tool.setAction(action)
        button = QToolButton(body)
        button.setDefaultAction(action)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.addWidget(button)
        self._pick_button = button

    # ------------------------------------------------------------ accessors
    def tool(self) -> ProfileMapTool | None:
        """The map tool the *Pick* button activates; None without a map canvas."""
        return self._tool

    def pick_button(self) -> QToolButton | None:
        return self._pick_button

    def plot(self) -> ProfilePlot:
        return self._plot

    def _apply_hidden_columns(self) -> None:
        hidden = settings.hidden_series_columns()
        for column, name in enumerate(SERIES_COLUMNS):
            # The first column holds the checkbox and the colour: it cannot go.
            self._list.setColumnHidden(column, column != 0 and name in hidden)

    def _on_header_menu(self, pos) -> None:
        """Right-click on the header: tick the columns to show. Remembered."""
        header = self._list.header()
        menu = QMenu(header)
        for column, name in enumerate(SERIES_COLUMNS):
            action = menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(not self._list.isColumnHidden(column))
            action.setEnabled(column != 0)
            action.toggled.connect(lambda shown, c=column: self.set_column_shown(c, shown))
        menu.exec(header.mapToGlobal(pos))

    def set_column_shown(self, column: int, shown: bool) -> None:
        """Show or hide a column of the list, and keep the choice across sessions."""
        if column == 0 or not 0 <= column < len(SERIES_COLUMNS):
            return
        self._list.setColumnHidden(column, not shown)
        settings.set_hidden_series_columns(
            name for i, name in enumerate(SERIES_COLUMNS) if self._list.isColumnHidden(i)
        )
        if shown:
            self._list.resizeColumnToContents(column)

    def series_list(self) -> QTreeWidget:
        return self._list

    def current_axis(self) -> str | None:
        return self._axis_combo.currentData()

    def series_count(self) -> int:
        return len(self._series)

    # ---------------------------------------------------------------- picks
    def pick(
        self,
        layer: QgsRasterLayer,
        axis: str,
        point: QgsPointXY,
        crs=None,
        variable: str | None = None,
        restore: dict | None = None,
        indices: dict[str, int] | None = None,
        follow: bool | None = None,
        suffix: str = "",
    ) -> bool:
        """Add the pixel of ``layer`` under ``point`` along ``axis``.

        ``point`` is in ``crs``, the canvas CRS by default. ``variable`` limits the
        read to one variable of the layer; by default every one is read. ``restore``
        is a pick saved in a project: its number, slice and series. ``indices``
        is the slice to hold, by default the layer's; ``follow`` whether the
        series follows the layer's slider, by default as the setting says;
        ``suffix`` is added to its name. Returns False (and says why) when
        nothing was started.
        """
        if not is_datacube_layer(layer):
            return self._say("Pick a Datacube Viewer layer.", True)
        if not hasattr(layer.dataProvider().context.view().reader, "read_along"):
            # Opened before the plugin was updated or reloaded: the layer keeps the
            # reader it was built with, which predates profiles (see is_datacube_layer).
            return self._say(
                f"{layer.name()} was opened by an earlier version of the plugin. "
                "Remove the layer and add it again to plot its pixels.",
                True,
            )
        if crs is None:
            crs = self._canvas.mapSettings().destinationCrs() if self._canvas else layer.crs()
        bands = tuple(layer.dataProvider().context.view().bands)
        if variable is not None:
            if variable not in bands:
                return self._say(f"{layer.name()} has no variable {variable}.", True)
            bands = (variable,)
        local = _layer_point(layer, point, crs)
        if local is None:
            return self._say(f"Cannot place that point in {layer.name()}'s CRS.", True)
        view = layer.dataProvider().context.view()
        if indices is not None:
            indices = dict(indices)
        elif restore:
            indices = dict(restore["indices"])
        else:
            indices = dict(view.indices)
        if restore:
            follow = bool(restore.get("follow", False))
            suffix = str(restore.get("suffix") or "")
        if follow:
            # Opening a project: the layer's sliders were restored, not this pick's.
            indices.update(view.indices)
        x, y = local.x(), local.y()
        number = int(restore["number"]) if restore else self._last_number + 1
        self._last_number = max(self._last_number, number)
        pick = _Pick(
            number, layer.id(), layer.name(), layer.crs(), QgsPointXY(local), axis, variable
        )
        pick.indices = indices
        pick.saved = restore["series"] if restore else None
        pick.follow = follow
        pick.suffix = suffix

        def work(progress: ReadProgress) -> tuple[PixelProfile, ...]:
            return read_profiles(view.reader, bands, axis, x, y, indices, progress)

        task = ProfileTask(
            f"{PLUGIN_NAME}: {layer.name()} along {axis}",
            work,
            lambda t, ok: self._on_read(t, ok, pick),
        )
        self._tasks[number] = task
        self._task_layers[number] = layer.id()
        self._update_status()
        if self._run_inline:
            task.finished(task.run())
        else:
            _RUNNING.add(task)
            self._manager.addTask(task)
            QTimer.singleShot(self._slow_after_ms, lambda: self._show_slow(number))
        return True

    def _show_slow(self, number: int) -> None:
        task = self._tasks.get(number)
        if task is None or task.isCanceled() or self._iface is None:
            return
        chunks = "×".join(map(str, task.chunks)) if task.chunks else "contiguous"
        bar = self._iface.messageBar()
        notice = bar.createMessage(SLOW_READ_TEXT.format(chunks))
        for text in notice.findChildren(QTextBrowser):
            # Wrapped onto two lines, the margin pushes the second out of view.
            text.document().setDocumentMargin(0)
        notice.layout().addWidget(SlowReadProgress(task, notice))
        cancel = QPushButton("Cancel", notice)
        cancel.clicked.connect(lambda _=False: self._cancel_pick(number))
        notice.layout().addWidget(cancel)
        self._slow_notices[number] = notice
        bar.pushWidget(notice, Qgis.Warning, 0)

    # ------------------------------------------------------------- project
    def _changed(self) -> None:
        """The series changed: the project has something new to save."""
        QgsProject.instance().setDirty(True)

    def to_state(self) -> dict:
        """The picks, as a plain structure for the project file.

        The values are not kept: they are read again from the layers on opening, so
        the file stays small and the series are as current as the data.
        """
        picks = []
        for pick in self._picks:
            series = []
            for key in pick.keys:
                held = self._series.get(key)
                if held is None:
                    continue
                custom = held.plot.label != held.default_label
                series.append(
                    {
                        "variable": held.profile.variable,
                        "name": held.plot.label if custom else None,
                        "slot": int(held.plot.slot),
                        "visible": bool(held.plot.visible),
                    }
                )
            picks.append(
                {
                    "number": int(pick.number),
                    "layer": pick.layer_id,
                    "layer_name": pick.layer_name,
                    "axis": pick.axis,
                    "variable": pick.variable,
                    "point": [float(pick.point.x()), float(pick.point.y())],
                    "indices": {str(k): int(v) for k, v in pick.indices.items()},
                    "follow": bool(pick.follow),
                    "suffix": pick.suffix,
                    "series": series,
                }
            )
        return {"version": PROJECT_FORMAT, "axis": self.current_axis(), "picks": picks}

    def restore_state(self, state: dict, keep_missing: bool = False, report: bool = True) -> int:
        """Read the picks of ``state`` again, in the background. Returns how many started.

        A pick whose layer is gone or cannot be read is left out, with one message
        (``report``). With ``keep_missing`` those are tried again when more layers
        are added, which is for a project still loading its layers.
        """
        started, missing, waiting = 0, [], []
        try:
            if int(state.get("version", 0)) != PROJECT_FORMAT:
                return 0
            self._restore_axis = state.get("axis")
            for saved in state["picks"]:
                layer = QgsProject.instance().mapLayer(saved["layer"])
                if layer is None or not is_datacube_layer(layer):
                    missing.append(str(saved.get("layer_name") or saved["layer"]))
                    waiting.append(saved)
                    continue
                self._restore_left += 1
                x, y = saved["point"]
                if self.pick(
                    layer,
                    str(saved["axis"]),
                    QgsPointXY(float(x), float(y)),
                    crs=layer.crs(),
                    variable=saved.get("variable"),
                    restore={
                        "number": int(saved["number"]),
                        "indices": {str(k): int(v) for k, v in saved["indices"].items()},
                        "follow": bool(saved.get("follow", False)),
                        "suffix": str(saved.get("suffix") or ""),
                        "series": {str(s["variable"]): dict(s) for s in saved["series"]},
                    },
                ):
                    started += 1
                else:
                    self._restore_left -= 1
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            self._say(f"Could not restore the timeseries saved in this project ({exc!r}).", True)
        self._pending_state = {**state, "picks": waiting} if keep_missing and waiting else None
        self._log(f"Timeseries restored: {started} started, {len(missing)} without a layer.")
        if missing and report:
            self._say(
                "Timeseries of layers that are not available were left out: "
                + ", ".join(sorted(set(missing)))
                + ".",
                True,
            )
        return started

    def _restore_done(self, pick: _Pick) -> None:
        """One restored pick is read, or failed. The last one brings back the axis."""
        if pick.saved is None or self._restore_left <= 0:
            return
        self._restore_left -= 1
        if self._restore_left == 0 and self._restore_axis is not None:
            index = self._axis_combo.findData(self._restore_axis)
            if index >= 0:
                self._axis_combo.setCurrentIndex(index)

    def _on_project_write(self, doc) -> None:
        """QGIS is saving the project: add the picks to it."""
        if not self._picks:
            return
        self._log(f"Saving {len(self._picks)} timeseries picks with the project.")
        element = doc.createElement(PROJECT_TAG)
        element.setAttribute("version", str(PROJECT_FORMAT))
        element.appendChild(doc.createTextNode(json.dumps(self.to_state())))
        doc.documentElement().appendChild(element)

    def _on_project_read(self, doc) -> None:
        """QGIS has read a project. Its layers are only all there once it is done, so
        the picks are read again from the event loop, not from here."""
        nodes = doc.elementsByTagName(PROJECT_TAG)
        if nodes.count() == 0:
            self._log("No timeseries saved in this project.")
            return
        self._log("Timeseries found in the project; reading them again.")
        try:
            state = json.loads(nodes.at(0).toElement().text())
        except ValueError:
            self._say("The timeseries saved in this project could not be read.", True)
            return
        self._pending_state = state
        QTimer.singleShot(0, self._restore_pending)

    def _restore_pending(self, report: bool = True) -> None:
        state, self._pending_state = self._pending_state, None
        if state is not None and not self._torn_down:
            self.restore_state(state, keep_missing=True, report=report)

    def _forget_pending(self) -> None:
        self._pending_state = None

    def _on_layers_added(self, _layers) -> None:
        """More layers: those a restore was waiting for may be here now."""
        if self._pending_state is not None:
            QTimer.singleShot(0, lambda: self._restore_pending(report=False))

    def _log(self, text: str) -> None:
        QgsMessageLog.logMessage(text, PLUGIN_NAME, Qgis.Info)

    def _on_layer_removed(self, layer_id: str) -> None:
        """A layer left the project: cancel its reads and remove its series."""
        for number, owner in list(self._task_layers.items()):
            if owner == layer_id:
                self._cancel_pick(number)
        # Not a change to save: the layer's removal is, and QGIS counts that.
        self._remove([k for k, s in self._series.items() if s.pick.layer_id == layer_id])

    def _cancel_pick(self, number: int) -> None:
        task = self._tasks.get(number)
        # First: the read only stops at its next batch, the message goes at once.
        self._close_slow(number)
        if task is not None:
            task.cancel()

    def _close_slow(self, number: int) -> None:
        notice = self._slow_notices.pop(number, None)
        if notice is None or sip.isdeleted(notice):
            return
        progress = notice.findChild(SlowReadProgress)
        if progress is not None:
            progress.stop()
        self._iface.messageBar().popWidget(notice)

    def pick_at(self, point: QgsPointXY) -> bool:
        """The map tool's click: the layer under ``point``, along the panel's axis."""
        if self._canvas is None:
            return False
        active = self._iface.activeLayer() if self._iface is not None else None
        layers = layers_at(self._canvas, point, active)
        if not layers:
            return self._say("No datacube layer with an axis to plot here.", False)
        layer = layers[0]
        axis = default_axis(profile_axes(layer), self.current_axis())
        if axis is None:
            return False
        return self.pick(layer, axis.name, point)

    def _on_read(self, task: ProfileTask, ok: bool, pick: _Pick) -> None:
        if self._torn_down:
            return
        self._tasks.pop(pick.number, None)
        self._task_layers.pop(pick.number, None)
        self._close_slow(pick.number)
        self._update_status()
        if not ok or task.isCanceled():
            if task.error:
                self._say(f"Could not read {pick.layer_name} along {pick.axis}: {task.error}", True)
            self._restore_done(pick)
            return
        pick.held = tuple(sorted({name for p in task.profiles for name in p.fixed}))
        if pick.follow is None:
            pick.follow = settings.series_slice() == "follow"
        pick.follow = bool(pick.follow and pick.held)
        slots = self._assign_slots(task.profiles, pick.saved)
        # A variable picked by name is labelled so, even when it is the only line.
        multi = len(task.profiles) > 1 or pick.variable is not None
        for profile, slot in zip(task.profiles, slots):
            state = (pick.saved or {}).get(profile.variable, {})
            key = next(self._keys)
            label = (
                f"#{pick.number} {pick.layer_name}"
                + (f" · {profile.variable}" if multi else "")
                + (f" · {pick.suffix}" if pick.suffix else "")
            )
            plot = PlotSeries(
                key=key,
                label=str(state.get("name") or label),
                slot=slot,
                visible=bool(state.get("visible", True)),
                positions=np.asarray(profile.scale.positions, dtype=float),
                values=profile.values,
                step_labels=profile.scale.labels,
                live=bool(pick.follow),
            )
            self._series[key] = _Series(key, pick, profile, plot, multi, label)
            pick.keys.append(key)
        self._picks.append(pick)
        self._make_marker(pick)
        if pick.saved is not None:
            # Reads finish in any order; the list keeps the order they were picked in.
            self._series = dict(sorted(self._series.items(), key=lambda kv: kv[1].pick.number))
            self._picks.sort(key=lambda p: p.number)
        self._sync_axes(select=pick.axis)
        self._rebuild_list()
        self._refresh_plot()
        if pick.saved is None:
            self._changed()
            if not self.isVisible():
                self.show()
            self.raise_()
        self._restore_done(pick)
        # The sliders may have moved while it was being read.
        if pick.follow:
            self.on_slice_changed(QgsProject.instance().mapLayer(pick.layer_id))

    def _assign_slots(self, profiles, saved: dict[str, dict] | None) -> list[int]:
        """A palette slot for each profile: the one it was saved with if that is free,
        else the lowest no series holds. There is no upper limit: the colours and
        marker shapes repeat."""
        taken = {s.plot.slot for s in self._series.values()}
        wanted: list[int | None] = []
        for profile in profiles:
            slot = (saved or {}).get(profile.variable, {}).get("slot")
            if isinstance(slot, int) and slot >= 0 and slot not in taken:
                taken.add(slot)
                wanted.append(slot)
            else:
                wanted.append(None)
        slots: list[int] = []
        lowest = 0
        for want in wanted:
            if want is None:
                while lowest in taken:
                    lowest += 1
                taken.add(lowest)
                want = lowest
            slots.append(want)
        return slots

    # -------------------------------------------------------------- markers
    def _make_marker(self, pick: _Pick, size: int = MARKER_SIZE) -> None:
        if self._canvas is None or not pick.keys:
            return
        marker = QgsVertexMarker(self._canvas)
        marker.setColor(QColor("#ffffff"))
        marker.setIconSize(size)
        pick.marker_size = size
        marker.setPenWidth(2)
        marker.setToolTip(f"#{pick.number} {pick.layer_name}")
        pick.marker = marker
        self._style_marker(pick)
        self._place_marker(pick)

    def pick_under(self, point: QgsPointXY) -> _Pick | None:
        """The pick whose marker is under ``point`` (canvas CRS), nearest first.

        The reach is the marker's own size plus a margin, so one already enlarged
        is not let go of the moment the cursor drifts to its edge.
        """
        if self._canvas is None:
            return None
        pixel = self._canvas.getCoordinateTransform().transform(point)
        best: tuple[float, _Pick] | None = None
        for pick in self._picks:
            marker = pick.marker
            if marker is None or not marker.isVisible():
                continue
            distance = math.hypot(marker.pos().x() - pixel.x(), marker.pos().y() - pixel.y())
            if distance <= pick.marker_size / 2 + MARKER_REACH and (
                best is None or distance < best[0]
            ):
                best = (distance, pick)
        return best[1] if best is not None else None

    def _on_canvas_move(self, point: QgsPointXY) -> None:
        """The cursor over the map: on a marker, its lines are singled out."""
        if not self._picks:
            return
        pick = self.pick_under(point)
        self._emphasise(pick.keys if pick is not None else None)

    def _on_list_menu(self, pos) -> None:
        """Right-click on a row: remove it, or the whole selection it belongs to."""
        item = self._list.itemAt(pos)
        if item is not None and not item.isSelected():
            self._list.clearSelection()
            item.setSelected(True)
        if not self._list.selectedItems():
            return
        menu = QMenu(self._list)
        keys = [i.data(0, Qt.ItemDataRole.UserRole) for i in self._list.selectedItems()]
        picks = self._picks_of(keys)
        holding = [p for p in picks if p.held]
        if holding:
            follow = menu.addAction("Follow the slider")
            follow.setCheckable(True)
            follow.setChecked(all(p.follow for p in holding))
            follow.setToolTip("Show the slice the layer's sliders are on. Untick to pin it.")
            follow.triggered.connect(lambda checked: self.set_follow(keys, checked))
            for name in self._fan_axes(picks):
                menu.addAction(f"Apply to {name}…").triggered.connect(
                    lambda _=False, n=name: self.choose_fan_out(keys, n)
                )
            menu.addSeparator()
        menu.addAction(self._remove_action)
        menu.exec(self._list.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------- slices
    def _picks_of(self, keys: Iterable[int]) -> list[_Pick]:
        """The picks the series ``keys`` belong to, each once."""
        found: list[_Pick] = []
        for key in keys:
            series = self._series.get(key)
            if series is not None and series.pick not in found:
                found.append(series.pick)
        return found

    def on_slice_changed(self, layer) -> None:
        """A layer's sliders moved: the series that follow them are read again soon."""
        if layer is None or self._torn_down:
            return
        if any(p.follow and p.layer_id == layer.id() for p in self._picks):
            self._follow_layers.add(layer.id())
            self._follow_timer.start()

    def _apply_follow(self) -> None:
        layers, self._follow_layers = self._follow_layers, set()
        for pick in list(self._picks):
            if pick.follow and pick.layer_id in layers:
                self._refresh_pick(pick)

    def _refresh_pick(self, pick: _Pick) -> None:
        """Read ``pick`` again at the slice its layer is on, if that is a new one."""
        layer = QgsProject.instance().mapLayer(pick.layer_id)
        if layer is None or not is_datacube_layer(layer):
            return
        view = layer.dataProvider().context.view()
        held = {**pick.indices, **{k: v for k, v in view.indices.items() if k in pick.held}}
        pending = self._updates.get(pick.number)
        if pending is not None:
            if pending[1] == held:
                return
            pending[0].cancel()
            del self._updates[pick.number]
        if held == pick.indices:
            return
        bands = (pick.variable,) if pick.variable else tuple(view.bands)
        reader, axis = view.reader, pick.axis
        x, y = pick.point.x(), pick.point.y()

        def work(progress: ReadProgress) -> tuple[PixelProfile, ...]:
            return read_profiles(reader, bands, axis, x, y, held, progress)

        task = ProfileTask(
            f"{PLUGIN_NAME}: {pick.layer_name} along {axis}",
            work,
            lambda t, ok: self._on_update(t, ok, pick, held),
        )
        self._updates[pick.number] = (task, held)
        if self._run_inline:
            task.finished(task.run())
        else:
            _RUNNING.add(task)
            self._manager.addTask(task)

    def _on_update(self, task: ProfileTask, ok: bool, pick: _Pick, held: dict[str, int]) -> None:
        if self._torn_down:
            return
        current = self._updates.get(pick.number)
        if current is None or current[0] is not task:
            return  # replaced by a newer read, or the pick is gone
        del self._updates[pick.number]
        if not ok or task.isCanceled():
            if task.error:
                self._say(f"Could not read {pick.layer_name} along {pick.axis}: {task.error}", True)
            return
        by_variable = {p.variable: p for p in task.profiles}
        for key in pick.keys:
            series = self._series.get(key)
            profile = by_variable.get(series.profile.variable) if series else None
            if profile is not None:
                series.profile = profile
                series.plot.values = profile.values
        pick.indices = dict(held)
        # The rows in place, so a selection survives a slider being dragged.
        self._list.blockSignals(True)
        for i in range(self._list.topLevelItemCount()):
            item = self._list.topLevelItem(i)
            series = self._series.get(item.data(0, Qt.ItemDataRole.UserRole))
            if series is not None and series.pick is pick:
                for column, text in enumerate(self._row_texts(series), start=1):
                    item.setText(column, text)
        self._list.blockSignals(False)
        self._refresh_plot(keep_view=True)

    def set_follow(self, keys: Sequence[int], follow: bool) -> None:
        """Make the picks of series ``keys`` follow the layer's sliders, or pin them."""
        layers = set()
        for pick in self._picks_of(keys):
            if not pick.held or bool(pick.follow) == follow:
                continue
            pick.follow = follow
            for key in pick.keys:
                self._series[key].plot.live = follow
            layers.add(pick.layer_id)
        self._rebuild_list()
        self._refresh_plot(keep_view=True)
        self._changed()
        if follow:
            self._follow_layers |= layers
            self._apply_follow()

    # -------------------------------------------------------------- fan-out
    def _axis_info(self, pick: _Pick, name: str):
        layer = QgsProject.instance().mapLayer(pick.layer_id)
        if layer is None or not is_datacube_layer(layer):
            return None, None
        context = layer.dataProvider().context
        axis = context.dataset.axis(name)
        return (axis, context.view().steps(axis)) if axis is not None else (None, None)

    def _fan_axes(self, picks: Sequence[_Pick]) -> list[str]:
        """The axes a selection can be applied to: held by every pick, of one layer,
        with more than one value to go to."""
        if not picks or len({p.layer_id for p in picks}) != 1:
            return []
        names = [n for n in picks[0].held if all(n in p.held for p in picks)]
        return [n for n in names if len(self._axis_info(picks[0], n)[1] or ()) > 1]

    def choose_fan_out(self, keys: Sequence[int], name: str) -> None:
        """Ask which values of axis ``name`` to make series for, then make them."""
        picks = self._picks_of(keys)
        if not picks:
            return
        axis, steps = self._axis_info(picks[0], name)
        if axis is None:
            return
        # A pinned series is already at its value; a copy there would be a twin.
        at = {p.indices.get(name) for p in picks if not p.follow}
        chosen = _choose_values(
            self, f"Apply to {name}", [(i, axis.label_at(i), i not in at) for i in steps]
        )
        if chosen:
            self.fan_out(keys, name, chosen)

    def fan_out(self, keys: Sequence[int], name: str, steps: Sequence[int]) -> int:
        """For each pick of series ``keys``, a series pinned at each of ``steps`` of
        axis ``name``, in styles of their own. Returns how many reads were started."""
        started = 0
        for pick in self._picks_of(keys):
            layer = QgsProject.instance().mapLayer(pick.layer_id)
            axis, _steps = self._axis_info(pick, name)
            if layer is None or axis is None:
                continue
            for step in steps:
                if 0 <= step < axis.size and self.pick(
                    layer,
                    pick.axis,
                    pick.point,
                    crs=layer.crs(),
                    variable=pick.variable,
                    indices={**pick.indices, name: int(step)},
                    follow=False,
                    suffix=f"{name}={axis.labels[step] if step < len(axis.labels) else step}",
                ):
                    started += 1
        return started

    def _on_row_entered(self, item: QTreeWidgetItem, _column: int) -> None:
        self._emphasise(item.data(0, Qt.ItemDataRole.UserRole))

    def eventFilter(self, watched, event) -> bool:
        if watched is self._list.viewport() and event.type() == QEvent.Type.Leave:
            self._emphasise(None)
        return super().eventFilter(watched, event)

    def _emphasise(self, keys: int | Iterable[int] | None) -> None:
        """Draw these series larger in the plot, and their pixels' markers on the map."""
        if keys is None:
            keys = ()
        elif isinstance(keys, int):
            keys = (keys,)
        wanted = {k for k in keys if k in self._series}
        self._plot.set_emphasis(wanted)
        for pick in self._picks:
            if pick.marker is not None:
                lifted = any(k in wanted for k in pick.keys)
                self._resize_marker(pick, MARKER_SIZE_EMPHASISED if lifted else MARKER_SIZE)

    def _resize_marker(self, pick: _Pick, size: int) -> None:
        """Give the pick's marker ``size``, as a new item.

        Resizing in place leaves the pixels of the larger symbol on the canvas:
        ``setIconSize`` does not tell the scene the item's bounds changed, and Python
        cannot call ``prepareGeometryChange``. Removing an item does repaint the area
        it covered, so the marker is replaced instead.
        """
        if pick.marker is None or self._canvas is None or pick.marker_size == size:
            return
        self._drop_marker(pick)
        self._make_marker(pick, size)

    def _style_marker(self, pick: _Pick) -> None:
        """Shape and colour of the pick's marker: those of its first line."""
        first = next((self._series[k].plot for k in pick.keys if k in self._series), None)
        if pick.marker is None or first is None or self._canvas is None:
            return
        pick.marker.setIconType(_VERTEX_ICONS[first.marker])
        pick.marker.setFillColor(series_colour(first.slot, is_dark(self._canvas)))
        pick.marker.update()

    def _place_marker(self, pick: _Pick) -> None:
        if pick.marker is None or self._canvas is None:
            return
        target = self._canvas.mapSettings().destinationCrs()
        point = pick.point
        if target.isValid() and pick.crs.isValid() and target != pick.crs:
            try:
                point = QgsCoordinateTransform(pick.crs, target, QgsProject.instance()).transform(
                    point
                )
            except Exception:
                pick.marker.hide()
                return
        pick.marker.setCenter(point)
        pick.marker.show()

    def _place_markers(self) -> None:
        for pick in self._picks:
            self._place_marker(pick)

    def _drop_marker(self, pick: _Pick) -> None:
        if pick.marker is not None and self._canvas is not None:
            self._canvas.scene().removeItem(pick.marker)
        pick.marker = None

    # ------------------------------------------------------------- removing
    def remove(self, keys: Sequence[int]) -> None:
        self._remove(keys)
        self._changed()

    def _remove(self, keys: Sequence[int]) -> None:
        for key in keys:
            series = self._series.pop(key, None)
            if series is None:
                continue
            pick = series.pick
            if key in pick.keys:
                pick.keys.remove(key)
            if not pick.keys:
                self._drop_marker(pick)
                self._picks.remove(pick)
                update = self._updates.pop(pick.number, None)
                if update is not None:
                    update[0].cancel()
        self._sync_axes()
        self._rebuild_list()
        self._refresh_plot()
        # What was singled out may be gone; the rest stays so.
        self._emphasise(self._plot.emphasis())

    def add_remove_action(self, menu: QMenu, point: QgsPointXY, icon: QIcon | None = None):
        """Add *Remove Series* to ``menu`` if ``point`` (canvas CRS) is on a marker.

        Returns the action, or None. It removes every line of that pick and its marker.
        """
        pick = self.pick_under(point)
        if pick is None:
            return None
        text = f"{PLUGIN_NAME}: Remove Series #{pick.number} ({pick.layer_name})"
        action = menu.addAction(icon, text) if icon is not None else menu.addAction(text)
        keys = list(pick.keys)
        action.triggered.connect(lambda _=False: self.remove(keys))
        return action

    def remove_selected(self) -> None:
        self.remove([item.data(0, Qt.ItemDataRole.UserRole) for item in self._list.selectedItems()])

    def clear(self) -> None:
        self.remove(list(self._series))

    def teardown(self) -> None:
        self._torn_down = True
        for task in list(self._tasks.values()):
            task.cancel()
        self._tasks.clear()
        self._task_layers.clear()
        self._follow_timer.stop()
        for task, _indices in list(self._updates.values()):
            task.cancel()
        self._updates.clear()
        with contextlib.suppress(TypeError, RuntimeError):
            QgsProject.instance().layerWillBeRemoved.disconnect(self._on_layer_removed)
            QgsProject.instance().writeProject.disconnect(self._on_project_write)
            QgsProject.instance().readProject.disconnect(self._on_project_read)
            QgsProject.instance().layersAdded.disconnect(self._on_layers_added)
            QgsProject.instance().cleared.disconnect(self._forget_pending)
        for number in list(self._slow_notices):
            self._close_slow(number)
        for pick in self._picks:
            self._drop_marker(pick)
        self._picks.clear()
        self._series.clear()
        if self._canvas is not None:
            with contextlib.suppress(TypeError):
                self._canvas.destinationCrsChanged.disconnect(self._place_markers)
            with contextlib.suppress(TypeError):
                self._canvas.xyCoordinates.disconnect(self._on_canvas_move)

    # -------------------------------------------------------------- showing
    def _axes_in_use(self) -> list[str]:
        seen: dict[str, None] = {}
        for series in self._series.values():
            seen.setdefault(series.pick.axis, None)
        return list(seen)

    def _sync_axes(self, select: str | None = None) -> None:
        current = select or self.current_axis()
        axes = self._axes_in_use()
        self._axis_combo.blockSignals(True)
        self._axis_combo.clear()
        for name in axes:
            count = sum(1 for s in self._series.values() if s.pick.axis == name)
            self._axis_combo.addItem(f"{name} ({count})", name)
        index = self._axis_combo.findData(current)
        self._axis_combo.setCurrentIndex(index if index >= 0 else 0)
        self._axis_combo.blockSignals(False)
        self._axis_combo.setEnabled(len(axes) > 1)

    def _rebuild_list(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        dark = is_dark(self._list)
        for series in self._series.values():
            profile = series.profile
            item = QTreeWidgetItem([series.plot.label, *self._row_texts(series)])
            item.setData(0, Qt.ItemDataRole.UserRole, series.key)
            item.setFlags(
                item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable
            )
            item.setCheckState(
                0, Qt.CheckState.Checked if series.plot.visible else Qt.CheckState.Unchecked
            )
            item.setIcon(0, _swatch(series.plot, dark))
            item.setToolTip(
                0,
                f"{profile.variable} along {series.pick.axis}, pixel centre "
                f"{profile.x:.6g}, {profile.y:.6g} in the layer's CRS",
            )
            self._list.addTopLevelItem(item)
        for column in range(self._list.columnCount()):
            self._list.resizeColumnToContents(column)
        self._list.blockSignals(False)

    def _row_texts(self, series: _Series) -> list[str]:
        """The Pixel, Slice and Valid cells of a series' row."""
        profile = series.profile
        held = _held_text(profile.fixed, profile.fixed_labels)
        if held and series.pick.follow:
            held += FOLLOW_MARK
        return [
            f"({profile.col}, {profile.row})",
            held or "–",
            f"{profile.valid_count}/{len(profile.values)}",
        ]

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        series = self._series.get(item.data(0, Qt.ItemDataRole.UserRole))
        if series is None or column != 0:
            return
        # One signal for the checkbox and for the name: told apart by what changed.
        name = item.text(0).strip() or series.default_label
        changed = name != series.plot.label
        if changed:
            series.plot.label = name
            self._list.blockSignals(True)
            item.setText(0, name)  # an emptied name is back to the default
            self._list.blockSignals(False)
        shown = item.checkState(0) == Qt.CheckState.Checked
        changed = changed or shown != series.plot.visible
        series.plot.visible = shown
        self._refresh_plot(keep_view=True)
        if changed:
            self._changed()

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 0:
            self._list.editItem(item, 0)

    def rename(self, key: int, name: str) -> None:
        """Name series ``key``; an empty name restores the one it was picked with."""
        series = self._series.get(key)
        if series is None:
            return
        series.plot.label = name.strip() or series.default_label
        self._rebuild_list()
        self._refresh_plot(keep_view=True)
        self._changed()

    def _rename_current(self) -> None:
        item = self._list.currentItem()
        if item is not None:
            self._list.editItem(item, 0)

    def _refresh_plot(self, *_args, keep_view: bool = False) -> None:
        axis = self.current_axis()
        shown = [s for s in self._series.values() if s.pick.axis == axis]
        # Greyed out, not hidden: a series along another axis waits in the list.
        # Without blocking, each change re-enters through itemChanged.
        self._list.blockSignals(True)
        for i in range(self._list.topLevelItemCount()):
            item = self._list.topLevelItem(i)
            series = self._series.get(item.data(0, Qt.ItemDataRole.UserRole))
            item.setDisabled(series is None or series.pick.axis != axis)
        self._list.blockSignals(False)
        if not shown:
            self._plot.set_series([], "number")
            return
        scale: AxisScale = shown[0].profile.scale
        self._plot.set_series(
            [s.plot for s in shown],
            scale.kind,
            x_title="" if scale.kind == "time" else axis or "",
            y_title=_y_title([s.profile for s in shown if s.plot.visible]),
            keep_view=keep_view,
        )

    def _update_status(self) -> None:
        pending = len(self._tasks)
        self._status.setText(f"Reading {pending}…" if pending else "")

    def _say(self, text: str, error: bool) -> bool:
        self.message.emit(text, error)
        return False

    # -------------------------------------------------------------- export
    def rows(self) -> list[list[str]]:
        """Every series as long-format rows, with a header row first."""
        out = [
            [
                "series",
                "layer",
                "variable",
                "x",
                "y",
                "col",
                "row",
                "held_at",
                "axis",
                "index",
                "label",
                "value",
            ]
        ]
        for series in self._series.values():
            p = series.profile
            for index, value in enumerate(p.values):
                out.append(
                    [
                        series.plot.label,
                        series.pick.layer_name,
                        p.variable,
                        repr(p.x),
                        repr(p.y),
                        str(p.col),
                        str(p.row),
                        _held_text(p.fixed),
                        series.pick.axis,
                        str(index),
                        p.scale.labels[index],
                        "" if value != value else repr(float(value)),
                    ]
                )
        return out

    def values_text(self, delimiter: str = "\t") -> str:
        buffer = io.StringIO()
        csv.writer(buffer, delimiter=delimiter, lineterminator="\n").writerows(self.rows())
        return buffer.getvalue()

    def copy_values(self) -> None:
        if self._series:
            QGuiApplication.clipboard().setText(self.values_text("\t"))

    def save_csv(self) -> None:
        if not self._series:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Timeseries", "timeseries.csv", "CSV (*.csv)"
        )
        if path:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                handle.write(self.values_text(","))

    def save_image(self) -> None:
        if not self._series:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Plot", "timeseries.png", "PNG (*.png)")
        if path:
            self._plot.grab().save(path)


def _choose_values(
    parent: QWidget, title: str, values: Sequence[tuple[int, str, bool]]
) -> list[int]:
    """A checklist of ``(step, label, ticked)``; the steps ticked, or [] if cancelled."""
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Add a series for each value ticked:", dialog))
    listing = QListWidget(dialog)
    for step, label, ticked in values:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, step)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
        listing.addItem(item)
    layout.addWidget(listing)
    buttons = QDialogButtonBox(
        QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, dialog
    )
    everything = buttons.addButton("All", QDialogButtonBox.ButtonRole.ActionRole)
    nothing = buttons.addButton("None", QDialogButtonBox.ButtonRole.ActionRole)

    def tick_all(state: Qt.CheckState) -> None:
        for row in range(listing.count()):
            listing.item(row).setCheckState(state)

    everything.clicked.connect(lambda _=False: tick_all(Qt.CheckState.Checked))
    nothing.clicked.connect(lambda _=False: tick_all(Qt.CheckState.Unchecked))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if not dialog.exec():
        return []
    return [
        int(listing.item(row).data(Qt.ItemDataRole.UserRole))
        for row in range(listing.count())
        if listing.item(row).checkState() == Qt.CheckState.Checked
    ]


def _y_title(profiles: Sequence[PixelProfile]) -> str:
    """The variable and its units, when every series shown shares them."""
    names = {p.variable for p in profiles}
    units = {p.units for p in profiles}
    unit = next(iter(units)) if len(units) == 1 else None
    name = next(iter(names)) if len(names) == 1 else ""
    if unit and unit != "1":
        return f"{name} ({unit})" if name else unit
    return name


def _palette_icon(key: str, dark: bool = False) -> QIcon:
    """A strip of the palette's first colours, for the *Style* menu."""
    colours = PALETTES[key].colours[:8]
    width = 9
    pixmap = QPixmap(width * len(colours), 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    for i, (light, dark_hex) in enumerate(colours):
        painter.fillRect(i * width, 0, width, 12, QColor(dark_hex if dark else light))
    painter.end()
    return QIcon(pixmap)


def _swatch(series: PlotSeries, dark: bool) -> QIcon:
    pixmap = QPixmap(14, 14)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(series_colour(series.slot, dark))
    draw_marker(painter, series.marker, QPointF(7, 7), 11)
    painter.end()
    return QIcon(pixmap)


# -------------------------------------------------------------------- map tool
class ProfileMapTool(QgsMapToolEmitPoint):
    """Left click adds the pixel under the cursor; right click offers the menu."""

    def __init__(self, canvas, dock: ProfileDock):
        super().__init__(canvas)
        self._dock = dock
        self.setCursor(Qt.CursorShape.CrossCursor)

    def flags(self):
        return super().flags() | QgsMapToolEmitPoint.ShowContextMenu

    def canvasReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dock.pick_at(event.mapPoint())
