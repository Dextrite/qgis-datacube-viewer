"""One slider per non-spatial axis, in a dock panel of its own.

A datacube layer is a 2-D window onto an N-D array, and the indices that pick the
window (``time=7``, ``band=2``) are the thing a user most wants to move. Putting
them behind a modal dialog makes that a transaction; putting them on sliders makes
it exploration, which is the whole point of having the cube.

Why a dock of its own rather than a page in the Layer Styling panel: picking a slice
is not styling. The styling panel is where you go to change how values are drawn, it
is modal in feel (open it, adjust, move on), and burying a scrubber behind its icon
strip makes the cube's most-used control the hardest one to reach. A dock can be
left open beside the map for a whole session, remembers its position and size, and
can be tabbed next to Layers — which is what scrubbing through time wants to be.
``QgsLayerTreeEmbeddedWidgetProvider`` remains the right home for a *single* summary
slider on the layer row itself; it is not the right home for four.

The dock follows the selected layer, so it reads as a property of "the current
layer" without the user having to re-point it.

Three things make the scrubbing feel like a slider rather than a reload:

* **The block cache is index-aware.** ``DatasetReader`` keys decoded windows on the
  axis indices (see ``core.reader._read_source``), so moving back to a slice that
  was already on screen is a cache hit. That is why :meth:`AxisScrubber._apply`
  calls only ``triggerRepaint()`` and never ``reloadData()`` — a reload would drop
  exactly the cache that makes scrubbing cheap, and nothing about an index change
  invalidates the store handle.
* **Reads are debounced.** Dragging a slider emits a value per pixel of travel.
  Labels follow every one of those, but the repaint waits for :data:`DEBOUNCE_MS`
  of quiet, so a drag across 50 steps reads one slice and not fifty. Releasing the
  handle or clicking a step button applies at once.
* **Chunking is surfaced, not hidden.** An axis chunked in groups of N makes every
  step that crosses a group boundary decode N slices. The user cannot fix that, but
  being told is the difference between "this plugin is slow" and "this store is
  chunked for time series, not for browsing".
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping, Sequence
from dataclasses import replace

from qgis.core import QgsMapLayer, QgsRasterLayer, QgsSettings
from qgis.gui import QgsDockWidget
from qgis.PyQt.QtCore import Qt, QTimer, pyqtSignal
from qgis.PyQt.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QSizePolicy,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core import AxisInfo, DatacubeError, DatasetInfo, nearest_step
from ..core.dates import steps_by_day
from ..core.search import SearchEntry, axis_entries, variable_entry
from ..layeruri import (
    INDEX_PROPERTY,
    PROVIDER_KEY,
    RESTRETCH_PROPERTY,
    encode_indices,
)
from ..provider.context import axes_for_bands
from ..provider.statistics import (
    apply_stretch,
    current_stretch,
    fit_to_cube,
    has_auto_limits,
    layer_method,
    range_info,
    slice_ranges,
    stretch_is_effective,
)
from .attribute_panel import AttributePanel
from .calendar_popup import CalendarButton
from .cube_slider import CubeSlider
from .search import FuzzySearchBox
from .version_panel import REF_SWITCHES, VersionPanel

#: Quiet period before a slider change turns into a read. Long enough that a sweep
#: across an axis is one read, short enough to feel like a direct response to the
#: handle. While the handle is dragged with "Redraw while dragging" on, it is also
#: the shortest time between two reads.
DEBOUNCE_MS = 180

#: How long a background colour range fit runs before the panel shows its progress
#: bar, so a quick one never flashes one up.
FIT_PROGRESS_DELAY_S = 1.0
#: How often the bar is updated while it is up.
FIT_PROGRESS_POLL_MS = 200


#: Overview size for the restretch sample. Deliberately small: this is recomputed
#: on every slice change, and a stretch is a display decision, not a measurement.
#: QGIS's own statistics default to "Estimated" for the same reason.
STRETCH_SAMPLE = 256

#: Dock title. Shown in View → Panels, so it carries the plugin's prefix.
PANEL_TITLE = "Datacube Viewer"

#: Stable, unique key QGIS stores the dock's visibility, position and size under.
#: Never shown to the user; changing it would silently reset their layout, so it
#: does not track PANEL_TITLE. Same reasoning as ``plugin.TOOLBAR_OBJECT_NAME``.
DOCK_OBJECT_NAME = "DatacubeViewerDock"

#: QgsSettings key for "open the dock when a cube is added from the Add Datacube
#: Layer dialog". The dialog's checkbox writes it, the plugin reads it on each add.
AUTO_OPEN_KEY = "plugins/datacube_viewer/auto_open_panel"


def opens_automatically() -> bool:
    """Whether adding a cube from the dialog should open the dock. On by default.

    On, because the sliders are the reason to load a cube rather than a GeoTIFF, and
    a toolbar button that has to be found first hides them from exactly the user who
    does not yet know they exist.
    """
    return bool(QgsSettings().value(AUTO_OPEN_KEY, True, type=bool))


def set_opens_automatically(enabled: bool) -> None:
    QgsSettings().setValue(AUTO_OPEN_KEY, bool(enabled))


#: Settings key: whether "Redraw while dragging" starts ticked.
LIVE_REDRAW_KEY = "plugins/datacube_viewer/live_redraw"


def redraws_while_dragging() -> bool:
    """Whether the sidebar starts out redrawing during a drag. On by default.

    On, because watching the data change under the handle is what a slider is for.
    Off suits a slow store, where every redraw on the way past is a remote read the
    user is not going to look at.
    """
    return bool(QgsSettings().value(LIVE_REDRAW_KEY, True, type=bool))


def set_redraws_while_dragging(enabled: bool) -> None:
    QgsSettings().setValue(LIVE_REDRAW_KEY, bool(enabled))


def is_datacube_layer(layer: QgsMapLayer | None) -> bool:
    """Whether this is one of our raster layers, with a provider we can talk to.

    The ``setIndices`` check is not paranoia about the provider's identity — it is
    about the Plugin Reloader. Reloading re-imports the plugin's modules, so the
    dock is built from new code, but a layer that was already on the map keeps the
    provider *instance* it was built with (only ``_create_provider`` resolves the
    class lazily, and that runs per new layer). Driving such a layer would reach for
    a method its provider predates. Declining instead means a stale layer quietly
    shows the "no cube selected" message until it is re-added, rather than raising
    ``AttributeError`` out of a C++ call during a repaint.
    """
    if not (
        isinstance(layer, QgsRasterLayer)
        and layer.isValid()
        and layer.providerType() == PROVIDER_KEY
    ):
        return False
    provider = layer.dataProvider()
    return provider is not None and hasattr(provider, "setIndices")


def has_axes_to_scrub(layer: QgsMapLayer | None) -> bool:
    """Whether the dock would show at least one slider for ``layer``.

    The same axes :class:`AxisScrubber` builds its rows from, so "open the dock for
    this layer" and "the dock has something to show" cannot disagree.
    """
    if not is_datacube_layer(layer):
        return False
    context = getattr(layer.dataProvider(), "context", None)
    if context is None:
        return False
    return bool(axes_for_bands(context.dataset, tuple(context.view().bands)))


def axis_chunk_length(dataset: DatasetInfo, axis: AxisInfo) -> int:
    """How many slices along ``axis`` share a chunk, over the bands at base level.

    The maximum across bands rather than the minimum: the cost of a step is set by
    the most coarsely chunked band being rendered, not the cheapest. 1 means every
    slice is independently addressable, which is the ideal for browsing.
    """
    lengths = []
    for variable in dataset.base.variables.values():
        position = variable.axis_index(axis.name)
        if position is not None and position < len(variable.chunks):
            lengths.append(int(variable.chunks[position]))
    return max(lengths) if lengths else 1


def should_restretch(layer: QgsRasterLayer) -> bool:
    """Whether moving the slider should recompute this layer's stretch.

    Defaults to :func:`has_auto_limits`, so a custom range is left alone and a
    derived one follows the data -- which is what the user asked for and needs no
    setting. :data:`RESTRETCH_PROPERTY` overrides it per layer, for the one case the
    default gets wrong: holding a derived stretch still *on purpose*, so slices stay
    visually comparable while scrubbing.
    """
    override = layer.customProperty(RESTRETCH_PROPERTY, "")
    if str(override) != "":
        return str(override).lower() in {"1", "true", "yes"}
    return has_auto_limits(layer)


class AxisSliderRow:
    """The widgets for one axis, laid out across two rows of a grid.

    Not a ``QWidget`` subclass on purpose: the labels of every axis should share
    column widths so the sliders line up vertically, and that only happens if they
    all live in the same ``QGridLayout`` rather than in a nested layout each.
    """

    def __init__(
        self,
        axis: AxisInfo,
        chunk_length: int,
        grid: QGridLayout,
        row: int,
        steps: Sequence[int] | None = None,
    ):
        self.axis = axis
        self.chunk_length = chunk_length
        #: The indices the slider visits, in order: the layer's subset of the
        #: axis, or all of it. The slider's own value is a position in here.
        self.steps = tuple(steps) if steps is not None else tuple(range(axis.size))
        count = len(self.steps)

        name = QLabel(f"<b>{axis.name}</b>")
        name.setToolTip(self._axis_tooltip())

        self.previous = QToolButton()
        self.previous.setArrowType(Qt.ArrowType.LeftArrow)
        self.previous.setAutoRepeat(True)
        self.previous.setToolTip(f"Previous {axis.name} slice")

        self.slider = CubeSlider()
        self.slider.setRange(0, max(count - 1, 0))
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(count // 10, 1))
        self.slider.setEnabled(count > 1)
        self.slider.setToolTip(self._axis_tooltip())
        # Ticks only while they stay readable; a 4000-step time axis drawn with
        # ticks is a grey smear that hides the handle.
        if 2 <= count <= 40:
            self.slider.setTickPosition(QSlider.TickPosition.TicksBelow)
            self.slider.setTickInterval(1)

        self.next = QToolButton()
        self.next.setArrowType(Qt.ArrowType.RightArrow)
        self.next.setAutoRepeat(True)
        self.next.setToolTip(f"Next {axis.name} slice")

        self.value = QLabel()
        self.value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.position = QLabel()
        self.position.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.position.setEnabled(False)  # greyed: secondary to the label

        grid.addWidget(name, row, 0)
        grid.addWidget(self.value, row, 1)
        grid.addWidget(self.position, row, 2)
        grid.addWidget(self.previous, row + 1, 0)
        grid.addWidget(self.slider, row + 1, 1)
        grid.addWidget(self.next, row + 1, 2)

    @property
    def is_subset(self) -> bool:
        return len(self.steps) < self.axis.size

    def _axis_tooltip(self) -> str:
        bits = [f"{self.axis.size} slice(s) along {self.axis.name}"]
        if self.is_subset:
            bits[0] += f", {len(self.steps)} of them in this layer's subset"
        if self.axis.units:
            bits.append(f"units: {self.axis.units}")
        if self.axis.calendar:
            bits.append(f"calendar: {self.axis.calendar}")
        if self.chunk_length > 1:
            bits.append(
                f"chunked {self.chunk_length} slices deep, so a step that crosses a "
                f"chunk boundary decodes {self.chunk_length} slices"
            )
        bits.append(
            "Ctrl+drag: fine, a few pixels per slice (how many is set in "
            "Settings → Options → Datacube Viewer)"
        )
        return "\n".join(bits)

    def index(self) -> int:
        """The index along the axis the handle is on (not its position in the subset)."""
        if not self.steps:
            return 0
        return self.steps[max(0, min(int(self.slider.value()), len(self.steps) - 1))]

    def set_index(self, index: int) -> None:
        """Put the handle on ``index``, or on the nearest step of the subset to it."""
        if self.steps:
            self.slider.setValue(self.steps.index(nearest_step(self.steps, int(index))))

    def step(self, delta: int) -> None:
        """Move the handle ``delta`` steps along the subset, stopping at its ends."""
        self.slider.setValue(self.slider.value() + delta)

    def refresh_labels(self) -> None:
        index = self.index()
        position = int(self.slider.value())
        self.value.setText(self.axis.label_at(index))
        self.value.setToolTip(self.axis.label_at(index))
        self.position.setText(f"{position + 1} / {len(self.steps)}")
        if self.is_subset:
            self.position.setToolTip(f"Subset of {len(self.steps)} of {self.axis.size} steps")
        self.previous.setEnabled(position > 0)
        self.next.setEnabled(position < len(self.steps) - 1)


class AxisScrubber(QWidget):
    """Sliders for whichever layer it is pointed at. Retargeted with :meth:`set_layer`.

    Separate from the dock so the thing with the behaviour in it can be built and
    driven without a ``QgsDockWidget`` or a running QGIS main window — which is what
    the tests do, and what any other host for these sliders (a Layer Properties tab,
    an embedded widget on the layer row) would reuse.
    """

    #: A variable was picked in the search box: the dock finds or adds its layer.
    variablePicked = pyqtSignal(str)
    #: The layer moved to another slice (the layer is the argument).
    sliceChanged = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None, stretch=None):
        super().__init__(parent)
        self._layer: QgsRasterLayer | None = None
        self._provider = None
        #: The plugin's ``gui.stretch_tasks.StretchService``, which fits ranges in
        #: the background and checks for clipping. Without one (a bare widget, as
        #: in tests) the cube range is computed on the spot.
        self._stretch = stretch
        if stretch is not None:
            stretch.rangeChanged.connect(self._on_stretch_news)
            stretch.fitStarted.connect(self._on_stretch_news)
            stretch.clippingChanged.connect(self._on_stretch_news)
        self._rows: list[AxisSliderRow] = []
        #: Set while code (not the user) is moving a slider, so the change does not
        #: come straight back as a read.
        self._loading = False

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(DEBOUNCE_MS)
        self._debounce.timeout.connect(self._apply)

        self._outer = QVBoxLayout(self)
        self._heading = QLabel()
        self._heading.setWordWrap(True)
        self._outer.addWidget(self._heading)
        self._search = FuzzySearchBox("Search dates, axis values, variables…", self)
        self._search.setToolTip(
            "\n".join(
                (
                    "Jump to a slice or a variable by typing part of it:",
                    "2025-03, sensor amsr, soil moist. Enter takes the best match.",
                    "",
                    "A variable selects its layer, or adds it next to this one with",
                    "the same slice if it is not on the map yet.",
                )
            )
        )
        self._search.picked.connect(self._on_search_picked)
        #: Opens a calendar of the first time axis, to jump to a day by clicking it.
        self._calendar = CalendarButton(self)
        self._calendar.dayPicked.connect(self._on_day_picked)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self._search, 1)
        top.addWidget(self._calendar)
        self._outer.addLayout(top)
        #: Rebuilt per layer; everything axis-specific lives inside it, so that
        #: retargeting is one widget swap rather than a hunt for stale children.
        self._body: QWidget | None = None
        self._live = QCheckBox("Redraw while dragging")
        self._live.setChecked(redraws_while_dragging())
        self._live.setToolTip(
            "\n".join(
                (
                    "On: the map follows the slider handle while it is dragged.",
                    "",
                    "Off: the map is redrawn once, when the handle is let go. For a",
                    "slow or remote store, where every slice on the way past is a read.",
                    "",
                    "The default is set in Settings → Options → Datacube Viewer.",
                )
            )
        )
        self._outer.addWidget(self._live)
        self._restretch = QCheckBox("Rescale colours to each slice")
        self._restretch.setToolTip(
            "\n".join(
                (
                    "On: the layer's min/max is recomputed for every slice, using the",
                    "algorithm the layer already uses (min/max, std dev or cumulative cut).",
                    "",
                    "Off: the stretch stays put, so slices stay visually comparable.",
                    "",
                    "Starts off for a layer whose range you typed in yourself, and on for",
                    "one QGIS derived, which is what Layer Properties already records.",
                )
            )
        )
        self._restretch.toggled.connect(self._on_restretch_toggled)
        self._outer.addWidget(self._restretch)

        # The way back. Unticking the box above freezes the range where it is,
        # which is useful but is not the same as returning to the range the layer
        # loaded with -- by then the per-slice ranges have overwritten it.
        self._fit_cube = QToolButton()
        self._fit_cube.setText("Rescale colours to whole cube")
        self._fit_cube.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self._fit_cube.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self._fit_cube.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._fit_cube.setToolTip(
            "\n".join(
                (
                    "Recompute the range over the whole cube and fix it there, which is",
                    "what the layer loaded with. Also turns off per-slice rescaling,",
                    "since that would overwrite it on the next move.",
                    "",
                    "Exact while the cube fits the budget in Settings → Options →",
                    "Datacube Viewer, read from evenly spread slices past it. The arrow",
                    "offers a full scan of every slice instead.",
                    "",
                    "Recomputed rather than remembered, so it follows a snapshot switch.",
                )
            )
        )
        self._fit_cube.clicked.connect(lambda _=False: self._on_fit_cube())
        menu = QMenu(self._fit_cube)
        full = menu.addAction("Full scan of every slice (exact, may take long)")
        full.triggered.connect(lambda _=False: self._on_fit_cube(full_scan=True))
        self._fit_cube.setMenu(menu)
        self._outer.addWidget(self._fit_cube)

        # The background fit of the selected layer, once it has kept the user
        # waiting for FIT_PROGRESS_DELAY_S. Polled: see StretchService.fit_status.
        self._fit_progress = QProgressBar()
        self._fit_progress.setFormat("Computing the colour range… %p%")
        self._fit_progress.setToolTip("Runs in the background; the QGIS task bar can cancel it.")
        self._fit_progress.setVisible(False)
        self._outer.addWidget(self._fit_progress)
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(FIT_PROGRESS_POLL_MS)
        self._progress_timer.timeout.connect(self._update_fit_progress)

        self._status = QLabel()
        self._status.setWordWrap(True)
        self._outer.addWidget(self._status)
        self._outer.addStretch(1)

        self.set_layer(None)

    # ---------------------------------------------------------------- targeting
    def layer(self) -> QgsRasterLayer | None:
        """The layer being driven, or None when the selection is not a cube."""
        return self._layer

    def set_layer(self, layer: QgsMapLayer | None) -> None:
        """Point the sliders at ``layer``, or at nothing.

        Always rebuilds rather than short-circuiting when the layer is unchanged: a
        snapshot switch can change the axes underneath us, and rebuilding a handful
        of widgets is nothing next to the store read we are *not* doing.
        """
        self._debounce.stop()
        self._rows = []
        if self._body is not None:
            # setParent(None) before deleteLater so the layout stops accounting for
            # it immediately; otherwise the new body lands below a gap that only
            # closes on the next pass of the event loop.
            self._body.setParent(None)
            self._body.deleteLater()
            self._body = None

        self._layer = layer if is_datacube_layer(layer) else None
        self._provider = self._layer.dataProvider() if self._layer is not None else None

        self._search.setVisible(self._layer is not None)
        self._calendar.setVisible(False)
        if self._layer is None:
            self._search.set_entries([])
            self._heading.setText("<i>No datacube layer selected.</i>")
            self._status.setText("Select a datacube layer in the Layers panel to scrub its axes.")
            self._live.setVisible(False)
            self._restretch.setVisible(False)
            self._fit_cube.setVisible(False)
            self._update_fit_progress()
            return

        self._body = QWidget(self)
        grid = QGridLayout(self._body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        self._outer.insertWidget(2, self._body)

        dataset = self._dataset()
        for position, axis in enumerate(axes_for_bands(dataset, self._bands())):
            if position:
                line = QFrame()
                line.setFrameShape(QFrame.Shape.HLine)
                line.setFrameShadow(QFrame.Shadow.Sunken)
                grid.addWidget(line, position * 3 - 1, 0, 1, 3)
            row = AxisSliderRow(
                axis, axis_chunk_length(dataset, axis), grid, position * 3, self._steps(axis)
            )
            row.slider.valueChanged.connect(self._on_slider_moved)
            # Releasing the handle, or a click on a step button, is an unambiguous
            # "I mean this one" — no reason to make the user wait out the debounce.
            row.slider.sliderReleased.connect(self._apply_now)
            row.previous.clicked.connect(lambda _=False, r=row: self._step(r, -1))
            row.next.clicked.connect(lambda _=False, r=row: self._step(r, +1))
            self._rows.append(row)

        # The checkbox is settled *before* _load_from_layer, because _describe reads
        # it to say whether the stretch is fixed or per-slice. Reversed, the readout
        # describes the previously selected layer.
        #
        # Reflect the layer rather than remember the widget: the checkbox follows the
        # selection like everything else here, and its default is the layer's own
        # min/max origin.
        self._loading = True
        try:
            self._restretch.setChecked(should_restretch(self._layer))
        finally:
            self._loading = False
        # Nothing to scrub means nothing to rescale on, and no cube to span.
        self._live.setVisible(bool(self._rows))
        self._restretch.setVisible(bool(self._rows))
        self._fit_cube.setVisible(bool(self._rows))

        self._load_from_layer()
        self._search.set_entries(self._search_entries())
        self._update_calendar()
        self._update_fit_progress()

        if not self._rows:
            bands = self._bands()
            what = ", ".join(bands) if bands else "This dataset"
            self._status.setText(
                f"{what} has no non-spatial dimensions — there is only one slice to show."
            )

    def live_redraw_box(self) -> QCheckBox:
        return self._live

    def search_box(self) -> FuzzySearchBox:
        return self._search

    def _search_entries(self) -> list[SearchEntry]:
        """The layer's axis values, then its dataset's variables, in that order.

        Axis values first: with a layer selected, a slice of it is what is most
        often wanted. Only the axes this layer has, as on the sliders. Variables come
        from the un-narrowed dataset on the store so bands native to finer or coarser
        levels are all reachable from any layer.
        """
        entries: list[SearchEntry] = []
        for row in self._rows:
            labels = [row.axis.label_at(i) for i in row.steps]
            entries += axis_entries(row.axis.name, labels, row.steps)
        context = self._provider.context
        full = context.store.dataset(context.dataset.path) or context.dataset
        for name in full.all_variable_names:
            info = full.variable_info(name)
            entries.append(variable_entry(name, info.long_name if info is not None else ""))
        return entries

    def _on_search_picked(self, entry: SearchEntry) -> None:
        if entry.kind == "variable":
            self.variablePicked.emit(entry.name)
            return
        row = next((r for r in self._rows if r.axis.name == entry.name), None)
        if row is None:
            return
        self._loading = True
        try:
            row.set_index(entry.index)
        finally:
            self._loading = False
        row.refresh_labels()
        self._apply_now()

    def calendar_button(self) -> CalendarButton:
        return self._calendar

    def _time_row(self) -> AxisSliderRow | None:
        """The first time axis that has dates on it, which the calendar shows."""
        return next(
            (r for r in self._rows if r.axis.is_time and steps_by_day(r.axis, r.steps)), None
        )

    def _update_calendar(self) -> None:
        row = self._time_row()
        self._calendar.setVisible(row is not None)
        if row is not None:
            self._calendar.set_days(list(steps_by_day(row.axis, row.steps)), self._current_day(row))

    def _current_day(self, row: AxisSliderRow):
        for day, indices in steps_by_day(row.axis, row.steps).items():
            if row.index() in indices:
                return day
        return None

    def _follow_calendar(self) -> None:
        """Keep the calendar's marked day on the slider's."""
        row = self._time_row()
        day = self._current_day(row) if row is not None else None
        if day is not None:
            self._calendar.show_day(day)

    def _on_day_picked(self, day) -> None:
        row = self._time_row()
        if row is None:
            return
        indices = steps_by_day(row.axis, row.steps).get(day)
        if not indices:
            return
        # Several slices on one day: stay if the layer is on it already, else the first.
        index = row.index() if row.index() in indices else indices[0]
        self._loading = True
        try:
            row.set_index(index)
        finally:
            self._loading = False
        row.refresh_labels()
        self._apply_now()

    def _on_restretch_toggled(self, checked: bool) -> None:
        if self._loading or self._layer is None:
            return
        self._layer.setCustomProperty(RESTRETCH_PROPERTY, "1" if checked else "0")
        # Turning it on should fix the slice already on screen, not just the next
        # one -- otherwise the control looks like it did nothing.
        complaint = self._restretch_now() if checked else ""
        self._describe()
        if complaint:
            self._status.setText(complaint)
        self._layer.triggerRepaint()

    def _on_fit_cube(self, full_scan: bool = False) -> None:
        """Go back to a range computed over the whole cube."""
        if self._layer is None:
            return
        # Turned off first, and quietly: with per-slice rescaling on, the range this
        # is about to set would be replaced on the very next slider move.
        self._loading = True
        try:
            self._restretch.setChecked(False)
        finally:
            self._loading = False
        self._layer.setCustomProperty(RESTRETCH_PROPERTY, "0")

        if self._stretch is not None:
            if self._stretch.fit(self._layer, full_scan):
                self._describe()
            else:
                self._status.setText("Could not read enough of the cube to rescale.")
            return

        complaint = ""
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            if not fit_to_cube(self._layer, full_scan):
                complaint = "Could not read enough of the cube to rescale."
        except DatacubeError as exc:
            complaint = f"Could not rescale colours: {exc.detailed}"
        finally:
            QApplication.restoreOverrideCursor()

        self._describe()
        if complaint:
            self._status.setText(complaint)
        self._layer.triggerRepaint()

    def _restretch_now(self) -> str:
        """Recompute and apply this layer's stretch. Returns any complaint, or "".

        Returns the message rather than writing it, because :meth:`_describe` owns
        the status line and the two would otherwise race -- whichever ran second won,
        and that ordering has already been got wrong twice here.
        """
        context = getattr(self._provider, "context", None)
        if context is None or self._layer is None:
            return ""
        view = context.view()
        try:
            ranges = slice_ranges(view.reader, view.bands, view.indices, layer_method(self._layer))
        except DatacubeError as exc:
            # A failed stretch must not lose the slice change that triggered it.
            return f"Could not rescale colours: {exc.detailed}"
        if not any(r is not None for r in ranges):
            return "This slice has no data to rescale to — the colours are unchanged."
        apply_stretch(self._layer, ranges)
        return ""

    def _dataset(self) -> DatasetInfo:
        return self._provider.context.dataset

    def _steps(self, axis: AxisInfo) -> tuple[int, ...]:
        """The indices along ``axis`` the layer visits: its subset, or every one."""
        context = getattr(self._provider, "context", None)
        return context.view().steps(axis) if context is not None else tuple(range(axis.size))

    def _bands(self) -> tuple[str, ...]:
        """The variables this layer actually renders."""
        context = getattr(self._provider, "context", None)
        return tuple(context.view().bands) if context is not None else ()

    # ------------------------------------------------------------------ loading
    def _load_from_layer(self) -> None:
        """Seed the sliders from the provider's live state."""
        if self._provider is None:
            return
        current = self._provider.indices()
        self._loading = True
        try:
            for row in self._rows:
                row.set_index(current.get(row.axis.name, 0))
                row.refresh_labels()
        finally:
            self._loading = False
        self._describe()

    def sync_to_layer(self) -> None:
        """Re-read state something else changed (time travel, Layer Properties)."""
        self._load_from_layer()

    def _describe(self) -> None:
        context = getattr(self._provider, "context", None)
        if context is None:
            return
        view = context.view()
        stretch = current_stretch(self._layer)
        if stretch is None:
            colours = "colours: unknown range"
        else:
            how = "rescaled per slice" if self._restretch.isChecked() else self._fixed_how()
            colours = f"colours {stretch[0]:.3g} … {stretch[1]:.3g} ({how})"
            colours += self._clip_note()
        if self._stretch is not None and self._stretch.is_fitting(self._layer):
            colours += " · computing the range in the background…"
        self._heading.setText(
            f"<b>{self._layer.name()}</b><br>{view.dataset.path or '/'} · {view.ref.label}"
            + (f" @ {view.snapshot_id[:8]}" if view.snapshot_id else "")
        )
        # Not a line of its own: it is there for whoever asks, on hover.
        self._heading.setToolTip(colours)
        if not stretch_is_effective(self._layer):
            # The range is set and ignored, so the slider looks broken while
            # everything upstream of the renderer is fine. Say which knob it is.
            self._status.setText(
                "The layer's contrast enhancement is set to one that ignores "
                "Min/Max, so every slice paints the same flat grey. Set it to "
                "'Stretch to MinMax' in Symbology."
            )
            return
        costly = [r for r in self._rows if r.chunk_length > 1]
        if costly:
            names = ", ".join(f"{r.axis.name} ({r.chunk_length} deep)" for r in costly)
            self._status.setText(
                f"Chunked along {names} — stepping within a chunk is cheap, "
                "crossing one re-reads the whole chunk."
            )
        elif self._rows:
            self._status.setText("")

    def _fixed_how(self) -> str:
        """How the fixed range was made: "fixed, min/max, exact, whole cube"."""
        info = range_info(self._layer) or {}
        method = layer_method(self._layer).describe()
        read, total = info.get("slices_read"), info.get("slices_total")
        if not info:
            return f"fixed, {method}"
        if info.get("exact"):
            return f"fixed, {method}, whole cube" if (total or 1) > 1 else f"fixed, {method}"
        if read and total and read < total:
            return f"fixed, {method}, sampled from {read} of {total} slices"
        return f"fixed, {method}, sampled pixels"

    def _clip_note(self) -> str:
        flags = self._stretch.clip_flags(self._layer) if self._stretch is not None else None
        if not flags or not any(flags):
            return ""
        where = {
            (True, False): "below",
            (False, True): "above",
            (True, True): "below and above",
        }[flags]
        return f" · this slice has values {where} it (≤ / ≥ in the legend)"

    def _on_stretch_news(self, layer_id: str) -> None:
        """The background fit or clipping check reported on a layer."""
        if self._layer is not None and self._layer.id() == layer_id:
            if self._stretch is not None and not self._stretch.is_fitting(self._layer):
                self._loading = True
                try:
                    self._restretch.setChecked(should_restretch(self._layer))
                finally:
                    self._loading = False
            self._describe()
            self._update_fit_progress()

    def _update_fit_progress(self) -> None:
        """Show, advance or hide the progress bar of the selected layer's fit."""
        status = self._stretch.fit_status(self._layer) if self._stretch is not None else None
        if status is None:
            self._progress_timer.stop()
            self._fit_progress.setVisible(False)
            return
        if not self._progress_timer.isActive():
            self._progress_timer.start()
        waited, percent = status
        if waited < FIT_PROGRESS_DELAY_S:
            return
        if percent <= 0:
            self._fit_progress.setRange(0, 0)  # busy: no progress reported yet
        else:
            self._fit_progress.setRange(0, 100)
            self._fit_progress.setValue(int(percent))
        self._fit_progress.setVisible(True)

    # ------------------------------------------------------------------- moving
    def _on_slider_moved(self, _value: int) -> None:
        if self._loading:
            return
        # Labels track the handle so the drag reads as continuous even though the
        # pixels are still catching up.
        for row in self._rows:
            row.refresh_labels()
        self._follow_calendar()
        if any(row.slider.isSliderDown() for row in self._rows):
            # A drag. Redrawing: at most every DEBOUNCE_MS, so the map follows the
            # handle without a read per pixel of travel; the timer is not
            # restarted, which would hold the redraw back until the handle stops.
            # Not redrawing: nothing until the release, which applies at once.
            if self._live.isChecked() and not self._debounce.isActive():
                self._debounce.start()
            return
        # Keys, wheel, a click on the groove: one read once the changes settle.
        self._debounce.start()

    def _step(self, row: AxisSliderRow, delta: int) -> None:
        row.step(delta)
        self._apply_now()

    def _apply_now(self) -> None:
        self._debounce.stop()
        self._apply()

    def _apply(self) -> None:
        """Push the slider positions onto the layer and repaint.

        No ``reloadData()``: see the module docstring. The store handle and the
        decoded-window cache both stay valid across an index change, and throwing
        them away is what would make scrubbing slow.
        """
        if self._loading or not self._rows or self._provider is None:
            return
        indices = {row.axis.name: row.index() for row in self._rows}
        changed = self._provider.setIndices(indices)
        error = self._provider.lastError()
        if error:
            # setIndices already left the layer on its previous slice, so snap the
            # handles back to the truth before reporting — a slider parked on a
            # slice that is not on screen is worse than no slider.
            #
            # Order matters: _load_from_layer ends in _describe, which owns the
            # status line and would overwrite the message if it ran afterwards.
            self._load_from_layer()
            self._status.setText(f"Could not change slice: {error}")
            return
        if not changed:
            return
        self._remember(self._provider.indices())
        self.sliceChanged.emit(self._layer)

        # The slice changed, so the old min/max describes data that is no longer on
        # screen -- which is what made a layer white out when a later slice fell
        # outside the first slice's range. Recompute before repainting so the paint
        # uses the new stretch, and only when the layer's range is not one the user
        # typed in; see should_restretch.
        # Restretch first so the readout in _describe shows the range that will
        # actually be painted, then let _describe own the status line and only
        # overwrite it with a complaint if there was one.
        complaint = self._restretch_now() if should_restretch(self._layer) else ""
        self._describe()
        if complaint:
            self._status.setText(complaint)
        self._layer.triggerRepaint()

    def _remember(self, indices: Mapping[str, int]) -> None:
        """Record the slice on the layer so it survives a project save.

        See :data:`datacube_viewer.layeruri.INDEX_PROPERTY` for why this cannot
        just ride along in the layer's data source string.
        """
        self._layer.setCustomProperty(INDEX_PROPERTY, encode_indices(indices))

    def flush(self) -> None:
        """Commit a pending drag. For a caller that is about to retarget or close."""
        if self._debounce.isActive():
            self._apply_now()


class DatacubeDock(QgsDockWidget):
    """The dock: an :class:`AxisScrubber` that follows the selected layer, for an
    Icechunk layer a :class:`~datacube_viewer.gui.version_panel.VersionPanel`, and
    the layer's metadata in an
    :class:`~datacube_viewer.gui.attribute_panel.AttributePanel`.

    ``QgsDockWidget`` rather than a plain ``QDockWidget`` so QGIS treats it as one
    of its own panels — listed in View → Panels, and with its geometry restored
    across sessions from :data:`DOCK_OBJECT_NAME`.
    """

    #: "Full history…" was clicked: open the Time Travel dialog for the layer.
    historyRequested = pyqtSignal()
    #: A variable picked in the search has no layer yet: ``(uri, next_to)``, the
    #: layer to add and the one it was searched from. The plugin adds it.
    variableRequested = pyqtSignal(object, object)
    #: A layer moved to another slice, from the sliders or the search.
    sliceChanged = pyqtSignal(object)

    def __init__(self, iface, parent: QWidget | None = None, stretch=None):
        super().__init__(PANEL_TITLE, parent)
        self.setObjectName(DOCK_OBJECT_NAME)
        self._iface = iface

        body = QWidget(self)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        self._scrubber = AxisScrubber(body, stretch)
        self._scrubber.variablePicked.connect(self._on_variable_picked)
        self._scrubber.sliceChanged.connect(self.sliceChanged)
        self._versions = VersionPanel(body)
        self._versions.historyRequested.connect(self.historyRequested)
        self._attributes = AttributePanel(body)
        layout.addWidget(self._scrubber)
        layout.addWidget(self._versions)
        # Last, and given the spare height: a tree of attributes is the one part of
        # the sidebar that can use it, and it is the part read least often.
        layout.addWidget(self._attributes, 1)
        self.setWidget(body)

        # A snapshot switch, from the version group or from the Time Travel
        # dialog, can change the axes; the sliders are rebuilt either way.
        self._ref_switches = REF_SWITCHES
        self._ref_switches.switched.connect(self._on_ref_switched)

        iface.currentLayerChanged.connect(self._on_current_layer_changed)
        self._on_current_layer_changed(iface.activeLayer())

    def scrubber(self) -> AxisScrubber:
        return self._scrubber

    def versions(self) -> VersionPanel:
        """The Icechunk version group, hidden for a layer without versions."""
        return self._versions

    def attributes(self) -> AttributePanel:
        """The selected layer's metadata, hidden for anything but a datacube layer."""
        return self._attributes

    def _on_variable_picked(self, name: str) -> None:
        """Select the layer showing ``name``, or ask for one at the current slice."""
        from qgis.core import QgsProject

        current = self._scrubber.layer()
        if current is None:
            return
        uri = current.dataProvider().context.uri
        for layer in QgsProject.instance().mapLayers().values():
            if not is_datacube_layer(layer) or layer is current:
                continue
            other = layer.dataProvider().context.uri
            if (other.store_uri, other.dataset, other.bands) == (
                uri.store_uri,
                uri.dataset,
                (name,),
            ):
                self._iface.setActiveLayer(layer)
                return
        if uri.bands == (name,):
            return  # the layer it was searched from
        # Resolve against the un-narrowed dataset so partial-level variables get
        # their own axes, and drop any manual level pin the target variable lacks.
        context = current.dataProvider().context
        full = context.store.dataset(context.dataset.path) or context.dataset
        try:
            target_dataset = full.for_variables((name,))
        except ValueError:
            target_dataset = full
        wanted = {axis.name for axis in axes_for_bands(target_dataset, (name,))}
        indices = {
            axis: index
            for axis, index in current.dataProvider().indices().items()
            if axis in wanted
        }
        subset = {axis: steps for axis, steps in uri.subset.items() if axis in wanted}
        level_strategy = uri.level_strategy
        level_name = uri.level_name
        if (
            level_strategy == "manual"
            and level_name
            and target_dataset.level_by_name(level_name) is None
        ):
            level_strategy = "auto"
            level_name = None
        self.variableRequested.emit(
            replace(
                uri,
                bands=(name,),
                indices=indices,
                subset=subset,
                level_strategy=level_strategy,
                level_name=level_name,
            ),
            current,
        )

    def _on_ref_switched(self, layer) -> None:
        if layer is not None and layer is self._scrubber.layer():
            self._scrubber.set_layer(layer)
            # Another snapshot can carry other attributes.
            self._attributes.set_layer(layer)

    def reveal(self, layers: Sequence[QgsMapLayer]) -> bool:
        """Show the dock on the first of ``layers`` that has an axis to scrub.

        Selects that layer as well as showing the dock. QGIS selects a layer it
        adds to the tree root itself, but not one put into a group, which is where
        a multi-variable load goes; without the selection the dock would open on
        whatever was selected before.

        ``setUserVisible`` rather than ``show``: a dock tabbed behind Layers is
        already "shown", and only raising it puts the sliders in front of the user.

        Nothing happens when no layer has an axis. The dock would only say there is
        one slice, which is not worth covering part of the map for. Returns whether
        the dock was shown.
        """
        target = next((layer for layer in layers if has_axes_to_scrub(layer)), None)
        if target is None:
            return False
        self._iface.setActiveLayer(target)
        self.setUserVisible(True)
        return True

    def _on_current_layer_changed(self, layer: QgsMapLayer | None) -> None:
        # Commit anything still in flight for the layer being left behind, or a drag
        # that was never released would be silently dropped by the switch.
        self._scrubber.flush()
        self._scrubber.set_layer(layer)
        self._versions.set_layer(layer)
        self._attributes.set_layer(layer)

    def teardown(self) -> None:
        """Drop the signal connection. Called from the plugin's ``unload``.

        Without this, a reloaded plugin leaves QGIS holding a connection to a dead
        Python object, and the next layer selection raises from inside a C++ signal
        emission — where there is no traceback to find it by.
        """
        self._scrubber.flush()
        self._versions.teardown()
        # never connected, or already torn down
        with contextlib.suppress(TypeError, RuntimeError):
            self._iface.currentLayerChanged.disconnect(self._on_current_layer_changed)
        with contextlib.suppress(TypeError, RuntimeError):
            self._ref_switches.switched.disconnect(self._on_ref_switched)
