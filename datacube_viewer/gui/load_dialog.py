"""The "Add datacube layer" dialog.

Structure: every widget change funnels into :meth:`DatacubeLoadDialog._refresh`,
which rebuilds a :class:`~datacube_viewer.layeruri.LayerUri` from the current widget
state, runs it through :mod:`datacube_viewer.selection`, and repaints the message
area and the Load button. There is no other path by which the dialog's opinion of
"is this loadable" can change, which is what keeps a dialog with this many
interdependent controls tractable.

Store access — listing refs, inspecting a snapshot, rendering the preview — always
goes through :class:`~datacube_viewer.gui.worker.StoreWorker`. Nothing touches
Icechunk on the GUI thread; a store behind S3 would otherwise freeze QGIS for
seconds at a time.
"""

from __future__ import annotations

import os
from typing import Any

from qgis.core import QgsCoordinateReferenceSystem, QgsRectangle, QgsSettings
from qgis.gui import QgsCheckableComboBox, QgsExtentGroupBox, QgsProjectionSelectionWidget
from qgis.PyQt.QtCore import Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QBrush, QGuiApplication, QPalette, QPixmap
from qgis.PyQt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    BBox,
    DatacubeError,
    DatasetInfo,
    RefSpec,
    RepositoryRefs,
    StoreInfo,
    describe_crs,
    describe_store,
    detect_kind,
    has_versions,
    list_refs,
    nearest_step,
    open_store,
    parse_uri,
)
from ..core.reader import RESAMPLING_METHODS, DatasetReader
from ..core.search import SearchEntry, axis_entries, filter_matches, variable_entry
from ..layeruri import LEVEL_STRATEGIES, LayerUri, per_variable
from ..selection import can_load, summarise, validate
from .cube_slider import CubeRangeSlider
from .preview import PreviewResult, render_thumbnail
from .search import FuzzySearchBox
from .worker import StoreWorker

_SETTINGS_RECENT = "plugins/datacube_viewer/recent_stores"
_MAX_RECENT = 12


class _AxisPicker(QWidget):
    """One non-spatial dimension: the subset to keep, and the step to open on.

    An axis that is a scale (time, depth, anything numbered) gets one
    :class:`~.cube_slider.CubeRangeSlider`: its ends choose the steps to keep, its
    playhead the step to open on. An axis of named values (sensors) gets two
    dropdowns side by side: the step to open on, and a dropdown of tick boxes for
    the values to keep. An axis of one step only says what that step is.
    """

    #: The step to open on moved, or the subset changed.
    changed = pyqtSignal()
    #: The subset changed; the dialog's search offers only what it keeps.
    subsetChanged = pyqtSignal()

    def __init__(self, axis, parent: QWidget | None = None):
        super().__init__(parent)
        self.axis = axis
        #: The indices the subset keeps, in order.
        self._steps: tuple[int, ...] = tuple(range(axis.size))
        self._slider: CubeRangeSlider | None = None
        self._combo: QComboBox | None = None
        self._keep: QgsCheckableComboBox | None = None
        self._note: QLabel | None = None

        if axis.size > 1 and not axis.is_categorical:
            self._build_slider()
        else:
            self._build_dropdowns()

    # -------------------------------------------------------------- building
    def _build_slider(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self._slider = CubeRangeSlider()
        self._slider.setRangeLimits(0, self.axis.size - 1)
        self._slider.setRange(0, self.axis.size - 1)
        self._slider.setPageStep(max(self.axis.size // 10, 1))
        self._slider.rangeChanged.connect(lambda _low, _high: self._on_subset_changed())
        self._slider.currentChanged.connect(lambda _value: self._on_current_moved())
        layout.addWidget(self._slider)
        self._note = QLabel()
        self._note.setStyleSheet("color: palette(mid);")
        self._note.setWordWrap(True)
        self._note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._note)
        self._describe()

    def _build_dropdowns(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._combo = QComboBox()
        self._combo.setToolTip(f"The {self.axis.name} the layer opens on")
        self._fill_combo()
        self._combo.currentIndexChanged.connect(lambda _: self.changed.emit())
        layout.addWidget(self._combo, 1)
        if self.axis.size > 1:
            self._keep = QgsCheckableComboBox()
            self._keep.setDefaultText("nothing")
            self._keep.setToolTip(
                f"The {self.axis.name} values the layer keeps. The Datacube Viewer\n"
                "panel steps only through these, and the colour range fitted to the\n"
                "whole cube is fitted to them."
            )
            for i in range(self.axis.size):
                self._keep.addItemWithCheckState(self.axis.label_at(i), Qt.CheckState.Checked, i)
            # The model rather than checkedItemsChanged, which only a click on a
            # row emits: setItemCheckState leaves it silent.
            self._keep.model().dataChanged.connect(lambda *_: self._on_subset_changed())
            layout.addWidget(QLabel("keep"))
            layout.addWidget(self._keep, 1)
        units = f" ({self.axis.units})" if self.axis.units else ""
        layout.addWidget(QLabel(f"of {self.axis.size}{units}"))

    # --------------------------------------------------------------- updates
    def _read_subset(self) -> tuple[int, ...]:
        if self._slider is not None:
            return tuple(range(self._slider.lowerValue(), self._slider.upperValue() + 1))
        if self._keep is not None:
            return tuple(sorted(int(i) for i in self._keep.checkedItemsData()))
        return tuple(range(self.axis.size))

    def _on_subset_changed(self) -> None:
        kept = self._read_subset()
        if kept == self._steps:
            return
        current = self.value()
        self._steps = kept
        if self._combo is not None:
            self._fill_combo()
            if kept:
                self._combo.blockSignals(True)
                try:
                    self.set_value(current)
                finally:
                    self._combo.blockSignals(False)
        self._describe()
        self.subsetChanged.emit()
        self.changed.emit()

    def _on_current_moved(self) -> None:
        self._describe()
        self.changed.emit()

    def _describe(self) -> None:
        if self._note is None or self._slider is None:
            return
        label = self.axis.label_at
        units = f" ({self.axis.units})" if self.axis.units else ""
        self._note.setText(
            f"opens at {label(self._slider.current())} · keeps {label(self._steps[0])} → "
            f"{label(self._steps[-1])}, {len(self._steps)} of {self.axis.size}{units}"
        )

    def _fill_combo(self) -> None:
        """List the steps the subset keeps."""
        if self._combo is None:
            return
        self._combo.blockSignals(True)
        try:
            self._combo.clear()
            for i in self._steps:
                self._combo.addItem(self.axis.label_at(i), i)
        finally:
            self._combo.blockSignals(False)

    # ------------------------------------------------------------------ state
    def steps(self) -> tuple[int, ...]:
        """The indices the subset keeps, in order. Every index when it keeps all."""
        return self._steps

    def subset(self) -> tuple[int, ...] | None:
        """The indices kept, or None when the subset is the whole axis."""
        return None if len(self._steps) == self.axis.size else self._steps

    def set_subset(self, steps) -> None:
        """Keep ``steps``: on a slider, the range from their first to their last."""
        wanted = sorted({int(i) for i in steps if 0 <= int(i) < self.axis.size})
        if self._slider is not None and wanted:
            self._slider.setRange(wanted[0], wanted[-1])
        elif self._keep is not None:
            for i in range(self.axis.size):
                self._keep.setItemCheckState(
                    i, Qt.CheckState.Checked if i in wanted else Qt.CheckState.Unchecked
                )

    def value(self) -> int:
        """The step to open on."""
        if self._slider is not None:
            return self._slider.current()
        data = self._combo.currentData() if self._combo is not None else None
        return int(data) if data is not None else (self._steps[0] if self._steps else 0)

    def set_value(self, index: int) -> None:
        """Open on ``index``, or on the nearest step the subset keeps."""
        index = nearest_step(self._steps, int(index)) if self._steps else int(index)
        if self._slider is not None:
            self._slider.setCurrent(index)
        elif self._combo is not None:
            position = self._combo.findData(index)
            if position >= 0:
                self._combo.setCurrentIndex(position)


class DatacubeLoadDialog(QDialog):
    """Pick a store, a snapshot, a dataset and a band selection; emit a layer URI."""

    #: Emitted when the user clicks Add or Apply, with one LayerUri per layer to
    #: create -- a multi-variable store normally yields one URI per variable. Apply
    #: leaves the dialog open so several loads can be done from one store in a row;
    #: Add closes it.
    layersRequested = pyqtSignal(tuple)
    #: Skip Remaining was pressed: the dialog closes, and the stores still queued
    #: from the same drop are not opened. Emitted before the dialog closes.
    skipRemainingRequested = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        initial: LayerUri | None = None,
        canvas=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Add Datacube Layer")
        #: The map canvas the extent can be taken from or drawn on, if there is one.
        self._canvas = canvas

        self._refs: RepositoryRefs | None = None
        #: "icechunk" or "zarr", decided by sniffing when Connect is pressed.
        self._kind: str | None = None
        #: Live handle for the ref currently shown. Opened on a worker, used here.
        self._handle: Any = None
        self._store: StoreInfo | None = None
        self._dataset: DatasetInfo | None = None
        self._axis_pickers: dict[str, _AxisPicker] = {}
        self._loading = False  # suppress _refresh while repopulating widgets
        #: Store URI the rest of the dialog is currently describing. Compared against
        #: the combo's text to tell "reconnect to the same store" (keep the dataset
        #: and band selection) from "switch stores" (throw them away).
        self._connected_uri = ""

        self._worker = StoreWorker(self)
        self._worker.failed.connect(self._on_worker_failed)
        self._preview_worker = StoreWorker(self)
        self._preview_worker.finished.connect(self._on_preview_ready)
        self._preview_worker.failed.connect(lambda *_: self._set_preview(None))
        self._closing = False

        # Preview reads pixels; doing that on every keystroke of a spin box would
        # hammer the store, so coalesce.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(350)
        self._preview_timer.timeout.connect(self._start_preview)

        self._build_ui()
        self._fit_to_screen()
        self._load_recent()
        if initial is not None:
            self._apply_initial(initial)

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        # The groups are put inside a scroll area, with the buttons outside it, so
        # that "Add" can never be pushed off the bottom of the screen. The
        # dialog's content has a tall minimum (a 220px preview, two list widgets and
        # four group boxes), and on a short or scaled display that minimum used to
        # exceed the screen height — leaving the accept button unreachable with no
        # way to resize far enough to bring it back.
        content = QWidget()
        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._build_source_group())
        outer.addWidget(self._build_dataset_group())

        middle = QHBoxLayout()
        middle.addWidget(self._build_bands_group(), 1)
        middle.addWidget(self._build_render_group(), 2)
        outer.addLayout(middle)

        outer.addWidget(self._build_feedback_group(), 1)

        scroll = QScrollArea()
        scroll.setWidget(content)
        scroll.setWidgetResizable(True)  # content follows the dialog's width
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # Low enough that the dialog can be dragged down to almost nothing and the
        # buttons still show; the scroll bar takes over from there.
        scroll.setMinimumHeight(180)

        self._buttons = QDialogButtonBox()
        # Add / Apply / Close, as in QGIS's own dialogs: Add is the answer to "I am
        # done here" and closes, Apply loads and stays so several variables or slices
        # of one store can be loaded in a row, Close leaves without loading.
        #
        # Both load buttons carry the accept role (the standard Apply role would be
        # placed after Close on some platforms), and are wired through ``clicked``
        # rather than ``accepted`` so each keeps its own meaning.
        self._add_button = self._buttons.addButton(
            "Add Layer", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._apply_button = self._buttons.addButton(
            "Apply", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self._buttons.addButton(QDialogButtonBox.StandardButton.Close)
        # Only while a drop of several stores is being worked through; see
        # set_drop_note. ActionRole, so it neither accepts nor rejects by itself.
        self._skip_button = self._buttons.addButton(
            "Skip Remaining", QDialogButtonBox.ButtonRole.ActionRole
        )
        self._skip_button.setToolTip("Close, and do not open the other dropped stores")
        self._skip_button.clicked.connect(self._on_skip_remaining)
        self._skip_button.hide()
        self._add_button.setDefault(True)
        self._add_button.clicked.connect(self._on_add_and_close)
        self._apply_button.clicked.connect(self._on_add)
        self._buttons.rejected.connect(self.reject)
        self._set_can_add(False)

        shell = QVBoxLayout(self)
        shell.addWidget(scroll, 1)
        shell.addWidget(self._buttons)

    def _fit_to_screen(self) -> None:
        """Open at a comfortable size, but never larger than the screen allows.

        ``setMinimumWidth`` is applied here rather than in ``__init__`` for the same
        reason as the height: a hard 760px floor is itself unfittable on a small or
        heavily scaled display, and a dialog that cannot be made to fit cannot be
        used at all.
        """
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:  # pragma: no cover - no display
            return
        available = screen.availableGeometry()
        # Leave a margin so the title bar and taskbar stay reachable.
        width = max(min(880, available.width() - 80), 320)
        height = max(min(820, available.height() - 120), 240)
        self.setMinimumWidth(min(760, width))
        self.resize(width, height)

    def _build_source_group(self) -> QGroupBox:
        group = QGroupBox("Store")
        grid = QGridLayout(group)

        self._uri_combo = QComboBox()
        self._uri_combo.setEditable(True)
        self._uri_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._uri_combo.lineEdit().setPlaceholderText(
            "/path/to/store_or_file.nc   or   s3://bucket/prefix"
        )
        self._uri_combo.lineEdit().returnPressed.connect(self._on_connect)
        # Picking a recent store has to open it, not just fill the box in. Only
        # `activated` -- it fires for a user's choice and not for the programmatic
        # addItems/insertItem/setCurrentText this dialog does while populating,
        # which with currentIndexChanged would reconnect on every repopulate and
        # recurse through _on_refs_ready's insertItem.
        self._uri_combo.activated.connect(lambda _index: self._on_connect())
        # Right-click a row to forget it. On the popup's view rather than on the
        # combo, because an editable combo's own context menu belongs to its line
        # edit and hijacking it would cost the user copy and paste.
        view = self._uri_combo.view()
        view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        view.customContextMenuRequested.connect(self._on_recent_context_menu)

        browse = QPushButton("Folder…")
        browse.setToolTip("Pick a Zarr store or Icechunk repository (a directory)")
        browse.clicked.connect(self._on_browse)
        browse_file = QPushButton("File…")
        browse_file.setToolTip("Pick a NetCDF file")
        browse_file.clicked.connect(self._on_browse_file)
        self._connect_button = QPushButton("Connect")
        self._connect_button.setDefault(True)
        self._connect_button.clicked.connect(self._on_connect)

        grid.addWidget(QLabel("Location"), 0, 0)
        grid.addWidget(self._uri_combo, 0, 1)
        grid.addWidget(browse, 0, 2)
        grid.addWidget(browse_file, 0, 3)
        grid.addWidget(self._connect_button, 0, 4)

        self._ref_kind = QComboBox()
        self._ref_kind.addItems(["Branch", "Tag", "Snapshot"])
        self._ref_kind.currentIndexChanged.connect(self._on_ref_kind_changed)
        self._ref_value = QComboBox()
        self._ref_value.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._ref_value.currentIndexChanged.connect(self._on_ref_changed)
        self._pin_check = QCheckBox("Pin this snapshot in the saved project")
        self._pin_check.setToolTip(
            "Record the resolved snapshot ID in the layer source. Reopening the project\n"
            "then shows exactly these pixels, even if the branch has moved on."
        )
        self._pin_check.stateChanged.connect(lambda _: self._refresh())

        grid.addWidget(QLabel("Version"), 1, 0)
        version_row = QHBoxLayout()
        version_row.addWidget(self._ref_kind)
        version_row.addWidget(self._ref_value, 1)
        grid.addLayout(version_row, 1, 1)
        grid.addWidget(self._pin_check, 1, 2, 1, 3)

        self._snapshot_label = QLabel("")
        self._snapshot_label.setStyleSheet("color: palette(mid);")
        grid.addWidget(self._snapshot_label, 2, 1, 1, 4)

        grid.setColumnStretch(1, 1)
        return group

    def _build_dataset_group(self) -> QGroupBox:
        group = QGroupBox("Dataset")
        form = QFormLayout(group)

        self._dataset_combo = QComboBox()
        self._dataset_combo.currentIndexChanged.connect(self._on_dataset_changed)
        form.addRow("Dataset", self._dataset_combo)

        self._crs_label = QLabel("—")
        form.addRow("Detected CRS", self._crs_label)

        crs_row = QHBoxLayout()
        self._crs_override_check = QCheckBox("Override")
        self._crs_override_check.stateChanged.connect(self._on_crs_override_toggled)
        self._crs_widget = QgsProjectionSelectionWidget()
        self._crs_widget.setEnabled(False)
        self._crs_widget.crsChanged.connect(lambda _: self._on_crs_changed())
        crs_row.addWidget(self._crs_override_check)
        crs_row.addWidget(self._crs_widget, 1)
        form.addRow("", crs_row)

        self._extent_label = QLabel("—")
        self._extent_label.setStyleSheet("color: palette(mid);")
        form.addRow("Extent", self._extent_label)
        form.addRow(self._build_crop_group())
        form.addRow(self._crop_note)
        return group

    def _build_crop_group(self) -> QgsExtentGroupBox:
        """Crop the layer to a part of the dataset: typed, from the map or drawn."""
        box = QgsExtentGroupBox()
        box.setTitleBase("Crop to extent")
        box.setCheckable(True)
        box.setChecked(False)
        box.setCollapsed(True)
        box.setToolTip("Load only this part of the dataset, grown to whole pixels.")
        if self._canvas is not None:
            box.setMapCanvas(self._canvas)
        box.extentChanged.connect(self._on_crop_changed)
        box.extentChanged.connect(self._retitle_crop)
        box.toggled.connect(self._retitle_crop)
        box.toggled.connect(self._on_crop_changed)
        self._crop_box = box
        self._crop_note = QLabel("")
        self._crop_note.setStyleSheet("color: palette(mid);")
        self._crop_note.setWordWrap(True)
        return box

    def _build_bands_group(self) -> QGroupBox:
        group = QGroupBox("Bands")
        layout = QVBoxLayout(group)
        self._search = FuzzySearchBox("Search variables and axis values…")
        self._search.setToolTip(
            "\n".join(
                (
                    "Typing narrows the list to matching variables; the popup also",
                    "offers values along the axes (2025-03, sensor amsr).",
                    "",
                    "Picking a variable ticks it, picking an axis value sets that axis.",
                    "Enter takes the best match.",
                )
            )
        )
        self._search.textChanged.connect(self._filter_bands)
        self._search.picked.connect(self._on_search_picked)
        layout.addWidget(self._search)
        self._band_list = QListWidget()
        self._band_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self._band_list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self._band_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._band_list.itemChanged.connect(lambda _: self._refresh())
        self._band_list.model().rowsMoved.connect(lambda *_: self._refresh())
        layout.addWidget(self._band_list)

        self._split_check = QCheckBox("One layer per variable")
        self._split_check.setChecked(True)
        self._split_check.setToolTip(
            "\n".join(
                (
                    "On: each ticked variable becomes its own single-band layer, with",
                    "its own stretch and colour ramp, grouped under the dataset name.",
                    "",
                    "Off: the ticked variables become the R/G/B channels of one layer.",
                    "Only meaningful when they really are colour bands of one image.",
                )
            )
        )
        self._split_check.toggled.connect(self._on_split_toggled)
        layout.addWidget(self._split_check)

        self._band_hint = QLabel()
        self._band_hint.setWordWrap(True)
        self._band_hint.setStyleSheet("color: palette(mid);")
        layout.addWidget(self._band_hint)
        self._update_band_hint()
        return group

    def _on_split_toggled(self, _checked: bool) -> None:
        self._update_band_hint()
        self._refresh()

    def _update_band_hint(self) -> None:
        """The drag-to-reorder hint only means something for a composite."""
        self._band_hint.setText(
            "Tick the variables to load. Each becomes a separate layer."
            if self._split_check.isChecked()
            else "Drag to reorder — the order sets the R/G/B channels."
        )

    def _build_render_group(self) -> QGroupBox:
        group = QGroupBox("Slice and rendering")
        self._render_form = QFormLayout(group)

        self._resampling_combo = QComboBox()
        self._resampling_combo.addItems(list(RESAMPLING_METHODS))
        self._resampling_combo.setCurrentText("average")
        self._resampling_combo.setToolTip(
            "How source pixels are combined when a pyramid level is finer than the screen.\n"
            "'average' is right for imagery; use 'nearest' for categorical data."
        )
        self._resampling_combo.currentIndexChanged.connect(self._on_render_changed)
        self._render_form.addRow("Resampling", self._resampling_combo)

        self._full_scan_check = QCheckBox("Full scan of every slice")
        self._full_scan_check.setToolTip(
            "\n".join(
                (
                    "Off: the colour range is exact while the cube fits the budget set in",
                    "Settings → Options → Datacube Viewer, and read from evenly spread",
                    "slices past it. The colour bar shows ≤ / ≥ at an end where the slice",
                    "on screen goes past the range.",
                    "",
                    "On: every pixel of every slice, however long it takes. Runs in the",
                    "background, with progress in the QGIS task bar, where it can also",
                    "be cancelled.",
                )
            )
        )
        self._render_form.addRow("Colour range", self._full_scan_check)

        level_row = QHBoxLayout()
        self._strategy_combo = QComboBox()
        self._strategy_combo.addItems(list(LEVEL_STRATEGIES))
        self._strategy_combo.setToolTip(
            "auto      pick the cheapest level with enough detail for the current zoom\n"
            "manual    always read one level\n"
            "base      always read full resolution\n"
            "coarsest  always read the smallest overview"
        )
        self._strategy_combo.currentIndexChanged.connect(self._on_strategy_changed)
        self._level_combo = QComboBox()
        self._level_combo.setEnabled(False)
        self._level_combo.currentIndexChanged.connect(self._on_render_changed)
        level_row.addWidget(self._strategy_combo)
        level_row.addWidget(self._level_combo, 1)
        self._render_form.addRow("Pyramid", level_row)

        self._axis_rows_from = self._render_form.rowCount()
        return group

    def _build_feedback_group(self) -> QGroupBox:
        group = QGroupBox("Preview")
        layout = QHBoxLayout(group)

        self._preview_label = QLabel("—")
        # Minimum rather than fixed: a fixed 220px square is 220px of height the
        # layout can never give back, which is most of a short screen's budget.
        self._preview_label.setMinimumSize(140, 140)
        self._preview_label.setMaximumSize(220, 220)
        self._preview_label.setScaledContents(False)
        self._preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._preview_label.setStyleSheet(
            "border: 1px solid palette(mid); background: palette(base);"
        )
        layout.addWidget(self._preview_label)

        right = QVBoxLayout()
        self._preview_caption = QLabel("")
        self._preview_caption.setStyleSheet("color: palette(mid);")
        self._preview_caption.setWordWrap(True)
        right.addWidget(self._preview_caption)

        self._messages = QPlainTextEdit()
        self._messages.setReadOnly(True)
        self._messages.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        right.addWidget(self._messages, 1)
        layout.addLayout(right, 1)
        return group

    # -------------------------------------------------------------- recents
    def _load_recent(self) -> None:
        recent = QgsSettings().value(_SETTINGS_RECENT, [], type=list) or []
        self._uri_combo.addItems([str(entry) for entry in recent])
        self._mark_missing_recents()
        self._uri_combo.setCurrentText("")

    def _remember_recent(self, uri: str) -> None:
        settings = QgsSettings()
        recent = [str(e) for e in (settings.value(_SETTINGS_RECENT, [], type=list) or [])]
        recent = [uri] + [e for e in recent if e != uri]
        settings.setValue(_SETTINGS_RECENT, recent[:_MAX_RECENT])

    @staticmethod
    def recent_is_missing(uri: str) -> bool:
        """Whether ``uri`` is a local path that is not on this machine right now.

        Only local paths are answered. An existence probe against ``s3://``,
        ``gs://`` or ``https://`` is network I/O, usually credentialed, and a
        negative answer would mean "unreachable" rather than "gone" -- absent
        credentials, a down VPN and a flaky endpoint are indistinguishable from a
        deleted store. A dozen such probes on every dialog open would be slow *and*
        wrong, so remote entries are always reported present.
        """
        try:
            parsed = parse_uri(uri)
        except Exception:
            return False  # unparseable is a different complaint; let Connect say it
        # exists, not isdir: a NetCDF store is a file.
        return parsed.is_local and not os.path.exists(parsed.path)

    def _mark_missing_recents(self) -> None:
        """Grey out recent entries that are not reachable, without removing any.

        Nothing is deleted: the usual reasons a local path is missing are temporary
        -- an unmounted share, an unplugged drive, the other half of a dual boot --
        and forgetting the entry would throw away something the user typed, in order
        to fix a condition that fixes itself. Right-click offers removal for when
        they actually mean it.

        The rows stay selectable too. Connecting to one produces the real error
        ("No such directory", or that it is not a Zarr store at all), which tells
        the user more than a disabled row that cannot explain itself.

        Colour is never the only carrier: the icon and the tooltip say the same
        thing, for a high-contrast theme and for anyone who cannot see the grey. The
        grey itself comes from the palette rather than a literal, so it survives a
        dark theme -- as the palette(mid) stylesheets elsewhere here do.
        """
        # setItemData on an editable combo's *current* row makes QComboBox refresh
        # its line edit from the model, silently replacing whatever the user typed
        # with that row's text. Marking touches every row, so it would hand
        # _on_connect a recent entry in place of the store the user asked for.
        # Restoring the text afterwards is the whole guard -- do not drop it.
        typed = self._uri_combo.currentText()
        missing = QBrush(
            self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
        )
        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxWarning)
        for row in range(self._uri_combo.count()):
            uri = self._uri_combo.itemText(row)
            # Cleared first, so a store that has come back loses its marking
            # instead of keeping it until the dialog is next opened.
            self._uri_combo.setItemData(row, None, Qt.ItemDataRole.ForegroundRole)
            self._uri_combo.setItemData(row, None, Qt.ItemDataRole.DecorationRole)
            self._uri_combo.setItemData(row, uri, Qt.ItemDataRole.ToolTipRole)
            if not self.recent_is_missing(uri):
                continue
            self._uri_combo.setItemData(row, missing, Qt.ItemDataRole.ForegroundRole)
            self._uri_combo.setItemData(row, icon, Qt.ItemDataRole.DecorationRole)
            self._uri_combo.setItemData(
                row,
                f"{uri}\n\nNot found on this machine. The path may be on a drive or "
                "share that is not mounted; the entry is kept either way.",
                Qt.ItemDataRole.ToolTipRole,
            )
        if self._uri_combo.currentText() != typed:
            self._uri_combo.setCurrentText(typed)

    def _on_recent_context_menu(self, point) -> None:
        row = self._uri_combo.view().indexAt(point).row()
        menu = QMenu(self)
        forget = menu.addAction("Forget this entry")
        forget.setEnabled(row >= 0)
        prune = menu.addAction("Remove entries not found")
        prune.setEnabled(any(self.recent_is_missing(u) for u in self._recent_entries()))
        chosen = menu.exec(self._uri_combo.view().viewport().mapToGlobal(point))
        if chosen is forget and row >= 0:
            self.forget_recent(self._uri_combo.itemText(row))
        elif chosen is prune:
            self.prune_missing_recents()

    def _recent_entries(self) -> list[str]:
        return [self._uri_combo.itemText(row) for row in range(self._uri_combo.count())]

    def _rewrite_recents(self, kept: list[str]) -> None:
        """Replace the stored list and the combo with ``kept``, keeping the typed text."""
        QgsSettings().setValue(_SETTINGS_RECENT, kept[:_MAX_RECENT])
        typed = self._uri_combo.currentText()
        self._loading = True
        try:
            self._uri_combo.clear()
            self._uri_combo.addItems(kept)
            self._uri_combo.setCurrentText(typed)
        finally:
            self._loading = False
        self._mark_missing_recents()

    def forget_recent(self, uri: str) -> None:
        """Drop one entry from the list. Public for the context menu and tests."""
        self._rewrite_recents([e for e in self._recent_entries() if e != uri])

    def prune_missing_recents(self) -> None:
        """Drop every entry that is not reachable. Only ever user-initiated."""
        self._rewrite_recents([e for e in self._recent_entries() if not self.recent_is_missing(e)])

    def _apply_initial(self, initial: LayerUri) -> None:
        self._uri_combo.setCurrentText(initial.store_uri)
        self._pending_initial = initial
        self._on_connect()

    # ------------------------------------------------------------- actions
    def _on_browse(self) -> None:
        start = self._uri_combo.currentText() or ""
        path = QFileDialog.getExistingDirectory(
            self, "Select a Zarr store or Icechunk repository", start
        )
        if path:
            self._uri_combo.setCurrentText(path)
            self._on_connect()

    def _on_browse_file(self) -> None:
        start = self._uri_combo.currentText() or ""
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Select a NetCDF file",
            start,
            "NetCDF (*.nc *.nc4 *.cdf);;All files (*)",
        )
        if path:
            self._uri_combo.setCurrentText(path)
            self._on_connect()

    def _on_connect(self) -> None:
        uri = self._uri_combo.currentText().strip()
        if not uri:
            self._show_messages("Enter the location of a store.", error=True)
            return
        if not self._connect_button.isEnabled():
            # Already opening something. One gesture can arrive twice -- pressing
            # Return on a line edit whose text matches a list row emits both
            # returnPressed and activated -- and _set_busy already tracks exactly
            # this state on every success and failure path.
            return
        self._connect(uri)

    def open_location(self, uri: str) -> None:
        """Connect to ``uri`` as if typed in and Connect pressed. Drops onto QGIS land here.

        Unlike Connect, this does not wait for a connect already in flight: a store
        dropped while another is opening is the user changing their mind, and the
        worker drops the superseded result.
        """
        self._uri_combo.setCurrentText(uri)
        self._connect(uri)

    def set_drop_note(self, note: str | None, can_skip: bool = False) -> None:
        """Say in the title which part of a multi-store drop this dialog is for.

        ``note`` goes after the title in parentheses ("2 of 5", "for 50 stores");
        None puts the plain title back. ``can_skip`` shows Skip Remaining.
        """
        self.setWindowTitle(f"Add Datacube Layer ({note})" if note else "Add Datacube Layer")
        self._skip_button.setVisible(can_skip)

    def _on_skip_remaining(self) -> None:
        self.skipRemainingRequested.emit()
        self.reject()

    def _connect(self, uri: str) -> None:
        if uri != self._connected_uri:
            self._forget_store()
        self._set_busy(True, f"Opening {uri} …")

        def job():
            # Sniff first. A plain Zarr store has no branches, tags or snapshots, and
            # asking for them would import icechunk — which is an optional dependency
            # precisely so that plain Zarr works without it.
            kind = detect_kind(uri)
            return uri, kind, (list_refs(uri) if has_versions(kind) else RepositoryRefs())

        self._worker.submit(job, self._on_refs_ready)

    def _forget_store(self) -> None:
        """Clear everything describing the previous store before opening another.

        Without this, switching stores leaves the old store's datasets, bands and
        axes on screen until the new one finishes opening -- and if it fails to
        open, leaves them there permanently, under the new store's name and still
        loadable. Blank is the honest state for "no store open".
        """
        self._connected_uri = ""
        self._handle = None
        self._store = None
        self._dataset = None
        self._refs = None
        self._kind = None
        self._set_can_add(False)
        self._loading = True
        try:
            self._dataset_combo.clear()
        finally:
            self._loading = False
        self._populate_dataset_widgets()  # manages _loading itself

    def _on_refs_ready(self, payload: Any) -> None:
        uri, kind, refs = payload
        self._connected_uri = uri
        self._refs = refs
        self._kind = kind
        self._remember_recent(uri)
        if self._uri_combo.findText(uri) < 0:
            self._uri_combo.insertItem(0, uri)
        # Point the combo at the store that was actually opened. Inserting a row
        # shifts the current index down, leaving it on an unrelated entry while the
        # line edit shows this one -- a disagreement anything reading itemText or
        # currentIndex would get wrong.
        self._loading = True
        try:
            self._uri_combo.setCurrentIndex(self._uri_combo.findText(uri))
        finally:
            self._loading = False
        self._mark_missing_recents()

        self._loading = True
        self._set_versioning_enabled(has_versions(kind), kind)
        self._populate_refs(refs)
        self._loading = False
        self._inspect()

    def _set_versioning_enabled(self, enabled: bool, kind: str | None = None) -> None:
        """Grey out the version controls for a store that has no history."""
        for widget in (self._ref_kind, self._ref_value, self._pin_check):
            widget.setEnabled(enabled)
        what = "NetCDF file" if kind == "netcdf" else "Plain Zarr store"
        self._snapshot_label.setText("" if enabled else f"{what} — no branches, tags or snapshots.")

    def _populate_refs(self, refs: RepositoryRefs) -> None:
        kind = self._ref_kind.currentText().lower()
        self._ref_value.clear()
        if kind == "branch":
            self._ref_value.addItems(list(refs.branches) or ["main"])
            if refs.default_branch:
                self._ref_value.setCurrentText(refs.default_branch)
        elif kind == "tag":
            self._ref_value.addItems(list(refs.tags))
            if not refs.tags:
                self._ref_value.addItem("(no tags in this repository)")
                self._ref_value.setEnabled(False)
                return
        else:
            for snapshot in refs.snapshots:
                self._ref_value.addItem(snapshot.label, snapshot.id)
        self._ref_value.setEnabled(True)

    def _current_ref(self) -> RefSpec:
        kind = self._ref_kind.currentText().lower()
        if kind == "snapshot":
            value = self._ref_value.currentData() or self._ref_value.currentText()
            return RefSpec.snapshot(str(value))
        value = self._ref_value.currentText()
        return RefSpec("tag" if kind == "tag" else "branch", value)  # type: ignore[arg-type]

    def _on_ref_kind_changed(self) -> None:
        if self._refs is None:
            return
        self._loading = True
        self._populate_refs(self._refs)
        self._loading = False
        self._inspect()

    def _on_ref_changed(self) -> None:
        if self._loading or self._refs is None:
            return
        self._inspect()

    def _inspect(self) -> None:
        """Open the store on a worker thread; describe it on this one.

        The split is not arbitrary. ``open_store`` is the slow part — it is network
        I/O for a cloud repository — and it never touches PROJ. ``describe_store``
        resolves CRSs, which enters PROJ, and PROJ may only be entered from the main
        thread or QGIS dies with an access violation (see ``core.crs``). Describing
        is a metadata walk measured at ~0.2 s even on a 13 GB store, so doing it here
        costs nothing noticeable.
        """
        uri = self._uri_combo.currentText().strip()
        if not uri:
            return
        ref = self._current_ref()
        kind = self._kind
        self._set_busy(True, f"Reading {ref.label} …")
        self._worker.submit(
            lambda: open_store(uri, ref, kind=kind),
            self._on_handle_ready,
        )

    def _on_handle_ready(self, handle: Any) -> None:
        try:
            store = describe_store(handle, crs_override=self._crs_override_text())
        except DatacubeError as exc:
            self._on_worker_failed(exc.detailed, "")
            return
        self._handle = handle
        self._on_store_ready(store)

    def _on_store_ready(self, store: Any) -> None:
        self._store = store
        self._set_busy(False)

        self._loading = True
        wanted = self._dataset_combo.currentText()
        self._dataset_combo.clear()
        for dataset in store.datasets:
            self._dataset_combo.addItem(f"{dataset.path or '/'}  —  {dataset.title}", dataset.path)
        if wanted:
            index = self._dataset_combo.findText(wanted)
            if index >= 0:
                self._dataset_combo.setCurrentIndex(index)
        self._loading = False

        pending = getattr(self, "_pending_initial", None)
        if pending is not None:
            self._pending_initial = None
            index = self._dataset_combo.findData(pending.dataset)
            if index >= 0:
                self._dataset_combo.setCurrentIndex(index)

        self._on_dataset_changed()
        if pending is not None and pending.bbox is not None:
            self._set_crop(pending.bbox)

    def _on_dataset_changed(self) -> None:
        if self._loading or self._store is None:
            return
        path = self._dataset_combo.currentData()
        self._dataset = self._store.dataset(path) if path is not None else None
        if self._dataset is None and self._store.datasets:
            self._dataset = self._store.datasets[0]
        self._populate_dataset_widgets()
        self._refresh()

    def _populate_dataset_widgets(self) -> None:
        dataset = self._dataset
        self._loading = True
        try:
            self._band_list.clear()
            for picker in self._axis_pickers.values():
                self._render_form.removeRow(picker)
            self._axis_pickers.clear()
            self._level_combo.clear()

            if dataset is None:
                self._crs_label.setText("—")
                self._extent_label.setText("—")
                self._crop_box.setChecked(False)
                self._crop_box.setEnabled(False)
                return

            from ..provider.context import choose_bands

            # Checked bands first, in the order choose_bands picked (R, G, B for an
            # RGB store) — the list order *is* the channel order, so listing them in
            # the store's arbitrary Zarr order would silently scramble the composite.
            default_bands = choose_bands(dataset)
            everywhere = set(dataset.variable_names)
            ordered = list(default_bands) + [
                name for name in dataset.all_variable_names if name not in default_bands
            ]
            for name in ordered:
                levels = dataset.levels_with_variable(name)
                info = levels[0].variables[name] if levels else None
                partial = name not in everywhere
                # Show where a partial-level band starts, or its levels when finest is included.
                if partial and levels:
                    suffix = (
                        f"   (from {levels[0].name})"
                        if levels[0].name != dataset.base.name
                        else f"   ({', '.join(level.name for level in levels)})"
                    )
                else:
                    suffix = ""
                item = QListWidgetItem(f"{name}   [{info.dtype if info else '?'}]{suffix}")
                item.setData(Qt.ItemDataRole.UserRole, name)
                item.setFlags(
                    item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled
                )
                item.setCheckState(
                    Qt.CheckState.Checked if name in default_bands else Qt.CheckState.Unchecked
                )
                tip = info.long_name if info is not None and info.long_name != name else ""
                if partial and levels:
                    tip = (f"{tip}\n" if tip else "") + (
                        "Not at every level; loads over "
                        + ", ".join(level.name for level in levels)
                        + "."
                    )
                if tip:
                    item.setToolTip(tip)
                self._band_list.addItem(item)

            for axis in dataset.axes:
                picker = _AxisPicker(axis, self)
                picker.changed.connect(self._on_render_changed)
                picker.subsetChanged.connect(self._on_subset_changed)
                self._render_form.addRow(axis.name, picker)
                self._axis_pickers[axis.name] = picker

            for level in dataset.levels:
                self._level_combo.addItem(level.label, level.name)

            self._crs_label.setText(
                f"{describe_crs(dataset.crs.definition)}   ({dataset.crs.source})"
            )
            box = dataset.bbox
            self._extent_label.setText(
                f"{box.xmin:.1f}, {box.ymin:.1f} → {box.xmax:.1f}, {box.ymax:.1f}"
                f"   ({box.width:.0f} × {box.height:.0f} units)"
            )
            if not dataset.crs.is_known and not self._crs_override_check.isChecked():
                self._crs_override_check.setChecked(True)
            self._reset_crop(dataset)
        finally:
            self._loading = False
        self._search.set_entries(self._search_entries())

    # ----------------------------------------------------------------- crop
    def _crop_crs(self) -> QgsCoordinateReferenceSystem:
        """The CRS the dataset's coordinates are in: the override, if one is set."""
        if self._crs_override_check.isChecked() and self._crs_widget.crs().isValid():
            return self._crs_widget.crs()
        if self._dataset is not None and self._dataset.crs.is_known:
            return QgsCoordinateReferenceSystem(self._dataset.crs.definition)
        return QgsCoordinateReferenceSystem()

    def _reset_crop(self, dataset: DatasetInfo) -> None:
        """A new dataset: the extent is all of it again, and not applied."""
        crs = self._crop_crs()
        box = dataset.bbox
        whole = QgsRectangle(box.xmin, box.ymin, box.xmax, box.ymax)
        self._crop_box.setChecked(False)
        # Without a CRS an extent from the map cannot be put into the dataset's.
        self._crop_box.setEnabled(crs.isValid())
        if crs.isValid():
            self._crop_box.setOutputCrs(crs)
            self._crop_box.setOriginalExtent(whole, crs)
            self._crop_box.setOutputExtentFromOriginal()
        # Last, as setting the extent can tick the box: no crop unless asked for.
        self._crop_box.setChecked(False)
        self._retitle_crop()
        self._update_crop_note()

    def _crop_bbox(self) -> tuple[float, float, float, float] | None:
        """The extent to crop to, in the dataset's CRS; None when it is not cropped.

        Also None when the extent takes in the whole dataset, which is no crop.
        """
        if not self._crop_box.isEnabled() or not self._crop_box.isChecked():
            return None
        rect = self._crop_box.outputExtent()
        if rect.isNull() or rect.isEmpty():
            return None
        bbox = (rect.xMinimum(), rect.yMinimum(), rect.xMaximum(), rect.yMaximum())
        dataset = self._dataset
        if dataset is not None and dataset.snap(BBox(*bbox)) == dataset.bbox:
            return None
        return bbox

    def _cropped_dataset(self, bbox, bands: tuple[str, ...] | None = None) -> DatasetInfo | None:
        """The dataset as the crop leaves it, or None when the extent misses it.

        When ``bands`` is given, narrows the dataset to the levels carrying them
        (see :meth:`DatasetInfo.for_variables`) so previews read at the bands' own levels.
        """
        dataset = self._dataset
        if dataset is None:
            return None
        if bands:
            try:
                dataset = dataset.for_variables(bands)
            except ValueError:
                return None
        if bbox is None:
            return dataset
        snapped = dataset.snap(BBox(*bbox))
        return dataset.cropped(snapped) if snapped is not None else None

    def _update_crop_note(self) -> None:
        dataset = self._dataset
        bbox = self._crop_bbox()
        if dataset is None or bbox is None:
            self._crop_note.setText("")
            return
        cropped = self._cropped_dataset(bbox)
        if cropped is None:
            self._crop_note.setText("The extent does not overlap the dataset.")
            return
        base, whole = cropped.base, dataset.base
        self._crop_note.setText(
            f"{base.width} × {base.height} pixels of {whole.width} × {whole.height} "
            f"at the finest level ({cropped.bbox.xmin:.1f}, {cropped.bbox.ymin:.1f} → "
            f"{cropped.bbox.xmax:.1f}, {cropped.bbox.ymax:.1f})"
        )

    def _retitle_crop(self, *_args) -> None:
        """QGIS appends "(current: ...)" to the title, in the user's language; ours is not."""
        self._crop_box.setTitle("Crop to extent")

    def _on_crop_changed(self, *_args) -> None:
        if self._loading:
            return
        self._update_crop_note()
        self._refresh()

    def _set_crop(self, bbox: tuple[float, float, float, float]) -> None:
        """Crop to ``bbox`` (the dataset's CRS), as when a layer's source is reopened."""
        crs = self._crop_crs()
        if not crs.isValid():
            return
        self._crop_box.setOutputExtentFromUser(QgsRectangle(*bbox), crs)
        self._crop_box.setChecked(True)

    # --------------------------------------------------------------- search
    def _search_entries(self) -> list[SearchEntry]:
        """Variables that can be ticked, then every axis value, as in the sidebar."""
        dataset = self._dataset
        if dataset is None:
            return []
        entries = [
            variable_entry(name, info.long_name if (info := dataset.variable_info(name)) else "")
            for name in dataset.all_variable_names
        ]
        for axis in dataset.axes:
            picker = self._axis_pickers.get(axis.name)
            steps = picker.steps() if picker is not None else tuple(range(axis.size))
            entries += axis_entries(axis.name, [axis.label_at(i) for i in steps], steps)
        return entries

    def _on_subset_changed(self) -> None:
        """Offer only the values the subsets keep in the search."""
        if not self._loading:
            self._search.set_entries(self._search_entries())

    def _filter_bands(self, query: str) -> None:
        """Hide the variables that do not match. Hidden ones keep their tick."""

        def text(item: QListWidgetItem) -> str:
            name = str(item.data(Qt.ItemDataRole.UserRole))
            info = self._dataset.variable_info(name) if self._dataset is not None else None
            return f"{name} {info.long_name}" if info is not None else name

        items = [self._band_list.item(row) for row in range(self._band_list.count())]
        kept = {id(item) for item in filter_matches(query, items, text)}
        for item in items:
            item.setHidden(id(item) not in kept)

    def _on_search_picked(self, entry: SearchEntry) -> None:
        if entry.kind == "axis":
            picker = self._axis_pickers.get(entry.name)
            if picker is not None:
                picker.set_value(entry.index)
            return
        for row in range(self._band_list.count()):
            item = self._band_list.item(row)
            if item.data(Qt.ItemDataRole.UserRole) == entry.name:
                item.setCheckState(Qt.CheckState.Checked)
                self._band_list.setCurrentItem(item)
                self._band_list.scrollToItem(item)
                return

    def _on_crs_changed(self) -> None:
        if self._dataset is not None and self._crop_crs().isValid() and not self._loading:
            self._crop_box.setOutputCrs(self._crop_crs())
        self._refresh()

    def _on_crs_override_toggled(self) -> None:
        self._crs_widget.setEnabled(self._crs_override_check.isChecked())
        if self._loading:
            return
        # The override feeds the metadata walk, not just the layer, so re-inspect.
        self._inspect()

    def _on_strategy_changed(self) -> None:
        self._level_combo.setEnabled(self._strategy_combo.currentText() == "manual")
        self._on_render_changed()

    def _on_render_changed(self) -> None:
        if self._loading:
            return
        self._refresh()

    # ------------------------------------------------------------ assembly
    def _crs_override_text(self) -> str | None:
        if not self._crs_override_check.isChecked():
            return None
        crs = self._crs_widget.crs()
        if not crs.isValid():
            return None
        return crs.authid() or crs.toWkt()

    def _checked_bands(self) -> tuple[str, ...]:
        names = []
        for row in range(self._band_list.count()):
            item = self._band_list.item(row)
            if item.checkState() == Qt.CheckState.Checked:
                names.append(str(item.data(Qt.ItemDataRole.UserRole)))
        return tuple(names)

    def build_uri(self) -> LayerUri:
        """Current widget state as a :class:`LayerUri`. Public for tests."""
        strategy = self._strategy_combo.currentText()
        snapshot_id = self._store.snapshot_id if self._store else None
        return LayerUri(
            store_uri=self._uri_combo.currentText().strip(),
            dataset=str(self._dataset_combo.currentData() or ""),
            ref=self._current_ref(),
            snapshot_id=snapshot_id,
            pin_snapshot=self._pin_check.isChecked(),
            bands=self._checked_bands(),
            indices={name: p.value() for name, p in self._axis_pickers.items()},
            subset={
                name: kept
                for name, p in self._axis_pickers.items()
                if (kept := p.subset()) is not None
            },
            resampling=self._resampling_combo.currentText(),  # type: ignore[arg-type]
            level_strategy=strategy,  # type: ignore[arg-type]
            level_name=str(self._level_combo.currentData() or "") or None
            if strategy == "manual"
            else None,
            crs_override=self._crs_override_text(),
            kind=self._kind,
            bbox=self._crop_bbox(),
        )

    def _refresh(self) -> None:
        if self._loading or self._closing:
            return
        if self._store is None:
            self._set_can_add(False)
            return

        uri = self.build_uri()
        issues = validate(self._store, uri, combine=not self._split_check.isChecked())
        ok = can_load(issues)
        self._set_can_add(ok)
        several = self._split_check.isChecked() and len(uri.bands) > 1
        self._add_button.setText("Add Layers" if several else "Add Layer")
        self._show_messages(summarise(issues), error=not ok)

        if self._store.snapshot_id:
            self._snapshot_label.setText(f"snapshot {self._store.snapshot_id}")
        self._preview_timer.start()

    def _set_can_add(self, enabled: bool) -> None:
        """Add and Apply go together: both load the current selection."""
        self._add_button.setEnabled(enabled)
        self._apply_button.setEnabled(enabled)

    def _show_messages(self, text: str, error: bool = False) -> None:
        self._messages.setPlainText(text)
        self._messages.setStyleSheet("color: #b00020;" if error else "")

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self._connect_button.setEnabled(not busy)
        self.setCursor(Qt.CursorShape.WaitCursor if busy else Qt.CursorShape.ArrowCursor)
        if message:
            self._show_messages(message)

    def _on_worker_failed(self, message: str, detail: str) -> None:
        self._set_busy(False)
        self._set_can_add(False)
        self._show_messages(message, error=True)
        self._messages.setToolTip(detail)

    # ------------------------------------------------------------- preview
    def _start_preview(self) -> None:
        if self._store is None or self._dataset is None:
            return
        bands = self._checked_bands()
        if not bands:
            self._set_preview(None)
            return
        if self._split_check.isChecked():
            # Previewing a composite of variables that are each about to become
            # their own layer would advertise a picture the load never produces.
            bands = bands[:1]
        uri = self.build_uri()
        indices = dict(uri.indices)
        if self._handle is None:
            return

        # The reader is built here, on the main thread, from the handle and dataset
        # this dialog already resolved. The job below therefore only decodes chunks
        # and resamples — no metadata walk, and so no PROJ. Describing the store on
        # the worker is what crashed QGIS with an access violation inside
        # proj_create; see core.crs.
        dataset = self._cropped_dataset(uri.bbox, bands)
        if dataset is None:  # an extent that misses the dataset: nothing to show
            self._set_preview(None)
            return
        reader = DatasetReader(self._handle, dataset)

        def job() -> PreviewResult:
            return render_thumbnail(reader, bands, indices)

        self._preview_worker.submit(job)

    def closeEvent(self, event) -> None:
        """Stop routing results before the widgets they would touch go away.

        A job already on a pool thread cannot be interrupted, but cancelling makes
        the worker discard its result, so nothing calls back into a dialog that is
        being torn down.
        """
        self._stop_routing()
        super().closeEvent(event)

    def done(self, result: int) -> None:
        """Add and Close end the dialog through here, not through closeEvent.

        The same cleanup, so a dialog that is deleted once it has finished (the
        plugin does that) has no result still on its way into it.
        """
        self._stop_routing()
        super().done(result)

    def _stop_routing(self) -> None:
        self._closing = True
        self._preview_timer.stop()
        self._worker.cancel()
        self._preview_worker.cancel()

    def _on_preview_ready(self, result: Any) -> None:
        self._set_preview(result)

    def _set_preview(self, result: PreviewResult | None) -> None:
        if result is None:
            self._preview_label.setText("no preview")
            self._preview_label.setPixmap(QPixmap())
            self._preview_caption.setText("")
            return
        pixmap = QPixmap.fromImage(result.image).scaled(
            self._preview_label.size() - self._preview_label.size() * 0.03,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._preview_label.setPixmap(pixmap)
        cuts = ", ".join(f"{low:g}–{high:g}" for low, high in result.stretch)
        caption = f"Overview from level {result.level_name}; 2–98% stretch {cuts}."
        if result.is_flat:
            caption += (
                "  This slice is uniform — most likely nothing has been written to it. "
                "Try another index on the time axis."
            )
        self._preview_caption.setText(caption)

    # ---------------------------------------------------------------- done
    def full_scan_requested(self) -> bool:
        """Whether the colour range should come from every pixel of every slice."""
        return self._full_scan_check.isChecked()

    def _on_add(self) -> bool:
        """Apply: request the layers and keep the dialog open. Whether it loaded."""
        if self._store is None:
            return False
        uri = self.build_uri()
        combine = not self._split_check.isChecked()
        if not can_load(validate(self._store, uri, combine=combine)):
            return False
        self.layersRequested.emit((uri,) if combine else per_variable(uri))
        return True

    def _on_add_and_close(self) -> None:
        """Add: as Apply, then close. Stays open when nothing could be loaded."""
        if self._on_add():
            self.accept()
