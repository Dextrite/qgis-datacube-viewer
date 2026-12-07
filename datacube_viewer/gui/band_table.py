"""The load dialog's table of variables.

One row per variable, with its dtype and, where the pyramid does not carry every
variable at every level, which levels have it.

Two orders are kept apart. The *channel order* is the user's: the order the store
was listed in, changed by dragging rows, and what :meth:`BandTable.checked` returns.
Sorting by a column only changes what is on screen, so looking the variables up by
name cannot silently swap the red and blue of a composite.
"""

from __future__ import annotations

import re

from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core import DatasetInfo

_NAME = Qt.ItemDataRole.UserRole
_RANK = Qt.ItemDataRole.UserRole + 1

_COL_NAME, _COL_TYPE, _COL_CHANNEL, _COL_LEVELS = range(4)
_HAS, _LACKS = "●", "○"


def _natural(text: str) -> tuple:
    """``b8a`` between ``b08`` and ``b09``, ``b2`` before ``b10``."""
    return tuple(
        (0, int(part), "") if part.isdigit() else (1, 0, part)
        for part in re.split(r"(\d+)", text.lower())
        if part
    )


class BandTable(QTreeWidget):
    """A flat, checkable, sortable table of a dataset's variables."""

    #: A tick changed, or a drag changed the channel order.
    selectionEdited = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._dataset: DatasetInfo | None = None
        self._partial = False
        self._levels_view = "columns"
        self._unit = ""
        self._composite = False
        #: (column, descending), or None for the channel order.
        self._sort: tuple[int, bool] | None = None

        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        header = self.header()
        header.setSectionsClickable(True)
        header.setSectionsMovable(False)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(24)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.sectionClicked.connect(self._on_header_clicked)
        self.itemChanged.connect(self._on_item_changed)

    # -- contents ---------------------------------------------------------
    def populate(
        self,
        dataset: DatasetInfo | None,
        ordered: list[str] | tuple[str, ...] = (),
        checked: tuple[str, ...] = (),
        levels_view: str = "columns",
        unit: str = "",
    ) -> None:
        """List ``ordered`` (the initial channel order) of ``dataset``."""
        self.blockSignals(True)
        try:
            self.clear()
            self._dataset = dataset
            self._levels_view = levels_view
            self._unit = unit
            self._set_sort(None)
            if dataset is None:
                self._partial = False
                self.setColumnCount(1)
                self.setHeaderLabels(["Variable"])
                return
            # Every variable at every level: a solid block of dots would say nothing.
            self._partial = len(dataset.variable_names) < len(dataset.all_variable_names)
            for rank, name in enumerate(ordered):
                info = dataset.variable_info(name)
                item = QTreeWidgetItem()
                item.setData(_COL_NAME, _NAME, name)
                item.setData(_COL_NAME, _RANK, rank)
                item.setText(_COL_NAME, name)
                item.setText(_COL_TYPE, info.dtype if info else "?")
                # Not drop-enabled: a row goes between rows, never into one.
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsDragEnabled
                )
                item.setCheckState(
                    _COL_NAME,
                    Qt.CheckState.Checked if name in checked else Qt.CheckState.Unchecked,
                )
                self.addTopLevelItem(item)
            self._build_columns()
        finally:
            self.blockSignals(False)

    def set_levels_view(self, view: str) -> None:
        """Switch between one column per level and one column of dots."""
        if view == self._levels_view:
            return
        self._levels_view = view
        if self._dataset is None:
            return
        self.blockSignals(True)
        try:
            self._set_sort(None)
            self._reorder()
            self._build_columns()
        finally:
            self.blockSignals(False)

    def set_composite(self, composite: bool) -> None:
        """Whether the ticked variables become the channels of one layer."""
        self._composite = composite
        self.setColumnHidden(_COL_CHANNEL, not composite)
        self._update_channels()

    def _build_columns(self) -> None:
        dataset = self._dataset
        labels = ["Variable", "Type", "Channel"]
        tips = ["", "", "R, G and B follow the order of the rows before any sorting."]
        levels = dataset.levels if self._partial else ()
        if levels and self._levels_view == "columns":
            for level in levels:
                labels.append(self._resolution(level.xres))
                tips.append(f"Level {level.name}: {self._resolution(level.xres)} per pixel")
        elif levels:
            labels.append("Levels")
            tips.append(
                "Finest to coarsest: "
                + ", ".join(f"{lv.name} ({self._resolution(lv.xres)})" for lv in levels)
            )
        self.setColumnCount(len(labels))
        self.setHeaderLabels(labels)
        for column, tip in enumerate(tips):
            self.headerItem().setToolTip(column, tip)
        for column in range(_COL_LEVELS, len(labels)):
            self.headerItem().setTextAlignment(column, Qt.AlignmentFlag.AlignCenter)

        for item in self._items():
            self._fill_row(item, levels)
        self.setColumnHidden(_COL_CHANNEL, not self._composite)
        self._update_channels()

    def _fill_row(self, item: QTreeWidgetItem, levels) -> None:
        name = item.data(_COL_NAME, _NAME)
        dataset = self._dataset
        info = dataset.variable_info(name)
        tip = info.long_name if info is not None and info.long_name != name else ""
        if name not in dataset.variable_names:
            carrying = ", ".join(lv.name for lv in dataset.levels_with_variable(name))
            tip = (f"{tip}\n" if tip else "") + f"Not at every level; loads over {carrying}."
        if levels and self._levels_view == "columns":
            for column, level in enumerate(levels, start=_COL_LEVELS):
                item.setText(column, _HAS if name in level.variables else "")
                item.setTextAlignment(column, Qt.AlignmentFlag.AlignCenter)
        elif levels:
            item.setText(
                _COL_LEVELS,
                "".join(_HAS if name in lv.variables else _LACKS for lv in levels),
            )
        for column in range(self.columnCount()):
            item.setToolTip(column, tip)

    def _resolution(self, value: float) -> str:
        return f"{value:.4g} {self._unit}".strip()

    # -- selection --------------------------------------------------------
    def _items(self) -> list[QTreeWidgetItem]:
        """The rows as they are on screen."""
        return [self.topLevelItem(row) for row in range(self.topLevelItemCount())]

    def _item(self, name: str) -> QTreeWidgetItem:
        for item in self._items():
            if item.data(_COL_NAME, _NAME) == name:
                return item
        raise KeyError(name)

    def names(self) -> tuple[str, ...]:
        """Every variable, in channel order."""
        items = sorted(self._items(), key=lambda item: item.data(_COL_NAME, _RANK))
        return tuple(item.data(_COL_NAME, _NAME) for item in items)

    def shown_names(self) -> tuple[str, ...]:
        """The variables the filter leaves, as they are on screen."""
        return tuple(item.data(_COL_NAME, _NAME) for item in self._items() if not item.isHidden())

    def checked(self) -> tuple[str, ...]:
        """The ticked variables, in channel order, hidden ones included."""
        return tuple(name for name in self.names() if self.is_checked(name))

    def is_checked(self, name: str) -> bool:
        return self._item(name).checkState(_COL_NAME) == Qt.CheckState.Checked

    def set_checked(self, name: str, checked: bool = True) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self._item(name).setCheckState(_COL_NAME, state)

    def show_only(self, names) -> None:
        keep = set(names)
        for item in self._items():
            item.setHidden(item.data(_COL_NAME, _NAME) not in keep)

    def reveal(self, name: str) -> None:
        item = self._item(name)
        self.setCurrentItem(item)
        self.scrollToItem(item)

    def _on_item_changed(self, _item, column: int) -> None:
        if column != _COL_NAME:
            return
        self._update_channels()
        self.selectionEdited.emit()

    def _update_channels(self) -> None:
        if self._dataset is None:
            return
        checked = self.checked()
        labels = dict(zip(checked, ("R", "G", "B"))) if len(checked) > 1 else {}
        blocked = self.blockSignals(True)
        try:
            for item in self._items():
                item.setText(_COL_CHANNEL, labels.get(item.data(_COL_NAME, _NAME), ""))
        finally:
            self.blockSignals(blocked)

    # -- ordering ---------------------------------------------------------
    def _on_header_clicked(self, column: int) -> None:
        """Ascending, then descending, then back to the channel order."""
        if self._sort is None or self._sort[0] != column:
            self._set_sort((column, False))
        elif not self._sort[1]:
            self._set_sort((column, True))
        else:
            self._set_sort(None)
        self._reorder()

    def _set_sort(self, sort: tuple[int, bool] | None) -> None:
        self._sort = sort
        header = self.header()
        header.setSortIndicatorShown(sort is not None)
        if sort is not None:
            order = Qt.SortOrder.DescendingOrder if sort[1] else Qt.SortOrder.AscendingOrder
            header.setSortIndicator(sort[0], order)
        # Dragging a sorted view would have no one position to put the row at.
        self.setDragEnabled(sort is None)

    def _sort_key(self, item: QTreeWidgetItem, column: int):
        name = item.data(_COL_NAME, _NAME)
        if column == _COL_NAME:
            return _natural(name)
        if column == _COL_TYPE:
            return item.text(_COL_TYPE)
        if column == _COL_CHANNEL:
            return "RGB".index(item.text(column)) if item.text(column) else 3
        # A level column: those that have it first. The single column: by the finest
        # level a variable has, then the next, which is the same comparison in turn.
        levels = self._dataset.levels
        if self._levels_view == "columns":
            return name not in levels[column - _COL_LEVELS].variables
        return tuple(name not in level.variables for level in levels)

    def _reorder(self) -> None:
        # Channel order first, so rows that compare equal keep it, both ways round.
        items = sorted(self._items(), key=lambda item: item.data(_COL_NAME, _RANK))
        if self._sort is not None:
            column, descending = self._sort
            items.sort(key=lambda item: self._sort_key(item, column), reverse=descending)
        hidden = {item.data(_COL_NAME, _NAME) for item in self._items() if item.isHidden()}
        current = self.currentItem()
        while self.topLevelItemCount():
            self.takeTopLevelItem(0)
        self.addTopLevelItems(items)
        for item in items:
            item.setHidden(item.data(_COL_NAME, _NAME) in hidden)
        if current is not None:
            self.setCurrentItem(current)

    def dropEvent(self, event) -> None:
        super().dropEvent(event)
        self.adopt_row_order()

    def adopt_row_order(self) -> None:
        """Make the order on screen the channel order, as after a drag."""
        blocked = self.blockSignals(True)
        try:
            for rank, item in enumerate(self._items()):
                item.setData(_COL_NAME, _RANK, rank)
        finally:
            self.blockSignals(blocked)
        self._update_channels()
        self.selectionEdited.emit()
