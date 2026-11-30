"""Pixel timeseries in QGIS: the Timeseries panel, its map tool, menu and plot.

The read through the cube needs no QGIS and is tested in ``test_profile.py``,
whose small NetCDF cubes these tests reuse.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

pytest.importorskip("qgis.core")
pytest.importorskip("netCDF4")

from datacube_viewer.core import DatasetReader
from tests.fixture_store import write_small_netcdf
from tests.test_profile import NX, NY, RES, X0, Y0, _write_4d

pytestmark = pytest.mark.gui


@pytest.fixture
def gui(qgis_app):
    pytest.importorskip("qgis.gui")
    return qgis_app


@pytest.fixture
def layers(gui, tmp_path, clean_handle_cache):
    from datacube_viewer.layeruri import ERROR_PROPERTY, LayerUri
    from datacube_viewer.provider import create_layer

    made = {}
    for name, path, bands in (
        ("cube", write_small_netcdf(tmp_path / "cube.nc", steps=5), ("temperature",)),
        ("both", str(tmp_path / "cube.nc"), ("temperature", "humidity")),
        ("cube4d", _write_4d(tmp_path / "cube4d.nc"), ("value",)),
    ):
        layer = create_layer(LayerUri(store_uri=path, bands=bands, kind="netcdf"), name)
        assert layer.isValid(), layer.customProperty(ERROR_PROPERTY, "")
        made[name] = layer
    yield made
    made.clear()


class _Iface:
    def __init__(self, canvas, active=None):
        from qgis.gui import QgsMessageBar

        self._canvas = canvas
        self.active = active
        self.bar = QgsMessageBar()

    def messageBar(self):
        return self.bar

    def mapCanvas(self):
        return self._canvas

    def activeLayer(self):
        return self.active


@pytest.fixture
def canvas(layers):
    from qgis.gui import QgsMapCanvas

    widget = QgsMapCanvas()
    widget.resize(400, 300)
    widget.setDestinationCrs(layers["cube"].crs())
    widget.setLayers([layers["cube4d"], layers["cube"]])
    widget.setExtent(layers["cube"].extent())
    yield widget
    widget.deleteLater()


@pytest.fixture
def dock(canvas, layers):
    from datacube_viewer.gui import ProfileDock

    widget = ProfileDock(_Iface(canvas, layers["cube"]))
    widget._run_inline = True
    messages: list[tuple[str, bool]] = []
    widget.message.connect(lambda text, error: messages.append((text, error)))
    widget.messages = messages  # type: ignore[attr-defined]
    yield widget
    widget.teardown()
    widget.deleteLater()


def _point(col: int, row: int):
    from qgis.core import QgsPointXY

    return QgsPointXY(X0 + RES * (col + 0.5), Y0 - RES * (row + 0.5))


def _markers(canvas) -> list:
    from qgis.gui import QgsVertexMarker

    return [item for item in canvas.scene().items() if isinstance(item, QgsVertexMarker)]


def test_the_menu_offers_each_layer_under_the_click_and_its_axes(canvas, layers) -> None:
    from qgis.PyQt.QtWidgets import QMenu

    from datacube_viewer.gui import MENU_TITLE, layers_at, populate_menu

    found = layers_at(canvas, _point(1, 1), active=layers["cube"])
    # The selected layer first, then the rest top-down.
    assert found == [layers["cube"], layers["cube4d"]]
    assert layers_at(canvas, _point(-5, -5)) == []

    picked = []
    menu = QMenu()
    sub = populate_menu(
        menu, found, lambda layer, axis, variable: picked.append((layer.name(), axis, variable))
    )
    assert sub is not None and sub.title() == MENU_TITLE
    entries = [a.text() for a in sub.actions()]
    assert entries == [
        "cube",
        "Along time (5 steps)",
        "cube4d",
        "Along sensor (3 steps)",
        "Along time (4 steps)",
    ]
    next(a for a in sub.actions() if a.text() == "Along sensor (3 steps)").trigger()
    assert picked == [("cube4d", "sensor", None)]
    assert populate_menu(QMenu(), [], lambda *_: None) is None


def test_the_menu_can_list_variables_first(canvas, layers) -> None:
    from qgis.PyQt.QtGui import QIcon, QPixmap
    from qgis.PyQt.QtWidgets import QMenu

    from datacube_viewer.gui import layers_at, populate_menu

    found = layers_at(canvas, _point(1, 1), active=layers["cube"])
    picked = []
    icon = QIcon(QPixmap(8, 8))
    menu = QMenu()  # keep it alive: sub-menus die with their parent
    sub = populate_menu(
        menu,
        found,
        lambda layer, axis, variable: picked.append((layer.name(), axis, variable)),
        "per-variable",
        icon,
    )
    assert sub is not None and not sub.icon().isNull()
    assert [a.text() for a in sub.actions()] == ["temperature", "value"]
    temperature, value = (a.menu() for a in sub.actions())
    assert [a.text() for a in temperature.actions()] == ["Along time (5 steps)"]
    assert [a.text() for a in value.actions()] == ["Along sensor (3 steps)", "Along time (4 steps)"]
    value.actions()[0].trigger()
    assert picked == [("cube4d", "sensor", "value")]


def test_list_columns_can_be_hidden_and_the_choice_is_remembered(dock) -> None:
    from datacube_viewer import settings

    rows = dock.series_list()
    settings.set_hidden_series_columns([])
    try:
        dock.set_column_shown(2, False)
        dock.set_column_shown(0, False)  # the series column stays
        assert rows.isColumnHidden(2) and not rows.isColumnHidden(0)
        assert settings.hidden_series_columns() == {"Slice"}
        dock._apply_hidden_columns()
        assert rows.isColumnHidden(2) and not rows.isColumnHidden(1)
        dock.set_column_shown(2, True)
        assert settings.hidden_series_columns() == frozenset()
    finally:
        settings.set_hidden_series_columns([])


def test_the_slice_column_names_the_held_label_when_there_is_one() -> None:
    from datacube_viewer.gui.profile_panel import _held_text

    fixed = {"sensor": 1, "time": 3}
    assert _held_text(fixed, {"sensor": "AMSR2"}) == "sensor=AMSR2, time=3"
    assert _held_text(fixed) == "sensor=1, time=3"


def test_there_is_no_limit_on_series_and_colours_repeat_with_another_shape(dock, layers) -> None:
    from datacube_viewer.gui.profile_plot import active_palette, series_colour, series_marker

    for i in range(10):
        assert dock.pick(layers["cube"], "time", _point(i % NX, 1))
    series = dock.plot().series()
    assert len(series) == 10 and [s.slot for s in series] == list(range(10))
    size = len(active_palette().colours)
    assert series_colour(0, False) == series_colour(size, False)
    assert series_marker(0) != series_marker(size)


def test_the_palette_is_chosen_remembered_and_recolours_the_markers(dock, canvas, layers) -> None:
    from datacube_viewer import settings
    from datacube_viewer.gui.profile_plot import series_colour, use_palette

    try:
        assert dock.pick(layers["cube"], "time", _point(2, 1))
        before = series_colour(0, False)
        dock.set_palette("viridis")
        assert settings.series_palette() == "viridis"
        assert series_colour(0, False) != before
        assert _markers(canvas)[0].fillColor() == series_colour(0, False)
        dock.set_palette("no-such-palette")  # falls back rather than failing
        assert series_colour(0, False) == before
    finally:
        settings.set_series_palette("default")
        use_palette("default")


def test_pointing_at_a_line_or_row_emphasises_it_and_its_marker(dock, canvas, layers) -> None:
    from qgis.PyQt.QtCore import QPointF

    from datacube_viewer.gui.profile_panel import MARKER_SIZE, MARKER_SIZE_EMPHASISED

    dock.resize(500, 400)
    dock.show()
    assert dock.pick(layers["cube"], "time", _point(2, 1))
    assert dock.pick(layers["cube"], "time", _point(3, 4))
    plot = dock.plot()
    plot.grab()  # a paint, so the plot knows where its lines are
    first, second = plot.series()
    rect, xlo, xhi = plot._last_geometry
    ylo, yhi = plot._last_y

    def at(series, i):
        x = rect.left() + (series.positions[i] - xlo) / (xhi - xlo) * rect.width()
        y = rect.bottom() - (series.values[i] - ylo) / (yhi - ylo) * rect.height()
        return QPointF(x, y)

    assert plot.series_at(at(first, 2)) is first
    assert plot.series_at(at(second, 2)) is second
    assert plot.series_at(QPointF(rect.left() + 2, rect.top() - 30)) is None

    plot.hovered.emit(second.key)
    assert plot.emphasis() == {second.key}
    assert sorted(p.marker_size for p in dock._picks) == [MARKER_SIZE, MARKER_SIZE_EMPHASISED]
    assert len(_markers(canvas)) == 2  # replaced, not added to
    dock._on_row_entered(dock.series_list().topLevelItem(0), 0)
    assert plot.emphasis() == {first.key}
    dock._emphasise(None)
    assert plot.emphasis() == frozenset()
    assert {p.marker_size for p in dock._picks} == {MARKER_SIZE}
    assert len(_markers(canvas)) == 2
    dock.hide()


def test_pointing_at_a_marker_on_the_map_emphasises_its_lines(dock, canvas, layers) -> None:
    from datacube_viewer.gui.profile_panel import MARKER_SIZE, MARKER_SIZE_EMPHASISED

    assert dock.pick(layers["both"], "time", _point(2, 1))  # two lines, one marker
    assert dock.pick(layers["cube"], "time", _point(4, 4))
    both, cube = dock._picks
    plot = dock.plot()

    canvas.xyCoordinates.emit(_point(2, 1))
    assert plot.emphasis() == set(both.keys) and len(both.keys) == 2
    assert (both.marker_size, cube.marker_size) == (MARKER_SIZE_EMPHASISED, MARKER_SIZE)
    assert dock.pick_under(_point(4, 4)) is cube
    assert dock.pick_under(_point(0, 0)) is None

    canvas.xyCoordinates.emit(_point(4, 4))
    assert plot.emphasis() == set(cube.keys)
    assert (both.marker_size, cube.marker_size) == (MARKER_SIZE, MARKER_SIZE_EMPHASISED)

    canvas.xyCoordinates.emit(_point(0, 0))
    assert plot.emphasis() == frozenset()
    assert {p.marker_size for p in dock._picks} == {MARKER_SIZE}


def test_right_clicking_a_marker_offers_to_remove_its_series(dock, canvas, layers) -> None:
    from qgis.PyQt.QtWidgets import QMenu

    assert dock.pick(layers["both"], "time", _point(2, 1))  # two lines
    assert dock.pick(layers["cube"], "time", _point(4, 4))
    both, cube = dock._picks

    menu = QMenu()
    assert dock.add_remove_action(menu, _point(0, 0)) is None and menu.isEmpty()
    action = dock.add_remove_action(menu, _point(2, 1))
    assert action is not None and "#1" in action.text() and "both" in action.text()
    dock._emphasise(both.keys)
    action.trigger()
    assert dock._picks == [cube] and dock.series_count() == 1
    assert len(_markers(canvas)) == 1
    assert dock.plot().emphasis() == frozenset()


def test_the_list_removes_the_selected_rows_on_delete_or_from_its_menu(dock, layers) -> None:
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtGui import QKeySequence

    for col in range(3):
        assert dock.pick(layers["cube"], "time", _point(col, 1))
    rows = dock.series_list()
    action = dock._remove_action
    assert action in rows.actions()
    assert action.shortcut() == QKeySequence(QKeySequence.StandardKey.Delete)
    assert action.shortcutContext() == Qt.ShortcutContext.WidgetShortcut
    assert rows.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu

    rows.topLevelItem(0).setSelected(True)
    rows.topLevelItem(2).setSelected(True)
    action.trigger()
    assert [s.label for s in dock.plot().series()] == ["#2 cube"]
    assert dock.series_count() == 1 and rows.topLevelItemCount() == 1


def test_series_go_with_their_layer(dock, canvas, layers) -> None:
    from qgis.core import QgsProject

    assert dock.pick(layers["cube"], "time", _point(2, 1))
    assert dock.pick(layers["both"], "time", _point(3, 4))  # two lines
    assert dock.series_count() == 3 and len(_markers(canvas)) == 2

    # What QGIS emits as a layer leaves the project.
    QgsProject.instance().layerWillBeRemoved.emit(layers["both"].id())
    assert [s.label for s in dock.plot().series()] == ["#1 cube"]
    assert dock.series_count() == 1 and len(_markers(canvas)) == 1
    assert dock.series_list().topLevelItemCount() == 1

    QgsProject.instance().layerWillBeRemoved.emit(layers["cube"].id())
    assert dock.series_count() == 0 and _markers(canvas) == []


def test_a_series_is_named_in_the_list_and_an_empty_name_restores_it(dock, layers) -> None:
    from qgis.PyQt.QtCore import Qt

    assert dock.pick(layers["cube"], "time", _point(2, 1))
    rows = dock.series_list()
    item = rows.topLevelItem(0)
    # Editing needs the item to allow it, and only the first cell opens an editor.
    assert item.flags() & Qt.ItemFlag.ItemIsEditable
    assert rows.editTriggers() == rows.EditTrigger.NoEditTriggers

    item.setText(0, "  Forest plot ")  # what the editor does on accept
    series = dock.plot().series()[0]
    assert series.label == "Forest plot" and rows.topLevelItem(0).text(0) == "Forest plot"
    assert "Forest plot" in dock.plot().readout(0.0, [(series, 0)])
    assert any("Forest plot" in row for row in dock.rows()[1:])

    rows.topLevelItem(0).setText(0, "")
    assert dock.plot().series()[0].label == "#1 cube"
    assert rows.topLevelItem(0).text(0) == "#1 cube"

    dock.rename(series.key, "Meadow")
    assert dock.plot().series()[0].label == "Meadow" and rows.topLevelItem(0).text(0) == "Meadow"
    # Ticking the box leaves the name alone.
    rows.topLevelItem(0).setCheckState(0, Qt.CheckState.Unchecked)
    assert dock.plot().series()[0].label == "Meadow" and not dock.plot().series()[0].visible


def test_picks_are_saved_in_the_project_and_read_again(dock, canvas, layers) -> None:
    import json

    from qgis.core import QgsProject
    from qgis.PyQt.QtCore import Qt
    from qgis.PyQt.QtXml import QDomDocument

    project = QgsProject.instance()
    cube, both = layers["cube"], layers["both"]
    project.addMapLayer(cube, False)
    project.addMapLayer(both, False)
    try:
        assert dock.pick(cube, "time", _point(2, 1))
        assert dock.pick(both, "time", _point(3, 4))  # two lines
        dock.rename(dock.plot().series()[0].key, "Forest")
        dock.series_list().topLevelItem(2).setCheckState(0, Qt.CheckState.Unchecked)
        before = [(s.label, s.slot, s.visible, s.values.tolist()) for s in dock.plot().series()]
        rows_before = [
            [dock.series_list().topLevelItem(i).text(c) for c in range(4)] for i in range(3)
        ]

        doc = QDomDocument()
        root = doc.createElement("qgis")
        doc.appendChild(root)
        dock._on_project_write(doc)
        saved = json.loads(
            doc.elementsByTagName("datacubeViewerTimeseries").at(0).toElement().text()
        )
        assert [p["number"] for p in saved["picks"]] == [1, 2]
        assert "values" not in json.dumps(saved)  # picks, not data

        dock.clear()
        assert dock.series_count() == 0 and _markers(canvas) == []

        dock._on_project_read(doc)
        assert dock.series_count() == 0  # not yet: it waits for the event loop
        dock._restore_pending()
        assert [
            (s.label, s.slot, s.visible, s.values.tolist()) for s in dock.plot().series()
        ] == before
        assert [
            [dock.series_list().topLevelItem(i).text(c) for c in range(4)] for i in range(3)
        ] == rows_before
        assert len(_markers(canvas)) == 2
        # Picking on goes on from the highest number saved.
        assert dock.pick(cube, "time", _point(0, 0))
        assert dock.plot().series()[-1].label == "#3 cube"
    finally:
        project.takeMapLayer(cube)
        project.takeMapLayer(both)


def test_a_pick_whose_layer_is_gone_is_left_out_with_a_message(dock, layers) -> None:
    state = {
        "version": 1,
        "axis": "time",
        "picks": [
            {
                "number": 1,
                "layer": "no-such-layer",
                "layer_name": "vanished",
                "axis": "time",
                "variable": None,
                "point": [0.0, 0.0],
                "indices": {},
                "series": [],
            }
        ],
    }
    assert dock.restore_state(state) == 0
    assert dock.series_count() == 0
    assert dock.messages and "vanished" in dock.messages[-1][0] and dock.messages[-1][1]
    assert dock.restore_state({"version": 99, "picks": []}) == 0  # a format from the future


def test_a_variable_picked_by_name_reads_only_it(dock, layers) -> None:
    assert dock.pick(layers["both"], "time", _point(3, 4), variable="humidity")
    assert [s.label for s in dock.plot().series()] == ["#1 both · humidity"]
    assert not dock.pick(layers["both"], "time", _point(3, 4), variable="nope")


def test_the_layers_setting_narrows_the_candidates(canvas, layers) -> None:
    from datacube_viewer.gui import candidate_layers, layers_at

    class _Tree:
        def selectedLayers(self):
            return [layers["cube4d"]]

    class _Window(_Iface):
        def layerTreeView(self):
            return _Tree()

    iface = _Window(canvas)
    point = _point(1, 1)
    selected = candidate_layers(canvas, "selected", iface)
    assert layers_at(canvas, point, candidates=selected) == [layers["cube4d"]]
    assert candidate_layers(canvas, "selected") == []
    assert candidate_layers(canvas, "visible") == canvas.layers()


def test_each_pick_adds_series_and_a_marker(dock, canvas, layers) -> None:
    assert dock.pick(layers["cube"], "time", _point(2, 1))
    assert dock.series_count() == 1 and not dock.isHidden()
    assert len(_markers(canvas)) == 1
    assert dock.pick(layers["both"], "time", _point(3, 4))
    # One series per band, one marker per pick.
    assert dock.series_count() == 3
    assert len(_markers(canvas)) == 2
    labels = [s.label for s in dock.plot().series()]
    assert labels == ["#1 cube", "#2 both · temperature", "#2 both · humidity"]
    assert [s.slot for s in dock.plot().series()] == [0, 1, 2]
    np.testing.assert_array_equal(dock.plot().series()[0].values, np.arange(5) * NX * NY + NX + 2)
    rows = dock.series_list()
    assert rows.topLevelItem(0).text(1) == "(2, 1)"
    assert rows.topLevelItem(0).text(3) == "5/5"

    dock.remove([dock.plot().series()[1].key])
    assert len(_markers(canvas)) == 2  # humidity still holds the second pick
    dock.remove([dock.plot().series()[1].key])
    assert len(_markers(canvas)) == 1
    # The freed colours are handed out again, lowest first.
    assert dock.pick(layers["cube"], "time", _point(0, 0))
    assert [s.slot for s in dock.plot().series()] == [0, 1]
    dock.clear()
    assert dock.series_count() == 0 and _markers(canvas) == []


def test_series_along_another_axis_wait_for_the_axis_to_be_chosen(dock, layers) -> None:
    dock.pick(layers["cube4d"], "time", _point(5, 3))
    dock.pick(layers["cube4d"], "sensor", _point(5, 3))
    assert dock.current_axis() == "sensor"
    assert [s.label for s in dock.plot().series()] == ["#2 cube4d"]
    combo = dock._axis_combo
    combo.setCurrentIndex(combo.findData("time"))
    assert [s.label for s in dock.plot().series()] == ["#1 cube4d"]
    assert dock.series_list().topLevelItem(1).isDisabled()
    # Held where the layer's sliders were: sensor 0 by default.
    assert dock.series_list().topLevelItem(0).text(2).startswith("sensor=0")


def test_a_failed_read_is_reported_not_raised(dock, layers) -> None:
    assert dock.pick(layers["cube"], "time", _point(-20, 0))
    assert dock.series_count() == 0
    assert "outside" in dock.messages[-1][0] and dock.messages[-1][1]


def _wait_for(condition, seconds: float = 10.0) -> None:
    from qgis.PyQt.QtCore import QCoreApplication

    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        QCoreApplication.processEvents()
        time.sleep(0.01)


@pytest.fixture
def slow_read(dock, monkeypatch):
    """Picks that run as real tasks and hold at their first batch until released."""
    from datacube_viewer.gui import profile_panel

    release = threading.Event()
    real = profile_panel.read_profiles

    def held(reader, variables, axis, x, y, indices, progress):
        progress(0.0, (1, 6, 8))
        assert release.wait(10.0)
        return real(reader, variables, axis, x, y, indices, progress)

    monkeypatch.setattr(profile_panel, "read_profiles", held)
    dock._run_inline = False
    yield release
    release.set()
    _wait_for(lambda: not profile_panel._RUNNING)


def _flush() -> None:
    """Run pending events, deferred deletions included."""
    from qgis.PyQt.QtCore import QCoreApplication, QEvent

    QCoreApplication.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _slow_pick(dock, layers):
    """Pick, and wait for the slow-read message: ``(notice, its progress bar)``."""
    from datacube_viewer.gui.profile_panel import SlowReadProgress

    dock._slow_after_ms = 50
    assert dock.pick(layers["cube"], "time", _point(1, 1))
    _wait_for(lambda: dock._slow_notices)
    (notice,) = dock._slow_notices.values()
    return notice, notice.findChild(SlowReadProgress)


def test_a_slow_pick_says_so_in_the_message_bar(dock, layers, slow_read) -> None:
    notice, progress = _slow_pick(dock, layers)
    bar = dock._iface.messageBar()
    assert bar.currentItem() == notice
    # The task reports its chunks as soon as it runs, before the first read is back.
    assert notice.text() == (
        "Slow timeseries extraction (current chunk size 1×6×8). "
        "Consider re-chunking your data for faster access"
    )
    assert (progress.minimum(), progress.maximum()) == (0, 0), "busy, not 0%"

    (task,) = dock._tasks.values()
    task.setProgress(40.0)
    progress.poll()
    assert (progress.maximum(), progress.value()) == (100, 40)

    slow_read.set()
    _wait_for(lambda: dock.series_count() == 1)
    _flush()
    assert not dock._slow_notices and not bar.items()
    assert not dock.messages


def test_cancelling_a_slow_pick_adds_nothing(dock, layers, slow_read) -> None:
    from qgis.PyQt.QtWidgets import QPushButton

    notice, _ = _slow_pick(dock, layers)
    next(b for b in notice.findChildren(QPushButton) if b.text() == "Cancel").click()
    _flush()
    assert not dock._iface.messageBar().items(), "gone before the read has stopped"
    slow_read.set()
    _wait_for(lambda: not dock._tasks)
    assert dock.series_count() == 0
    assert not dock.messages, "cancelling is not an error"


@pytest.mark.parametrize("how", ["closed", "cleared"])
def test_losing_the_message_does_not_stop_the_read(dock, layers, slow_read, how) -> None:
    from qgis.PyQt import sip

    notice, _ = _slow_pick(dock, layers)
    bar = dock._iface.messageBar()
    if how == "closed":
        bar.popWidget(notice)  # its close button
    else:
        bar.clearWidgets()
    _flush()
    assert sip.isdeleted(notice)
    slow_read.set()
    _wait_for(lambda: dock.series_count() == 1)


def test_tearing_the_dock_down_removes_the_message(dock, layers, slow_read) -> None:
    _slow_pick(dock, layers)
    dock.teardown()
    _flush()
    assert not dock._iface.messageBar().items()


def test_a_quick_pick_shows_no_message(dock, layers) -> None:
    dock._run_inline = False
    dock._slow_after_ms = 300
    dock.pick(layers["cube"], "time", _point(1, 1))
    _wait_for(lambda: dock.series_count() == 1)
    end = time.monotonic() + 0.5
    _wait_for(lambda: time.monotonic() > end)
    assert not dock._slow_notices and not dock._iface.messageBar().items()


def test_a_layer_opened_by_older_plugin_code_is_explained(dock, layers, monkeypatch) -> None:
    """After a plugin update or reload, an open layer keeps its old reader."""
    monkeypatch.delattr(DatasetReader, "read_along")
    assert not dock.pick(layers["cube"], "time", _point(2, 1))
    assert dock.series_count() == 0
    assert "earlier version" in dock.messages[-1][0] and dock.messages[-1][1]


def test_values_export_as_long_rows(dock, layers) -> None:
    dock.pick(layers["cube"], "time", _point(2, 1))
    rows = dock.rows()
    assert rows[0][:3] == ["series", "layer", "variable"]
    assert len(rows) == 1 + 5
    assert rows[1][-2:] == ["2024-01-01", repr(float(NX + 2))]
    text = dock.values_text(",")
    assert text.splitlines()[0].startswith("series,layer,variable,x,y")


def test_the_map_tool_follows_the_axis_the_panel_shows(dock, canvas, layers) -> None:
    from qgis.core import QgsPointXY

    dock._iface.active = layers["cube4d"]
    dock.pick(layers["cube4d"], "sensor", _point(1, 1))
    assert dock.pick_at(_point(2, 2))
    assert [s.label for s in dock.plot().series()] == ["#1 cube4d", "#2 cube4d"]
    assert dock.series_list().topLevelItem(1).text(2).startswith("time=")
    assert not dock.pick_at(QgsPointXY(0.0, 0.0))


def test_hovering_reads_out_every_series_at_that_step(dock, layers) -> None:
    from qgis.PyQt.QtGui import QImage, QPainter

    dock.pick(layers["cube"], "time", _point(2, 1))
    dock.pick(layers["cube"], "time", _point(3, 1))
    plot = dock.plot()
    plot.resize(500, 300)
    image = QImage(500, 300, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    plot.render_plot(painter)
    painter.end()

    rect, lo, hi = plot._last_geometry
    third = plot.series()[0].positions[2]
    found = plot.hover_at(rect.left() + (third - lo) / (hi - lo) * rect.width() + 3)
    assert found is not None
    anchor, hits = found
    assert anchor == third and [i for _, i in hits] == [2, 2]
    readout = plot.readout(anchor, hits)
    assert "2024-01-03" in readout and "#2 cube" in readout
    assert str(2 * NX * NY + NX + 3) in readout

    plot.zoom(third, 0.5)
    zoomed = plot.x_range()
    assert zoomed[1] - zoomed[0] == pytest.approx((hi - lo) / 2)
    plot.reset_view()
    assert plot.x_range() == (lo, hi)


# ------------------------------------------------------------ follow and fan-out
@pytest.fixture
def in_project(layers):
    """cube4d in the project: following looks a pick's layer up there by id."""
    from qgis.core import QgsProject

    project = QgsProject.instance()
    project.addMapLayer(layers["cube4d"], False)
    yield
    project.removeMapLayer(layers["cube4d"].id())


def _sensor(layer, value: int) -> None:
    # False just means the layer was already on that sensor.
    layer.dataProvider().setIndices({"sensor": value})


def test_a_series_follows_the_layers_slider_by_default(dock, layers, in_project) -> None:
    from datacube_viewer.gui.profile_panel import FOLLOW_MARK

    layer = layers["cube4d"]
    _sensor(layer, 0)
    dock.pick(layer, "time", _point(5, 3))
    (series,) = dock.plot().series()
    assert series.live
    np.testing.assert_array_equal(series.values, 0 + 100 * np.arange(4) + 35)
    assert dock.series_list().topLevelItem(0).text(2) == "sensor=0" + FOLLOW_MARK

    _sensor(layer, 2)
    dock.on_slice_changed(layer)
    dock._apply_follow()
    np.testing.assert_array_equal(dock.plot().series()[0].values, 2000 + 100 * np.arange(4) + 35)
    assert dock.series_list().topLevelItem(0).text(2) == "sensor=2" + FOLLOW_MARK


def test_a_pinned_series_stays_where_it_was_picked(dock, layers) -> None:
    layer = layers["cube4d"]
    _sensor(layer, 1)
    dock.pick(layer, "time", _point(5, 3), follow=False)
    assert not dock.plot().series()[0].live
    _sensor(layer, 2)
    dock.on_slice_changed(layer)
    dock._apply_follow()
    np.testing.assert_array_equal(dock.plot().series()[0].values, 1000 + 100 * np.arange(4) + 35)


def test_the_setting_decides_what_a_new_series_does(dock, layers) -> None:
    from datacube_viewer import settings

    try:
        settings.set_series_slice("pin")
        dock.pick(layers["cube4d"], "time", _point(5, 3))
        assert not dock.plot().series()[0].live
    finally:
        settings.set_series_slice("follow")


def test_a_series_is_pinned_and_set_to_follow_again_from_the_list(dock, layers, in_project) -> None:
    layer = layers["cube4d"]
    _sensor(layer, 0)
    dock.pick(layer, "time", _point(5, 3))
    key = dock.plot().series()[0].key
    dock.set_follow([key], False)
    assert not dock.plot().series()[0].live
    _sensor(layer, 1)
    dock.on_slice_changed(layer)
    dock._apply_follow()
    np.testing.assert_array_equal(dock.plot().series()[0].values, 100 * np.arange(4) + 35)
    dock.set_follow([key], True)  # reads at the slice the layer is on now
    np.testing.assert_array_equal(dock.plot().series()[0].values, 1000 + 100 * np.arange(4) + 35)


def test_a_layer_without_other_axes_has_nothing_to_follow(dock, layers) -> None:
    dock.pick(layers["cube"], "time", _point(2, 1))
    assert not dock.plot().series()[0].live


def test_applying_to_an_axis_makes_a_pinned_series_for_each_value(dock, layers, in_project) -> None:
    layer = layers["cube4d"]
    _sensor(layer, 0)
    dock.pick(layer, "time", _point(5, 3))
    key = dock.plot().series()[0].key
    assert dock._fan_axes(dock._picks_of([key])) == ["sensor"]
    assert dock.fan_out([key], "sensor", [1, 2]) == 2
    series = dock.plot().series()
    assert len(series) == 3
    assert [s.live for s in series] == [True, False, False]
    assert [s.slot for s in series] == [0, 1, 2]  # styles of their own
    assert series[1].label.endswith("sensor=1") and series[2].label.endswith("sensor=2")
    np.testing.assert_array_equal(series[2].values, 2000 + 100 * np.arange(4) + 35)
    # The one that follows moves; the copies stay.
    _sensor(layer, 1)
    dock.on_slice_changed(layer)
    dock._apply_follow()
    values = [s.values for s in dock.plot().series()]
    np.testing.assert_array_equal(values[0], 1000 + 100 * np.arange(4) + 35)
    np.testing.assert_array_equal(values[2], 2000 + 100 * np.arange(4) + 35)


def test_follow_and_clone_names_are_saved_in_the_project(dock, layers, in_project) -> None:
    layer = layers["cube4d"]
    _sensor(layer, 0)
    dock.pick(layer, "time", _point(5, 3))
    dock.fan_out([dock.plot().series()[0].key], "sensor", [2])
    state = dock.to_state()
    assert [(p["follow"], p["suffix"]) for p in state["picks"]] == [(True, ""), (False, "sensor=2")]
    dock.clear()
    assert dock.restore_state(state) == 2
    assert [s.live for s in dock.plot().series()] == [True, False]
    assert dock.plot().series()[1].label.endswith("sensor=2")
