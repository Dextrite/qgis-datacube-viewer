"""Plugin entry point: registration, menu wiring and teardown.

Everything here is about QGIS lifecycle. The rules that matter:

* The provider is registered in :meth:`initGui`. :meth:`unload` asks for it to be
  removed, but QGIS exposes no unregister API, so in practice the key stays in the
  registry for the session. What makes the Plugin Reloader still work is that the
  registered factory looks the provider class up lazily rather than capturing it.
* Missing ``zarr``/``icechunk`` is reported once, in the message bar, with a button
  that opens platform-specific install instructions — not as a traceback in the log
  the first time someone tries to add a layer. The Plugin Manager cannot install
  PyPI packages, so this notice is the whole of the plugin's post-install setup and
  is treated as a feature rather than an error path. See
  :mod:`datacube_viewer.gui.dependencies`.
* Files dropped onto QGIS reach the plugin through a ``QgsCustomDropHandler``,
  which QGIS holds only by pointer: the plugin keeps the Python object alive and
  must unregister it in :meth:`unload`. See :mod:`datacube_viewer.gui.drop`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from qgis.core import Qgis, QgsMessageLog, QgsProject, QgsRasterLayer, QgsSettings
from qgis.PyQt.QtCore import QEventLoop, Qt, QTimer
from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction, QApplication, QPushButton

from . import PLUGIN_NAME
from .core import REMOTE_PACKAGES, SUPPRESS_KEY, DatacubeError
from .core.environment import python_too_old
from .layer_tree import apply_expansion
from .layeruri import ERROR_PROPERTY, INDEX_PROPERTY, PROVIDER_KEY, LayerUri

if TYPE_CHECKING:
    from .gui import DroppedStore

#: Tab name in the QGIS log panel. Same as the display name so that a message is
#: traceable to this plugin rather than to one of the similarly named others.
LOG_TAG = PLUGIN_NAME

#: Stable, unique key QGIS stores the toolbar's visibility and position under. It is
#: never shown to the user, and changing it would silently reset their layout, so it
#: does not track PLUGIN_NAME.
TOOLBAR_OBJECT_NAME = "DatacubeViewerToolbar"
_ICON_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "icons")


def _icon(name: str) -> QIcon:
    path = os.path.join(_ICON_DIR, name)
    return QIcon(path) if os.path.exists(path) else QIcon()


def _format_problems() -> list[str]:
    """Format libraries (``zarr``, ``netCDF4``) this interpreter cannot use, as report lines.

    When the Python itself is too old for zarr 3, that is the report: "found 2.10.3"
    would suggest an upgrade that pip cannot deliver on this Python.
    """
    problems = []
    too_old = python_too_old("zarr>=3")
    try:
        import zarr

        if int(zarr.__version__.split(".")[0]) < 3:
            problems.append(f"zarr>=3 ({too_old or f'found {zarr.__version__}'})")
    except ImportError:
        problems.append(f"zarr>=3 ({too_old})" if too_old else "zarr>=3")
    try:
        import netCDF4  # noqa: F401
    except ImportError:
        problems.append("netCDF4")
    return problems


def _too_old_sentence(names: list[str]) -> str:
    """ "zarr>=3 and icechunk need Python 3.11 or newer, and QGIS runs Python 3.10." """
    reason = python_too_old(names[0]) or ""
    if len(names) == 1:
        return f"{names[0]} {reason}."
    plural = reason.replace("needs", "need", 1)
    return f"{', '.join(names[:-1])} and {names[-1]} {plural}."


def can_open(kind: str) -> bool:
    """Whether this interpreter has the library that reads stores of this kind.

    Asked by the drop handler, so that a Zarr store dropped onto a QGIS without zarr 3
    goes to GDAL, which reads it, rather than to a dialog that cannot.
    """
    library = {"zarr": "zarr", "netcdf": "netCDF4", "icechunk": "icechunk"}.get(kind)
    if library is None:
        return False
    if library == "icechunk":
        return not any(m.startswith("icechunk") for m in optional_dependencies())
    return not any(m.startswith(library) for m in _format_problems())


def check_dependencies() -> list[str]:
    """What blocks the plugin entirely. Empty means "good to go".

    No single package is required: ``zarr`` opens Zarr, ``netCDF4`` opens NetCDF. Only
    when *neither* is usable can no store be opened, and then both are reported, since
    either one fixes it and the user may want the other too. ``icechunk`` is never
    blocking — without it the data layer raises a clear ``MissingDependencyError`` for
    Icechunk repositories only.
    """
    problems = _format_problems()
    return problems if len(problems) == 2 else []


def optional_dependencies() -> list[str]:
    """Missing packages that narrow what can be opened but do not disable the plugin."""
    missing = [] if check_dependencies() else _format_problems()
    try:
        import icechunk  # noqa: F401
    except ImportError:
        too_old = python_too_old("icechunk")
        missing.append(f"icechunk ({too_old})" if too_old else "icechunk")
    return missing


def remote_dependencies() -> list[str]:
    """Missing packages needed only for plain Zarr on ``s3://``, ``gs://`` and ``az://``.

    These never raise the startup notice on their own: someone who only opens local
    stores should not be told about s3fs at every launch. They are listed — and
    installed — by the instructions dialog, so the one command covers the whole plugin
    instead of sending remote users back here later.

    ``find_spec`` rather than ``import``, because importing ``s3fs`` pulls in
    aiobotocore and its botocore data files: a visible pause to answer a question that
    only needs the module to exist.
    """
    missing = []
    for name in REMOTE_PACKAGES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(name)
    return missing


@dataclass(frozen=True)
class _DialogJob:
    """One load dialog to show for a drop, waiting its turn in the queue.

    ``shared_with``: stores of the same structure that get whatever is added from
    ``store``.
    """

    store: str
    shared_with: tuple[str, ...] = ()


@contextlib.contextmanager
def _busy_cursor():
    """The wait cursor while the main thread is busy, restored however the work ends."""
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    # Show it now: the work ahead keeps the event loop from getting to it. User
    # input stays queued, so a second click on Add cannot run in between.
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class DatacubeViewerPlugin:
    """The object QGIS keeps for the lifetime of the plugin."""

    def __init__(self, iface):
        self.iface = iface
        self._actions: list[QAction] = []
        self._toolbar = None
        self._load_dialog = None
        self._registered = False
        #: Dock with the axis sliders. Held so ``unload`` can drop its signal
        #: connection before the Python object goes away — see gui.axis_panel.
        self._cube_dock = None
        #: Settings → Options page. Held because QGIS keeps only a pointer to it, and
        #: ``unload`` has to hand the same object back to unregister it.
        self._options_factory = None
        #: Drop handler, held for the same reason as the options factory.
        self._drop_handler = None
        #: Timeseries dock and its map tool. See gui.profile_panel.
        self._profile_dock = None
        self._profile_tool = None
        #: Background colour range work: the fit after a layer is added, and the
        #: clipping indicator. See gui.stretch_tasks.
        self._stretch = None
        #: Load dialogs still to show for dropped stores, and the one showing now.
        #: Counted so the title can say "2 of 5"; reset when the queue runs dry.
        self._dialog_jobs: list[_DialogJob] = []
        self._current_job: _DialogJob | None = None
        self._jobs_total = 0
        self._jobs_started = 0

    # ------------------------------------------------------------ lifecycle
    def initGui(self) -> None:
        from .provider import register_provider

        self._registered = register_provider()
        if not self._registered:
            self._log(f"Failed to register the '{PROVIDER_KEY}' data provider.", Qgis.Critical)

        add = QAction(_icon("open_cube.png"), "Add Datacube Layer…", self.iface.mainWindow())
        add.setToolTip("Load a datacube from a Zarr store, NetCDF file or Icechunk repository")
        add.triggered.connect(self.show_load_dialog)

        travel = QAction(_icon("history.png"), "Time Travel…", self.iface.mainWindow())
        travel.setToolTip("Switch the selected datacube layer to a different Icechunk snapshot")
        travel.triggered.connect(self.show_snapshot_dialog)

        setup = QAction("Install Python Dependencies…", self.iface.mainWindow())
        setup.setToolTip(
            "Install zarr, netCDF4, icechunk, fsspec and s3fs, or show the command that "
            "does it on this platform"
        )
        setup.triggered.connect(self.show_dependency_dialog)

        for action in (add, travel, setup):
            self.iface.addPluginToRasterMenu(PLUGIN_NAME, action)
            self._actions.append(action)

        # A toolbar of our own rather than iface.addRasterToolBarIcon(). The shared
        # Raster toolbar is where upstream put its single button, and with three
        # GeoZarr plugins installable side by side those icons are indistinguishable
        # once they sit next to each other. A named toolbar is labelled in View →
        # Toolbars, can be moved and hidden independently, and remembers that choice.
        # The dependency-install action stays menu-only: it is used once, if ever.
        self._toolbar = self.iface.addToolBar(PLUGIN_NAME)
        self._toolbar.setObjectName(TOOLBAR_OBJECT_NAME)
        for action in (add, travel):
            self._toolbar.addAction(action)

        from .gui import StretchService

        self._stretch = StretchService(self.iface.mainWindow())
        self._add_cube_dock()
        self._add_profile_dock()
        self._add_options_page()
        self._add_drop_handler()

        # Restoring a scrubbed slice when a project is read. The indices live in a
        # layer custom property rather than the data source string (see
        # INDEX_PROPERTY), so something has to put them back; layerWasAdded fires
        # after readLayerXml, so the property is already there by then, and it is a
        # no-op for a layer that was never scrubbed.
        QgsProject.instance().layerWasAdded.connect(self._on_layer_added)

        self._announce_dependencies()

    def _add_options_page(self) -> None:
        """Add the plugin's page to Settings → Options (QGIS's own plugin-settings hook)."""
        from .gui import DatacubeOptionsFactory

        self._options_factory = DatacubeOptionsFactory(_icon("cube_sliders.png"))
        self.iface.registerOptionsWidgetFactory(self._options_factory)

    def _add_drop_handler(self) -> None:
        """Have stores dropped onto QGIS open in the load dialog rather than in GDAL."""
        from .gui import DatacubeDropHandler

        self._drop_handler = DatacubeDropHandler(self.open_dropped, can_open)
        self.iface.registerCustomDropHandler(self._drop_handler)

    def _add_cube_dock(self) -> None:
        """Add the axis-slider dock, hidden until the user asks for it.

        Imported here rather than at module scope so that enabling the plugin does
        not pull in the whole ``gui`` package — and its ``qgis.gui`` dependency —
        during QGIS startup, which is the same reason the dialogs are imported
        inside their slots.

        The dock starts hidden: a panel that forces itself open on every launch is
        a panel the user closes once and resents twice. QGIS restores its own
        visibility from DOCK_OBJECT_NAME after this, so someone who left it open
        keeps it open. Adding a cube from the dialog is what opens it, unless the
        user turned that off in Settings → Options (see :meth:`_on_layers_requested`).
        """
        from .gui import DatacubeDock

        self._cube_dock = DatacubeDock(self.iface, self.iface.mainWindow(), self._stretch)
        self._cube_dock.historyRequested.connect(self.show_snapshot_dialog)
        self._cube_dock.variableRequested.connect(self.add_variable_next_to)
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._cube_dock)
        self._cube_dock.hide()

        # The dock's own toggle, so it appears in View → Panels and in the toolbar
        # with the same checked state rather than as a second, divergent control.
        toggle = self._cube_dock.toggleViewAction()
        toggle.setIcon(_icon("cube_sliders.png"))
        toggle.setText("Datacube Panel")
        toggle.setToolTip("Show the axis sliders for the selected datacube layer")
        self.iface.addPluginToRasterMenu(PLUGIN_NAME, toggle)
        self._actions.append(toggle)
        if self._toolbar is not None:
            self._toolbar.addAction(toggle)

    def _add_profile_dock(self) -> None:
        """Add the Timeseries dock, its map tool and the canvas right-click entry.

        The dock starts hidden, like the cube dock, and opens on the first pixel
        picked. The right-click entry rides on ``contextMenuAboutToShow``, which
        the canvas emits for any map tool that shows a context menu (Pan, and the
        dock's pick tool), so no tool has to be switched to get at it.
        """
        from .gui import ProfileDock

        canvas = self.iface.mapCanvas()
        self._profile_dock = ProfileDock(self.iface, self.iface.mainWindow())
        self._profile_dock.message.connect(self._on_profile_message)
        self.iface.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._profile_dock)
        self._profile_dock.hide()

        # The button only shows and hides the panel. Picking pixels is a button in
        # the panel, whose map tool stays active until another tool is chosen.
        toggle = self._profile_dock.toggleViewAction()
        toggle.setIcon(_icon("timeseries.png"))
        toggle.setText("Plot Series")
        toggle.setToolTip(
            "Show or hide the Timeseries panel, where pixels picked on the map are plotted"
        )
        self.iface.addPluginToRasterMenu(PLUGIN_NAME, toggle)
        self._actions.append(toggle)
        if self._toolbar is not None:
            self._toolbar.addAction(toggle)
        self._profile_tool = self._profile_dock.tool()
        # Series that follow the sliders are read again when these move.
        if self._cube_dock is not None:
            self._cube_dock.sliceChanged.connect(self._profile_dock.on_slice_changed)

        canvas.contextMenuAboutToShow.connect(self._on_canvas_menu)

    def _on_canvas_menu(self, menu, event) -> None:
        """Offer the timeseries of the pixel under a right-click, per layer and axis."""
        from . import settings
        from .gui import candidate_layers, layers_at, populate_menu

        if self._profile_dock is None:
            return
        point = event.mapPoint()
        canvas = self.iface.mapCanvas()
        # On a marker of the panel: remove its series. Listed ahead of the rest.
        self._profile_dock.add_remove_action(menu, point, _icon("timeseries.png"))
        candidates = candidate_layers(canvas, settings.plot_series_layers(), self.iface)
        layers = layers_at(canvas, point, self.iface.activeLayer(), candidates)
        populate_menu(
            menu,
            layers,
            lambda layer, axis, variable: self._profile_dock.pick(
                layer, axis, point, variable=variable
            ),
            settings.plot_series_levels(),
            _icon("timeseries.png"),
        )

    def _on_profile_message(self, text: str, error: bool) -> None:
        self.iface.messageBar().pushMessage(
            PLUGIN_NAME, text, level=Qgis.Warning if error else Qgis.Info, duration=6
        )

    def _on_layer_added(self, layer) -> None:
        """Re-apply a slice recorded in a project file, if there is one."""
        from .layeruri import UriError, decode_indices

        if not self._is_datacube_layer(layer):
            return
        if self._stretch is not None:
            self._stretch.watch(layer)
        recorded = layer.customProperty(INDEX_PROPERTY, "")
        if not recorded:
            return
        try:
            indices = decode_indices(str(recorded))
        except UriError as exc:
            self._log(
                f"Ignoring unreadable {INDEX_PROPERTY} on {layer.name()}: {exc}", Qgis.Warning
            )
            return
        provider = layer.dataProvider()
        if provider.setIndices(indices):
            layer.triggerRepaint()
            if self._profile_dock is not None:
                self._profile_dock.on_slice_changed(layer)
        elif error := provider.lastError():
            # The store no longer has the slice the project was saved on. Said out
            # loud: the layer is left on the slice it was created with, which is
            # not what the project showed.
            self._report_unrestored(layer, error)

    # ------------------------------------------------------------ onboarding
    def _announce_dependencies(self) -> None:
        """Tell the user what is missing, once, with a way to fix it.

        A modal dialog here would be wrong: ``initGui`` runs while QGIS is still
        starting up, and on a fresh profile several plugins would fight over the
        screen. So this is a message-bar item with a button, which is non-blocking and
        stays until dismissed, and the instructions open only if asked for.
        """
        missing = check_dependencies()
        optional = optional_dependencies()
        if not missing and not optional:
            return
        if not missing and QgsSettings().value(SUPPRESS_KEY, False, type=bool):
            # Only "no format library at all" is load-blocking. Once someone has said
            # they know an optional package is absent, nagging every launch is noise.
            return

        names = [m.split("(")[0].strip() for m in missing + optional]
        summary = ", ".join(names)
        too_old = [name for name in names if python_too_old(name)]
        widget = self.iface.messageBar().createMessage(
            PLUGIN_NAME,
            f"Python packages not available to QGIS: {summary}. "
            + (f"{_too_old_sentence(too_old)} " if too_old else "")
            + (
                "The plugin cannot open stores until this is fixed."
                if missing
                else "Everything else still works."
            ),
        )
        button = QPushButton("Show me how", widget)
        button.pressed.connect(lambda: self._on_notice_clicked(widget))
        widget.layout().addWidget(button)
        self.iface.messageBar().pushWidget(widget, Qgis.Critical if missing else Qgis.Warning)
        self._log(
            f"Missing packages: {summary}. Raster → {PLUGIN_NAME} → "
            "Install Python Dependencies… has the commands.",
            Qgis.Warning,
        )

    def _on_notice_clicked(self, notice) -> None:
        # Only this one: others, such as a slow timeseries read, stay.
        self.iface.messageBar().popWidget(notice)
        self.show_dependency_dialog(show_suppress=True)

    def show_dependency_dialog(self, show_suppress: bool = False) -> None:
        """Open the platform-specific install instructions."""
        from .gui import DependencyDialog

        dialog = DependencyDialog(
            check_dependencies(),
            optional_dependencies(),
            remote_dependencies(),
            self.iface.mainWindow(),
            show_suppress=show_suppress,
        )
        dialog.exec()
        if dialog.suppressed():
            QgsSettings().setValue(SUPPRESS_KEY, True)

    def unload(self) -> None:
        for action in self._actions:
            self.iface.removePluginRasterMenu(PLUGIN_NAME, action)
        self._actions.clear()

        if self._toolbar is not None:
            # deleteLater() rather than `del`: the toolbar is owned by the main
            # window, so dropping our reference alone would leave an empty bar behind
            # after the plugin is disabled, and a second one would appear on reload.
            self._toolbar.deleteLater()
            self._toolbar = None

        if self._options_factory is not None:
            self.iface.unregisterOptionsWidgetFactory(self._options_factory)
            self._options_factory = None

        if self._drop_handler is not None:
            self.iface.unregisterCustomDropHandler(self._drop_handler)
            self._drop_handler = None

        if self._cube_dock is not None:
            self._cube_dock.teardown()
            self.iface.removeDockWidget(self._cube_dock)
            self._cube_dock.deleteLater()
            self._cube_dock = None

        with contextlib.suppress(TypeError):  # never connected, or already dropped
            QgsProject.instance().layerWasAdded.disconnect(self._on_layer_added)
        with contextlib.suppress(TypeError):
            self.iface.mapCanvas().contextMenuAboutToShow.disconnect(self._on_canvas_menu)

        if self._profile_tool is not None:
            if self.iface.mapCanvas().mapTool() is self._profile_tool:
                self.iface.mapCanvas().unsetMapTool(self._profile_tool)
            self._profile_tool = None
        if self._profile_dock is not None:
            self._profile_dock.teardown()
            self.iface.removeDockWidget(self._profile_dock)
            self._profile_dock.deleteLater()
            self._profile_dock = None

        if self._stretch is not None:
            self._stretch.unload()
            self._stretch.deleteLater()
            self._stretch = None

        self._dialog_jobs.clear()
        self._current_job = None
        if self._load_dialog is not None:
            self._load_dialog.close()
            self._load_dialog = None

        if self._registered:
            from .provider import unregister_provider

            # QGIS 3.x has no way to unregister a data provider, so this usually
            # returns False and the provider key stays in the registry for the rest
            # of the session. Existing layers therefore keep working after the plugin
            # is disabled, and re-enabling it is a no-op. Reloading still picks up
            # code changes because the registered factory resolves the provider class
            # lazily — see provider._create_provider.
            unregister_provider()
            self._registered = False

    # --------------------------------------------------------------- slots
    def show_load_dialog(self) -> None:
        if check_dependencies():
            # Same instructions as the startup notice, rather than a second, shorter
            # and inevitably divergent copy of the advice.
            self.show_dependency_dialog()
            return

        from .gui import DatacubeLoadDialog

        if self._load_dialog is None:
            self._load_dialog = DatacubeLoadDialog(
                self.iface.mainWindow(), canvas=self.iface.mapCanvas()
            )
            self._load_dialog.layersRequested.connect(self._on_layers_requested)
            self._load_dialog.finished.connect(self._on_dialog_closed)
            self._load_dialog.skipRemainingRequested.connect(self._skip_remaining)
        self._load_dialog.show()
        self._load_dialog.raise_()
        self._load_dialog.activateWindow()

    def open_dropped(self, stores: Sequence[DroppedStore]) -> None:
        """Open the stores of one drop onto QGIS, each as its kind's drop action says.

        "all-layers" stores go straight onto the map. "open-dialog" stores go to the
        load dialog: one shared dialog when they match and "One dialog for matching
        files" is on, otherwise one dialog each, in turn.
        """
        made: list[QgsRasterLayer] = []
        for store in stores:
            if store.action == "all-layers":
                made.extend(self.add_all_layers(store.path, store.kind))
        if made:
            self._reveal(made)
        to_dialog = [store for store in stores if store.action == "open-dialog"]
        if to_dialog:
            self._queue_dialogs(self._plan_dialogs(to_dialog))

    def _plan_dialogs(self, stores: Sequence[DroppedStore]) -> list[_DialogJob]:
        """The dialogs a drop's "open-dialog" stores need, in the order to show them."""
        from .gui import shares_matching_dialog

        paths = [store.path for store in stores]
        if len(paths) == 1:
            return [_DialogJob(paths[0])]
        if shares_matching_dialog():
            obstacle = self._sharing_obstacle(stores)
            if obstacle is None:
                return [_DialogJob(paths[0], shared_with=tuple(paths[1:]))]
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                f"Opening the {len(paths)} dropped stores one after another: {obstacle}.",
                level=Qgis.Info,
                duration=10,
            )
        return [_DialogJob(path) for path in paths]

    def _sharing_obstacle(self, stores: Sequence[DroppedStore]) -> str | None:
        """Why the stores cannot share one dialog, or None when they can.

        Opens and describes every store, on the GUI thread: dropped stores are local,
        and describing needs PROJ, which may only be entered from the main thread.
        Fifty local NetCDF files take about a quarter of a second.
        """
        from .core import describe_store, first_structure_difference, open_store

        if any(store.kind == "icechunk" for store in stores):
            return "Icechunk repositories each have their own branches and snapshots"
        described = []
        for store in stores:
            try:
                described.append(describe_store(open_store(store.path, kind=store.kind)))  # type: ignore[arg-type]
            except DatacubeError as exc:
                return f"{os.path.basename(store.path)} could not be opened ({exc})"
            except Exception as exc:
                return f"{os.path.basename(store.path)} could not be opened ({exc!r})"
        found = first_structure_difference(described)
        if found is None:
            return None
        index, difference = found
        first, other = (os.path.basename(stores[i].path) for i in (0, index))
        return f"{other} {difference}, unlike {first}"

    def _queue_dialogs(self, jobs: Sequence[_DialogJob]) -> None:
        """Add dialogs to the queue. A drop while one is showing waits behind it."""
        self._dialog_jobs.extend(jobs)
        self._jobs_total += len(jobs)
        if self._current_job is None:
            self._start_next_dialog()
        else:
            self._update_drop_note()

    def _start_next_dialog(self) -> None:
        if not self._dialog_jobs:
            self._current_job = None
            self._jobs_total = self._jobs_started = 0
            return
        job = self._dialog_jobs.pop(0)
        self.show_load_dialog()
        if self._load_dialog is None:  # dependency dialog shown instead
            self._dialog_jobs.clear()
            self._current_job = None
            self._jobs_total = self._jobs_started = 0
            return
        self._current_job = job
        self._jobs_started += 1
        self._update_drop_note()
        self._load_dialog.open_location(job.store)
        if job.shared_with:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                f"The {len(job.shared_with) + 1} dropped stores have the same structure. "
                "What you add from the dialog is added from each of them.",
                level=Qgis.Info,
                duration=10,
            )

    def _update_drop_note(self) -> None:
        job, dialog = self._current_job, self._load_dialog
        if job is None or dialog is None:
            return
        parts = []
        if self._jobs_total > 1:
            parts.append(f"{self._jobs_started} of {self._jobs_total}")
        if job.shared_with:
            parts.append(f"for {len(job.shared_with) + 1} stores")
        dialog.set_drop_note(", ".join(parts) or None, can_skip=bool(self._dialog_jobs))

    def _skip_remaining(self) -> None:
        """Skip Remaining: forget the queued dialogs. The dialog closes by itself."""
        self._dialog_jobs.clear()

    def add_all_layers(self, store_uri: str, kind: str | None = None) -> list[QgsRasterLayer]:
        """Put every variable of every dataset on the map, one group per dataset.

        The layers are the ones Add in the dialog makes when every variable is ticked
        and nothing else is touched: one single-band layer per variable, the first
        slice of every axis, and for Icechunk the ``main`` branch. A variable that is
        missing from some pyramid levels is included too: its layer is built on the
        levels that carry it, starting at its own finest level.

        On the GUI thread, like :meth:`add_layers`, which opens each layer's store
        there anyway; a dropped store is local, and describing it needs PROJ, which
        may only be entered from the main thread.
        """
        from .core import describe_store, open_store
        from .layeruri import per_variable

        try:
            store = describe_store(open_store(store_uri, kind=kind))  # type: ignore[arg-type]
        except DatacubeError as exc:
            self._report_unopened(store_uri, exc.detailed)
            return []
        except Exception as exc:
            self._report_unopened(store_uri, repr(exc))
            return []

        made: list[QgsRasterLayer] = []
        for dataset in store.datasets:
            names = dataset.all_variable_names
            if not names:
                continue
            uri = LayerUri(
                store_uri=store_uri,
                dataset=dataset.path,
                snapshot_id=store.snapshot_id,
                bands=names,
                kind=store.kind,
            )
            made.extend(self.add_layers(per_variable(uri)))
        if not made and not any(dataset.all_variable_names for dataset in store.datasets):
            self._report_unopened(store_uri, "it holds no variable that can be shown on a map")
        return made

    def add_variable_next_to(self, uri: LayerUri, near: QgsRasterLayer) -> QgsRasterLayer | None:
        """Add the layer a sidebar search asked for, beside the layer it came from.

        In the same group as ``near`` and just above it, named like its siblings
        there, and selected, so the sidebar moves on to it. Returns the layer, or
        None when it could not be made (and says why).
        """
        from .provider import create_layer

        project = QgsProject.instance()
        root = project.layerTreeRoot()
        near_node = root.findLayer(near.id()) if near is not None else None
        parent = near_node.parent() if near_node is not None else None
        grouped = parent is not None and parent is not root

        layer = create_layer(uri, uri.bands[0] if grouped else None)
        if not layer.isValid():
            detail = layer.customProperty(ERROR_PROPERTY, "") or "unknown error"
            self._report_unopened(uri.store_uri, detail)
            return None
        self._fix_stretch(layer)
        if parent is None:
            project.addMapLayer(layer)
        else:
            project.addMapLayer(layer, False)
            parent.insertLayer(parent.children().index(near_node), layer)
        apply_expansion([layer])
        self.iface.setActiveLayer(layer)
        return layer

    def _report_unrestored(self, layer, detail: str) -> None:
        message = f"Could not restore the slice of {layer.name()}: {detail}"
        self._log(message, Qgis.Warning)
        self.iface.messageBar().pushMessage(PLUGIN_NAME, message, level=Qgis.Warning, duration=0)

    def _report_unopened(self, store_uri: str, detail: str) -> None:
        self._log(f"Could not open {store_uri}: {detail}", Qgis.Critical)
        self.iface.messageBar().pushMessage(
            PLUGIN_NAME,
            f"Could not open {os.path.basename(store_uri)}: {detail}",
            level=Qgis.Critical,
            duration=0,
        )

    def _on_dialog_closed(self, *_args) -> None:
        """Let the finished dialog go, and show the next queued one, if any.

        Deleted rather than only dropped: a queue of fifty dialogs would otherwise
        leave fifty hidden ones parented to the main window. The next one waits for
        the event loop, so the old one has finished closing before it appears.
        """
        dialog, self._load_dialog = self._load_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        if self._current_job is not None:
            self._current_job = None
            QTimer.singleShot(0, self._start_next_dialog)

    def _on_layers_requested(self, uris: Sequence[LayerUri]) -> None:
        """The dialog's Add layer: put the layers on the map, then open the sliders.

        Only this path and a drop open the dock. A project being read or a script
        calling :meth:`add_layers` is not someone who just asked to look at a cube,
        and a panel that opens then is the one ``_add_cube_dock`` keeps hidden at
        startup.
        """
        job = self._current_job
        requested = tuple(uris)
        # Only while the dialog still shows the store the job is for: someone who
        # picked another store from the Location list is no longer adding for all.
        shared = (
            job is not None
            and bool(job.shared_with)
            and bool(requested)
            and all(uri.store_uri == job.store for uri in requested)
        )
        full_scan = self._load_dialog is not None and self._load_dialog.full_scan_requested()
        made = (
            self._add_shared(requested, job, full_scan)  # type: ignore[arg-type]
            if shared
            else self.add_layers(requested, full_scan=full_scan)
        )
        if made:
            self._reveal(made)

    def _add_shared(
        self, uris: tuple[LayerUri, ...], job: _DialogJob, full_scan: bool = False
    ) -> list[QgsRasterLayer]:
        """Add the dialog's selection from the dialog's store and from each sharing it.

        The same URIs with only the store swapped: the stores were checked to have
        the same datasets, variables, axes and levels. Each store gets its own group,
        and the outcome is one message, not one per store.
        """
        made: list[QgsRasterLayer] = []
        failures: list[str] = []
        for store in (job.store, *job.shared_with):
            requests = tuple(replace(uri, store_uri=store) for uri in uris)
            layers, failed = self._create_layers(requests, full_scan)
            made.extend(layers)
            failures.extend(f"{os.path.basename(store)}: {detail}" for detail in failed)
        self._report_shared(made, failures, 1 + len(job.shared_with))
        return made

    def _report_shared(self, made: list[QgsRasterLayer], failures: list[str], stores: int) -> None:
        if not made:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                "Could not load layers: " + ("; ".join(failures[:5]) or "unknown error"),
                level=Qgis.Critical,
                duration=0,
            )
            return
        what = f"Loaded {len(made)} layers from {stores} stores"
        self._log(what, Qgis.Info)
        if failures:
            shown = "; ".join(failures[:5]) + (
                f"; and {len(failures) - 5} more" if len(failures) > 5 else ""
            )
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                f"{what}, but {len(failures)} failed: {shown}",
                level=Qgis.Warning,
                duration=0,
            )
            return
        self.iface.messageBar().pushMessage(PLUGIN_NAME, what, level=Qgis.Success, duration=6)

    def _reveal(self, made: Sequence[QgsRasterLayer]) -> None:
        """Open the sliders on new layers someone just asked to look at, if wanted."""
        from .gui import opens_automatically

        if self._cube_dock is not None and opens_automatically():
            self._cube_dock.reveal(made)

    def add_layer(self, uri: LayerUri) -> None:
        """Put one layer on the map. Kept for callers that have a single URI."""
        self.add_layers((uri,))

    def add_layers(self, uris: Sequence[LayerUri], full_scan: bool = False) -> list[QgsRasterLayer]:
        """Put one layer on the map per URI, grouped when there is more than one.

        The dialog hands over one URI per variable (see ``layeruri.per_variable``),
        so loading a four-variable store lands four single-band layers rather than
        one four-channel composite. They go into a layer tree group named after the
        dataset, because a store with twenty variables would otherwise bury whatever
        else is in the project.

        A URI that fails to open does not stop the others: on a store where one
        variable is broken, loading the rest and saying which one failed is more
        useful than loading nothing.

        ``full_scan`` reads every pixel of every slice for the colour range, however
        long that takes, instead of staying inside the exact-range budget.

        Returns the layers that made it onto the map, in request order.
        """
        requests = tuple(uris)
        if not requests:
            return []
        made, failures = self._create_layers(requests, full_scan)
        self._report(made, failures, requests[0])
        return made

    def _create_layers(
        self, requests: tuple[LayerUri, ...], full_scan: bool = False
    ) -> tuple[list[QgsRasterLayer], list[str]]:
        """:meth:`add_layers` without the message: the layers placed, and what failed."""
        from .provider import create_layer

        grouped = len(requests) > 1
        made: list[QgsRasterLayer] = []
        failures: list[str] = []
        # Opening a store is main-thread work (QGIS wants its layers made there), and
        # a remote one or many variables take a while.
        with _busy_cursor():
            for uri in requests:
                # Inside a group the dataset is already in the group's name, so the
                # layer is just the variable. Ungrouped it needs the full context,
                # which is what create_layer's own default gives.
                name = uri.bands[0] if (grouped and uri.bands) else None
                layer = create_layer(uri, name)
                if not layer.isValid():
                    detail = layer.customProperty(ERROR_PROPERTY, "") or "unknown error"
                    failures.append(f"{uri.bands[0] if uri.bands else uri.summary}: {detail}")
                    self._log(f"Layer creation failed for {uri.summary}: {detail}", Qgis.Critical)
                    continue
                self._fix_stretch(layer, full_scan)
                made.append(layer)

            if made:
                self._place(made, requests[0], grouped=grouped and len(made) > 1)
        return made, failures

    def _fix_stretch(self, layer: QgsRasterLayer, full_scan: bool = False) -> None:
        """Stretch the layer over the whole cube rather than over one slice.

        Left to itself, QGIS computes the contrast enhancement from whichever slice
        happened to be showing when the layer was built. Scrub to a slice whose
        values fall outside that range and the layer washes out; scrub with per-slice
        rescaling on instead and the brightness flickers, which makes two dates
        impossible to compare by eye. A range taken across the axis has neither
        problem, so it is the default.

        Recorded as a *user-defined* range, which is QGIS's own way of saying "these
        numbers were chosen, do not recompute them" -- so nothing downstream quietly
        replaces it, and the cube panel's "Rescale colours to each slice" starts off
        and becomes a deliberate choice.

        In the background (see gui.stretch_tasks): an exact range reads every pixel
        it covers. The layer shows QGIS's own first estimate until it is done.
        Best-effort: a store that cannot be read still gets its layer.
        """
        if self._stretch is None:
            from .provider import fit_to_cube

            try:
                fit_to_cube(layer, full_scan)
            except Exception as exc:
                self._log(f"Could not sample {layer.name()} for a stretch: {exc!r}", Qgis.Info)
            return
        self._stretch.fit(layer, full_scan)
        self._stretch.watch(layer)

    def _place(self, layers: list[QgsRasterLayer], uri: LayerUri, grouped: bool) -> None:
        """Add the layers to the project, in a group if there is more than one."""
        project = QgsProject.instance()
        if not grouped:
            for layer in layers:
                project.addMapLayer(layer)
            apply_expansion(layers)
            return

        # addMapLayer(layer, False) keeps QGIS from putting the layer at the tree
        # root as well; the group takes it from there. Without the False each layer
        # would appear twice.
        root = project.layerTreeRoot()
        group = root.insertGroup(0, self._group_name(uri))
        for layer in layers:
            project.addMapLayer(layer, False)
            group.addLayer(layer)
        apply_expansion(layers)

    @staticmethod
    def _group_name(uri: LayerUri) -> str:
        stem = uri.store_uri.rstrip("/").rsplit("/", 1)[-1]
        return f"{stem}/{uri.dataset}" if uri.dataset else stem

    def _report(self, made: list[QgsRasterLayer], failures: list[str], uri: LayerUri) -> None:
        if not made:
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                "Could not load layer: " + ("; ".join(failures) or "unknown error"),
                level=Qgis.Critical,
                duration=0,
            )
            return

        what = made[0].name() if len(made) == 1 else f"{len(made)} layers"
        at = f" at snapshot {uri.snapshot_id or '?'}"
        self._log(f"Loaded {what} from {uri.summary}", Qgis.Info)
        if failures:
            # Partial success is a warning that stays up: the user has layers on the
            # map and also needs to know something is missing from them.
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                f"Loaded {what}{at}, but {len(failures)} failed: " + "; ".join(failures),
                level=Qgis.Warning,
                duration=0,
            )
            return
        self.iface.messageBar().pushMessage(
            PLUGIN_NAME, f"Loaded {what}{at}", level=Qgis.Success, duration=6
        )

    def show_snapshot_dialog(self) -> None:
        layer = self.iface.activeLayer()
        if not self._is_datacube_layer(layer):
            self.iface.messageBar().pushMessage(
                PLUGIN_NAME,
                "Select a Datacube Viewer raster layer first.",
                level=Qgis.Info,
                duration=6,
            )
            return

        from .gui import SnapshotDialog

        dialog = SnapshotDialog(layer, self.iface.mainWindow())
        dialog.exec()

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _is_datacube_layer(layer) -> bool:
        return (
            isinstance(layer, QgsRasterLayer)
            and layer.isValid()
            and layer.providerType() == PROVIDER_KEY
        )

    @staticmethod
    def _log(message: str, level=Qgis.Info) -> None:
        QgsMessageLog.logMessage(message, LOG_TAG, level)
