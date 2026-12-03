"""The QGIS side of partial pyramids: context, provider, dialog and sidebar.

``LayerContext`` lives in the QGIS-facing ``datacube_viewer.provider`` package, whose
``__init__`` imports ``qgis.*``, so these run where QGIS is installed (as they do on
CI). The pure-Python metadata, validation and structure rules are covered without
QGIS in ``test_partial_levels.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("qgis.core")

from qgis.core import QgsApplication, QgsPointXY
from qgis.PyQt.QtCore import Qt, QThreadPool

from datacube_viewer.core import (
    MetadataError,
    NoSuchVariableError,
    ReadRequest,
    RefSpec,
    describe_store,
    open_store,
)
from datacube_viewer.gui import AxisScrubber, DatacubeLoadDialog
from datacube_viewer.layeruri import LayerUri, per_variable
from datacube_viewer.provider import create_layer
from datacube_viewer.provider.context import LayerContext, choose_bands
from tests.fixture_store import _pattern
from tests.test_partial_levels import (
    PARTIAL,
    PARTIAL_2,
    PARTIAL_OFFSET,
    build_mixed_store,
)


@pytest.fixture(scope="module")
def mixed_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    return build_mixed_store(tmp_path_factory.mktemp("mixed") / "store")


@pytest.fixture(scope="module")
def store(mixed_uri: str):
    return describe_store(open_store(mixed_uri, RefSpec.branch("main")))


def _uri(mixed_uri: str, **overrides) -> LayerUri:
    base = {
        "store_uri": mixed_uri,
        "dataset": "mix",
        "bands": (PARTIAL,),
        "indices": {"time": 1},
    }
    base.update(overrides)
    return LayerUri(**base)


def test_a_partial_band_loads_as_its_own_layer(mixed_uri: str) -> None:
    view = LayerContext(_uri(mixed_uri)).view()
    assert view.bands == (PARTIAL,)
    assert [level.name for level in view.dataset.levels] == ["1", "2"]
    assert view.dataset.base.xres == pytest.approx(40.0)
    assert view.dataset.base.yres == pytest.approx(40.0)
    assert view.crs.is_known


def test_a_same_resolution_partial_composite_loads(mixed_uri: str) -> None:
    view = LayerContext(_uri(mixed_uri, bands=(PARTIAL, PARTIAL_2))).view()
    assert view.bands == (PARTIAL, PARTIAL_2)
    assert [level.name for level in view.dataset.levels] == ["1", "2"]


def test_a_mixed_resolution_composite_is_refused_by_context(mixed_uri: str) -> None:
    """Provider context and selection validation enforce the same composite rule."""
    with pytest.raises(NoSuchVariableError, match="different pyramid levels"):
        LayerContext(_uri(mixed_uri, bands=("red", PARTIAL)))


def test_pinning_an_unavailable_level_is_refused_by_context(qgis_app, mixed_uri: str) -> None:
    uri = _uri(mixed_uri, level_strategy="manual", level_name="0")
    with pytest.raises(MetadataError, match="not available"):
        LayerContext(uri)
    layer = create_layer(uri, name="bad_pin")
    assert not layer.isValid()


def test_set_bands_rebinds_without_reopening_store(mixed_uri: str) -> None:
    context = LayerContext(_uri(mixed_uri, bands=("red",)))
    original_handle = context.handle
    assert [lv.name for lv in context.dataset.levels] == ["0", "1", "2"]

    context.set_bands((PARTIAL,))
    assert context.handle is original_handle
    assert [lv.name for lv in context.dataset.levels] == ["1", "2"]
    assert context.view().bands == (PARTIAL,)

    context.set_bands(("red",))
    assert context.handle is original_handle
    assert [lv.name for lv in context.dataset.levels] == ["0", "1", "2"]


def test_zooming_out_reads_the_coarser_levels_of_that_band(mixed_uri: str) -> None:
    view = LayerContext(_uri(mixed_uri)).view()
    for width, expected in ((25, "1"), (6, "2")):
        result = view.reader.read(
            ReadRequest(
                bounds=view.dataset.bbox,
                width=width,
                height=width,
                variables=(PARTIAL,),
                indices={"time": 1},
                resampling="nearest",
            )
        )
        assert result.level.name == expected
        assert result.mask.any()


def test_the_pixels_are_the_stored_ones(mixed_uri: str) -> None:
    view = LayerContext(_uri(mixed_uri)).view()
    result = view.reader.read(
        ReadRequest(
            bounds=view.dataset.bbox,
            width=25,
            height=25,
            variables=(PARTIAL,),
            indices={"time": 1},
            resampling="nearest",
            strategy="base",
        )
    )
    np.testing.assert_array_equal(result.data[0], _pattern(25, 25, PARTIAL_OFFSET + 1))


def test_a_saved_layer_uri_reopens_on_the_same_levels(mixed_uri: str) -> None:
    opened = LayerContext(_uri(mixed_uri))
    reopened = LayerContext.from_uri(opened.uri.encode()).view()
    assert [level.name for level in reopened.dataset.levels] == ["1", "2"]
    assert reopened.bands == (PARTIAL,)


def test_a_qgis_layer_of_the_partial_band_opens_at_its_own_resolution(
    qgis_app, mixed_uri: str
) -> None:
    """The whole point of the fix, through the provider QGIS actually asks."""
    layer = create_layer(_uri(mixed_uri, resampling="nearest"), name="nir")
    assert layer.isValid()
    assert layer.bandCount() == 1
    provider = layer.dataProvider()
    # The band's base is the 40 m level: 25 px over the same 1 km extent.
    assert provider.xSize() == 25
    assert provider.ySize() == 25
    assert layer.extent().width() == pytest.approx(1000.0)

    block = provider.block(1, layer.extent(), 25, 25)
    assert block.isValid()
    got = np.frombuffer(block.data(), dtype=np.uint8).reshape(25, 25)
    np.testing.assert_array_equal(got, _pattern(25, 25, PARTIAL_OFFSET + 1))

    center = layer.extent().center()
    ident = provider.identify(QgsPointXY(center.x(), center.y()))
    assert ident.results()[1] is not None


def test_choose_bands_accepts_a_partial_name(store) -> None:
    assert choose_bands(store.dataset("mix"), (PARTIAL,)) == (PARTIAL,)


def test_load_dialog_lists_partial_band_as_selectable(qgis_app, mixed_uri: str) -> None:
    handle = open_store(mixed_uri, RefSpec.branch("main"))
    described = describe_store(handle)
    dialog = DatacubeLoadDialog()
    try:
        dialog._handle = handle
        dialog._connected_uri = mixed_uri
        dialog._on_store_ready(described)
        items = {
            dialog._band_list.item(i).data(Qt.ItemDataRole.UserRole): dialog._band_list.item(i)
            for i in range(dialog._band_list.count())
        }
        assert PARTIAL in items
        item = items[PARTIAL]
        assert bool(item.flags() & Qt.ItemFlag.ItemIsUserCheckable)
        assert "(from 1)" in item.text()
        assert "1, 2" in item.toolTip()
        searched = {e.name for e in dialog._search._entries if e.kind == "variable"}
        assert PARTIAL in searched
    finally:
        dialog.close()
        QThreadPool.globalInstance().waitForDone(10_000)
        QgsApplication.processEvents()
        dialog.deleteLater()
        QgsApplication.processEvents()


def test_axis_scrubber_search_includes_partial_bands_from_finest_layer(
    qgis_app, mixed_uri: str
) -> None:
    """Viewing a finest-level band must still offer coarser-level bands in sidebar search."""
    red = create_layer(_uri(mixed_uri, bands=("red",)), name="red")
    assert red.isValid()
    scrubber = AxisScrubber()
    try:
        scrubber.set_layer(red)
        variables = {e.name for e in scrubber.search_box()._entries if e.kind == "variable"}
        assert {PARTIAL, PARTIAL_2}.issubset(variables)
    finally:
        scrubber.deleteLater()
        QgsApplication.processEvents()


def test_per_variable_all_bands_load_at_native_resolutions(qgis_app, mixed_uri: str, store) -> None:
    mix = store.dataset("mix")
    assert mix is not None
    uri = LayerUri(
        store_uri=mixed_uri, dataset="mix", bands=mix.all_variable_names, indices={"time": 1}
    )
    layers = [create_layer(u, u.bands[0]) for u in per_variable(uri)]
    sizes = {layer.name(): layer.dataProvider().xSize() for layer in layers}
    assert all(layer.isValid() for layer in layers)
    assert sizes["red"] == 50
    assert sizes[PARTIAL] == 25
    assert sizes[PARTIAL_2] == 25
