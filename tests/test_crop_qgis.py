"""A layer cropped to an extent: its size, extent, picks and colour range follow it.

The crop itself is tested without QGIS in ``test_crop.py``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("qgis.core")
pytest.importorskip("netCDF4")

from datacube_viewer.core import BBox
from tests.fixture_store import write_small_netcdf
from tests.test_profile import NX, NY, RES, X0, Y0

pytestmark = pytest.mark.gui

LOOSE = (X0 + 2 * RES + 3, Y0 - 4 * RES + 2, X0 + 6 * RES - 3, Y0 - 1 * RES - 2)
SNAPPED = BBox(X0 + 2 * RES, Y0 - 4 * RES, X0 + 6 * RES, Y0 - 1 * RES)


def _layer(tmp_path, **kwargs):
    from datacube_viewer.layeruri import ERROR_PROPERTY, LayerUri
    from datacube_viewer.provider import create_layer

    # A file of its own per layer: HDF5 refuses to rewrite one an open layer holds.
    path = write_small_netcdf(tmp_path / f"cube{len(list(tmp_path.glob('*.nc')))}.nc", steps=5)
    layer = create_layer(
        LayerUri(store_uri=path, bands=("temperature",), kind="netcdf", **kwargs), "cube"
    )
    assert layer.isValid(), layer.customProperty(ERROR_PROPERTY, "")
    return layer


def test_a_cropped_layer_is_the_size_and_extent_of_the_crop(qgis_app, tmp_path) -> None:
    whole = _layer(tmp_path)
    assert (whole.width(), whole.height()) == (NX, NY)

    layer = _layer(tmp_path, bbox=LOOSE)
    box = layer.extent()
    assert (box.xMinimum(), box.yMinimum(), box.xMaximum(), box.yMaximum()) == tuple(SNAPPED)
    assert (layer.width(), layer.height()) == (4, 3)
    # What the source says is what was resolved, so it reopens as it is now.
    assert layer.dataProvider().context.uri.bbox == tuple(SNAPPED)
    assert "bbox=" in layer.source()


def test_an_extent_that_misses_the_dataset_is_a_layer_that_says_why(qgis_app, tmp_path) -> None:
    from datacube_viewer.layeruri import ERROR_PROPERTY, LayerUri
    from datacube_viewer.provider import create_layer

    path = write_small_netcdf(tmp_path / "cube.nc", steps=5)
    far = (X0 - 500, Y0 + 100, X0 - 100, Y0 + 500)
    layer = create_layer(LayerUri(store_uri=path, kind="netcdf", bbox=far), "cube")
    assert not layer.isValid()
    assert "does not overlap" in layer.customProperty(ERROR_PROPERTY, "")


def test_the_colour_range_of_the_whole_cube_is_taken_over_the_crop(qgis_app, tmp_path) -> None:
    import numpy as np

    from datacube_viewer.core import Window

    whole, cropped = _layer(tmp_path), _layer(tmp_path, bbox=LOOSE)

    def extremes(layer):
        view = layer.dataProvider().context.view()
        level = view.dataset.base
        values, _ = view.reader.read_window(
            "temperature", Window(0, 0, level.width, level.height), {"time": 4}, level
        )
        return float(np.min(values)), float(np.max(values))

    low, high = extremes(cropped)
    assert extremes(whole)[0] < low and high < extremes(whole)[1]
