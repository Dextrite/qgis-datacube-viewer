"""Spatial crop: a dataset cut down to an extent, read through like any other.

Run against the small NetCDF cube of ``test_profile``, whose values are a known
function of (time, row, col), so what a crop reads has an exact answer: the same
pixels, at the same places, as the full dataset has there.
"""

from __future__ import annotations

import numpy as np
import pytest

from datacube_viewer.core import BBox, DatasetReader, Window, describe_store, open_store
from datacube_viewer.core.profile import pixel_at, read_profiles
from datacube_viewer.core.reader import ReadRequest
from datacube_viewer.layeruri import LayerUri, UriError, decode_bbox, decode_uri, encode_bbox
from tests.fixture_store import write_small_netcdf
from tests.test_profile import NX, NY, RES, X0, Y0

pytest.importorskip("netCDF4")


@pytest.fixture
def full(tmp_path, clean_handle_cache) -> DatasetReader:
    handle = open_store(write_small_netcdf(tmp_path / "cube.nc", steps=5), kind="netcdf")
    return DatasetReader(handle, describe_store(handle).datasets[0])


#: Columns 2..5 and rows 1..3 of the 8 x 6 grid, given off the pixel edges.
LOOSE = BBox(X0 + 2 * RES + 3, Y0 - 4 * RES + 2, X0 + 6 * RES - 3, Y0 - 1 * RES - 2)
SNAPPED = BBox(X0 + 2 * RES, Y0 - 4 * RES, X0 + 6 * RES, Y0 - 1 * RES)


def _crop(full: DatasetReader) -> DatasetReader:
    cropped = full.dataset.cropped(full.dataset.snap(LOOSE))
    return DatasetReader(full.handle, cropped)


def test_an_extent_is_grown_to_whole_pixels_inside_the_dataset(full) -> None:
    dataset = full.dataset
    assert dataset.snap(LOOSE) == SNAPPED
    everything = BBox(X0 - 99, Y0 - NY * RES - 99, X0 + NX * RES + 99, Y0 + 99)
    assert dataset.snap(everything) == dataset.bbox
    assert dataset.snap(BBox(X0 - 50, Y0, X0 - 10, Y0 + 40)) is None  # off to one side


def test_a_cropped_dataset_is_the_crop_in_size_transform_and_bounds(full) -> None:
    cropped = full.dataset.cropped(SNAPPED)
    base = cropped.base
    assert (base.width, base.height, base.origin) == (4, 3, (2, 1))
    assert cropped.bbox == SNAPPED
    assert base.transform.forward(0, 0) == (SNAPPED.xmin, SNAPPED.ymax)
    # The original is untouched.
    assert (full.dataset.base.width, full.dataset.base.origin) == (NX, (0, 0))
    with pytest.raises(ValueError, match="nothing of level"):
        full.dataset.cropped(BBox(X0 - 50, Y0, X0 - 10, Y0 + 40))


def test_a_crop_reads_the_pixels_the_full_dataset_has_there(full) -> None:
    reader = _crop(full)
    request = ReadRequest(
        bounds=SNAPPED,
        width=4,
        height=3,
        variables=("temperature",),
        indices={"time": 1},
        resampling="nearest",
        strategy="base",
    )
    result = reader.read(request)
    rows, cols = np.mgrid[1:4, 2:6]
    np.testing.assert_array_equal(result.data[0], 1 * NX * NY + rows * NX + cols)
    assert result.mask.all()
    # The same read of the whole dataset sees the same pixels, so a crop shares
    # nothing with it in the cache.
    wide = full.read(
        ReadRequest(
            bounds=SNAPPED,
            width=4,
            height=3,
            variables=("temperature",),
            indices={"time": 1},
            resampling="nearest",
            strategy="base",
        )
    )
    np.testing.assert_array_equal(wide.data[0], result.data[0])


def test_outside_the_crop_is_no_data_even_where_the_store_has_pixels(full) -> None:
    reader = _crop(full)
    result = reader.read(
        ReadRequest(
            bounds=full.dataset.bbox,
            width=NX,
            height=NY,
            variables=("temperature",),
            indices={"time": 0},
            resampling="nearest",
            strategy="base",
        )
    )
    expected = np.zeros((NY, NX), dtype=bool)
    expected[1:4, 2:6] = True
    np.testing.assert_array_equal(result.mask, expected)


def test_a_scan_of_the_whole_crop_sees_only_the_crop(full) -> None:
    """What the colour range is taken from: native windows of the cropped base level."""
    reader = _crop(full)
    level = reader.dataset.base
    values, valid = reader.read_window(
        "temperature", Window(0, 0, level.width, level.height), {"time": 2}, level
    )
    rows, cols = np.mgrid[1:4, 2:6]
    np.testing.assert_array_equal(values, 2 * NX * NY + rows * NX + cols)
    assert valid is None or valid.all()
    # So a range over it is narrower than the one over the whole dataset.
    whole, _ = full.read_window("temperature", Window(0, 0, NX, NY), {"time": 2})
    assert values.min() > whole.min() and values.max() < whole.max()


def test_a_pixel_pick_counts_from_the_crop_and_reads_the_same_values(full) -> None:
    reader = _crop(full)
    x, y = reader.dataset.base.transform.forward(0.5, 0.5)  # the crop's own corner pixel
    assert pixel_at(reader, x, y) == (0, 0)
    (cropped,) = read_profiles(reader, ("temperature",), "time", x, y)
    (whole,) = read_profiles(full, ("temperature",), "time", x, y)
    np.testing.assert_array_equal(cropped.values, whole.values)
    assert (cropped.col, cropped.row) == (0, 0) and (whole.col, whole.row) == (2, 1)


def test_the_extent_survives_a_layer_uri() -> None:
    uri = LayerUri(store_uri="/data/x.nc", bbox=(1.5, -2.0, 3.25, 4.0))
    assert decode_uri(uri.encode()).bbox == (1.5, -2.0, 3.25, 4.0)
    assert "bbox=" not in LayerUri(store_uri="/data/x.nc").encode()
    assert decode_bbox(encode_bbox((0.1, 0.2, 0.30000000000000004, 0.4))) == (
        0.1,
        0.2,
        0.30000000000000004,
        0.4,
    )
    for bad in ("1,2,3", "a,b,c,d", "3,0,1,1", "0,3,1,1", "nan,0,1,1"):
        with pytest.raises(UriError):
            decode_bbox(bad)
