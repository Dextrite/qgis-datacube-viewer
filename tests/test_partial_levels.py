"""Variables present only at some pyramid levels are selectable and loadable.

The pure-model, validation and structure tests run on in-memory ``DatasetInfo``
objects without requiring ``zarr`` or ``qgis``. The end-to-end store/reader tests
use a plain Zarr v3 store of their own so other tests' expectations of the shared
fixture repository stay untouched. The QGIS/provider/GUI side is covered in
``test_partial_levels_qgis.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from datacube_viewer.core import (
    AxisInfo,
    BBox,
    CrsInfo,
    DatasetInfo,
    DatasetReader,
    LevelInfo,
    ReadRequest,
    RefSpec,
    StoreInfo,
    VariableInfo,
    describe_store,
    open_store,
    structure_difference,
)
from datacube_viewer.core.geometry import Affine
from datacube_viewer.layeruri import LayerUri
from datacube_viewer.selection import can_load, errors, validate, warnings
from tests.fixture_store import (
    _UTM33_WKT,
    BASE,
    BASE_RES,
    CONV_EPSG,
    ORIGIN_X,
    ORIGIN_Y,
    _level_shapes,
    _pattern,
)

#: Exists from the second level down only.
PARTIAL = "nir"
#: Second band native to the same coarser level, for same-resolution composite tests.
PARTIAL_2 = "swir"
#: Fill offsets, so reads can be checked against the stored patterns.
PARTIAL_OFFSET = 71
PARTIAL_2_OFFSET = 97


def build_mixed_store(path: Path) -> str:
    """Write a three-level pyramid where ``nir`` and ``swir`` start at level 1."""
    zarr = pytest.importorskip("zarr")

    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(target), mode="w", zarr_format=3)
    root.attrs.update({"title": "Mixed-resolution pyramid"})

    levels = _level_shapes()
    span = BASE * BASE_RES
    bbox = [ORIGIN_X, ORIGIN_Y - span, ORIGIN_X + span, ORIGIN_Y]

    layout = [{"asset": levels[0][0]}]
    for index in range(1, len(levels)):
        name, _size, scale, _res = levels[index]
        layout.append(
            {
                "asset": name,
                "derived_from": levels[index - 1][0],
                "transform": {"scale": [scale, scale]},
            }
        )

    group = root.create_group("mix")
    group.attrs.update(
        {
            "title": "Synthetic mixed-resolution cube",
            "proj:code": CONV_EPSG,
            "multiscales": {"layout": layout},
            "spatial:bbox": bbox,
        }
    )
    ref = group.create_array("spatial_ref", shape=(), dtype="int64", fill_value=0)
    ref.attrs.update({"crs_wkt": _UTM33_WKT, "grid_mapping_name": "transverse_mercator"})

    offsets = {
        "red": 11,
        "green": 23,
        "blue": 37,
        PARTIAL: PARTIAL_OFFSET,
        PARTIAL_2: PARTIAL_2_OFFSET,
    }
    for index, (name, size, _scale, res) in enumerate(levels):
        level = group.create_group(name)
        level.attrs.update(
            {
                "spatial:transform": [res, 0.0, ORIGIN_X, 0.0, -res, ORIGIN_Y],
                "spatial:bbox": bbox,
                "spatial:shape": [size, size],
                "spatial:dimensions": ["y", "x"],
                "spatial:registration": "pixel",
            }
        )
        bands = ["red", "green", "blue"] + ([PARTIAL, PARTIAL_2] if index else [])
        for band in bands:
            array = level.create_array(
                band,
                shape=(2, size, size),
                dtype="uint8",
                chunks=(1, max(size // 2, 1), max(size // 2, 1)),
                fill_value=0,
                dimension_names=("time", "y", "x"),
            )
            array.attrs.update({"long_name": f"{band} reflectance", "units": "1"})
            for step in (0, 1):
                array[step] = _pattern(size, size, offsets[band] + step)

        time = level.create_array(
            "time", shape=(2,), dtype="int64", fill_value=0, dimension_names=("time",)
        )
        time[:] = np.array([0, 366], dtype="int64")
        time.attrs.update(
            {
                "units": "days since 2024-01-01",
                "calendar": "proleptic_gregorian",
                "standard_name": "time",
            }
        )
    return Path(target).as_posix()


def _var(name: str, *, dtype: str = "uint8", dims: tuple[str, ...] = ("time", "y", "x")):
    shape = tuple(2 if d == "time" else 25 for d in dims)
    return VariableInfo(name=name, path=name, dtype=dtype, shape=shape, dims=dims, chunks=shape)


def _memory_store(
    *,
    level1_extra: dict[str, VariableInfo] | None = None,
    level2_extra: dict[str, VariableInfo] | None = None,
    level0_extra: dict[str, VariableInfo] | None = None,
) -> StoreInfo:
    """In-memory three-level store with variables starting at different levels."""
    crs = CrsInfo(definition=CONV_EPSG, source="proj:code", kind="declared")
    bbox = BBox(ORIGIN_X, ORIGIN_Y - 1000.0, ORIGIN_X + 1000.0, ORIGIN_Y)
    common = {"red": _var("red"), "green": _var("green"), "blue": _var("blue")}
    l1_extra = (
        {PARTIAL: _var(PARTIAL), PARTIAL_2: _var(PARTIAL_2)}
        if level1_extra is None
        else level1_extra
    )
    l2_extra = (
        {PARTIAL: _var(PARTIAL), PARTIAL_2: _var(PARTIAL_2), "coastal": _var("coastal")}
        if level2_extra is None
        else level2_extra
    )
    l0 = LevelInfo(
        "0",
        "mix/0",
        0,
        50,
        50,
        Affine(20.0, 0.0, ORIGIN_X, 0.0, -20.0, ORIGIN_Y),
        bbox,
        {**common, **(level0_extra or {})},
        nominal_scale=(1.0, 1.0),
    )
    l1 = LevelInfo(
        "1",
        "mix/1",
        1,
        25,
        25,
        Affine(40.0, 0.0, ORIGIN_X, 0.0, -40.0, ORIGIN_Y),
        bbox,
        {**common, **l1_extra},
        nominal_scale=(2.0, 2.0),
    )
    l2 = LevelInfo(
        "2",
        "mix/2",
        2,
        12,
        12,
        Affine(1000.0 / 12, 0.0, ORIGIN_X, 0.0, -1000.0 / 12, ORIGIN_Y),
        bbox,
        {**common, **l2_extra},
        nominal_scale=(4.0, 4.0),
    )
    dataset = DatasetInfo(
        name="mix",
        path="mix",
        crs=crs,
        levels=(l0, l1, l2),
        axes=(AxisInfo("time", 2),),
        style="zarr-conventions",
    )
    return StoreInfo(
        uri="memory://mix", ref=RefSpec.branch("main"), datasets=(dataset,), kind="zarr"
    )


@pytest.fixture(scope="module")
def memory_store() -> StoreInfo:
    return _memory_store()


@pytest.fixture(scope="module")
def mixed_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    return build_mixed_store(tmp_path_factory.mktemp("mixed") / "store")


@pytest.fixture(scope="module")
def store(mixed_uri: str):
    return describe_store(open_store(mixed_uri, RefSpec.branch("main")))


def _uri(store_uri: str, **overrides) -> LayerUri:
    base = {
        "store_uri": store_uri,
        "dataset": "mix",
        "bands": (PARTIAL,),
        "indices": {"time": 1},
    }
    base.update(overrides)
    return LayerUri(**base)


# ------------------------------------------------------------------ the metadata
def test_the_partial_band_is_known_but_not_common_to_every_level(memory_store: StoreInfo) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    assert set(mix.variable_names) == {"red", "green", "blue"}
    assert PARTIAL in mix.all_variable_names
    assert [level.name for level in mix.levels_with_variable(PARTIAL)] == ["1", "2"]
    assert mix.variable_info(PARTIAL) is not None
    assert mix.variable_info(PARTIAL).name == PARTIAL
    assert mix.variable_info("nope") is None


def test_for_variables_starts_the_pyramid_where_the_band_does(memory_store: StoreInfo) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    only = mix.for_variables((PARTIAL,))
    assert [level.name for level in only.levels] == ["1", "2"]
    assert only.base.xres == pytest.approx(40.0)
    assert only.base.yres == pytest.approx(40.0)
    assert only.crs == mix.crs
    assert PARTIAL in only.variable_names


def test_for_variables_allows_same_resolution_partial_composite(memory_store: StoreInfo) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    comp = mix.for_variables((PARTIAL, PARTIAL_2))
    assert [level.name for level in comp.levels] == ["1", "2"]
    assert {PARTIAL, PARTIAL_2}.issubset(comp.variable_names)


def test_for_variables_uses_finest_shared_level_for_mixed_resolutions(
    memory_store: StoreInfo,
) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    # green (0, 1, 2) + nir (1, 2) -> finest shared level is 1.
    pair = mix.for_variables(("green", PARTIAL))
    assert [level.name for level in pair.levels] == ["1", "2"]
    assert pair.base.xres == pytest.approx(40.0)
    assert {"green", PARTIAL}.issubset(pair.variable_names)

    # green (0, 1, 2) + nir (1, 2) + coastal (2) -> finest shared level is 2.
    triple = mix.for_variables(("green", PARTIAL, "coastal"))
    assert [level.name for level in triple.levels] == ["2"]
    assert {"green", PARTIAL, "coastal"}.issubset(triple.variable_names)


def test_for_variables_refuses_disjoint_levels() -> None:
    store_disjoint = _memory_store(
        level0_extra={"pan": _var("pan")},
        level1_extra={PARTIAL: _var(PARTIAL)},
        level2_extra={PARTIAL: _var(PARTIAL)},
    )
    mix = store_disjoint.dataset("mix")
    assert mix is not None
    with pytest.raises(ValueError, match="has all of pan, nir"):
        mix.for_variables(("pan", PARTIAL))


def test_for_variables_handles_empty_duplicate_and_non_contiguous_levels() -> None:
    # ``gap`` exists at levels 0 and 2, skipping level 1.
    store_nc = _memory_store(
        level0_extra={"gap": _var("gap")},
        level1_extra={PARTIAL: _var(PARTIAL)},
        level2_extra={PARTIAL: _var(PARTIAL), "gap": _var("gap")},
    )
    mix = store_nc.dataset("mix")
    assert mix is not None
    assert mix.for_variables(()) is mix
    assert [lv.name for lv in mix.for_variables((PARTIAL, PARTIAL)).levels] == ["1", "2"]
    assert [lv.name for lv in mix.for_variables(("gap",)).levels] == ["0", "2"]
    assert [lv.name for lv in mix.for_variables(("gap", PARTIAL)).levels] == ["2"]


def test_for_variables_keeps_every_level_a_complete_selection_covers(
    memory_store: StoreInfo,
) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    complete = mix.for_variables(("red", "green", "blue"))
    assert complete is mix
    assert [level.name for level in complete.levels] == ["0", "1", "2"]
    assert PARTIAL not in complete.base.variables


def test_for_variables_refuses_names_no_level_has(memory_store: StoreInfo) -> None:
    mix = memory_store.dataset("mix")
    assert mix is not None
    with pytest.raises(ValueError):
        mix.for_variables((PARTIAL, "nope"))


# ----------------------------------------------------------------- the selection
def test_a_partial_band_is_loadable_alone_either_way(memory_store: StoreInfo) -> None:
    assert can_load(validate(memory_store, _uri(memory_store.uri), combine=True))
    assert can_load(validate(memory_store, _uri(memory_store.uri), combine=False))


def test_duplicate_single_partial_band_is_loadable(memory_store: StoreInfo) -> None:
    uri = _uri(memory_store.uri, bands=(PARTIAL, PARTIAL))
    assert can_load(validate(memory_store, uri, combine=True))


def test_same_resolution_partial_composite_is_loadable_and_checks_dtypes() -> None:
    mixed_dtype_store = _memory_store(
        level1_extra={
            PARTIAL: _var(PARTIAL, dtype="uint16"),
            PARTIAL_2: _var(PARTIAL_2, dtype="float32"),
        },
        level2_extra={
            PARTIAL: _var(PARTIAL, dtype="uint16"),
            PARTIAL_2: _var(PARTIAL_2, dtype="float32"),
        },
    )
    uri = _uri(mixed_dtype_store.uri, bands=(PARTIAL, PARTIAL_2))
    issues = validate(mixed_dtype_store, uri, combine=True)
    assert can_load(issues)
    assert any("mixed data types" in issue.message for issue in warnings(issues))


def test_a_mixed_resolution_composite_is_loadable_with_warning(memory_store: StoreInfo) -> None:
    bands = ("green", PARTIAL)
    combined = validate(memory_store, _uri(memory_store.uri, bands=bands), combine=True)
    assert can_load(combined)
    band_warnings = [i for i in warnings(combined) if i.field == "bands"]
    assert any("level 1" in issue.message for issue in band_warnings)

    triple = validate(
        memory_store, _uri(memory_store.uri, bands=("green", PARTIAL, "coastal")), combine=True
    )
    assert can_load(triple)
    assert any("level 2" in issue.message for issue in warnings(triple))

    # Split into one layer per variable: each keeps its own native level, so no warning.
    split = validate(memory_store, _uri(memory_store.uri, bands=bands), combine=False)
    assert can_load(split)
    assert not [i for i in warnings(split) if i.field == "bands"]


def test_a_composite_with_no_shared_level_is_refused() -> None:
    store_disjoint = _memory_store(
        level0_extra={"pan": _var("pan")},
        level1_extra={PARTIAL: _var(PARTIAL)},
        level2_extra={PARTIAL: _var(PARTIAL)},
    )
    bands = ("pan", PARTIAL)
    issues = errors(validate(store_disjoint, _uri(store_disjoint.uri, bands=bands), combine=True))
    assert any("has all of pan, nir" in issue.message for issue in issues)
    assert any("One layer per variable" in (issue.hint or "") for issue in issues)
    assert can_load(validate(store_disjoint, _uri(store_disjoint.uri, bands=bands), combine=False))


def test_pinning_a_level_the_band_lacks_names_only_the_missing_band(
    memory_store: StoreInfo,
) -> None:
    bands = ("red", PARTIAL)
    for combine in (False, True):
        uri = _uri(memory_store.uri, bands=bands, level_strategy="manual", level_name="0")
        found = validate(memory_store, uri, combine=combine)
        level_errors = [i for i in errors(found) if i.field == "levels"]
        assert len(level_errors) == 1
        assert f"has no {PARTIAL}" in level_errors[0].message
        assert "red" not in level_errors[0].message
        assert "One layer per variable" not in (level_errors[0].hint or "")

    uri = _uri(memory_store.uri, bands=bands, level_strategy="manual", level_name="1")
    assert can_load(validate(memory_store, uri, combine=False))
    assert can_load(validate(memory_store, uri, combine=True))


def test_pinning_a_level_still_errors_when_another_band_is_unknown(
    memory_store: StoreInfo,
) -> None:
    uri = _uri(memory_store.uri, bands=(PARTIAL, "typo"), level_strategy="manual", level_name="0")
    issues = errors(validate(memory_store, uri, combine=False))
    assert any(i.field == "bands" and "typo" in i.message for i in issues)
    assert any(i.field == "levels" and f"has no {PARTIAL}" in i.message for i in issues)


# --------------------------------------------------------- multi-store structure
def test_structure_difference_catches_partial_band_mismatches() -> None:
    ref = _memory_store()
    same = _memory_store()
    assert structure_difference(ref, same) is None

    no_swir = _memory_store(
        level1_extra={PARTIAL: _var(PARTIAL)},
        level2_extra={PARTIAL: _var(PARTIAL), "coastal": _var("coastal")},
    )
    diff = structure_difference(ref, no_swir)
    assert diff is not None and PARTIAL_2 in diff

    shifted = _memory_store(
        level1_extra={PARTIAL_2: _var(PARTIAL_2)},
        level2_extra={
            PARTIAL: _var(PARTIAL),
            PARTIAL_2: _var(PARTIAL_2),
            "coastal": _var("coastal"),
        },
    )
    diff = structure_difference(ref, shifted)
    assert diff is not None and PARTIAL in diff and "levels" in diff


# ------------------------------------------------------------ real Zarr store I/O
def test_the_reader_finds_the_band_at_every_level_it_may_pick(mixed_uri: str) -> None:
    handle = open_store(mixed_uri, RefSpec.branch("main"))
    dataset = describe_store(handle).dataset("mix")
    assert dataset is not None
    dataset = dataset.for_variables((PARTIAL, PARTIAL_2))
    reader = DatasetReader(handle, dataset)
    for level in dataset.levels:
        assert reader.variable_info(PARTIAL, level).name == PARTIAL
        assert reader.variable_info(PARTIAL_2, level).name == PARTIAL_2

    result = reader.read(
        ReadRequest(
            bounds=dataset.bbox,
            width=25,
            height=25,
            variables=(PARTIAL, PARTIAL_2),
            indices={"time": 1},
            resampling="nearest",
            strategy="base",
        )
    )
    np.testing.assert_array_equal(result.data[0], _pattern(25, 25, PARTIAL_OFFSET + 1))
    np.testing.assert_array_equal(result.data[1], _pattern(25, 25, PARTIAL_2_OFFSET + 1))


def test_reader_reads_mixed_resolution_composite_from_finest_shared_level(mixed_uri: str) -> None:
    handle = open_store(mixed_uri, RefSpec.branch("main"))
    dataset = describe_store(handle).dataset("mix")
    assert dataset is not None
    dataset = dataset.for_variables(("green", PARTIAL))
    assert [lv.name for lv in dataset.levels] == ["1", "2"]
    reader = DatasetReader(handle, dataset)

    # Even when requesting level 0's pixel grid (50x50), "auto" resolves to level 1
    # (the highest-resolution level shared by green and nir).
    zoomed_in = reader.read(
        ReadRequest(
            bounds=dataset.bbox,
            width=50,
            height=50,
            variables=("green", PARTIAL),
            indices={"time": 1},
            resampling="nearest",
            strategy="auto",
        )
    )
    assert zoomed_in.level.name == "1"
    assert zoomed_in.mask.all()

    at_base = reader.read(
        ReadRequest(
            bounds=dataset.bbox,
            width=25,
            height=25,
            variables=("green", PARTIAL),
            indices={"time": 1},
            resampling="nearest",
            strategy="auto",
        )
    )
    assert at_base.level.name == "1"
    np.testing.assert_array_equal(at_base.data[0], _pattern(25, 25, 23 + 1))
    np.testing.assert_array_equal(at_base.data[1], _pattern(25, 25, PARTIAL_OFFSET + 1))

    zoomed_out = reader.read(
        ReadRequest(
            bounds=dataset.bbox,
            width=6,
            height=6,
            variables=("green", PARTIAL),
            indices={"time": 1},
            resampling="nearest",
            strategy="auto",
        )
    )
    assert zoomed_out.level.name == "2"
    assert zoomed_out.mask.any()


def test_axes_unique_to_coarser_level_variables_are_discovered(tmp_path: Path) -> None:
    """A 2-D finest level must not hide a non-spatial axis on a coarser-level band."""
    zarr = pytest.importorskip("zarr")

    target = tmp_path / "coarse_axis.zarr"
    root = zarr.open_group(str(target), mode="w", zarr_format=3)
    group = root.create_group("cube")
    span = 1000.0
    bbox = [ORIGIN_X, ORIGIN_Y - span, ORIGIN_X + span, ORIGIN_Y]
    group.attrs.update(
        {
            "proj:code": CONV_EPSG,
            "multiscales": {
                "layout": [
                    {"asset": "0"},
                    {"asset": "1", "derived_from": "0", "transform": {"scale": [2, 2]}},
                ]
            },
            "spatial:bbox": bbox,
        }
    )
    ref = group.create_array("spatial_ref", shape=(), dtype="int64", fill_value=0)
    ref.attrs.update({"crs_wkt": _UTM33_WKT, "grid_mapping_name": "transverse_mercator"})

    lv0 = group.create_group("0")
    lv0.attrs.update(
        {
            "spatial:transform": [20.0, 0.0, ORIGIN_X, 0.0, -20.0, ORIGIN_Y],
            "spatial:bbox": bbox,
            "spatial:shape": [50, 50],
            "spatial:dimensions": ["y", "x"],
        }
    )
    lv0.create_array("static", shape=(50, 50), dtype="uint8", dimension_names=("y", "x"))

    lv1 = group.create_group("1")
    lv1.attrs.update(
        {
            "spatial:transform": [40.0, 0.0, ORIGIN_X, 0.0, -40.0, ORIGIN_Y],
            "spatial:bbox": bbox,
            "spatial:shape": [25, 25],
            "spatial:dimensions": ["y", "x"],
        }
    )
    lv1.create_array("static", shape=(25, 25), dtype="uint8", dimension_names=("y", "x"))
    lv1.create_array("series", shape=(3, 25, 25), dtype="uint8", dimension_names=("time", "y", "x"))
    time_coord = lv1.create_array("time", shape=(3,), dtype="int64", dimension_names=("time",))
    time_coord[:] = np.array([0, 1, 2], dtype="int64")
    time_coord.attrs.update({"units": "days since 2024-01-01", "calendar": "proleptic_gregorian"})

    described = describe_store(open_store(target.as_posix())).dataset("cube")
    assert described is not None
    assert [axis.name for axis in described.axes] == ["time"]
    assert described.axes[0].size == 3
    assert len(described.axes[0].labels) == 3
