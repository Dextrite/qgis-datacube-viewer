"""Windowed pixel reads with pyramid-level selection and decimation.

The core loop is: given projected bounds and an output pixel size, pick the cheapest
pyramid level that still has enough detail, read only the pixels that level needs, and
resample them onto the requested grid.

Two things make this non-trivial for real stores:

**The pyramid can have gaps.** The sample store jumps 0.2 m -> 6.4 m between level 0
and level 1. Asked for 2.6 m/px (a 1920-wide canvas over the full 5 km extent), the
"detailed enough" rule picks level 0 — and a naive implementation then reads
25000 x 13500 = 337 million source pixels for a 1920 x 1080 canvas. So level selection
is followed by a **read budget check** that walks to coarser levels until the read fits,
trading sharpness for a render that actually finishes. See :attr:`ReaderConfig.max_source_pixels`.

**Non-spatial dimensions must be reduced.** Every variable here is ``(time, y, x)``;
QGIS wants a 2-D block, so the caller supplies one index per extra dimension.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .errors import ReadError
from .geometry import Affine, BBox, Window, window_from_bounds
from .model import DatasetInfo, LevelInfo, VariableInfo, resolve_nodata, select_level
from .store import StoreHandle

Resampling = Literal["nearest", "average", "bilinear"]
LevelStrategy = Literal["auto", "manual", "base", "coarsest"]
#: When a bilinear output pixel next to nodata counts as data: when any of its
#: corners with weight is valid (GDAL's rule), when at least half its weight is, or
#: only when all of them are.
BilinearValidity = Literal["any", "half", "all"]
BILINEAR_VALIDITY_RULES: tuple[BilinearValidity, ...] = ("any", "half", "all")

#: Called as ``(fraction done, storage chunk shape or None if unchunked)``.
ReadProgress = Callable[[float, "tuple[int, ...] | None"], None]
#: Most chunks one read of :meth:`DatasetReader.read_along` covers.
PROFILE_MAX_BATCH_CHUNKS = 32
#: ``(fewest chunks per read, reads to aim for)`` by whether a read fetches its
#: chunks in parallel. Where it does, small reads would give that up, so there are
#: fewer of them; where it does not, they cost next to nothing.
_PROFILE_BATCHING = {True: (4, 10), False: (1, 100)}

#: Resampling methods offered to the user, in menu order.
RESAMPLING_METHODS: tuple[Resampling, ...] = ("nearest", "average", "bilinear")


@dataclass(frozen=True)
class ReaderConfig:
    """Tunables for the read path."""

    #: Hard cap on source pixels decoded for one band of one request. 48 MPix is
    #: roughly 8 chunks of 2500x2500 — enough to cover a canvas-sized request at a
    #: matching level, small enough to stay interactive on a slow store.
    max_source_pixels: int = 48_000_000
    #: Byte budget for the decoded-source cache.
    cache_bytes: int = 256 * 1024 * 1024
    #: Extra source pixels read around the window, so bilinear has neighbours.
    halo: int = 1
    #: See :data:`BilinearValidity`.
    bilinear_validity: BilinearValidity = "any"


@dataclass(frozen=True)
class ReadRequest:
    """One rectangular read, in projected coordinates."""

    bounds: BBox
    width: int
    height: int
    variables: tuple[str, ...]
    #: Index to take along each non-spatial dimension, e.g. ``{"time": 1}``.
    indices: Mapping[str, int] = field(default_factory=dict)
    resampling: Resampling = "nearest"
    strategy: LevelStrategy = "auto"
    #: Level name to use when ``strategy == "manual"``.
    level_name: str | None = None

    @property
    def target_xres(self) -> float:
        return self.bounds.width / self.width if self.width else 0.0

    @property
    def target_yres(self) -> float:
        return self.bounds.height / self.height if self.height else 0.0


@dataclass
class ReadResult:
    """Pixels for one request, already on the requested grid."""

    #: ``(len(variables), height, width)``, in physical units: CF ``scale_factor``
    #: and ``add_offset`` are applied (as float32) where a variable declares them,
    #: otherwise the dtype is as stored.
    data: np.ndarray
    #: ``(height, width)`` bool, True where the pixel is real data.
    mask: np.ndarray
    level: LevelInfo
    #: Source window actually read at that level (clamped to the array).
    source_window: Window
    #: True when the level was coarsened to stay inside the read budget, so the
    #: result is upsampled and the UI may want to say so.
    budget_limited: bool = False
    #: True when no part of the request overlapped the dataset.
    empty: bool = False

    @property
    def nbands(self) -> int:
        return int(self.data.shape[0])


# ------------------------------------------------------------------ source cache
class _BlockCache:
    """Byte-bounded LRU cache of decoded source windows."""

    def __init__(self, max_bytes: int):
        self._max_bytes = max_bytes
        self._bytes = 0
        self._entries: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> np.ndarray | None:
        with self._lock:
            value = self._entries.get(key)
            if value is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: tuple, value: np.ndarray) -> None:
        nbytes = int(value.nbytes)
        if nbytes > self._max_bytes:
            return
        with self._lock:
            if key in self._entries:
                self._bytes -= int(self._entries[key].nbytes)
            self._entries[key] = value
            self._entries.move_to_end(key)
            self._bytes += nbytes
            while self._bytes > self._max_bytes and self._entries:
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= int(evicted.nbytes)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._bytes,
                "hits": self.hits,
                "misses": self.misses,
            }


# ------------------------------------------------------------------------- reader
class DatasetReader:
    """Reads windows out of one dataset of one snapshot.

    Cheap to construct and safe to share between threads: Zarr 3's sync API and
    Icechunk's read-only store both tolerate concurrent gets, and the block cache is
    lock-guarded.
    """

    def __init__(
        self,
        handle: StoreHandle,
        dataset: DatasetInfo,
        config: ReaderConfig | None = None,
        nodata: tuple[float, ...] | None = None,
    ):
        self.handle = handle
        self.dataset = dataset
        self.config = config or ReaderConfig()
        #: Layer-level nodata override; see :func:`.model.resolve_nodata`.
        self.nodata = nodata
        self._cache = _BlockCache(self.config.cache_bytes)
        self._arrays: dict[str, Any] = {}
        self._array_lock = threading.RLock()

    # -- plumbing ---------------------------------------------------------
    def _array(self, level: LevelInfo, variable: str) -> Any:
        key = f"{level.path}/{variable}"
        with self._array_lock:
            array = self._arrays.get(key)
            if array is None:
                array = self.handle.array(key)
                self._arrays[key] = array
            return array

    def variable_info(self, name: str, level: LevelInfo | None = None) -> VariableInfo:
        level = level or self.dataset.base
        info = level.variables.get(name)
        if info is None:
            raise ReadError(
                f"Variable {name!r} is not present at level {level.name!r}. "
                f"Available: {sorted(level.variables)}"
            )
        return info

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def cache_stats(self) -> dict[str, int]:
        return self._cache.stats

    # -- level selection --------------------------------------------------
    def choose_level(self, request: ReadRequest) -> tuple[LevelInfo, bool]:
        """Pick the level to read, honouring the strategy and the read budget.

        Returns ``(level, budget_limited)``.
        """
        levels = self.dataset.levels
        if request.strategy == "manual" and request.level_name:
            level = self.dataset.level_by_name(request.level_name)
            if level is None:
                raise ReadError(
                    f"No pyramid level named {request.level_name!r}. "
                    f"Available: {[lv.name for lv in levels]}"
                )
            # A manual choice is an instruction, not a hint: don't second-guess it.
            return level, False
        if request.strategy == "base":
            return levels[0], False
        if request.strategy == "coarsest":
            return levels[-1], False

        level = select_level(levels, request.target_xres, request.target_yres)

        # Read budget: walk to coarser levels while the source window is too big.
        budget_limited = False
        ordered = list(levels)  # finest first
        idx = ordered.index(level)
        while idx < len(ordered) - 1:
            window = self._source_window(ordered[idx], request.bounds)
            if window.size <= self.config.max_source_pixels:
                break
            idx += 1
            budget_limited = True
        return ordered[idx], budget_limited

    def _source_window(self, level: LevelInfo, bounds: BBox) -> Window:
        """Clamped source window on ``level`` covering ``bounds`` (plus halo)."""
        raw = window_from_bounds(level.transform, bounds)
        halo = self.config.halo
        padded = Window(
            raw.col_off - halo,
            raw.row_off - halo,
            raw.width + 2 * halo,
            raw.height + 2 * halo,
        )
        return padded.clamp(level.width, level.height)

    # -- reading ----------------------------------------------------------
    def _index_tuple(
        self, info: VariableInfo, level: LevelInfo, window: Window, indices: Mapping[str, int]
    ) -> tuple[tuple, bool]:
        """Build a Zarr index tuple, and whether the result needs a y/x transpose."""
        yx = _spatial_axes(info)
        if yx is None:
            raise ReadError(f"Variable {info.name!r} has no identifiable y/x axes: {info.dims}")
        yi, xi = yx
        # A cropped level counts its pixels from the crop; the array from its corner.
        ox, oy = level.origin
        row_slice = slice(window.row_off + oy, window.row_end + oy)
        col_slice = slice(window.col_off + ox, window.col_end + ox)

        idx: list[Any] = []
        for axis, dim in enumerate(info.dims):
            if axis == yi:
                idx.append(row_slice)
            elif axis == xi:
                idx.append(col_slice)
            else:
                size = info.shape[axis]
                position = int(indices.get(dim, 0))
                if not 0 <= position < size:
                    raise ReadError(
                        f"Index {position} is out of range for dimension {dim!r} "
                        f"of {info.name!r} (size {size})."
                    )
                idx.append(position)
        return tuple(idx), yi > xi

    def _read_source(
        self,
        level: LevelInfo,
        variable: str,
        window: Window,
        indices: Mapping[str, int],
        use_cache: bool = True,
    ) -> np.ndarray:
        """Decode one source window, via the cache unless ``use_cache`` is off."""
        info = self.variable_info(variable, level)
        key = (
            self.handle.snapshot_id or self.handle.uri,
            level.path,
            variable,
            tuple(sorted(indices.items())),
            # In the array's own pixels: two crops of one dataset must not share.
            (
                window.col_off + level.origin[0],
                window.row_off + level.origin[1],
                window.width,
                window.height,
            ),
        )
        cached = self._cache.get(key) if use_cache else None
        if cached is not None:
            return cached

        idx, needs_transpose = self._index_tuple(info, level, window, indices)
        array = self._array(level, variable)
        try:
            block = np.asarray(array[idx])
        except Exception as exc:
            raise ReadError(
                f"Failed to read {variable!r} from level {level.name!r}: {exc}"
            ) from exc
        if needs_transpose:
            block = block.T
        if block.ndim != 2:
            block = np.reshape(block, (window.height, window.width))
        block = np.ascontiguousarray(block)
        if use_cache:
            self._cache.put(key, block)
        return block

    def read_window(
        self,
        variable: str,
        window: Window,
        indices: Mapping[str, int] | None = None,
        level: LevelInfo | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Native pixels of one window, in physical units, and which are data.

        No resampling and no georeferencing: for statistics, which want every pixel
        exactly once. ``window`` must lie inside ``level`` (the base by default).
        Returns the values (scaled to float32 where the variable declares a scale)
        and a validity mask, or ``None`` for the mask when every pixel is data.

        Bypasses the decoded-window cache: a scan over the whole cube would
        otherwise evict every tile the map is drawing from.
        """
        level = level or self.dataset.base
        info = self.variable_info(variable, level)
        source = self._read_source(level, variable, window, indices or {}, use_cache=False)
        valid = _source_validity(source, info, self.nodata)
        if info.needs_scaling:
            return _apply_scaling(source, info), valid
        return source, valid

    def read_along(
        self,
        variable: str,
        axis: str,
        col: int,
        row: int,
        indices: Mapping[str, int] | None = None,
        level: LevelInfo | None = None,
        progress: ReadProgress | None = None,
    ) -> np.ndarray:
        """Every value of one pixel along one non-spatial axis, in physical units.

        ``col``/``row`` index ``level`` (the base by default). Every other
        non-spatial axis stays at its index in ``indices`` (0 when absent), as in
        :meth:`read`. Returns float64 with NaN where the value is nodata, scaled
        where the variable declares a scale. Touches every chunk along ``axis``
        at that pixel, in reads of :func:`profile_batch_chunks` whole chunks;
        bypasses the decoded-window cache, which holds 2-D windows.

        ``progress`` is called before each read and once at the end. Whatever it
        raises passes through and stops the reading, which is how to cancel.
        """
        level = level or self.dataset.base
        info = self.variable_info(variable, level)
        position = info.axis_index(axis)
        if position is None:
            raise ReadError(f"Variable {variable!r} has no {axis!r} axis: {info.dims}")
        if not (0 <= col < level.width and 0 <= row < level.height):
            raise ReadError(
                f"Pixel ({col}, {row}) is outside level {level.name!r} "
                f"({level.width}x{level.height})."
            )
        idx, _ = self._index_tuple(info, level, Window(col, row, 1, 1), indices or {})
        picked: list[Any] = []
        for i, part in enumerate(idx):
            if i == position:
                picked.append(slice(None))
            elif isinstance(part, slice):  # the 1-pixel y or x slice
                picked.append(part.start)
            else:
                picked.append(part)
        array = self._array(level, variable)
        chunks = array.chunks
        size = info.shape[position]
        # Whole chunks per batch, so that no chunk is decoded twice.
        if chunks:
            length = chunks[position]
            count = -(-size // length)
            step = length * profile_batch_chunks(count, array.parallel_reads)
        else:
            step = size
        parts = []
        for start in range(0, size, step):
            if progress is not None:
                progress(start / size, chunks)
            picked[position] = slice(start, min(start + step, size))
            try:
                parts.append(np.asarray(array[tuple(picked)]).reshape(-1))
            except Exception as exc:
                raise ReadError(
                    f"Failed to read {variable!r} along {axis!r} from level {level.name!r}: {exc}"
                ) from exc
        if progress is not None:
            progress(1.0, chunks)
        source = np.concatenate(parts)
        valid = _source_validity(source, info, self.nodata)
        values = (_apply_scaling(source, info) if info.needs_scaling else source).astype(np.float64)
        if valid is not None:
            values[~valid] = np.nan
        return values

    def read(self, request: ReadRequest) -> ReadResult:
        """Read ``request`` and return pixels already on the requested grid."""
        if request.width <= 0 or request.height <= 0:
            raise ReadError("Requested block size must be positive.")
        if not request.variables:
            raise ReadError("No variables requested.")

        level, budget_limited = self.choose_level(request)
        first = self.variable_info(request.variables[0], level)
        dtype = np.dtype(np.float32) if first.needs_scaling else np.dtype(first.dtype)

        window = self._source_window(level, request.bounds)
        if window.is_empty or not request.bounds.intersects(level.bbox):
            return ReadResult(
                data=np.zeros((len(request.variables), request.height, request.width), dtype=dtype),
                mask=np.zeros((request.height, request.width), dtype=bool),
                level=level,
                source_window=window,
                budget_limited=budget_limited,
                empty=True,
            )

        # Transform of the *window* we actually read, so sampling maths is local.
        window_transform = level.transform.translated(window.col_off, window.row_off)
        sampler = _Sampler.build(
            window_transform,
            window.width,
            window.height,
            request.bounds,
            request.width,
            request.height,
            request.resampling,
        )

        # Nodata is masked on the *source* pixels, before resampling. Masking after
        # would let "average" and "bilinear" blend fill values into their real
        # neighbours: a uint16 coastline pixel half ocean (65535) and half land
        # (~15000) averages to ~40000, which matches no fill value and passes as data.
        planes = []
        mask = sampler.coverage.copy()
        for variable in request.variables:
            info = self.variable_info(variable, level)
            source = self._read_source(level, variable, window, request.indices)
            plane, valid = sampler.apply(
                source,
                _source_validity(source, info, self.nodata),
                self.config.bilinear_validity,
            )
            if valid is not None:
                mask &= valid
            if info.needs_scaling:
                plane = _apply_scaling(plane, info)
            elif plane.dtype != source.dtype:
                plane = _round_to(plane, source.dtype)
            planes.append(plane)
        data = np.stack(planes, axis=0)

        return ReadResult(
            data=data,
            mask=mask,
            level=level,
            source_window=window,
            budget_limited=budget_limited,
        )

    # -- convenience ------------------------------------------------------
    def read_overview(
        self,
        variables: Sequence[str],
        max_size: int = 512,
        indices: Mapping[str, int] | None = None,
        resampling: Resampling = "average",
    ) -> ReadResult:
        """Whole-dataset thumbnail, for previews and statistics."""
        bbox = self.dataset.bbox
        aspect = bbox.height / bbox.width if bbox.width else 1.0
        if aspect >= 1.0:
            height = max_size
            width = max(round(max_size / aspect), 1)
        else:
            width = max_size
            height = max(round(max_size * aspect), 1)
        return self.read(
            ReadRequest(
                bounds=bbox,
                width=width,
                height=height,
                variables=tuple(variables),
                indices=dict(indices or {}),
                resampling=resampling,
            )
        )

    def with_dataset(self, dataset: DatasetInfo) -> DatasetReader:
        return DatasetReader(self.handle, dataset, self.config, self.nodata)

    def rebind(self, handle: StoreHandle, dataset: DatasetInfo | None = None) -> DatasetReader:
        """A reader on a different snapshot — used for time travel."""
        return DatasetReader(handle, dataset or self.dataset, self.config, self.nodata)


def profile_batch_chunks(count: int, parallel: bool) -> int:
    """How many of the ``count`` chunks along an axis to take per read."""
    fewest, reads = _PROFILE_BATCHING[parallel]
    return min(max(-(-count // reads), fewest), PROFILE_MAX_BATCH_CHUNKS)


def _spatial_axes(info: VariableInfo) -> tuple[int, int] | None:
    from .inspect import _spatial_axes as impl

    return impl(info.dims, info.shape)


def _isclose_to(data: np.ndarray, value: float) -> np.ndarray:
    if data.dtype.kind in "iu":
        # A value the type cannot hold matches nothing; casting it would wrap
        # (-9999 into uint8 is 241) and mask real pixels.
        limits = np.iinfo(data.dtype)
        if not np.isfinite(value) or value != int(value) or not limits.min <= value <= limits.max:
            return np.zeros(data.shape, dtype=bool)
        return data == np.asarray(value).astype(data.dtype)
    if data.dtype.kind == "b":
        return data == np.asarray(value).astype(data.dtype)
    return np.isclose(data, value, rtol=0.0, atol=1e-9, equal_nan=True)


def _source_validity(
    source: np.ndarray, info: VariableInfo, override: tuple[float, ...] | None
) -> np.ndarray | None:
    """True where a source pixel is real data, or ``None`` when all of them are.

    Values are compared in stored units, before scaling, like ``_FillValue``
    itself. A non-finite float is never data, declared or not.
    """
    invalid = None
    for nodata in resolve_nodata(info.nodata, override):
        hit = _isclose_to(source, nodata)
        invalid = hit if invalid is None else invalid | hit
    if source.dtype.kind == "f":
        hit = ~np.isfinite(source)
        invalid = hit if invalid is None else invalid | hit
    if invalid is None or not invalid.any():
        return None
    return ~invalid


def _apply_scaling(plane: np.ndarray, info: VariableInfo) -> np.ndarray:
    """CF ``scale_factor``/``add_offset``, applied once, in float32."""
    return plane.astype(np.float32, copy=False) * np.float32(info.scale_factor) + np.float32(
        info.add_offset
    )


def _round_to(plane: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Back to the stored dtype after a float resampling step."""
    if dtype.kind in "iub":
        if dtype.kind == "b":
            return np.rint(plane) != 0
        limits = np.iinfo(dtype)
        return np.rint(np.clip(plane, limits.min, limits.max)).astype(dtype)
    return plane.astype(dtype, copy=False)


# ----------------------------------------------------------------------- sampling
@dataclass
class _Sampler:
    """Precomputed mapping from a source window onto the output grid.

    Built once per request and reused for every band, which matters: a 4-band RGBI
    layer would otherwise recompute the same index arrays four times.

    Axis-aligned transforms — effectively all raster data — are handled separably with
    1-D index arrays. Rotated/skewed grids fall back to full 2-D index arrays.
    """

    method: Resampling
    coverage: np.ndarray
    # Separable (axis-aligned) path
    rows: np.ndarray | None = None
    cols: np.ndarray | None = None
    row_frac: np.ndarray | None = None
    col_frac: np.ndarray | None = None
    row_valid: np.ndarray | None = None
    col_valid: np.ndarray | None = None
    # Pre-averaging factors applied before sampling
    pre_factor: tuple[int, int] = (1, 1)
    # General (rotated) path
    grid_rows: np.ndarray | None = None
    grid_cols: np.ndarray | None = None
    src_shape: tuple[int, int] = (0, 0)

    @classmethod
    def build(
        cls,
        window_transform: Affine,
        src_width: int,
        src_height: int,
        bounds: BBox,
        out_width: int,
        out_height: int,
        method: Resampling,
    ) -> _Sampler:
        # Centres of the output pixels in projected coordinates.
        xs = bounds.xmin + (np.arange(out_width) + 0.5) * (bounds.width / out_width)
        ys = bounds.ymax - (np.arange(out_height) + 0.5) * (bounds.height / out_height)

        if window_transform.is_axis_aligned:
            return cls._build_separable(window_transform, src_width, src_height, xs, ys, method)
        return cls._build_general(window_transform, src_width, src_height, xs, ys, method)

    # -- separable -------------------------------------------------------
    @classmethod
    def _build_separable(
        cls,
        transform: Affine,
        src_width: int,
        src_height: int,
        xs: np.ndarray,
        ys: np.ndarray,
        method: Resampling,
    ) -> _Sampler:
        inv = transform.inverse()
        col_f = inv.a * xs + inv.c
        row_f = inv.e * ys + inv.f

        # "average" is implemented as an integer block-mean pre-pass followed by the
        # same point sampling. That is what overview building does, and it keeps the
        # arbitrary-alignment cases simple. The cost is up to half an output pixel of
        # phase error, which is invisible on screen.
        pre_y = pre_x = 1
        if method == "average":
            span_x = float(np.abs(np.diff(col_f)).mean()) if col_f.size > 1 else 1.0
            span_y = float(np.abs(np.diff(row_f)).mean()) if row_f.size > 1 else 1.0
            pre_x = max(int(span_x), 1)
            pre_y = max(int(span_y), 1)
            if pre_x > 1 or pre_y > 1:
                col_f = col_f / pre_x
                row_f = row_f / pre_y
                src_width = src_width // pre_x
                src_height = src_height // pre_y

        if method == "bilinear":
            # Sample positions relative to pixel centres.
            col_c = col_f - 0.5
            row_c = row_f - 0.5
            cols = np.floor(col_c).astype(np.int64)
            rows = np.floor(row_c).astype(np.int64)
            col_frac = (col_c - cols).astype(np.float32)
            row_frac = (row_c - rows).astype(np.float32)
            col_valid = (col_c >= -0.5) & (col_c <= src_width - 0.5)
            row_valid = (row_c >= -0.5) & (row_c <= src_height - 0.5)
            cols = np.clip(cols, 0, max(src_width - 2, 0))
            rows = np.clip(rows, 0, max(src_height - 2, 0))
        else:
            cols = np.floor(col_f).astype(np.int64)
            rows = np.floor(row_f).astype(np.int64)
            col_valid = (cols >= 0) & (cols < src_width)
            row_valid = (rows >= 0) & (rows < src_height)
            cols = np.clip(cols, 0, max(src_width - 1, 0))
            rows = np.clip(rows, 0, max(src_height - 1, 0))
            col_frac = row_frac = None

        coverage = row_valid[:, None] & col_valid[None, :]
        return cls(
            method=method,
            coverage=coverage,
            rows=rows,
            cols=cols,
            row_frac=row_frac,
            col_frac=col_frac,
            row_valid=row_valid,
            col_valid=col_valid,
            pre_factor=(pre_y, pre_x),
            src_shape=(src_height, src_width),
        )

    # -- general ---------------------------------------------------------
    @classmethod
    def _build_general(
        cls,
        transform: Affine,
        src_width: int,
        src_height: int,
        xs: np.ndarray,
        ys: np.ndarray,
        method: Resampling,
    ) -> _Sampler:
        inv = transform.inverse()
        gx, gy = np.meshgrid(xs, ys)
        col_f = inv.a * gx + inv.b * gy + inv.c
        row_f = inv.d * gx + inv.e * gy + inv.f
        cols = np.floor(col_f).astype(np.int64)
        rows = np.floor(row_f).astype(np.int64)
        coverage = (cols >= 0) & (cols < src_width) & (rows >= 0) & (rows < src_height)
        return cls(
            method="nearest" if method == "bilinear" else method,
            coverage=coverage,
            grid_rows=np.clip(rows, 0, max(src_height - 1, 0)),
            grid_cols=np.clip(cols, 0, max(src_width - 1, 0)),
            src_shape=(src_height, src_width),
        )

    # -- application -----------------------------------------------------
    def apply(
        self,
        source: np.ndarray,
        valid: np.ndarray | None = None,
        bilinear_validity: BilinearValidity = "any",
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Resample ``source`` onto the output grid.

        ``valid`` marks the source pixels that are real data (``None``: all are).
        Invalid pixels take no part in "average" or "bilinear", so a fill value
        never leaks into its neighbours. Returns the plane and, when ``valid`` was
        given, which output pixels have data behind them. "nearest" keeps the source
        dtype; the other two return float32, which the caller rounds or scales.
        """
        if self.grid_rows is not None and self.grid_cols is not None:
            picked = source[self.grid_rows, self.grid_cols]
            return picked, None if valid is None else valid[self.grid_rows, self.grid_cols]

        # Not an assert: those are stripped under `python -O`, and QGIS is started
        # with PYTHONOPTIMIZE set on some packagings. Without the check the separable
        # path would reach np.ix_(None, None) and raise an opaque TypeError from
        # inside numpy instead of naming the broken invariant.
        if self.rows is None or self.cols is None:
            raise ReadError(
                "internal error: sampler has neither a separable nor a general index grid"
            )

        block = source
        pre_y, pre_x = self.pre_factor
        if pre_y > 1 or pre_x > 1:
            block, valid = _block_mean(block, pre_y, pre_x, valid)

        if self.method == "bilinear" and self.row_frac is not None and self.col_frac is not None:
            return _bilinear(
                block, self.rows, self.cols, self.row_frac, self.col_frac, valid, bilinear_validity
            )
        index = np.ix_(self.rows, self.cols)
        return block[index], None if valid is None else valid[index]


def _block_mean(
    data: np.ndarray, fy: int, fx: int, valid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Integer block mean over the valid pixels, trimming any partial trailing block.

    A block with no valid pixel is itself invalid (and holds 0).
    """
    height = (data.shape[0] // fy) * fy
    width = (data.shape[1] // fx) * fx
    if height == 0 or width == 0:
        return data, valid
    shape = (height // fy, fy, width // fx, fx)
    trimmed = data[:height, :width]
    if valid is None:
        # float32 keeps the intermediate small; uint8/uint16 imagery loses nothing.
        return trimmed.astype(np.float32, copy=False).reshape(shape).mean(axis=(1, 3)), None
    ok = valid[:height, :width]
    values = np.where(ok, trimmed, 0).reshape(shape)
    total = values.sum(axis=(1, 3), dtype=np.float64)
    count = ok.reshape(shape).sum(axis=(1, 3))
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    return mean.astype(np.float32), count > 0


def _bilinear(
    data: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    row_frac: np.ndarray,
    col_frac: np.ndarray,
    valid: np.ndarray | None = None,
    rule: BilinearValidity = "any",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Bilinear interpolation, in float32.

    With ``valid``, the weights are renormalised over the valid corners, and
    ``rule`` decides which output pixels count as data (see :data:`BilinearValidity`).
    A corner with no weight takes no part in either.
    """
    r0 = rows
    r1 = np.minimum(rows + 1, data.shape[0] - 1)
    c0 = cols
    c1 = np.minimum(cols + 1, data.shape[1] - 1)
    corners = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]

    fx = col_frac[None, :]
    fy = row_frac[:, None]
    work = data.astype(np.float32, copy=False)

    if valid is None:
        top_left, top_right, bottom_left, bottom_right = (work[np.ix_(r, c)] for r, c in corners)
        top = top_left + (top_right - top_left) * fx
        bottom = bottom_left + (bottom_right - bottom_left) * fx
        return top + (bottom - top) * fy, None

    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    total = np.zeros((rows.size, cols.size), dtype=np.float32)
    weight = np.zeros_like(total)
    for (r, c), w in zip(corners, weights):
        ok = valid[np.ix_(r, c)]
        w = np.where(ok, w, np.float32(0))
        total += np.where(ok, work[np.ix_(r, c)], np.float32(0)) * w
        weight += w
    out = np.divide(total, weight, out=np.zeros_like(total), where=weight > 0)
    if rule == "all":
        # The weights sum to 1, so "every weighted corner is valid" is weight ~ 1.
        return out, weight >= np.float32(1.0 - 1e-5)
    if rule == "half":
        return out, weight >= 0.5
    return out, weight > 0
