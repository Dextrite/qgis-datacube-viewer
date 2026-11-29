"""The layer URI: the string QGIS persists in a project file.

Everything the provider needs to rebuild a layer from scratch has to survive a
round trip through this string, because that is all QGIS hands back when a project
is reopened. It is deliberately readable ``key=value&key=value`` rather than JSON
so a user can eyeball — and hand-edit — a layer source in a ``.qgs`` file.

Two rules shape the design:

* **No secrets.** Project files are plain text and get committed to repositories.
  Cloud credentials come from the ambient environment, never from here.
* **Both the ref and the resolved snapshot are stored.** ``ref`` is what the user
  asked for ("branch main"); ``snapshot`` is what that meant at load time. Keeping
  both lets a reopened project either follow the branch or reproduce exactly what
  was on screen, and lets the UI show "your branch has moved on since this project
  was saved".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from urllib.parse import quote, unquote

from .core import RefSpec
from .core.reader import RESAMPLING_METHODS, LevelStrategy, Resampling

#: Provider key. Must match the string given to ``QgsProviderMetadata`` and the
#: third argument of ``QgsRasterLayer(uri, name, key)``. Upstream registers
#: "geozarr", and the registry holds one provider per key for the whole session, so
#: sharing it would hand every layer of both plugins to whichever loaded first.
PROVIDER_KEY = "datacube_viewer"
PROVIDER_DESCRIPTION = "Datacube Viewer: Zarr / NetCDF / Icechunk raster"

#: Layer custom property holding the reason a layer failed to load. Namespaced by
#: the provider key for the same reason.
ERROR_PROPERTY = f"{PROVIDER_KEY}/error"

#: Layer custom property holding the live axis indices, in the same ``dim=int``
#: syntax as the ``index=`` URI component.
#:
#: This exists because moving a slider cannot update the string QGIS saves.
#: :meth:`DatacubeRasterProvider.dataSourceUri` reports live state, but
#: ``QgsMapLayer`` writes ``<datasource>`` from its own cached copy, which only
#: ``setDataSource()`` refreshes — and that rebuilds the provider from scratch,
#: dropping the open store handle and the block cache. Custom properties *are*
#: persisted, so the scrubber writes here and the plugin re-applies it when the
#: project is read. See ``DatacubeViewerPlugin._on_layer_added``.
INDEX_PROPERTY = f"{PROVIDER_KEY}/indices"

#: Layer custom property overriding whether the stretch follows the slice.
#: Unset means "do what the layer's own min/max origin implies" -- see
#: ``gui.axis_panel.should_restretch``. Set to "0"/"1" by the cube panel's
#: checkbox, and persisted so the choice is per variable and survives a save.
RESTRETCH_PROPERTY = f"{PROVIDER_KEY}/restretch"

#: Layer custom property holding how this layer's colour range is derived (method
#: and accuracy, as JSON). Needed because a range fixed across the cube sets the
#: min/max origin to "user defined", which has no room left for the method.
#: See ``provider.statistics.layer_method``.
STRETCH_METHOD_PROPERTY = f"{PROVIDER_KEY}/stretch_method"

#: Layer custom property describing the fixed range: whether it is exact and how
#: many slices it was read from, as JSON. Shown in the cube panel.
RANGE_INFO_PROPERTY = f"{PROVIDER_KEY}/range_info"

#: Layer custom property holding the legend labels the clipping indicator wrote,
#: so it never overwrites a label the user typed. See ``provider.statistics``.
CLIP_LABELS_PROPERTY = f"{PROVIDER_KEY}/clip_labels"

LEVEL_STRATEGIES: tuple[LevelStrategy, ...] = ("auto", "manual", "base", "coarsest")


class UriError(ValueError):
    """A layer URI could not be parsed."""


def _encode(value: str) -> str:
    # Keep ':' and '/' literal: they appear in every path, ref and CRS string, and
    # escaping them turns a readable URI into line noise for no benefit.
    return quote(str(value), safe=":/")


@dataclass(frozen=True)
class LayerUri:
    """Parsed form of a ``datacube_viewer`` layer source."""

    store_uri: str
    dataset: str = ""
    ref: RefSpec = field(default_factory=lambda: RefSpec.branch("main"))
    #: Snapshot the ref resolved to when the layer was created. Informational on
    #: load unless ``pin_snapshot`` is set, in which case it is authoritative.
    snapshot_id: str | None = None
    #: Read the recorded ``snapshot_id`` instead of re-resolving ``ref``.
    pin_snapshot: bool = False
    bands: tuple[str, ...] = ()
    #: One index per non-spatial dimension, e.g. ``{"time": 0}``.
    indices: Mapping[str, int] = field(default_factory=dict)
    #: The steps the layer may visit along each non-spatial dimension, e.g.
    #: ``{"time": (3, 4, 5), "sensor": (0, 2)}``: the cube panel's sliders step
    #: through these and the whole-cube colour range is taken over them. A
    #: dimension left out is whole. See :func:`.core.model.axis_steps`.
    subset: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    resampling: Resampling = "average"
    level_strategy: LevelStrategy = "auto"
    level_name: str | None = None
    crs_override: str | None = None
    #: Stored values to treat as nodata, replacing the store's own ``_FillValue``.
    #: ``None`` (key absent) follows the store, ``()`` (``nodata=``) masks nothing.
    #: See :func:`.core.model.resolve_nodata`.
    nodata: tuple[float, ...] | None = None
    #: Force a store kind instead of sniffing it ("icechunk" or "zarr").
    kind: str | None = None
    #: ``(xmin, ymin, xmax, ymax)`` in the dataset's CRS: the layer shows only
    #: this part of the dataset, grown to whole pixels. None is all of it.
    bbox: tuple[float, float, float, float] | None = None

    # -- effective ref ----------------------------------------------------
    @property
    def effective_ref(self) -> RefSpec:
        """The ref to actually open: a pin beats the recorded branch/tag."""
        if self.pin_snapshot and self.snapshot_id:
            return RefSpec.snapshot(self.snapshot_id)
        return self.ref

    def with_ref(self, ref: RefSpec, snapshot_id: str | None = None) -> LayerUri:
        return replace(
            self,
            ref=ref,
            snapshot_id=snapshot_id or (ref.value if ref.kind == "snapshot" else None),
            pin_snapshot=ref.kind == "snapshot",
        )

    # -- serialisation ----------------------------------------------------
    def encode(self) -> str:
        parts = [f"url={_encode(self.store_uri)}"]
        if self.dataset:
            parts.append(f"dataset={_encode(self.dataset)}")
        parts.append(f"ref={_encode(self.ref.label)}")
        if self.snapshot_id:
            parts.append(f"snapshot={_encode(self.snapshot_id)}")
        if self.pin_snapshot:
            parts.append("pin=1")
        if self.bands:
            parts.append(f"bands={_encode(','.join(self.bands))}")
        if self.indices:
            joined = ",".join(f"{k}={int(v)}" for k, v in sorted(self.indices.items()))
            parts.append(f"index={_encode(joined)}")
        if self.subset:
            parts.append(f"subset={_encode(encode_subset(self.subset))}")
        parts.append(f"resampling={self.resampling}")
        parts.append(f"levels={self.level_strategy}")
        if self.level_name:
            parts.append(f"level={_encode(self.level_name)}")
        if self.crs_override:
            parts.append(f"crs={_encode(self.crs_override)}")
        if self.nodata is not None:
            parts.append(f"nodata={_encode(encode_nodata(self.nodata))}")
        if self.kind:
            parts.append(f"kind={self.kind}")
        if self.bbox is not None:
            parts.append(f"bbox={_encode(encode_bbox(self.bbox))}")
        return "&".join(parts)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.encode()

    @property
    def summary(self) -> str:
        """One line for log messages and window titles."""
        where = f"{self.store_uri}::{self.dataset or '/'}"
        bands = ",".join(self.bands) if self.bands else "?"
        return f"{where} [{bands}] @ {self.effective_ref.label}"


def per_variable(uri: LayerUri) -> tuple[LayerUri, ...]:
    """Split a multi-variable selection into one single-band URI per variable.

    A multi-band ``datacube_viewer`` layer is an R/G/B composite: QGIS stretches each
    band independently and paints them as colour channels. That is right for
    red/green/blue reflectance and wrong for everything else — a store holding
    temperature, precipitation and humidity drawn as a composite is a colourful lie,
    and there is no stretch, no colour ramp and no legend that can rescue it. One
    single-band layer per variable gives each its own stretch, ramp and visibility.

    Band order is preserved, so layers come out in the order the user arranged them.
    A URI naming one variable or none comes back unchanged, so callers do not have to
    special-case the common load.
    """
    if len(uri.bands) <= 1:
        return (uri,)
    return tuple(replace(uri, bands=(name,)) for name in uri.bands)


def encode_steps(steps: tuple[int, ...]) -> str:
    """``(0, 1, 2, 3, 7, 9, 10)`` as ``0..3;7;9..10``: runs inclusive, ``;`` between."""
    ordered = sorted({int(step) for step in steps})
    runs: list[str] = []
    start = 0
    for position in range(1, len(ordered) + 1):
        if position < len(ordered) and ordered[position] == ordered[position - 1] + 1:
            continue
        first, last = ordered[start], ordered[position - 1]
        runs.append(str(first) if first == last else f"{first}..{last}")
        start = position
    return ";".join(runs)


def _parse_steps(name: str, text: str) -> tuple[int, ...]:
    out: set[int] = set()
    for chunk in text.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        first, sep, last = chunk.partition("..")
        try:
            low = int(first)
            high = int(last) if sep else low
        except ValueError as exc:
            raise UriError(
                f"Subset of {name!r} must be indices and 'first..last' runs, got {chunk!r}."
            ) from exc
        if low < 0 or high < low:
            raise UriError(f"Subset of {name!r} has an empty or negative run {chunk!r}.")
        out.update(range(low, high + 1))
    return tuple(sorted(out))


def encode_bbox(bbox: tuple[float, float, float, float]) -> str:
    """``xmin,ymin,xmax,ymax``, each as the shortest text that reads back exactly."""
    return ",".join(repr(float(value)) for value in bbox)


def decode_bbox(text: str) -> tuple[float, float, float, float]:
    """Parse :func:`encode_bbox`. Raises :class:`UriError` on malformed input."""
    parts = [part.strip() for part in text.split(",")]
    try:
        xmin, ymin, xmax, ymax = (float(part) for part in parts)
    except ValueError as exc:
        raise UriError(f"The extent must be 'xmin,ymin,xmax,ymax', got {text!r}.") from exc
    if not all(map(math.isfinite, (xmin, ymin, xmax, ymax))) or xmax <= xmin or ymax <= ymin:
        raise UriError(f"The extent {text!r} is empty or not a number.")
    return xmin, ymin, xmax, ymax


def encode_subset(subset: Mapping[str, tuple[int, ...]]) -> str:
    """Serialise a subset as ``dim=steps,dim=steps``, sorted, like the indices.

    See :func:`encode_steps` for one axis's steps.
    """
    return ",".join(f"{name}={encode_steps(steps)}" for name, steps in sorted(subset.items()))


def decode_subset(text: str) -> dict[str, tuple[int, ...]]:
    """Parse :func:`encode_subset`. Raises :class:`UriError` on malformed input."""
    out: dict[str, tuple[int, ...]] = {}
    for chunk in (text or "").split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, sep, value = chunk.partition("=")
        if not sep:
            raise UriError(f"Malformed subset entry {chunk!r}; expected 'dim=first..last'.")
        out[name.strip()] = _parse_steps(name.strip(), value)
    return out


def _parse_ref(text: str) -> RefSpec:
    kind, sep, value = text.partition(":")
    if sep and kind in ("branch", "tag", "snapshot"):
        return RefSpec(kind, value)  # type: ignore[arg-type]
    # A bare word is a branch name; that is what a hand-editing user means.
    return RefSpec.branch(text)


def _parse_indices(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, sep, value = chunk.partition("=")
        if not sep:
            raise UriError(f"Malformed index entry {chunk!r}; expected 'dim=integer'.")
        try:
            out[name.strip()] = int(value)
        except ValueError as exc:
            raise UriError(
                f"Index for {name.strip()!r} must be an integer, got {value!r}."
            ) from exc
    return out


def encode_nodata(values: tuple[float, ...]) -> str:
    """Serialise nodata values as a comma list, whole numbers without a ``.0``."""
    return ",".join(str(int(v)) if float(v).is_integer() else repr(float(v)) for v in values)


def _parse_nodata(text: str) -> tuple[float, ...]:
    out: list[float] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            value = float(chunk)
        except ValueError as exc:
            raise UriError(f"Nodata must be a number, got {chunk!r}.") from exc
        if not math.isfinite(value):
            # NaN needs no entry: non-finite pixels are already left out of statistics.
            raise UriError(f"Nodata must be a finite number, got {chunk!r}.")
        out.append(value)
    return tuple(out)


def encode_indices(indices: Mapping[str, int]) -> str:
    """Serialise axis indices for :data:`INDEX_PROPERTY`.

    Deliberately the same ``dim=int,dim=int`` syntax as the URI's ``index=``
    component, sorted, so the two are interchangeable and a user reading a ``.qgs``
    file sees one format rather than two.
    """
    return ",".join(f"{name}={int(value)}" for name, value in sorted(indices.items()))


def decode_indices(text: str) -> dict[str, int]:
    """Parse :func:`encode_indices`. Raises :class:`UriError` on malformed input."""
    return _parse_indices(text or "")


def _parse_bool(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes", "on"}


def decode_uri(uri: str) -> LayerUri:
    """Parse a ``datacube_viewer`` layer source.

    A bare path with no ``=`` is accepted as shorthand for ``url=<path>``, which
    makes ``QgsRasterLayer("/data/store", "x", "datacube_viewer")`` work from the console.
    """
    text = (uri or "").strip()
    if not text:
        raise UriError("Empty layer URI.")
    if "=" not in text:
        return LayerUri(store_uri=text)

    fields: dict[str, str] = {}
    for part in text.split("&"):
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise UriError(f"Malformed URI fragment {part!r}; expected 'key=value'.")
        fields[key.strip().lower()] = unquote(value)

    store_uri = fields.get("url") or fields.get("path") or ""
    if not store_uri:
        raise UriError("Layer URI has no 'url=' component pointing at a store.")

    resampling = fields.get("resampling", "average").lower()
    if resampling not in RESAMPLING_METHODS:
        raise UriError(
            f"Unknown resampling {resampling!r}. Expected one of {list(RESAMPLING_METHODS)}."
        )
    strategy = fields.get("levels", "auto").lower()
    if strategy not in LEVEL_STRATEGIES:
        raise UriError(
            f"Unknown level strategy {strategy!r}. Expected one of {list(LEVEL_STRATEGIES)}."
        )

    bands_raw = fields.get("bands", "")
    bands = tuple(b for b in (s.strip() for s in bands_raw.split(",")) if b)

    return LayerUri(
        store_uri=store_uri,
        dataset=fields.get("dataset", ""),
        ref=_parse_ref(fields.get("ref", "branch:main")),
        snapshot_id=fields.get("snapshot") or None,
        pin_snapshot=_parse_bool(fields.get("pin", "")),
        bands=bands,
        indices=_parse_indices(fields.get("index", "")),
        subset=decode_subset(fields.get("subset", "")),
        resampling=resampling,  # type: ignore[arg-type]
        level_strategy=strategy,  # type: ignore[arg-type]
        level_name=fields.get("level") or None,
        crs_override=fields.get("crs") or None,
        nodata=_parse_nodata(fields["nodata"]) if "nodata" in fields else None,
        kind=(fields.get("kind") or None),
        bbox=decode_bbox(fields["bbox"]) if fields.get("bbox") else None,
    )
