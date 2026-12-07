"""Plugin settings that the provider reads, not only the GUI.

Stored in ``QgsSettings`` under ``plugins/datacube_viewer/``. The settings page in
Settings → Options (:mod:`datacube_viewer.gui.options`) writes them; everything
here only reads and writes values, so the provider can use it without importing
any widgets.
"""

from __future__ import annotations

from qgis.core import QgsSettings

from .core.reader import BILINEAR_VALIDITY_RULES, BilinearValidity, ReaderConfig

_PREFIX = "plugins/datacube_viewer"

# ------------------------------------------------------------------ resampling
BILINEAR_VALIDITY_KEY = f"{_PREFIX}/bilinear_validity"
DEFAULT_BILINEAR_VALIDITY: BilinearValidity = "any"


def bilinear_validity() -> BilinearValidity:
    """When a bilinear pixel next to nodata counts as data. GDAL's rule by default."""
    value = str(QgsSettings().value(BILINEAR_VALIDITY_KEY, DEFAULT_BILINEAR_VALIDITY))
    return value if value in BILINEAR_VALIDITY_RULES else DEFAULT_BILINEAR_VALIDITY  # type: ignore[return-value]


def set_bilinear_validity(rule: BilinearValidity) -> None:
    QgsSettings().setValue(BILINEAR_VALIDITY_KEY, rule)


def reader_config() -> ReaderConfig:
    """The read-path tunables for a new layer, from the settings."""
    return ReaderConfig(bilinear_validity=bilinear_validity())


# ------------------------------------------------------------ layer tree
#: How new layers are shown in the Layers panel; see :mod:`datacube_viewer.layer_tree`.
LAYER_EXPANSION_KEY = f"{_PREFIX}/layer_expansion"


def layer_expansion() -> str:
    from .layer_tree import DEFAULT_EXPANSION, EXPANSION_MODES

    return _choice(LAYER_EXPANSION_KEY, EXPANSION_MODES, DEFAULT_EXPANSION)


def set_layer_expansion(mode: str) -> None:
    QgsSettings().setValue(LAYER_EXPANSION_KEY, mode)


# ----------------------------------------------------------------- load dialog
#: How the load dialog's table shows which pyramid levels have a variable: "columns"
#: (one column per level) or "strip" (one column with a dot per level).
BAND_LEVELS_VIEW_KEY = f"{_PREFIX}/load_dialog/band_levels_view"
BAND_LEVELS_VIEWS = ("columns", "strip")


def band_levels_view() -> str:
    return _choice(BAND_LEVELS_VIEW_KEY, BAND_LEVELS_VIEWS, "columns")


def set_band_levels_view(view: str) -> None:
    QgsSettings().setValue(BAND_LEVELS_VIEW_KEY, view)


# ----------------------------------------------------------------- plot series
#: Which layers the map's right-click *Show Series* menu offers: "selected" (those
#: selected in the Layers panel), "visible" (those drawn on the map) or "all"
#: (every datacube layer in the project).
PLOT_SERIES_LAYERS_KEY = f"{_PREFIX}/plot_series/layers"
#: How the layers that remain are laid out: "joint" (all of them in one list) or
#: "per-variable" (a variable's name first, then the choices for it).
PLOT_SERIES_LEVELS_KEY = f"{_PREFIX}/plot_series/levels"

PLOT_SERIES_LAYERS = ("selected", "visible", "all")
PLOT_SERIES_LEVELS = ("joint", "per-variable")
DEFAULT_PLOT_SERIES_LAYERS = "visible"
DEFAULT_PLOT_SERIES_LEVELS = "joint"


def plot_series_layers() -> str:
    return _choice(PLOT_SERIES_LAYERS_KEY, PLOT_SERIES_LAYERS, DEFAULT_PLOT_SERIES_LAYERS)


def plot_series_levels() -> str:
    return _choice(PLOT_SERIES_LEVELS_KEY, PLOT_SERIES_LEVELS, DEFAULT_PLOT_SERIES_LEVELS)


def set_plot_series_menu(layers: str, levels: str) -> None:
    QgsSettings().setValue(PLOT_SERIES_LAYERS_KEY, layers)
    QgsSettings().setValue(PLOT_SERIES_LEVELS_KEY, levels)


#: Columns of the Timeseries panel's list that are switched off, comma separated.
#: Names, not positions, so a column added later does not shift what is hidden.
SERIES_HIDDEN_COLUMNS_KEY = f"{_PREFIX}/plot_series/hidden_columns"


#: Whether a new series follows the layer's slider ("follow") or stays on the slice
#: it was picked at ("pin").
SERIES_SLICE_KEY = f"{_PREFIX}/plot_series/slice"
SERIES_SLICES = ("follow", "pin")


def series_slice() -> str:
    return _choice(SERIES_SLICE_KEY, SERIES_SLICES, "follow")


def set_series_slice(mode: str) -> None:
    QgsSettings().setValue(SERIES_SLICE_KEY, mode)


#: Key of the colour palette of the Timeseries plot. Whether it exists is the plot's
#: business: an unknown one falls back to the default there.
SERIES_PALETTE_KEY = f"{_PREFIX}/plot_series/palette"


def series_palette() -> str:
    return str(QgsSettings().value(SERIES_PALETTE_KEY, "default") or "default")


def set_series_palette(key: str) -> None:
    QgsSettings().setValue(SERIES_PALETTE_KEY, key)


def hidden_series_columns() -> frozenset[str]:
    value = QgsSettings().value(SERIES_HIDDEN_COLUMNS_KEY, "")
    return frozenset(name for name in str(value or "").split(",") if name)


def set_hidden_series_columns(names) -> None:
    QgsSettings().setValue(SERIES_HIDDEN_COLUMNS_KEY, ",".join(sorted(names)))


# ---------------------------------------------------------------- colour range
#: How the colour range is derived: "minmax", "cumulative_cut" or "stddev".
STRETCH_LIMITS_KEY = f"{_PREFIX}/stretch/limits"
#: Cumulative cut bounds, as fractions (QGIS stores them the same way).
STRETCH_CUT_LOWER_KEY = f"{_PREFIX}/stretch/cut_lower"
STRETCH_CUT_UPPER_KEY = f"{_PREFIX}/stretch/cut_upper"
STRETCH_STD_DEV_FACTOR_KEY = f"{_PREFIX}/stretch/std_dev_factor"
#: "exact" or "estimated".
STRETCH_ACCURACY_KEY = f"{_PREFIX}/stretch/accuracy"
#: Most source pixels an exact range reads by default, in millions. Past it the
#: range is sampled, unless a full scan was asked for.
EXACT_BUDGET_KEY = f"{_PREFIX}/stretch/exact_budget_mpix"

STRETCH_LIMITS = ("minmax", "cumulative_cut", "stddev")
STRETCH_ACCURACIES = ("exact", "estimated")
DEFAULT_STRETCH_LIMITS = "minmax"
DEFAULT_CUT_LOWER = 0.02
DEFAULT_CUT_UPPER = 0.98
DEFAULT_STD_DEV_FACTOR = 2.0
DEFAULT_STRETCH_ACCURACY = "exact"
#: 100 million pixels: about ten seconds from a local NetCDF file, and roughly a
#: hundred slices of a global quarter-degree grid.
DEFAULT_EXACT_BUDGET_MPIX = 100


def _choice(key: str, allowed: tuple[str, ...], default: str) -> str:
    value = str(QgsSettings().value(key, default))
    return value if value in allowed else default


def _number(key: str, default: float) -> float:
    try:
        return float(QgsSettings().value(key, default))
    except (TypeError, ValueError):
        return default


def stretch_limits() -> str:
    return _choice(STRETCH_LIMITS_KEY, STRETCH_LIMITS, DEFAULT_STRETCH_LIMITS)


def stretch_accuracy() -> str:
    return _choice(STRETCH_ACCURACY_KEY, STRETCH_ACCURACIES, DEFAULT_STRETCH_ACCURACY)


def cumulative_cut() -> tuple[float, float]:
    lower = _number(STRETCH_CUT_LOWER_KEY, DEFAULT_CUT_LOWER)
    upper = _number(STRETCH_CUT_UPPER_KEY, DEFAULT_CUT_UPPER)
    if not 0.0 <= lower < upper <= 1.0:
        return DEFAULT_CUT_LOWER, DEFAULT_CUT_UPPER
    return lower, upper


def std_dev_factor() -> float:
    factor = _number(STRETCH_STD_DEV_FACTOR_KEY, DEFAULT_STD_DEV_FACTOR)
    return factor if factor > 0 else DEFAULT_STD_DEV_FACTOR


def exact_budget_pixels() -> int:
    mpix = _number(EXACT_BUDGET_KEY, DEFAULT_EXACT_BUDGET_MPIX)
    return int(max(mpix, 1.0) * 1_000_000)


def set_stretch_defaults(
    limits: str,
    accuracy: str,
    cut: tuple[float, float],
    factor: float,
    budget_mpix: float,
) -> None:
    settings = QgsSettings()
    settings.setValue(STRETCH_LIMITS_KEY, limits)
    settings.setValue(STRETCH_ACCURACY_KEY, accuracy)
    settings.setValue(STRETCH_CUT_LOWER_KEY, float(cut[0]))
    settings.setValue(STRETCH_CUT_UPPER_KEY, float(cut[1]))
    settings.setValue(STRETCH_STD_DEV_FACTOR_KEY, float(factor))
    settings.setValue(EXACT_BUDGET_KEY, float(budget_mpix))
