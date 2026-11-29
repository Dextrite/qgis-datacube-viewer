"""Whether the layers the plugin adds start expanded or collapsed in the Layers panel."""

from __future__ import annotations

import pytest

from datacube_viewer.layer_tree import EXPANSION_MODES, apply_expansion, expansion_flags


@pytest.mark.parametrize(
    ("count", "mode", "expected"),
    [
        (1, "auto", [True]),
        (3, "auto", [False, False, False]),
        (1, "collapse-all", [False]),
        (3, "collapse-all", [False, False, False]),
        (1, "expand-all", [True]),
        (3, "expand-all", [True, True, True]),
        (1, "first", [True]),
        (3, "first", [True, False, False]),
        (3, "last", [False, False, True]),
        (1, "last", [True]),
        (3, "unheard-of", [False, False, False]),  # read as auto
        (0, "auto", []),
    ],
)
def test_expansion_flags(count: int, mode: str, expected: list[bool]) -> None:
    assert expansion_flags(count, mode) == expected


def test_every_mode_is_handled() -> None:
    for mode in EXPANSION_MODES:
        assert len(expansion_flags(4, mode)) == 4


@pytest.fixture
def qgis(request):
    """QGIS for the tests that need it; they skip where it is not installed."""
    pytest.importorskip("qgis.core")
    return request.getfixturevalue("qgis_app")


@pytest.fixture
def tree(qgis):
    from qgis.core import QgsProject, QgsVectorLayer

    project = QgsProject.instance()
    layers = [QgsVectorLayer("Point", name, "memory") for name in "abc"]
    group = project.layerTreeRoot().addGroup("batch")
    for layer in layers:
        project.addMapLayer(layer, False)
        group.addLayer(layer)
    yield project, layers, group
    project.clear()


def _state(project, layers) -> list[bool]:
    root = project.layerTreeRoot()
    return [root.findLayer(layer.id()).isExpanded() for layer in layers]


@pytest.mark.gui
def test_the_batch_is_expanded_by_the_mode(tree) -> None:
    project, layers, _group = tree
    apply_expansion(layers, "first")
    assert _state(project, layers) == [True, False, False]
    apply_expansion(layers, "last")
    assert _state(project, layers) == [False, False, True]
    apply_expansion(layers, "expand-all")
    assert _state(project, layers) == [True, True, True]
    apply_expansion(layers, "auto")  # three layers
    assert _state(project, layers) == [False, False, False]
    apply_expansion(layers[:1], "auto")  # one layer
    assert _state(project, layers) == [True, False, False]


@pytest.mark.gui
def test_first_and_last_follow_the_panel_not_the_order_made(qgis) -> None:
    from qgis.core import QgsProject, QgsVectorLayer

    project = QgsProject.instance()
    layers = [QgsVectorLayer("Point", name, "memory") for name in "abc"]
    try:
        for layer in layers:
            project.addMapLayer(layer)  # each one goes on top of the last
        root = project.layerTreeRoot()
        assert root.findLayer(layers[2].id()) is root.children()[0]
        apply_expansion(layers, "first")
        assert _state(project, layers) == [False, False, True]
        apply_expansion(layers, "last")
        assert _state(project, layers) == [True, False, False]
    finally:
        project.clear()


@pytest.mark.gui
def test_the_setting_is_read_and_unknown_values_fall_back(qgis) -> None:
    from qgis.core import QgsSettings

    from datacube_viewer import settings

    QgsSettings().remove(settings.LAYER_EXPANSION_KEY)
    try:
        assert settings.layer_expansion() == "auto"
        settings.set_layer_expansion("last")
        assert settings.layer_expansion() == "last"
        settings.set_layer_expansion("nonsense")
        assert settings.layer_expansion() == "auto"
    finally:
        QgsSettings().remove(settings.LAYER_EXPANSION_KEY)
