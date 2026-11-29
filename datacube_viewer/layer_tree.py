"""How the Layers panel shows the layers the plugin adds: expanded or collapsed.

An expanded raster layer shows its legend, for these layers the colour bar. With
one layer that is what you want to see; with twenty variables of a dataset it
pushes the rest of the panel out of view. The layer provider has no say in this: the
state belongs to the layer's node in the layer tree, which the plugin sets after it
has put a batch of layers there. Layers loaded from a project keep the state the
project saved.
"""

from __future__ import annotations

from collections.abc import Sequence

#: ``auto``: a single layer expanded, several collapsed. ``first`` and ``last``: only
#: the topmost or the bottommost of the batch expanded. ``collapse-all``,
#: ``expand-all``: as they say.
EXPANSION_MODES = ("auto", "first", "last", "collapse-all", "expand-all")
DEFAULT_EXPANSION = "auto"

EXPANSION_LABELS = {
    "auto": "Expanded if it is the only one, else collapsed",
    "first": "Only the first (top) of several expanded",
    "last": "Only the last (bottom) of several expanded",
    "collapse-all": "Always collapsed",
    "expand-all": "Always expanded",
}


def expansion_flags(count: int, mode: str) -> list[bool]:
    """Whether each of ``count`` layers, top to bottom, is expanded, under ``mode``.

    An unknown mode is read as ``auto``.
    """
    if mode == "expand-all":
        return [True] * count
    if mode == "collapse-all":
        return [False] * count
    if mode == "first":
        return [i == 0 for i in range(count)]
    if mode == "last":
        return [i == count - 1 for i in range(count)]
    return [count == 1] * count


def apply_expansion(layers: Sequence, mode: str | None = None) -> None:
    """Expand or collapse the tree nodes of ``layers``, a batch added together.

    "First" and "last" are as the panel shows them, top to bottom, which is not
    always the order the layers were made in: added one by one to the root, each
    goes on top of the last. Layers not in the layer tree are left alone.
    """
    from qgis.core import QgsProject

    from .settings import layer_expansion

    root = QgsProject.instance().layerTreeRoot()
    nodes = [node for node in (root.findLayer(layer.id()) for layer in layers) if node is not None]

    def position(node) -> int:
        parent = node.parent()
        return parent.children().index(node) if parent is not None else 0

    nodes.sort(key=position)
    for node, expanded in zip(nodes, expansion_flags(len(nodes), mode or layer_expansion())):
        node.setExpanded(expanded)
