"""Undoable commands for the scatter brush.

Why this module exists
----------------------
Before this, a stroke opened an ``omni.kit.undo`` group and then performed direct ``Sdf``
edits. A group that contains no executed ``omni.kit.commands.Command`` produces nothing
undoable, so Ctrl+Z did nothing at all. The existing tests asserted the group was opened and
closed, which is why the gap was not visible from the suite.

Undo strategy: snapshot and restore, not inverse edits
------------------------------------------------------
Authoring a stroke touches several things per target mesh -- the ``xform`` variant clumps, the
regenerated ``pi`` variant PointInstancer arrays, and the ``PaintTool`` variant scaffold -- and
the PI arrays are rebuilt wholesale rather than appended. Writing a hand-rolled inverse for all
of that would have to stay in step with every future change to the writer.

Instead, each command snapshots the whole ``{target}/PaintTool`` subtree of the scatter layer
before it authors, and restores that snapshot on undo. One mechanism covers every
representation exactly, including the case where ``PaintTool`` did not exist yet (undo then
removes it entirely). The snapshot is proportional to the paint already on the touched meshes,
not to the whole scene.

Multi-target strokes
--------------------
A stroke can cross more than one captured mesh: the extension re-points the writer's target as
the cursor moves. Placements are authored in the target's object space, so a placement must be
authored against the mesh it was sampled on. Batches therefore arrive as ordered segments of
``(target, inverse, placements)`` rather than one flat list; authoring a whole stroke against
whatever target happened to be current last would anchor everything to the wrong mesh.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Iterable, List, Optional, Sequence, Tuple

import omni.kit.commands
from pxr import Sdf

if TYPE_CHECKING:
    from .models import Placement
    from .writer import ScatterLayerWriter

_LOGGER = logging.getLogger(__name__)

# One segment of a stroke: the target mesh it was sampled against, the inverse transform used
# to convert world hits into that mesh's object space, and the placements themselves.
StrokeSegment = Tuple[Optional[str], object, List["Placement"]]

PAINT_TOOL_CHILD = "PaintTool"


def _paint_tool_path(target: str) -> Sdf.Path:
    return Sdf.Path(f"{target}/{PAINT_TOOL_CHILD}")


class _SubtreeSnapshot:
    """A copy of one ``PaintTool`` subtree, or a record that it was absent.

    Held in an anonymous layer rather than as Python data so restoring is a single
    ``Sdf.CopySpec`` and cannot drift from whatever the writer authored.
    """

    def __init__(self, layer: Sdf.Layer, path: Sdf.Path) -> None:
        self._path = path
        self._existed = layer.GetPrimAtPath(path) is not None
        self._holder: Optional[Sdf.Layer] = None
        if self._existed:
            self._holder = Sdf.Layer.CreateAnonymous(f"scatter-undo{str(path).replace('/', '_')}")
            # Parents must exist in the holder before the subtree can be copied into it.
            for prefix in path.GetPrefixes():
                Sdf.CreatePrimInLayer(self._holder, prefix)
            Sdf.CopySpec(layer, path, self._holder, path)

    @property
    def path(self) -> Sdf.Path:
        return self._path

    @property
    def existed(self) -> bool:
        return self._existed

    def restore(self, layer: Sdf.Layer) -> None:
        """Put the subtree back exactly as it was, or remove it if it never existed."""
        parent = layer.GetPrimAtPath(self._path.GetParentPath())
        if not self._existed:
            if parent is not None and PAINT_TOOL_CHILD in parent.nameChildren:
                del parent.nameChildren[PAINT_TOOL_CHILD]
            return
        if parent is None:
            for prefix in self._path.GetPrefixes():
                Sdf.CreatePrimInLayer(layer, prefix)
            parent = layer.GetPrimAtPath(self._path.GetParentPath())
        # Remove the current state first: CopySpec merges rather than replaces, so without
        # this a placement deleted by the stroke would survive the restore.
        if parent is not None and PAINT_TOOL_CHILD in parent.nameChildren:
            del parent.nameChildren[PAINT_TOOL_CHILD]
        Sdf.CopySpec(self._holder, self._path, layer, self._path)


class _ScatterSubtreeCommand(omni.kit.commands.Command):
    """Shared snapshot/restore machinery for the scatter commands.

    Subclasses implement :meth:`_author`. The base class takes the snapshots first, so a
    failure part-way through authoring can still be rolled back to the pre-command state
    instead of leaving the two representations disagreeing.
    """

    def __init__(self, writer: "ScatterLayerWriter", targets: Iterable[Optional[str]]) -> None:
        self._writer = writer
        # Deduplicated, order preserved, unanchored (None) targets dropped: those author into
        # the fallback scope which has no PaintTool subtree to snapshot.
        seen = set()
        self._targets: List[str] = []
        for target in targets:
            if target and target not in seen:
                seen.add(target)
                self._targets.append(target)
        self._snapshots: List[_SubtreeSnapshot] = []
        self._layer: Optional[Sdf.Layer] = None
        self._did_author = False

    # -- omni.kit.commands.Command ---------------------------------------

    def do(self) -> None:
        self._layer = self._writer.ensure_scatter_layer()
        self._snapshots = [
            _SubtreeSnapshot(self._layer, _paint_tool_path(target)) for target in self._targets
        ]
        try:
            self._author()
        except Exception:
            # Roll forward-failures back so undo is never asked to reconcile a half-written
            # stroke. Re-raised so the caller surfaces it rather than reporting success.
            self._restore()
            raise
        self._did_author = True

    def undo(self) -> None:
        if not self._did_author:
            return
        self._restore()
        self._did_author = False

    # -- subclass hook ---------------------------------------------------

    def _author(self) -> None:
        raise NotImplementedError

    # -- internals -------------------------------------------------------

    def _restore(self) -> None:
        if self._layer is None:
            return
        with Sdf.ChangeBlock():
            for snapshot in self._snapshots:
                snapshot.restore(self._layer)


class ScatterStrokeCommand(_ScatterSubtreeCommand):
    """Author one complete paint stroke as a single undoable operation.

    ``segments`` is ordered ``(target, inverse, placements)``. Each segment is authored with
    the writer pointed at its own target, because placements are stored in the target's object
    space. The writer's target is restored afterwards so the command does not disturb the
    interactive state the overlay depends on.
    """

    def __init__(self, writer: "ScatterLayerWriter", segments: Sequence[StrokeSegment]) -> None:
        super().__init__(writer, (target for target, _inv, _p in segments))
        self._segments = list(segments)

    def _author(self) -> None:
        previous = (getattr(self._writer, "_target_mesh", None), getattr(self._writer, "_target_inv", None))
        set_target = getattr(self._writer, "set_target_mesh", None)
        try:
            for target, inverse, placements in self._segments:
                if not placements:
                    continue
                if callable(set_target):
                    set_target(target, inverse)
                self._writer.author_placements(placements)
        finally:
            if callable(set_target):
                set_target(previous[0], previous[1])

    @property
    def placement_count(self) -> int:
        return sum(len(placements) for _t, _i, placements in self._segments)


class EraseScatterCommand(_ScatterSubtreeCommand):
    """Erase authored instances as a single undoable operation.

    ``erase`` is a callable performing the removal; it is supplied by the caller so this
    command does not need to know how instances are selected. ``targets`` are the meshes whose
    ``PaintTool`` subtrees the erase may modify, and they are what undo restores.
    """

    def __init__(self, writer: "ScatterLayerWriter", targets: Iterable[Optional[str]], erase) -> None:
        super().__init__(writer, targets)
        self._erase = erase

    def _author(self) -> None:
        self._erase()


def register() -> None:
    """Register the scatter commands with Kit.

    Called from extension startup. Registration is per-module to match the convention used by
    the toolkit's own command extensions.
    """
    import sys

    omni.kit.commands.register_all_commands_in_module(sys.modules[__name__])


def unregister() -> None:
    """Remove the scatter commands, so a disable/enable cycle does not double-register."""
    for name in ("ScatterStrokeCommand", "EraseScatterCommand"):
        try:
            omni.kit.commands.unregister_command(name)
        except Exception:  # noqa: BLE001 - unregister is best-effort during teardown
            _LOGGER.debug("scatter: could not unregister %s", name, exc_info=True)
