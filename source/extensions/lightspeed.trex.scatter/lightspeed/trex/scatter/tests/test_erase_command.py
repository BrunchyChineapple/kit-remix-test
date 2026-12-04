"""Tests for erase being a single undoable command.

Erase previously called ``remove_instances`` directly inside an ``omni.kit.undo`` group. A group
containing no executed command is not undoable, so an erase could not be taken back -- worse
than the same defect in painting, because the data is gone rather than merely unwanted.

Covered here:

  1. ``affected_targets`` derives the right captured meshes from clump paths. The writer uses it
     to decide which PointInstancers to regenerate and the command uses it to decide what to
     snapshot, so a disagreement would let an erase modify a subtree undo cannot restore.
  2. ``erase_end`` executes exactly one ``EraseScatterCommand`` carrying those targets.
  3. A failed erase keeps the collected selection instead of discarding it.
  4. Without Kit the erase still happens rather than silently doing nothing.

Real Ctrl+Z after an erase needs a Kit runtime and belongs in the e2e suite.
"""

from __future__ import annotations

import sys
import types
from typing import List, Optional

from lightspeed.trex.scatter.extension import ScatterBrushExtension
from lightspeed.trex.scatter.writer import ScatterLayerWriter

_MESH_A = "/RootNode/meshes/mesh_576C0863AE06AB4B"
_MESH_B = "/RootNode/meshes/mesh_4B88CE4FC6D5CC6E"


def _clump(mesh: str, asset: str, index: int) -> str:
    return f"{mesh}/PaintTool{{scatterImpl=xform}}{asset}/instances/inst_{index}"


# --------------------------------------------------------------------------- #
# affected_targets
# --------------------------------------------------------------------------- #


def test_affected_targets_extracts_each_captured_mesh_once():
    paths = [
        _clump(_MESH_A, "Grass", 0),
        _clump(_MESH_A, "Grass", 1),
        _clump(_MESH_B, "Bush", 0),
    ]
    assert ScatterLayerWriter.affected_targets(paths) == {_MESH_A, _MESH_B}


def test_affected_targets_ignores_paths_with_no_captured_mesh():
    """Fallback-scope clumps have no ``mesh_<hash>`` anchor and nothing to snapshot."""
    assert ScatterLayerWriter.affected_targets(["/RootNode/ScatterBrush/Grass/instances/inst_0"]) == set()
    assert ScatterLayerWriter.affected_targets([]) == set()
    assert ScatterLayerWriter.affected_targets(None) == set()


def test_affected_targets_is_case_insensitive_on_the_hash():
    lower = "/RootNode/meshes/mesh_aabbccdd/PaintTool{scatterImpl=xform}G/instances/inst_0"
    assert ScatterLayerWriter.affected_targets([lower]) == {"/RootNode/meshes/mesh_aabbccdd"}


# --------------------------------------------------------------------------- #
# erase_end routing
# --------------------------------------------------------------------------- #


class _Writer:
    def __init__(self, fail: bool = False) -> None:
        self.removed: List[str] = []
        self.closed = 0
        self._fail = fail

    def remove_instances(self, paths):
        if self._fail:
            raise RuntimeError("layer is read-only")
        self.removed.extend(paths)
        return len(paths)

    def close_undo_group(self) -> None:
        self.closed += 1

    affected_targets = staticmethod(ScatterLayerWriter.affected_targets)


class _FakeKitCommands(types.ModuleType):
    """Minimal stand-in for ``omni.kit.commands`` installed into ``sys.modules``."""

    def __init__(self) -> None:
        super().__init__("omni.kit.commands")
        self.executions: List[tuple] = []

    def execute(self, name, **kwargs):
        self.executions.append((name, kwargs))
        kwargs["erase"]()  # the real command calls the supplied callable


def _install_fake_kit(monkeypatch) -> _FakeKitCommands:
    fake = _FakeKitCommands()
    omni = types.ModuleType("omni")
    kit = types.ModuleType("omni.kit")
    omni.kit = kit  # type: ignore[attr-defined]
    kit.commands = fake  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "omni", omni)
    monkeypatch.setitem(sys.modules, "omni.kit", kit)
    monkeypatch.setitem(sys.modules, "omni.kit.commands", fake)
    return fake


def _ext_with(writer, pending) -> ScatterBrushExtension:
    ext = ScatterBrushExtension()
    ext._writer = writer
    ext._erase_pending = set(pending)
    return ext


def test_erase_executes_one_command_with_the_affected_targets(monkeypatch):
    fake = _install_fake_kit(monkeypatch)
    writer = _Writer()
    paths = [_clump(_MESH_A, "Grass", 0), _clump(_MESH_B, "Bush", 0)]
    ext = _ext_with(writer, paths)

    ext.erase_end()

    assert len(fake.executions) == 1
    name, kwargs = fake.executions[0]
    assert name == "EraseScatterCommand"
    assert kwargs["targets"] == {_MESH_A, _MESH_B}
    assert sorted(writer.removed) == sorted(paths)
    assert ext._erase_pending == set()
    assert writer.closed == 1


def test_erase_with_nothing_collected_executes_no_command(monkeypatch):
    fake = _install_fake_kit(monkeypatch)
    writer = _Writer()
    ext = _ext_with(writer, [])

    ext.erase_end()

    assert fake.executions == []
    assert writer.removed == []
    # The group still closes, so a no-op erase cannot leave one open.
    assert writer.closed == 1


def test_failed_erase_keeps_the_collected_selection(monkeypatch):
    _install_fake_kit(monkeypatch)
    writer = _Writer(fail=True)
    paths = [_clump(_MESH_A, "Grass", 0)]
    ext = _ext_with(writer, paths)

    ext.erase_end()

    assert ext._erase_pending == set(paths), "a failed erase must be retryable"
    assert writer.closed == 1


def test_erase_without_kit_still_removes(monkeypatch):
    """No command system available: erase directly rather than doing nothing."""
    for name in ("omni.kit.commands", "omni.kit", "omni"):
        monkeypatch.setitem(sys.modules, name, None)
    writer = _Writer()
    paths = [_clump(_MESH_A, "Grass", 0)]
    ext = _ext_with(writer, paths)

    ext.erase_end()

    assert writer.removed == paths
    assert ext._erase_pending == set()
