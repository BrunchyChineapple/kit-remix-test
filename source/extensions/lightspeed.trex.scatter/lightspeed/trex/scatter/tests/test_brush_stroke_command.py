"""Tests for the stroke-as-a-command contract.

The pre-existing undo tests assert that exactly one ``omni.kit.undo`` group is opened and
closed per stroke. That was true before and is still true, but on its own it never proved
anything undoable happened: the group contained no executed ``omni.kit.commands.Command``, so
Ctrl+Z did nothing. These tests cover the three guarantees that replaced it and that the group
count cannot see.

  1. A stroke executes exactly one command, not one per drag sample.
  2. Placements are authored against the mesh they were sampled on, so a stroke that crosses
     two captured meshes does not anchor everything to whichever target happened to be last.
  3. A failed author keeps the stroke pending instead of silently discarding it.

Real Ctrl+Z and redo still need a Kit runtime and belong in the e2e suite; ``omni.kit.commands``
is not importable here, so this module drives the same code path through an injected fake
command system.
"""

from __future__ import annotations

from typing import List, Optional

import pytest

from lightspeed.trex.scatter import brush as brush_module
from lightspeed.trex.scatter.brush import ScatterBrush
from lightspeed.trex.scatter.models import AssetRef, BrushSettings, Placement, SurfaceHit
from lightspeed.trex.scatter.writer import ScatterLayerError

_UNIT_NORMAL = (0.0, 0.0, 1.0)
_IDENTITY_ORIENT = (1.0, 0.0, 0.0, 0.0)

# spacing 0 so every sample is accepted, and a high cap so nothing is truncated: the stroke's
# authored set is then exactly what the sampler produced.
_SETTINGS = BrushSettings(
    radius=1.0,
    density=1.0,
    spacing=0.0,
    position_jitter=0.0,
    yaw_range=(0.0, 0.0),
    scale_range=(1.0, 1.0),
    max_instances_per_stroke=10_000,
)
_SCREEN = (0.5, 0.5)


def _placement(tag: float) -> Placement:
    return Placement(
        asset=AssetRef(prim_path=f"/Assets/A{int(tag)}", layer_id="scatter"),
        translate=(tag, 0.0, 0.0),
        orient=_IDENTITY_ORIENT,
        scale=1.0,
    )


class _Hit:
    def __init__(self, x: float = 0.0) -> None:
        self.point = (x, 0.0, 0.0)
        self.normal = _UNIT_NORMAL


class _Raycaster:
    def raycast(self, _screen_pos):
        return SurfaceHit(
            point=(0.0, 0.0, 0.0), normal=_UNIT_NORMAL, prim_path="/RootNode/instances/inst_0"
        )


class _Palette:
    def is_empty(self) -> bool:
        return False


class _Sampler:
    """Returns one fresh placement per sample."""

    def __init__(self) -> None:
        self._n = 0

    def sample(self, _hit, _settings, _palette) -> List[Placement]:
        self._n += 1
        return [_placement(self._n)]


class _Writer:
    """Records authoring calls and the target in force for each one."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: List[tuple] = []          # (target, [placements])
        self.groups = 0
        self._target_mesh: Optional[str] = None
        self._target_inv = None
        self._fail = fail

    # target management, as the real writer exposes it
    def set_target_mesh(self, mesh_path, inverse_xform=None) -> None:
        self._target_mesh = mesh_path or None
        self._target_inv = inverse_xform

    def ensure_scatter_layer(self):
        return object()

    def author_placements(self, placements, rebuild_pi: bool = True):
        if self._fail:
            raise ScatterLayerError("scatter layer is read-only")
        self.calls.append((self._target_mesh, list(placements)))
        return []

    def open_undo_group(self, label: str) -> None:
        self.groups += 1

    def close_undo_group(self) -> None:
        pass


class _FakeCommands:
    """Stands in for ``omni.kit.commands``, recording executions."""

    def __init__(self) -> None:
        self.executions: List[tuple] = []

    def execute(self, name, **kwargs):
        self.executions.append((name, kwargs))
        # Perform the authoring the real command would, so writer assertions still hold.
        writer = kwargs["writer"]
        previous = writer._target_mesh
        try:
            for target, inverse, placements in kwargs["segments"]:
                writer.set_target_mesh(target, inverse)
                writer.author_placements(placements)
        finally:
            writer.set_target_mesh(previous, None)


@pytest.fixture
def commands(monkeypatch):
    fake = _FakeCommands()
    monkeypatch.setattr(brush_module, "_kit_commands", fake)
    monkeypatch.setattr(brush_module, "HAS_KIT_COMMANDS", True)
    return fake


def _brush(writer):
    b = ScatterBrush(
        raycaster=_Raycaster(), sampler=_Sampler(), palette=_Palette(), writer=writer
    )
    b.set_settings(_SETTINGS)
    return b


def test_stroke_executes_exactly_one_command(commands):
    """Five drag samples must still be one command, not five."""
    writer = _Writer()
    b = _brush(writer)
    writer.set_target_mesh("/RootNode/meshes/mesh_AAA")

    b.begin_stroke(_SCREEN)
    for _ in range(5):
        b.continue_stroke(_SCREEN)
    b.end_stroke()

    assert len(commands.executions) == 1
    name, kwargs = commands.executions[0]
    assert name == "ScatterStrokeCommand"
    # All five samples travel in that one command.
    total = sum(len(p) for _t, _i, p in kwargs["segments"])
    assert total == 5


def test_mid_stroke_flush_authors_nothing(commands):
    """The 0.12 s overlay flush must no longer author; the stroke commits on release."""
    writer = _Writer()
    b = _brush(writer)
    b.begin_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)

    b.flush_pending()
    assert commands.executions == []
    assert writer.calls == []

    b.end_stroke()
    assert len(commands.executions) == 1


def test_placements_are_authored_against_the_mesh_they_were_sampled_on(commands):
    """A stroke crossing two meshes must not anchor everything to the last target.

    Placements are stored in the target's object space, so mis-attributing them silently
    puts paint in the wrong place rather than failing.
    """
    writer = _Writer()
    b = _brush(writer)

    writer.set_target_mesh("/RootNode/meshes/mesh_AAA")
    b.begin_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)

    # Cursor crosses onto another captured mesh mid-stroke, as the extension does.
    writer.set_target_mesh("/RootNode/meshes/mesh_BBB")
    b.continue_stroke(_SCREEN)
    b.end_stroke()

    _name, kwargs = commands.executions[0]
    segments = kwargs["segments"]
    assert [seg[0] for seg in segments] == [
        "/RootNode/meshes/mesh_AAA",
        "/RootNode/meshes/mesh_BBB",
    ]
    assert [len(seg[2]) for seg in segments] == [2, 1]

    # And the writer saw each batch while pointed at the right target.
    assert [target for target, _p in writer.calls] == [
        "/RootNode/meshes/mesh_AAA",
        "/RootNode/meshes/mesh_BBB",
    ]


def test_failed_author_keeps_the_stroke_pending(commands, monkeypatch):
    """A read-only layer must not silently discard the stroke.

    The previous implementation cleared pending placements before calling the writer, so an
    authoring failure lost them with no way to retry.
    """
    writer = _Writer(fail=True)
    b = _brush(writer)
    writer.set_target_mesh("/RootNode/meshes/mesh_AAA")

    b.begin_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)
    b.end_stroke()

    assert b.last_error is not None
    pending = getattr(b, "_pending_segments")
    assert sum(len(seg[2]) for seg in pending) == 2, "placements must survive a failed author"


def test_stroke_without_kit_still_authors():
    """Headless use has no command system; the stroke must author rather than vanish."""
    writer = _Writer()
    b = _brush(writer)
    writer.set_target_mesh("/RootNode/meshes/mesh_AAA")

    # HAS_KIT_COMMANDS is False in this environment, so the direct path is exercised.
    assert brush_module.HAS_KIT_COMMANDS is False

    b.begin_stroke(_SCREEN)
    b.continue_stroke(_SCREEN)
    b.end_stroke()

    assert [target for target, _p in writer.calls] == ["/RootNode/meshes/mesh_AAA"]
