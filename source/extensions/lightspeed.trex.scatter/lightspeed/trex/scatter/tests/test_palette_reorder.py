"""Unit tests for palette reordering + order persistence (task 4).

Covers:
    - ``AssetPalette.move_asset`` shifts an entry up/down, clamps at the ends,
      and reports whether the order changed (the stage-less palette skips path
      validation, so a fake stage is not required).
    - ``BrushPanel.move_palette_asset`` delegates and fires the persist hook.
    - The palette order survives a prefs round-trip even when the storage drops
      dict key order (simulated by re-sorting the exported dict), because each
      entry carries an explicit ``order`` index restored by
      ``ordered_asset_items``.
"""

from __future__ import annotations

from lightspeed.trex.scatter.palette import AssetPalette
from lightspeed.trex.scatter.panel import BrushPanel, ordered_asset_items


def _paths(palette):
    return [a.prim_path for a in palette.list_assets()]


# ---------------------------------------------------------------------------
# AssetPalette.move_asset
# ---------------------------------------------------------------------------
def test_move_asset_up_and_down():
    pal = AssetPalette()  # no stage -> validation skipped
    for p in ("/A", "/B", "/C", "/D"):
        pal.add_asset(p)
    assert _paths(pal) == ["/A", "/B", "/C", "/D"]

    assert pal.move_asset("/C", -1) is True
    assert _paths(pal) == ["/A", "/C", "/B", "/D"]

    assert pal.move_asset("/A", 2) is True
    assert _paths(pal) == ["/C", "/B", "/A", "/D"]


def test_move_asset_clamps_at_bounds_and_reports_no_change():
    pal = AssetPalette()
    for p in ("/A", "/B", "/C"):
        pal.add_asset(p)

    # Already at the top: moving up is a no-op.
    assert pal.move_asset("/A", -1) is False
    assert _paths(pal) == ["/A", "/B", "/C"]
    # Past the bottom clamps to the last slot (a real move from the middle).
    assert pal.move_asset("/B", 99) is True
    assert _paths(pal) == ["/A", "/C", "/B"]
    # Bottom entry moving down: no change.
    assert pal.move_asset("/B", 1) is False


def test_move_asset_unknown_or_zero_delta_is_false():
    pal = AssetPalette()
    pal.add_asset("/A")
    assert pal.move_asset("/missing", -1) is False
    assert pal.move_asset("/A", 0) is False


def test_move_asset_preserves_enabled_and_weight():
    pal = AssetPalette()
    pal.add_asset("/A", 2.0)
    pal.add_asset("/B", 3.0)
    pal.enable_asset("/A", False)

    pal.move_asset("/A", 1)

    assert _paths(pal) == ["/B", "/A"]
    # Weight + enabled state ride along with the moved entry.
    moved = {a.prim_path: a.weight for a in pal.list_assets()}
    assert moved["/A"] == 2.0
    assert moved["/B"] == 3.0
    assert pal.is_enabled("/A") is False
    assert pal.is_enabled("/B") is True


# ---------------------------------------------------------------------------
# BrushPanel.move_palette_asset
# ---------------------------------------------------------------------------
def test_panel_move_delegates_and_persists():
    pal = AssetPalette()
    for p in ("/A", "/B", "/C"):
        pal.add_asset(p)
    panel = BrushPanel()
    panel.set_palette(pal)
    changes = []
    panel.set_palette_changed_handler(lambda: changes.append(True))

    assert panel.move_palette_asset("/C", -1) is True
    assert _paths(pal) == ["/A", "/C", "/B"]
    assert changes  # persisted

    # A no-op move neither changes order nor fires the persist hook again.
    changes.clear()
    assert panel.move_palette_asset("/A", -1) is False
    assert changes == []


def test_panel_move_without_palette_is_false():
    panel = BrushPanel()
    assert panel.move_palette_asset("/A", -1) is False


# ---------------------------------------------------------------------------
# Order persistence round-trip
# ---------------------------------------------------------------------------
def test_export_prefs_tags_each_asset_with_order():
    pal = AssetPalette()
    for p in ("/Z", "/Y", "/X"):  # palette order Z, Y, X
        pal.add_asset(p)
    panel = BrushPanel()
    panel.set_palette(pal)

    assets = panel.export_prefs()["assets"]
    assert assets["/Z"]["order"] == 0
    assert assets["/Y"]["order"] == 1
    assert assets["/X"]["order"] == 2


def test_ordered_asset_items_restores_order_after_key_sort():
    pal = AssetPalette()
    for p in ("/Z", "/Y", "/X"):
        pal.add_asset(p)
    panel = BrushPanel()
    panel.set_palette(pal)
    assets = panel.export_prefs()["assets"]

    # Simulate USD customLayerData dropping insertion order (sorts keys).
    scrambled = {k: assets[k] for k in sorted(assets.keys())}
    assert list(scrambled.keys()) == ["/X", "/Y", "/Z"]  # alphabetical, wrong

    # ordered_asset_items recovers the true palette order via the order index.
    restored = [path for path, _meta in ordered_asset_items(scrambled)]
    assert restored == ["/Z", "/Y", "/X"]


def test_ordered_asset_items_handles_missing_order_and_non_dict():
    meta = {
        "/withorder": {"order": 0},
        "/noorder": {"weight": 1.0},
        "/bogus": "not-a-dict",
    }
    out = [p for p, _m in ordered_asset_items(meta)]
    # The entry with an explicit order comes first; the rest keep stable order.
    assert out[0] == "/withorder"
    assert set(out) == {"/withorder", "/noorder", "/bogus"}
