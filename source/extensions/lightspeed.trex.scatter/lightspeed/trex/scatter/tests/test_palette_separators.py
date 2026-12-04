"""Unit tests for named palette separators + their persistence (task 5).

Covers:
    - ``AssetPalette`` separator add/rename/remove and that separators interleave
      in the display order (``list_items``) but never appear in ``list_assets``,
      ``pick``, or ``allocate`` (a separator can never be painted).
    - ``move_item`` reorders assets and separators together.
    - ``BrushPanel`` separator actions delegate to the palette.
    - ``export_prefs`` emits a ``separators`` block with combined order indices,
      and the full order (assets + separators) survives a prefs round-trip even
      when dict key order is dropped (``combined_order`` /
      ``_apply_palette_from_meta``).
"""

from __future__ import annotations

import random

from lightspeed.trex.scatter.palette import SEPARATOR_KEY_PREFIX, AssetPalette
from lightspeed.trex.scatter.panel import BrushPanel, combined_order


def _keys(palette):
    return [it.key for it in palette.list_items()]


# ---------------------------------------------------------------------------
# Palette model
# ---------------------------------------------------------------------------
def test_add_separator_interleaves_but_is_not_an_asset():
    pal = AssetPalette()
    pal.add_asset("/A")
    sep = pal.add_separator("Rocks")
    pal.add_asset("/B")

    assert sep.startswith(SEPARATOR_KEY_PREFIX)
    # Display order includes the separator between the two assets...
    assert _keys(pal) == ["/A", sep, "/B"]
    # ...but list_assets (used for painting) excludes it.
    assert [a.prim_path for a in pal.list_assets()] == ["/A", "/B"]
    assert pal.list_separators() == [(sep, "Rocks")]


def test_separator_never_picked_or_allocated():
    pal = AssetPalette()
    pal.add_separator("Header")
    pal.add_asset("/A")
    rng = random.Random(0)

    # pick only ever returns the real asset.
    for _ in range(20):
        picked = pal.pick(rng)
        assert picked is not None
        assert picked.prim_path == "/A"

    # allocate distributes only across assets (no separator slots).
    slots = pal.allocate(5, random.Random(1))
    assert len(slots) == 5
    assert all(s.prim_path == "/A" for s in slots)


def test_rename_and_remove_separator():
    pal = AssetPalette()
    sep = pal.add_separator("Old")
    pal.rename_separator(sep, "New")
    assert pal.list_separators() == [(sep, "New")]

    pal.remove_separator(sep)
    assert pal.list_separators() == []
    assert _keys(pal) == []


def test_move_item_reorders_assets_and_separators_together():
    pal = AssetPalette()
    pal.add_asset("/A")
    sep = pal.add_separator("Mid")
    pal.add_asset("/B")
    assert _keys(pal) == ["/A", sep, "/B"]

    # Move the separator to the very top.
    assert pal.move_item(sep, -1) is True
    assert _keys(pal) == [sep, "/A", "/B"]
    # Move asset /B up past /A.
    assert pal.move_item("/B", -1) is True
    assert _keys(pal) == [sep, "/B", "/A"]


# ---------------------------------------------------------------------------
# Panel delegation
# ---------------------------------------------------------------------------
def test_panel_add_rename_remove_separator():
    pal = AssetPalette()
    panel = BrushPanel()
    panel.set_palette(pal)
    changes = []
    panel.set_palette_changed_handler(lambda: changes.append(True))

    sep = panel.add_palette_separator("Grass")
    assert sep is not None
    assert pal.list_separators() == [(sep, "Grass")]
    assert changes  # persisted

    panel.rename_palette_separator(sep, "Bushes")
    assert pal.list_separators() == [(sep, "Bushes")]

    panel.remove_palette_separator(sep)
    assert pal.list_separators() == []


def test_panel_add_separator_without_palette_returns_none():
    panel = BrushPanel()
    assert panel.add_palette_separator("X") is None


# ---------------------------------------------------------------------------
# Persistence round-trip
# ---------------------------------------------------------------------------
def test_export_prefs_emits_separators_with_combined_order():
    pal = AssetPalette()
    pal.add_asset("/A")          # order 0
    sep = pal.add_separator("Rocks")  # order 1
    pal.add_asset("/B")          # order 2
    panel = BrushPanel()
    panel.set_palette(pal)

    prefs = panel.export_prefs()
    assert prefs["assets"]["/A"]["order"] == 0
    assert prefs["separators"][sep]["order"] == 1
    assert prefs["separators"][sep]["name"] == "Rocks"
    assert prefs["assets"]["/B"]["order"] == 2


def test_combined_order_recovers_interleaved_order_after_key_sort():
    pal = AssetPalette()
    pal.add_asset("/A")
    sep = pal.add_separator("Rocks")
    pal.add_asset("/B")
    panel = BrushPanel()
    panel.set_palette(pal)
    prefs = panel.export_prefs()

    # Simulate customLayerData dropping key order.
    assets = {k: prefs["assets"][k] for k in sorted(prefs["assets"])}
    seps = dict(prefs["separators"])

    order = combined_order(assets, seps)
    assert order == ["/A", sep, "/B"]


def test_apply_palette_from_meta_restores_assets_and_separators_in_order():
    # Build a source palette with an interleaved layout, export it.
    src = AssetPalette()
    src.add_asset("/A")
    sep = src.add_separator("Rocks")
    src.add_asset("/B")
    src_panel = BrushPanel()
    src_panel.set_palette(src)
    prefs = src_panel.export_prefs()

    # Restore into a fresh panel/palette via the preset-restore path.
    dst = AssetPalette()
    dst_panel = BrushPanel()
    dst_panel.set_palette(dst)
    dst_panel._apply_palette_from_meta(prefs["assets"], prefs["separators"])

    assert [it.key for it in dst.list_items()] == ["/A", sep, "/B"]
    assert dst.list_separators() == [(sep, "Rocks")]
    assert [a.prim_path for a in dst.list_assets()] == ["/A", "/B"]
