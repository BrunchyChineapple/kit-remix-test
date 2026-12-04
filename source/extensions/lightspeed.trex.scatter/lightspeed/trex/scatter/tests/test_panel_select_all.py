"""Unit tests for the palette Select-all / Deselect-all actions (task 3).

UI-free: a tiny fake palette stands in for ``AssetPalette`` (which needs a live
USD stage). Asserts that ``select_all_assets`` / ``deselect_all_assets`` flip
every entry's enabled flag, notify the palette-changed listener, and report the
count -- and that they are safe no-ops with no palette attached.
"""

from __future__ import annotations

from lightspeed.trex.scatter.panel import BrushPanel


class _FakeRef:
    def __init__(self, prim_path: str) -> None:
        self.prim_path = prim_path
        self.weight = 1.0
        self.scale_min = None
        self.scale_max = None


class _FakePalette:
    """Minimal palette: tracks an enabled set over a fixed list of assets."""

    def __init__(self, paths):
        self._refs = [_FakeRef(p) for p in paths]
        self._enabled = set(paths)  # all enabled by default

    def list_assets(self):
        return list(self._refs)

    def enable_asset(self, prim_path, on=True):
        if on:
            self._enabled.add(prim_path)
        else:
            self._enabled.discard(prim_path)

    def is_enabled(self, prim_path):
        return prim_path in self._enabled


def _panel_with_palette(paths):
    panel = BrushPanel()
    palette = _FakePalette(paths)
    panel.set_palette(palette)
    changes = []
    panel.set_palette_changed_handler(lambda: changes.append(True))
    return panel, palette, changes


def test_deselect_all_disables_every_asset_and_notifies():
    panel, palette, changes = _panel_with_palette(["/A", "/B", "/C"])

    affected = panel.deselect_all_assets()

    assert affected == 3
    assert palette._enabled == set()
    assert changes  # the palette-changed listener fired (persist hook)


def test_select_all_enables_every_asset():
    panel, palette, _ = _panel_with_palette(["/A", "/B", "/C"])
    palette._enabled = set()  # start from all-off

    affected = panel.select_all_assets()

    assert affected == 3
    assert palette._enabled == {"/A", "/B", "/C"}


def test_select_deselect_are_noops_without_a_palette():
    panel = BrushPanel()  # no palette attached
    assert panel.deselect_all_assets() == 0
    assert panel.select_all_assets() == 0


def test_deselect_all_on_empty_palette_returns_zero():
    panel, _palette, _ = _panel_with_palette([])
    assert panel.deselect_all_assets() == 0
