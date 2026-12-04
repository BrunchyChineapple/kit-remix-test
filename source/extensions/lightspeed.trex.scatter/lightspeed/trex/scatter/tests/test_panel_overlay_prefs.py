"""Unit tests for the overlay-control state + persistence added in task 2.

These exercise the UI-free logic that backs the new menu bar / preferences work:

    - The Paint / Continuous / Erase mode toggles and the continuous drag-spacing
      value are tracked on the panel, drive their injected overlay handlers, and
      round-trip through ``export_prefs`` / ``apply_overlay_prefs`` so they
      survive a restart.
    - Drag spacing is range-clamped (out-of-range values are ignored).
    - ``set_max_instances_per_stroke`` validates the per-stroke cap.
    - ``reset_to_defaults`` restores both settings and overlay state.

All without ``omni.ui`` (the panel's logic is UI-free).
"""

from __future__ import annotations

from lightspeed.trex.scatter.panel import (
    DEFAULT_DRAG_SPACING,
    DRAG_SPACING_MAX,
    DRAG_SPACING_MIN,
    BrushPanel,
)


def _panel_with_handler_log():
    """Return a panel plus a dict logging every overlay-handler invocation."""
    panel = BrushPanel()
    log = {"paint": [], "continuous": [], "erase": [], "spacing": []}
    panel.set_paint_toggle_handler(lambda v: log["paint"].append(v))
    panel.set_continuous_toggle_handler(lambda v: log["continuous"].append(v))
    panel.set_erase_toggle_handler(lambda v: log["erase"].append(v))
    panel.set_drag_spacing_handler(lambda v: log["spacing"].append(v))
    return panel, log


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
def test_overlay_defaults():
    panel = BrushPanel()
    assert panel.paint_mode is False
    assert panel.continuous is False
    assert panel.erase is False
    assert panel.drag_spacing == DEFAULT_DRAG_SPACING


# ---------------------------------------------------------------------------
# Toggles drive their handlers and update tracked state
# ---------------------------------------------------------------------------
def test_apply_toggles_update_state_and_call_handlers():
    panel, log = _panel_with_handler_log()

    panel.apply_paint_mode(True)
    panel.apply_continuous(True)
    panel.apply_erase(True)

    assert panel.paint_mode is True
    assert panel.continuous is True
    assert panel.erase is True
    assert log["paint"] == [True]
    assert log["continuous"] == [True]
    assert log["erase"] == [True]


def test_apply_drag_spacing_clamps_out_of_range():
    panel, log = _panel_with_handler_log()

    assert panel.apply_drag_spacing(0.5) is None
    assert panel.drag_spacing == 0.5
    assert log["spacing"] == [0.5]

    # Out of range -> ignored, last valid retained, handler not called again.
    panel.apply_drag_spacing(DRAG_SPACING_MAX + 1.0)
    panel.apply_drag_spacing(DRAG_SPACING_MIN - 0.01)
    assert panel.drag_spacing == 0.5
    assert log["spacing"] == [0.5]


# ---------------------------------------------------------------------------
# Persistence round-trip
# ---------------------------------------------------------------------------
def test_export_prefs_includes_overlay_block():
    panel, _ = _panel_with_handler_log()
    panel.apply_paint_mode(True)
    panel.apply_continuous(True)
    panel.apply_drag_spacing(0.4)

    prefs = panel.export_prefs()
    assert "overlay" in prefs
    overlay = prefs["overlay"]
    assert overlay["paint_mode"] is True
    assert overlay["continuous"] is True
    assert overlay["erase"] is False
    assert overlay["drag_spacing"] == 0.4


def test_overlay_round_trips_into_a_fresh_panel():
    src, _ = _panel_with_handler_log()
    src.apply_continuous(True)
    src.apply_erase(True)
    src.apply_drag_spacing(0.35)
    blob = src.export_prefs()["overlay"]

    # Restore into a fresh panel; handlers should be driven to the saved state.
    dst, log = _panel_with_handler_log()
    dst.apply_overlay_prefs(blob)

    assert dst.continuous is True
    assert dst.erase is True
    assert dst.paint_mode is False
    assert dst.drag_spacing == 0.35
    # Handlers were called as part of the restore (so the live overlay matches).
    assert log["continuous"][-1] is True
    assert log["erase"][-1] is True
    assert log["spacing"][-1] == 0.35


def test_apply_overlay_prefs_ignores_non_dict():
    panel, _ = _panel_with_handler_log()
    panel.apply_overlay_prefs(None)  # type: ignore[arg-type]
    panel.apply_overlay_prefs("nope")  # type: ignore[arg-type]
    assert panel.paint_mode is False
    assert panel.drag_spacing == DEFAULT_DRAG_SPACING


# ---------------------------------------------------------------------------
# Max instances cap
# ---------------------------------------------------------------------------
def test_set_max_instances_accepts_positive_and_rejects_below_one():
    panel = BrushPanel()

    assert panel.set_max_instances_per_stroke(500) is True
    assert panel.get_value("max_instances_per_stroke") == 500

    assert panel.set_max_instances_per_stroke(0) is False
    # Last valid value retained on rejection.
    assert panel.get_value("max_instances_per_stroke") == 500
    assert panel.error is not None


# ---------------------------------------------------------------------------
# Reset to defaults
# ---------------------------------------------------------------------------
def test_reset_to_defaults_restores_settings_and_overlay():
    panel, log = _panel_with_handler_log()
    panel.set_radius(123.0)
    panel.apply_paint_mode(True)
    panel.apply_continuous(True)
    panel.apply_drag_spacing(0.8)

    panel.reset_to_defaults()

    assert panel.get_value("radius") == 25.0
    assert panel.paint_mode is False
    assert panel.continuous is False
    assert panel.erase is False
    assert panel.drag_spacing == DEFAULT_DRAG_SPACING
    # The overlay handlers were driven back to the default state.
    assert log["paint"][-1] is False
    assert log["continuous"][-1] is False
    assert log["spacing"][-1] == DEFAULT_DRAG_SPACING
