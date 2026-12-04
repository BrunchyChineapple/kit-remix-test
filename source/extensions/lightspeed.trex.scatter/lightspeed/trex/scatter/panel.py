"""The brush control panel (``omni.ui``) and its UI-free settings core.

``BrushPanel`` exposes the scatter brush controls -- radius, density, scale
range, yaw jitter, position jitter, surface-align toggle, normal blend, RNG
seed, and instancing mode -- plus the browsable/evolving asset palette
(discover / add / remove / per-asset weight) and the active brush-asset
selection.

Design reference: "Component 1: BrushPanel". Public interface::

    build_ui() -> None
    get_settings() -> BrushSettings
    on_settings_changed(callback: Callable[[BrushSettings], None]) -> None

The ``omni.ui`` import is guarded (mirroring the ``HAS_PXR`` pattern in
``models.py``) so this module stays importable -- and therefore unit-testable --
without the Kit runtime. All validation and snapshot logic lives in plain
methods that do not touch ``omni.ui``; ``build_ui`` only wires widgets to those
methods. This lets task 8.2 test the snapshot/rejection behaviour with no live
UI.

Validation follows Requirement 4:
    - radius in [0.01, 10000.0]            (4.1, 4.2)
    - density in [0.01, 1000.0]            (4.3)
    - scale min/max each in [0.001, 1000.0], min <= max   (4.4, 4.5)
    - yaw jitter in [0.0, 360.0]           (4.6)
    - instancing mode in {"None", "Point Instancing"}, default
      "Point Instancing"                   (4.11)

The panel holds the *last valid* ``BrushSettings``. When a control change would
produce an out-of-range value, the panel rejects it, retains the last valid
value, records a user-facing error message, and does **not** emit a new
snapshot (Requirements 4.2, 4.5). The active asset selection behaves the same
way: an invalid file is rejected and the previously selected asset is retained
(Requirements 2.2, 2.3).
"""

from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

from .models import (
    DEFAULT_INSTANCING_MODE,
    INSTANCING_NONE,
    POINT_INSTANCING,
    BrushSettings,
)

try:  # pragma: no cover - import guard exercised only by environment
    import omni.ui as ui  # type: ignore

    HAS_OMNI_UI = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    ui = None  # type: ignore
    HAS_OMNI_UI = False

# ``AssetPalette`` lives in ``palette.py`` (implemented by task 2.1). Guard the
# import so the panel -- and its settings logic -- stays importable and testable
# even before/without the palette module. The panel only needs the documented
# palette surface (discover_used_assets / add_asset / remove_asset /
# list_assets), so a duck-typed instance is sufficient.
try:  # pragma: no cover - depends on sibling task completion
    from .palette import AssetPalette  # type: ignore

    HAS_PALETTE = True
except ImportError:  # pragma: no cover - palette module not present yet
    AssetPalette = None  # type: ignore
    HAS_PALETTE = False

__all__ = [
    "HAS_OMNI_UI",
    "HAS_PALETTE",
    "VALID_ASSET_EXTENSIONS",
    "RADIUS_MIN",
    "RADIUS_MAX",
    "DENSITY_MIN",
    "DENSITY_MAX",
    "SCALE_MIN",
    "SCALE_MAX",
    "YAW_MIN",
    "YAW_MAX",
    "DRAG_SPACING_MIN",
    "DRAG_SPACING_MAX",
    "DEFAULT_DRAG_SPACING",
    "ordered_asset_items",
    "combined_order",
    "BrushPanel",
]

# --- Requirement 4 control ranges --------------------------------------------
RADIUS_MIN, RADIUS_MAX = 0.01, 10000.0  # Requirement 4.1 / 4.2
DENSITY_MIN, DENSITY_MAX = 0.01, 1000.0  # Requirement 4.3
SCALE_MIN, SCALE_MAX = 0.001, 1000.0  # Requirement 4.4
YAW_MIN, YAW_MAX = 0.0, 360.0  # Requirement 4.6
JITTER_MIN, JITTER_MAX = 0.0, 1.0  # position_jitter (design)
NORMAL_BLEND_MIN, NORMAL_BLEND_MAX = 0.0, 1.0  # normal_blend (design)
# Continuous drag-paint stamp spacing, as a fraction of the brush radius. This
# is overlay/session state (not part of BrushSettings); persisted separately in
# the prefs blob so it survives a restart.
DRAG_SPACING_MIN, DRAG_SPACING_MAX = 0.05, 1.0
DEFAULT_DRAG_SPACING = 0.25
# Upper bound for the per-stroke instance cap (the lower bound is 1).
MAX_INSTANCES_MIN = 1

# Accepted brush-asset file extensions (Requirement 2.1).
VALID_ASSET_EXTENSIONS = (".usd", ".usda", ".usdc", ".usdz")


def ordered_asset_items(assets_meta: object) -> List[tuple]:
    """Return ``(path, meta)`` pairs sorted by their persisted ``order`` index.

    The palette order is persisted as an explicit ``order`` int per entry
    because USD customLayerData (a VtDictionary) does not preserve dict key
    insertion order. Entries without an ``order`` fall to the end in their
    original iteration order (stable). Non-dict metadata is tolerated.
    """
    items = list(dict(assets_meta or {}).items())

    def _key(kv: tuple) -> tuple:
        _path, meta = kv
        order = meta.get("order") if isinstance(meta, dict) else None
        # Missing/invalid order -> sort after everything that has one.
        try:
            return (0, int(order)) if order is not None else (1, 0)
        except (TypeError, ValueError):
            return (1, 0)

    # ``sorted`` is stable, so equal keys keep their original relative order.
    return sorted(items, key=_key)


def combined_order(assets_meta: object, separators_meta: object) -> List[str]:
    """Return all item keys (asset paths + separator ids) sorted by ``order``.

    Used on restore to rebuild the palette's combined display order from the
    persisted metadata, since USD customLayerData does not preserve dict key
    order. Entries without an ``order`` fall to the end (stable).
    """
    rows: List[tuple] = []
    for path, meta in dict(assets_meta or {}).items():
        order = meta.get("order") if isinstance(meta, dict) else None
        rows.append((order, path))
    for sep_id, meta in dict(separators_meta or {}).items():
        order = meta.get("order") if isinstance(meta, dict) else None
        rows.append((order, sep_id))

    def _key(row: tuple) -> tuple:
        order, _key_str = row
        try:
            return (0, int(order)) if order is not None else (1, 0)
        except (TypeError, ValueError):
            return (1, 0)

    return [key for _order, key in sorted(rows, key=_key)]

# Default control values. ``yaw_jitter`` maps to ``BrushSettings.yaw_range`` as
# ``(0.0, yaw_jitter)`` so each sample's rotation is drawn uniformly from
# ``[0, jitter]`` (Requirement 4.6). ``randomize_rotation`` gates that range:
# when off, rotation is fixed (yaw_range collapses to ``(0, 0)``) while the
# ``yaw_jitter`` amount is preserved so re-enabling restores it.
# ``per_stamp_rotation`` shares one random yaw across all clumps in a stamp.
_DEFAULT_VALUES: Dict[str, object] = {
    "radius": 25.0,
    "density": 1.0,
    "spacing": 0.0,
    "scale_min": 1.0,
    "scale_max": 1.0,
    "yaw_jitter": 360.0,
    "randomize_rotation": True,
    "per_stamp_rotation": False,
    "position_jitter": 1.0,
    "align_to_normal": True,
    "normal_blend": 1.0,
    "seed": 0,
    "max_instances_per_stroke": 10000,
    "instancing_mode": DEFAULT_INSTANCING_MODE,
}


class BrushPanel:
    """Brush settings + asset-palette panel.

    The panel keeps a dictionary of raw control values and a cached *last valid*
    :class:`BrushSettings`. Every control mutation goes through :meth:`_apply`,
    which validates the full candidate value set against the Requirement 4
    ranges before committing it. On rejection the prior values and snapshot are
    retained and an error message is recorded.

    Args:
        palette: An ``AssetPalette``-like object (duck-typed to the documented
            ``discover_used_assets`` / ``add_asset`` / ``remove_asset`` /
            ``list_assets`` surface). Optional so the panel can be constructed
            and its logic tested without a live palette.
        asset_validator: Optional callable that decides whether a selected asset
            file can be opened as a valid USD stage (Requirement 2.3). When
            omitted, only the file-extension check is applied.
    """

    def __init__(
        self,
        palette: Optional[object] = None,
        asset_validator: Optional[Callable[[str], bool]] = None,
        selection_provider: Optional[Callable[[], List[str]]] = None,
    ) -> None:
        self._palette = palette
        self._asset_validator = asset_validator
        # Returns the prim paths currently selected in the stage/viewport. The
        # extension injects one backed by the omni.usd selection so the "Add
        # Selected" button can register what the modder picked in the viewport
        # or Stage Manager. Optional so the panel stays unit-testable.
        self._selection_provider = selection_provider
        # Opens a file picker to import on-disk USD assets into the palette.
        # Injected by the extension (needs the Kit file picker + USD authoring);
        # ``None`` in unit tests / headless.
        self._browse_handler: Optional[Callable[[], None]] = None
        # Toggles viewport Paint Mode (the overlay that captures mouse drags).
        # Injected by the extension; ``None`` in unit tests / headless.
        self._paint_toggle_handler: Optional[Callable[[bool], None]] = None
        # Toggles continuous painting (drag lays many stamps) vs the default
        # stamp mode (one stamp per click). Injected by the extension.
        self._continuous_toggle_handler: Optional[Callable[[bool], None]] = None
        # Toggles erase mode: while ON, left-drag removes scatter clumps under
        # the brush instead of painting (replaces the old right-drag erase).
        # Injected by the extension.
        self._erase_toggle_handler: Optional[Callable[[bool], None]] = None
        # Toggles smart (scalpel) erase: gated behind erase mode, removes only
        # the palette's enabled asset(s) under the brush. Injected by the extension.
        self._smart_erase_toggle_handler: Optional[Callable[[bool], None]] = None
        # Sets the continuous drag spacing (stamp interval as a fraction of the
        # brush radius). Injected by the extension; drives the paint overlay.
        self._drag_spacing_handler: Optional[Callable[[float], None]] = None
        # Notified whenever the palette membership / enabled set changes, so the
        # extension can persist preferences. Injected by the extension.
        self._palette_changed_cb: Optional[Callable[[], None]] = None

        self._values: Dict[str, object] = dict(_DEFAULT_VALUES)
        # The defaults are valid by construction, so seed the cached snapshot.
        self._last_valid_settings: BrushSettings = self._values_to_settings(self._values)

        self._error: Optional[str] = None
        self._asset_error: Optional[str] = None
        self._selected_asset_path: Optional[str] = None
        # When on, the palette rows expose per-asset scale min/max fields that
        # override the global Scale range for that asset (so a mixed brush can
        # scale e.g. rocks and grass independently). UI-level state (not part of
        # BrushSettings); persisted with prefs.
        self._per_asset_scale: bool = False
        # Viewport/overlay control state. These drive the paint overlay (not the
        # USD-authored BrushSettings) and are persisted separately in the prefs
        # blob under "overlay" so the toggles + drag spacing survive a restart
        # (handoff task 2). Defaults match the build_ui widget defaults.
        self._paint_mode: bool = False
        self._continuous: bool = False
        self._erase: bool = False
        self._smart_erase: bool = False
        self._drag_spacing: float = DEFAULT_DRAG_SPACING
        # Reentrancy guard: while True, widget value-change callbacks are
        # ignored so programmatic widget syncing (menu <-> body <-> model) does
        # not recurse or double-apply.
        self._syncing: bool = False
        # Named brush presets {name -> {values, assets, per_asset_scale}}.
        # Persisted in the same prefs blob (travels with the project) and
        # exportable/importable as JSON. Populated on restore.
        self._presets: Dict[str, dict] = {}
        self._preset_save_picker: Optional[Callable[[], None]] = None
        self._preset_open_picker: Optional[Callable[[], None]] = None

        # Enable/disable state (design "Scenario: No active stage or viewport").
        # The panel starts enabled; the extension disables it (with a status
        # message) when no stage/viewport is available and re-enables it when a
        # stage opens (Requirement 1.4 recovery path).
        self._enabled: bool = True
        self._status_message: str = ""

        self._callbacks: List[Callable[[BrushSettings], None]] = []

        # ``omni.ui`` widget handles, populated by ``build_ui``.
        self._widgets: Dict[str, object] = {}
        self._error_label: Optional[object] = None
        self._asset_label: Optional[object] = None
        self._status_label: Optional[object] = None
        self._palette_container: Optional[object] = None
        self._preset_container: Optional[object] = None
        self._preset_name_field: Optional[object] = None
        # Window menu-bar items, keyed by the same names used in ``_widgets``
        # for the controls they mirror, so their checked state can be synced.
        self._menu_items: Dict[str, object] = {}
        # The popup ``ui.Menu`` objects behind the in-panel File/Edit/Options
        # strip. Held as members so they are not garbage-collected (the toolkit
        # does the same for its own popup menus). Built lazily on first click.
        self._menus: Dict[str, object] = {}
        self._menus_built: bool = False

    # ------------------------------------------------------------------
    # Public interface (design "Component 1: BrushPanel")
    # ------------------------------------------------------------------
    def get_settings(self) -> BrushSettings:
        """Return the last valid brush settings snapshot."""
        return self._last_valid_settings

    def on_settings_changed(self, callback: Callable[[BrushSettings], None]) -> None:
        """Register a callback invoked with a fresh snapshot on every change."""
        if not callable(callback):
            raise TypeError("callback must be callable")
        self._callbacks.append(callback)

    # ------------------------------------------------------------------
    # Enable / disable + status message (design "No active stage or viewport")
    # ------------------------------------------------------------------
    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable the brush controls.

        While disabled (no stage/viewport available) the controls are greyed out
        so the user cannot paint into a missing stage; the extension re-enables
        them automatically when a stage opens. UI-free and safe to call without
        the Kit runtime -- the state is tracked and applied to widgets only when
        a UI has been built.
        """
        self._enabled = bool(enabled)
        self._sync_enabled_state()

    @property
    def enabled(self) -> bool:
        """Whether the brush controls are currently enabled."""
        return self._enabled

    def set_status_message(self, message: Optional[str]) -> None:
        """Set the panel's status/notification message (``None`` clears it).

        Used to surface "Open a stage to use the scatter brush" while disabled,
        and to surface brush warnings/errors (e.g. a read-only mod layer).
        """
        self._status_message = message or ""
        self._sync_status_label()

    @property
    def status_message(self) -> str:
        """The current status/notification message (empty string when clear)."""
        return self._status_message

    def set_palette(self, palette: Optional[object]) -> None:
        """Attach (or detach) the asset palette and refresh the palette view.

        Lets the extension keep a single persistent panel across stage
        open/close: the palette is (re)bound when the brush is wired and cleared
        (``None``) when the tool is disabled.
        """
        self._palette = palette
        self._rebuild_palette_view()

    # ------------------------------------------------------------------
    # Settings core (UI-free, unit-testable)
    # ------------------------------------------------------------------
    @property
    def error(self) -> Optional[str]:
        """The most recent control-rejection message, or ``None`` if the last
        change was accepted."""
        return self._error

    @property
    def asset_error(self) -> Optional[str]:
        """The most recent asset-selection rejection message, or ``None``."""
        return self._asset_error

    @property
    def selected_asset_path(self) -> Optional[str]:
        """The currently active brush-asset file path (Requirement 2.2)."""
        return self._selected_asset_path

    def get_value(self, field: str) -> object:
        """Return the current (last valid) value of a control field."""
        return self._values[field]

    # -- individual control setters (called by UI widgets and by tests) --
    def set_radius(self, value: float) -> bool:
        return self._apply(radius=float(value))

    def set_density(self, value: float) -> bool:
        return self._apply(density=float(value))

    def set_scale_min(self, value: float) -> bool:
        return self._apply(scale_min=float(value))

    def set_scale_max(self, value: float) -> bool:
        return self._apply(scale_max=float(value))

    def set_scale_range(self, scale_min: float, scale_max: float) -> bool:
        return self._apply(scale_min=float(scale_min), scale_max=float(scale_max))

    def set_yaw_jitter(self, value: float) -> bool:
        return self._apply(yaw_jitter=float(value))

    def set_randomize_rotation(self, value: bool) -> bool:
        """Toggle random per-clump yaw on/off (convenience over yaw jitter).

        When off, the brush places every clump at a fixed rotation (yaw range
        collapses to zero) while the ``yaw_jitter`` amount is preserved, so
        re-enabling restores the previous jitter. Pure UI sugar over
        ``yaw_range``.
        """
        return self._apply(randomize_rotation=bool(value))

    def set_per_stamp_rotation(self, value: bool) -> bool:
        """Toggle per-stamp rotation: one shared random yaw for all clumps in a
        stamp (vs the default independent per-clump yaw)."""
        return self._apply(per_stamp_rotation=bool(value))

    def set_position_jitter(self, value: float) -> bool:
        return self._apply(position_jitter=float(value))

    def set_align_to_normal(self, value: bool) -> bool:
        return self._apply(align_to_normal=bool(value))

    def set_normal_blend(self, value: float) -> bool:
        return self._apply(normal_blend=float(value))

    def set_seed(self, value: int) -> bool:
        return self._apply(seed=int(value))

    def set_instancing_mode(self, value: str) -> bool:
        return self._apply(instancing_mode=value)

    def set_max_instances_per_stroke(self, value: int) -> bool:
        """Set the per-stroke instance safety cap (must be >= 1)."""
        return self._apply(max_instances_per_stroke=int(value))

    def _apply(self, **changes: object) -> bool:
        """Validate a candidate value set, commit + emit on success.

        Returns ``True`` if the change was accepted (snapshot emitted) or
        ``False`` if it was rejected (last valid values retained, error set).
        """
        candidate = dict(self._values)
        candidate.update(changes)

        errors = self._validate_values(candidate)
        if errors:
            # Reject: retain last valid values and snapshot (Req 4.2 / 4.5).
            self._error = "; ".join(errors)
            self._sync_widgets_to_values()
            return False

        try:
            settings = self._values_to_settings(candidate)
        except ValueError as exc:
            # Defensive: BrushSettings caught something the range checks did not.
            self._error = str(exc)
            self._sync_widgets_to_values()
            return False

        self._values = candidate
        self._last_valid_settings = settings
        self._error = None
        self._emit(settings)
        return True

    @staticmethod
    def _validate_values(values: Dict[str, object]) -> List[str]:
        """Return a list of human-readable range errors (empty if all valid)."""
        errors: List[str] = []

        radius = values["radius"]
        if not (RADIUS_MIN <= radius <= RADIUS_MAX):  # type: ignore[operator]
            errors.append(
                f"radius must be in [{RADIUS_MIN}, {RADIUS_MAX}], got {radius}"
            )

        density = values["density"]
        if not (DENSITY_MIN <= density <= DENSITY_MAX):  # type: ignore[operator]
            errors.append(
                f"density must be in [{DENSITY_MIN}, {DENSITY_MAX}], got {density}"
            )

        scale_min = values["scale_min"]
        scale_max = values["scale_max"]
        if not (SCALE_MIN <= scale_min <= SCALE_MAX):  # type: ignore[operator]
            errors.append(
                f"min scale must be in [{SCALE_MIN}, {SCALE_MAX}], got {scale_min}"
            )
        if not (SCALE_MIN <= scale_max <= SCALE_MAX):  # type: ignore[operator]
            errors.append(
                f"max scale must be in [{SCALE_MIN}, {SCALE_MAX}], got {scale_max}"
            )
        if scale_min > scale_max:  # type: ignore[operator]
            errors.append(
                f"min scale ({scale_min}) must not exceed max scale ({scale_max})"
            )

        yaw_jitter = values["yaw_jitter"]
        if not (YAW_MIN <= yaw_jitter <= YAW_MAX):  # type: ignore[operator]
            errors.append(
                f"yaw jitter must be in [{YAW_MIN}, {YAW_MAX}], got {yaw_jitter}"
            )

        position_jitter = values["position_jitter"]
        if not (JITTER_MIN <= position_jitter <= JITTER_MAX):  # type: ignore[operator]
            errors.append(
                f"position jitter must be in [{JITTER_MIN}, {JITTER_MAX}], "
                f"got {position_jitter}"
            )

        normal_blend = values["normal_blend"]
        if not (NORMAL_BLEND_MIN <= normal_blend <= NORMAL_BLEND_MAX):  # type: ignore[operator]
            errors.append(
                f"normal blend must be in [{NORMAL_BLEND_MIN}, {NORMAL_BLEND_MAX}], "
                f"got {normal_blend}"
            )

        instancing_mode = values["instancing_mode"]
        if instancing_mode not in (POINT_INSTANCING, INSTANCING_NONE):
            errors.append(
                f"instancing mode must be one of "
                f"{(INSTANCING_NONE, POINT_INSTANCING)}, got {instancing_mode!r}"
            )

        max_instances = values["max_instances_per_stroke"]
        try:
            if int(max_instances) < MAX_INSTANCES_MIN:  # type: ignore[arg-type]
                errors.append(
                    f"max instances per stroke must be >= {MAX_INSTANCES_MIN}, "
                    f"got {max_instances}"
                )
        except (TypeError, ValueError):
            errors.append(f"max instances per stroke must be an integer, got {max_instances!r}")

        return errors

    @staticmethod
    def _values_to_settings(values: Dict[str, object]) -> BrushSettings:
        """Map raw control values to an immutable ``BrushSettings`` snapshot."""
        # Randomize-rotation gate: when off, rotation is fixed (range -> 0) but
        # the jitter amount is kept in ``values`` so re-enabling restores it.
        randomize = bool(values.get("randomize_rotation", True))
        yaw_max = float(values["yaw_jitter"]) if randomize else 0.0  # type: ignore[arg-type]
        return BrushSettings(
            radius=float(values["radius"]),  # type: ignore[arg-type]
            density=float(values["density"]),  # type: ignore[arg-type]
            spacing=float(values["spacing"]),  # type: ignore[arg-type]
            position_jitter=float(values["position_jitter"]),  # type: ignore[arg-type]
            # Requirement 4.6: rotation drawn uniformly from [0, jitter] (or
            # fixed at 0 when "Randomize rotation" is off).
            yaw_range=(0.0, yaw_max),
            scale_range=(
                float(values["scale_min"]),  # type: ignore[arg-type]
                float(values["scale_max"]),  # type: ignore[arg-type]
            ),
            align_to_normal=bool(values["align_to_normal"]),
            normal_blend=float(values["normal_blend"]),  # type: ignore[arg-type]
            per_stamp_rotation=bool(values.get("per_stamp_rotation", False)),
            seed=int(values["seed"]),  # type: ignore[arg-type]
            max_instances_per_stroke=int(values["max_instances_per_stroke"]),  # type: ignore[arg-type]
            instancing_mode=str(values["instancing_mode"]),
        )

    def _emit(self, settings: BrushSettings) -> None:
        for callback in self._callbacks:
            callback(settings)

    # ------------------------------------------------------------------
    # Active brush-asset selection (Requirements 2.1, 2.2, 2.3)
    # ------------------------------------------------------------------
    def select_asset(self, path: str) -> bool:
        """Set the active brush-asset file, validating the selection.

        Rejects files whose extension is not one of
        :data:`VALID_ASSET_EXTENSIONS` or that the optional ``asset_validator``
        deems unopenable, retaining the previously selected asset and recording
        an error (Requirement 2.3). Returns ``True`` on acceptance.
        """
        if not isinstance(path, str) or not path:
            self._asset_error = "no asset file selected"
            return False

        extension = os.path.splitext(path)[1].lower()
        if extension not in VALID_ASSET_EXTENSIONS:
            self._asset_error = (
                f"'{path}' is not a valid USD asset "
                f"(expected one of {VALID_ASSET_EXTENSIONS})"
            )
            return False

        if self._asset_validator is not None and not self._asset_validator(path):
            self._asset_error = f"'{path}' could not be opened as a valid USD stage"
            return False

        self._selected_asset_path = path
        self._asset_error = None
        self._sync_asset_label()
        return True

    # ------------------------------------------------------------------
    # Asset palette delegation (browsable / evolving library)
    # ------------------------------------------------------------------
    def discover_assets(self) -> List[object]:
        """Discover referenceable source assets already used in the mod."""
        if self._palette is None:
            return []
        return list(self._palette.discover_used_assets())

    def add_palette_asset(self, prim_path: str, weight: float = 1.0) -> None:
        """Register a new asset in the palette and refresh the palette view."""
        if self._palette is None:
            raise RuntimeError("no asset palette is attached to the panel")
        self._palette.add_asset(prim_path, weight)
        self._rebuild_palette_view()
        self._notify_palette_changed()

    def remove_palette_asset(self, prim_path: str) -> None:
        """Remove an asset from the palette and refresh the palette view."""
        if self._palette is None:
            raise RuntimeError("no asset palette is attached to the panel")
        self._palette.remove_asset(prim_path)
        self._rebuild_palette_view()
        self._sync_asset_label()
        self._notify_palette_changed()

    def move_palette_item(self, key: str, delta: int) -> bool:
        """Reorder any palette item (asset or separator) by ``delta`` positions.

        Delegates to ``AssetPalette.move_item`` (clamped, order-preserving),
        then rebuilds the palette view and persists the new order. Returns
        whether the order actually changed.
        """
        if self._palette is None:
            return False
        move = getattr(self._palette, "move_item", None) or getattr(
            self._palette, "move_asset", None
        )
        if not callable(move):
            return False
        changed = bool(move(key, int(delta)))
        if changed:
            self._rebuild_palette_view()
            self._notify_palette_changed()
        return changed

    def move_palette_asset(self, prim_path: str, delta: int) -> bool:
        """Reorder a palette asset. Alias of :meth:`move_palette_item`."""
        return self.move_palette_item(prim_path, delta)

    # ------------------------------------------------------------------
    # Palette separators (named group dividers)
    # ------------------------------------------------------------------
    def add_palette_separator(self, name: str = "") -> Optional[str]:
        """Add a named separator row to the palette and refresh the view."""
        if self._palette is None:
            self._asset_error = "open a stage to use the scatter brush"
            self._sync_asset_label()
            return None
        add = getattr(self._palette, "add_separator", None)
        if not callable(add):
            return None
        sep_id = add(name)
        self._rebuild_palette_view()
        self._notify_palette_changed()
        return sep_id

    def rename_palette_separator(self, sep_id: str, name: str) -> None:
        """Rename a separator (no view rebuild, so an inline field keeps focus)."""
        if self._palette is None:
            return
        rename = getattr(self._palette, "rename_separator", None)
        if callable(rename):
            rename(sep_id, name)
            self._notify_palette_changed()

    def remove_palette_separator(self, sep_id: str) -> None:
        """Remove a separator and refresh the palette view."""
        if self._palette is None:
            return
        remove = getattr(self._palette, "remove_separator", None)
        if callable(remove):
            remove(sep_id)
            self._rebuild_palette_view()
            self._notify_palette_changed()

    def set_palette_asset_weight(self, prim_path: str, weight: float) -> None:
        """Update a palette entry's per-asset selection weight."""
        if self._palette is None:
            raise RuntimeError("no asset palette is attached to the panel")
        # The palette validates the path; re-adding updates the stored weight.
        self._palette.add_asset(prim_path, weight)
        self._rebuild_palette_view()

    def set_per_asset_scale(self, on: bool) -> None:
        """Toggle per-asset scale fields in the palette rows."""
        self._per_asset_scale = bool(on)
        self._rebuild_palette_view()
        self._notify_palette_changed()

    @property
    def per_asset_scale(self) -> bool:
        """Whether per-asset scale overrides are exposed/active."""
        return self._per_asset_scale

    def set_palette_asset_scale(
        self, prim_path: str, scale_min: object, scale_max: object
    ) -> None:
        """Set (or clear with ``None, None``) a palette asset's scale range."""
        if self._palette is None:
            return
        set_scale = getattr(self._palette, "set_asset_scale", None)
        if callable(set_scale):
            try:
                set_scale(prim_path, scale_min, scale_max)
            except Exception:  # noqa: BLE001 - bad input retains prior value
                self._asset_error = f"invalid scale for {prim_path}"
                self._sync_asset_label()
                return
        self._notify_palette_changed()

    def list_palette_assets(self) -> List[object]:
        """Return the current palette entries."""
        if self._palette is None:
            return []
        return list(self._palette.list_assets())

    def set_all_assets_enabled(self, enabled: bool) -> int:
        """Enable or disable every palette asset in one shot.

        Backs the palette header's "Select all" / "Deselect all" buttons. Loops
        the palette entries, flips each asset's enabled flag, then refreshes the
        palette view and notifies listeners so the change persists. Returns the
        number of assets affected (``0`` with no palette / empty palette).
        """
        if self._palette is None:
            return 0
        enable = getattr(self._palette, "enable_asset", None)
        if not callable(enable):
            return 0
        count = 0
        for ref in self.list_palette_assets():
            prim_path = getattr(ref, "prim_path", None)
            if not prim_path:
                continue
            try:
                enable(prim_path, bool(enabled))
                count += 1
            except Exception:  # noqa: BLE001 - skip an asset that won't toggle
                continue
        self._rebuild_palette_view()
        self._notify_palette_changed()
        return count

    def select_all_assets(self) -> int:
        """Enable (check) every palette asset. Returns the number affected."""
        return self.set_all_assets_enabled(True)

    def deselect_all_assets(self) -> int:
        """Disable (uncheck) every palette asset. Returns the number affected."""
        return self.set_all_assets_enabled(False)

    def refresh_palette_view(self) -> None:
        """Rebuild the palette list + presets + status (after external changes)."""
        self._rebuild_palette_view()
        self._rebuild_preset_view()
        self._sync_asset_label()

    def export_prefs(self) -> dict:
        """Serialize control values + per-asset weight/enabled/scale + presets."""
        assets: Dict[str, dict] = {}
        separators: Dict[str, dict] = {}
        if self._palette is not None:
            is_en = getattr(self._palette, "is_enabled", None)
            list_items = getattr(self._palette, "list_items", None)
            # Prefer the combined item list so assets + separators share one
            # ordering space; fall back to assets-only for a minimal palette.
            if callable(list_items):
                rows = [
                    (it.kind, it.key, it.ref, it.name) for it in list_items()
                ]
            else:
                rows = [
                    ("asset", getattr(r, "prim_path", None), r, None)
                    for r in self._palette.list_assets()
                ]
            for index, (kind, key, ref, name) in enumerate(rows):
                if kind == "separator":
                    if key:
                        separators[key] = {"name": str(name or ""), "order": index}
                    continue
                p = key or getattr(ref, "prim_path", None)
                if not p:
                    continue
                enabled = bool(is_en(p)) if callable(is_en) else True
                # ``order`` makes the palette order survive persistence: USD
                # customLayerData is a VtDictionary and does NOT preserve key
                # insertion order, so we restore by this explicit index.
                entry = {
                    "weight": float(getattr(ref, "weight", 1.0)),
                    "enabled": enabled,
                    "order": index,
                }
                smin = getattr(ref, "scale_min", None)
                smax = getattr(ref, "scale_max", None)
                if smin is not None and smax is not None:
                    entry["scale_min"] = float(smin)
                    entry["scale_max"] = float(smax)
                assets[p] = entry
        return {
            "values": {k: self._values[k] for k in self._values},
            "assets": assets,
            "separators": separators,
            "per_asset_scale": bool(self._per_asset_scale),
            "overlay": {
                "paint_mode": bool(self._paint_mode),
                "continuous": bool(self._continuous),
                "erase": bool(self._erase),
                "smart_erase": bool(self._smart_erase),
                "drag_spacing": float(self._drag_spacing),
            },
            "presets": {k: v for k, v in self._presets.items()},
        }

    # ------------------------------------------------------------------
    # Brush presets (named bundles of settings + palette)
    # ------------------------------------------------------------------
    def _capture_state(self) -> dict:
        """Snapshot the current settings + palette (a preset payload)."""
        snap = self.export_prefs()
        snap.pop("presets", None)  # a preset never nests presets
        return snap

    def list_presets(self) -> List[str]:
        """Return saved preset names (sorted)."""
        return sorted(self._presets.keys())

    def load_presets_dict(self, presets: object) -> None:
        """Replace the in-memory preset table (called on restore)."""
        self._presets = {str(k): dict(v) for k, v in dict(presets or {}).items() if isinstance(v, dict)}

    def save_preset(self, name: str) -> bool:
        """Save the current settings + palette as a named preset (overwrites)."""
        name = (name or "").strip()
        if not name:
            self._asset_error = "enter a preset name"
            self._sync_asset_label()
            return False
        self._presets[name] = self._capture_state()
        self._rebuild_preset_view()
        self._notify_palette_changed()  # persists prefs (incl. presets)
        return True

    def delete_preset(self, name: str) -> bool:
        """Delete a named preset."""
        if name in self._presets:
            del self._presets[name]
            self._rebuild_preset_view()
            self._notify_palette_changed()
            return True
        return False

    def load_preset(self, name: str) -> bool:
        """Apply a named preset: settings + palette + per-asset-scale toggle."""
        preset = self._presets.get(name)
        if not isinstance(preset, dict):
            return False
        # 1) settings
        vals = preset.get("values")
        if isinstance(vals, dict):
            self.apply_value_prefs(vals)
        # 2) per-asset-scale toggle
        self._per_asset_scale = bool(preset.get("per_asset_scale", False))
        # 2b) overlay controls (paint/continuous/erase/drag spacing), if saved
        overlay = preset.get("overlay")
        if isinstance(overlay, dict):
            self.apply_overlay_prefs(overlay)
        # 3) palette: clear, then re-add the preset's assets (validated)
        self._apply_palette_from_meta(preset.get("assets"), preset.get("separators"))
        self._rebuild_palette_view()
        self._notify_palette_changed()  # the loaded preset becomes current state
        return True

    def _apply_palette_from_meta(
        self, assets_meta: object, separators_meta: object = None
    ) -> None:
        """Replace the palette contents (assets + separators) from saved meta."""
        if self._palette is None:
            return
        # clear current assets
        for ref in list(self._palette.list_assets()):
            p = getattr(ref, "prim_path", None)
            if p:
                try:
                    self._palette.remove_asset(p)
                except Exception:  # noqa: BLE001
                    pass
        # clear current separators
        list_seps = getattr(self._palette, "list_separators", None)
        remove_sep = getattr(self._palette, "remove_separator", None)
        if callable(list_seps) and callable(remove_sep):
            for sep_id, _name in list(list_seps()):
                try:
                    remove_sep(sep_id)
                except Exception:  # noqa: BLE001
                    pass
        # Re-add assets in the persisted order (USD customLayerData loses order).
        for path, meta in ordered_asset_items(assets_meta):
            meta = meta if isinstance(meta, dict) else {}
            try:
                smin, smax = meta.get("scale_min"), meta.get("scale_max")
                if smin is not None and smax is not None:
                    self._palette.add_asset(path, float(meta.get("weight", 1.0)), float(smin), float(smax))
                else:
                    self._palette.add_asset(path, float(meta.get("weight", 1.0)))
                self._palette.enable_asset(path, bool(meta.get("enabled", True)))
            except Exception:  # noqa: BLE001 - skip unresolved asset
                continue
        # Re-add separators (by their saved id so the order mapping resolves).
        add_sep = getattr(self._palette, "add_separator", None)
        if callable(add_sep):
            for sep_id, meta in dict(separators_meta or {}).items():
                meta = meta if isinstance(meta, dict) else {}
                try:
                    add_sep(str(meta.get("name", "")), sep_id=sep_id)
                except Exception:  # noqa: BLE001
                    continue
        # Apply the combined display order (assets + separators interleaved).
        set_order = getattr(self._palette, "set_order", None)
        if callable(set_order):
            try:
                set_order(combined_order(assets_meta, separators_meta))
            except Exception:  # noqa: BLE001
                pass

    def export_presets_to(self, path: str) -> bool:
        """Write all presets (+ the current state as '__current__') to a JSON file."""
        import json
        try:
            payload = {"scatterBrushPresets": dict(self._presets)}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            self._asset_error = f"exported {len(self._presets)} preset(s)"
            self._sync_asset_label()
            return True
        except Exception as exc:  # noqa: BLE001
            self._asset_error = f"export failed: {exc}"
            self._sync_asset_label()
            return False

    def import_presets_from(self, path: str) -> int:
        """Merge presets from a JSON file. Returns the number imported."""
        import json
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            self._asset_error = f"import failed: {exc}"
            self._sync_asset_label()
            return 0
        incoming = data.get("scatterBrushPresets") if isinstance(data, dict) else None
        if not isinstance(incoming, dict):
            self._asset_error = "not a valid preset file"
            self._sync_asset_label()
            return 0
        n = 0
        for k, v in incoming.items():
            if isinstance(v, dict):
                self._presets[str(k)] = dict(v)
                n += 1
        self._rebuild_preset_view()
        self._notify_palette_changed()
        self._asset_error = f"imported {n} preset(s)"
        self._sync_asset_label()
        return n

    def set_preset_pickers(self, save_picker=None, open_picker=None) -> None:
        """Inject file pickers for preset export (save) / import (open)."""
        self._preset_save_picker = save_picker
        self._preset_open_picker = open_picker

    def apply_value_prefs(self, values: dict) -> None:
        """Restore previously-saved control values (best-effort, validated)."""
        if not isinstance(values, dict):
            return
        candidate = dict(self._values)
        for key, val in values.items():
            if key in candidate:
                candidate[key] = val
        if self._validate_values(candidate):
            return  # saved values invalid for current ranges -> ignore
        try:
            settings = self._values_to_settings(candidate)
        except ValueError:
            return
        self._values = candidate
        self._last_valid_settings = settings
        self._sync_all_widgets()
        self._emit(settings)

    def _sync_all_widgets(self) -> None:  # pragma: no cover - requires UI
        """Push every current value into its widget (after a prefs restore)."""
        if not HAS_OMNI_UI:
            return
        for field in ("radius", "density", "scale_min", "scale_max", "yaw_jitter",
                      "position_jitter", "normal_blend"):
            w = self._widgets.get(field)
            if w is not None:
                try:
                    w.model.set_value(float(self._values[field]))
                except Exception:  # noqa: BLE001
                    pass
        seed = self._widgets.get("seed")
        if seed is not None:
            try:
                seed.model.set_value(int(self._values["seed"]))
            except Exception:  # noqa: BLE001
                pass
        max_inst = self._widgets.get("max_instances_per_stroke")
        if max_inst is not None:
            try:
                max_inst.model.set_value(int(self._values["max_instances_per_stroke"]))
            except Exception:  # noqa: BLE001
                pass
        align = self._widgets.get("align_to_normal")
        if align is not None:
            try:
                align.model.set_value(bool(self._values["align_to_normal"]))
            except Exception:  # noqa: BLE001
                pass
        for field in ("randomize_rotation", "per_stamp_rotation"):
            w = self._widgets.get(field)
            if w is not None:
                try:
                    w.model.set_value(bool(self._values[field]))
                except Exception:  # noqa: BLE001
                    pass
        combo = self._widgets.get("instancing_mode")
        if combo is not None:
            try:
                idx = 1 if self._values["instancing_mode"] == POINT_INSTANCING else 0
                combo.model.get_item_value_model().set_value(idx)
            except Exception:  # noqa: BLE001
                pass

    def set_selection_provider(
        self, provider: Optional[Callable[[], List[str]]]
    ) -> None:
        """Set the callable that returns the current stage selection paths."""
        self._selection_provider = provider

    def set_browse_handler(self, handler: Optional[Callable[[], None]]) -> None:
        """Set the callback that opens a file picker to import USD assets."""
        self._browse_handler = handler

    def set_paint_toggle_handler(
        self, handler: Optional[Callable[[bool], None]]
    ) -> None:
        """Set the callback that enables/disables viewport Paint Mode."""
        self._paint_toggle_handler = handler

    def set_continuous_toggle_handler(
        self, handler: Optional[Callable[[bool], None]]
    ) -> None:
        """Set the callback that switches between stamp and continuous painting."""
        self._continuous_toggle_handler = handler

    def set_erase_toggle_handler(
        self, handler: Optional[Callable[[bool], None]]
    ) -> None:
        """Set the callback that toggles erase mode (left-drag removes scatter)."""
        self._erase_toggle_handler = handler

    def set_smart_erase_toggle_handler(
        self, handler: Optional[Callable[[bool], None]]
    ) -> None:
        """Set the callback that toggles smart (scalpel) erase (selected-asset-only)."""
        self._smart_erase_toggle_handler = handler

    def set_drag_spacing_handler(
        self, handler: Optional[Callable[[float], None]]
    ) -> None:
        """Set the callback that sets the continuous drag spacing (x radius)."""
        self._drag_spacing_handler = handler

    def set_palette_changed_handler(self, handler: Optional[Callable[[], None]]) -> None:
        """Set the callback invoked when the palette / enabled set changes."""
        self._palette_changed_cb = handler

    def _notify_palette_changed(self) -> None:
        if self._palette_changed_cb is not None:
            try:
                self._palette_changed_cb()
            except Exception:  # noqa: BLE001 - persistence must not break the UI
                pass

    # ------------------------------------------------------------------
    # Viewport/overlay controls (Paint / Continuous / Erase / drag spacing)
    # ------------------------------------------------------------------
    # These mirror the body checkboxes + the window menu bar and drive the paint
    # overlay via the injected handlers. They are the single source of truth for
    # the overlay state and keep every surface (body widget, menu check,
    # persisted prefs) in sync. ``persist`` is set False during a prefs restore
    # so re-applying saved state doesn't trigger a redundant write-back.
    @property
    def paint_mode(self) -> bool:
        """Whether viewport Paint Mode is active."""
        return self._paint_mode

    @property
    def continuous(self) -> bool:
        """Whether continuous (drag-lays-many) painting is active."""
        return self._continuous

    @property
    def erase(self) -> bool:
        """Whether erase mode (left-drag removes) is active."""
        return self._erase

    @property
    def smart_erase(self) -> bool:
        """Whether smart (scalpel) erase -- selected-asset-only -- is active."""
        return self._smart_erase

    @property
    def drag_spacing(self) -> float:
        """Continuous drag-paint stamp spacing (fraction of the brush radius)."""
        return self._drag_spacing

    def apply_paint_mode(self, value: bool, *, persist: bool = True) -> None:
        """Set Paint Mode, drive the overlay, and sync widgets/menu/prefs."""
        if self._syncing:
            return
        self._paint_mode = bool(value)
        self._call_handler(self._paint_toggle_handler, self._paint_mode)
        self._sync_overlay_widgets()
        if persist:
            self._notify_palette_changed()

    def apply_continuous(self, value: bool, *, persist: bool = True) -> None:
        """Set continuous painting, drive the overlay, and sync surfaces."""
        if self._syncing:
            return
        self._continuous = bool(value)
        self._call_handler(self._continuous_toggle_handler, self._continuous)
        self._sync_overlay_widgets()
        if persist:
            self._notify_palette_changed()

    def apply_erase(self, value: bool, *, persist: bool = True) -> None:
        """Set erase mode, drive the overlay, and sync surfaces."""
        if self._syncing:
            return
        self._erase = bool(value)
        self._call_handler(self._erase_toggle_handler, self._erase)
        self._sync_overlay_widgets()
        if persist:
            self._notify_palette_changed()

    def apply_smart_erase(self, value: bool, *, persist: bool = True) -> None:
        """Set smart (scalpel) erase, drive the overlay, and sync surfaces.

        Smart erase is gated behind erase mode -- it only has an effect while
        Erase Mode is also on (erasing never runs otherwise). The body checkbox
        is enabled/disabled to reflect that gating in ``_sync_overlay_widgets``.
        """
        if self._syncing:
            return
        self._smart_erase = bool(value)
        self._call_handler(self._smart_erase_toggle_handler, self._smart_erase)
        self._sync_overlay_widgets()
        if persist:
            self._notify_palette_changed()

    def apply_drag_spacing(self, value: float, *, persist: bool = True) -> None:
        """Set the continuous drag spacing (clamped to range) and sync surfaces."""
        if self._syncing:
            return
        try:
            val = float(value)
        except (TypeError, ValueError):
            return
        if not (DRAG_SPACING_MIN <= val <= DRAG_SPACING_MAX):
            # Out of range: retain the last valid value and re-sync the widget.
            self._sync_overlay_widgets()
            return
        self._drag_spacing = val
        self._call_handler(self._drag_spacing_handler, self._drag_spacing)
        self._sync_overlay_widgets()
        if persist:
            self._notify_palette_changed()

    @staticmethod
    def _call_handler(handler: Optional[Callable], value: object) -> None:
        """Invoke an injected overlay handler defensively (never raises)."""
        if handler is not None:
            try:
                handler(value)
            except Exception:  # noqa: BLE001 - a handler error must not break the UI
                pass

    def apply_overlay_prefs(self, overlay: dict) -> None:
        """Restore saved overlay controls (paint/continuous/erase/drag spacing).

        Applies each saved value through the overlay handlers so the live
        session reflects the restored state, and syncs the body widgets + menu
        checks. ``persist`` is suppressed so the restore itself does not write
        the prefs back.
        """
        if not isinstance(overlay, dict):
            return
        if "drag_spacing" in overlay:
            self.apply_drag_spacing(overlay["drag_spacing"], persist=False)
        if "continuous" in overlay:
            self.apply_continuous(bool(overlay["continuous"]), persist=False)
        if "erase" in overlay:
            self.apply_erase(bool(overlay["erase"]), persist=False)
        if "smart_erase" in overlay:
            self.apply_smart_erase(bool(overlay["smart_erase"]), persist=False)
        if "paint_mode" in overlay:
            self.apply_paint_mode(bool(overlay["paint_mode"]), persist=False)

    def reset_to_defaults(self) -> None:
        """Reset every control (settings + overlay) to its default value.

        Emits a fresh settings snapshot, re-applies the default overlay state
        through the handlers, syncs all widgets/menu checks, and persists.
        """
        self._values = dict(_DEFAULT_VALUES)
        self._last_valid_settings = self._values_to_settings(self._values)
        self._error = None
        self._paint_mode = False
        self._continuous = False
        self._erase = False
        self._smart_erase = False
        self._drag_spacing = DEFAULT_DRAG_SPACING
        # Drive the overlay handlers to the default state.
        self._call_handler(self._paint_toggle_handler, False)
        self._call_handler(self._continuous_toggle_handler, False)
        self._call_handler(self._erase_toggle_handler, False)
        self._call_handler(self._smart_erase_toggle_handler, False)
        self._call_handler(self._drag_spacing_handler, DEFAULT_DRAG_SPACING)
        self._sync_all_widgets()
        self._sync_overlay_widgets()
        self._emit(self._last_valid_settings)
        self._notify_palette_changed()

    def _sync_overlay_widgets(self) -> None:  # pragma: no cover - requires UI
        """Push overlay state into the body checkboxes/slider and menu checks.

        Guarded by ``_syncing`` so the value-change callbacks fired by setting a
        widget model do not re-enter the ``apply_*`` methods.
        """
        if not HAS_OMNI_UI:
            self._refresh_menu_checks()
            return
        self._syncing = True
        try:
            for key, value in (
                ("paint_mode", self._paint_mode),
                ("continuous", self._continuous),
                ("erase_mode", self._erase),
                ("smart_erase", self._smart_erase),
            ):
                widget = self._widgets.get(key)
                if widget is not None:
                    try:
                        widget.model.set_value(bool(value))
                    except Exception:  # noqa: BLE001
                        pass
            # Gate the smart-erase checkbox on erase mode: it only has an effect
            # while Erase Mode is on, so grey it out otherwise (both-checked UX).
            smart_widget = self._widgets.get("smart_erase")
            if smart_widget is not None:
                try:
                    smart_widget.enabled = bool(self._erase)
                except Exception:  # noqa: BLE001
                    pass
            slider = self._widgets.get("drag_spacing")
            if slider is not None:
                try:
                    slider.model.set_value(float(self._drag_spacing))
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self._syncing = False
        self._refresh_menu_checks()

    def _refresh_menu_checks(self) -> None:  # pragma: no cover - requires UI
        """Update the checkable menu items to reflect current state."""
        if not HAS_OMNI_UI or not self._menu_items:
            return
        state = {
            "paint_mode": self._paint_mode,
            "continuous": self._continuous,
            "erase_mode": self._erase,
            "smart_erase": self._smart_erase,
            "align_to_normal": bool(self._values["align_to_normal"]),
            "randomize_rotation": bool(self._values["randomize_rotation"]),
            "per_stamp_rotation": bool(self._values["per_stamp_rotation"]),
            "per_asset_scale": bool(self._per_asset_scale),
        }
        for key, checked in state.items():
            item = self._menu_items.get(key)
            if item is not None:
                try:
                    item.checked = bool(checked)
                except Exception:  # noqa: BLE001
                    pass

    def _menu_toggle_setting_bool(self, field: str) -> None:  # pragma: no cover - UI
        """Toggle a boolean BrushSettings option (or per-asset-scale) from a menu.

        Flips the current value, routes it through the matching setter so the
        snapshot is emitted/validated, then syncs the body checkbox + menu check.
        """
        if field == "per_asset_scale":
            new = not self._per_asset_scale
            self.set_per_asset_scale(new)
        else:
            new = not bool(self._values.get(field, False))
            setter = {
                "align_to_normal": self.set_align_to_normal,
                "randomize_rotation": self.set_randomize_rotation,
                "per_stamp_rotation": self.set_per_stamp_rotation,
            }.get(field)
            if setter is None:
                return
            setter(new)
            # Reflect the new value in the body checkbox (set_* above already
            # emitted/validated; setting the model to the same value is a no-op
            # or a harmless idempotent re-apply).
            self._syncing = True
            try:
                widget = self._widgets.get(field)
                if widget is not None:
                    try:
                        widget.model.set_value(bool(new))
                    except Exception:  # noqa: BLE001
                        pass
            finally:
                self._syncing = False
        self._refresh_menu_checks()

    def add_imported_asset(self, prim_path: str) -> bool:
        """Register an already-imported source prim path in the palette.

        Called by the extension after it authors a source ``class`` prim for a
        file picked via the browse dialog. Returns ``True`` on success and
        records a user-facing message on failure. Refreshes the palette view.
        """
        if self._palette is None:
            self._asset_error = "open a stage to use the scatter brush"
            self._sync_asset_label()
            return False
        try:
            self.add_palette_asset(prim_path)
        except Exception as exc:  # noqa: BLE001 - surface rejection in the UI
            self._asset_error = f"{prim_path}: {exc}"
            self._sync_asset_label()
            return False
        if not self._selected_asset_path:
            self._selected_asset_path = prim_path
        self._asset_error = None
        self._sync_asset_label()
        return True

    def add_selected_to_palette(self) -> int:
        """Add the currently selected stage prim(s) to the palette.

        Reads prim paths from the injected selection provider (backed by the
        live omni.usd selection) and registers each referenceable one in the
        palette. Returns the number of assets added and records a user-facing
        message in :attr:`asset_error` describing the outcome. Safe to call with
        no palette / no provider (records a message and returns ``0``).
        """
        if self._palette is None:
            self._asset_error = "open a stage to use the scatter brush"
            self._sync_asset_label()
            return 0
        if self._selection_provider is None:
            self._asset_error = "no stage selection source available"
            self._sync_asset_label()
            return 0

        try:
            paths = list(self._selection_provider() or [])
        except Exception as exc:  # noqa: BLE001 - provider must not break the UI
            self._asset_error = f"could not read selection: {exc}"
            self._sync_asset_label()
            return 0

        if not paths:
            self._asset_error = (
                "select one or more prims in the viewport or Stage Manager first"
            )
            self._sync_asset_label()
            return 0

        added = 0
        errors: List[str] = []
        for path in paths:
            try:
                self.add_palette_asset(path)
                added += 1
                if not self._selected_asset_path:
                    self._selected_asset_path = path
            except Exception as exc:  # noqa: BLE001 - report per-prim rejections
                errors.append(f"{path}: {exc}")

        if added and not errors:
            self._asset_error = None
        elif added and errors:
            self._asset_error = f"added {added}; skipped {len(errors)}"
        else:
            self._asset_error = "; ".join(errors) or "no referenceable prims selected"
        self._sync_asset_label()
        return added

    def discover_to_palette(self, limit: int = 64) -> int:
        """Add up to ``limit`` referenceable assets discovered in the stage.

        A convenience for populating the palette without hand-selecting each
        prim. Returns the number added and records an outcome message.
        """
        if self._palette is None:
            self._asset_error = "open a stage to use the scatter brush"
            self._sync_asset_label()
            return 0
        discovered = self.discover_assets()
        added = 0
        for ref in discovered:
            if added >= limit:
                break
            prim_path = getattr(ref, "prim_path", None)
            if not prim_path:
                continue
            try:
                self.add_palette_asset(prim_path)
                added += 1
                if not self._selected_asset_path:
                    self._selected_asset_path = prim_path
            except Exception:  # noqa: BLE001 - skip non-addable discoveries
                continue
        self._asset_error = (
            None if added else "no referenceable assets found in the stage"
        )
        self._sync_asset_label()
        return added

    # ------------------------------------------------------------------
    # omni.ui construction (requires the Kit runtime)
    # ------------------------------------------------------------------
    def build_menu_bar(self) -> None:  # pragma: no cover - requires a live Kit runtime
        """Build the in-panel File / Edit / Options menu strip (button row).

        Drawn at the very top of the window content so it is reliably visible
        regardless of the toolkit's window chrome. Only the buttons are built
        here; the popup ``ui.Menu`` objects are created lazily on first click
        (see :meth:`_ensure_menus`) -- a menu must be constructed outside any
        layout container or it renders inline and crashes on ``show()``.

        Raises:
            RuntimeError: if ``omni.ui`` is unavailable (no Kit runtime).
        """
        if not HAS_OMNI_UI:
            raise RuntimeError("omni.ui is not available; build_menu_bar requires the Kit runtime.")

        # Menus are rebuilt lazily; drop any stale references from a prior build.
        self._menu_items = {}
        self._menus = {}
        self._menus_built = False

        with ui.HStack(height=0, spacing=2):
            ui.Button("File", width=52, clicked_fn=lambda: self._show_menu("file"))
            ui.Button("Edit", width=52, clicked_fn=lambda: self._show_menu("edit"))
            ui.Button("Options", width=72, clicked_fn=lambda: self._show_menu("options"))
            ui.Spacer()
        ui.Separator(height=2)

    def _ensure_menus(self) -> None:  # pragma: no cover - requires UI
        """Build the popup File/Edit/Options menus once, top-level (no parent).

        Called from a button-click callback, so there is no active layout
        container -- the menus are created as the top-level popups omni.ui
        expects, which is what makes ``show()`` work without crashing.
        """
        if self._menus_built:
            return
        self._menus_built = True
        self._menu_items = {}
        self._menus = {}

        file_menu = ui.Menu("File")
        self._menus["file"] = file_menu
        with file_menu:
            ui.MenuItem(
                "Save Preferences",
                triggered_fn=lambda *_a: self._notify_palette_changed(),
            )
            ui.MenuItem(
                "Reset to Defaults",
                triggered_fn=lambda *_a: self.reset_to_defaults(),
            )
            ui.Separator()
            ui.MenuItem("Export Presets...", triggered_fn=self._on_preset_export_clicked)
            ui.MenuItem("Import Presets...", triggered_fn=self._on_preset_import_clicked)

        edit_menu = ui.Menu("Edit")
        self._menus["edit"] = edit_menu
        with edit_menu:
            self._menu_items["paint_mode"] = ui.MenuItem(
                "Paint Mode",
                checkable=True,
                checked=bool(self._paint_mode),
                triggered_fn=lambda *_a: self.apply_paint_mode(not self._paint_mode),
            )
            self._menu_items["continuous"] = ui.MenuItem(
                "Continuous Paint",
                checkable=True,
                checked=bool(self._continuous),
                triggered_fn=lambda *_a: self.apply_continuous(not self._continuous),
            )
            self._menu_items["erase_mode"] = ui.MenuItem(
                "Erase Mode",
                checkable=True,
                checked=bool(self._erase),
                triggered_fn=lambda *_a: self.apply_erase(not self._erase),
            )
            self._menu_items["smart_erase"] = ui.MenuItem(
                "Smart Erase (selected asset only)",
                checkable=True,
                checked=bool(self._smart_erase),
                triggered_fn=lambda *_a: self.apply_smart_erase(not self._smart_erase),
            )
            ui.Separator()
            ui.MenuItem("Add Selected Prim(s)", triggered_fn=self._on_add_selected_clicked)
            ui.MenuItem("Discover In Stage", triggered_fn=self._on_discover_clicked)
            ui.MenuItem("Add From File...", triggered_fn=self._on_browse_clicked)

        options_menu = ui.Menu("Options")
        self._menus["options"] = options_menu
        with options_menu:
            self._menu_items["align_to_normal"] = ui.MenuItem(
                "Align to Surface",
                checkable=True,
                checked=bool(self._values["align_to_normal"]),
                triggered_fn=lambda *_a: self._menu_toggle_setting_bool("align_to_normal"),
            )
            self._menu_items["randomize_rotation"] = ui.MenuItem(
                "Randomize Rotation",
                checkable=True,
                checked=bool(self._values["randomize_rotation"]),
                triggered_fn=lambda *_a: self._menu_toggle_setting_bool("randomize_rotation"),
            )
            self._menu_items["per_stamp_rotation"] = ui.MenuItem(
                "Per-Stamp Rotation",
                checkable=True,
                checked=bool(self._values["per_stamp_rotation"]),
                triggered_fn=lambda *_a: self._menu_toggle_setting_bool("per_stamp_rotation"),
            )
            self._menu_items["per_asset_scale"] = ui.MenuItem(
                "Per-Asset Scale",
                checkable=True,
                checked=bool(self._per_asset_scale),
                triggered_fn=lambda *_a: self._menu_toggle_setting_bool("per_asset_scale"),
            )

    def _show_menu(self, key: str) -> None:  # pragma: no cover - requires UI
        """Pop up one of the File/Edit/Options menus at the cursor."""
        self._ensure_menus()
        menu = self._menus.get(key)
        if menu is not None:
            try:
                menu.show()
            except Exception:  # noqa: BLE001 - showing a menu must not raise
                pass

    def build_ui(self) -> None:  # pragma: no cover - requires a live Kit runtime
        """Build the ``omni.ui`` controls and wire them to the settings core.

        Raises:
            RuntimeError: if ``omni.ui`` is unavailable (no Kit runtime).
        """
        if not HAS_OMNI_UI:
            raise RuntimeError(
                "omni.ui is not available; build_ui requires the Kit runtime. "
                "The panel's settings logic can still be used without a UI."
            )

        with ui.VStack(spacing=6):
            # File / Edit / Options menu strip at the very top of the window.
            self.build_menu_bar()
            ui.Label("Scatter Brush", height=0)
            # Status/notification line (e.g. "Open a stage to use the scatter
            # brush" while disabled, or a read-only-layer error).
            self._status_label = ui.Label(self._status_message, height=0)

            # Paint Mode: while ON, left-drag in the viewport paints the palette
            # onto the surface under the cursor (camera nav is suspended).
            with ui.HStack(height=0, spacing=4):
                ui.Label("Paint Mode (left-drag in viewport)", width=220,
                         tooltip="Turn on to paint. While on, left-drag in the "
                                 "viewport scatters the checked palette assets onto "
                                 "the surface under the cursor (camera navigation is "
                                 "paused). Scroll the mouse wheel to resize the brush.")
                paint_toggle = ui.CheckBox()
                paint_toggle.model.set_value(bool(self._paint_mode))
                paint_toggle.model.add_value_changed_fn(
                    lambda m: self.apply_paint_mode(m.get_value_as_bool())
                )
                self._widgets["paint_mode"] = paint_toggle

            # Stamp (default) vs continuous painting. Unchecked = stamp: one
            # click lays a single clump cluster (deliberate placement, like the
            # reference workflow). Checked = continuous: dragging lays many.
            with ui.HStack(height=0, spacing=4):
                ui.Label("Continuous paint (drag)", width=220,
                         tooltip="On: dragging lays a continuous trail of stamps "
                                 "(good for filling areas). Off (stamp mode): each "
                                 "click places a single cluster for deliberate "
                                 "placement.")
                continuous_toggle = ui.CheckBox()
                continuous_toggle.model.set_value(bool(self._continuous))
                continuous_toggle.model.add_value_changed_fn(
                    lambda m: self.apply_continuous(m.get_value_as_bool())
                )
                self._widgets["continuous"] = continuous_toggle

            # Erase Mode: while ON, left-drag in the viewport REMOVES scatter
            # clumps under the brush instead of painting (replaces the old
            # right-drag erase). Mutually independent of Continuous.
            with ui.HStack(height=0, spacing=4):
                ui.Label("Erase Mode (left-drag removes)", width=220,
                         tooltip="On: left-drag REMOVES scattered clumps under the "
                                 "brush instead of painting. Combine with Smart "
                                 "Erase below to remove only one asset type.")
                erase_toggle = ui.CheckBox()
                erase_toggle.model.set_value(bool(self._erase))
                erase_toggle.model.add_value_changed_fn(
                    lambda m: self.apply_erase(m.get_value_as_bool())
                )
                self._widgets["erase_mode"] = erase_toggle

            # Smart (scalpel) Erase: gated behind Erase Mode. When BOTH are on,
            # erasing removes only the palette's currently-enabled asset(s) under
            # the brush -- e.g. tick just the mushroom, then sweep to remove the
            # mushrooms while leaving grass and everything else untouched.
            with ui.HStack(height=0, spacing=4):
                ui.Label("    Smart Erase (selected asset only)", width=220,
                         tooltip="Requires Erase Mode. Removes only the asset(s) "
                                 "currently checked in the palette, under the brush "
                                 "ring -- e.g. tick just the mushroom to clear "
                                 "mushrooms while leaving grass and everything else "
                                 "untouched.")
                smart_erase_toggle = ui.CheckBox()
                smart_erase_toggle.model.set_value(bool(self._smart_erase))
                smart_erase_toggle.model.add_value_changed_fn(
                    lambda m: self.apply_smart_erase(m.get_value_as_bool())
                )
                smart_erase_toggle.enabled = bool(self._erase)
                self._widgets["smart_erase"] = smart_erase_toggle

            # Continuous drag spacing: stamp interval as a fraction of the brush
            # radius (smaller = denser/closer stamps on a drag). Overlay-only
            # (not part of BrushSettings); 0.25 is the tuned default.
            with ui.HStack(height=0, spacing=4):
                ui.Label("Drag spacing (x radius)", width=220,
                         tooltip="Distance between stamps while drag-painting, as "
                                 "a fraction of the brush radius. Lower = closer.")
                spacing_slider = ui.FloatSlider(min=0.05, max=1.0, step=0.05)
                spacing_slider.model.set_value(float(self._drag_spacing))
                spacing_slider.model.add_value_changed_fn(
                    lambda m: self.apply_drag_spacing(m.get_value_as_float())
                )
                self._widgets["drag_spacing"] = spacing_slider

            self._build_float_row("Radius", "radius", RADIUS_MIN, RADIUS_MAX, self.set_radius,
                                  tooltip="Size of the brush ring (world units). Bigger = "
                                          "scatter over a wider area. In Paint Mode, scroll "
                                          "the mouse wheel to resize quickly.")
            self._build_float_row("Clumps per stamp", "density", DENSITY_MIN, DENSITY_MAX, self.set_density,
                                  tooltip="How many clumps each stamp (or drag step) places. "
                                          "Higher = denser scatter per click.")

            with ui.HStack(height=0, spacing=4):
                ui.Label("Scale", width=80,
                         tooltip="Random uniform scale range (min / max) applied to each "
                                 "clump. Set both equal for a fixed size.")
                scale_min = ui.FloatField(width=70)
                scale_min.model.set_value(self._values["scale_min"])
                scale_min.model.add_value_changed_fn(
                    lambda m: self.set_scale_min(m.get_value_as_float())
                )
                scale_max = ui.FloatField(width=70)
                scale_max.model.set_value(self._values["scale_max"])
                scale_max.model.add_value_changed_fn(
                    lambda m: self.set_scale_max(m.get_value_as_float())
                )
                self._widgets["scale_min"] = scale_min
                self._widgets["scale_max"] = scale_max

            with ui.HStack(height=0, spacing=4):
                ui.Label("Per-asset scale", width=120,
                         tooltip="Override the global Scale range per palette asset "
                                 "(e.g. big rocks + small grass in one brush).")
                per_asset = ui.CheckBox()
                per_asset.model.set_value(bool(self._per_asset_scale))
                per_asset.model.add_value_changed_fn(
                    lambda m: self.set_per_asset_scale(m.get_value_as_bool())
                )
                self._widgets["per_asset_scale"] = per_asset

            self._build_float_row("Yaw Jitter", "yaw_jitter", YAW_MIN, YAW_MAX, self.set_yaw_jitter,
                                  tooltip="Range of random spin (degrees) around the up axis "
                                          "applied to each clump when Randomize Rotation is on. "
                                          "0 = all clumps face the same way.")

            with ui.HStack(height=0, spacing=4):
                ui.Label("Randomize Rotation", width=120,
                         tooltip="Randomly rotate each clump (uses Yaw Jitter). "
                                 "Off = all clumps face a fixed direction.")
                randomize = ui.CheckBox()
                randomize.model.set_value(bool(self._values["randomize_rotation"]))
                randomize.model.add_value_changed_fn(
                    lambda m: self.set_randomize_rotation(m.get_value_as_bool())
                )
                self._widgets["randomize_rotation"] = randomize

            with ui.HStack(height=0, spacing=4):
                ui.Label("Per-Stamp Rotation", width=120,
                         tooltip="All clumps in one stamp share a single random "
                                 "yaw (vs each clump rotating independently).")
                per_stamp = ui.CheckBox()
                per_stamp.model.set_value(bool(self._values["per_stamp_rotation"]))
                per_stamp.model.add_value_changed_fn(
                    lambda m: self.set_per_stamp_rotation(m.get_value_as_bool())
                )
                self._widgets["per_stamp_rotation"] = per_stamp

            self._build_float_row(
                "Position Jitter", "position_jitter", JITTER_MIN, JITTER_MAX, self.set_position_jitter,
                tooltip="Random horizontal offset applied to each clump so they don't "
                        "sit on a perfect grid. Higher = more scattered within the brush."
            )

            with ui.HStack(height=0, spacing=4):
                ui.Label("Align to Surface", width=120,
                         tooltip="Tilt each clump to match the surface slope (uses the "
                                 "surface normal). Off = clumps stay upright along world up. "
                                 "Use Normal Blend to control how strongly they follow the slope.")
                align = ui.CheckBox()
                align.model.set_value(bool(self._values["align_to_normal"]))
                align.model.add_value_changed_fn(
                    lambda m: self.set_align_to_normal(m.get_value_as_bool())
                )
                self._widgets["align_to_normal"] = align

            self._build_float_row(
                "Normal Blend", "normal_blend", NORMAL_BLEND_MIN, NORMAL_BLEND_MAX, self.set_normal_blend,
                tooltip="How far clumps tilt toward the surface normal vs world up "
                        "(0 = stay upright, 1 = fully follow the slope). Needs Align to Surface."
            )

            with ui.HStack(height=0, spacing=4):
                ui.Label("Seed", width=80,
                         tooltip="Random seed for clump placement and rotation. The same "
                                 "seed + same brush settings reproduce the same layout; "
                                 "change it to reshuffle.")
                seed = ui.IntField(width=70)
                seed.model.set_value(int(self._values["seed"]))
                seed.model.add_value_changed_fn(
                    lambda m: self.set_seed(m.get_value_as_int())
                )
                self._widgets["seed"] = seed

            with ui.HStack(height=0, spacing=4):
                ui.Label("Instancing", width=80,
                         tooltip="How scatter is authored in USD. Point Instancing = one "
                                 "shared, GPU-efficient instancer per asset (recommended). "
                                 "None = individual prims (heavier, but each is separately "
                                 "editable).")
                # ComboBox option order matches the index mapping below.
                combo = ui.ComboBox(
                    1 if self._values["instancing_mode"] == POINT_INSTANCING else 0,
                    INSTANCING_NONE,
                    POINT_INSTANCING,
                )
                combo.model.add_item_changed_fn(self._on_instancing_changed)
                self._widgets["instancing_mode"] = combo

            with ui.HStack(height=0, spacing=4):
                ui.Label("Max instances / stroke", width=150,
                         tooltip="Safety cap on how many instances a single "
                                 "stroke can author (prevents runaway strokes).")
                max_inst = ui.IntField(width=80)
                max_inst.model.set_value(int(self._values["max_instances_per_stroke"]))
                max_inst.model.add_value_changed_fn(
                    lambda m: self.set_max_instances_per_stroke(m.get_value_as_int())
                )
                self._widgets["max_instances_per_stroke"] = max_inst

            ui.Separator(height=4)
            ui.Label("Brush Assets", height=0)
            ui.Label(
                "Select prims in the viewport / Stage Manager, then add them.",
                height=0,
            )
            with ui.HStack(height=0, spacing=4):
                self._widgets["add_selected_btn"] = ui.Button(
                    "Add Selected Prim(s)",
                    tooltip="Add the prims currently selected in the viewport / Stage "
                            "Manager to the brush palette.",
                    clicked_fn=self._on_add_selected_clicked,
                )
                self._widgets["discover_btn"] = ui.Button(
                    "Discover In Stage",
                    width=130,
                    tooltip="Scan the open stage for referenceable assets and add them "
                            "to the palette automatically.",
                    clicked_fn=self._on_discover_clicked,
                )
            self._widgets["browse_btn"] = ui.Button(
                "Add From File...",
                height=0,
                tooltip="Import one or more USD asset files from disk as palette entries.",
                clicked_fn=self._on_browse_clicked,
            )
            # Asset status / last selection message.
            self._asset_label = ui.Label(
                self._selected_asset_path or "(palette empty)", height=0
            )

            ui.Label("Palette", height=0)
            with ui.HStack(height=0, spacing=4):
                self._widgets["select_all_btn"] = ui.Button(
                    "Select All",
                    width=90,
                    tooltip="Enable every asset in the palette.",
                    clicked_fn=lambda: self.select_all_assets(),
                )
                self._widgets["deselect_all_btn"] = ui.Button(
                    "Deselect All",
                    width=90,
                    tooltip="Disable every asset in the palette (none get painted).",
                    clicked_fn=lambda: self.deselect_all_assets(),
                )
                self._widgets["add_separator_btn"] = ui.Button(
                    "Add Separator",
                    width=110,
                    tooltip="Insert a named divider row to group the palette "
                            "(e.g. Rocks, Grass). Separators are never painted.",
                    clicked_fn=lambda: self.add_palette_separator("Group"),
                )
                ui.Spacer()
            self._palette_container = ui.VStack(spacing=2)
            self._rebuild_palette_view()

            ui.Separator(height=4)
            ui.Label("Brush Presets", height=0)
            ui.Label("Save the current settings + palette as a reusable preset.", height=0)
            with ui.HStack(height=0, spacing=4):
                ui.Label("Name", width=44)
                self._preset_name_field = ui.StringField()
                self._widgets["preset_name"] = self._preset_name_field
                ui.Button("Save As", width=70, clicked_fn=self._on_preset_save_clicked)
            # Saved presets list (each row: name + Load + Delete).
            self._preset_container = ui.VStack(spacing=2)
            self._rebuild_preset_view()
            with ui.HStack(height=0, spacing=4):
                self._widgets["preset_export_btn"] = ui.Button(
                    "Export Presets...", clicked_fn=self._on_preset_export_clicked
                )
                self._widgets["preset_import_btn"] = ui.Button(
                    "Import Presets...", clicked_fn=self._on_preset_import_clicked
                )

            self._error_label = ui.Label("", height=0)

        # Apply the current enabled/disabled state to the freshly built widgets.
        self._sync_status_label()
        self._sync_enabled_state()
        # Reflect overlay state in any menu items built before this frame.
        self._refresh_menu_checks()

    def _build_float_row(
        self,
        label: str,
        field: str,
        lo: float,
        hi: float,
        setter: Callable[[float], bool],
        tooltip: str = "",
    ) -> None:  # pragma: no cover - requires a live Kit runtime
        with ui.HStack(height=0, spacing=4):
            ui.Label(label, width=120, tooltip=tooltip)
            widget = ui.FloatField(width=70)
            widget.model.set_value(float(self._values[field]))
            widget.model.add_value_changed_fn(
                lambda m: setter(m.get_value_as_float())
            )
            self._widgets[field] = widget

    def _on_instancing_changed(self, model, *_args) -> None:  # pragma: no cover
        index = model.get_item_value_model().get_value_as_int()
        mode = POINT_INSTANCING if index == 1 else INSTANCING_NONE
        self.set_instancing_mode(mode)

    def _on_add_selected_clicked(self, *_args) -> None:  # pragma: no cover - UI
        """Add the current stage selection to the palette and refresh the view."""
        self.add_selected_to_palette()

    def _on_discover_clicked(self, *_args) -> None:  # pragma: no cover - UI
        """Populate the palette from assets discovered in the stage."""
        self.discover_to_palette()

    def _on_browse_clicked(self, *_args) -> None:  # pragma: no cover - UI
        """Open the file picker (via the injected handler) to import USD files."""
        if self._browse_handler is None:
            self._asset_error = "file import is unavailable"
            self._sync_asset_label()
            return
        self._browse_handler()

    def _on_paint_toggled(self, value: bool) -> None:  # pragma: no cover - UI
        """Back-compat shim: enable/disable viewport Paint Mode."""
        self.apply_paint_mode(bool(value))

    def _on_continuous_toggled(self, value: bool) -> None:  # pragma: no cover - UI
        """Back-compat shim: switch between stamp and continuous painting."""
        self.apply_continuous(bool(value))

    def _on_erase_toggled(self, value: bool) -> None:  # pragma: no cover - UI
        """Back-compat shim: enable/disable erase mode (left-drag removes)."""
        self.apply_erase(bool(value))

    def _on_drag_spacing_changed(self, value: float) -> None:  # pragma: no cover - UI
        """Back-compat shim: push the continuous drag spacing (x radius)."""
        self.apply_drag_spacing(float(value))

    def _rebuild_palette_view(self) -> None:  # pragma: no cover - requires UI
        if not HAS_OMNI_UI or self._palette_container is None:
            return
        self._palette_container.clear()
        with self._palette_container:
            # Prefer the combined item list (assets + separators); fall back to
            # assets-only for a minimal/duck-typed palette without list_items.
            list_items = getattr(self._palette, "list_items", None) if self._palette else None
            if callable(list_items):
                items = list_items()
            else:
                items = [
                    ("asset", getattr(r, "prim_path", str(r)), r, None)
                    for r in self.list_palette_assets()
                ]
            if not items:
                ui.Label("(palette empty - add assets or a separator above)", height=0)
                return
            for item in items:
                kind = item[0] if isinstance(item, tuple) else item.kind
                if kind == "separator":
                    key = item[1] if isinstance(item, tuple) else item.key
                    name = item[3] if isinstance(item, tuple) else item.name
                    self._build_separator_row(key, name or "")
                else:
                    ref = item[2] if isinstance(item, tuple) else item.ref
                    self._build_asset_row(ref)

    def _build_separator_row(self, sep_id: str, name: str) -> None:  # pragma: no cover - UI
        """Render a named divider row with rename + reorder + remove controls."""
        with ui.HStack(height=0, spacing=4):
            ui.Label("--", width=18, tooltip="Group separator (never painted)")
            name_field = ui.StringField(tooltip="Separator label")
            name_field.model.set_value(str(name))
            # Rename on commit (end-edit) so the field keeps focus while typing.
            add_end_edit = getattr(name_field.model, "add_end_edit_fn", None)
            if callable(add_end_edit):
                add_end_edit(
                    lambda m, k=sep_id: self.rename_palette_separator(
                        k, m.get_value_as_string()
                    )
                )
            else:  # fallback if end-edit isn't available on this model
                name_field.model.add_value_changed_fn(
                    lambda m, k=sep_id: self.rename_palette_separator(
                        k, m.get_value_as_string()
                    )
                )
            ui.Button(
                "^",
                width=22,
                tooltip="Move up (earlier in the palette order)",
                clicked_fn=lambda k=sep_id: self.move_palette_item(k, -1),
            )
            ui.Button(
                "v",
                width=22,
                tooltip="Move down (later in the palette order)",
                clicked_fn=lambda k=sep_id: self.move_palette_item(k, 1),
            )
            ui.Button(
                "X",
                width=24,
                tooltip="Remove this separator",
                clicked_fn=lambda k=sep_id: self.remove_palette_separator(k),
            )

    def _build_asset_row(self, ref: object) -> None:  # pragma: no cover - UI
        """Render one asset palette row (enable / weight / reorder / remove)."""
        prim_path = getattr(ref, "prim_path", str(ref))
        weight = getattr(ref, "weight", 1.0)
        a_smin = getattr(ref, "scale_min", None)
        a_smax = getattr(ref, "scale_max", None)
        enabled = True
        if self._palette is not None:
            is_en = getattr(self._palette, "is_enabled", None)
            if callable(is_en):
                enabled = bool(is_en(prim_path))
        short = str(prim_path).rstrip("/").rsplit("/", 1)[-1] or str(prim_path)
        with ui.HStack(height=0, spacing=4):
            cb = ui.CheckBox(width=18)
            cb.model.set_value(bool(enabled))
            cb.model.add_value_changed_fn(
                lambda m, p=prim_path: self._on_asset_enabled(p, m.get_value_as_bool())
            )
            ui.Label(short, tooltip=str(prim_path))
            ui.Label("w", width=10,
                     tooltip="Brush weight: higher = more clumps per "
                             "stamp (weight 2 fills twice as many slots "
                             "as weight 1).")
            w_field = ui.FloatField(width=40,
                                    tooltip="Brush weight (clumps-per-stamp share)")
            w_field.model.set_value(float(weight))
            w_field.model.add_value_changed_fn(
                lambda m, p=prim_path: self._on_asset_weight_changed(
                    p, m.get_value_as_float()
                )
            )
            ui.Button(
                "^",
                width=22,
                tooltip="Move up (earlier in the palette order)",
                clicked_fn=lambda p=prim_path: self.move_palette_item(p, -1),
            )
            ui.Button(
                "v",
                width=22,
                tooltip="Move down (later in the palette order)",
                clicked_fn=lambda p=prim_path: self.move_palette_item(p, 1),
            )
            ui.Button(
                "X",
                width=24,
                tooltip="Remove from palette",
                clicked_fn=lambda p=prim_path: self.remove_palette_asset(p),
            )
        if self._per_asset_scale:
            # Default the fields to the asset's override, else the global
            # scale range, so toggling on starts from a sensible value.
            dmin = float(a_smin) if a_smin is not None else float(self._values["scale_min"])
            dmax = float(a_smax) if a_smax is not None else float(self._values["scale_max"])
            with ui.HStack(height=0, spacing=4):
                ui.Label("  scale", width=60)
                smin_f = ui.FloatField(width=64)
                smin_f.model.set_value(dmin)
                smax_f = ui.FloatField(width=64)
                smax_f.model.set_value(dmax)
                smin_f.model.add_value_changed_fn(
                    lambda m, p=prim_path, hi=smax_f: self._on_asset_scale_changed(
                        p, m.get_value_as_float(), hi.model.get_value_as_float()
                    )
                )
                smax_f.model.add_value_changed_fn(
                    lambda m, p=prim_path, lo=smin_f: self._on_asset_scale_changed(
                        p, lo.model.get_value_as_float(), m.get_value_as_float()
                    )
                )

    def _on_asset_scale_changed(self, prim_path: str, smin: float, smax: float) -> None:  # pragma: no cover - UI
        """Apply a per-asset scale override from the palette row fields."""
        if smin <= 0 or smin > smax:
            return  # ignore invalid; the field retains its shown value
        self.set_palette_asset_scale(prim_path, float(smin), float(smax))

    def _on_asset_weight_changed(self, prim_path: str, weight: float) -> None:  # pragma: no cover - UI
        """Apply a per-asset brush weight from the palette row field.

        Updates the weight in place (preserving any per-asset scale) WITHOUT
        rebuilding the palette view, so the field keeps focus while typing.
        Non-positive values are ignored (the field retains its shown value);
        the change is persisted via the palette-changed hook.
        """
        if weight <= 0 or self._palette is None:
            return  # ignore invalid; AssetRef requires weight > 0
        try:
            self._palette.add_asset(prim_path, float(weight))
        except Exception:  # noqa: BLE001 - bad value retains prior weight
            return
        self._notify_palette_changed()

    def _rebuild_preset_view(self) -> None:  # pragma: no cover - requires UI
        """Rebuild the saved-presets list (each row: name + Load + Delete)."""
        if not HAS_OMNI_UI or self._preset_container is None:
            return
        self._preset_container.clear()
        with self._preset_container:
            names = self.list_presets()
            if not names:
                ui.Label("(no saved presets)", height=0)
                return
            for name in names:
                with ui.HStack(height=0, spacing=4):
                    ui.Label(name, tooltip="Brush preset")
                    ui.Button("Load", width=56, clicked_fn=lambda n=name: self._on_preset_load_clicked(n))
                    ui.Button("X", width=24, tooltip="Delete preset",
                              clicked_fn=lambda n=name: self.delete_preset(n))

    def _on_preset_save_clicked(self, *_a) -> None:  # pragma: no cover - UI
        name = ""
        if self._preset_name_field is not None:
            try:
                name = self._preset_name_field.model.get_value_as_string()
            except Exception:  # noqa: BLE001
                name = ""
        self.save_preset(name)

    def _on_preset_load_clicked(self, name: str) -> None:  # pragma: no cover - UI
        self.load_preset(name)

    def _on_preset_delete_clicked(self, name: str) -> None:  # pragma: no cover - UI
        self.delete_preset(name)

    def _on_preset_export_clicked(self, *_a) -> None:  # pragma: no cover - UI
        if self._preset_save_picker is not None:
            self._preset_save_picker()
        else:
            self._asset_error = "preset export is unavailable"
            self._sync_asset_label()

    def _on_preset_import_clicked(self, *_a) -> None:  # pragma: no cover - UI
        if self._preset_open_picker is not None:
            self._preset_open_picker()
        else:
            self._asset_error = "preset import is unavailable"
            self._sync_asset_label()

    def _on_asset_enabled(self, prim_path: str, on: bool) -> None:  # pragma: no cover - UI
        """Toggle whether a palette asset participates in a brush stroke."""
        if self._palette is not None:
            enable = getattr(self._palette, "enable_asset", None)
            if callable(enable):
                enable(prim_path, bool(on))
        self._notify_palette_changed()

    def _sync_asset_label(self) -> None:  # pragma: no cover - requires UI
        if HAS_OMNI_UI and self._asset_label is not None:
            count = len(self.list_palette_assets())
            if self._asset_error:
                self._asset_label.text = self._asset_error
            elif count:
                self._asset_label.text = f"{count} asset(s) in palette"
            else:
                self._asset_label.text = "(palette empty)"

    def _sync_status_label(self) -> None:  # pragma: no cover - requires UI
        """Push the current status message into the status label, if built."""
        if HAS_OMNI_UI and self._status_label is not None:
            self._status_label.text = self._status_message

    def _sync_enabled_state(self) -> None:  # pragma: no cover - requires UI
        """Apply the enabled/disabled state to every built control widget.

        Greys out (``enabled = False``) all input widgets while the tool is
        disabled. No-op without a UI so the state can be toggled in tests.
        """
        if not HAS_OMNI_UI:
            return
        for widget in self._widgets.values():
            if widget is not None and hasattr(widget, "enabled"):
                try:
                    widget.enabled = self._enabled
                except Exception:  # noqa: BLE001 - never fail on a UI quirk
                    pass
        if self._palette_container is not None and hasattr(self._palette_container, "enabled"):
            try:
                self._palette_container.enabled = self._enabled
            except Exception:  # noqa: BLE001
                pass

    def _sync_widgets_to_values(self) -> None:  # pragma: no cover - requires UI
        """Push the last valid values back into widgets after a rejection.

        A rejected control change leaves the widget showing the bad value; this
        restores it to the retained valid value so the UI reflects model state.
        """
        if not HAS_OMNI_UI:
            return
        if self._error_label is not None:
            self._error_label.text = self._error or ""
        for field in ("radius", "density", "scale_min", "scale_max", "yaw_jitter",
                      "position_jitter", "normal_blend"):
            widget = self._widgets.get(field)
            if widget is not None:
                widget.model.set_value(float(self._values[field]))
        seed_widget = self._widgets.get("seed")
        if seed_widget is not None:
            seed_widget.model.set_value(int(self._values["seed"]))
        max_inst_widget = self._widgets.get("max_instances_per_stroke")
        if max_inst_widget is not None:
            max_inst_widget.model.set_value(int(self._values["max_instances_per_stroke"]))
