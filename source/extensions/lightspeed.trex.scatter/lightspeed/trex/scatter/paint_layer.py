"""Viewport paint interaction + brush gizmo for the scatter brush.

This module bridges *viewport mouse input* to the ``ScatterBrush`` stroke
lifecycle so a modder can paint ground cover directly onto rendered meshes, and
draws a ground-projected brush ring (like a typical paint tool) under the cursor.

Why a viewport *layer* (not a manipulator/scene):
    The toolkit's ``ViewportSceneLayer`` only instantiates ``omni.ui.scene``
    scenes from a hard-coded allowlist, so a third-party scene cannot be added
    to the StageCraft viewport. Viewport *layers* (``RegisterViewportLayer``)
    have **no** allowlist, so we register a layer that overlays the viewport
    with (a) an ``sc.SceneView`` that draws the brush ring and (b) a transparent
    rectangle that captures the mouse while Paint Mode is active.

Threading (important):
    RTX picking (``viewport_api_request_query_hdremix``) returns the world
    position under a pixel via a callback that runs on a **worker thread**.
    Authoring USD from a worker thread trips Kit's asyncio ("no current event
    loop in thread ..."). So the pick callback only *stores* the result; the
    actual authoring and gizmo update happen on the **main thread** in the app
    update loop.

Paint Mode:
    Toggled from the brush panel. While ON, the overlay captures the mouse, the
    brush ring follows the cursor, and left-drag paints (camera nav suspended).
    While OFF, the overlay is hidden and navigation works normally.
"""

from __future__ import annotations

import logging
import math
import weakref
from typing import Callable, Optional, Tuple

try:  # pragma: no cover - import guard exercised only by environment
    import carb  # type: ignore
    import carb.input  # type: ignore

    HAS_CARB = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    carb = None  # type: ignore
    HAS_CARB = False

try:  # pragma: no cover - import guard exercised only by environment
    import omni.appwindow  # type: ignore
    import omni.kit.app  # type: ignore
    import omni.ui as ui  # type: ignore
    from omni.ui import color as _ui_color  # type: ignore
    from omni.ui import scene as sc  # type: ignore

    HAS_OMNI = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    ui = None  # type: ignore
    sc = None  # type: ignore
    _ui_color = None  # type: ignore
    HAS_OMNI = False

__all__ = [
    "PAINT_LAYER_ID",
    "PaintSession",
    "get_paint_session",
    "register_paint_layer",
    "unregister_paint_layer",
]

_LOGGER = logging.getLogger(__name__)

PAINT_LAYER_ID = "lightspeed.trex.scatter.PaintLayer"

# Brush ring appearance (omni.ui.scene colors are 0xAABBGGRR / ABGR ints).
# Nvidia green (#76B900 -> R=0x76 G=0xB9 B=0x00). Drawn as a thin transparent
# ring OUTLINE (not a filled disc) so it never washes out the terrain/hologram.
_RING_COLOR = 0x9900B976  # Nvidia green, ~0.6 alpha (paint)
_ERASE_RING_COLOR = 0x993232E6  # red, ~0.6 alpha (erase)
_RING_SEGMENTS = 64

# Ghost/blueprint preview appearance. The hologram is drawn as a translucent
# filled polygon mesh (like an engine placement proxy) with a brighter
# wireframe overlay so the silhouette reads against any background. Colors are
# RGBA floats in 0..1. Nvidia green #76B900 = (0.463, 0.725, 0.0).
_GHOST_FILL_RGBA = (0.463, 0.725, 0.0, 0.30)  # translucent Nvidia green fill
_GHOST_WIRE_RGBA = (0.463, 0.725, 0.0, 0.90)  # brighter Nvidia green edges
_GHOST_WIRE_THICKNESS = 1.0

# Instant "echo" of a just-committed stamp (Lever 3). Drawn the moment a stamp
# is placed, so the user gets zero-latency spatial confirmation while USD
# authoring + HdRemix population catch up underneath. Slightly more opaque than
# the hover ghost so a "placed" clump reads as more solid than a "will place
# here" preview. Echoes are double-buffered and auto-expire (see _ECHO_LINGER)
# once the real prim has had time to render.
_ECHO_FILL_RGBA = (0.463, 0.725, 0.0, 0.45)  # translucent Nvidia green fill
_ECHO_WIRE_RGBA = (0.463, 0.725, 0.0, 0.95)  # bright Nvidia green edges
# Per-buffer lifetime of the echo (seconds). An echo lives between 1x and 2x
# this (double-buffered swap), which comfortably covers the ~120ms flush + a
# few frames of HdRemix population. Kept just above _PAINT_FLUSH_INTERVAL.
_ECHO_LINGER = 0.18
# Safety cap on live echo markers so a dense/fast drag can't pile up unbounded
# hologram geometry in the overlay (the real prims show via the flush anyway).
_ECHO_MAX = 600
# Below this squared world distance a hover is treated as "not moved", so the
# ghost group is not rebuilt every pick when the cursor is effectively still.
_GHOST_MOVE_EPS2 = 1e-6
# Squared screen-pixel distance below which the cursor is treated as stationary.
# The RTX pick returns slightly different world positions every frame even for a
# still cursor; re-seeding the sampler on that noise makes the preview spin in
# place. Gating the rebuild on SCREEN movement keeps a still cursor's preview
# frozen (so it only changes when the user actually moves the mouse).
_GHOST_SCREEN_EPS2 = 4.0  # ~2 px

# Continuous painting: minimum cursor travel between stamps, as a fraction of
# the brush radius. A slow drag therefore spaces stamps out (frame-rate
# independent) instead of piling many onto one spot.
_CONTINUOUS_SPACING_FACTOR = 0.25

# Mid-stroke authoring flush cadence (seconds). While a stroke is active the
# overlay commits accumulated stamps at this interval so a continuous drag (or a
# held stamp) shows up progressively in the renderer instead of all-at-once on
# release. ~8 Hz: well below the ~33 Hz that made per-sample authoring recompose
# the capture stage to a crawl, but frequent enough to feel near-live now that
# the writer appends incrementally (O(added) per flush) instead of rebuilding.
_PAINT_FLUSH_INTERVAL = 0.12

# Shared carb settings: while Paint Mode is active, the viewport delegate routes
# the scroll wheel here (brush radius) instead of zooming the camera. The
# delegate accumulates wheel notches into ``_WHEEL_ACCUM_SETTING``; the overlay
# update loop consumes + resets it.
_PAINT_ACTIVE_SETTING = "/exts/lightspeed.trex.scatter/paint_active"
_WHEEL_ACCUM_SETTING = "/exts/lightspeed.trex.scatter/wheel_accum"


def _carb_log(message: str) -> None:
    """Log a paint milestone once, at info level.

    Kit bridges Python ``logging`` into its own log file, so these lines are
    already visible in-app. The carb mirror that used to sit here emitted every
    message a second time, and did so via ``log_warn`` -- dressing routine
    milestones up as warnings, which buries the real ones.
    """
    _LOGGER.info("Scatter paint: %s", message)


class PaintSession:
    """Shared state connecting the brush panel toggle to the viewport layer(s).

    The extension owns one instance (exposed module-globally so the per-viewport
    layer can reach it). The extension wires the stroke hooks + radius provider
    via :meth:`configure`; the panel toggles :meth:`set_active`; the layer calls
    :meth:`begin` / :meth:`sample` / :meth:`end` and reads :meth:`radius`.
    """

    def __init__(self) -> None:
        self._active: bool = False
        # Continuous painting (drag lays many stamps) vs default stamp mode
        # (one stamp per click). Default False = stamp.
        self._continuous: bool = False
        # Erase mode: while ON, left-drag removes scatter clumps under the brush
        # instead of painting (replaces the old right-drag erase). Default off.
        self._erase_mode: bool = False
        # Smart (scalpel) erase: gated behind erase mode -- when BOTH are on,
        # erasing removes only clumps of the palette's currently-enabled asset(s)
        # under the brush, leaving every other scattered asset untouched.
        self._smart_erase: bool = False
        # Continuous drag spacing (fraction of brush radius). Panel-tunable.
        self._continuous_spacing: float = _CONTINUOUS_SPACING_FACTOR
        self._begin: Optional[Callable[[], bool]] = None
        self._sample: Optional[Callable[[Tuple[float, float, float], str], None]] = None
        self._end: Optional[Callable[[], None]] = None
        self._erase_begin: Optional[Callable[[], bool]] = None
        self._erase_sample: Optional[Callable[[Tuple[float, float, float], str], None]] = None
        self._erase_end: Optional[Callable[[], None]] = None
        self._radius: Optional[Callable[[], float]] = None
        self._up: Optional[Callable[[], Tuple[float, float, float]]] = None
        # Ghost preview: returns the placements a stamp at (world_pos, prim_path)
        # WOULD author, without authoring (used to draw the blueprint preview).
        self._preview: Optional[Callable[[Tuple[float, float, float], str], list]] = None
        # Manual base-yaw control (Numpad rotate keys). ``_set_base_yaw`` pushes
        # the live offset to the sampler so preview + commit rotate together.
        self._set_base_yaw: Optional[Callable[[float], None]] = None
        self._base_yaw: float = 0.0
        # Asset footprint size lookup (world units) so ghosts match real bounds.
        self._asset_size: Optional[Callable[[str], Optional[float]]] = None
        # Asset polygon geometry lookup so the ghost is a real translucent
        # hologram of the object (not a generic box).
        self._asset_mesh: Optional[Callable[[str], object]] = None
        # Notified (with the new active state) whenever Paint Mode toggles, so
        # the extension can suppress/restore viewport selection. Any deactivation
        # path (panel toggle, reset, detach) fires this.
        self._active_changed_cb: Optional[Callable[[bool], None]] = None
        # Pushes a new brush radius back to the panel (scroll-to-resize).
        self._radius_setter: Optional[Callable[[float], None]] = None
        # Commits accumulated stamps mid-stroke (throttled by the overlay) so a
        # drag appears progressively instead of all-at-once on release.
        self._flush: Optional[Callable[[], None]] = None
        self._layers: "weakref.WeakSet" = weakref.WeakSet()

    def configure(
        self,
        begin: Callable[[], bool],
        sample: Callable[[Tuple[float, float, float], str], None],
        end: Callable[[], None],
        radius_provider: Optional[Callable[[], float]] = None,
        up_provider: Optional[Callable[[], Tuple[float, float, float]]] = None,
        erase_begin: Optional[Callable[[], bool]] = None,
        erase_sample: Optional[Callable[[Tuple[float, float, float], str], None]] = None,
        erase_end: Optional[Callable[[], None]] = None,
        preview: Optional[Callable[[Tuple[float, float, float], str], list]] = None,
        set_base_yaw: Optional[Callable[[float], None]] = None,
        asset_size: Optional[Callable[[str], Optional[float]]] = None,
        asset_mesh: Optional[Callable[[str], object]] = None,
        radius_setter: Optional[Callable[[float], None]] = None,
        flush: Optional[Callable[[], None]] = None,
    ) -> None:
        self._begin = begin
        self._sample = sample
        self._end = end
        self._radius = radius_provider
        self._up = up_provider
        self._erase_begin = erase_begin
        self._erase_sample = erase_sample
        self._erase_end = erase_end
        self._preview = preview
        self._set_base_yaw = set_base_yaw
        self._asset_size = asset_size
        self._asset_mesh = asset_mesh
        self._radius_setter = radius_setter
        self._flush = flush

    def set_active_changed_callback(self, cb: Optional[Callable[[bool], None]]) -> None:
        """Register a callback fired with the new active state on every toggle."""
        self._active_changed_cb = cb

    def reset(self) -> None:
        self.set_active(False)
        self._begin = self._sample = self._end = self._radius = self._up = None
        self._erase_begin = self._erase_sample = self._erase_end = None
        self._preview = self._set_base_yaw = self._asset_size = None
        self._asset_mesh = None
        self._flush = None
        self._base_yaw = 0.0

    @property
    def active(self) -> bool:
        return self._active

    @property
    def continuous(self) -> bool:
        return self._continuous

    def set_continuous(self, value: bool) -> None:
        self._continuous = bool(value)
        _carb_log(f"paint stamp mode {'CONTINUOUS' if self._continuous else 'STAMP'}")

    @property
    def erase_mode(self) -> bool:
        return self._erase_mode

    def set_erase(self, value: bool) -> None:
        self._erase_mode = bool(value)
        _carb_log(f"erase mode {'ON' if self._erase_mode else 'OFF'}")

    @property
    def smart_erase(self) -> bool:
        """Whether scalpel erase (selected-asset-only) is active."""
        return self._smart_erase

    def set_smart_erase(self, value: bool) -> None:
        self._smart_erase = bool(value)
        _carb_log(f"smart erase {'ON' if self._smart_erase else 'OFF'}")

    @property
    def continuous_spacing(self) -> float:
        return self._continuous_spacing

    def set_continuous_spacing(self, factor: float) -> None:
        """Set the continuous drag spacing as a fraction of the brush radius."""
        try:
            self._continuous_spacing = max(0.05, min(2.0, float(factor)))
        except (TypeError, ValueError):
            return
        _carb_log(f"drag spacing = {self._continuous_spacing:.2f} x radius")

    def set_active(self, value: bool) -> None:
        self._active = bool(value)
        _carb_log(f"paint mode {'ON' if self._active else 'OFF'}")
        if self._active_changed_cb is not None:
            try:
                self._active_changed_cb(self._active)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("paint: active-changed callback failed", exc_info=True)
        if not self._active:
            # Base yaw is a transient authoring aid: clear it when leaving Paint
            # Mode so the next session starts unrotated.
            self.reset_base_yaw()
        for layer in list(self._layers):
            try:
                layer.set_capture_enabled(self._active)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("paint: error toggling layer", exc_info=True)

    def _add_layer(self, layer: "_ScatterPaintLayer") -> None:
        self._layers.add(layer)
        layer.set_capture_enabled(self._active)

    def _remove_layer(self, layer: "_ScatterPaintLayer") -> None:
        self._layers.discard(layer)

    def begin(self) -> bool:
        if self._begin is None:
            return False
        try:
            return bool(self._begin())
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: begin hook failed")
            return False

    def sample(self, world_pos: Tuple[float, float, float], prim_path: str) -> list:
        """Commit one stamp; returns the placements authored (for the overlay echo)."""
        if self._sample is None:
            return []
        try:
            return self._sample(world_pos, prim_path) or []
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: sample hook failed")
            return []

    def end(self) -> None:
        if self._end is None:
            return
        try:
            self._end()
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: end hook failed")

    def flush(self) -> None:
        """Commit accumulated stamps mid-stroke (throttled by the overlay loop)."""
        if self._flush is None:
            return
        try:
            self._flush()
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: flush hook failed")

    @property
    def can_erase(self) -> bool:
        return self._erase_sample is not None

    def erase_begin(self) -> bool:
        if self._erase_begin is None:
            return False
        try:
            return bool(self._erase_begin())
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: erase begin hook failed")
            return False

    def erase_sample(self, world_pos: Tuple[float, float, float], prim_path: str) -> None:
        if self._erase_sample is None:
            return
        try:
            self._erase_sample(world_pos, prim_path)
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: erase sample hook failed")

    def erase_end(self) -> None:
        if self._erase_end is None:
            return
        try:
            self._erase_end()
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: erase end hook failed")

    def radius(self) -> float:
        if self._radius is None:
            return 1.0
        try:
            return max(0.001, float(self._radius()))
        except Exception:  # noqa: BLE001
            return 1.0

    def nudge_radius(self, steps: float) -> None:
        """Scale the brush radius by ~10% per scroll notch (scroll-to-resize)."""
        if self._radius_setter is None or not steps:
            return
        try:
            new_radius = self.radius() * (1.1 ** float(steps))
            self._radius_setter(new_radius)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("paint: nudge_radius failed", exc_info=True)

    @property
    def can_preview(self) -> bool:
        return self._preview is not None

    def preview(self, world_pos: Tuple[float, float, float], prim_path: str) -> list:
        """Return the ghost placements for a hover at ``world_pos`` (never authors)."""
        if self._preview is None:
            return []
        try:
            return list(self._preview(world_pos, prim_path) or [])
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: preview hook failed")
            return []

    def asset_size(self, prim_path: str) -> Optional[float]:
        """Return an asset's footprint size (world units), or ``None`` if unknown."""
        if self._asset_size is None:
            return None
        try:
            size = self._asset_size(prim_path)
        except Exception:  # noqa: BLE001
            return None
        try:
            return float(size) if size else None
        except (TypeError, ValueError):
            return None

    def asset_mesh(self, prim_path: str):
        """Return an asset's preview polygon geometry dict, or ``None``."""
        if self._asset_mesh is None:
            return None
        try:
            return self._asset_mesh(prim_path)
        except Exception:  # noqa: BLE001
            return None

    @property
    def base_yaw(self) -> float:
        return self._base_yaw

    def nudge_base_yaw(self, delta_degrees: float) -> float:
        """Adjust the manual base-yaw by ``delta_degrees`` and push it to the sampler.

        Returns the new base-yaw (degrees, wrapped to ``[0, 360)``). Used by the
        viewport rotate keys so the ghost preview spins before committing.
        """
        self._base_yaw = (self._base_yaw + float(delta_degrees)) % 360.0
        self._push_base_yaw()
        return self._base_yaw

    def reset_base_yaw(self) -> None:
        """Reset the manual base-yaw to zero and push it to the sampler."""
        self._base_yaw = 0.0
        self._push_base_yaw()

    def _push_base_yaw(self) -> None:
        if self._set_base_yaw is None:
            return
        try:
            self._set_base_yaw(self._base_yaw)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("paint: set_base_yaw hook failed", exc_info=True)

    def up(self) -> Tuple[float, float, float]:
        if self._up is None:
            return (0.0, 1.0, 0.0)
        try:
            v = self._up()
            return (float(v[0]), float(v[1]), float(v[2]))
        except Exception:  # noqa: BLE001
            return (0.0, 1.0, 0.0)


_PAINT_SESSION: Optional[PaintSession] = None


def get_paint_session() -> PaintSession:
    """Return the process-wide :class:`PaintSession`, creating it on first use."""
    global _PAINT_SESSION
    if _PAINT_SESSION is None:
        _PAINT_SESSION = PaintSession()
    return _PAINT_SESSION


def _get_mouse_screen_coords() -> Optional[Tuple[float, float]]:
    """Current mouse position in UI (screen) points, or ``None`` if unavailable."""
    if not (HAS_CARB and HAS_OMNI):
        return None
    try:  # pragma: no cover - requires the Kit runtime
        app_window = omni.appwindow.get_default_app_window()  # type: ignore[union-attr]
        iface = carb.input.acquire_input_interface()  # type: ignore[union-attr]
        dpi = ui.Workspace.get_dpi_scale() or 1.0
        px, py = iface.get_mouse_coords_pixel(app_window.get_mouse())
        return px / dpi, py / dpi
    except Exception:  # noqa: BLE001
        return None


def _flatten(matrix) -> list:
    """Flatten a ``Gf.Matrix4d`` into a 16-float row-major list for omni.ui.scene."""
    return [matrix[r][c] for r in range(4) for c in range(4)]


def _dist2(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Squared world distance between two points (cheap move test for ghosts)."""
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def _box_geometry(size: float):
    """Return (points, counts, indices) for a box proxy of side ``size``.

    Sits on the ground plane (local Z 0..size) centered in X/Y, used as the
    ghost hologram when an asset has no readable polygon geometry.
    """
    h = max(1e-4, float(size)) * 0.5
    z = max(1e-4, float(size))
    points = [
        (-h, -h, 0.0), (h, -h, 0.0), (h, h, 0.0), (-h, h, 0.0),
        (-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z),
    ]
    faces = [
        (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ]
    counts = [4] * len(faces)
    indices: list = []
    for f in faces:
        indices.extend(f)
    return points, counts, indices


def _ground_basis(normal):
    """Return (tangent, bitangent) spanning the plane perpendicular to ``normal``."""
    from pxr import Gf  # type: ignore

    n = Gf.Vec3d(normal).GetNormalized()
    ref = Gf.Vec3d(1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else Gf.Vec3d(0.0, 1.0, 0.0)
    t = ref - n * (ref * n)
    if t.GetLength() <= 1e-9:
        ref = Gf.Vec3d(0.0, 0.0, 1.0)
        t = ref - n * (ref * n)
    t = t.GetNormalized()
    b = Gf.Cross(n, t).GetNormalized()
    return t, b


class _ScatterPaintLayer:
    """Per-viewport overlay: brush-ring gizmo + mouse capture for painting."""

    def __init__(self, factory_args: dict) -> None:
        self._viewport_api = factory_args.get("viewport_api")
        self._session = get_paint_session()
        self._container = None
        self._overlay = None
        self._scene_view = None
        self._ring_transform = None
        self._ring_arc = None
        self._ghost_transform = None  # dedicated group for ghost-preview prims
        # Echo group(s): instant holograms of just-committed stamps. Double
        # buffered so a whole bucket can be cleared in O(1) once its echoes have
        # been superseded by the real prims (see _tick_echoes).
        self._echo_transforms = [None, None]
        self._echo_cur = 0
        self._echo_counts = [0, 0]
        self._echo_last_swap = 0.0
        self._view_change_sub = None
        # Ghost-preview state.
        self._ghost_last_pos: Optional[Tuple[float, float, float]] = None
        self._ghost_last_prim: str = ""
        self._ghost_last_screen: Optional[Tuple[float, float]] = None
        self._ghost_last_count: int = -1  # last drawn count (for diagnostic log)
        self._ghost_dirty = False  # force a rebuild (e.g. after a yaw nudge)
        self._kbd_sub = None  # carb keyboard event subscription (rotate keys)
        # Stroke / pick state.
        self._painting = False
        self._erasing = False
        self._last_flush_time = 0.0  # last mid-stroke authoring flush (monotonic)
        self._stamped = False  # stamp mode: whether this press already sampled
        # Continuous painting: world position of the last laid stamp, used to
        # distance-gate further stamps so a slow drag doesn't pile up.
        self._last_sample_pos: Optional[Tuple[float, float, float]] = None
        # Quick-click handling: if the mouse is released (stamp mode) before the
        # async pick has landed, keep the stroke open until the next pick stamps,
        # then end -- so a fast single click still paints one clump.
        self._stamp_then_end = False
        self._stamp_then_end_time = 0.0
        self._pick_in_flight = False
        self._pending_result: Optional[Tuple[Optional[Tuple[float, float, float]], str]] = None
        self._update_sub = None
        self._mouse: Optional[Tuple[float, float]] = None
        self._last_pick_time: float = 0.0
        # Stage up axis (set by the session's sample path via the extension; the
        # gizmo defaults to +Y until the first hit refines it).
        self._up = (0.0, 1.0, 0.0)

        self._build_ui()
        self._session._add_layer(self)

    # -- build ---------------------------------------------------------
    def _build_ui(self) -> None:
        if not HAS_OMNI:
            return
        # Our own ZStack inside the viewport's layer stack: SceneView (ring) at
        # the back, transparent mouse-capture rectangle on top.
        self._container = ui.ZStack()
        with self._container:
            try:
                self._scene_view = sc.SceneView(
                    aspect_ratio_policy=sc.AspectRatioPolicy.STRETCH
                )
                with self._scene_view.scene:
                    self._ring_transform = sc.Transform()
                    with self._ring_transform:
                        self._build_ring()
                    # Ghost-preview group: its own identity transform whose
                    # children (world-space wireframes) are cleared + rebuilt
                    # each hover pick (mirrors how the ring owns _ring_transform).
                    self._ghost_transform = sc.Transform()
                    # Echo groups: two identity transforms, each a disposable
                    # bucket of just-placed-stamp holograms (Lever 3). New echoes
                    # append to the current bucket; the stale bucket is cleared
                    # wholesale on the echo tick.
                    self._echo_transforms = [sc.Transform(), sc.Transform()]
                self._sync_scene_view()
                if hasattr(self._scene_view, "child_windows_input"):
                    self._scene_view.child_windows_input = False
            except Exception:  # noqa: BLE001 - gizmo is best-effort
                _LOGGER.exception("paint: failed to build brush ring")
                self._scene_view = None
                self._ring_transform = None

            self._overlay = ui.Rectangle(
                style={"background_color": 0x00000000},
                visible=self._session.active,
            )
            self._overlay.set_mouse_pressed_fn(self._on_mouse_pressed)
            self._overlay.set_mouse_released_fn(self._on_mouse_released)
            self._overlay.set_mouse_moved_fn(self._on_mouse_moved)

        # Hide the ring until we have a hover position.
        self._set_ring_visible(False)

    def _build_ring(self) -> None:
        # Unit circle in the XY plane (axis=2 -> normal +Z); the transform scales
        # it to the brush radius and orients it onto the ground. ``sector=False``
        # + ``wireframe=True`` draws just the ring OUTLINE (not a filled disc),
        # so it stays see-through and never washes out the terrain/hologram.
        self._ring_arc = sc.Arc(
            1.0, axis=2, begin=-math.pi, end=math.pi,
            color=_RING_COLOR, thickness=2.0, wireframe=True, sector=False,
        )

    def _set_ring_erase(self, erasing: bool) -> None:
        """Recolor the brush ring red while erasing, green while painting."""
        if getattr(self, "_ring_arc", None) is None:
            return
        try:
            self._ring_arc.color = _ERASE_RING_COLOR if erasing else _RING_COLOR
        except Exception:  # noqa: BLE001
            pass

    def _sync_scene_view(self) -> None:
        if self._viewport_api is None or self._scene_view is None:
            return
        if hasattr(self._viewport_api, "add_scene_view"):
            try:
                self._viewport_api.add_scene_view(self._scene_view)
                return
            except Exception:  # noqa: BLE001
                pass
        # Fallback: keep the SceneView camera in sync manually.
        try:
            self._view_change_sub = self._viewport_api.subscribe_to_view_change(
                self._on_view_change
            )
            self._on_view_change(self._viewport_api)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("paint: could not sync scene view", exc_info=True)

    def _on_view_change(self, viewport_api) -> None:
        if self._scene_view is None:
            return
        try:
            self._scene_view.view = _flatten(viewport_api.view)
            self._scene_view.projection = _flatten(viewport_api.projection)
        except Exception:  # noqa: BLE001
            pass

    # -- activation ----------------------------------------------------
    def set_capture_enabled(self, enabled: bool) -> None:
        if self._overlay is not None:
            self._overlay.visible = bool(enabled)
        if enabled:
            self._start_update_loop()
            self._subscribe_keyboard()
        else:
            self._stop_update_loop()
            self._unsubscribe_keyboard()
            self._set_ring_visible(False)
            self._clear_ghosts()
            self._clear_echoes()
            self._ghost_last_pos = None
            self._ghost_last_screen = None
            self._stamp_then_end = False
            if self._painting:
                self._painting = False
                self._session.end()
            if self._erasing:
                self._erasing = False
                self._session.erase_end()
                self._set_ring_erase(False)

    def _set_ring_visible(self, visible: bool) -> None:
        if self._scene_view is not None:
            try:
                self._scene_view.visible = bool(visible)
            except Exception:  # noqa: BLE001
                pass

    # -- mouse ---------------------------------------------------------
    def _on_mouse_pressed(self, x: float, y: float, button: int, modifier: int) -> None:
        if not self._session.active:
            return
        if button != 0:
            return  # only the left button drives paint/erase (erase via checkbox)
        if self._session.erase_mode and self._session.can_erase:
            # Erase mode (panel checkbox): left-drag removes scatter under the brush.
            if not self._session.erase_begin():
                return
            self._erasing = True
            self._set_ring_erase(True)
        else:
            # Paint.
            if not self._session.begin():
                _carb_log("stroke rejected at begin (empty palette / no stage?)")
                return
            self._painting = True
            self._stamped = False
            self._stamp_then_end = False
            self._last_sample_pos = None  # reset continuous spacing anchor
            self._last_flush_time = self._now()  # arm the mid-stroke flush throttle

    def _on_mouse_moved(self, x: float, y: float, *args) -> None:
        # Position is read from the global mouse each tick in the update loop;
        # this handler just guarantees responsiveness if the platform delivers
        # move events here.
        return

    def _on_mouse_released(self, x: float, y: float, button: int, modifier: int) -> None:
        if button != 0:
            return
        if self._erasing:
            self._erasing = False
            self._session.erase_end()
            self._set_ring_erase(False)
        elif self._painting:
            if (not self._session.continuous) and (not self._stamped):
                # Quick click: the async pick hasn't landed yet. Keep the
                # stroke open; the update loop will stamp the next pick and
                # then end (see _on_update). A timeout ends it if no pick
                # lands (e.g. clicked over empty space).
                self._stamp_then_end = True
                self._stamp_then_end_time = self._now()
            else:
                self._painting = False
                self._session.end()

    # -- update loop (main thread): pick (throttled) + author ----------
    def _start_update_loop(self) -> None:
        if self._update_sub is not None or not HAS_OMNI:
            return
        try:  # pragma: no cover - requires the Kit app loop
            stream = omni.kit.app.get_app().get_update_event_stream()  # type: ignore[union-attr]
            self._update_sub = stream.create_subscription_to_pop(
                self._on_update, name="lightspeed.trex.scatter paint loop"
            )
        except Exception:  # noqa: BLE001
            _LOGGER.exception("paint: could not start update loop")
            self._update_sub = None

    def _stop_update_loop(self) -> None:
        self._update_sub = None

    def _on_update(self, *_args) -> None:
        if not self._session.active:
            return
        # 0) Scroll-to-resize: the viewport delegate routes the wheel here (a
        #    carb-settings channel) instead of zooming while Paint Mode is on.
        if HAS_CARB:
            try:  # pragma: no cover - requires the carb runtime
                _settings = carb.settings.get_settings()  # type: ignore[union-attr]
                acc = _settings.get(_WHEEL_ACCUM_SETTING) or 0.0
                if acc:
                    _settings.set(_WHEEL_ACCUM_SETTING, 0.0)
                    self._session.nudge_radius(acc)
            except Exception:  # noqa: BLE001
                pass
        # 1) Consume the most recent completed pick on the MAIN thread (this is
        #    where authoring + gizmo updates happen -> correct event loop).
        result = self._pending_result
        if result is not None:
            self._pending_result = None
            position, prim_path = result
            if position is None:
                self._set_ring_visible(False)
                self._clear_ghosts()
            else:
                self._update_ring(position)
                self._set_ring_visible(True)
                if self._painting:
                    # Committing: hide the hover preview (the stamp lands now).
                    self._clear_ghosts()
                    if self._session.continuous:
                        # Lay evenly-spaced stamps along the path travelled since
                        # the last stamp, so spacing stays consistent regardless
                        # of pick rate / drag speed. Stamping only at each sparse
                        # async pick caused clumps + holes ("a few, then none,
                        # then one"); interpolating the segment fills the gaps.
                        gate = max(1e-4, self._session.radius() * self._session.continuous_spacing)
                        if self._last_sample_pos is None:
                            self._add_echoes(self._session.sample(position, prim_path))
                            self._last_sample_pos = position
                            self._stamped = True
                        else:
                            last = self._last_sample_pos
                            dx = position[0] - last[0]
                            dy = position[1] - last[1]
                            dz = position[2] - last[2]
                            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                            if dist >= gate:
                                n = min(64, int(dist / gate))  # cap pathological jumps
                                ux, uy, uz = dx / dist, dy / dist, dz / dist
                                for k in range(1, n + 1):
                                    step = gate * k
                                    self._add_echoes(self._session.sample(
                                        (last[0] + ux * step, last[1] + uy * step, last[2] + uz * step),
                                        prim_path,
                                    ))
                                # advance the anchor by the stamped distance (carry the remainder).
                                adv = gate * n
                                self._last_sample_pos = (last[0] + ux * adv, last[1] + uy * adv, last[2] + uz * adv)
                                self._stamped = True
                    elif not self._stamped:
                        # Stamp mode: commit at the EXACT position the frozen
                        # preview used, not the fresh (noisy) click pick -- the
                        # sampler seeds off the quantized position, so a tiny
                        # pick difference would re-roll the random layout and the
                        # stamp would land rotated differently than previewed.
                        # Using the previewed position makes commit == preview.
                        commit_pos, commit_prim = position, prim_path
                        if self._ghost_last_pos is not None:
                            commit_pos = self._ghost_last_pos
                            commit_prim = self._ghost_last_prim or prim_path
                        self._add_echoes(self._session.sample(commit_pos, commit_prim))
                        self._stamped = True
                        if self._stamp_then_end:
                            # Quick click committed -> end the stroke now.
                            self._stamp_then_end = False
                            self._painting = False
                            self._session.end()
                elif self._erasing:
                    self._clear_ghosts()
                    self._session.erase_sample(position, prim_path)
                else:
                    # Hovering: draw the ghost/blueprint preview of the next stamp.
                    self._update_ghosts(position, prim_path)
        # 1b) Mid-stroke authoring flush: while a paint stroke is active, commit
        #     the stamps accumulated so far at a fixed cadence so a continuous
        #     drag (or a held stamp) appears progressively in the renderer
        #     instead of all-at-once on mouse-up. Throttled by time and decoupled
        #     from pick arrival; the brush appends incrementally so each flush is
        #     cheap regardless of how much is already painted.
        # Mid-stroke authoring is gone: the stroke is one undoable command executed on
        # release. The overlay echo carries the feedback until then. The timer and
        # ``flush()`` call are retained deliberately -- ``flush()`` is now a documented no-op
        # and removing the call site would also remove the seam that any future
        # progressive-commit design would need.
        # 1c) Expire committed-stamp echoes once the real prims have rendered
        #     (runs every frame so echoes also drain after the stroke ends).
        self._tick_echoes(self._now())
        # Live yaw nudge (Numpad rotate): if the base yaw changed since the last
        # ghost build, rebuild at the last hover position so the preview spins
        # immediately, without waiting for the cursor to move.
        if (
            self._ghost_dirty
            and not self._painting
            and not self._erasing
            and self._ghost_last_pos is not None
        ):
            self._rebuild_ghosts(self._ghost_last_pos, self._ghost_last_prim)
        # Quick-click safety: if the mouse was released before any pick landed
        # and none arrives, end the stroke so it doesn't stay open.
        if self._stamp_then_end and (self._now() - self._stamp_then_end_time) > 1.0:
            self._stamp_then_end = False
            if self._painting:
                self._painting = False
                self._session.end()
        # 2) Issue the next pick if none is in flight, THROTTLED by time so we
        #    never flood the GPU with per-frame readbacks (that was the freeze).
        if self._pick_in_flight:
            # Self-heal a dropped pick callback (e.g. one issued just before a
            # modal file dialog opened never returns) so the ring can't freeze.
            if (self._now() - self._last_pick_time) > 0.6:
                self._pick_in_flight = False
        if not self._pick_in_flight:
            now = self._now()
            interval = 0.02 if (self._painting or self._erasing) else 0.05
            if (now - self._last_pick_time) >= interval:
                self._issue_pick()

    @staticmethod
    def _now() -> float:
        import time

        return time.monotonic()

    # -- picking -------------------------------------------------------
    def _issue_pick(self) -> None:
        if self._viewport_api is None or self._overlay is None:
            return
        coords = _get_mouse_screen_coords()
        if coords is None:
            return
        ndc = self._screen_to_ndc(coords)
        if ndc is None:
            return
        try:  # pragma: no cover - requires the Kit runtime
            pixel, valid = self._viewport_api.map_ndc_to_texture_pixel(ndc)
        except Exception:  # noqa: BLE001
            return
        if not valid:
            return
        try:  # pragma: no cover - requires hdremix
            from lightspeed.hydra.remix.core import (  # type: ignore
                RemixRequestQueryType,
                viewport_api_request_query_hdremix,
            )
        except ImportError:
            _carb_log("RTX picking unavailable (lightspeed.hydra.remix.core)")
            return
        self._pick_in_flight = True
        self._last_pick_time = self._now()
        try:  # pragma: no cover - requires the Kit runtime
            viewport_api_request_query_hdremix(
                carb.Uint2(int(pixel[0]), int(pixel[1])),  # type: ignore[union-attr]
                callback=self._on_pick_complete,
                request_query_type=RemixRequestQueryType.PATH_AND_WORLDPOS,
            )
        except Exception:  # noqa: BLE001
            self._pick_in_flight = False
            _LOGGER.exception("paint: pick request failed")

    def _on_pick_complete(self, prim_path: str, world_pos: object, _pixels: object) -> None:
        # Runs on a WORKER thread: only store the result; never author here.
        self._pick_in_flight = False
        if world_pos is None:
            self._pending_result = (None, "")
            return
        try:
            position = (float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
        except (TypeError, IndexError, ValueError):
            self._pending_result = (None, "")
            return
        self._pending_result = (position, prim_path or "")

    def _screen_to_ndc(self, coords: Tuple[float, float]) -> Optional[Tuple[float, float]]:
        rect = self._overlay
        try:
            width = float(rect.computed_width)
            height = float(rect.computed_height)
            ox = float(rect.screen_position_x)
            oy = float(rect.screen_position_y)
        except Exception:  # noqa: BLE001
            return None
        if width <= 0.0 or height <= 0.0:
            return None
        ndc_x = max(-1.0, min(1.0, -1.0 + 2.0 * ((coords[0] - ox) / width)))
        ndc_y = max(-1.0, min(1.0, 1.0 - 2.0 * ((coords[1] - oy) / height)))
        return ndc_x, ndc_y

    # -- gizmo ---------------------------------------------------------
    def set_up_axis(self, up: Tuple[float, float, float]) -> None:
        """Set the ground up axis used to orient the brush ring."""
        self._up = up

    def _update_ring(self, position: Tuple[float, float, float]) -> None:
        if self._ring_transform is None:
            return
        try:
            from pxr import Gf  # type: ignore

            r = self._session.radius()
            n = Gf.Vec3d(*self._session.up())
            t, b = _ground_basis(n)
            # Row-major affine: point' = x*r*t + y*r*b + z*n + position.
            m = Gf.Matrix4d(
                t[0] * r, t[1] * r, t[2] * r, 0.0,
                b[0] * r, b[1] * r, b[2] * r, 0.0,
                n[0], n[1], n[2], 0.0,
                position[0], position[1], position[2], 1.0,
            )
            self._ring_transform.transform = _flatten(m)
        except Exception:  # noqa: BLE001 - gizmo update must never break painting
            _LOGGER.debug("paint: ring update failed", exc_info=True)

    # -- ghost preview -------------------------------------------------
    def _update_ghosts(self, position: Tuple[float, float, float], prim_path: str) -> None:
        """Rebuild the ghost preview when the cursor moved (screen-space) or yaw changed.

        Gating on the SCREEN cursor position (not the noisy world pick) keeps the
        preview frozen while the cursor is held still -- otherwise per-frame pick
        jitter re-seeds the sampler and the holograms appear to spin in place.
        """
        if not self._session.can_preview:
            return
        screen = _get_mouse_screen_coords()
        if not self._ghost_dirty and screen is not None and self._ghost_last_screen is not None:
            dx = screen[0] - self._ghost_last_screen[0]
            dy = screen[1] - self._ghost_last_screen[1]
            if (dx * dx + dy * dy) <= _GHOST_SCREEN_EPS2:
                return  # cursor effectively stationary -> keep the frozen preview
        self._ghost_last_screen = screen
        self._rebuild_ghosts(position, prim_path)

    def _rebuild_ghosts(self, position: Tuple[float, float, float], prim_path: str) -> None:
        """Clear and rebuild the ghost group from the sampler's preview placements."""
        self._ghost_last_pos = position
        self._ghost_last_prim = prim_path or ""
        self._ghost_dirty = False
        self._clear_ghosts()
        if self._ghost_transform is None:
            return
        placements = self._session.preview(position, prim_path)
        # Diagnostic: surface how many ghosts we're drawing (and transitions to/
        # from zero) so a "nothing shows" report is debuggable from the Kit log.
        count = len(placements)
        if count != self._ghost_last_count:
            # Per-hover diagnostic, not a milestone: this fires as the cursor
            # moves across a surface, so at info level it drowned out the
            # stroke/mode transitions worth reading.
            _LOGGER.debug(
                "Scatter paint: ghost preview: %d placement(s) at %s",
                count,
                tuple(round(c, 2) for c in position),
            )
            self._ghost_last_count = count
        if not placements:
            return  # nothing enabled / off-surface -> no ghosts
        try:
            from pxr import Gf  # type: ignore
        except ImportError:
            return
        radius = self._session.radius()
        # Default footprint when an asset has no readable geometry/size: a
        # fraction of the brush radius so the proxy is always visible.
        default_size = max(0.25, 0.15 * radius)
        try:
            with self._ghost_transform:
                for placement in placements:
                    try:
                        self._build_ghost_marker(Gf, placement, default_size)
                    except Exception:  # noqa: BLE001 - one bad clump never breaks the rest
                        _LOGGER.debug("paint: ghost marker failed", exc_info=True)
                        continue
        except Exception:  # noqa: BLE001 - ghost build must never break the overlay
            _LOGGER.debug("paint: ghost rebuild failed", exc_info=True)

    def _build_ghost_marker(self, Gf, placement, default_size: float,
                            fill_rgba=_GHOST_FILL_RGBA, wire_rgba=_GHOST_WIRE_RGBA) -> None:
        """Draw one translucent hologram of the asset for a single placement.

        The asset's real polygon geometry (or a bbox proxy for heavy assets) is
        placed by the clump's scale/orientation/position via a single
        ``sc.Transform`` matrix -- no per-vertex Python -- and rendered as a
        translucent filled :class:`sc.PolygonMesh` plus a brighter wireframe
        overlay so the silhouette reads against any background. ``fill_rgba`` /
        ``wire_rgba`` let the same drawing serve the hover ghost and the
        committed-stamp echo with distinct tints.
        """
        mesh = self._session.asset_mesh(placement.asset.prim_path)
        if mesh and mesh.get("points") and mesh.get("indices"):
            points = mesh["points"]
            counts = mesh["counts"]
            indices = mesh["indices"]
        else:
            # Fallback proxy: a unit-ish cube sized to the default footprint.
            size = self._session.asset_size(placement.asset.prim_path) or default_size
            points, counts, indices = _box_geometry(size)

        # Build the clump's world matrix S * R * T (USD row-vector convention,
        # translation in the last row -- matches what _flatten expects).
        s = float(placement.scale)
        q = placement.orient
        qi = q.GetImaginary()
        quat = Gf.Quatd(float(q.GetReal()), Gf.Vec3d(float(qi[0]), float(qi[1]), float(qi[2])))
        t = placement.translate
        matrix = (
            Gf.Matrix4d().SetScale(Gf.Vec3d(s, s, s))
            * Gf.Matrix4d().SetRotate(quat)
            * Gf.Matrix4d().SetTranslate(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
        )

        fill = [_ui_color(*fill_rgba)] * len(indices)
        wire = [_ui_color(*wire_rgba)] * len(indices)
        with sc.Transform(transform=_flatten(matrix)):
            # Translucent solid hologram.
            sc.PolygonMesh(points, fill, counts, indices)
            # Brighter wireframe overlay for the silhouette/orientation read.
            sc.PolygonMesh(
                points, wire, counts, indices,
                wireframe=True, thicknesses=[_GHOST_WIRE_THICKNESS] * len(points),
            )

    def _clear_ghosts(self) -> None:
        """Remove all ghost-preview prims from the ghost group."""
        if self._ghost_transform is None:
            return
        try:
            self._ghost_transform.clear()
        except Exception:  # noqa: BLE001
            _LOGGER.debug("paint: ghost clear failed", exc_info=True)

    # -- committed-stamp echo (Lever 3) --------------------------------
    def _add_echoes(self, placements: list) -> None:
        """Draw instant holograms of just-committed stamps into the current bucket.

        Appends (never rebuilds) so a continuous drag stays O(added) per frame.
        Bounded by ``_ECHO_MAX`` so a dense/fast stroke can't pile up unbounded
        overlay geometry; the real prims still arrive via the authoring flush.
        """
        if not placements:
            return
        bucket = self._echo_transforms[self._echo_cur]
        if bucket is None:
            return
        if (self._echo_counts[0] + self._echo_counts[1]) >= _ECHO_MAX:
            return
        try:
            from pxr import Gf  # type: ignore
        except ImportError:
            return
        default_size = max(0.25, 0.15 * self._session.radius())
        try:
            with bucket:
                for placement in placements:
                    try:
                        self._build_ghost_marker(
                            Gf, placement, default_size,
                            fill_rgba=_ECHO_FILL_RGBA, wire_rgba=_ECHO_WIRE_RGBA,
                        )
                        self._echo_counts[self._echo_cur] += 1
                    except Exception:  # noqa: BLE001 - one bad echo never breaks the stroke
                        _LOGGER.debug("paint: echo marker failed", exc_info=True)
                        continue
        except Exception:  # noqa: BLE001 - echo must never break the overlay
            _LOGGER.debug("paint: echo add failed", exc_info=True)

    def _tick_echoes(self, now: float) -> None:
        """Expire echoes by clearing the stale double-buffer bucket on a cadence.

        Each bucket lives between 1x and 2x ``_ECHO_LINGER`` -- long enough for the real prim
        to render, short enough that the echo doesn't linger over the finished geometry. No-op
        when no echoes are alive.

        Echoes never expire *during* a stroke. The whole stroke is now authored as one
        undoable command on release, so no real geometry exists until then; expiring on the
        old ~120 ms cadence would make painted stamps visibly disappear part-way through a
        drag and only reappear on mouse-up. While painting, the echo *is* the feedback.
        """
        if self._echo_counts[0] == 0 and self._echo_counts[1] == 0:
            return
        if self._painting:
            return
        if (now - self._echo_last_swap) < _ECHO_LINGER:
            return
        other = 1 - self._echo_cur
        bucket = self._echo_transforms[other]
        if bucket is not None:
            try:
                bucket.clear()
            except Exception:  # noqa: BLE001
                _LOGGER.debug("paint: echo bucket clear failed", exc_info=True)
        self._echo_counts[other] = 0
        self._echo_cur = other
        self._echo_last_swap = now

    def _clear_echoes(self) -> None:
        """Drop every live echo (leaving paint mode / detach / destroy)."""
        for i, bucket in enumerate(self._echo_transforms):
            if bucket is not None:
                try:
                    bucket.clear()
                except Exception:  # noqa: BLE001
                    _LOGGER.debug("paint: echo clear failed", exc_info=True)
            self._echo_counts[i] = 0

    # -- keyboard (rotate keys) ----------------------------------------
    def _subscribe_keyboard(self) -> None:
        """Subscribe to keyboard events for the Numpad rotate keys (paint-mode only)."""
        if self._kbd_sub is not None or not (HAS_CARB and HAS_OMNI):
            return
        try:  # pragma: no cover - requires the Kit runtime
            app_window = omni.appwindow.get_default_app_window()  # type: ignore[union-attr]
            keyboard = app_window.get_keyboard()
            iface = carb.input.acquire_input_interface()  # type: ignore[union-attr]
            self._kbd_sub = iface.subscribe_to_keyboard_events(
                keyboard, self._on_keyboard_event
            )
        except Exception:  # noqa: BLE001
            _LOGGER.debug("paint: could not subscribe to keyboard", exc_info=True)
            self._kbd_sub = None

    def _unsubscribe_keyboard(self) -> None:
        if self._kbd_sub is None:
            return
        try:  # pragma: no cover - requires the Kit runtime
            app_window = omni.appwindow.get_default_app_window()  # type: ignore[union-attr]
            keyboard = app_window.get_keyboard()
            iface = carb.input.acquire_input_interface()  # type: ignore[union-attr]
            iface.unsubscribe_to_keyboard_events(keyboard, self._kbd_sub)
        except Exception:  # noqa: BLE001
            pass
        self._kbd_sub = None

    def _on_keyboard_event(self, event) -> bool:
        """Numpad 4/6 nudge the manual base-yaw (Shift = 10 deg steps).

        Numpad 4 rotates the preview left (counter-clockwise), Numpad 6 right.
        The change spins the ghost preview live; the committed stamp uses the
        same offset, so it lands exactly as previewed. Returns ``True`` only for
        the keys we consume, so other shortcuts are unaffected.
        """
        if not self._session.active or not HAS_CARB:
            return False
        try:  # pragma: no cover - requires the Kit runtime
            event_type = event.type
            if event_type not in (
                carb.input.KeyboardEventType.KEY_PRESS,  # type: ignore[union-attr]
                carb.input.KeyboardEventType.KEY_REPEAT,  # type: ignore[union-attr]
            ):
                return False
            key = event.input
            shift = bool(
                event.modifiers & carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT  # type: ignore[union-attr]
            )
            step = 10.0 if shift else 1.0
            if key == carb.input.KeyboardInput.NUMPAD_4:  # type: ignore[union-attr]
                self._session.nudge_base_yaw(-step)
            elif key == carb.input.KeyboardInput.NUMPAD_6:  # type: ignore[union-attr]
                self._session.nudge_base_yaw(step)
            else:
                return False
            # Force the ghost to rebuild on the next update tick (main thread).
            self._ghost_dirty = True
            return True
        except Exception:  # noqa: BLE001 - input handling must never crash the app
            _LOGGER.debug("paint: keyboard event failed", exc_info=True)
            return False

    # -- viewport layer contract --------------------------------------
    @property
    def visible(self) -> bool:
        return True

    @property
    def categories(self):
        return ["scatter"]

    @property
    def name(self) -> str:
        return "ScatterPaint"

    def destroy(self) -> None:
        self._stop_update_loop()
        self._unsubscribe_keyboard()
        self._clear_ghosts()
        self._ghost_transform = None
        self._clear_echoes()
        self._echo_transforms = [None, None]
        self._ghost_last_pos = None
        self._stamp_then_end = False
        if self._painting:
            self._painting = False
            try:
                self._session.end()
            except Exception:  # noqa: BLE001
                pass
        if self._erasing:
            self._erasing = False
            try:
                self._session.erase_end()
            except Exception:  # noqa: BLE001
                pass
        try:
            self._session._remove_layer(self)
        except Exception:  # noqa: BLE001
            pass
        self._view_change_sub = None
        if self._overlay is not None:
            try:
                self._overlay.set_mouse_pressed_fn(None)
                self._overlay.set_mouse_released_fn(None)
            except Exception:  # noqa: BLE001
                pass
        self._overlay = None
        self._ring_transform = None
        self._scene_view = None
        self._container = None
        self._viewport_api = None


def _paint_layer_factory(factory_args: dict):
    try:
        return _ScatterPaintLayer(factory_args)
    except Exception:  # noqa: BLE001 - never break viewport construction
        _LOGGER.exception("paint: failed to build paint layer")
        return None


_REGISTERED = None


def register_paint_layer() -> bool:
    global _REGISTERED
    if _REGISTERED is not None:
        return True
    try:
        from omni.kit.viewport.registry import RegisterViewportLayer  # type: ignore
    except ImportError:
        _carb_log("RegisterViewportLayer unavailable; paint layer not registered")
        return False
    try:
        _REGISTERED = RegisterViewportLayer(_paint_layer_factory, PAINT_LAYER_ID)
        _carb_log("paint layer registered with the viewport")
        return True
    except Exception:  # noqa: BLE001
        _LOGGER.exception("paint: failed to register viewport layer")
        _REGISTERED = None
        return False


def unregister_paint_layer() -> None:
    global _REGISTERED
    _REGISTERED = None
