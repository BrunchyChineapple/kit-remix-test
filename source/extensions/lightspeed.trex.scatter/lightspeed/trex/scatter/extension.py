"""The ``omni.ext.IExt`` entry point that wires the scatter brush together.

``ScatterBrushExtension`` is the Kit lifecycle object the host instantiates when
the ``lightspeed.trex.scatter`` extension is enabled. ``on_startup`` constructs
and connects every component described in the design ("Example Usage" /
"Components") -- stage, ``AssetPalette``, ``ScatterLayerWriter``,
``PlacementSampler``, ``SceneRaycaster``, ``ScatterBrush``, ``BrushPanel`` and
``ViewportInputHandler`` -- registers the tool entry point, and opens the
``Brush_UI`` (Requirement 1.6). ``on_shutdown`` tears everything back down.

Defensive startup (Requirements 1.3 / 1.4)
    The whole wiring sequence is wrapped in ``try``/``except`` so a missing
    stage/viewport or an unresolved optional dependency aborts *this* extension's
    load gracefully -- it reports the problem and leaves the host StageCraft
    application running rather than crashing it. (Deeper, control-disabling
    error handling and stage-event re-enable belong to task 10.2; this entry
    point only needs to fail soft.)

Tool registration with fallback (Requirement 1.7)
    The extension first tries to register against a host tool/tab registration
    point. If none is available, it falls back to a self-provided ``omni.ui``
    window entry point and reports that the host registration point was
    unavailable -- exposed via :attr:`host_registration_available`.

Import guarding
    ``omni.ext``, ``omni.ui``, ``omni.usd`` and ``omni.kit.viewport.utility`` are
    all imported behind guards (mirroring ``HAS_PXR`` / ``HAS_OMNI_UI`` used
    across the package), so this module stays importable -- and the wiring logic
    inspectable -- without the Kit runtime installed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
from typing import Callable, List, Optional

from .brush import ScatterBrush
from .input_handler import ViewportInputHandler
from .models import SurfaceHit
from .paint_layer import get_paint_session, register_paint_layer, unregister_paint_layer
from .palette import AssetPalette
from .panel import BrushPanel, combined_order, ordered_asset_items
from .raycaster import SceneRaycaster
from .sampler import PlacementSampler
from .surface import SurfaceSampler
from .writer import ScatterLayerError, ScatterLayerWriter, SCATTER_ROOT_PATH

try:  # pragma: no cover - import guard exercised only by environment
    import omni.ext  # type: ignore

    HAS_OMNI_EXT = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    omni = None  # type: ignore
    HAS_OMNI_EXT = False

try:  # pragma: no cover - import guard exercised only by environment
    import omni.ui as ui  # type: ignore

    HAS_OMNI_UI = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    ui = None  # type: ignore
    HAS_OMNI_UI = False

try:  # pragma: no cover - import guard exercised only by environment
    import omni.usd  # type: ignore

    HAS_OMNI_USD = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    HAS_OMNI_USD = False

try:  # pragma: no cover - import guard exercised only by environment
    import omni.kit.app  # type: ignore

    HAS_OMNI_KIT_APP = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    HAS_OMNI_KIT_APP = False

try:  # pragma: no cover - import guard exercised only by environment
    import carb  # type: ignore

    HAS_CARB = True
except ImportError:  # pragma: no cover - exercised only without the Kit runtime
    HAS_CARB = False

__all__ = ["ScatterBrushExtension", "WINDOW_TITLE", "MENU_PATH", "SIDEBAR_ITEM_NAME"]

_LOGGER = logging.getLogger(__name__)

# Title of the self-provided window and the host menu entry.
WINDOW_TITLE = "Scatter Brush"
# Host menu location used when a menu-based registration point is available.
MENU_PATH = "Tools"
# Sidebar item name. Doubles as the omni.ui style selector for the icon
# (``Image::ScatterBrush``), matching how the toolkit styles its own sidebar
# items (e.g. ``Image::Modding``) in lightspeed.trex.app.style.
SIDEBAR_ITEM_NAME = "ScatterBrush"
# Group label the sidebar item appears under in the StageCraft left bar.
SIDEBAR_GROUP = "Tools"

# Message shown in the panel while the tool is disabled because no stage (and
# therefore no viewport target) is available (design "Scenario: No active stage
# or viewport"). The tool re-enables automatically when a stage opens.
NO_STAGE_MESSAGE = "Open a stage to use the scatter brush."

# Patterns to resolve the captured mesh scope a painted instance should live
# under, from a picked/selected prim path (Remix capture layout).
_MESH_RE = re.compile(r"(/RootNode/meshes/mesh_[0-9A-Fa-f]+)")
_INST_RE = re.compile(r"(/RootNode/instances/inst_[0-9A-Fa-f]+(?:_\d+)?)")
_INST_HASH_RE = re.compile(r"/instances/inst_([0-9A-Fa-f]+)")


class _DependencyError(RuntimeError):
    """An extension dependency could not be resolved at load time.

    Raised when a declared dependency (e.g. the viewport utility extension or
    the ``pxr`` USD libraries) fails to import while wiring the brush. The
    extension catches it in :meth:`ScatterBrushExtension.on_startup`, reports the
    unresolved dependency, and aborts *its own* load without crashing the host
    StageCraft application (Requirement 1.4).
    """


def _make_writer(stage: object, mod_layer: object) -> ScatterLayerWriter:
    """Construct the scatter-layer writer.

    Factored into a module function so the wiring is easy to follow and so tests
    can monkeypatch writer construction with a fake (the real writer needs the
    ``pxr`` USD runtime).
    """
    return ScatterLayerWriter(stage, mod_layer)  # type: ignore[arg-type]


def _get_stage() -> object:
    """Return the active USD stage from the ``omni.usd`` context, or ``None``.

    Isolated as a module function so the wiring is easy to follow and so a test
    or a host integration can monkeypatch stage resolution without a live Kit
    runtime.
    """
    if not HAS_OMNI_USD:
        return None
    context = omni.usd.get_context()  # type: ignore[union-attr]
    if context is None:
        return None
    return context.get_stage()


def _get_selected_prim_paths() -> List[str]:
    """Return the prim paths currently selected in the active USD context.

    Backs the panel's "Add Selected Prim(s)" action so a modder can register
    what they picked in the viewport / Stage Manager as scatter brush assets.
    Guarded so it is a harmless ``[]`` when the Kit runtime / selection is
    unavailable (e.g. offline tests).
    """
    if not HAS_OMNI_USD:
        return []
    context = omni.usd.get_context()  # type: ignore[union-attr]
    if context is None:
        return []
    selection = context.get_selection()
    if selection is None:
        return []
    try:
        return list(selection.get_selected_prim_paths() or [])
    except Exception:  # noqa: BLE001 - selection read must not raise
        return []


def _get_active_viewport() -> object:
    """Return a viewport API for the active Trex viewport, or ``None``.

    The stock ``omni.kit.viewport.utility.get_active_viewport`` returns ``None``
    inside the RTX Remix Toolkit -- Trex manages its own viewport instances per
    USD context -- so we prefer Trex's own accessors:

    1. ``lightspeed.trex.viewports.shared.widget.get_active_viewport()`` and its
       ``.viewport_api`` (the active viewport across contexts).
    2. ``get_viewport_api(context_name)`` for the current Trex context, then the
       default/StageCraft context (``""``), since ``is_active()`` may be ``False``
       until a viewport-change event has fired.

    Falls back to the stock utility last. Returns ``None`` when none resolve
    (the caller then keeps the tool disabled and retries on stage open / show).
    """
    trex_active = None
    trex_api = None
    try:  # pragma: no cover - requires the toolkit viewport extension
        from lightspeed.trex.viewports.shared.widget import (  # type: ignore
            get_active_viewport as trex_active,
            get_viewport_api as trex_api,
        )
    except ImportError:
        pass

    # 1) Active Trex viewport -> its ViewportAPI.
    if trex_active is not None:
        try:  # pragma: no cover - requires a live viewport
            vp = trex_active()
        except Exception:  # noqa: BLE001 - resolution must not raise
            vp = None
        if vp is not None:
            api = getattr(vp, "viewport_api", None)
            if api is not None:
                return api

    # 2) ViewportAPI by context name (current Trex context, then default "").
    if trex_api is not None:
        context_names: List[str] = []
        try:  # pragma: no cover - requires the contexts extension
            from lightspeed.trex.contexts import get_instance as _ctx_get  # type: ignore

            inst = _ctx_get()
            if inst is not None:
                try:
                    context_names.append(inst.get_current_context().value)
                except Exception:  # noqa: BLE001 - no current context set yet
                    pass
        except ImportError:
            pass
        if "" not in context_names:
            context_names.append("")
        for name in context_names:
            try:  # pragma: no cover - requires a live viewport
                api = trex_api(name)
            except Exception:  # noqa: BLE001
                api = None
            if api is not None:
                return api

    # 3) Stock fallback (works outside Trex / in plain Kit apps).
    from omni.kit.viewport.utility import get_active_viewport  # type: ignore

    return get_active_viewport()


def _resolve_mod_layer(stage: object) -> object:
    """Best-effort resolution of the mod/replacement layer to author into.

    Prefers the stage's current edit-target layer (the layer the host has made
    the active authoring target, which in an open RTX Remix project is the mod
    layer), falling back to the root layer. Returns ``None`` if neither can be
    resolved. Robust mod-layer validation (read-only / missing) is task 10.2;
    here we only need a sensible target so the writer can be constructed.
    """
    if stage is None:
        return None
    get_edit_target = getattr(stage, "GetEditTarget", None)
    if callable(get_edit_target):
        try:
            edit_target = get_edit_target()
            layer = edit_target.GetLayer() if edit_target is not None else None
        except Exception:  # pragma: no cover - defensive against host quirks
            layer = None
        get_session = getattr(stage, "GetSessionLayer", None)
        session = get_session() if callable(get_session) else None
        if layer is not None and layer is not session:
            return layer
    get_root = getattr(stage, "GetRootLayer", None)
    if callable(get_root):
        return get_root()
    return None


# Base class: subclass ``omni.ext.IExt`` when Kit is present so the host drives
# the lifecycle; fall back to ``object`` so the module imports (and the wiring
# can be inspected) without the Kit runtime.
_ExtBase = omni.ext.IExt if HAS_OMNI_EXT else object  # type: ignore[attr-defined]


class ScatterBrushExtension(_ExtBase):  # type: ignore[valid-type, misc]
    """Kit extension entry point that constructs and wires the scatter brush.

    The host calls :meth:`on_startup` when the extension is enabled and
    :meth:`on_shutdown` when it is disabled or the app exits.
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        # ``omni.ext.IExt.__init__`` takes no required args; forward defensively
        # so this works both as a real IExt subclass and as a plain object.
        try:
            super().__init__(*args, **kwargs)  # type: ignore[misc]
        except TypeError:  # pragma: no cover - object() takes no args
            super().__init__()

        self._ext_id: Optional[str] = None

        # Wired components (populated by on_startup).
        self._stage: object = None
        self._palette: Optional[AssetPalette] = None
        self._writer: Optional[ScatterLayerWriter] = None
        self._sampler: Optional[PlacementSampler] = None
        self._raycaster: Optional[SceneRaycaster] = None
        self._brush: Optional[ScatterBrush] = None
        self._panel: Optional[BrushPanel] = None
        self._input: Optional[ViewportInputHandler] = None
        self._viewport: object = None

        # Entry-point state.
        self._window: object = None
        self._ui_built: bool = False
        self._menu_items: Optional[List[object]] = None
        self._sidebar_sub: object = None
        self._app_ready_sub: object = None
        self._update_sub: object = None
        self._entry_registered: bool = False
        self._host_registration_available: bool = False
        self._started: bool = False
        self._startup_error: Optional[str] = None

        # Enable/disable + stage-event state (task 10.2). ``_enabled`` tracks
        # whether the brush is wired against a live stage/viewport;
        # ``_stage_event_sub`` holds the omni.usd stage-event subscription that
        # drives automatic re-enable on stage open.
        self._enabled: bool = False
        self._stage_event_sub: object = None

        # Viewport paint session (shared with the paint layer overlay).
        self._paint_session: object = None
        # Captured mesh scope the current paint stroke authors under.
        self._paint_target_mesh: Optional[str] = None
        # Inverse world transform of that mesh's captured instance (world->object).
        self._paint_target_inv = None
        # Per-target surface sampler (geometry-derived normals for slope
        # conforming). Rebuilt whenever the paint target mesh changes.
        self._surface_sampler = None
        # Scatter instance paths collected during an erase drag (removed on end).
        self._erase_pending: set = set()

    # ------------------------------------------------------------------
    # Public inspection (useful for task 10.2/10.3 and host integration)
    # ------------------------------------------------------------------
    @property
    def host_registration_available(self) -> bool:
        """Whether a host tool/tab registration point was found (Req 1.7)."""
        return self._host_registration_available

    @property
    def started(self) -> bool:
        """Whether startup wiring completed successfully."""
        return self._started

    @property
    def startup_error(self) -> Optional[str]:
        """The startup failure message, or ``None`` if startup succeeded."""
        return self._startup_error

    @property
    def enabled(self) -> bool:
        """Whether the brush is wired and active against a live stage/viewport.

        ``False`` while the tool is loaded but disabled (no stage/viewport yet);
        flips to ``True`` once a stage opens and the brush is wired (task 10.2).
        """
        return self._enabled

    @property
    def brush(self) -> Optional[ScatterBrush]:
        """The wired ``ScatterBrush`` (``None`` before startup / on failure)."""
        return self._brush

    @property
    def panel(self) -> Optional[BrushPanel]:
        """The wired ``BrushPanel`` (``None`` before startup / on failure)."""
        return self._panel

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def on_startup(self, ext_id: Optional[str] = None) -> None:
        """Load the extension, then wire the brush if a stage is available.

        The load is resilient (Requirements 1.3 / 1.4 and design "Scenario: No
        active stage or viewport"):

        * The panel and entry point are always created so the tool is visible.
        * If no stage/viewport is available yet, the extension stays loaded but
          *disabled* -- the panel shows "Open a stage to use the scatter brush"
          and a stage-event subscription re-enables it automatically when a
          stage opens.
        * If a declared dependency cannot be resolved (an import fails while
          wiring), the load is aborted, the unresolved dependency is reported
          via :attr:`startup_error`, and the host is *not* crashed.
        """
        self._ext_id = ext_id
        self._startup_error = None
        self._report(f"on_startup begin (ext_id={ext_id})")

        # Register the undoable commands before anything can paint. Deliberately outside the
        # phase-1 try below: a stroke that cannot execute its command would author nothing, so
        # failing to register is worth reporting rather than silently degrading to no undo.
        try:
            from . import commands as _scatter_commands

            _scatter_commands.register()
            self._report("registered scatter commands")
        except Exception as exc:  # noqa: BLE001 - never crash the host on load
            self._report(f"could not register scatter commands: {exc}")

        # --- Phase 1 (critical): panel + entry-point registration ----------
        # These are cheap and MUST NOT be rolled back by any later failure --
        # otherwise the extension "loads" but registers no visible surface
        # (the symptom that blocked this tool). The window UI is built lazily
        # on first show, so omni.ui construction can't break registration.
        try:
            self._panel = BrushPanel(selection_provider=_get_selected_prim_paths)
            self._panel.on_settings_changed(self._forward_settings)
            self._panel.set_browse_handler(self._open_asset_file_picker)
            # Viewport painting: share a session with the overlay layer and let
            # the panel's "Paint Mode" toggle drive it; register the layer that
            # captures viewport mouse drags (idempotent, guarded internally).
            self._paint_session = get_paint_session()
            self._paint_session.configure(
                self.paint_begin,
                self.paint_sample,
                self.paint_end,
                radius_provider=self._current_radius,
                up_provider=self._current_up,
                erase_begin=self.erase_begin,
                erase_sample=self.erase_sample,
                erase_end=self.erase_end,
                preview=self.preview_placements,
                set_base_yaw=self._set_base_yaw,
                asset_size=self._asset_size,
                asset_mesh=self._asset_mesh,
                radius_setter=self._set_radius_value,
                flush=self.paint_flush,
            )
            self._panel.set_paint_toggle_handler(self._paint_session.set_active)
            self._paint_session.set_active_changed_callback(self._on_paint_active_changed)
            self._panel.set_continuous_toggle_handler(self._paint_session.set_continuous)
            self._panel.set_erase_toggle_handler(self._paint_session.set_erase)
            self._panel.set_smart_erase_toggle_handler(self._paint_session.set_smart_erase)
            self._panel.set_drag_spacing_handler(self._paint_session.set_continuous_spacing)
            self._panel.set_palette_changed_handler(self._save_prefs)
            # Preset export/import file pickers (JSON).
            set_preset_pickers = getattr(self._panel, "set_preset_pickers", None)
            if callable(set_preset_pickers):
                set_preset_pickers(
                    self._open_preset_export_picker, self._open_preset_import_picker
                )
            register_paint_layer()
            # Defer the actual sidebar/menu registration to app-ready (see
            # _register_entry_point); StageCraft builds its chrome after
            # extensions start, so registering earlier is dropped/hidden.
            self._register_entry_point()
        except Exception as exc:  # noqa: BLE001 - truly fatal: cannot surface UI
            self._startup_error = f"{type(exc).__name__}: {exc}"
            _LOGGER.exception(
                "Scatter brush extension %s failed to register: %s", ext_id, exc
            )
            if HAS_CARB:
                import traceback

                carb.log_error(  # type: ignore[union-attr]
                    "[lightspeed.trex.scatter] aborted registration:\n"
                    + traceback.format_exc()
                )
            self._teardown()
            return

        # --- Phase 2 (best-effort): wire against the live stage/viewport ----
        # A failure here leaves the tool registered but *disabled*; it never
        # unregisters the entry point or crashes the host (Req 1.3 / 1.4). The
        # stage-event subscription re-enables it when a stage opens.
        try:
            self._subscribe_stage_events()
            self._try_enable()
            # Reached only when wiring did not raise (including the normal
            # no-stage/no-viewport case, where _try_enable returns False without
            # raising): the tool is loaded and registered. A raised dependency
            # or unexpected error skips this, leaving ``started`` False so the
            # host can tell the load aborted (Requirement 1.4).
            self._started = True
        except _DependencyError as exc:
            self._startup_error = f"unresolved dependency: {exc}"
            _LOGGER.error(
                "Scatter brush extension %s disabled (dependency): %s",
                ext_id,
                self._startup_error,
            )
            if HAS_CARB:
                carb.log_error(  # type: ignore[union-attr]
                    f"[lightspeed.trex.scatter] disabled (dependency): {self._startup_error}"
                )
            self._enter_disabled_state(f"Scatter brush unavailable: {exc}")
        except Exception as exc:  # noqa: BLE001 - fail soft, never crash the host
            self._startup_error = f"{type(exc).__name__}: {exc}"
            _LOGGER.exception(
                "Scatter brush extension %s wiring error: %s", ext_id, exc
            )
            if HAS_CARB:
                import traceback

                carb.log_error(  # type: ignore[union-attr]
                    "[lightspeed.trex.scatter] wiring error (tool disabled):\n"
                    + traceback.format_exc()
                )
            self._enter_disabled_state(NO_STAGE_MESSAGE)

    def on_shutdown(self) -> None:
        """Detach input, destroy the panel/window, and release references."""
        self._teardown()
        # Unregister the commands so a disable/enable cycle does not double-register them.
        try:
            from . import commands as _scatter_commands

            _scatter_commands.unregister()
        except Exception as exc:  # noqa: BLE001 - teardown is best-effort
            self._report(f"could not unregister scatter commands: {exc}")
        self._started = False

    # ------------------------------------------------------------------
    # Enable / disable + stage-event recovery (task 10.2)
    # ------------------------------------------------------------------
    def _try_enable(self) -> bool:
        """Wire the brush against the current stage/viewport if both exist.

        Returns ``True`` when the brush became active. When no stage or viewport
        is available yet, enters the disabled state and returns ``False`` (the
        tool stays loaded and recovers on the next stage-open event). A missing
        or read-only mod layer (``ScatterLayerError``) also leaves the tool
        disabled with a clear message (Requirement 10.5), recovering when a
        writable mod layer is available.

        Raises:
            _DependencyError: if a declared dependency cannot be imported while
                resolving the viewport or wiring components (Requirement 1.4).
        """
        stage = _get_stage()
        if stage is None:
            self._report(
                f"_try_enable: no stage from omni.usd context "
                f"(HAS_OMNI_USD={HAS_OMNI_USD}); staying disabled"
            )
            self._enter_disabled_state(NO_STAGE_MESSAGE)
            return False

        try:
            viewport = _get_active_viewport()
        except ImportError as exc:
            raise _DependencyError(f"viewport extension unavailable: {exc}") from exc

        if viewport is None:
            self._report("_try_enable: get_active_viewport() returned None; staying disabled")
            self._enter_disabled_state(NO_STAGE_MESSAGE)
            return False

        self._report(f"_try_enable: resolved viewport {type(viewport).__name__}; wiring components")
        try:
            self._wire_components(stage, viewport)
        except ImportError as exc:
            raise _DependencyError(str(exc)) from exc
        except ScatterLayerError as exc:
            # No / read-only mod layer: stay loaded but disabled with the error,
            # recovering when a writable mod layer becomes available (Req 10.5).
            _LOGGER.warning("Scatter brush: %s", exc)
            self._report(f"_try_enable: ScatterLayerError -> disabled: {exc}")
            self._enter_disabled_state(str(exc))
            return False

        self._report("_try_enable: wired against live stage/viewport -> ENABLED")
        self._enter_enabled_state()
        return True

    def _enter_enabled_state(self) -> None:
        """Mark the tool enabled and clear the panel's disabled message."""
        self._enabled = True
        if self._panel is not None:
            set_enabled = getattr(self._panel, "set_enabled", None)
            if callable(set_enabled):
                set_enabled(True)
            set_status = getattr(self._panel, "set_status_message", None)
            if callable(set_status):
                set_status("")

    def _enter_disabled_state(self, message: str) -> None:
        """Disable brush controls and show ``message`` in the panel.

        Detaches input and releases the wired component graph so no event can
        drive a brush-less tool, then greys out the panel and surfaces the
        message. Safe to call repeatedly and before any wiring (idempotent).
        """
        self._enabled = False

        # Detach input first so no pointer event fires at a half-released graph.
        if self._input is not None:
            try:
                self._input.detach()
            except Exception:  # noqa: BLE001 - disabling must not raise
                _LOGGER.exception("Scatter brush: error detaching input handler")
            self._input = None

        # Release the wired component graph; the panel persists (it shows the
        # disabled state) but its palette is detached.
        self._brush = None
        self._raycaster = None
        self._sampler = None
        self._writer = None
        self._palette = None
        self._viewport = None
        self._stage = None

        if self._panel is not None:
            set_palette = getattr(self._panel, "set_palette", None)
            if callable(set_palette):
                set_palette(None)
            set_enabled = getattr(self._panel, "set_enabled", None)
            if callable(set_enabled):
                set_enabled(False)
            set_status = getattr(self._panel, "set_status_message", None)
            if callable(set_status):
                set_status(message)

    def _subscribe_stage_events(self) -> None:
        """Subscribe to omni.usd stage open/close events (no-op without Kit).

        When a stage opens the tool re-enables and re-wires automatically; when
        a stage closes it returns to the disabled state. Guarded so it is a
        harmless no-op when the Kit runtime / stage-event stream is unavailable
        (the tool then simply does not auto-recover in that environment).
        """
        if not HAS_OMNI_USD:
            return
        try:  # pragma: no cover - requires a live omni.usd context
            context = omni.usd.get_context()  # type: ignore[union-attr]
            event_stream = (
                context.get_stage_event_stream() if context is not None else None
            )
            if event_stream is None:
                return
            self._stage_event_sub = event_stream.create_subscription_to_pop(
                self._on_stage_event, name="lightspeed.trex.scatter stage events"
            )
        except Exception:  # noqa: BLE001 - subscription is best-effort
            _LOGGER.debug(
                "Scatter brush: could not subscribe to stage events", exc_info=True
            )
            self._stage_event_sub = None

    def _on_stage_event(self, event: object) -> None:
        """React to a stage event: re-enable on OPENED, disable on CLOSED.

        The event type is read and matched defensively so the handler works with
        both the real ``omni.usd.StageEventType`` enum and simple test fakes
        that expose a ``type`` string. A dependency error during re-enable is
        caught here (an event callback must never crash the host) and recorded.
        """
        event_type = getattr(event, "type", event)
        if self._stage_event_matches(event_type, "OPENED"):
            self._report("stage event OPENED -> attempting enable")
            try:
                self._try_enable()
            except _DependencyError as exc:
                self._startup_error = f"unresolved dependency: {exc}"
                _LOGGER.error("Scatter brush: %s", self._startup_error)
                self._enter_disabled_state(f"Scatter brush unavailable: {exc}")
        elif self._stage_event_matches(event_type, "CLOSED"):
            self._enter_disabled_state(NO_STAGE_MESSAGE)

    @staticmethod
    def _stage_event_matches(event_type: object, name: str) -> bool:
        """Whether ``event_type`` denotes the stage event called ``name``.

        Compares against ``omni.usd.StageEventType.<name>`` (by enum and int
        value) when Kit is present, and falls back to a case-insensitive string
        match so unit-test fakes can pass ``type="OPENED"`` / ``"CLOSED"``.
        """
        if event_type is None:
            return False
        if HAS_OMNI_USD:
            try:  # pragma: no cover - requires the omni.usd enum
                expected = getattr(omni.usd.StageEventType, name)  # type: ignore[union-attr]
                if event_type == expected or event_type == int(expected):
                    return True
            except Exception:  # noqa: BLE001 - fall through to the string match
                pass
        return str(event_type).upper().endswith(name)

    def _forward_settings(self, settings: object) -> None:
        """Forward a panel settings snapshot to the live brush (if any).

        Registered once on the persistent panel so it survives stage open/close;
        snapshots emitted while the tool is disabled are harmlessly dropped.
        """
        if self._brush is not None:
            self._brush.set_settings(settings)  # type: ignore[arg-type]
        # Persist settings with the project (best-effort).
        self._save_prefs()

    def _save_prefs(self) -> None:
        """Persist panel settings + palette into the scatter layer (best-effort)."""
        if self._writer is None or self._panel is None:
            return
        export = getattr(self._panel, "export_prefs", None)
        set_prefs = getattr(self._writer, "set_prefs", None)
        if not (callable(export) and callable(set_prefs)):
            return
        try:
            set_prefs(export())
        except Exception:  # noqa: BLE001 - persistence must never break the tool
            _LOGGER.debug("Scatter brush: error saving prefs", exc_info=True)

    def _restore_palette_and_prefs(self) -> None:
        """Repopulate the palette from saved source prims + restore prefs.

        The imported source assets persist inside ``scatter.usda`` (saved with
        the project), so on enable we re-add them to the palette and restore each
        asset's weight/enabled flag and the brush settings from the scatter
        layer's customLayerData.
        """
        if self._writer is None or self._palette is None or self._panel is None:
            return
        prefs: dict = {}
        try:
            get_prefs = getattr(self._writer, "get_prefs", None)
            if callable(get_prefs):
                prefs = get_prefs() or {}
        except Exception:  # noqa: BLE001
            prefs = {}
        assets_meta = prefs.get("assets") if isinstance(prefs.get("assets"), dict) else {}

        # Restore the saved palette. The `assets` dict is the source of truth for
        # what was actually in the palette last session (paths + weight/enabled/
        # per-asset scale). We restore from it directly rather than from
        # list_source_assets(), because imported source prims are USD `class`
        # prims and the previous list-then-readd path silently dropped them
        # (GetChildren() excludes abstract/class prims) -- which is why palettes
        # came back empty across reloads.
        for path, meta in ordered_asset_items(assets_meta):
            try:
                meta = meta if isinstance(meta, dict) else {}
                weight = float(meta.get("weight", 1.0))
                smin = meta.get("scale_min")
                smax = meta.get("scale_max")
                if smin is not None and smax is not None:
                    self._palette.add_asset(path, weight, float(smin), float(smax))
                else:
                    self._palette.add_asset(path, weight)
                self._palette.enable_asset(path, bool(meta.get("enabled", True)))
            except Exception:  # noqa: BLE001 - skip a stale/unresolved asset
                continue

        # Restore named separators (group dividers), then apply the combined
        # display order (assets + separators interleaved) saved last session.
        separators_meta = (
            prefs.get("separators") if isinstance(prefs.get("separators"), dict) else {}
        )
        add_sep = getattr(self._palette, "add_separator", None)
        if callable(add_sep):
            for sep_id, sep_meta in separators_meta.items():
                try:
                    sep_meta = sep_meta if isinstance(sep_meta, dict) else {}
                    add_sep(str(sep_meta.get("name", "")), sep_id=sep_id)
                except Exception:  # noqa: BLE001 - skip a malformed separator
                    continue
        set_order = getattr(self._palette, "set_order", None)
        if callable(set_order):
            try:
                set_order(combined_order(assets_meta, separators_meta))
            except Exception:  # noqa: BLE001 - ordering is best-effort
                pass

        # Restore the per-asset-scale toggle before refreshing the palette view
        # so the rows render their scale fields when it was on.
        if prefs.get("per_asset_scale"):
            set_pas = getattr(self._panel, "set_per_asset_scale", None)
            if callable(set_pas):
                try:
                    set_pas(True)
                except Exception:  # noqa: BLE001
                    pass

        # Restore saved brush presets (travel with the project).
        load_presets = getattr(self._panel, "load_presets_dict", None)
        if callable(load_presets) and isinstance(prefs.get("presets"), dict):
            try:
                load_presets(prefs.get("presets"))
            except Exception:  # noqa: BLE001
                pass

        values = prefs.get("values")
        if isinstance(values, dict):
            apply_vals = getattr(self._panel, "apply_value_prefs", None)
            if callable(apply_vals):
                try:
                    apply_vals(values)
                except Exception:  # noqa: BLE001
                    pass

        # Restore the overlay controls (paint/continuous/erase mode + drag
        # spacing). Applied through the panel so the live overlay session
        # reflects the saved toggle states on project reopen.
        overlay = prefs.get("overlay")
        if isinstance(overlay, dict):
            apply_overlay = getattr(self._panel, "apply_overlay_prefs", None)
            if callable(apply_overlay):
                try:
                    apply_overlay(overlay)
                except Exception:  # noqa: BLE001
                    pass

        refresh = getattr(self._panel, "refresh_palette_view", None)
        if callable(refresh):
            try:
                refresh()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------
    # Wiring (design "Example Usage")
    # ------------------------------------------------------------------
    def _wire_components(self, stage: object, viewport: object) -> None:
        """Build the component graph from the given ``stage`` and ``viewport``.

        Mirrors the design's ``on_startup`` example: stage -> palette/writer,
        viewport -> raycaster, raycaster+sampler+palette+writer -> brush, the
        palette bound to the persistent panel, and the input handler attached to
        the viewport + brush. The brush's warning/error handlers are routed to
        the panel so empty-palette warnings and read-only-layer errors surface
        in the UI (Requirements 10.5 / 14.4).

        Raises:
            ScatterLayerError: if no writable mod layer is available.
            ImportError: if a declared dependency cannot be imported.
        """
        self._stage = stage
        self._viewport = viewport

        mod_layer = _resolve_mod_layer(stage)

        # Palette is validated against the live stage.
        self._palette = AssetPalette(stage)
        # Writer authors into the dedicated scatter sublayer of the mod layer;
        # constructing it validates that a mod layer is available (Req 10.5).
        self._writer = _make_writer(stage, mod_layer)
        # Seeded RNG instance; per-stroke seeding is driven by BrushSettings.
        self._sampler = PlacementSampler(random.Random())
        self._raycaster = SceneRaycaster(viewport)

        self._brush = ScatterBrush(
            raycaster=self._raycaster,
            sampler=self._sampler,
            palette=self._palette,
            writer=self._writer,
        )
        # Route the brush's user-facing warnings/errors to the panel surface.
        self._brush.set_warning_handler(self._on_brush_warning)
        self._brush.set_error_handler(self._on_brush_error)

        # Bind the palette to the persistent panel and push current settings.
        if self._panel is not None:
            set_palette = getattr(self._panel, "set_palette", None)
            if callable(set_palette):
                set_palette(self._palette)
            # Repopulate the palette from previously-imported source assets +
            # restore saved settings/weights/enabled (persists with the project).
            self._restore_palette_and_prefs()
            self._brush.set_settings(self._panel.get_settings())

        # Input handler translates viewport pointer events into stroke calls.
        self._input = ViewportInputHandler()
        self._input.attach(viewport, self._brush)

        # Self-heal: ensure the toolkit composes the ``xform`` variant (not the
        # runtime ``pi`` PointInstancer) for every already-painted mesh, so a
        # reopened project can't leak ``pi`` into HdRemix and spam usdImaging.
        self._heal_toolkit_variants()

    def _on_brush_warning(self, message: str) -> None:
        """Forward a brush warning to the panel/log (panel surfaces it in UI)."""
        _LOGGER.warning("Scatter brush: %s", message)
        if self._panel is not None:
            set_status = getattr(self._panel, "set_status_message", None)
            if callable(set_status):
                set_status(message)

    def _on_brush_error(self, message: str) -> None:
        """Forward a brush error (e.g. read-only mod layer) to the panel/log."""
        _LOGGER.error("Scatter brush: %s", message)
        if self._panel is not None:
            set_status = getattr(self._panel, "set_status_message", None)
            if callable(set_status):
                set_status(message)

    # ------------------------------------------------------------------
    # Entry-point registration (Requirement 1.6 / 1.7)
    # ------------------------------------------------------------------
    def _register_entry_point(self) -> None:
        """Defer menu registration + first window-show to ``EVENT_APP_READY``.

        StageCraft (Trex) builds its menu bar and restores its saved workspace
        layout *after* extensions start up. A menu item added -- or a window
        shown -- during ``on_startup`` is therefore dropped from the menu bar or
        hidden again by the layout restore (the symptom: the extension loads but
        nothing is visible). Mirroring ``lightspeed.trex.menu.workfile`` (which
        registers StageCraft's File/Edit/Help menus at app-ready), we register
        the "Scatter Brush" entry and open the Brush_UI on the app-ready event.

        When the Kit app loop is unavailable (offline unit tests / headless), we
        fall back to opening the window immediately so the wiring stays
        exercisable.
        """
        if not HAS_OMNI_KIT_APP:
            self._host_registration_available = False
            self._on_app_ready()
            return
        app = None
        try:  # pragma: no cover - requires the Kit app loop
            app = omni.kit.app.get_app()  # type: ignore[union-attr]
            stream = app.get_startup_event_stream()  # type: ignore[union-attr]
            self._app_ready_sub = stream.create_subscription_to_pop_by_type(
                omni.kit.app.EVENT_APP_READY,  # type: ignore[union-attr]
                lambda *_a: self._on_app_ready(),
                name="lightspeed.trex.scatter app ready",
            )
            self._report("subscribed to EVENT_APP_READY")
        except Exception:  # noqa: BLE001 - fall back to the update-stream one-shot
            _LOGGER.exception(
                "Scatter brush: could not subscribe to app-ready; using update one-shot"
            )

        # Bulletproof fallback: a one-shot on the per-frame update stream always
        # fires (it does not depend on app-ready timing). Whichever callback runs
        # first registers; _on_app_ready is idempotent so the other is a no-op.
        try:  # pragma: no cover - requires the Kit app loop
            if app is None:
                app = omni.kit.app.get_app()  # type: ignore[union-attr]
            update_stream = app.get_update_event_stream()  # type: ignore[union-attr]
            self._update_sub = update_stream.create_subscription_to_pop(
                self._on_first_update,
                name="lightspeed.trex.scatter first update",
            )
        except Exception:  # noqa: BLE001 - if even this fails, register now
            _LOGGER.exception(
                "Scatter brush: could not subscribe to update stream; registering now"
            )
            self._on_app_ready()

    def _on_first_update(self, *_args: object) -> None:
        """One-shot update callback: register entry points, then unsubscribe.

        Guarantees registration even if ``EVENT_APP_READY`` never reaches us.
        Waits one frame so StageCraft's chrome/layout has begun settling.
        """
        # Release this one-shot immediately so it only ever fires once.
        self._update_sub = None
        self._on_app_ready()

    def _on_app_ready(self) -> None:
        """Register the StageCraft entry points (runs at app-ready).

        Registers, in priority order:

        1. A **sidebar item** in the StageCraft left icon bar -- the
           toolkit-native, layout-surviving home for a tool (mirrors how
           ``lightspeed.trex.control.stagecraft`` registers its "Modding" item).
           Clicking it opens the Brush_UI window.
        2. A "Tools/Scatter Brush" **menu item** (best-effort secondary entry).

        Deferred to ``EVENT_APP_READY`` because StageCraft builds its chrome and
        applies its workspace layout *after* extensions start up, so registering
        earlier is dropped/hidden. The window itself is opened on demand (via the
        sidebar/menu) rather than auto-shown, because opening a project reloads
        the quicklayout and would hide a window shown at startup.

        Idempotent: only the first invocation registers.
        """
        if self._entry_registered:
            return
        self._entry_registered = True
        self._app_ready_sub = None
        self._update_sub = None

        sidebar_ok = self._register_sidebar_item()
        menu_ok = self._try_register_host_entry_point()
        self._host_registration_available = sidebar_ok or menu_ok
        self._report(
            f"entry points registered (sidebar={sidebar_ok}, menu={menu_ok}); "
            f"open it via the '{WINDOW_TITLE}' icon in the left sidebar"
        )

    def _report(self, message: str) -> None:
        """Log a lifecycle milestone once, at info level.

        Kit bridges Python ``logging`` into its own log file, so startup and
        teardown remain observable from inside the running app. The carb mirror
        that used to sit here duplicated every line, and by mirroring at
        ``log_warn`` it reported routine milestones as warnings.
        """
        _LOGGER.info("Scatter brush: %s", message)

    def _register_sidebar_item(self) -> bool:
        """Register a StageCraft sidebar item that opens the Brush_UI.

        Uses ``lightspeed.trex.sidebar`` -- the same registry
        ``lightspeed.trex.control.stagecraft`` uses for its "Modding" entry -- so
        the tool gets a persistent icon in the StageCraft left bar that survives
        quicklayout reloads. Returns ``True`` on success, ``False`` if the
        sidebar extension is unavailable (e.g. headless) or registration fails.
        """
        try:  # pragma: no cover - requires the toolkit sidebar extension
            import lightspeed.trex.sidebar as sidebar  # type: ignore
        except ImportError:
            return False
        try:  # pragma: no cover - requires the toolkit sidebar extension
            self._install_sidebar_icon_style()
            self._sidebar_sub = sidebar.register_items(
                [
                    sidebar.ItemDescriptor(
                        name=SIDEBAR_ITEM_NAME,
                        group=SIDEBAR_GROUP,
                        tooltip=WINDOW_TITLE,
                        mouse_released_fn=self._on_sidebar_clicked,
                        sort_index=0,
                        enabled=True,
                    )
                ]
            )
            return True
        except Exception:  # noqa: BLE001 - any failure -> rely on the menu/window
            self._report("failed to register sidebar item")
            self._sidebar_sub = None
            return False

    def _on_sidebar_clicked(self, x: float, y: float, button: int, modifier: int) -> None:
        """Open the Brush_UI on a left-click of the sidebar item."""
        if button != 0:
            return
        self._show_window()

    def _install_sidebar_icon_style(self) -> None:
        """Give the sidebar item an icon by adding an omni.ui style rule.

        The sidebar renders each item as ``ui.Image("", name=<item name>)``, so
        the icon comes from the global style selector ``Image::<name>``. We add
        ``Image::ScatterBrush`` (and its states) pointing at our shipped grass-
        brush SVG (falling back to the toolkit ``particle`` icon if missing),
        merging into the existing style exactly the way
        ``lightspeed.trex.app.style`` builds it (read ``default`` -> ``update``
        -> assign). Best-effort: on any failure the item simply renders without
        an icon (still clickable, with a tooltip).
        """
        if not HAS_OMNI_UI:
            return
        # Prefer our own grass-brush icon shipped beside this module.
        icon = None
        try:
            icon_path = os.path.join(os.path.dirname(__file__), "icons", "scatter_brush.svg")
            if os.path.isfile(icon_path):
                # omni.ui image_url wants forward slashes, even on Windows.
                icon = icon_path.replace("\\", "/")
        except Exception:  # noqa: BLE001
            icon = None
        if not icon:
            try:  # pragma: no cover - requires omni.ui + toolkit resources
                from omni.flux.utils.widget.resources import get_icons as _get_icons

                icon = _get_icons("particle")
            except Exception:  # noqa: BLE001 - resources may be unavailable
                icon = None
        if not icon:
            return
        try:  # pragma: no cover - requires omni.ui
            style = ui.Style.get_instance()
            current = style.default
            current.update(
                {
                    f"Image::{SIDEBAR_ITEM_NAME}": {"image_url": icon, "color": 0x99FFFFFF},
                    f"Image::{SIDEBAR_ITEM_NAME}:hovered": {"image_url": icon, "color": 0xFFFFFFFF},
                    f"Image::{SIDEBAR_ITEM_NAME}:selected": {"image_url": icon, "color": 0xFFFFFFFF},
                    f"Image::{SIDEBAR_ITEM_NAME}Disabled": {"image_url": icon, "color": 0x4DFFFFFF},
                }
            )
            style.default = current
        except Exception:  # noqa: BLE001 - icon is best-effort
            self._report("could not install sidebar icon style (button will be iconless)")

    def _try_register_host_entry_point(self) -> bool:
        """Add a "Scatter Brush" item to StageCraft's menu bar.

        Uses ``omni.kit.menu.utils`` -- the same service
        ``lightspeed.trex.menu.workfile`` uses to populate StageCraft's File /
        Edit / Help menus -- so the entry appears in the real menu bar under the
        :data:`MENU_PATH` group. Returns ``True`` on success, ``False`` if the
        menu service is unavailable or registration fails (the always-shown
        window is then the only entry point).
        """
        try:  # pragma: no cover - requires a live Kit menu service
            import omni.kit.menu.utils as menu_utils  # type: ignore
            from omni.kit.menu.utils import MenuItemDescription  # type: ignore
        except ImportError:
            return False

        try:  # pragma: no cover - requires a live Kit menu service
            self._menu_items = [
                MenuItemDescription(
                    name=WINDOW_TITLE,
                    onclick_fn=lambda *_a: self._show_window(),
                )
            ]
            menu_utils.add_menu_items(self._menu_items, MENU_PATH)
            return True
        except Exception:  # noqa: BLE001 - any failure -> rely on the window
            self._menu_items = None
            return False

    # ------------------------------------------------------------------
    # Viewport painting (driven by the paint layer overlay)
    # ------------------------------------------------------------------
    def _on_paint_active_changed(self, active: bool) -> None:
        """Suppress viewport selection while Paint Mode is on (any deactivation
        path restores it, since this fires from ``PaintSession.set_active``).

        Suppressing :class:`GlobalSelection` keeps a paint click/drag from
        locking the Remix selection onto the ground mesh or drawing a marquee --
        the brush anchors to the mesh under the ring on its own. Best-effort: if
        the manipulators extension isn't importable, painting still works.
        """
        try:
            from lightspeed.trex.viewports.manipulators.global_selection import (  # noqa: PLC0415
                GlobalSelection,
            )

            inst = GlobalSelection.get_instance()
            if inst is not None:
                inst.set_paint_suppressed(bool(active))
        except Exception:  # noqa: BLE001 - selection suppression is best-effort
            _LOGGER.debug("Scatter brush: could not toggle selection suppression", exc_info=True)
        # Shared flag so the viewport delegate routes the scroll wheel to brush
        # radius (instead of camera zoom) while Paint Mode is on.
        if HAS_CARB:
            try:
                settings = carb.settings.get_settings()
                settings.set("/exts/lightspeed.trex.scatter/paint_active", bool(active))
                if active:
                    settings.set("/exts/lightspeed.trex.scatter/wheel_accum", 0.0)
            except Exception:  # noqa: BLE001
                _LOGGER.debug("Scatter brush: could not set paint_active flag", exc_info=True)

    def _set_radius_value(self, value: float) -> None:
        """Push a new brush radius to the panel (scroll-to-resize). Validated +
        clamped by the panel; the brush ring follows on the next update."""
        if self._panel is None:
            return
        try:
            self._panel.set_radius(float(value))
        except Exception:  # noqa: BLE001
            _LOGGER.debug("Scatter brush: set radius failed", exc_info=True)

    def paint_begin(self) -> bool:
        """Start a paint stroke (called by the overlay on left mouse-down).

        Attempts to (re)enable against the current stage first, so painting
        works even if Paint Mode is toggled before the tool wired itself.
        Returns ``True`` if a stroke actually opened (palette non-empty, layer
        writable), ``False`` otherwise.
        """
        if self._brush is None:
            try:
                self._try_enable()
            except Exception:  # noqa: BLE001 - enable failure -> no stroke
                _LOGGER.debug("Scatter brush: enable on paint_begin failed", exc_info=True)
        if self._brush is None:
            self._report("paint_begin: no brush (open a stage / enable first)")
            return False
        # Resolve the captured mesh to author under: prefer the user's current
        # selection (the ground they picked), so the scatter parents into the
        # runtime-visible /RootNode hierarchy. Falls back to the mesh under the
        # cursor (set on the first paint_sample) when nothing is selected.
        self._paint_target_mesh = None
        self._paint_target_inv = None
        try:
            for sel in _get_selected_prim_paths():
                mesh = self._resolve_capture_mesh(sel)
                if mesh:
                    self._paint_target_mesh = mesh
                    self._paint_target_inv = self._resolve_instance_inverse(sel)
                    break
        except Exception:  # noqa: BLE001
            self._paint_target_mesh = None
        if self._writer is not None:
            set_target = getattr(self._writer, "set_target_mesh", None)
            if callable(set_target):
                set_target(self._paint_target_mesh, self._paint_target_inv)
        # Toolkit shows the individual-clump (xform) variant; runtime keeps pi.
        self._ensure_toolkit_variant()
        self._update_surface_sampler()
        self._report(
            f"paint_begin: target mesh = {self._paint_target_mesh or '(under cursor)'}"
            f" inv={'yes' if self._paint_target_inv is not None else 'no'}"
        )
        self._brush.begin_stroke(None)
        if not self._brush.is_active:
            self._report("paint_begin: stroke not active (empty palette or read-only layer)")
        return bool(self._brush.is_active)

    def paint_sample(self, world_pos: object, prim_path: str) -> list:
        """Author one stamp at a picked world position (called per pick result).

        Returns the placements accepted this sample, so the viewport overlay can
        draw an instant "echo" hologram of the just-placed stamp while USD and
        HdRemix catch up. Empty list on a no-op / skipped sample.
        """
        if self._brush is None or not self._brush.is_active:
            return []
        # Never paint on top of our own scatter: if the pick landed on a clump
        # authored by a previous stroke, skip it so strokes don't climb on each
        # other (the "staircase" artifact). Our clumps live under either a
        # ``/PaintTool/`` group (runtime path) or ``/RootNode/ScatterBrush``.
        if isinstance(prim_path, str) and (
            "/PaintTool/" in prim_path or SCATTER_ROOT_PATH in prim_path
        ):
            return []
        # If no target mesh was resolved from the selection, adopt the mesh under
        # the cursor for this stroke (first valid hit wins).
        if self._paint_target_mesh is None:
            mesh = self._resolve_capture_mesh(prim_path)
            if mesh:
                self._paint_target_mesh = mesh
                self._paint_target_inv = self._resolve_instance_inverse(prim_path)
                if self._writer is not None:
                    set_target = getattr(self._writer, "set_target_mesh", None)
                    if callable(set_target):
                        set_target(mesh, self._paint_target_inv)
                self._ensure_toolkit_variant()
                self._update_surface_sampler()
                self._report(
                    f"paint_sample: adopted target mesh = {mesh}"
                    f" inv={'yes' if self._paint_target_inv is not None else 'no'}"
                )
        hit = self._make_hit(world_pos, prim_path)
        if hit is not None:
            return self._brush.apply_hit(hit) or []
        return []

    def preview_placements(self, world_pos: object, prim_path: str) -> list:
        """Return the placements a stamp at ``world_pos`` *would* author -- no authoring.

        The viewport overlay calls this on hover (while Paint Mode is ON but no
        stroke is in progress) to draw the ghost/blueprint preview. It builds the
        same :class:`SurfaceHit` the commit path would (real surface normal via
        the surface sampler) and runs the sampler's preview path, so the ghosts
        equal the eventual stamp 1:1. It never opens an undo group, never
        authors, and never advances stroke state. Only enabled (ticked) palette
        assets appear (``palette.pick`` skips unticked entries); an empty/
        all-unticked palette yields no ghosts.
        """
        if (
            not self._enabled
            or self._sampler is None
            or self._palette is None
            or self._panel is None
        ):
            return []
        if self._palette.is_empty():
            return []
        # Never preview on top of our own scatter (mirror ``paint_sample``); the
        # preview should describe scattering onto the ground, not onto clumps.
        if isinstance(prim_path, str) and (
            "/PaintTool/" in prim_path or SCATTER_ROOT_PATH in prim_path
        ):
            return []
        # Resolve the same target mesh + surface the commit will use, so the
        # preview's per-clump normals (and therefore positions/orientations on
        # slopes) match the eventual stamp. Cached per mesh, so a hover that
        # stays on one mesh does not rebuild the surface sampler every frame.
        self._ensure_preview_target(prim_path)
        hit = self._make_hit(world_pos, prim_path)
        if hit is None:
            return []
        try:
            settings = self._panel.get_settings()
        except Exception:  # noqa: BLE001
            return []
        try:
            return self._sampler.preview(hit, settings, self._palette)
        except Exception:  # noqa: BLE001 - preview must never break the overlay
            _LOGGER.debug("Scatter brush: preview_placements failed", exc_info=True)
            return []

    def _ensure_preview_target(self, prim_path: str) -> None:
        """Resolve the paint target mesh + surface for the hover preview.

        Resolves the mesh the same way :meth:`paint_begin` does -- the user's
        current selection first, then the mesh under the cursor -- and rebuilds
        the surface sampler only when the resolved mesh changes (so repeated
        hovers over one mesh are cheap). No-op while a stroke is active (the
        stroke owns the target then).
        """
        if self._brush is not None and self._brush.is_active:
            return
        mesh: Optional[str] = None
        inv = None
        try:
            for sel in _get_selected_prim_paths():
                resolved = self._resolve_capture_mesh(sel)
                if resolved:
                    mesh = resolved
                    inv = self._resolve_instance_inverse(sel)
                    break
        except Exception:  # noqa: BLE001
            mesh = None
        if mesh is None and isinstance(prim_path, str) and prim_path:
            mesh = self._resolve_capture_mesh(prim_path)
            if mesh:
                inv = self._resolve_instance_inverse(prim_path)
        if mesh is None:
            return
        if mesh == self._paint_target_mesh and self._surface_sampler is not None:
            return  # already wired for this mesh -- reuse the cached surface
        self._paint_target_mesh = mesh
        self._paint_target_inv = inv
        if self._writer is not None:
            set_target = getattr(self._writer, "set_target_mesh", None)
            if callable(set_target):
                set_target(mesh, inv)
        self._update_surface_sampler()

    def _set_base_yaw(self, degrees: float) -> None:
        """Push the manual base-yaw offset (Numpad rotate keys) to the sampler.

        The offset is added to every clump's yaw, so the ghost preview rotates
        live and the committed stamp lands at the same rotation. Transient: it
        is not persisted and is reset when Paint Mode is toggled off.
        """
        if self._sampler is None:
            return
        set_by = getattr(self._sampler, "set_base_yaw", None)
        if callable(set_by):
            try:
                set_by(float(degrees))
            except (TypeError, ValueError):
                pass

    def _asset_size(self, prim_path: str) -> Optional[float]:
        """Return an asset's largest footprint dimension (world units), or ``None``.

        Backs the ghost-preview overlay so each ghost box matches the asset's
        real bounds. Delegates to the writer's measured/customData size; returns
        ``None`` when unavailable (the overlay then falls back to a default).
        """
        if self._writer is None or not isinstance(prim_path, str) or not prim_path:
            return None
        getter = getattr(self._writer, "asset_size", None)
        if not callable(getter):
            return None
        try:
            return getter(prim_path)
        except Exception:  # noqa: BLE001
            return None

    def _asset_mesh(self, prim_path: str):
        """Return cached ghost-preview geometry for an asset, or ``None``.

        Backs the translucent hologram the paint overlay draws at each preview
        clump. Delegates to the writer's extractor (real polygons, or a bbox
        proxy for heavy assets); ``None`` when no geometry can be read.
        """
        if self._writer is None or not isinstance(prim_path, str) or not prim_path:
            return None
        getter = getattr(self._writer, "asset_mesh", None)
        if not callable(getter):
            return None
        try:
            return getter(prim_path)
        except Exception:  # noqa: BLE001
            return None

    def _ensure_toolkit_variant(self) -> None:
        """Author ``scatterImpl = "xform"`` for the current paint target mesh."""
        if not self._paint_target_mesh:
            return
        self._author_xform_override(self._paint_target_mesh)

    def _heal_toolkit_variants(self) -> None:
        """Author the ``xform`` override for EVERY painted PaintTool mesh.

        Called on enable (stage-open / startup). The scatter layer defaults each
        painted mesh's ``scatterImpl`` variant to ``pi`` (the runtime
        PointInstancer). If the toolkit ever composes ``pi`` under a captured
        mesh it collides with HdRemix's instancing convention and spams
        ``usdImaging _GetUsdPrim "No prim found for /RootNode/meshes/mesh_<hash>"``
        (and the ``inst_<hash>_0`` form), blacking the stage.

        Authoring the override only during painting (``_ensure_toolkit_variant``)
        left a gap: on REOPEN, before any stroke, a mesh whose workfile override
        wasn't persisted would default to ``pi`` and spam. Healing every painted
        mesh up front -- independent of painting -- closes that gap so ``pi``
        can never leak into the toolkit.
        """
        if self._stage is None or self._writer is None:
            return
        try:
            meshes = self._writer.list_painttool_meshes()
        except Exception:  # noqa: BLE001 - healing is best-effort
            _LOGGER.debug("Scatter brush: could not list PaintTool meshes", exc_info=True)
            return
        healed = 0
        for mesh_path in meshes:
            if self._author_xform_override(mesh_path):
                healed += 1
        if meshes:
            self._report(
                f"_heal_toolkit_variants: ensured xform override on {healed}/{len(meshes)} "
                f"painted mesh(es)"
            )

    def _author_xform_override(self, mesh_path: str) -> bool:
        """Author ``scatterImpl = "xform"`` on ``{mesh}/PaintTool`` in the
        **workfile root layer only**.

        The scatter layer defaults the PaintTool ``scatterImpl`` variant to
        ``pi`` (the runtime PointInstancer). The toolkit can't render a
        PointInstancer under a captured mesh, so we override the selection to
        ``xform`` in the workfile root (the runtime never reads the workfile, so
        it keeps ``pi``). Returns ``True`` when the override is present after the
        call, ``False`` on failure.
        """
        if self._stage is None or not mesh_path:
            return False
        try:  # pragma: no cover - requires a live stage
            from pxr import Sdf  # type: ignore

            root_layer = self._stage.GetRootLayer()
            if root_layer is None:
                return False
            pt_path = f"{mesh_path}/PaintTool"
            with Sdf.ChangeBlock():
                rspec = Sdf.CreatePrimInLayer(root_layer, Sdf.Path(pt_path))
                rspec.specifier = Sdf.SpecifierOver
                if rspec.variantSelections.get("scatterImpl") != "xform":
                    rspec.variantSelections["scatterImpl"] = "xform"
            return True
        except Exception:  # noqa: BLE001 - best-effort; toolkit still usable without it
            _LOGGER.debug(
                "Scatter brush: could not author toolkit scatterImpl override",
                exc_info=True,
            )
            return False

    def _resolve_instance_inverse(self, source_path: str):
        """Return ``inverse(world transform)`` of the captured instance, or ``None``.

        Placements authored under a captured mesh are positioned in that mesh's
        *object* space; the inverse of its instance's world transform maps a
        world hit point into that space, so the instance transform then restores
        the world position (renders correctly in toolkit + runtime). ``None``
        when it cannot be resolved (callers then author world coordinates, which
        is only correct for an identity-instance mesh).
        """
        if self._stage is None or not isinstance(source_path, str):
            return None
        inst_path = None
        im = _INST_RE.search(source_path)
        if im:
            inst_path = im.group(1)
        else:
            hm = re.search(r"/meshes/mesh_([0-9A-Fa-f]+)", source_path)
            if hm:
                root = self._stage.GetPrimAtPath("/RootNode/instances")
                if root is not None and getattr(root, "IsValid", lambda: False)():
                    prefix = f"inst_{hm.group(1)}"
                    try:
                        for child in root.GetChildren():
                            if child.GetName().startswith(prefix):
                                inst_path = str(child.GetPath())
                                break
                    except Exception:  # noqa: BLE001
                        inst_path = None
        if not inst_path:
            return None
        prim = self._stage.GetPrimAtPath(inst_path)
        if prim is None or not getattr(prim, "IsValid", lambda: False)():
            return None
        try:  # pragma: no cover - requires pxr + live stage
            from pxr import Usd, UsdGeom  # type: ignore

            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            world = xform_cache.GetLocalToWorldTransform(prim)
            return world.GetInverse()
        except Exception:  # noqa: BLE001
            return None

    def _resolve_capture_mesh(self, prim_path: str) -> Optional[str]:
        """Resolve a picked/selected prim path to its captured mesh scope.

        Returns ``/RootNode/meshes/mesh_<hash>`` for the surface, or ``None``.
        Handles direct mesh paths, and instance paths (resolving the mesh the
        instance references; with an ``inst_<hash>`` == ``mesh_<hash>`` fallback).
        """
        if not isinstance(prim_path, str) or not prim_path:
            return None
        m = _MESH_RE.search(prim_path)
        if m:
            return m.group(1)
        im = _INST_RE.search(prim_path)
        if not im or self._stage is None:
            return None
        inst_path = im.group(1)
        prim = self._stage.GetPrimAtPath(inst_path)
        if prim is not None and getattr(prim, "IsValid", lambda: False)():
            mesh = self._mesh_from_references(prim)
            if mesh:
                return mesh
        # Fallback: many Remix captures name instances inst_<MESHHASH>_<n>.
        h = _INST_HASH_RE.search(inst_path)
        if h:
            candidate = f"/RootNode/meshes/mesh_{h.group(1)}"
            cand_prim = self._stage.GetPrimAtPath(candidate)
            if cand_prim is not None and getattr(cand_prim, "IsValid", lambda: False)():
                return candidate
        return None

    def _mesh_from_references(self, prim: object) -> Optional[str]:
        """Find a mesh scope this prim references (via composition arcs)."""
        try:  # pragma: no cover - requires pxr + live stage
            from pxr import Usd  # type: ignore

            query = Usd.PrimCompositionQuery(prim)
            for arc in query.GetCompositionArcs():
                target = arc.GetTargetPrimPath()
                if not target:
                    continue
                m = _MESH_RE.search(str(target))
                if m:
                    return m.group(1)
        except Exception:  # noqa: BLE001
            pass
        return None

    def paint_flush(self) -> None:
        """Commit accumulated stamps mid-stroke (called on a throttle by the overlay).

        Lets a long continuous drag (or a slow stamp hold) appear progressively
        instead of all-at-once on mouse-up. Delegates to the brush, which authors
        within the still-open per-stroke undo group, so the stroke stays one undo
        step. No-op when no stroke is active.
        """
        if self._brush is not None and self._brush.is_active:
            flush = getattr(self._brush, "flush_pending", None)
            if callable(flush):
                flush()

    def paint_end(self) -> None:
        """Finish the current paint stroke (called on mouse-up)."""
        if self._brush is not None and self._brush.is_active:
            authored = getattr(self._brush, "authored_this_stroke", "?")
            self._brush.end_stroke()
            self._report(f"paint stroke finished: authored {authored} instance(s)")

    # ------------------------------------------------------------------
    # Erase (right-drag in Paint Mode): remove clumps under the brush
    # ------------------------------------------------------------------
    def erase_begin(self) -> bool:
        """Start an erase stroke. Returns True if erasing can proceed."""
        if self._writer is None:
            try:
                self._try_enable()
            except Exception:  # noqa: BLE001
                pass
        if self._writer is None:
            return False
        self._erase_pending = set()
        try:
            self._writer.open_undo_group("Scatter erase")
        except Exception:  # noqa: BLE001
            _LOGGER.debug("Scatter erase: open_undo_group failed", exc_info=True)
        self._report("erase_begin")
        return True

    def erase_sample(self, world_pos: object, prim_path: str) -> None:
        """Collect scatter clumps within the brush radius of the cursor.

        Removal is deferred to ``erase_end`` (committed in one batch) so the
        giant stage recomposes once per erase stroke, not per drag sample --
        same reason painting commits on release.
        """
        if self._writer is None:
            return
        within = getattr(self._writer, "instances_within", None)
        if not callable(within):
            return
        # Scalpel (smart) erase: when enabled, restrict removal to the palette's
        # currently-enabled asset(s) so e.g. only mushrooms go and the grass
        # stays. Otherwise (sledgehammer) every clump under the brush is taken.
        asset_filter = None
        smart = getattr(self._paint_session, "smart_erase", False) if self._paint_session else False
        if smart and self._palette is not None:
            try:
                asset_filter = [
                    a.prim_path for a in self._palette.list_assets()
                    if self._palette.is_enabled(a.prim_path)
                ]
            except Exception:  # noqa: BLE001
                asset_filter = None
            # Smart erase with nothing selected removes nothing (don't silently
            # fall back to the sledgehammer).
            if not asset_filter:
                return
        try:
            names = within(world_pos, self._current_radius(), asset_filter)
        except TypeError:
            # Older writer without the asset filter: sledgehammer only.
            names = within(world_pos, self._current_radius())
        except Exception:  # noqa: BLE001
            names = []
        if names:
            self._erase_pending.update(names)

    def erase_end(self) -> None:
        """Commit the erase stroke as one undoable command.

        Routed through ``EraseScatterCommand`` so Ctrl+Z restores erased instances. Previously
        this called ``remove_instances`` directly inside an ``omni.kit.undo`` group; a group
        containing no executed command is not undoable, so an erase could not be taken back --
        which is worse than painting having the same defect, because the data is gone rather
        than merely unwanted.
        """
        if self._writer is None:
            return
        pending = getattr(self, "_erase_pending", set())
        if not pending:
            self._close_erase_group()
            return

        remove = getattr(self._writer, "remove_instances", None)
        if not callable(remove):
            self._close_erase_group()
            return

        paths = list(pending)
        # The same derivation the writer uses to pick which PointInstancers to rebuild, so the
        # command snapshots exactly the subtrees the erase is about to modify.
        targets = self._writer.affected_targets(paths)
        removed = 0
        counter = {"removed": 0}

        def _do_remove():
            counter["removed"] = remove(paths)

        try:
            try:
                import omni.kit.commands as _kit_commands  # type: ignore

                _kit_commands.execute(
                    "EraseScatterCommand",
                    writer=self._writer,
                    targets=targets,
                    erase=_do_remove,
                )
            except ImportError:
                # No Kit: erase directly rather than silently doing nothing.
                _do_remove()
            removed = counter["removed"]
            # Cleared only on success, so a failed erase can be retried instead of the
            # collected selection being lost.
            self._erase_pending = set()
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Scatter erase: remove_instances failed")
        finally:
            self._close_erase_group()
        self._report(f"erase stroke finished: removed {removed} instance(s)")

    def _close_erase_group(self) -> None:
        """Close the per-erase-stroke undo group, never raising during teardown."""
        try:
            self._writer.close_undo_group()
        except Exception:  # noqa: BLE001
            _LOGGER.debug("Scatter erase: close_undo_group failed", exc_info=True)

    def _update_surface_sampler(self) -> None:
        """(Re)build the surface sampler for the current paint target.

        Captured-mesh geometry is the only source of a real surface normal (the
        RTX pick provides none), so the brush derives normals from it to conform
        clumps to slopes. Cleared to ``None`` (world-up fallback) when there is
        no target mesh or its geometry can't be read.
        """
        sampler = getattr(self, "_sampler", None)
        if sampler is None:
            return
        surface = None
        if self._stage is not None and self._paint_target_mesh:
            try:
                # Build with the instance's object->world transform so the
                # sampled surface aligns with where geometry is rendered/picked
                # (the geometry is authored in the mesh's local space; the
                # instance transform places it in the world). ``_target_inv`` is
                # world->object, so its inverse is object->world.
                l2w = None
                if self._paint_target_inv is not None:
                    try:
                        l2w = self._paint_target_inv.GetInverse()
                    except Exception:  # noqa: BLE001
                        l2w = None
                surface = SurfaceSampler.build(self._stage, self._paint_target_mesh, l2w)
            except Exception:  # noqa: BLE001 - surface derivation is best-effort
                _LOGGER.debug("Scatter brush: surface sampler build failed", exc_info=True)
                surface = None
        if surface is not None and not getattr(surface, "is_valid", False):
            surface = None
        self._surface_sampler = surface
        set_surface = getattr(sampler, "set_surface", None)
        if callable(set_surface):
            set_surface(surface)
        # Rebuilt every time the paint target mesh changes, which during a drag
        # across adjacent meshes is several times a second -- a debug-level
        # detail rather than a lifecycle milestone.
        _LOGGER.debug(
            "Scatter brush: %s",
            "surface sampler: ready" if surface is not None else "surface sampler: none (world-up fallback)",
        )

    def _make_hit(self, world_pos: object, prim_path: str) -> Optional[SurfaceHit]:
        """Build a ``SurfaceHit`` from a picked world position.

        Uses the geometry-derived surface normal at the picked point when a
        surface sampler is available (so the stamp's disc and orientation follow
        the slope); falls back to the stage up axis otherwise.
        """
        try:  # pragma: no cover - requires pxr
            from pxr import Gf  # type: ignore
        except ImportError:
            return None
        try:
            point = Gf.Vec3d(float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
        except (TypeError, IndexError, ValueError):
            return None
        normal = None
        if self._surface_sampler is not None and getattr(self._surface_sampler, "is_valid", False):
            try:
                snapped = self._surface_sampler.closest(point)
                if snapped is not None:
                    normal = snapped[1]
            except Exception:  # noqa: BLE001 - fall back to stage up
                normal = None
        if normal is None:
            normal = self._stage_up_vec()
        # hit.prim_path only needs to be non-empty (the placed asset comes from
        # the palette, not from this path); use the picked path when present.
        path = prim_path if (isinstance(prim_path, str) and prim_path) else "/ScatterTarget"
        try:
            return SurfaceHit(point=point, normal=normal, prim_path=path)
        except Exception:  # noqa: BLE001 - defensive: bad value -> skip the stamp
            return None

    def _stage_up_vec(self) -> object:
        """Return the stage up axis as a ``Gf.Vec3d`` (defaults to Y)."""
        from pxr import Gf, UsdGeom  # type: ignore

        axis = "Y"
        try:  # pragma: no cover - requires a live stage
            if self._stage is not None:
                axis = UsdGeom.GetStageUpAxis(self._stage)
        except Exception:  # noqa: BLE001
            axis = "Y"
        if str(axis).upper() == "Z":
            return Gf.Vec3d(0.0, 0.0, 1.0)
        return Gf.Vec3d(0.0, 1.0, 0.0)

    def _current_radius(self) -> float:
        """Current brush radius from the panel (for the viewport ring gizmo)."""
        if self._panel is not None:
            try:
                return float(self._panel.get_settings().radius)
            except Exception:  # noqa: BLE001
                pass
        return 1.0

    def _current_up(self) -> tuple:
        """Current stage up axis as a plain tuple (for the ring gizmo)."""
        try:
            v = self._stage_up_vec()
            return (float(v[0]), float(v[1]), float(v[2]))
        except Exception:  # noqa: BLE001
            return (0.0, 1.0, 0.0)

    # ------------------------------------------------------------------
    # File-based asset import (Brush Assets "Add From File...")
    # ------------------------------------------------------------------
    def _open_asset_file_picker(self) -> None:
        """Open the toolkit file picker to import on-disk USD assets.

        On selection, each chosen USD file is authored as a non-rendered source
        ``class`` prim (via the writer) and added to the palette. Requires a live
        stage/writer; reports gracefully otherwise.
        """
        if not self._enabled or self._writer is None or self._panel is None:
            if self._panel is not None:
                set_status = getattr(self._panel, "set_status_message", None)
                if callable(set_status):
                    set_status("Open a stage before importing assets.")
            return
        try:  # pragma: no cover - requires the toolkit file picker
            from omni.flux.utils.widget.file_pickers import open_file_picker  # type: ignore
        except ImportError:
            self._report("file picker unavailable (omni.flux.utils.widget)")
            set_status = getattr(self._panel, "set_status_message", None)
            if callable(set_status):
                set_status("File picker is unavailable in this app.")
            return

        usd_exts = [
            ("*.usd", "USD"),
            ("*.usda", "USD ASCII"),
            ("*.usdc", "USD Crate"),
            ("*.usdz", "USD Package"),
            ("*.usd*", "All USD"),
        ]
        try:  # pragma: no cover - requires the Kit UI
            open_file_picker(
                "Select scatter brush asset(s)",
                self._on_asset_files_selected,
                lambda *_a: None,
                apply_button_label="Add to Palette",
                current_file=self._asset_picker_start_dir(),
                file_extension_options=usd_exts,
                allow_multi_selection=True,
            )
        except Exception:  # noqa: BLE001 - opening the picker must not crash
            _LOGGER.exception("Scatter brush: failed to open asset file picker")
            self._report("failed to open the asset file picker")

    def _asset_picker_start_dir(self) -> Optional[str]:
        """Best-effort starting directory for the picker (the mod layer's dir)."""
        try:
            layer = _resolve_mod_layer(self._stage)
            path = getattr(layer, "realPath", None) or getattr(layer, "identifier", None)
            if path:
                directory = os.path.dirname(path)
                if directory:
                    return directory + os.sep
        except Exception:  # noqa: BLE001 - default to the picker's last dir
            pass
        return None

    def _on_asset_files_selected(self, selection: object) -> None:
        """Import the picked USD file(s) as source prims and add them to the palette."""
        if isinstance(selection, str):
            paths = [selection] if selection else []
        else:
            try:
                paths = [p for p in (selection or []) if p]
            except TypeError:
                paths = []
        if not paths or self._writer is None or self._panel is None:
            return

        added = 0
        errors: List[str] = []
        for file_path in paths:
            try:
                prim_path = self._writer.import_source_asset(file_path)
            except Exception as exc:  # noqa: BLE001 - report per-file failures
                errors.append(f"{os.path.basename(str(file_path))}: {exc}")
                continue
            if self._panel.add_imported_asset(prim_path):
                added += 1

        message = f"Imported {added} asset(s)"
        if errors:
            message += f"; {len(errors)} failed"
        self._report("file import: " + message + ("; " + "; ".join(errors) if errors else ""))
        set_status = getattr(self._panel, "set_status_message", None)
        if callable(set_status):
            set_status(message)

    # ------------------------------------------------------------------
    # Brush preset export / import (JSON file pickers)
    # ------------------------------------------------------------------
    def _open_preset_export_picker(self) -> None:
        """Pick a destination .json and export the panel's brush presets to it."""
        if self._panel is None:
            return
        try:  # pragma: no cover - requires the toolkit file picker
            from omni.flux.utils.widget.file_pickers import open_file_picker  # type: ignore
        except ImportError:
            self._report("preset export unavailable (omni.flux.utils.widget)")
            return

        def _on_selected(sel: object) -> None:
            path = sel if isinstance(sel, str) else (sel[0] if sel else "")
            if not path:
                return
            if not path.lower().endswith(".json"):
                path += ".json"
            self._panel.export_presets_to(path)

        try:  # pragma: no cover - requires the Kit UI
            open_file_picker(
                "Export brush presets",
                _on_selected,
                lambda *_a: None,
                apply_button_label="Export",
                current_file=self._asset_picker_start_dir(),
                file_extension_options=[("*.json", "JSON")],
            )
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Scatter brush: failed to open preset export picker")

    def _open_preset_import_picker(self) -> None:
        """Pick a .json and import its brush presets into the panel."""
        if self._panel is None:
            return
        try:  # pragma: no cover - requires the toolkit file picker
            from omni.flux.utils.widget.file_pickers import open_file_picker  # type: ignore
        except ImportError:
            self._report("preset import unavailable (omni.flux.utils.widget)")
            return

        def _on_selected(sel: object) -> None:
            path = sel if isinstance(sel, str) else (sel[0] if sel else "")
            if path:
                self._panel.import_presets_from(path)
                self._save_prefs()  # persist merged presets into the project

        try:  # pragma: no cover - requires the Kit UI
            open_file_picker(
                "Import brush presets",
                _on_selected,
                lambda *_a: None,
                apply_button_label="Import",
                current_file=self._asset_picker_start_dir(),
                file_extension_options=[("*.json", "JSON")],
            )
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Scatter brush: failed to open preset import picker")

    # ------------------------------------------------------------------
    # Brush_UI window (Requirement 1.6)
    # ------------------------------------------------------------------
    def _create_window(self) -> None:
        """Create the Brush_UI window lazily and build its UI defensively.

        The window object is created on first use and its ``omni.ui`` content is
        built once. UI construction is wrapped so a widget-build failure surfaces
        in the Kit log (via ``carb``) and leaves an (empty) window rather than
        propagating -- it must never break startup or entry-point registration.
        A no-op when ``omni.ui`` is unavailable, so the wiring stays exercisable
        in tests.
        """
        if not HAS_OMNI_UI or self._panel is None:
            return
        if self._window is None:
            self._window = ui.Window(WINDOW_TITLE, width=470, height=820, visible=False)
        if not self._ui_built:
            try:
                with self._window.frame:
                    self._panel.build_ui()
                self._ui_built = True
            except Exception:  # noqa: BLE001 - surface, but don't break the tool
                _LOGGER.exception("Scatter brush: error building panel UI")
                if HAS_CARB:
                    import traceback

                    carb.log_error(  # type: ignore[union-attr]
                        "[lightspeed.trex.scatter] panel build_ui failed:\n"
                        + traceback.format_exc()
                    )

    def _show_window(self) -> None:
        """Open (reveal + focus) the Brush_UI window.

        Invoked on demand by the sidebar item or the menu entry -- by which time
        the StageCraft layout has settled -- so simply revealing and focusing the
        window brings it to the front. A no-op when ``omni.ui`` is unavailable.
        """
        if not HAS_OMNI_UI:
            return
        # Opening the panel is a natural moment to (re)check stage availability:
        # if a project has been opened since startup, this enables the tool even
        # if the stage-open event was missed. Guarded so it never blocks the show.
        if not self._enabled:
            try:
                self._try_enable()
            except _DependencyError as exc:
                self._report(f"_show_window: enable failed (dependency): {exc}")
            except Exception:  # noqa: BLE001 - showing must not raise
                _LOGGER.exception("Scatter brush: error enabling on show")
        if self._window is None:
            self._create_window()
        if self._window is None:
            return
        self._window.visible = True
        if HAS_OMNI_KIT_APP:
            try:  # pragma: no cover - requires the Kit app loop
                asyncio.ensure_future(self._focus_window_async())
            except Exception:  # noqa: BLE001 - focus is best-effort
                _LOGGER.debug("Scatter brush: could not schedule focus", exc_info=True)

    async def _focus_window_async(self) -> None:  # pragma: no cover - needs Kit loop
        """Focus the window on the next update so it comes to the front."""
        try:
            await omni.kit.app.get_app().next_update_async()  # type: ignore[union-attr]
            window = ui.Workspace.get_window(WINDOW_TITLE) if HAS_OMNI_UI else None
            if window is not None:
                window.focus()
        except Exception:  # noqa: BLE001 - focus is best-effort
            _LOGGER.debug("Scatter brush: focus failed", exc_info=True)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------
    def _teardown(self) -> None:
        """Detach input, remove menu items, destroy the window, drop references."""
        # Deactivate paint mode and release the shared session / viewport layer.
        if self._paint_session is not None:
            try:
                self._paint_session.reset()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug("Scatter brush: error resetting paint session", exc_info=True)
        try:
            unregister_paint_layer()
        except Exception:  # noqa: BLE001 - teardown must not raise
            _LOGGER.debug("Scatter brush: error unregistering paint layer", exc_info=True)

        # Release the stage-event subscription first so no event fires mid-teardown.
        if self._stage_event_sub is not None:
            try:
                unsubscribe = getattr(self._stage_event_sub, "unsubscribe", None)
                if callable(unsubscribe):
                    unsubscribe()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug(
                    "Scatter brush: error releasing stage-event subscription",
                    exc_info=True,
                )
            self._stage_event_sub = None

        # Release the app-ready subscription (if startup was torn down before
        # the app became ready).
        if self._app_ready_sub is not None:
            try:
                unsubscribe = getattr(self._app_ready_sub, "unsubscribe", None)
                if callable(unsubscribe):
                    unsubscribe()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug(
                    "Scatter brush: error releasing app-ready subscription",
                    exc_info=True,
                )
            self._app_ready_sub = None

        # Release the first-update one-shot subscription (if it never fired).
        if self._update_sub is not None:
            try:
                unsubscribe = getattr(self._update_sub, "unsubscribe", None)
                if callable(unsubscribe):
                    unsubscribe()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug(
                    "Scatter brush: error releasing update subscription",
                    exc_info=True,
                )
            self._update_sub = None
        if self._input is not None:
            try:
                self._input.detach()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.exception("Scatter brush: error detaching input handler")

        # Remove any host menu items we registered.
        if self._menu_items is not None:
            try:  # pragma: no cover - requires a live Kit menu service
                import omni.kit.menu.utils as menu_utils  # type: ignore

                menu_utils.remove_menu_items(self._menu_items, MENU_PATH)
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.debug("Scatter brush: could not remove menu items", exc_info=True)

        # Destroy the self-provided window, if any.
        if self._window is not None:
            destroy = getattr(self._window, "destroy", None)
            try:
                if callable(destroy):
                    destroy()
            except Exception:  # noqa: BLE001 - teardown must not raise
                _LOGGER.exception("Scatter brush: error destroying window")

        # Release references.
        self._input = None
        self._menu_items = None
        self._sidebar_sub = None
        self._app_ready_sub = None
        self._update_sub = None
        self._entry_registered = False
        self._window = None
        self._ui_built = False
        self._panel = None
        self._brush = None
        self._raycaster = None
        self._sampler = None
        self._writer = None
        self._palette = None
        self._viewport = None
        self._stage = None
        self._host_registration_available = False
        self._enabled = False
