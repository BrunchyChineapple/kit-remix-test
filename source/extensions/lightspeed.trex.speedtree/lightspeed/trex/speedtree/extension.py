"""``omni.ext.IExt`` entry point for the SpeedTree Replace tool.

Window-driven (no viewport overlay). ``on_startup`` builds the panel and defers
entry-point registration (a Tools menu item + a self-provided window, plus a
best-effort sidebar item) to ``EVENT_APP_READY`` -- mirroring the scatter brush,
because StageCraft builds its chrome after extensions start. The Replace action
orchestrates: resolve the selected captured mesh, resolve the picked asset
(ingested USD used directly; raw source ingested in-app when the backend is
available), apply SpeedTree corrections, add the reference into the mod layer, and
auto-fit it to the original.

All Kit modules are import-guarded so the module stays importable offline.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import List, Optional

from . import autofit, ingest
from .panel import SpeedTreePanel
from .replacer import SpeedTreeReplacer, first_capture_mesh

try:  # pragma: no cover
    import omni.ext  # type: ignore

    HAS_OMNI_EXT = True
except ImportError:  # pragma: no cover
    omni = None  # type: ignore
    HAS_OMNI_EXT = False

try:  # pragma: no cover
    import omni.ui as ui  # type: ignore

    HAS_OMNI_UI = True
except ImportError:  # pragma: no cover
    ui = None  # type: ignore
    HAS_OMNI_UI = False

try:  # pragma: no cover
    import omni.usd  # type: ignore

    HAS_OMNI_USD = True
except ImportError:  # pragma: no cover
    HAS_OMNI_USD = False

try:  # pragma: no cover
    import omni.kit.app  # type: ignore

    HAS_OMNI_KIT_APP = True
except ImportError:  # pragma: no cover
    HAS_OMNI_KIT_APP = False

try:  # pragma: no cover
    import carb  # type: ignore

    HAS_CARB = True
except ImportError:  # pragma: no cover
    HAS_CARB = False

_LOGGER = logging.getLogger(__name__)

WINDOW_TITLE = "SpeedTree Replace"
MENU_PATH = "Tools"
# Default size (stage units) to normalize an asset to when the capture-mesh
# bbox can't be measured, so a mis-scaled (e.g. galactic OBJ) ingest can never
# render unscaled and freeze the toolkit.
_FALLBACK_SIZE = 300.0
SIDEBAR_ITEM_NAME = "SpeedTreeReplace"
SIDEBAR_GROUP = "Tools"

# open_file_picker wants (glob_pattern, description) tuples, ONE glob per entry
# (a comma-joined pattern matches nothing -> empty picker). Lead with a catch-all
# so files always show; the rest are convenience filters in the dropdown.
_ASSET_EXTS = [
    ("*", "All files"),
    ("*.usd*", "Ingested USD (.usd/.usda/.usdc)"),
    ("*.stgmat", "SpeedTree material (.stgmat)"),
    ("*.obj", "OBJ"),
    ("*.fbx", "FBX"),
    ("*.gltf", "glTF"),
    ("*.glb", "glTF binary"),
]

_ExtBase = omni.ext.IExt if HAS_OMNI_EXT else object  # type: ignore


def _context_name() -> str:
    """The StageCraft USD context name (falls back to the default context "")."""
    try:
        from lightspeed.trex.contexts import Contexts  # type: ignore

        return Contexts.STAGE_CRAFT.value
    except Exception:  # noqa: BLE001
        pass
    try:
        from lightspeed.trex.contexts.setup import Contexts  # type: ignore

        return Contexts.STAGE_CRAFT.value
    except Exception:  # noqa: BLE001
        return ""


class SpeedTreeReplaceExtension(_ExtBase):  # type: ignore[misc,valid-type]
    """Kit lifecycle object for the SpeedTree Replace extension."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        try:
            super().__init__(*args, **kwargs)  # type: ignore[misc]
        except TypeError:  # pragma: no cover
            super().__init__()
        self._ext_id: Optional[str] = None
        self._panel: Optional[SpeedTreePanel] = None
        self._window: object = None
        self._ui_built = False
        self._menu_items: Optional[List[object]] = None
        self._sidebar_sub: object = None
        self._app_ready_sub: object = None
        self._update_sub: object = None
        self._entry_registered = False
        self._started = False
        self._mesh_scope: Optional[str] = None
        self._busy = False

    # -- lifecycle ----------------------------------------------------------
    def on_startup(self, ext_id: Optional[str] = None) -> None:
        self._ext_id = ext_id
        self._report(f"on_startup begin (ext_id={ext_id})")
        try:
            self._panel = SpeedTreePanel()
            self._panel.set_browse_handler(self._open_file_picker)
            self._panel.set_replace_handler(self._on_replace)
            self._panel.set_refresh_handler(self._refresh_selection)
            self._register_entry_point()
            self._started = True
        except Exception as exc:  # noqa: BLE001 - never crash the host
            self._report(f"startup failed: {type(exc).__name__}: {exc}")
            if HAS_CARB:
                import traceback

                carb.log_error(  # type: ignore[union-attr]
                    "[lightspeed.trex.speedtree] startup error:\n" + traceback.format_exc()
                )

    def on_shutdown(self) -> None:
        self._teardown()
        self._started = False

    # -- entry-point registration (deferred to app-ready) -------------------
    def _register_entry_point(self) -> None:
        if not HAS_OMNI_KIT_APP:
            self._on_app_ready()
            return
        app = None
        try:  # pragma: no cover
            app = omni.kit.app.get_app()  # type: ignore[union-attr]
            stream = app.get_startup_event_stream()  # type: ignore[union-attr]
            self._app_ready_sub = stream.create_subscription_to_pop_by_type(
                omni.kit.app.EVENT_APP_READY,  # type: ignore[union-attr]
                lambda *_a: self._on_app_ready(),
                name="lightspeed.trex.speedtree app ready",
            )
        except Exception:  # noqa: BLE001
            _LOGGER.exception("could not subscribe to app-ready; using update one-shot")
        try:  # pragma: no cover
            if app is None:
                app = omni.kit.app.get_app()  # type: ignore[union-attr]
            update_stream = app.get_update_event_stream()  # type: ignore[union-attr]
            self._update_sub = update_stream.create_subscription_to_pop(
                self._on_first_update, name="lightspeed.trex.speedtree first update"
            )
        except Exception:  # noqa: BLE001
            self._on_app_ready()

    def _on_first_update(self, *_a: object) -> None:
        self._update_sub = None
        self._on_app_ready()

    def _on_app_ready(self) -> None:
        if self._entry_registered:
            return
        self._entry_registered = True
        self._app_ready_sub = None
        self._update_sub = None
        sidebar_ok = self._register_sidebar_item()
        menu_ok = self._register_menu()
        self._report(f"entry points registered (sidebar={sidebar_ok}, menu={menu_ok})")

    def _register_menu(self) -> bool:
        try:  # pragma: no cover
            import omni.kit.menu.utils as menu_utils  # type: ignore
            from omni.kit.menu.utils import MenuItemDescription  # type: ignore

            self._menu_items = [
                MenuItemDescription(name=WINDOW_TITLE, onclick_fn=lambda *_a: self._show_window())
            ]
            menu_utils.add_menu_items(self._menu_items, MENU_PATH)
            return True
        except Exception:  # noqa: BLE001
            self._menu_items = None
            return False

    def _register_sidebar_item(self) -> bool:
        # Sidebar registration used a guessed ItemDescriptor API and was a likely
        # source of the intermittent freeze; the Tools menu entry is the reliable
        # entry point. Disabled for now (re-enable once the sidebar API is verified).
        return False

    # -- window -------------------------------------------------------------
    def _create_window(self) -> None:
        # Mirror the scatter brush exactly: create the window HIDDEN, build its UI
        # once inside the frame (no extra wrapper), and only make it visible in
        # _show_window. Creating an already-visible raw ui.Window in the full Trex
        # app forces a dock/relayout mid-build -> freeze/native crash.
        if not HAS_OMNI_UI or self._panel is None:
            return
        if self._window is None:
            self._window = ui.Window(WINDOW_TITLE, width=460, height=380, visible=False)
        if not self._ui_built:
            try:  # pragma: no cover
                with self._window.frame:
                    self._panel.build_ui()
                self._ui_built = True
            except Exception:  # noqa: BLE001 - surface, never break the tool
                _LOGGER.exception("could not build SpeedTree window")
                if HAS_CARB:
                    import traceback

                    carb.log_error(  # type: ignore[union-attr]
                        "[lightspeed.trex.speedtree] panel build_ui failed:\n"
                        + traceback.format_exc()
                    )

    def _show_window(self) -> None:
        if not HAS_OMNI_UI:
            return
        self._report("show_window: begin")
        if self._window is None:
            self._create_window()
        if self._window is None:
            return
        self._window.visible = True
        self._report("show_window: visible")
        self._refresh_selection()
        self._report("show_window: done")

    # -- actions ------------------------------------------------------------
    def _replacer(self) -> SpeedTreeReplacer:
        return SpeedTreeReplacer(_context_name())

    def _stage(self):
        if not HAS_OMNI_USD:
            return None
        ctx = omni.usd.get_context(_context_name())  # type: ignore[union-attr]
        return ctx.get_stage() if ctx else None

    def _refresh_selection(self) -> None:
        # Fully guarded: this runs from the menu/sidebar click path, so an
        # exception here must never propagate (it would take down the click
        # handler / host). Any failure just leaves the label unchanged.
        if self._panel is None:
            return
        try:
            stage = self._stage()
            paths = self._replacer().selected_prim_paths()
            scope = first_capture_mesh(paths, stage)
            self._mesh_scope = scope
            if scope:
                self._panel.set_selection(scope)
            elif paths:
                self._panel.set_selection(f"(not a captured mesh) {paths[0]}")
            else:
                self._panel.set_selection("(none) - select a captured mesh in the viewport")
        except Exception as exc:  # noqa: BLE001
            _LOGGER.exception("refresh_selection failed")
            self._report(f"refresh_selection error: {exc}")

    def _open_file_picker(self) -> None:
        try:  # pragma: no cover
            from omni.flux.utils.widget.file_pickers import open_file_picker  # type: ignore
        except ImportError:
            if self._panel:
                self._panel.set_status("file picker unavailable (omni.flux.utils.widget)")
            return
        try:  # pragma: no cover
            open_file_picker(
                "Select a SpeedTree asset (ingested .usd or raw .stgmat/.obj/.fbx)",
                self._on_asset_picked,
                lambda *a: None,
                file_extension_options=_ASSET_EXTS,
            )
        except Exception as exc:  # noqa: BLE001
            if self._panel:
                self._panel.set_status(f"file picker error: {exc}")

    def _on_asset_picked(self, selection: object, *_a: object) -> None:
        # open_file_picker passes a str (single) or a list (multi). Normalize.
        if isinstance(selection, (list, tuple)):
            path = next((p for p in selection if p), "")
        else:
            path = selection or ""
        if self._panel and path:
            self._panel.set_source_path(str(path))
            self._panel.set_status(f"asset: {os.path.basename(str(path))}")

    def _on_replace(self) -> None:
        if self._busy:
            return
        if HAS_OMNI_KIT_APP:
            asyncio.ensure_future(self._do_replace())
        else:  # pragma: no cover - offline
            _LOGGER.info("replace requested (no Kit loop)")

    async def _do_replace(self) -> None:  # pragma: no cover - needs Kit runtime
        self._busy = True
        panel = self._panel
        try:
            self._refresh_selection()
            stage = self._stage()
            if stage is None:
                panel.set_status("no stage open")
                return
            if not self._mesh_scope:
                panel.set_status("select a captured mesh in the viewport first")
                return
            source = panel.source_path.strip()
            if not source or not os.path.exists(source):
                panel.set_status("pick a SpeedTree asset (Browse...)")
                return

            info = ingest.resolve_source(source)
            if not info["model"]:
                panel.set_status("couldn't find a model file for that pick "
                                 "(select a .obj/.fbx/.stgmat/.usd)")
                return

            if info["ingested"]:
                # already a Remix-ingested USD -> reference directly.
                asset_usd = info["model"]
                panel.set_status("using already-ingested USD")
            else:
                # ANY raw asset (.obj/.fbx/.stgmat/raw .usd) -> ingest in-app.
                if not ingest.ingest_available():
                    panel.set_status("ingest backend not found. Launch the FULL app "
                                     "(lightspeed.app.trex.bat), which loads IngestCraft.")
                    return
                out_dir = self._replacer().ingested_output_dir() or os.path.join(
                    os.path.dirname(source), "_st_ingested"
                )
                panel.set_status("ingesting SpeedTree asset in-app (first time ~30-90s)...")
                asset_usd = await ingest.ingest_source(
                    info["model"], info["stgmat"], out_dir, log=panel.set_status
                )
                if not asset_usd:
                    panel.set_status("ingest failed - see the messages above")
                    return

            replacer = self._replacer()
            # A freshly-ingested asset already had corrections applied (in one
            # save) by ingest_source. Only correct an ALREADY-ingested USD the
            # user picked directly (and only double-sided; textures/encoding come
            # from ingestion and must NOT be overridden -- that caused grey).
            if info["ingested"] and info["stgmat"]:
                summary = replacer.apply_speedtree_corrections(asset_usd, info["stgmat"])
                panel.set_status(f"corrections: doubleSided={len(summary['double_sided'])}")

            # Auto up-axis: SpeedTree assets are Y-up; Morrowind captures Z-up.
            # Rotate +90 X when the asset's up-axis differs from the stage's. The
            # manual "Up-axis fix" checkbox FLIPS that decision (to correct a
            # wrong guess).
            stage_up = autofit.up_axis_of_stage(stage)
            asset_up = autofit.up_axis_of_asset(asset_usd)
            auto_rot = bool(stage_up and asset_up and stage_up != asset_up)
            apply_rot = auto_rot ^ bool(panel.up_axis_fix)
            rotate = (90.0, 0.0, 0.0) if apply_rot else (0.0, 0.0, 0.0)
            up_idx = autofit.up_axis_index(stage_up)

            # ---- MEASURE FIRST, on the CLEAN captured geometry, BEFORE adding our
            # reference or hiding the original. Measuring after would include our
            # (galactic) replacement in these bboxes -> we'd fit the asset to
            # ITSELF (the whole galactic-scale + sideways-shove bug). ----
            inst_path = replacer.first_instance(self._mesh_scope)
            if inst_path:
                target = autofit.bbox_range(stage, inst_path)      # captured tree WORLD size
                inst_scale = autofit.world_up_scale(stage, inst_path, up_idx)
            else:
                target = autofit.bbox_range(stage, self._mesh_scope)
                inst_scale = 1.0
            # captured mesh OBJECT-space bbox -> anchor base+center so every
            # instance places the replacement on the terrain like the original.
            anchor = autofit.bbox_range(stage, self._mesh_scope)
            source_rng = autofit.bbox_range_of_asset(asset_usd)

            def _sz(r):
                return "None" if r is None else tuple(round(x, 1) for x in r.GetSize())

            self._report(f"fit inputs: inst={inst_path} target_world={_sz(target)} "
                         f"inst_scale={inst_scale:.3f} source={_sz(source_rng)} "
                         f"anchor={_sz(anchor)} rot={rotate}")

            # ---- Now mutate the stage: add the reference + hide the original ----
            res = replacer.add_reference(stage, self._mesh_scope, asset_usd)
            if res is None:
                panel.set_status("could not add reference (is a mod layer open?)")
                return
            _ref, child = res
            hid = replacer.hide_original(stage, self._mesh_scope)
            self._report(f"hide_original({self._mesh_scope}) -> {hid}")

            if source_rng is None:
                # Asset unmeasurable -> tiny safe scale (never galactic).
                autofit.author_fit(stage, child, autofit.Fit(0.001, (0.0, 0.0, 0.0), rotate))
                panel.set_status("reference added; asset bbox empty (corrupt/no geometry?) - "
                                 "safe tiny scale authored, set Scale x manually.")
            elif target is not None and not target.IsEmpty():
                fit = autofit.compute_fit_instance(
                    target, inst_scale, source_rng, up_axis=up_idx, rotate_xyz=rotate,
                    multiplier=panel.scale_multiplier, mode=panel.fit_mode,
                    anchor_range=anchor if (anchor is not None and not anchor.IsEmpty()) else None,
                )
                autofit.author_fit(stage, child, fit)
                child_world = autofit.bbox_range(stage, child)
                self._report(f"fit: scale={fit.scale:.6g} child_world={_sz(child_world)} "
                             f"target={_sz(target)}")
                panel.set_status(
                    f"replaced OK - scale x{fit.scale:.5g} (inst x{inst_scale:.2f}), "
                    f"rot={'Y/Z' if apply_rot else 'none'}. Original cleared (all instances); "
                    f"SAVE to persist. Use Scale x to nudge size + Replace."
                )
            else:
                # No usable target -> normalize the asset to a sane default size
                # so it can NEVER be galactic; user selects a captured mesh + retries.
                from pxr import Gf  # type: ignore

                half = _FALLBACK_SIZE / 2.0
                fb = Gf.Range3d(Gf.Vec3d(-half, -half, -half), Gf.Vec3d(half, half, half))
                fit = autofit.compute_fit_instance(
                    fb, 1.0, source_rng, up_axis=up_idx, rotate_xyz=rotate,
                    multiplier=panel.scale_multiplier, mode=panel.fit_mode,
                )
                autofit.author_fit(stage, child, fit)
                panel.set_status(
                    f"reference added but no capture instance/bbox found - normalized to "
                    f"~{int(_FALLBACK_SIZE)}u (scale x{fit.scale:.5g}); select the captured "
                    f"mesh/instance + Replace, or nudge Scale x."
                )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.exception("replace failed")
            if panel:
                panel.set_status(f"replace error: {exc}")
        finally:
            self._busy = False

    # -- misc ---------------------------------------------------------------
    def _report(self, message: str) -> None:
        _LOGGER.info("SpeedTree: %s", message)
        if HAS_CARB:
            try:  # pragma: no cover
                carb.log_warn(f"[lightspeed.trex.speedtree] {message}")  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                pass

    def _teardown(self) -> None:
        for sub_attr in ("_app_ready_sub", "_update_sub"):
            sub = getattr(self, sub_attr, None)
            if sub is not None:
                try:
                    unsub = getattr(sub, "unsubscribe", None)
                    if callable(unsub):
                        unsub()
                except Exception:  # noqa: BLE001
                    pass
                setattr(self, sub_attr, None)
        if self._menu_items is not None:
            try:  # pragma: no cover
                import omni.kit.menu.utils as menu_utils  # type: ignore

                menu_utils.remove_menu_items(self._menu_items, MENU_PATH)
            except Exception:  # noqa: BLE001
                pass
            self._menu_items = None
        if self._sidebar_sub is not None:
            self._sidebar_sub = None
        if self._window is not None:
            try:  # pragma: no cover
                self._window.visible = False
                self._window.destroy()
            except Exception:  # noqa: BLE001
                pass
            self._window = None
