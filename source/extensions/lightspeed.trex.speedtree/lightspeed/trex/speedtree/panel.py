"""omni.ui panel for the SpeedTree Replace tool.

Window-driven (no viewport overlay): shows the current captured-mesh selection,
a source picker, auto-fit controls, and a Replace button. All actions are wired
by :class:`~.extension.SpeedTreeReplaceExtension` via the ``set_*`` handlers. The
module imports behind an ``omni.ui`` guard so it stays importable for offline
inspection/tests.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

try:  # pragma: no cover - exercised only with the Kit runtime
    import omni.ui as ui  # type: ignore

    HAS_OMNI_UI = True
except ImportError:  # pragma: no cover
    ui = None  # type: ignore
    HAS_OMNI_UI = False

from .autofit import FIT_MODES

_LOGGER = logging.getLogger(__name__)


class SpeedTreePanel:
    """Builds and owns the SpeedTree Replace controls."""

    def __init__(self) -> None:
        self._browse_handler: Optional[Callable[[], None]] = None
        self._replace_handler: Optional[Callable[[], None]] = None
        self._refresh_handler: Optional[Callable[[], None]] = None

        # widget refs
        self._selection_label = None
        self._source_field = None
        self._status_label = None
        self._fit_combo = None
        self._scale_field = None
        self._upaxis_check = None
        self._drop_check = None

        # state mirror
        self._source_path: str = ""

    # -- handler wiring (called by the extension) ---------------------------
    def set_browse_handler(self, fn: Callable[[], None]) -> None:
        self._browse_handler = fn

    def set_replace_handler(self, fn: Callable[[], None]) -> None:
        self._replace_handler = fn

    def set_refresh_handler(self, fn: Callable[[], None]) -> None:
        self._refresh_handler = fn

    # -- reads --------------------------------------------------------------
    @property
    def source_path(self) -> str:
        if self._source_field is not None:
            try:
                return self._source_field.model.get_value_as_string()
            except Exception:  # noqa: BLE001
                return self._source_path
        return self._source_path

    @property
    def fit_mode(self) -> str:
        if self._fit_combo is not None:
            try:
                idx = self._fit_combo.model.get_item_value_model().get_value_as_int()
                return FIT_MODES[idx]
            except Exception:  # noqa: BLE001
                pass
        return FIT_MODES[0]

    @property
    def scale_multiplier(self) -> float:
        if self._scale_field is not None:
            try:
                return max(float(self._scale_field.model.get_value_as_float()), 1e-6)
            except Exception:  # noqa: BLE001
                pass
        return 1.0

    @property
    def up_axis_fix(self) -> bool:
        if self._upaxis_check is not None:
            try:
                return bool(self._upaxis_check.model.get_value_as_bool())
            except Exception:  # noqa: BLE001
                pass
        return False

    @property
    def drop_to_base(self) -> bool:
        if self._drop_check is not None:
            try:
                return bool(self._drop_check.model.get_value_as_bool())
            except Exception:  # noqa: BLE001
                pass
        return False

    # -- writes -------------------------------------------------------------
    def set_source_path(self, path: str) -> None:
        self._source_path = path or ""
        if self._source_field is not None:
            try:
                self._source_field.model.set_value(self._source_path)
            except Exception:  # noqa: BLE001
                pass

    def set_selection(self, text: str) -> None:
        if self._selection_label is not None:
            try:
                self._selection_label.text = text
            except Exception:  # noqa: BLE001
                pass

    def set_status(self, text: str) -> None:
        _LOGGER.info("SpeedTree: %s", text)
        if self._status_label is not None:
            try:
                self._status_label.text = text
            except Exception:  # noqa: BLE001
                pass

    def set_scale_multiplier(self, value: float) -> None:
        if self._scale_field is not None:
            try:
                self._scale_field.model.set_value(float(value))
            except Exception:  # noqa: BLE001
                pass

    # -- build --------------------------------------------------------------
    def build_ui(self) -> None:
        if not HAS_OMNI_UI:
            return
        with ui.ScrollingFrame(
            horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF
            if hasattr(ui, "ScrollBarPolicy") else 0,
        ):
            self._build_body()

    def _build_body(self) -> None:
        with ui.VStack(spacing=6, height=0):
            ui.Label("Replace a captured mesh with a SpeedTree asset.",
                     word_wrap=True, height=0)

            with ui.HStack(height=0, spacing=6):
                ui.Label("Selected:", width=70)
                self._selection_label = ui.Label(
                    "(none) - select a captured mesh in the viewport",
                    word_wrap=True,
                    tooltip="The captured mesh_<hash> the SpeedTree asset will replace.",
                )
                ui.Button("Refresh", width=70, clicked_fn=self._on_refresh,
                          tooltip="Re-read the current viewport selection.")

            ui.Separator(height=4)

            with ui.HStack(height=0, spacing=6):
                ui.Label("Asset:", width=70)
                self._source_field = ui.StringField(
                    tooltip="An ingested SpeedTree .usd, or a raw .stgmat/.obj/.fbx "
                            "(ingested in-app where the backend is available)."
                )
                ui.Button("Browse...", width=90, clicked_fn=self._on_browse)

            with ui.HStack(height=0, spacing=6):
                ui.Label("Fit:", width=70,
                         tooltip="How the asset is scaled to the original's bounding box.")
                self._fit_combo = ui.ComboBox(0, *[m.capitalize() for m in FIT_MODES])
                self._drop_check = ui.CheckBox(width=20,
                    tooltip="Sit the base (bottom) on the ground where the original's "
                            "base was. Fixes assets whose origin is at their center "
                            "(they float otherwise). On by default.")
                # Default ON: SpeedTree assets often have their origin at the
                # center, which floats them; base-align puts them on the ground.
                self._drop_check.model.set_value(True)
                ui.Label("Drop to base", width=90)

            with ui.HStack(height=0, spacing=6):
                ui.Label("Scale x:", width=70,
                         tooltip="Manual multiplier on top of the auto-fit scale.")
                self._scale_field = ui.FloatField()
                self._scale_field.model.set_value(1.0)
                ui.Button("x25", width=44, clicked_fn=lambda: self._nudge_scale(25.0))
                ui.Button("x50", width=44, clicked_fn=lambda: self._nudge_scale(50.0))
                ui.Button("x100", width=48, clicked_fn=lambda: self._nudge_scale(100.0))
                ui.Button("1", width=30, clicked_fn=lambda: self.set_scale_multiplier(1.0))

            with ui.HStack(height=0, spacing=6):
                self._upaxis_check = ui.CheckBox(width=20,
                    tooltip="Rotate +90 deg X: use if the tree lies on its side "
                            "(asset up-axis vs capture object space mismatch).")
                ui.Label("Up-axis fix (+90 X)")

            ui.Separator(height=4)

            ui.Button("Replace Selected", height=32, clicked_fn=self._on_replace,
                      tooltip="Author the SpeedTree asset as a replacement under the "
                              "selected captured mesh, auto-fitted to its size/position.")

            self._status_label = ui.Label("Ready.", word_wrap=True, height=0)

    # -- internal click routing --------------------------------------------
    def _on_browse(self) -> None:
        if self._browse_handler:
            self._browse_handler()

    def _on_replace(self) -> None:
        if self._replace_handler:
            self._replace_handler()

    def _on_refresh(self) -> None:
        if self._refresh_handler:
            self._refresh_handler()

    def _nudge_scale(self, value: float) -> None:
        self.set_scale_multiplier(value)
