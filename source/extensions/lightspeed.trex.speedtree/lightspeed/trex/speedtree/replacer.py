"""Toolkit glue for authoring a SpeedTree replacement onto a captured mesh.

Wraps the toolkit's Asset Replacements + Replacement cores (which back the
StageCraft "Asset Replacements" panel) so the extension can:

  * resolve the viewport selection to a captured ``mesh_<hash>`` scope,
  * look up the current replacement (mod) layer,
  * add a reference to the ingested SpeedTree asset under that mesh, and
  * apply the SpeedTree material corrections (double-sided / normal encoding) to
    an ingested USD in place (pxr-only; no ingest backend needed).

Toolkit modules are imported lazily inside methods so the pure selection-
resolution helpers below stay importable (and unit-testable) without a Kit
runtime. Selection regexes mirror ``lightspeed.trex.scatter``.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Tuple

_LOGGER = logging.getLogger(__name__)

_MESH_RE = re.compile(r"(/RootNode/meshes/mesh_[0-9A-Fa-f]+)")
_INST_RE = re.compile(r"(/RootNode/instances/inst_[0-9A-Fa-f]+(?:_\d+)?)")
_INST_HASH_RE = re.compile(r"/instances/inst_([0-9A-Fa-f]+)")


def mesh_scope_from_path(prim_path: str) -> Optional[str]:
    """Direct ``mesh_<hash>`` match in a path (no stage needed). ``None`` if absent."""
    if not isinstance(prim_path, str) or not prim_path:
        return None
    m = _MESH_RE.search(prim_path)
    return m.group(1) if m else None


def resolve_capture_mesh(stage, prim_path: str) -> Optional[str]:
    """Resolve a selected prim path to its captured ``/RootNode/meshes/mesh_<hash>``.

    Order: (1) direct mesh path; (2) instance path -> referenced mesh scope via
    composition arcs; (3) ``inst_<hash>`` == ``mesh_<hash>`` fallback. Mirrors the
    scatter brush resolver.
    """
    direct = mesh_scope_from_path(prim_path)
    if direct:
        return direct
    im = _INST_RE.search(prim_path or "")
    if not im or stage is None:
        return None
    inst_path = im.group(1)
    prim = stage.GetPrimAtPath(inst_path)
    if prim is not None and getattr(prim, "IsValid", lambda: False)():
        mesh = _mesh_from_references(prim)
        if mesh:
            return mesh
    h = _INST_HASH_RE.search(inst_path)
    if h:
        candidate = f"/RootNode/meshes/mesh_{h.group(1)}"
        cand = stage.GetPrimAtPath(candidate)
        if cand is not None and getattr(cand, "IsValid", lambda: False)():
            return candidate
    return None


def _mesh_from_references(prim) -> Optional[str]:
    try:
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


def first_capture_mesh(selected_paths: List[str], stage) -> Optional[str]:
    """First selected path that resolves to a captured mesh scope, or ``None``."""
    for p in selected_paths or []:
        scope = resolve_capture_mesh(stage, p)
        if scope:
            return scope
    return None


class SpeedTreeReplacer:
    """Thin wrapper over the toolkit replacement cores (constructed per context)."""

    def __init__(self, context_name: str):
        self._context_name = context_name
        self._asset_setup = None
        self._repl_setup = None

    # -- lazy toolkit cores -------------------------------------------------
    def _assets(self):
        if self._asset_setup is None:
            from lightspeed.trex.asset_replacements.core.shared import Setup  # type: ignore

            self._asset_setup = Setup(context_name=self._context_name)
        return self._asset_setup

    def _replacement(self):
        if self._repl_setup is None:
            from lightspeed.trex.replacement.core.shared import Setup as ReplSetup  # type: ignore

            self._repl_setup = ReplSetup(context_name=self._context_name)
        return self._repl_setup

    # -- queries ------------------------------------------------------------
    def selected_prim_paths(self) -> List[str]:
        try:
            return list(self._assets().get_selected_prim_paths())
        except Exception:  # noqa: BLE001
            return []

    def first_instance(self, mesh_scope: str) -> Optional[str]:
        """A captured instance path for ``mesh_scope`` (for reliable world sizing)."""
        try:
            insts = self._assets().get_instances_from_mesh_path(mesh_scope)
            return sorted(insts)[0] if insts else None
        except Exception:  # noqa: BLE001
            return None

    def mod_layer(self):
        """Current replacement (mod) ``Sdf.Layer`` or ``None`` (no mod open)."""
        try:
            return self._replacement().get_layer()
        except Exception:  # noqa: BLE001 - no replacement layer
            return None

    def ingested_output_dir(self) -> Optional[str]:
        try:
            from lightspeed.trex.asset_replacements.core.shared.data_models import (  # type: ignore
                DefaultAssetDirectory,
            )

            resp = self._assets().get_default_output_directory_with_data_model(
                DefaultAssetDirectory.INGESTED
            )
            return resp.directory_path
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("could not resolve ingested output dir: %s", exc)
            return None

    @staticmethod
    def was_ingested(usd_path: str) -> bool:
        try:
            from lightspeed.trex.asset_replacements.core.shared import Setup  # type: ignore

            return bool(Setup.was_the_asset_ingested(usd_path))
        except Exception:  # noqa: BLE001
            return False

    # -- authoring ----------------------------------------------------------
    def add_reference(self, stage, mesh_scope: str, asset_usd_path: str) -> Optional[Tuple[object, str]]:
        """Add a reference to ``asset_usd_path`` under ``mesh_scope`` in the mod layer.

        Returns ``(Sdf.Reference, child_prim_path)`` (the ``ref_<uuid>`` xform to
        author auto-fit on), or ``None`` on failure. Wrapped in one undo group.
        """
        from pxr import Sdf  # type: ignore
        import omni.kit.undo  # type: ignore

        assets = self._assets()
        # Match the toolkit's canonical flow (append_reference_with_data_model):
        # author into the current EDIT TARGET layer. When editing a mod that is
        # the mod layer; fall back to the replacement layer if the edit target is
        # the (anonymous) session/root layer.
        layer = stage.GetEditTarget().GetLayer()
        if layer is None or layer.anonymous:
            layer = self.mod_layer() or layer
        if layer is None:
            _LOGGER.error("no editable layer; open/select a mod layer first")
            return None
        default_tag = assets.get_ref_default_prim_tag()
        if not assets.is_ref_prim_path_valid(asset_usd_path, default_tag, layer):
            _LOGGER.error("asset has no valid default prim: %s", asset_usd_path)
            return None
        # Relative path w.r.t. the edit-target layer (as the toolkit does).
        try:
            rel = assets.switch_ref_abs_to_rel_path(stage, asset_usd_path)
        except Exception:  # noqa: BLE001
            rel = asset_usd_path
        try:
            with omni.kit.undo.group():
                ref, child = assets.add_new_reference(
                    stage, Sdf.Path(mesh_scope), rel, default_tag, layer
                )
            _LOGGER.info("added reference under %s -> child %s (layer %s)",
                         mesh_scope, child, layer.identifier)
            return ref, child
        except Exception as exc:  # noqa: BLE001
            _LOGGER.exception("add_new_reference failed: %s", exc)
            return None

    def hide_original(self, stage, mesh_scope: str) -> bool:
        """Hide the captured original so ONLY the replacement renders.

        This clears the captured geometry REFERENCE on ``mesh_<hash>`` (authoring an
        explicit-empty references list op in the mod layer -> ``references = None``),
        exactly like the toolkit's ``remove_reference`` /
        ``SetExplicitReferencesCommand(to_set=[])`` and e-man's working mods. The
        captured mesh comes in via that reference, so removing it drops the original
        at RUNTIME and for ALL instances of the hash -- unlike a USD ``visibility``
        override, which the game runtime ignores and which doesn't propagate to
        instanceable instances (the "fake hiding / parasite tree"). The replacement
        ``ref_`` child (its own ``prepend references``) is untouched.
        """
        from pxr import Sdf  # type: ignore

        try:
            layer = stage.GetEditTarget().GetLayer()
            spec = layer.GetPrimAtPath(mesh_scope)
            if not spec:
                spec = Sdf.CreatePrimInLayer(layer, mesh_scope)
                spec.specifier = Sdf.SpecifierOver
            op = Sdf.ReferenceListOp()
            op.explicitItems = []          # explicit empty -> blocks the weaker (capture) refs
            spec.SetInfo(Sdf.PrimSpec.ReferencesKey, op)
            return True
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("hide_original (clear refs) failed for %s: %s", mesh_scope, exc)
            return False

    def apply_speedtree_corrections(self, usd_path: str, stgmat_path: Optional[str]) -> dict:
        """Apply double-sided + normal-encoding corrections to an ingested USD.

        pxr-only (no ingest backend). Reads the ``.stgmat`` for the TwoSided flags;
        if no ``.stgmat`` is given, only sets the normal encoding. Returns a small
        summary dict. Idempotent.
        """
        from . import speedtree_core as st

        # Double-sided only. Do NOT touch normal encoding or textures: those come
        # from the toolkit ingestion (proper .rtex.dds + octahedral encoding);
        # overriding them makes the material render grey.
        result = {"double_sided": [], "stgmat": bool(stgmat_path)}
        if stgmat_path:
            ts = st.two_sided_material_names(st.parse_stgmat(stgmat_path))
            if ts:
                result["double_sided"] = st.apply_double_sided(usd_path, ts, save=True)
        return result
