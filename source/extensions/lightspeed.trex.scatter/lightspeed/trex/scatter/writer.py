"""Undoable, non-destructive USD authoring for the scatter brush.

``ScatterLayerWriter`` is the only component that mutates USD. It owns a
dedicated ``scatter.usda`` sublayer of the mod layer and authors one referencing
``Xform`` per :class:`~lightspeed.trex.scatter.models.Placement` into it. All
authoring is:

- **Non-destructive**: edits land only in ``scatter.usda`` (a sublayer of the mod
  layer), never in the capture/source layers (design Property 5).
- **Purely additive**: every call only *defines new* prims at unique paths; prims
  from previous strokes are never modified or removed (design Property 9).
- **Undoable**: ``open_undo_group``/``close_undo_group`` wrap a stroke as a single
  ``omni.kit.undo`` step (design Property 6).

The ``pxr`` and ``omni`` imports are guarded (mirroring ``models.HAS_PXR``) so the
module stays importable in environments without USD or Kit -- but the authoring
logic itself requires a real ``Usd.Stage`` to run.
"""

from __future__ import annotations

import logging
import os
import re
from typing import List, Optional

try:  # pragma: no cover - import guard exercised only by environment
    from pxr import Gf, Sdf, Tf, Usd, UsdGeom, Vt  # type: ignore

    HAS_PXR = True
except ImportError:  # pragma: no cover - exercised only without USD installed
    Gf = Sdf = Tf = Usd = UsdGeom = Vt = None  # type: ignore
    HAS_PXR = False

try:  # pragma: no cover - import guard exercised only by environment
    import omni.kit.undo as _kit_undo  # type: ignore

    HAS_KIT_UNDO = True
except ImportError:  # pragma: no cover - exercised only without Kit installed
    _kit_undo = None  # type: ignore
    HAS_KIT_UNDO = False

from .models import Placement

__all__ = [
    "ScatterLayerError",
    "ScatterLayerWriter",
    "SCATTER_LAYER_NAME",
    "SCATTER_ROOT_PATH",
    "SCATTER_SOURCES_PATH",
]

_LOGGER = logging.getLogger(__name__)

# File name of the dedicated sublayer that holds every scatter placement.
SCATTER_LAYER_NAME = "scatter.usda"

# All authored placements live beneath this scope. Parented under /RootNode
# (the capture root, identity transform) so (a) the toolkit's HdRemix delegate
# renders them at world coordinates and (b) they live under /RootNode where the
# Remix runtime looks for mod geometry.
SCATTER_ROOT_PATH = "/RootNode/ScatterBrush"

# Whether scattered clumps are authored as USD-native instances
# (``instanceable = true``, sharing one composed prototype) or as independent
# referencing Xforms.
#
# The toolkit's HdRemix delegate renders a native-instance prototype using the
# instance set captured at first sync, so clumps authored by *later* strokes are
# never drawn -- only the very first stroke of a session appears (confirmed:
# every stroke authors correct, unique prims to disk, but only stroke 1 renders).
# E-Man's proven runtime pattern is NON-instanceable referencing Xforms: each
# clump is an independent prim, so every stroke shows immediately. Keep this
# ``False`` unless/until HdRemix is confirmed to pick up incremental instances.
USE_NATIVE_INSTANCING = False

# Whether to raise each clump so the asset's bounding-box base sits on the
# picked ground point. Disabled by default: hero grass assets author roots/dirt
# *below* their origin (bbox min Z is negative), so aligning the bbox base to
# the ground lifts the clump into a floating mound / staircase. Placing the
# asset origin at the hit point matches the asset's authored ground line.
GROUND_BASE_ALIGN = False

# Imported file-based source assets live here as non-rendered ``class`` prims
# (used only for palette validation; instances reference the asset file).
SCATTER_SOURCES_PATH = "/ScatterBrushSources"

# Variant set authored on /RootNode so the toolkit and runtime each get the
# representation they can render (they load DIFFERENT root files):
#   * "pi"    -> a UsdGeomPointInstancer nested under mesh_<hash> (the runtime
#               fast path: shared BLAS + GPU culling; rtx_mod_usd.cpp
#               ::processPointInstancer). This is the DEFAULT selection, baked in
#               the mod chain, so the runtime (loads mod.usda) gets it.
#   * "xform" -> individual ``def Xform`` clumps (rendered + selectable in the
#               toolkit's usdImaging, which can't render a PI under a captured
#               mesh). The toolkit (loads the workfile) authors a "xform" override.
# This is the verified renderer-split from scatter_to_pointinstancer_v4 / the
# scatter-pointinstancer notes, done live by the tool instead of a post-script.
SCATTER_VARIANT_SET = "scatterImpl"
SCATTER_VARIANT_PI = "pi"
SCATTER_VARIANT_XFORM = "xform"

# Proper-fix authoring switch. When True, ``author_placements`` emits a single
# clean-path, WORLD-SPACE ``UsdGeomPointInstancer`` per asset under
# ``/RootNode/ScatterBrush`` -- a real PointInstancer with no ``mesh_<hash>``
# nesting and no variant set. Both renderers then draw the SAME prim:
#   * the toolkit (HdRemix) renders it as a native PointInstancer (already works
#     for clean-path PIs), and
#   * the dxvk-remix runtime renders it via the world-anchored instancer pump
#     (``SceneManager::submitWorldAnchoredInstancers``, gated by the
#     ``rtx.enableWorldAnchoredInstancers`` option), which scans
#     ``/RootNode/ScatterBrush`` for PointInstancers and submits them every frame
#     from their USD world transform.
# This retires the ``pi``/``xform`` variant workaround (and the
# ``set_toolkit_variant`` workfile override). Left ``False`` until a dxvk-remix
# build carrying the world-anchored instancer pump is verified in-game; flip to
# ``True`` after that build is confirmed. Until then the proven variant workaround
# remains the default so the runtime never regresses.
USE_WORLD_ANCHORED_PI = False

# Characters that are not legal in a USD prim name are collapsed to "_".
_INVALID_NAME_CHARS = re.compile(r"[^A-Za-z0-9_]")


class ScatterLayerError(RuntimeError):
    """Raised when the scatter layer cannot be created or is not writable.

    The brush surfaces this to the user and aborts the stroke, leaving every
    layer unchanged (design "Scenario: Scatter layer cannot be created or is
    read-only").
    """


def _make_valid_prim_name(raw: str) -> str:
    """Turn an arbitrary string into a legal, non-empty USD prim name."""
    if HAS_PXR:
        # Tf.MakeValidIdentifier guarantees a valid, non-empty identifier.
        return Tf.MakeValidIdentifier(raw)
    cleaned = _INVALID_NAME_CHARS.sub("_", raw)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return cleaned


class ScatterLayerWriter:
    """Authors placements into a dedicated ``scatter.usda`` sublayer.

    Args:
        stage: The open ``Usd.Stage`` to author into.
        mod_layer: The mod/replacement ``Sdf.Layer`` that owns the scatter
            sublayer. Must be in the stage's layer stack and writable.
    """

    def __init__(self, stage: "Usd.Stage", mod_layer: "Sdf.Layer") -> None:
        if not HAS_PXR:  # pragma: no cover - environment without USD
            raise ScatterLayerError(
                "pxr (USD) is not available; ScatterLayerWriter requires a real Usd.Stage"
            )
        if stage is None:
            raise ScatterLayerError("a Usd.Stage is required to author placements")
        if mod_layer is None:
            # Requirement 10.5: a mod layer is required as an edit target.
            raise ScatterLayerError("a mod layer is required to author placements")

        self._stage = stage
        self._mod_layer = mod_layer
        self._scatter_layer: Optional["Sdf.Layer"] = None
        # Monotonic counter that makes generated prim names unique within this
        # writer; uniqueness against the live stage is also verified per prim so
        # placements accumulate additively across strokes (Property 9).
        self._name_counter = 0
        # Cache of imported file -> source class-prim path, so re-picking the
        # same file reuses one source prim instead of duplicating it.
        self._source_by_file: dict = {}
        # Reverse map: source prim path -> its on-disk asset file (so the
        # PointInstancer prototype can reference the file directly).
        self._file_by_source: dict = {}
        # Source prim path -> the asset's max bounding dimension (world units),
        # measured on import. Kept for reference/diagnostics.
        self._size_by_source: dict = {}
        # Source prim path -> the asset's base Z (bbox min Z relative to its
        # origin), measured on import. Used to raise placements so the asset's
        # base sits flush on the picked ground point (origin-to-base differs per
        # asset, so this keeps clumps from floating above / sinking below).
        self._base_z_by_source: dict = {}
        # Source prim path -> extracted ghost-preview geometry (cached):
        # {"points": [(x,y,z)...], "counts": [...], "indices": [...]} in the
        # asset's local space, or None when no geometry could be read. Drawn as
        # a translucent hologram by the paint overlay; extracted lazily once.
        self._mesh_by_source: dict = {}
        # Captured mesh scope (/RootNode/meshes/mesh_<hash>) the current stroke
        # authors under. Placements are authored beneath it in the mesh's OBJECT
        # space (via ``_target_inv``) so the mesh's captured instance transform
        # places them back at the world hit point -- which is what makes them
        # render correctly in BOTH the toolkit and the dxvk-remix runtime. When
        # None, a top-level scope is used (toolkit-only fallback).
        self._target_mesh: Optional[str] = None
        # Inverse of the target mesh instance's world transform (world->object).
        self._target_inv = None

    def set_target_mesh(self, mesh_path: Optional[str], inverse_xform=None) -> None:
        """Set the captured mesh scope (and its world->object inverse transform).

        ``inverse_xform`` is the inverse of the captured instance's world
        transform; placements' world positions are mapped through it so they
        land in the mesh's object space (the instance transform then restores
        the world position). ``None`` authors world coordinates directly (only
        correct when the instance transform is identity).
        """
        self._target_mesh = mesh_path or None
        self._target_inv = inverse_xform

    # --------------------------------------------------------- source assets

    def import_source_asset(self, asset_file_path: str) -> str:
        """Author a non-rendered ``class`` prim that references a USD file.

        Brings an on-disk source asset onto the stage so the brush can scatter
        it: the returned prim path resolves to a referenceable (but not imaged)
        ``class`` prim that references ``asset_file_path``. Scattered instances
        then internal-reference this prim (see :meth:`author_placements`), so the
        geometry composes in without being copied. Authored into the scatter
        sublayer; re-importing the same file returns the existing source prim.

        Args:
            asset_file_path: Absolute path to a ``.usd``/``.usda``/``.usdc``/
                ``.usdz`` file.

        Returns:
            The on-stage prim path of the source ``class`` prim.

        Raises:
            ScatterLayerError: if the path is empty or the scatter layer cannot
                be created / is read-only.
        """
        if not isinstance(asset_file_path, str) or not asset_file_path:
            raise ScatterLayerError("an asset file path is required")

        normalized = asset_file_path.replace("\\", "/")
        cached = self._source_by_file.get(normalized)
        if cached is not None and self._stage.GetPrimAtPath(cached).IsValid():
            return cached

        layer = self.ensure_scatter_layer()
        base_name = _make_valid_prim_name(
            os.path.splitext(os.path.basename(normalized))[0] or "asset"
        )

        with Usd.EditContext(self._stage, Usd.EditTarget(layer)):
            path = f"{SCATTER_SOURCES_PATH}/{base_name}"
            suffix = 0
            while self._stage.GetPrimAtPath(path).IsValid():
                suffix += 1
                path = f"{SCATTER_SOURCES_PATH}/{base_name}_{suffix}"
            # 'class' specifier: referenceable but never rendered on its own.
            class_prim = self._stage.CreateClassPrim(Sdf.Path(path))
            # External reference to the file (uses the file's defaultPrim).
            class_prim.GetReferences().AddReference(assetPath=asset_file_path)
            # Remember the on-disk file so the PointInstancer prototype can
            # reference it directly (runtime-friendly, avoids class indirection).
            try:
                class_prim.SetCustomDataByKey("scatterSourceFile", asset_file_path)
            except Exception:  # noqa: BLE001
                pass

        # Measure the asset's bounds: largest dimension (kept for reference) and
        # the offset from its origin to its base, so placements can be raised to
        # sit flush on the ground. Origin-to-base differs per asset (GroundCover's
        # origin is ~6u above its base; CloversPack's is at its base).
        size, base_z = self._measure_asset_bounds(asset_file_path)
        prim = self._stage.GetPrimAtPath(path)
        if size:
            self._size_by_source[path] = size
            try:
                prim.SetCustomDataByKey("scatterSourceSize", size)
            except Exception:  # noqa: BLE001
                pass
        if base_z is not None:
            self._base_z_by_source[path] = base_z
            try:
                prim.SetCustomDataByKey("scatterSourceBaseZ", base_z)
            except Exception:  # noqa: BLE001
                pass

        self._source_by_file[normalized] = path
        self._file_by_source[path] = asset_file_path
        return path

    def _measure_asset_bounds(self, asset_file_path: str):
        """Return ``(largest_dim, min_z)`` for the asset, or ``(None, None)``.

        Opens the asset on its own stage and computes the default prim's aligned
        world bound. ``largest_dim`` is the biggest axis size; ``min_z`` is the
        bound's minimum Z -- the asset's base relative to its origin (negative
        when geometry sits below the origin, the common case). Best-effort:
        returns ``(None, None)`` if it cannot be measured.
        """
        try:  # pragma: no cover - requires a real asset + USD runtime
            asset_stage = Usd.Stage.Open(asset_file_path)
            if asset_stage is None:
                return None, None
            target = asset_stage.GetDefaultPrim() or asset_stage.GetPseudoRoot()
            cache = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
            )
            rng = cache.ComputeWorldBound(target).ComputeAlignedRange()
            if rng.IsEmpty():
                return None, None
            sz = rng.GetSize()
            largest = max(abs(sz[0]), abs(sz[1]), abs(sz[2]))
            largest = float(largest) if largest > 1e-6 else None
            min_z = float(rng.GetMin()[2])
            return largest, min_z
        except Exception:  # noqa: BLE001
            return None, None

    def _asset_base_z(self, asset_prim_path: str) -> float:
        """Return the asset's base Z (bbox min Z) relative to its origin.

        Negative when geometry extends below the origin. A placement is raised
        by ``-base_z * scale`` so the asset's base sits on the picked ground
        point rather than floating above or sinking below it. Returns ``0.0``
        when unknown (no offset).
        """
        base_z = self._base_z_by_source.get(asset_prim_path)
        if base_z is None:
            src_prim = self._stage.GetPrimAtPath(asset_prim_path)
            if src_prim and src_prim.IsValid():
                try:
                    base_z = src_prim.GetCustomDataByKey("scatterSourceBaseZ")
                except Exception:  # noqa: BLE001
                    base_z = None
        try:
            return float(base_z)
        except (TypeError, ValueError):
            return 0.0

    def asset_size(self, asset_prim_path: str) -> Optional[float]:
        """Return the asset's largest bounding dimension (world units), or ``None``.

        Surfaced for the ghost-preview overlay so each ghost marker can be sized
        to the asset's real footprint. Prefers the value measured on import;
        falls back to the ``scatterSourceSize`` customData authored on the source
        prim (so it works for assets imported in a previous session). Returns
        ``None`` when the size is unknown (the overlay then uses a default).
        """
        size = self._size_by_source.get(asset_prim_path)
        if size is None:
            src_prim = self._stage.GetPrimAtPath(asset_prim_path)
            if src_prim and src_prim.IsValid():
                try:
                    size = src_prim.GetCustomDataByKey("scatterSourceSize")
                except Exception:  # noqa: BLE001
                    size = None
        try:
            size = float(size)
        except (TypeError, ValueError):
            return None
        return size if size > 1e-6 else None

    # Cap on ghost-preview geometry per asset: above this many face-vertex
    # indices the hologram falls back to a bounding box, so a high-poly asset
    # can't stall the viewport overlay (it redraws on every hover move).
    _MESH_INDEX_BUDGET = 6000

    def asset_mesh(self, asset_prim_path: str):
        """Return cached ghost-preview geometry for an asset, or ``None``.

        The result is ``{"points", "counts", "indices"}`` describing the asset's
        polygons in its own local space (the frame a placement's translate/orient
        /scale acts on), so the paint overlay can draw a translucent hologram of
        the *real* object at each clump. Extracted once per asset and cached;
        high-poly assets fall back to a bounding box (see ``_MESH_INDEX_BUDGET``).
        Returns ``None`` only when no geometry at all could be read.
        """
        if not isinstance(asset_prim_path, str) or not asset_prim_path:
            return None
        if asset_prim_path in self._mesh_by_source:
            return self._mesh_by_source[asset_prim_path]
        result = None
        try:
            result = self._extract_asset_mesh(asset_prim_path)
        except Exception:  # noqa: BLE001 - preview geometry is best-effort
            result = None
        self._mesh_by_source[asset_prim_path] = result
        return result

    def _extract_asset_mesh(self, asset_prim_path: str):
        """Read polygon geometry for ``asset_prim_path`` (file source or stage)."""
        file_path = self._resolve_asset_file(asset_prim_path)
        if file_path:
            asset_stage = Usd.Stage.Open(file_path)
            if asset_stage is None:
                return None
            root = asset_stage.GetDefaultPrim() or asset_stage.GetPseudoRoot()
        else:
            asset_stage = self._stage
            root = self._stage.GetPrimAtPath(asset_prim_path)
        if root is None or not root.IsValid():
            return None
        return self._collect_mesh_under(root)

    def _collect_mesh_under(self, root):
        """Accumulate all UsdGeom.Mesh polygons under ``root`` in root-local space."""
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        root_inv = cache.GetLocalToWorldTransform(root).GetInverse()
        points: list = []
        counts: list = []
        indices: list = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            fvc = mesh.GetFaceVertexCountsAttr().Get()
            fvi = mesh.GetFaceVertexIndicesAttr().Get()
            if not pts or not fvc or not fvi:
                continue
            # mesh-local -> root-local (row-vector: p * meshL2W * root_inv).
            to_root = cache.GetLocalToWorldTransform(prim) * root_inv
            base = len(points)
            for p in pts:
                wp = to_root.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
                points.append((float(wp[0]), float(wp[1]), float(wp[2])))
            counts.extend(int(c) for c in fvc)
            indices.extend(base + int(i) for i in fvi)
            if len(indices) > self._MESH_INDEX_BUDGET:
                return self._box_mesh_under(root)  # too heavy -> bbox proxy
        if not (points and counts and indices):
            return self._box_mesh_under(root)
        return {"points": points, "counts": counts, "indices": indices}

    def _box_mesh_under(self, root):
        """Build a bounding-box polygon mesh (root-local) as a hologram fallback."""
        try:
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            root_inv = cache.GetLocalToWorldTransform(root).GetInverse()
            bbox = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
            )
            rng = bbox.ComputeWorldBound(root).ComputeAlignedRange()
            if rng.IsEmpty():
                return None
            mn, mx = rng.GetMin(), rng.GetMax()
        except Exception:  # noqa: BLE001
            return None
        # 8 corners of the world-space range, mapped into root-local space.
        corners_world = [
            (mn[0], mn[1], mn[2]), (mx[0], mn[1], mn[2]),
            (mx[0], mx[1], mn[2]), (mn[0], mx[1], mn[2]),
            (mn[0], mn[1], mx[2]), (mx[0], mn[1], mx[2]),
            (mx[0], mx[1], mx[2]), (mn[0], mx[1], mx[2]),
        ]
        points = []
        for c in corners_world:
            lp = root_inv.Transform(Gf.Vec3d(*c))
            points.append((float(lp[0]), float(lp[1]), float(lp[2])))
        # 6 quad faces (bottom, top, 4 sides).
        faces = [
            (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
        ]
        counts = [4] * len(faces)
        indices: list = []
        for f in faces:
            indices.extend(f)
        return {"points": points, "counts": counts, "indices": indices}

    def list_source_assets(self) -> List[str]:
        """Return the prim paths of imported source assets in the scatter layer.

        These ``class`` prims (under :data:`SCATTER_SOURCES_PATH`) persist inside
        ``scatter.usda`` with the saved project, so listing them lets the brush
        repopulate its palette across sessions.
        """
        if not HAS_PXR or self._stage is None:
            return []
        try:
            root = self._stage.GetPrimAtPath(SCATTER_SOURCES_PATH)
        except Exception:  # noqa: BLE001
            return []
        if not root or not root.IsValid():
            return []
        try:
            # Source prims are USD ``class`` (abstract) prims, which the default
            # GetChildren() predicate excludes -- use GetAllChildren() so they
            # are actually returned.
            children = getattr(root, "GetAllChildren", root.GetChildren)()
            return [str(child.GetPath()) for child in children]
        except Exception:  # noqa: BLE001
            return []

    def list_painttool_meshes(self) -> List[str]:
        """Return ``/RootNode/meshes/mesh_<hash>`` scopes carrying our variant set.

        Scans the scatter layer for every ``.../PaintTool`` prim that owns the
        ``scatterImpl`` variant set (i.e. a mesh this brush has painted) and
        returns its parent captured-mesh path. Used by the extension to author
        the toolkit ``xform`` override for ALL painted meshes on stage-open --
        not just the one under the cursor -- so the toolkit never composes the
        ``pi`` PointInstancer (which collides with HdRemix and spams
        ``usdImaging _GetUsdPrim``). Returns ``[]`` when nothing is painted yet
        or the scatter layer is unavailable.
        """
        if not HAS_PXR:
            return []
        layer = self._scatter_layer
        if layer is None:
            # Don't create the layer just to list; only inspect an existing one.
            if self._mod_layer is None or self._mod_layer.anonymous:
                return []
            mod_path = self._mod_layer.realPath or self._mod_layer.identifier
            scatter_path = os.path.join(os.path.dirname(mod_path), SCATTER_LAYER_NAME)
            layer = Sdf.Layer.FindOrOpen(scatter_path)
            if layer is None:
                return []
        meshes: List[str] = []
        seen = set()

        def walk(spec):
            for child in spec.nameChildren:
                if (
                    child.name == "PaintTool"
                    and SCATTER_VARIANT_SET in child.variantSets
                ):
                    mesh_path = child.path.GetParentPath().pathString
                    if mesh_path not in seen:
                        seen.add(mesh_path)
                        meshes.append(mesh_path)
                walk(child)

        try:
            walk(layer.pseudoRoot)
        except Exception:  # noqa: BLE001 - listing must never raise
            _LOGGER.debug("Scatter writer: could not list PaintTool meshes", exc_info=True)
        return meshes

    def get_prefs(self) -> dict:
        """Read persisted brush prefs from the scatter layer's customLayerData."""
        try:
            layer = self.ensure_scatter_layer()
        except ScatterLayerError:
            return {}
        try:
            data = layer.customLayerData or {}
            prefs = data.get("scatterBrush")
            return dict(prefs) if isinstance(prefs, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def set_prefs(self, prefs: dict) -> None:
        """Persist brush prefs into the scatter layer's customLayerData.

        Travels with the project (saved inside ``scatter.usda``), so settings and
        the asset palette restore the next time the project is opened and saved.
        """
        try:
            layer = self.ensure_scatter_layer()
        except ScatterLayerError:
            return
        try:
            data = dict(layer.customLayerData or {})
            data["scatterBrush"] = prefs
            layer.customLayerData = data
        except Exception:  # noqa: BLE001 - persistence must never break a stroke
            _LOGGER.debug("Scatter writer: could not persist prefs", exc_info=True)

    # ------------------------------------------------------------------ layer

    def ensure_scatter_layer(self) -> "Sdf.Layer":
        """Return the scatter sublayer, creating and attaching it on first use.

        Creates ``scatter.usda`` next to the mod layer (or an anonymous layer when
        the mod layer is itself anonymous, e.g. an in-memory test stage) and
        inserts it as the strongest sublayer of the mod layer.

        Raises:
            ScatterLayerError: if the mod layer or the scatter layer is read-only,
                or the layer cannot be created.
        """
        if self._scatter_layer is not None:
            # Guard against the cached layer having become read-only meanwhile.
            if not self._scatter_layer.permissionToEdit:
                raise ScatterLayerError(
                    f"scatter layer {self._scatter_layer.identifier!r} is read-only"
                )
            return self._scatter_layer

        if not self._mod_layer.permissionToEdit:
            # We cannot attach the sublayer without editing the mod layer.
            raise ScatterLayerError(
                f"mod layer {self._mod_layer.identifier!r} is read-only; "
                "cannot attach the scatter sublayer"
            )

        layer = self._create_or_find_layer()
        if layer is None:
            raise ScatterLayerError("failed to create the scatter layer")
        if not layer.permissionToEdit:
            raise ScatterLayerError(
                f"scatter layer {layer.identifier!r} is read-only"
            )

        self._attach_sublayer(layer)
        self._scatter_layer = layer
        return layer

    def _create_or_find_layer(self) -> Optional["Sdf.Layer"]:
        """Create (or reopen) the scatter layer file beside the mod layer."""
        if self._mod_layer.anonymous:
            # In-memory stage (tests / unsaved project): keep the sublayer
            # anonymous so no file is written to disk.
            return Sdf.Layer.CreateAnonymous(SCATTER_LAYER_NAME)

        mod_path = self._mod_layer.realPath or self._mod_layer.identifier
        scatter_path = os.path.join(os.path.dirname(mod_path), SCATTER_LAYER_NAME)
        # Reuse the file if a previous session already created it; otherwise
        # create it fresh. FindOrOpen returns None when the file does not exist.
        return Sdf.Layer.FindOrOpen(scatter_path) or Sdf.Layer.CreateNew(scatter_path)

    def _attach_sublayer(self, layer: "Sdf.Layer") -> None:
        """Insert ``layer`` as the strongest sublayer of the mod layer (idempotent)."""
        # Anonymous layers are referenced by identifier; file layers by a path
        # relative to the mod layer when possible, so the project stays portable.
        if layer.anonymous:
            sublayer_ref = layer.identifier
        else:
            mod_path = self._mod_layer.realPath or self._mod_layer.identifier
            mod_dir = os.path.dirname(mod_path)
            try:
                sublayer_ref = os.path.relpath(layer.realPath, mod_dir).replace(os.sep, "/")
            except ValueError:  # different drives on Windows -> fall back to absolute
                sublayer_ref = layer.identifier

        existing = list(self._mod_layer.subLayerPaths)
        if sublayer_ref in existing or layer.identifier in existing:
            return
        # Strongest position so scatter opinions win over weaker sublayers.
        self._mod_layer.subLayerPaths.insert(0, sublayer_ref)

    # -------------------------------------------------------------- authoring

    def author_placements(
        self, placements: List["Placement"], rebuild_pi: bool = True
    ) -> List[str]:
        """Author the painted clumps so BOTH renderers show them optimally.

        With a captured target mesh (the surface under the cursor) the clumps are
        authored into a ``scatterImpl`` variant set on ``/RootNode``:

        * ``xform`` variant -- individual ``def Xform`` clumps (toolkit: rendered
          + selectable; this is the editing source of truth);
        * ``pi`` variant -- a ``UsdGeomPointInstancer`` per group nested under
          ``mesh_<hash>`` (runtime fast path), regenerated from the xform clumps;
        * default selection ``pi`` (runtime). The toolkit overrides it to
          ``xform`` in the workfile (authored by the extension).

        Both variants are authored in the captured mesh's OBJECT space so the
        mesh's instance transform places them at the world hit point. With no
        target mesh, falls back to a toolkit-only ``/RootNode/ScatterBrush`` scope.

        Raises:
            ScatterLayerError: if the scatter layer cannot be created / is read-only.
        """
        if not placements:
            return []
        layer = self.ensure_scatter_layer()
        if USE_WORLD_ANCHORED_PI:
            return self._author_world_pi(placements, layer)
        if not self._target_mesh:
            return self._author_fallback(placements, layer)
        return self._author_variant(
            placements, layer, self._target_mesh, rebuild_pi=rebuild_pi
        )

    # -- shared placement helpers ---------------------------------------

    def _make_reference(self, asset_file, asset_prim_path):
        """Build the Sdf.Reference for a clump (relative file, else internal prim)."""
        if asset_file:
            return Sdf.Reference(assetPath=self._relative_asset_path(str(asset_file)))
        return Sdf.Reference(assetPath="", primPath=Sdf.Path(asset_prim_path))

    def _placement_trs(self, placement, asset_prim_path):
        """Return ``(object-space translate, orient Quatf, scale Vec3f, world Vec3d)``."""
        q = placement.orient
        qi = q.GetImaginary()
        orient = Gf.Quatf(
            float(q.GetReal()), Gf.Vec3f(float(qi[0]), float(qi[1]), float(qi[2]))
        )
        s = float(placement.scale)
        scale = Gf.Vec3f(s, s, s)
        t = placement.translate
        tz = float(t[2])
        if GROUND_BASE_ALIGN:
            tz -= self._asset_base_z(asset_prim_path) * s
        world_pt = Gf.Vec3d(float(t[0]), float(t[1]), tz)
        if self._target_mesh and self._target_inv is not None:
            translate = self._target_inv.Transform(world_pt)
        else:
            translate = Gf.Vec3d(world_pt)
        return translate, orient, scale, world_pt

    @staticmethod
    def _group_by_asset(placements):
        by_asset: dict = {}
        order: List[str] = []
        for placement in placements:
            key = placement.asset.prim_path
            if key not in by_asset:
                by_asset[key] = []
                order.append(key)
            by_asset[key].append(placement)
        return by_asset, order

    def _variantize(self, path: str, variant: str) -> str:
        """Rewrite a ``/RootNode/...`` path into the given scatterImpl variant."""
        rest = path[len("/RootNode"):].lstrip("/")
        sel = "{%s=%s}" % (SCATTER_VARIANT_SET, variant)
        return f"/RootNode{sel}{rest}" if rest else f"/RootNode{sel}"

    # -- toolkit-only fallback (no captured mesh) -----------------------

    def _author_fallback(self, placements, layer) -> List[str]:
        """Author plain clumps under /RootNode/ScatterBrush (renders in toolkit only)."""
        by_asset, order = self._group_by_asset(placements)
        prepared = []
        for asset_prim_path in order:
            asset_name = _make_valid_prim_name(
                asset_prim_path.rstrip("/").rsplit("/", 1)[-1] or "asset"
            )
            asset_file = self._resolve_asset_file(asset_prim_path)
            for placement in by_asset[asset_prim_path]:
                path = self._unique_path_under(SCATTER_ROOT_PATH, asset_name)
                reference = self._make_reference(asset_file, asset_prim_path)
                translate, orient, scale, world_pt = self._placement_trs(placement, asset_prim_path)
                prepared.append((path, reference, translate, orient, scale, world_pt))
        authored = [p[0] for p in prepared]
        with Sdf.ChangeBlock():
            scope_path = Sdf.Path(SCATTER_ROOT_PATH)
            for prefix in scope_path.GetPrefixes():
                aspec = Sdf.CreatePrimInLayer(layer, prefix)
                if aspec.specifier != Sdf.SpecifierDef:
                    aspec.specifier = Sdf.SpecifierDef
            layer.GetPrimAtPath(scope_path).typeName = "Scope"
            for path, reference, translate, orient, scale, world_pt in prepared:
                ps = Sdf.CreatePrimInLayer(layer, Sdf.Path(path))
                ps.specifier = Sdf.SpecifierDef
                ps.typeName = "Xform"
                try:
                    ps.kind = "component"
                except Exception:  # noqa: BLE001
                    pass
                try:
                    ps.SetInfo("customData", {"scatterWorldPos": Gf.Vec3d(world_pt)})
                except Exception:  # noqa: BLE001
                    pass
                ps.referenceList.prependedItems.append(reference)
                self._author_xform_ops_sdf(ps, translate, orient, scale)
        return authored

    # -- proper-fix authoring (clean-path world-space PointInstancer) ---

    def _author_world_pi(self, placements, layer) -> List[str]:
        """Author one clean-path, WORLD-SPACE ``UsdGeomPointInstancer`` per asset.

        The proper fix (replaces the ``pi``/``xform`` variant workaround): a real
        ``UsdGeomPointInstancer`` at ``/RootNode/ScatterBrush`` -- no ``mesh_<hash>``
        nesting, no variant set. The toolkit (HdRemix) renders it natively; the
        dxvk-remix runtime renders it via ``SceneManager::submitWorldAnchoredInstancers``
        (which scans ``/RootNode/ScatterBrush`` for PointInstancers and submits them
        every frame from their USD world transform). One authoring, both renderers,
        shared BLAS + GPU culling.

        Positions/orientations/scales are authored in WORLD space (the placement's
        world transform), so the instancer needs no parent transform -- the runtime's
        submit-time ``objectToWorld`` is identity.
        """
        by_asset, order = self._group_by_asset(placements)
        authored: List[str] = []
        with Sdf.ChangeBlock():
            # /RootNode stays an 'over' (capture root); /RootNode/ScatterBrush is a Scope.
            for prefix in Sdf.Path(SCATTER_ROOT_PATH).GetPrefixes():
                pspec = Sdf.CreatePrimInLayer(layer, prefix)
                if prefix.pathString == "/RootNode":
                    continue
                pspec.specifier = Sdf.SpecifierDef
            root_spec = layer.GetPrimAtPath(Sdf.Path(SCATTER_ROOT_PATH))
            root_spec.typeName = "Scope"

            for asset_prim_path in order:
                asset_name = _make_valid_prim_name(
                    asset_prim_path.rstrip("/").rsplit("/", 1)[-1] or "asset"
                )
                asset_file = self._resolve_asset_file(asset_prim_path)

                asset_scope = self._unique_path_under(SCATTER_ROOT_PATH, asset_name)
                ascope = Sdf.CreatePrimInLayer(layer, Sdf.Path(asset_scope))
                ascope.specifier = Sdf.SpecifierDef
                ascope.typeName = "Xform"

                instances_path = f"{asset_scope}/instances"
                pi_spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(instances_path))
                pi_spec.specifier = Sdf.SpecifierDef
                pi_spec.typeName = "PointInstancer"

                protos_path = f"{instances_path}/Prototypes"
                pscope = Sdf.CreatePrimInLayer(layer, Sdf.Path(protos_path))
                pscope.specifier = Sdf.SpecifierDef
                pscope.typeName = "Scope"

                # Single prototype per asset group (one asset -> proto_0).
                proto_path = f"{protos_path}/proto_0"
                pr = Sdf.CreatePrimInLayer(layer, Sdf.Path(proto_path))
                pr.specifier = Sdf.SpecifierDef
                pr.typeName = "Xform"
                try:
                    pr.kind = "component"
                except Exception:  # noqa: BLE001
                    pass
                pr.referenceList.prependedItems.append(
                    self._make_reference(asset_file, asset_prim_path)
                )

                positions = []
                orientations = []
                scales = []
                proto_indices = []
                for placement in by_asset[asset_prim_path]:
                    _t_obj, orient, scale, world_pt = self._placement_trs(
                        placement, asset_prim_path
                    )
                    positions.append(
                        Gf.Vec3f(float(world_pt[0]), float(world_pt[1]), float(world_pt[2]))
                    )
                    oi = orient.GetImaginary()
                    orientations.append(
                        Gf.Quath(
                            float(orient.GetReal()),
                            float(oi[0]), float(oi[1]), float(oi[2]),
                        )
                    )
                    scales.append(
                        Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2]))
                    )
                    proto_indices.append(0)

                self._author_pi_attrs(
                    pi_spec, positions, orientations, scales, proto_indices,
                    [Sdf.Path(proto_path)],
                )
                authored.append(instances_path)
        return authored

    # -- variant authoring (xform clumps + pi PointInstancer) -----------

    def _pt_variant_path(self, target, variant, sub="") -> str:
        """Path inside the PaintTool ``scatterImpl`` variant.

        The variant set lives on the small ``{mesh}/PaintTool`` prim we own (NOT
        on /RootNode) so editing it only recomposes that subtree -- not the whole
        captured stage. ``sub`` is relative to PaintTool, e.g.
        ``"asset/instances/inst_0"``.
        """
        sel = "{%s=%s}" % (SCATTER_VARIANT_SET, variant)
        return f"{target}/PaintTool{sel}{sub}"

    def _author_variant(self, placements, layer, target, rebuild_pi=True) -> List[str]:
        by_asset, order = self._group_by_asset(placements)
        prepared = []  # (xform_variant_path, reference, translate, orient, scale, world_pt)
        def_containers: List[str] = []
        # Per-asset entries for the INCREMENTAL pi append (mirrors the tuple shape
        # ``_rebuild_pi_variant`` reads back from the xform clumps), so the runtime
        # PointInstancer is grown by just this batch instead of rebuilt from all
        # clumps every author call.
        new_groups: dict = {}  # asset_name -> [(translate, orient, scale, ref_asset, ref_prim)]
        for asset_prim_path in order:
            asset_name = _make_valid_prim_name(
                asset_prim_path.rstrip("/").rsplit("/", 1)[-1] or "asset"
            )
            instances_scope = self._pt_variant_path(
                target, SCATTER_VARIANT_XFORM, f"{asset_name}/instances"
            )
            for c in (asset_name, f"{asset_name}/instances"):
                cv = self._pt_variant_path(target, SCATTER_VARIANT_XFORM, c)
                if cv not in def_containers:
                    def_containers.append(cv)
            asset_file = self._resolve_asset_file(asset_prim_path)
            ref_asset = self._relative_asset_path(str(asset_file)) if asset_file else ""
            ref_prim = None if asset_file else asset_prim_path
            grp = new_groups.setdefault(asset_name, [])
            for placement in by_asset[asset_prim_path]:
                path = self._unique_variant_path(layer, instances_scope, "inst")
                reference = self._make_reference(asset_file, asset_prim_path)
                translate, orient, scale, world_pt = self._placement_trs(placement, asset_prim_path)
                prepared.append((path, reference, translate, orient, scale, world_pt))
                grp.append((translate, orient, scale, ref_asset, ref_prim))

        authored = [p[0] for p in prepared]

        with Sdf.ChangeBlock():
            self._ensure_variant_scaffold(layer, target)
            for cpath in def_containers:
                cspec = Sdf.CreatePrimInLayer(layer, Sdf.Path(cpath))
                cspec.specifier = Sdf.SpecifierDef
                cspec.typeName = "Xform"
            for path, reference, translate, orient, scale, world_pt in prepared:
                ps = Sdf.CreatePrimInLayer(layer, Sdf.Path(path))
                ps.specifier = Sdf.SpecifierDef
                ps.typeName = "Xform"
                try:
                    ps.kind = "component"
                except Exception:  # noqa: BLE001
                    pass
                try:
                    ps.SetInfo("customData", {"scatterWorldPos": Gf.Vec3d(world_pt)})
                except Exception:  # noqa: BLE001
                    pass
                ps.referenceList.prependedItems.append(reference)
                self._author_xform_ops_sdf(ps, translate, orient, scale)

        # Grow the pi variant (PointInstancer) by appending just this batch instead
        # of rebuilding it from every clump (O(added), not O(total)). ``rebuild_pi``
        # is honoured for parity; erase/heal still use the full ``_rebuild_pi_variant``.
        if rebuild_pi:
            self._append_pi_groups(layer, target, new_groups)
        return authored

    def _append_pi_groups(self, layer, target, new_groups) -> None:
        """Append new placements to the per-asset ``pi`` PointInstancer(s).

        The incremental counterpart to :meth:`_rebuild_pi_variant`: rather than
        deleting and regenerating every instancer from all clumps, it reads each
        affected instancer's existing ``positions``/``orientations``/``scales``/
        ``protoIndices`` arrays and appends only ``new_groups`` to them. Cost is
        proportional to the batch size, not the total scatter already authored,
        so per-stroke (and mid-stroke flush) authoring stays cheap as a scene
        fills. The full rebuild remains the self-healing path used by erase/heal,
        which overwrites these arrays from the xform source of truth.
        """
        if not new_groups:
            return
        # --- read existing instancer state (Sdf reads; outside the ChangeBlock) ---
        state = {}  # asset_name -> dict(positions, orientations, scales, proto_indices, proto_targets, ref_index)
        for asset_name, entries in new_groups.items():
            if not entries:
                continue
            instances_path = self._pt_variant_path(
                target, SCATTER_VARIANT_PI, f"{asset_name}/instances"
            )
            pi_spec = layer.GetPrimAtPath(Sdf.Path(instances_path))
            positions: list = []
            orientations: list = []
            scales: list = []
            proto_indices: list = []
            proto_targets: list = []
            ref_index: dict = {}
            if pi_spec is not None:
                positions = list(self._read_attr_default(layer, pi_spec.path, "positions") or [])
                orientations = list(self._read_attr_default(layer, pi_spec.path, "orientations") or [])
                scales = list(self._read_attr_default(layer, pi_spec.path, "scales") or [])
                proto_indices = list(self._read_attr_default(layer, pi_spec.path, "protoIndices") or [])
                rel = pi_spec.relationships.get("prototypes")
                if rel is not None:
                    proto_targets = [str(t) for t in rel.targetPathList.explicitItems]
                # Map (ref_asset, ref_prim) -> proto index from the existing proto
                # specs (read at the pi-VARIANT path; the rel targets are composed,
                # selector-free paths that have no spec in this layer).
                protos_variant = self._pt_variant_path(
                    target, SCATTER_VARIANT_PI, f"{asset_name}/instances/Prototypes"
                )
                pscope_spec = layer.GetPrimAtPath(Sdf.Path(protos_variant))
                if pscope_spec is not None:
                    for child in pscope_spec.nameChildren:
                        m = re.match(r"proto_(\d+)$", child.name)
                        if not m:
                            continue
                        ra, rp = self._first_reference(child)
                        ref_index[(ra or "", rp or "")] = int(m.group(1))
            state[asset_name] = dict(
                positions=positions, orientations=orientations, scales=scales,
                proto_indices=proto_indices, proto_targets=proto_targets, ref_index=ref_index,
            )

        # --- author the appended arrays (own ChangeBlock; Sdf writes only) ---
        with Sdf.ChangeBlock():
            self._ensure_variant_scaffold(layer, target)
            for asset_name, entries in new_groups.items():
                if not entries:
                    continue
                st = state[asset_name]
                positions = st["positions"]
                orientations = st["orientations"]
                scales = st["scales"]
                proto_indices = st["proto_indices"]
                proto_targets = st["proto_targets"]
                ref_index = st["ref_index"]

                asset_scope = self._pt_variant_path(target, SCATTER_VARIANT_PI, asset_name)
                instances_path = f"{asset_scope}/instances"
                protos_path = f"{instances_path}/Prototypes"
                composed_protos = f"{target}/PaintTool/{asset_name}/instances/Prototypes"

                pi_spec = layer.GetPrimAtPath(Sdf.Path(instances_path))
                if pi_spec is None:
                    aspec = Sdf.CreatePrimInLayer(layer, Sdf.Path(asset_scope))
                    aspec.specifier = Sdf.SpecifierDef
                    aspec.typeName = "Xform"
                    pi_spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(instances_path))
                    pi_spec.specifier = Sdf.SpecifierDef
                    pi_spec.typeName = "PointInstancer"
                    pscope = Sdf.CreatePrimInLayer(layer, Sdf.Path(protos_path))
                    pscope.specifier = Sdf.SpecifierDef
                    pscope.typeName = "Scope"

                for (tr, orient, scale, ref_asset, ref_prim) in entries:
                    key = (ref_asset or "", ref_prim or "")
                    if key not in ref_index:
                        idx = len(proto_targets)
                        ref_index[key] = idx
                        proto_path = f"{protos_path}/proto_{idx}"
                        pr = Sdf.CreatePrimInLayer(layer, Sdf.Path(proto_path))
                        pr.specifier = Sdf.SpecifierDef
                        pr.typeName = "Xform"
                        try:
                            pr.kind = "component"
                        except Exception:  # noqa: BLE001
                            pass
                        if ref_asset:
                            pr.referenceList.prependedItems.append(
                                Sdf.Reference(assetPath=ref_asset)
                            )
                        elif ref_prim:
                            pr.referenceList.prependedItems.append(
                                Sdf.Reference(assetPath="", primPath=Sdf.Path(ref_prim))
                            )
                        proto_targets.append(f"{composed_protos}/proto_{idx}")
                    idx = ref_index[key]
                    positions.append(Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2])))
                    if orient is not None:
                        oi = orient.GetImaginary()
                        orientations.append(
                            Gf.Quath(
                                float(orient.GetReal()),
                                float(oi[0]), float(oi[1]), float(oi[2]),
                            )
                        )
                    else:
                        orientations.append(Gf.Quath(1.0, 0.0, 0.0, 0.0))
                    if scale is not None:
                        scales.append(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
                    else:
                        scales.append(Gf.Vec3f(1.0, 1.0, 1.0))
                    proto_indices.append(idx)

                self._set_pi_attrs(
                    pi_spec, positions, orientations, scales, proto_indices,
                    [Sdf.Path(p) for p in proto_targets],
                )

    @staticmethod
    def _set_pi_attrs(pi_spec, positions, orientations, scales, proto_indices, proto_targets):
        """Idempotently set the PointInstancer attrs/rel (set-or-create defaults).

        Unlike :meth:`_author_pi_attrs` (which creates fresh AttributeSpecs on a
        just-created instancer), this reuses existing specs so it is safe to call
        repeatedly on the SAME instancer across incremental appends.
        """
        def _set(name, type_name, value):
            attr = pi_spec.attributes.get(name)
            if attr is None:
                attr = Sdf.AttributeSpec(pi_spec, name, type_name)
            attr.default = value

        _set("positions", Sdf.ValueTypeNames.Point3fArray, Vt.Vec3fArray(positions))
        _set("orientations", Sdf.ValueTypeNames.QuathArray, Vt.QuathArray(orientations))
        _set("scales", Sdf.ValueTypeNames.Float3Array, Vt.Vec3fArray(scales))
        _set("protoIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray(proto_indices))
        rel = pi_spec.relationships.get("prototypes")
        if rel is None:
            rel = Sdf.RelationshipSpec(pi_spec, "prototypes")
        rel.targetPathList.explicitItems[:] = list(proto_targets)

    def _unique_variant_path(self, layer, scope_variant_path, base) -> str:
        """Fresh ``{scope}/{base}_{n}`` path unique among the layer's variant specs."""
        while True:
            candidate = f"{scope_variant_path}/{base}_{self._name_counter}"
            self._name_counter += 1
            if layer.GetPrimAtPath(Sdf.Path(candidate)) is None:
                return candidate

    def _ensure_variant_scaffold(self, layer, target) -> None:
        """Ensure ``{target}/PaintTool`` has the scatterImpl variantSet (default ``pi``).

        Capture anchors (RootNode, meshes, mesh_<hash>) are authored as plain
        ``over`` (no variant), so they never recompose; only the small PaintTool
        prim carries the variant set.
        """
        for prefix in Sdf.Path(target).GetPrefixes():
            Sdf.CreatePrimInLayer(layer, prefix)  # specifier stays over
        pt = Sdf.CreatePrimInLayer(layer, Sdf.Path(f"{target}/PaintTool"))
        pt.specifier = Sdf.SpecifierDef
        pt.typeName = "Xform"
        if SCATTER_VARIANT_SET not in pt.variantSets:
            vset = Sdf.VariantSetSpec(pt, SCATTER_VARIANT_SET)
            Sdf.VariantSpec(vset, SCATTER_VARIANT_XFORM)
            Sdf.VariantSpec(vset, SCATTER_VARIANT_PI)
        names = pt.variantSetNameList
        existing = (
            list(names.prependedItems)
            + list(names.explicitItems)
            + list(names.appendedItems)
        )
        if SCATTER_VARIANT_SET not in existing:
            names.prependedItems.append(SCATTER_VARIANT_SET)
        if pt.variantSelections.get(SCATTER_VARIANT_SET) != SCATTER_VARIANT_PI:
            pt.variantSelections[SCATTER_VARIANT_SET] = SCATTER_VARIANT_PI

    def _read_attr_default(self, layer, prim_path, name):
        attr = layer.GetAttributeAtPath(prim_path.AppendProperty(name))
        return attr.default if attr is not None else None

    @staticmethod
    def _first_reference(spec):
        rop = spec.referenceList
        for r in list(rop.prependedItems) + list(rop.explicitItems) + list(rop.appendedItems):
            return (r.assetPath or None, str(r.primPath) if r.primPath else None)
        return (None, None)

    def _rebuild_pi_variant(self, layer, target) -> None:
        """Regenerate the ``pi`` variant PointInstancer(s) from the xform clumps.

        Reads the per-asset instance groups from the ``xform`` variant and
        authors one ``UsdGeomPointInstancer`` per group under the same nested
        path in the ``pi`` variant (object-space arrays the runtime composes via
        the captured instance transform). Full rebuild of this target's groups.
        """
        # --- read xform-variant groups (Sdf reads; outside any ChangeBlock) ---
        xform_painttool = self._pt_variant_path(target, SCATTER_VARIANT_XFORM, "")
        pt_spec = layer.GetPrimAtPath(Sdf.Path(xform_painttool))
        groups = {}  # asset_name -> list of (translate, orient, scale, ref_asset, ref_prim)
        if pt_spec is not None:
            for asset_spec in pt_spec.nameChildren:
                inst_parent = layer.GetPrimAtPath(asset_spec.path.AppendChild("instances"))
                if inst_parent is None:
                    continue
                entries = []
                for inst in inst_parent.nameChildren:
                    tr = self._read_attr_default(layer, inst.path, "xformOp:translate")
                    if tr is None:
                        continue
                    orient = self._read_attr_default(layer, inst.path, "xformOp:orient")
                    scale = self._read_attr_default(layer, inst.path, "xformOp:scale")
                    ref_asset, ref_prim = self._first_reference(inst)
                    entries.append((tr, orient, scale, ref_asset, ref_prim))
                if entries:
                    groups[asset_spec.name] = entries

        # --- author the pi variant (own ChangeBlock; Sdf writes only) ---
        with Sdf.ChangeBlock():
            self._ensure_variant_scaffold(layer, target)
            pi_root = self._pt_variant_path(target, SCATTER_VARIANT_PI, "")
            pi_root_spec = layer.GetPrimAtPath(Sdf.Path(pi_root))
            if pi_root_spec is not None:
                for child_name in [c.name for c in pi_root_spec.nameChildren]:
                    del pi_root_spec.nameChildren[child_name]
            for asset_name, entries in groups.items():
                asset_scope = self._pt_variant_path(target, SCATTER_VARIANT_PI, asset_name)
                aspec = Sdf.CreatePrimInLayer(layer, Sdf.Path(asset_scope))
                aspec.specifier = Sdf.SpecifierDef
                aspec.typeName = "Xform"
                instances_path = f"{asset_scope}/instances"
                pi_spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(instances_path))
                pi_spec.specifier = Sdf.SpecifierDef
                pi_spec.typeName = "PointInstancer"
                protos_path = f"{instances_path}/Prototypes"
                pscope = Sdf.CreatePrimInLayer(layer, Sdf.Path(protos_path))
                pscope.specifier = Sdf.SpecifierDef
                pscope.typeName = "Scope"
                # Relationship targets cannot contain variant selectors, so the
                # prototypes rel points at the COMPOSED (selector-free) paths.
                composed_protos = f"{target}/PaintTool/{asset_name}/instances/Prototypes"

                ref_index = {}
                proto_targets = []
                positions = []
                orientations = []
                scales = []
                proto_indices = []
                for (tr, orient, scale, ref_asset, ref_prim) in entries:
                    key = (ref_asset or "", ref_prim or "")
                    if key not in ref_index:
                        idx = len(proto_targets)
                        ref_index[key] = idx
                        proto_path = f"{protos_path}/proto_{idx}"
                        pr = Sdf.CreatePrimInLayer(layer, Sdf.Path(proto_path))
                        pr.specifier = Sdf.SpecifierDef
                        pr.typeName = "Xform"
                        try:
                            pr.kind = "component"
                        except Exception:  # noqa: BLE001
                            pass
                        if ref_asset:
                            pr.referenceList.prependedItems.append(
                                Sdf.Reference(assetPath=ref_asset)
                            )
                        elif ref_prim:
                            pr.referenceList.prependedItems.append(
                                Sdf.Reference(assetPath="", primPath=Sdf.Path(ref_prim))
                            )
                        proto_targets.append(Sdf.Path(f"{composed_protos}/proto_{idx}"))
                    idx = ref_index[key]
                    positions.append(Gf.Vec3f(float(tr[0]), float(tr[1]), float(tr[2])))
                    if orient is not None:
                        oi = orient.GetImaginary()
                        orientations.append(
                            Gf.Quath(
                                float(orient.GetReal()),
                                float(oi[0]), float(oi[1]), float(oi[2]),
                            )
                        )
                    else:
                        orientations.append(Gf.Quath(1.0, 0.0, 0.0, 0.0))
                    if scale is not None:
                        scales.append(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
                    else:
                        scales.append(Gf.Vec3f(1.0, 1.0, 1.0))
                    proto_indices.append(idx)

                self._author_pi_attrs(
                    pi_spec, positions, orientations, scales, proto_indices, proto_targets
                )

    @staticmethod
    def _author_pi_attrs(pi_spec, positions, orientations, scales, proto_indices, proto_targets):
        """Author the UsdGeomPointInstancer attributes/relationship via Sdf."""
        pa = Sdf.AttributeSpec(pi_spec, "positions", Sdf.ValueTypeNames.Point3fArray)
        pa.default = Vt.Vec3fArray(positions)
        oa = Sdf.AttributeSpec(pi_spec, "orientations", Sdf.ValueTypeNames.QuathArray)
        oa.default = Vt.QuathArray(orientations)
        sa = Sdf.AttributeSpec(pi_spec, "scales", Sdf.ValueTypeNames.Float3Array)
        sa.default = Vt.Vec3fArray(scales)
        ia = Sdf.AttributeSpec(pi_spec, "protoIndices", Sdf.ValueTypeNames.IntArray)
        ia.default = Vt.IntArray(proto_indices)
        rel = Sdf.RelationshipSpec(pi_spec, "prototypes")
        rel.targetPathList.explicitItems[:] = list(proto_targets)

    @staticmethod
    def _author_xform_ops_sdf(prim_spec, translate, orient, scale) -> None:
        """Author the translate/orient/scale xformOp stack via the Sdf API.

        Equivalent to ``UsdGeom.Xformable``'s ``AddTranslateOp``/``AddOrientOp``/
        ``AddScaleOp`` (double3 / quatf / float3) plus the uniform
        ``xformOpOrder`` token array, but written with low-level Sdf specs so it
        is safe inside an ``Sdf.ChangeBlock`` (no stage round-trips).
        """
        translate_attr = Sdf.AttributeSpec(
            prim_spec, "xformOp:translate", Sdf.ValueTypeNames.Double3
        )
        translate_attr.default = translate
        orient_attr = Sdf.AttributeSpec(
            prim_spec, "xformOp:orient", Sdf.ValueTypeNames.Quatf
        )
        orient_attr.default = orient
        scale_attr = Sdf.AttributeSpec(
            prim_spec, "xformOp:scale", Sdf.ValueTypeNames.Float3
        )
        scale_attr.default = scale
        order_attr = Sdf.AttributeSpec(
            prim_spec,
            "xformOpOrder",
            Sdf.ValueTypeNames.TokenArray,
            Sdf.VariabilityUniform,
        )
        order_attr.default = Vt.TokenArray(
            ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
        )

    # ------------------------------------------------------------------ erase

    def instances_within(self, center: object, radius: float,
                         asset_prim_paths: Optional[List[str]] = None) -> List[str]:
        """Return scatter clump prim paths within ``radius`` of ``center``.

        Walks our authored clumps -- prims carrying the ``scatterWorldPos``
        customData, in the ``xform`` variant and the fallback scope -- and keeps
        those within the horizontal (XY) ``radius`` of the world cursor (so a
        stacked column is all caught). Read-only; safe to call during a drag.

        When ``asset_prim_paths`` is a non-empty list, this is a SCALPEL erase:
        only clumps whose source reference matches one of those palette assets
        are returned (e.g. erase just the mushrooms, leave the grass). ``None``
        or empty = the sledgehammer (every clump under the brush).
        """
        if not HAS_PXR:
            return []
        layer = self._scatter_layer
        if layer is None:
            try:
                layer = self.ensure_scatter_layer()
            except ScatterLayerError:
                return []
        try:
            cx, cy = float(center[0]), float(center[1])
        except (TypeError, IndexError, ValueError):
            return []
        r2 = float(radius) * float(radius)

        # Scalpel filter: the set of reference-keys to keep (one per selected
        # palette asset), computed the same way authoring builds each clump's
        # reference so the keys compare exactly.
        allowed_keys = None
        if asset_prim_paths:
            allowed_keys = {self._asset_ref_key(p) for p in asset_prim_paths}

        specs: List[object] = []
        self._collect_clump_specs(layer, specs)

        hits: List[str] = []
        for spec in specs:
            if allowed_keys is not None and self._spec_ref_key(spec) not in allowed_keys:
                continue  # scalpel: clump's source asset isn't selected -> skip
            pos = None
            try:
                cd = spec.customData
                if cd:
                    pos = cd.get("scatterWorldPos")
            except Exception:  # noqa: BLE001
                pos = None
            if pos is None:
                attr = layer.GetAttributeAtPath(spec.path.AppendProperty("xformOp:translate"))
                if attr is None or attr.default is None:
                    continue
                pos = attr.default
            try:
                dx = float(pos[0]) - cx
                dy = float(pos[1]) - cy
            except (TypeError, IndexError, ValueError):
                continue
            if dx * dx + dy * dy <= r2:
                hits.append(str(spec.path))
        return hits

    def _asset_ref_key(self, asset_prim_path: str):
        """Reference key (assetPath, primPath) a clump of this asset would carry.

        Mirrors :meth:`_make_reference` so the key matches what
        :meth:`_spec_ref_key` reads back off an authored clump: a file-backed
        asset keys on its relative file path; an internal asset keys on its prim
        path.
        """
        asset_file = self._resolve_asset_file(asset_prim_path)
        if asset_file:
            return (self._relative_asset_path(str(asset_file)), "")
        return ("", asset_prim_path)

    def _spec_ref_key(self, spec):
        """Reference key (assetPath, primPath) read off an authored clump spec."""
        ra, rp = self._first_reference(spec)
        return (ra or "", rp or "")

    def _collect_clump_specs(self, layer, out) -> None:
        """Append every authored clump PrimSpec (walks the scatter layer + variants)."""
        root = layer.GetPrimAtPath(Sdf.Path("/RootNode"))
        self._walk_clump_specs(root, out)
        fallback = layer.GetPrimAtPath(Sdf.Path(SCATTER_ROOT_PATH))
        if fallback is not None and str(fallback.path) != "/RootNode":
            self._walk_clump_specs(fallback, out)

    def _walk_clump_specs(self, spec, out) -> None:
        if spec is None:
            return
        try:
            cd = spec.customData
        except Exception:  # noqa: BLE001
            cd = None
        if cd and "scatterWorldPos" in cd:
            out.append(spec)
        try:
            children = list(spec.nameChildren)
        except Exception:  # noqa: BLE001
            children = []
        for child in children:
            self._walk_clump_specs(child, out)
        # Descend into variant content (the xform variant holds the clumps).
        try:
            vsets = list(spec.variantSets.values())
        except Exception:  # noqa: BLE001
            vsets = []
        for vset in vsets:
            try:
                variants = list(vset.variants.values())
            except Exception:  # noqa: BLE001
                variants = []
            for variant in variants:
                self._walk_clump_specs(variant.primSpec, out)

    @staticmethod
    def affected_targets(paths: List[str]) -> set:
        """The captured meshes whose ``PaintTool`` subtrees a set of clump paths belongs to.

        Shared by :meth:`remove_instances`, which needs them to regenerate the ``pi`` variant,
        and by ``EraseScatterCommand``, which needs the same set to snapshot for undo. Keeping
        one derivation means an erase can never rebuild a target the command did not snapshot.
        """
        targets = set()
        for path in paths or ():
            match = re.search(r"meshes/mesh_([0-9A-Fa-f]+)", str(path))
            if match:
                targets.add(f"/RootNode/meshes/mesh_{match.group(1)}")
        return targets

    def remove_instances(self, paths: List[str]) -> int:
        """Remove the named clumps (xform variant) and regenerate affected PIs.

        Resolves every spec first (Sdf reads), deletes them in one ChangeBlock,
        then rebuilds the ``pi`` variant for each affected captured mesh so the
        erased clumps disappear from the runtime PointInstancer too.
        """
        if not paths or not HAS_PXR:
            return 0
        layer = self._scatter_layer
        if layer is None:
            try:
                layer = self.ensure_scatter_layer()
            except ScatterLayerError:
                return 0
        specs = [layer.GetPrimAtPath(Sdf.Path(p)) for p in paths]
        specs = [s for s in specs if s is not None and s.nameParent is not None]
        affected_targets = self.affected_targets(paths)
        removed = 0
        with Sdf.ChangeBlock():
            for spec in specs:
                parent = spec.nameParent
                name = spec.name
                if parent is not None and name in parent.nameChildren:
                    del parent.nameChildren[name]
                    removed += 1
        # Mirror the removal into the runtime PointInstancer variant.
        for tgt in affected_targets:
            self._rebuild_pi_variant(layer, tgt)
        return removed

    def _unique_path_under(self, scope_path: str, base: str) -> str:
        """Return a fresh, stage-unique ``{scope}/{base}_{n}`` prim path."""
        while True:
            candidate = f"{scope_path}/{base}_{self._name_counter}"
            self._name_counter += 1
            if not self._stage.GetPrimAtPath(candidate).IsValid():
                return candidate

    def _resolve_asset_file(self, asset_prim_path: str) -> Optional[str]:
        """Return the on-disk file backing ``asset_prim_path``, if known."""
        asset_file = self._file_by_source.get(asset_prim_path)
        if asset_file:
            return asset_file
        src_prim = self._stage.GetPrimAtPath(asset_prim_path)
        if src_prim and src_prim.IsValid():
            try:
                value = src_prim.GetCustomDataByKey("scatterSourceFile")
                if value:
                    return str(value)
            except Exception:  # noqa: BLE001
                pass
        return None

    def _relative_asset_path(self, abs_path: str) -> str:
        """Return ``abs_path`` relative to the scatter layer dir (portable refs)."""
        try:
            layer = self._scatter_layer or self.ensure_scatter_layer()
            base = layer.realPath or layer.identifier
            base_dir = os.path.dirname(base)
            if base_dir and os.path.isabs(abs_path):
                rel = os.path.relpath(abs_path, base_dir).replace(os.sep, "/")
                if not rel.startswith(".") and not rel.startswith("/"):
                    rel = "./" + rel
                return rel
        except Exception:  # noqa: BLE001 - fall back to the absolute path
            pass
        return abs_path

    # ------------------------------------------------------------------ undo

    def open_undo_group(self, label: str) -> None:
        """Begin an ``omni.kit.undo`` group so a stroke is one undo step.

        ``label`` is accepted for parity with the design interface and logging;
        ``omni.kit.undo`` groups are unnamed. When Kit's undo system is
        unavailable (e.g. unit tests without Kit), this is a no-op.
        """
        if HAS_KIT_UNDO:
            _kit_undo.begin_group()
        else:  # pragma: no cover - environment without Kit
            _LOGGER.debug("omni.kit.undo unavailable; skipping undo group %r", label)

    def close_undo_group(self) -> None:
        """End the current ``omni.kit.undo`` group opened by ``open_undo_group``."""
        if HAS_KIT_UNDO:
            _kit_undo.end_group()
        else:  # pragma: no cover - environment without Kit
            _LOGGER.debug("omni.kit.undo unavailable; skipping undo group close")
