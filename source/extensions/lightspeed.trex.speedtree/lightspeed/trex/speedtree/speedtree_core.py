"""SpeedTree ingest support for the RTX Remix asset pipeline (GUI-free, testable).

SpeedTree exports (OBJ/FBX + a ``.stgmat`` sidecar + loose ``_Color``/``_Normal``/
``_SS`` PNGs) need a few SpeedTree-specific corrections that ``converter_core``'s
generic, filename-heuristic path can't recover on its own:

  * **``.stgmat`` is authoritative.** It states, per material, the exact texture
    map for each slot plus the ``TwoSided`` / ``VertexOpacity`` /
    ``FlipNormalsOnBackside`` flags. Parsing it beats synonym-guessing.
  * **Double-sided foliage.** SpeedTree leaves / fronds / netting are single-plane
    cards flagged ``TwoSided="1"``. They must be authored ``doubleSided=true`` or
    backfaces cull and the card looks half-missing. (``converter_core`` never sets
    this.)
  * **Opacity in the color alpha.** SpeedTree bakes leaf/net opacity into the
    ``_Color`` alpha channel (no separate opacity map). ``converter_core`` already
    detects cutout alpha and enables the correct AperturePBR foliage-alpha state,
    so we just route the color map into the ``albedo`` slot and let it do that.
  * **Up-axis.** SpeedTree is ``-Z`` up; the Y-up ingested target needs ``+90° X``.

Everything heavy (geometry ingest, AperturePBR shader creation, DDS conversion,
opacity-into-alpha bake, mesh-level binding, transform finalize) is reused from
``converter_core`` / the toolkit ingester. This module is the thin SpeedTree layer.

Map-index semantics (SpeedTree ``Packer="_Standard"``), verified against a real
SpeedTree 10 export::

    Map Index 0 -> Color   (albedo RGB + opacity in A)
    Map Index 1 -> Normal  (tangent-space)
    Map Index 2 -> SS      (subsurface / translucency color)

``pxr`` is imported lazily inside the USD-authoring helpers so pure ``.stgmat``
parsing works on any Python.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_LOGGER = logging.getLogger("scatter_asset_loader.speedtree")

# SpeedTree "_Standard" packer map-index -> our internal texture role. The role
# names match converter_core's slot roles ("albedo"/"normal"); "subsurface" is
# SpeedTree-only (dropped by the current AperturePBR_Opacity path, kept here for a
# future translucent-shader pass).
SPEEDTREE_MAP_ROLES: Dict[int, str] = {0: "albedo", 1: "normal", 2: "subsurface"}

# SpeedTree exports are -Z up; the ingested Y-up target needs +90 deg about X.
# Pass this as converter_core.finalize_transform(rotate_xyz=...).
SPEEDTREE_ROTATE_XYZ: Tuple[float, float, float] = (90.0, 0.0, 0.0)

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".dds"}


@dataclass
class StgMaterial:
    """One ``<Material>`` entry parsed from a ``.stgmat`` sidecar."""

    name: str
    id: Optional[int] = None
    two_sided: bool = False
    vertex_opacity: bool = False
    flip_normals_on_backside: bool = False
    # Raw map-index -> filename exactly as written in the .stgmat.
    maps: Dict[int, str] = field(default_factory=dict)

    # -- convenience accessors (filenames, not resolved paths) --------------- #
    @property
    def color_map(self) -> Optional[str]:
        return self.maps.get(0)

    @property
    def normal_map(self) -> Optional[str]:
        return self.maps.get(1)

    @property
    def ss_map(self) -> Optional[str]:
        return self.maps.get(2)

    def role_files(self) -> Dict[str, str]:
        """``{role: filename}`` using :data:`SPEEDTREE_MAP_ROLES`."""
        out: Dict[str, str] = {}
        for idx, fname in self.maps.items():
            role = SPEEDTREE_MAP_ROLES.get(idx)
            if role and fname:
                out[role] = fname
        return out


def _as_bool(value: Optional[str]) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value: Optional[str]) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def parse_stgmat(path: str | os.PathLike) -> List[StgMaterial]:
    """Parse a SpeedTree ``.stgmat`` file into :class:`StgMaterial` records.

    Tolerant of attribute-value whitespace/newlines (SpeedTree wraps long lines).
    Returns ``[]`` if the file is missing or unparseable (never raises).
    """
    path = Path(path)
    if not path.is_file():
        _LOGGER.warning("stgmat not found: %s", path)
        return []
    try:
        root = ET.parse(str(path)).getroot()
    except ET.ParseError as exc:
        _LOGGER.warning("stgmat parse failed (%s): %s", path, exc)
        return []

    materials: List[StgMaterial] = []
    # Accept either <Materials><Material/></Materials> or a bare <Material/> root.
    material_nodes = root.iter("Material")
    for node in material_nodes:
        name = (node.get("Name") or "").strip()
        if not name:
            continue
        mat = StgMaterial(
            name=name,
            id=_as_int(node.get("ID")),
            two_sided=_as_bool(node.get("TwoSided")),
            vertex_opacity=_as_bool(node.get("VertexOpacity")),
            flip_normals_on_backside=_as_bool(node.get("FlipNormalsOnBackside")),
        )
        for map_node in node.iter("Map"):
            idx = _as_int(map_node.get("Index"))
            fname = (map_node.get("File") or "").strip()
            if idx is not None and fname:
                mat.maps[idx] = fname
        materials.append(mat)
    return materials


# OBJ .mtl map statements that carry a texture filename (possibly with options).
_MTL_MAP_KEYWORDS = {
    "map_kd", "map_ka", "map_ks", "map_ke", "map_ns", "map_d", "map_bump",
    "bump", "disp", "decal", "refl", "map_pr", "map_pm", "map_ps", "map_ke",
    "norm", "map_norm",
}


def sanitize_mtl_options(mtl_path: str | os.PathLike) -> int:
    """Strip inline options from ``.mtl`` texture-map statements, in place.

    Blender's OBJ exporter writes ``map_Bump Foo_Normal.png -bm 1`` (a bump-scale
    option). The RTX Remix toolkit's OBJ importer does not parse the ``-bm``
    option and treats ``Foo_Normal.png -bm 1`` as the literal filename -> the
    texture fails to resolve, which trips a ``stop_if_fix_failed`` check and
    **halts ingestion before the WrapRootPrims passes**, producing a malformed
    asset (``defaultPrim=/World`` instead of ``/ReferenceTarget/XForms/World``).

    We rewrite each map line to ``<keyword> <image-file>`` by picking the single
    token that looks like an image filename (has an image extension), dropping all
    ``-option`` tokens and their arguments. Lines with no image token are left
    unchanged. Returns the number of lines modified. Operate on a **copy** of the
    source (the caller ingests a scratch copy), never the user's originals.
    """
    mtl_path = Path(mtl_path)
    if not mtl_path.is_file():
        return 0
    try:
        lines = mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
    except OSError:
        return 0

    changed = 0
    out: List[str] = []
    for raw in lines:
        stripped = raw.rstrip("\r\n")
        newline = raw[len(stripped):]
        tokens = stripped.split()
        if len(tokens) >= 2 and tokens[0].lower() in _MTL_MAP_KEYWORDS:
            image = next(
                (t for t in tokens[1:] if Path(t).suffix.lower() in _IMAGE_EXTS),
                None,
            )
            if image is not None:
                rebuilt = f"{tokens[0]} {image}"
                if rebuilt != stripped:
                    out.append(rebuilt + newline)
                    changed += 1
                    continue
        out.append(raw)

    if changed:
        mtl_path.write_text("".join(out), encoding="utf-8")
    return changed


def neutralize_texture_maps(mtl_path: str | os.PathLike) -> int:
    """Remove all texture-``map_*`` statements from a ``.mtl``, in place.

    Used by the SpeedTree flow, where the ``.stgmat`` is the authoritative texture
    source and we author every texture **after** ingest. Removing the map lines
    means ingest builds clean, untextured AperturePBR materials (from ``newmtl`` +
    the Kd/Ks/... constants) and:
      * never hits the ``-bm`` option-parse bug (see :func:`sanitize_mtl_options`),
        so the full pipeline incl. ``WrapRootPrims`` completes -> correct
        ``/ReferenceTarget/XForms/World`` asset shape;
      * never octahedral-encodes the normal (which would set ``encoding=0`` and
        conflict with our plain tangent-space normal DDS, and write ~tens of MB of
        redundant ``*.rtex.dds``);
      * never runs ``ConvertToDDS``/``FileCleanup`` against the (scratch) source
        textures -- avoiding the documented convert-in-place/delete DANGER entirely.

    Operate on a **copy** (the caller ingests a scratch copy). Returns the number
    of map lines removed.
    """
    mtl_path = Path(mtl_path)
    if not mtl_path.is_file():
        return 0
    try:
        lines = mtl_path.read_text(encoding="utf-8", errors="ignore").splitlines(keepends=True)
    except OSError:
        return 0
    removed = 0
    out: List[str] = []
    for raw in lines:
        first = raw.strip().split(" ", 1)[0].lower() if raw.strip() else ""
        if first in _MTL_MAP_KEYWORDS:
            removed += 1
            continue
        out.append(raw)
    if removed:
        mtl_path.write_text("".join(out), encoding="utf-8")
    return removed


def prepare_model_materials(model_path: str | os.PathLike, mode: str = "neutralize") -> int:
    """Pre-ingest ``.mtl`` fix for every ``.mtl`` in the model's folder.

    ``mode="neutralize"`` (default, SpeedTree) removes all map lines; ``mode="options"``
    only strips inline options (keeps ingest texturing). Returns lines affected.
    Call on the scratch copy before ingest.
    """
    fn = neutralize_texture_maps if mode == "neutralize" else sanitize_mtl_options
    folder = Path(model_path).parent
    return sum(fn(mtl) for mtl in sorted(folder.glob("*.mtl")))


def set_normal_encoding(usd_path: str | os.PathLike, encoding: int = 2, save: bool = True) -> int:
    """Set the AperturePBR ``encoding`` input on every material shader in an asset.

    ``encoding`` selects the normal-map convention: **0=octahedral, 1=tangent-space
    OpenGL, 2=tangent-space DirectX**. When we author a plain (non-octahedral)
    tangent-space normal DDS post-ingest, ``encoding`` must match or lighting is
    wrong. Ground truth (confirmed-in-engine loader assets) uses ``2``. If SpeedTree
    normals appear inverted in-engine (green channel), try ``1`` (OpenGL). Returns
    the number of shaders updated.
    """
    from pxr import Sdf, Usd, UsdShade  # type: ignore

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return 0
    n = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        material = UsdShade.Material(prim)
        shader = None
        out = material.GetSurfaceOutput("mdl")
        if out and out.HasConnectedSource():
            shader = UsdShade.Shader(out.GetConnectedSource()[0].GetPrim())
        else:
            for child in prim.GetChildren():
                if child.IsA(UsdShade.Shader):
                    shader = UsdShade.Shader(child)
                    break
        if shader is None:
            continue
        shader.CreateInput("encoding", Sdf.ValueTypeNames.Int).Set(int(encoding))
        n += 1
    if n and save:
        stage.GetRootLayer().Save()
    return n


def find_stgmat_for_model(model_path: str | os.PathLike) -> Optional[Path]:
    """Locate the ``.stgmat`` next to an exported model.

    Prefers a sidecar sharing the model stem (``net2.obj`` -> ``net2.stgmat``),
    then any single ``.stgmat`` in the model's folder.
    """
    model_path = Path(model_path)
    folder = model_path.parent
    stem_match = folder / (model_path.stem + ".stgmat")
    if stem_match.is_file():
        return stem_match
    candidates = sorted(folder.glob("*.stgmat"))
    if len(candidates) == 1:
        return candidates[0]
    # Ambiguous: fall back to a stem-prefix match if exactly one qualifies.
    prefixed = [c for c in candidates if c.stem.lower().startswith(model_path.stem.lower())]
    if len(prefixed) == 1:
        return prefixed[0]
    return None


def _resolve_texture(fname: str, search_dirs: List[Path]) -> Optional[Path]:
    """Find ``fname`` (or a same-stem image) across ``search_dirs``."""
    stem = Path(fname).stem.lower()
    for d in search_dirs:
        d = Path(d)
        if not d.is_dir():
            continue
        direct = d / fname
        if direct.is_file():
            return direct
        # Tolerate extension swaps (png shipped as tga, etc.).
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in _IMAGE_EXTS and f.stem.lower() == stem:
                return f
    return None


def resolve_material_textures(
    mat: StgMaterial, search_dirs: List[str | os.PathLike]
) -> Dict[str, Path]:
    """Resolve a material's ``.stgmat`` maps to existing files on disk.

    Returns ``{role: Path}`` for the roles in :data:`SPEEDTREE_MAP_ROLES` whose
    file was found. Roles with no resolvable file are omitted.
    """
    dirs = [Path(d) for d in search_dirs]
    out: Dict[str, Path] = {}
    for role, fname in mat.role_files().items():
        found = _resolve_texture(fname, dirs)
        if found is not None:
            out[role] = found
    return out


def two_sided_material_names(materials: List[StgMaterial]) -> set:
    """Names of materials flagged ``TwoSided="1"`` (need ``doubleSided`` geometry)."""
    return {m.name for m in materials if m.two_sided}


# --------------------------------------------------------------------------- #
# Bridge to converter_core: build a per-material texture assignment dict
# --------------------------------------------------------------------------- #
def _norm_name(name: str) -> str:
    """Loose key for matching an ingested material prim name to a .stgmat name."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def build_assignment(
    ingested_materials_names: List[str],
    stg_materials: List[StgMaterial],
    search_dirs: List[str | os.PathLike],
    aperture_slots: Tuple[str, ...] = ("albedo", "normal", "roughness", "metallic", "opacity"),
) -> Dict[str, Dict[str, Optional[str]]]:
    """Map each ingested AperturePBR material to its ``.stgmat`` textures.

    ``ingested_materials_names`` are the material prim names read from the ingested
    USD (``converter_core.read_ingested_materials`` -> ``.name``). Each is matched
    to a ``.stgmat`` material by normalized-name equality (exact, then prefix), and
    its resolved Color/Normal maps are placed in the ``albedo``/``normal`` slots.

    Returns ``{ingested_material_name: {slot: abs-path-str-or-None}}`` — the exact
    shape ``converter_core.apply_assignments`` consumes. Opacity is intentionally
    left ``None`` (baked from the albedo alpha by the loader); ``subsurface`` is not
    an AperturePBR_Opacity slot, so it is dropped here.
    """
    by_norm: Dict[str, StgMaterial] = {}
    for m in stg_materials:
        by_norm.setdefault(_norm_name(m.name), m)

    assignment: Dict[str, Dict[str, Optional[str]]] = {}
    for ing_name in ingested_materials_names:
        slots: Dict[str, Optional[str]] = {s: None for s in aperture_slots}
        stg = _match_stg_material(ing_name, by_norm)
        if stg is not None:
            resolved = resolve_material_textures(stg, search_dirs)
            for role, path in resolved.items():
                if role in slots:  # albedo, normal (subsurface is skipped)
                    slots[role] = str(path)
        assignment[ing_name] = slots
    return assignment


def _match_stg_material(ing_name: str, by_norm: Dict[str, StgMaterial]) -> Optional[StgMaterial]:
    key = _norm_name(ing_name)
    if key in by_norm:
        return by_norm[key]
    # Prefix either direction (ingester may append/trim a suffix like "_Mat").
    for norm, mat in by_norm.items():
        if norm and (key.startswith(norm) or norm.startswith(key)):
            return mat
    # Single material -> unambiguous.
    if len(by_norm) == 1:
        return next(iter(by_norm.values()))
    return None


# --------------------------------------------------------------------------- #
# USD authoring: double-sided geometry (pxr, lazy import)
# --------------------------------------------------------------------------- #
def apply_double_sided(
    usd_path: str | os.PathLike, two_sided_names: set, save: bool = True, stage=None
) -> List[str]:
    """Author ``doubleSided=true`` on meshes bound to a two-sided SpeedTree material.

    A mesh is made double-sided if its direct material binding **or** any of its
    ``GeomSubset`` bindings resolves to a material whose (normalized) name is in
    ``two_sided_names``. Returns the list of mesh paths modified.

    If ``stage`` is provided, operate on it and do NOT open/save (the caller owns
    the stage + save) -- this lets several post-ingest edits share one open/save,
    avoiding repeated ``.usdc`` crate writes that can corrupt the file.
    """
    from pxr import Usd, UsdGeom, UsdShade  # type: ignore

    own_stage = stage is None
    if own_stage:
        stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return []
    wanted = {_norm_name(n) for n in two_sided_names}
    if not wanted:
        return []

    def _bound_material_names(prim) -> set:
        names: set = set()
        binding_api = UsdShade.MaterialBindingAPI(prim)
        direct = binding_api.GetDirectBinding().GetMaterial()
        if direct and direct.GetPrim().IsValid():
            names.add(_norm_name(direct.GetPrim().GetName()))
        # GeomSubset (per-face) bindings.
        for child in prim.GetChildren():
            if child.IsA(UsdGeom.Subset):
                sub_mat = UsdShade.MaterialBindingAPI(child).GetDirectBinding().GetMaterial()
                if sub_mat and sub_mat.GetPrim().IsValid():
                    names.add(_norm_name(sub_mat.GetPrim().GetName()))
        return names

    modified: List[str] = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "/Looks/" in prim.GetPath().pathString:
            continue
        if _bound_material_names(prim) & wanted:
            UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)
            modified.append(prim.GetPath().pathString)

    if modified and save and own_stage:
        stage.GetRootLayer().Save()
    return modified
