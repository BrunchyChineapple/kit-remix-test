"""Best-effort in-process SpeedTree -> ingested USD (no second Kit).

Uses the toolkit's validator manager (``omni.flux.validator.manager.core.ManagerCore``)
to run the standard model-ingestion schema in the current process. The backend
(validator plugins + ``omni.flux.asset_importer.core`` + ``lightspeed.trex.app.resources``)
is only guaranteed present in the full RTX Remix app (which loads IngestCraft), so
every import here is lazy and guarded: :func:`ingest_available` reports whether the
backend is usable, and callers fall back to a pre-ingested USD (produced offline by
``patches/speedtree/prepare_speedtree.py``, which bypasses Blender) otherwise.

Before ingest we neutralize the ``.mtl`` on a **scratch copy** of the source
(``speedtree_core.neutralize_texture_maps``) so the Blender ``-bm`` option can't
halt the pipeline and ingest never touches the source textures. Textures are then
authored from the ``.stgmat`` after ingest (see :func:`_author_textures`). Ingested
lights/cameras are stripped.

NOTE: full texture authoring needs the toolkit ``nvtt_export`` for DDS conversion;
if it isn't found we still produce a correct, double-sided, unit-scaled USD with
untextured AperturePBR materials and report that -- the offline
``prepare_speedtree.py`` remains the fully-textured reference path.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from . import speedtree_core as st

_LOGGER = logging.getLogger(__name__)

_MODEL_EXTS = {".obj", ".fbx", ".gltf", ".glb", ".usd", ".usda", ".usdc"}


def _log(cb: Optional[Callable[[str], None]], msg: str) -> None:
    _LOGGER.info(msg)
    if cb:
        try:
            cb(msg)
        except Exception:  # noqa: BLE001
            pass


def ingest_available() -> bool:
    """Whether the in-process ingest backend can be imported in this app."""
    try:
        import omni.flux.validator.manager.core  # type: ignore  # noqa: F401

        return _find_schema_template() is not None
    except Exception:  # noqa: BLE001
        return False


def _ext_path(name_prefix: str) -> Optional[Path]:
    """Filesystem path of an extension by id/name prefix (Kit-only).

    ``lightspeed.trex.app.resources`` is a DATA-ONLY extension (no python module),
    so ``get_extension_path_by_module`` returns nothing for it -- the reason the
    ingest schema wasn't found and raw ingest was refused. Look it up by
    extension id in the registry, then fall back to scanning the toolkit's
    ``exts/`` folder (this extension is deployed under the same ``exts/``).
    """
    try:
        import omni.kit.app  # type: ignore

        mgr = omni.kit.app.get_app().get_extension_manager()
        # by module (only if it IS a python module)
        try:
            p = mgr.get_extension_path_by_module(name_prefix)
            if p:
                return Path(p)
        except Exception:  # noqa: BLE001
            pass
        # by extension id/name in the registry (works for data-only exts)
        try:
            for ext in mgr.get_extensions():
                nm = ext.get("name") or ext.get("id") or ""
                if nm.startswith(name_prefix):
                    path = ext.get("path")
                    if not path:
                        try:
                            path = mgr.get_extension_path(ext.get("id"))
                        except Exception:  # noqa: BLE001
                            path = None
                    if path:
                        return Path(path)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    # filesystem fallback: <toolkit>/exts/<name_prefix>*
    try:
        here = Path(__file__).resolve()
        for parent in here.parents:
            if parent.name.lower() == "exts":
                for child in sorted(parent.iterdir()):
                    if child.is_dir() and child.name.startswith(name_prefix):
                        return child
                break
    except Exception:  # noqa: BLE001
        pass
    return None


def _find_schema_template() -> Optional[Path]:
    root = _ext_path("lightspeed.trex.app.resources")
    if root is None:
        return None
    cand = root / "data" / "validation_schema" / "model_ingestion.json"
    return cand if cand.is_file() else None


def _find_material_schema() -> Optional[Path]:
    root = _ext_path("lightspeed.trex.app.resources")
    if root is None:
        return None
    cand = root / "data" / "validation_schema" / "material_ingestion.json"
    return cand if cand.is_file() else None


def _collect_source_textures(stgmat: Optional[str], search_dirs) -> list:
    """Unique Color/Normal source PNGs to ingest (from .stgmat, else by name)."""
    out = []
    seen = set()

    def _add(p):
        if p and Path(p).is_file():
            rp = str(Path(p).resolve())
            if rp not in seen:
                seen.add(rp)
                out.append(Path(p))

    if stgmat:
        for m in st.parse_stgmat(stgmat):
            res = st.resolve_material_textures(m, search_dirs)
            _add(res.get("albedo"))
            _add(res.get("normal"))
    if not out:
        # fallback: any *_Color / *_Normal images in the search dirs
        for d in search_dirs:
            for f in sorted(Path(d).rglob("*")):
                low = f.name.lower()
                if f.suffix.lower() in _IMG_EXTS and any(h in low for h in _ALBEDO_HINTS + _NORMAL_HINTS):
                    _add(f)
    return out


async def _ingest_textures(png_paths: list, out_dir: str, log) -> list:
    """Ingest loose textures via the toolkit's material_ingestion schema.

    Produces properly-ingested ``.a.rtex.dds`` / ``.n.rtex.dds`` (+ ``.meta`` with
    the content hash + VALIDATION_PASSED) that Remix actually renders -- unlike a
    raw nvtt DDS, which the toolkit reports as "not ingested". Texture type
    (diffuse vs normal) is auto-detected from the filename by the importer.
    Returns the produced ``.rtex.dds`` paths found in ``out_dir``.
    """
    template = _find_material_schema()
    if not template or not png_paths:
        _log(log, "no material_ingestion schema or no textures to ingest")
        return []
    os.makedirs(out_dir, exist_ok=True)
    data = json.loads(template.read_text(encoding="utf-8"))
    data["context_plugin"]["data"]["input_files"] = [str(p) for p in png_paths]
    data["context_plugin"]["data"]["output_directory"] = out_dir
    data["context_plugin"]["data"]["allow_empty_input_files_list"] = False
    try:
        from omni.flux.validator.manager.core import ManagerCore  # type: ignore

        _log(log, f"ingesting {len(png_paths)} texture(s)...")
        core = ManagerCore(data)
        await core.deferred_run_with_exception()
    except Exception as exc:  # noqa: BLE001
        _log(log, f"texture ingest failed: {exc}")
        return []
    try:
        import omni.kit.app  # type: ignore

        for _ in range(2):
            await omni.kit.app.get_app().next_update_async()
    except Exception:  # noqa: BLE001
        pass
    produced = [f for f in Path(out_dir).rglob("*.rtex.dds")]
    _log(log, f"texture ingest produced {len(produced)} .rtex.dds")
    return produced


def resolve_source(picked: str) -> dict:
    """Classify a picked path into a normalized ingest job description.

    Returns ``{model, stgmat, search_dir, is_usd, ingested}``. Accepts a model
    (.obj/.fbx/.usd), a ``.stgmat`` (its sibling model is located), or a ``.zip``
    is left to the caller. ``ingested`` is True if the picked path is an
    already-ingested USD (skip ingest, reference directly).
    """
    p = Path(picked)
    folder = p.parent
    stgmat: Optional[Path] = None
    model: Optional[Path] = p

    if p.suffix.lower() == ".stgmat":
        stgmat = p
        # find the sibling model sharing the stem, else any model in the folder.
        stem_model = next(
            (folder / (p.stem + e) for e in _MODEL_EXTS if (folder / (p.stem + e)).is_file()),
            None,
        )
        if stem_model is None:
            models = [f for f in sorted(folder.iterdir())
                      if f.suffix.lower() in _MODEL_EXTS and f.suffix.lower() != ".usd"]
            stem_model = models[0] if models else None
        model = stem_model
    else:
        stgmat = st.find_stgmat_for_model(p)

    is_usd = model is not None and model.suffix.lower() in {".usd", ".usda", ".usdc"}
    ingested = bool(is_usd and SpeedTreeReplacer_was_ingested(str(model)))
    return {
        "model": str(model) if model else None,
        "stgmat": str(stgmat) if stgmat else None,
        "search_dir": str(folder),
        "is_usd": is_usd,
        "ingested": ingested,
    }


def SpeedTreeReplacer_was_ingested(path: str) -> bool:
    try:
        from lightspeed.trex.asset_replacements.core.shared import Setup  # type: ignore

        return bool(Setup.was_the_asset_ingested(path))
    except Exception:  # noqa: BLE001
        return False


def _fill_schema(template: Path, input_file: str, output_dir: str, out_path: Path) -> None:
    data = json.loads(template.read_text(encoding="utf-8"))
    ctx = data["context_plugin"]["data"]
    ctx["input_files"] = [input_file]
    ctx["output_directory"] = output_dir
    ctx["allow_empty_input_files_list"] = False
    out_path.write_text(json.dumps(data), encoding="utf-8")


async def ingest_source(
    source_model: str,
    stgmat: Optional[str],
    output_dir: str,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[str]:
    """Ingest ``source_model`` to a Remix USD in ``output_dir`` (in-process).

    Returns the ingested USD path on success, or ``None``. Applies the SpeedTree
    corrections (materials/double-sided/encoding/strip) after ingest.
    """
    if not ingest_available():
        _log(log, "ingest backend unavailable in this app (use prepare_speedtree.py offline)")
        return None
    template = _find_schema_template()
    if template is None:
        _log(log, "model_ingestion.json schema not found")
        return None

    src = Path(source_model)
    # Scratch copy so ingestion's ConvertToDDS/FileCleanup never touch the user's
    # source folder.
    scratch = Path(tempfile.mkdtemp(prefix="speedtree_ingest_"))
    scratch_src = scratch / src.parent.name
    shutil.copytree(src.parent, scratch_src)
    scratch_model = scratch_src / src.name
    # Only strip inline .mtl map OPTIONS (fix Blender's "-bm 1"); KEEP the texture
    # references so the toolkit ingests them into the proper Remix .rtex.dds
    # format (plain BC7 DDS render grey). No effect on USD inputs (no .mtl).
    fixed = st.prepare_model_materials(scratch_model, mode="options")
    if fixed:
        _log(log, f"fixed {fixed} .mtl map option(s) on scratch copy")

    os.makedirs(output_dir, exist_ok=True)
    # Unique output stem so we never overwrite a USD that's already referenced in
    # the live stage (overwriting an in-use .usdc corrupts it -> grey/broken).
    base = scratch_model.stem
    stem, n = base, 0
    while (Path(output_dir) / f"{stem}.usd").exists():
        n += 1
        stem = f"{base}_{n}"
    if stem != base:
        renamed = scratch_model.with_name(stem + scratch_model.suffix)
        scratch_model.rename(renamed)
        scratch_model = renamed
    out_usd = str(Path(output_dir) / f"{stem}.usd")

    schema_path = scratch / "schema.json"
    _fill_schema(template, str(scratch_model), output_dir, schema_path)

    try:
        from omni.flux.validator.manager.core import ManagerCore  # type: ignore

        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        _log(log, "running in-process ingest (ManagerCore)...")
        core = ManagerCore(schema)
        await core.deferred_run_with_exception()
    except Exception as exc:  # noqa: BLE001
        _log(log, f"in-process ingest failed: {exc}")
        shutil.rmtree(scratch, ignore_errors=True)
        return None

    if not os.path.exists(out_usd):
        _log(log, "ingest produced no USD (check the app log)")
        shutil.rmtree(scratch, ignore_errors=True)
        return None

    # Let the freshly-written .usdc crate flush before we open+edit it (opening
    # too early races the writer and corrupts the file).
    try:
        import omni.kit.app  # type: ignore

        for _ in range(3):
            await omni.kit.app.get_app().next_update_async()
    except Exception:  # noqa: BLE001
        pass

    # Ingest the sibling textures properly (produces .rtex.dds + .meta that Remix
    # actually renders), then assign them to the ingested materials.
    tex_out = str(Path(out_usd).parent / "textures")
    pngs = _collect_source_textures(stgmat, [scratch_src])
    ingested_tex = await _ingest_textures(pngs, tex_out, log)

    _apply_post_ingest(out_usd, stgmat, [scratch_src], ingested_tex, log)
    shutil.rmtree(scratch, ignore_errors=True)
    _log(log, f"ingested -> {out_usd}")
    return out_usd


def _apply_post_ingest(usd: str, stgmat: Optional[str], search_dirs, ingested_tex, log) -> None:
    """SpeedTree corrections after ingest, in ONE stage open + save.

    Assigns the properly-ingested ``.a.rtex.dds`` / ``.n.rtex.dds`` textures
    (produced by :func:`_ingest_textures`) to the ingested AperturePBR materials,
    plus double-sided foliage (``.stgmat`` TwoSided) + light/camera strip. One
    open+save avoids crate corruption.
    """
    from pxr import Usd  # type: ignore

    stage = Usd.Stage.Open(usd)
    if stage is None:
        _log(log, "post-ingest: could not open ingested USD")
        return
    ds_count = 0
    if stgmat:
        ts = st.two_sided_material_names(st.parse_stgmat(stgmat))
        if ts:
            ds_count = len(st.apply_double_sided(usd, ts, save=False, stage=stage))
    stripped = _strip_lights_cameras_stage(stage)
    uv_fixed = _ensure_st_primvar(stage)
    n_tex = _author_textures_on_stage(stage, usd, stgmat, search_dirs, ingested_tex, log)
    stage.GetRootLayer().Save()
    _log(log, f"post-ingest: doubleSided={ds_count}, stripped {stripped} light/camera, "
              f"st-uv added to {uv_fixed} mesh(es), authored {n_tex} texture input(s)")


def _ensure_st_primvar(stage) -> int:
    """Ensure every mesh has ``primvars:st`` so AperturePBR can sample textures.

    SpeedTree's USD export names UVs ``primvars:uv0`` (OBJ uses ``st``). Remix's
    material samples ``st``, so without it a fully-textured mesh renders one solid
    color. We copy the first UV set (uv0/uv/UVMap/...) into ``primvars:st``.
    Returns the number of meshes fixed.
    """
    from pxr import UsdGeom  # type: ignore

    candidates = ["uv0", "uv", "UVMap", "st0", "map1", "uvSet0", "UVChannel_1"]
    fixed = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        api = UsdGeom.PrimvarsAPI(prim)
        if api.HasPrimvar("st"):
            continue
        src = None
        for name in candidates:
            if api.HasPrimvar(name):
                src = api.GetPrimvar(name)
                break
        if src is None:
            # any 2-float / texcoord primvar
            for pv in api.GetPrimvars():
                tn = pv.GetTypeName()
                if tn.role == "TextureCoordinate" or "float2" in str(tn).lower() or "texcoord" in str(tn).lower():
                    src = pv
                    break
        if src is None:
            continue
        try:
            st_pv = api.CreatePrimvar("st", src.GetTypeName(), src.GetInterpolation())
            vals = src.Get()
            if vals is not None:
                st_pv.Set(vals)
            idx = src.GetIndices()
            if idx:
                st_pv.SetIndices(idx)
            fixed += 1
        except Exception:  # noqa: BLE001
            pass
    return fixed


def _strip_lights_cameras_stage(stage) -> int:
    """Remove imported lights/cameras from an OPEN stage (caller saves)."""
    from pxr import Usd, UsdGeom, UsdLux  # type: ignore

    reserved = {"World", "XForms", "ReferenceTarget"}
    targets = set()
    for prim in stage.Traverse():
        is_cam = prim.IsA(UsdGeom.Camera)
        is_light = prim.HasAPI(UsdLux.LightAPI) if hasattr(UsdLux, "LightAPI") else ("Light" in str(prim.GetTypeName()))
        if not (is_cam or is_light):
            continue
        node = prim
        while True:
            parent = node.GetParent()
            if not parent or not parent.IsValid() or parent.GetName() in reserved:
                break
            if any(d.IsA(UsdGeom.Mesh) for d in Usd.PrimRange(parent)):
                break
            node = parent
        targets.add(node.GetPath().pathString)
    for path in sorted(targets, key=len, reverse=True):
        stage.RemovePrim(path)
    return len(targets)


_IMG_EXTS = (".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff")
_ALBEDO_HINTS = ("color", "albedo", "diffuse", "basecolor", "base_color", "_col", "_diff", "_bc")
_NORMAL_HINTS = ("normal", "_nrm", "_norm", "_n.", "bump")


def _shader_of(material_prim):
    from pxr import UsdShade  # type: ignore

    out = UsdShade.Material(material_prim).GetSurfaceOutput("mdl")
    if out and out.HasConnectedSource():
        return UsdShade.Shader(out.GetConnectedSource()[0].GetPrim())
    for c in material_prim.GetChildren():
        if c.IsA(UsdShade.Shader):
            return UsdShade.Shader(c)
    return None


def _norm_name(n: str) -> str:
    return "".join(c for c in str(n).lower() if c.isalnum())


def _author_textures_on_stage(stage, usd: str, stgmat, search_dirs, ingested_tex, log) -> int:
    """Assign properly-ingested ``.rtex.dds`` textures to the AperturePBR materials.

    ``ingested_tex`` are the paths produced by :func:`_ingest_textures`
    (``.a.rtex.dds`` albedo, ``.n.rtex.dds`` octahedral normal, each with a
    ``.meta`` -> recognized as ingested and rendered). Matches each ingested
    texture to a material by shared base name. Albedo -> ``diffuse_texture``;
    normal -> ``normalmap_texture`` with ``encoding=0`` (octahedral). Opacity +
    foliage alpha state when the SOURCE color has cutout alpha. Adds a mesh-level
    binding. Operates on the open ``stage`` (caller saves).
    """
    from pxr import Sdf, UsdGeom, UsdShade  # type: ignore

    usd_dir = Path(usd).parent

    def _rel(p):
        return os.path.relpath(str(p), str(usd_dir)).replace("\\", "/")

    albedo_dds = [p for p in ingested_tex if p.name.lower().endswith(".a.rtex.dds")]
    normal_dds = [p for p in ingested_tex if p.name.lower().endswith(".n.rtex.dds")]
    # any leftover (e.g. plain .rtex.dds) treated as albedo candidates too
    other_dds = [p for p in ingested_tex
                 if p not in albedo_dds and p not in normal_dds and p.name.lower().endswith(".rtex.dds")]

    # source color PNG per material (to detect cutout alpha for opacity)
    stg_by_norm = {}
    if stgmat:
        for m in st.parse_stgmat(stgmat):
            stg_by_norm[_norm_name(m.name)] = st.resolve_material_textures(m, search_dirs)

    def _match(cands, base):
        for p in cands:
            if base and base in _norm_name(p.name):
                return p
        return None

    n_authored = 0
    first_mat_path = None
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        shader = _shader_of(prim)
        if shader is None:
            continue
        if first_mat_path is None:
            first_mat_path = prim.GetPath().pathString

        key = _norm_name(prim.GetName())
        base = key[:-3] if key.endswith("mat") else key  # 'bark_mat' -> 'bark'

        albedo = _match(albedo_dds, base) or _match(other_dds, base)
        normal = _match(normal_dds, base)
        # single-material asset: take whatever was produced
        if albedo is None and len(albedo_dds) == 1 and _material_count(stage) == 1:
            albedo = albedo_dds[0]
        if normal is None and len(normal_dds) == 1 and _material_count(stage) == 1:
            normal = normal_dds[0]

        if albedo:
            shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(_rel(albedo)))
            n_authored += 1
            # opacity from the SOURCE color alpha (cutout foliage)
            src_color = (stg_by_norm.get(base) or stg_by_norm.get(key) or {}).get("albedo")
            if src_color and _has_cutout_alpha(Path(src_color)):
                shader.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
                shader.CreateInput("use_legacy_alpha_state", Sdf.ValueTypeNames.Bool).Set(False)
                shader.CreateInput("blend_enabled", Sdf.ValueTypeNames.Bool).Set(True)
        if normal:
            shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(_rel(normal)))
            shader.CreateInput("encoding", Sdf.ValueTypeNames.Int).Set(0)  # octahedral (.n.rtex.dds)
            n_authored += 1

    if first_mat_path:
        material = UsdShade.Material(stage.GetPrimAtPath(first_mat_path))
        for mesh in stage.Traverse():
            if mesh.IsA(UsdGeom.Mesh) and "/Looks/" not in mesh.GetPath().pathString:
                if not UsdShade.MaterialBindingAPI(mesh).GetDirectBinding().GetMaterial():
                    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)
    return n_authored


def _material_count(stage) -> int:
    from pxr import UsdShade  # type: ignore

    return sum(1 for p in stage.Traverse() if p.IsA(UsdShade.Material))


def _has_cutout_alpha(path: Path, threshold: int = 250) -> bool:
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as im:
            if im.mode not in ("RGBA", "LA") and "transparency" not in im.info:
                return False
            lo, _ = im.convert("RGBA").getchannel("A").getextrema()
            return lo < threshold
    except Exception:  # noqa: BLE001
        return False
