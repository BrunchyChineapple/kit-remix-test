"""Object-space bounding-box auto-fit for SpeedTree replacements.

The replacement reference lives **under** the captured ``mesh_<hash>`` prim, so it
inherits each live instance's ``objectToWorld`` transform for free. All of our
size/orientation/offset corrections are therefore authored in **object space** on
the reference's own xform (the ``ref_<uuid>`` child returned by
``add_new_reference``) and get multiplied by every instance transform at runtime.

This module computes those corrections by matching the ingested asset's bounding
box to the captured mesh's bounding box:

    scale      = target_size / source_size      (fit mode: diagonal / height / footprint)
    translate  = target_center - scale * source_center   (coincide bbox centers)
    rotate     = optional up-axis fix (author is Y-up; capture object space varies)

The bbox math is split from the (Kit-only) authoring so it is unit-testable with
synthetic ``Gf.Range3d`` inputs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

_LOGGER = logging.getLogger(__name__)

# "height" first = the default: match the replacement's up-axis extent to the
# original's (most intuitive for trees/plants -- same height as what it replaces).
FIT_MODES = ("height", "diagonal", "footprint")


@dataclass
class Fit:
    """Authoring result: uniform ``scale`` + ``translate`` + ``rotate`` (XYZ deg)."""

    scale: float
    translate: Tuple[float, float, float]
    rotate: Tuple[float, float, float]


def _gf():
    from pxr import Gf  # type: ignore

    return Gf


def bbox_range(stage, prim_path):
    """Object-space :class:`Gf.Range3d` of ``prim_path``'s subtree, or ``None``.

    Uses a ``UsdGeom.BBoxCache`` over the default + render purposes and evaluates
    the bound of the prim itself (``ComputeWorldBound`` at the prim's scope). For
    a captured ``mesh_<hash>`` (no authored world transform) this yields the
    object-space extent.
    """
    from pxr import Usd, UsdGeom  # type: ignore

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return None
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bound = cache.ComputeWorldBound(prim)
    rng = bound.ComputeAlignedRange()
    if rng.IsEmpty():
        return None
    return rng


def bbox_range_of_asset(usd_path):
    """Object-space :class:`Gf.Range3d` of an asset USD's defaultPrim, or ``None``.

    Computed by opening the asset file directly, so it does NOT depend on the
    main stage's composition being up to date after ``AddReference`` (computing
    the just-referenced child's bbox in the same synchronous call often returns
    empty, which would skip auto-fit and leave the asset floating/unscaled).
    """
    from pxr import Usd, UsdGeom  # type: ignore

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        return None
    dp = stage.GetDefaultPrim()
    if not dp or not dp.IsValid():
        return None
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    rng = cache.ComputeWorldBound(dp).ComputeAlignedRange()
    return None if rng.IsEmpty() else rng


def up_axis_of_stage(stage):
    """'Y' or 'Z' up-axis token of a stage, or None."""
    from pxr import UsdGeom  # type: ignore

    try:
        return UsdGeom.GetStageUpAxis(stage)
    except Exception:  # noqa: BLE001
        return None


def up_axis_of_asset(usd_path):
    from pxr import Usd, UsdGeom  # type: ignore

    s = Usd.Stage.Open(str(usd_path))
    if s is None:
        return None
    try:
        return UsdGeom.GetStageUpAxis(s)
    except Exception:  # noqa: BLE001
        return None


def up_axis_index(token) -> int:
    """Map a 'Y'/'Z' up-axis token to a Gf vector index (default Z=2)."""
    from pxr import UsdGeom  # type: ignore

    return 1 if token == UsdGeom.Tokens.y else 2


def _rotate_range(rng, rotate_xyz):
    """Return the axis-aligned range of ``rng`` after an XYZ-degrees rotation."""
    Gf = _gf()
    rx, ry, rz = rotate_xyz
    if (rx, ry, rz) == (0.0, 0.0, 0.0):
        return rng
    m = (
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), rx))
        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), ry))
        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), rz))
    )
    mn = rng.GetMin()
    mx = rng.GetMax()
    out = Gf.Range3d()
    for xi in (mn[0], mx[0]):
        for yi in (mn[1], mx[1]):
            for zi in (mn[2], mx[2]):
                out.UnionWith(m.Transform(Gf.Vec3d(xi, yi, zi)))
    return out


def _size_metric(size, mode: str, up_axis: int) -> float:
    if mode == "height":
        return abs(size[up_axis])
    if mode == "footprint":
        # planar diagonal excluding the up axis
        axes = [i for i in range(3) if i != up_axis]
        return (size[axes[0]] ** 2 + size[axes[1]] ** 2) ** 0.5
    # diagonal (default)
    return (size[0] ** 2 + size[1] ** 2 + size[2] ** 2) ** 0.5


def compute_fit(
    target_range,
    source_range,
    mode: str = "diagonal",
    up_axis: int = 2,
    rotate_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    multiplier: float = 1.0,
    drop_to_base: bool = False,
) -> Fit:
    """Compute the object-space fit of ``source_range`` onto ``target_range``.

    Args:
        target_range: captured mesh object-space ``Gf.Range3d``.
        source_range: ingested asset ``Gf.Range3d`` (pre-rotation).
        mode: ``diagonal`` (default), ``height``, or ``footprint``.
        up_axis: index of the up axis for height/footprint + drop_to_base (0=X,1=Y,2=Z).
            Captured Morrowind object space is Z-up (2).
        rotate_xyz: optional up-axis correction applied to the source; the source
            bbox is rotated accordingly before scale/center are computed.
        multiplier: manual scale nudge on top of the auto scale (default 1.0).
        drop_to_base: align the up-axis minimums instead of the centers.

    Returns:
        A :class:`Fit` (uniform scale, translate, rotate).
    """
    src = _rotate_range(source_range, rotate_xyz)
    tsize = target_range.GetSize()
    ssize = src.GetSize()

    smetric = _size_metric(ssize, mode, up_axis)
    tmetric = _size_metric(tsize, mode, up_axis)
    scale = (tmetric / smetric) if smetric > 1e-9 else 1.0
    scale *= max(multiplier, 1e-6)

    # Origin-align by default (translate=0), matching how working Remix
    # replacements are authored (e-man's ref xforms are identity translate):
    # the asset's own origin coincides with the captured mesh origin, so the
    # instance transform places it correctly. A center-align translate would
    # move the origin off the instance anchor and fling the asset into space.
    tx = ty = tz = 0.0
    if drop_to_base:
        # Align the (scaled, rotated) asset's up-axis minimum to the target's,
        # so the base sits on the same plane as the original.
        trans = [0.0, 0.0, 0.0]
        trans[up_axis] = target_range.GetMin()[up_axis] - scale * src.GetMin()[up_axis]
        tx, ty, tz = trans

    return Fit(scale=float(scale), translate=(float(tx), float(ty), float(tz)),
               rotate=tuple(float(v) for v in rotate_xyz))


def world_up_scale(stage, prim_path, up_axis: int = 2) -> float:
    """The world-transform scale of ``prim_path`` along ``up_axis`` (or 1.0).

    For a captured instance this is the game's per-instance scale -- dividing the
    instance's rendered (world) size by it recovers the mesh's object-space size,
    which is what the replacement (authored under the mesh) must match. This is
    how same-hash instances at different sizes are handled correctly.
    """
    from pxr import Gf, Usd, UsdGeom  # type: ignore

    prim = stage.GetPrimAtPath(prim_path)
    if not prim or not prim.IsValid():
        return 1.0
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    row = Gf.Vec3d(m[up_axis][0], m[up_axis][1], m[up_axis][2])
    s = row.GetLength()
    return s if s > 1e-9 else 1.0


def compute_fit_instance(
    target_world_range,
    inst_scale: float,
    source_range,
    up_axis: int = 2,
    rotate_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    multiplier: float = 1.0,
    mode: str = "height",
    anchor_range=None,
) -> Fit:
    """Fit the asset to the object-space size implied by a rendered instance.

    ``target_world_range`` is the captured instance's WORLD bbox (its real
    rendered size -- reliable, unlike the mesh prototype's object bbox), and
    ``inst_scale`` is that instance's world scale along ``up_axis``; the
    object-space size the replacement needs is ``target_world / inst_scale``.

    Position (``anchor_range`` = the captured mesh's OBJECT-space bbox, when
    available): the replacement's base is aligned to the captured mesh's base
    (up-axis min) and centered on its other axes -- so it coincides with where the
    ORIGINAL sat in object space. Every instance then places it exactly like the
    original, on the terrain, regardless of per-instance scale. Without an anchor,
    base -> object origin (0).
    """
    src = _rotate_range(source_range, rotate_xyz)
    tmetric = _size_metric(target_world_range.GetSize(), mode, up_axis) / max(inst_scale, 1e-9)
    smetric = _size_metric(src.GetSize(), mode, up_axis)
    scale = (tmetric / smetric) if smetric > 1e-9 else 1.0
    scale *= max(multiplier, 1e-6)

    trans = [0.0, 0.0, 0.0]
    for ax in range(3):
        if ax == up_axis:
            base = anchor_range.GetMin()[ax] if anchor_range is not None else 0.0
            trans[ax] = base - scale * src.GetMin()[ax]          # base -> original base
        else:
            ctr = anchor_range.GetMidpoint()[ax] if anchor_range is not None else 0.0
            trans[ax] = ctr - scale * src.GetMidpoint()[ax]      # center -> original center
    return Fit(scale=float(scale), translate=(float(trans[0]), float(trans[1]), float(trans[2])),
               rotate=tuple(float(v) for v in rotate_xyz))


def author_fit(stage, child_prim_path: str, fit: Fit, save_layer=None) -> bool:
    """Author ``fit`` as ``xformOp:translate|rotateXYZ|scale`` on ``child_prim_path``.

    ``child_prim_path`` is the ``ref_<uuid>`` xform returned by
    ``add_new_reference``. Ops are (re)written idempotently. Returns success.
    """
    from pxr import Gf, UsdGeom  # type: ignore

    prim = stage.GetPrimAtPath(child_prim_path)
    if not prim or not prim.IsValid():
        _LOGGER.warning("author_fit: prim not found: %s", child_prim_path)
        return False
    xf = UsdGeom.Xformable(prim)
    # ClearXformOpOrder only clears the ORDER attr; the op attributes
    # (xformOp:translate, etc.) authored by add_new_reference remain, so
    # AddTranslateOp() would raise "attribute already exists" (Tf.ErrorException).
    # Remove the op attributes first, then add fresh.
    xf.ClearXformOpOrder()
    for name in list(prim.GetPropertyNames()):
        if name.startswith("xformOp:"):
            try:
                prim.RemoveProperty(name)
            except Exception:  # noqa: BLE001
                pass
    xf.AddTranslateOp().Set(Gf.Vec3d(*fit.translate))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*fit.rotate))
    xf.AddScaleOp().Set(Gf.Vec3f(fit.scale, fit.scale, fit.scale))
    return True
