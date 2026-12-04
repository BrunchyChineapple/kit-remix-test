"""Surface-conforming normal sampling for the scatter brush.

The RTX viewport pick returns only a world position + prim path -- it carries
**no surface normal** (``RemixRequestQueryType`` only exposes PATH/WORLDPOS). So
to make painted clumps conform to sloped ground (instead of standing straight up
on the world up-axis), the brush derives the surface normal from the captured
mesh's own geometry.

``SurfaceSampler`` loads a captured mesh's points + per-vertex normals, holds
them in **world space**, and answers two queries for a world-space point:

- :meth:`closest` -> the closest point on the surface and the barycentric-
  interpolated unit normal there (smooth conformance when the mesh carries
  authored per-vertex normals; a computed face normal otherwise).

Captured terrain is chunked into many small meshes (tens of points each), so a
brute-force closest-triangle search is fast; a coarse AABB reject keeps it cheap
even for larger chunks.

``pxr`` is imported behind a guard (mirroring ``models.py``) so the module stays
importable -- and the pure-math helpers unit-testable -- without USD installed.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional, Tuple

try:  # pragma: no cover - import guard exercised only by environment
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt  # type: ignore

    HAS_PXR = True
except ImportError:  # pragma: no cover - exercised only without USD installed
    Gf = Sdf = Usd = UsdGeom = Vt = None  # type: ignore
    HAS_PXR = False

__all__ = ["SurfaceSampler", "closest_point_on_triangle", "resolve_mesh_geometry"]

_LOGGER = logging.getLogger(__name__)
_EPS = 1e-12


def closest_point_on_triangle(p, a, b, c):
    """Return ``(closest_point, (u, v, w))`` for point ``p`` vs triangle ``abc``.

    ``(u, v, w)`` are the barycentric coordinates of the closest point (``u`` for
    ``a``, ``v`` for ``b``, ``w`` for ``c``), so a caller can interpolate
    per-vertex attributes (e.g. normals). Standard Ericson "Real-Time Collision
    Detection" region test. All inputs are ``Gf.Vec3d``.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab * ap  # dot
    d2 = ac * ap
    if d1 <= 0.0 and d2 <= 0.0:
        return a, (1.0, 0.0, 0.0)

    bp = p - b
    d3 = ab * bp
    d4 = ac * bp
    if d3 >= 0.0 and d4 <= d3:
        return b, (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3) if (d1 - d3) != 0.0 else 0.0
        return a + ab * v, (1.0 - v, v, 0.0)

    cp = p - c
    d5 = ab * cp
    d6 = ac * cp
    if d6 >= 0.0 and d5 <= d6:
        return c, (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6) if (d2 - d6) != 0.0 else 0.0
        return a + ac * w, (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    denom = (d4 - d3) + (d5 - d6)
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / denom if denom != 0.0 else 0.0
        return b + (c - b) * w, (0.0, 1.0 - w, w)

    # Interior of the face.
    denom_total = va + vb + vc
    if abs(denom_total) <= _EPS:
        return a, (1.0, 0.0, 0.0)
    inv = 1.0 / denom_total
    v = vb * inv
    w = vc * inv
    u = 1.0 - v - w
    return a + ab * v + ac * w, (u, v, w)


def resolve_mesh_geometry(stage, container_path):
    """Resolve a captured-mesh container to a ``UsdGeom.Mesh`` and its world xform.

    Returns ``(mesh_prim, local_to_world)`` or ``(None, None)``.

    Prefers a ``Mesh``-typed descendant of the composed container (the common
    case: ``/RootNode/meshes/mesh_<hash>/mesh``). When the composed container
    exposes no geometry (a scatter ``over`` can shadow the capture's geometry
    reference in some layer stacks), falls back to opening the per-mesh capture
    file the container references (``deps/captures/meshes/mesh_<hash>.usd``) and
    reading the geometry there, transformed by the composed container's xform.
    """
    if not HAS_PXR or stage is None:
        return None, None
    container = stage.GetPrimAtPath(container_path)
    if not (container and container.IsValid()):
        return None, None

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    # 1) composed Mesh descendant
    for prim in Usd.PrimRange(container):
        if prim.GetTypeName() == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            if mesh.GetPointsAttr().Get():
                return mesh, xform_cache.GetLocalToWorldTransform(prim)

    # 2) fallback: open the per-mesh reference file
    try:
        mesh_prim, l2w = _open_referenced_geometry(stage, container, xform_cache)
        if mesh_prim is not None:
            return mesh_prim, l2w
    except Exception:  # noqa: BLE001 - fallback is best-effort
        _LOGGER.debug("surface: referenced-geometry fallback failed", exc_info=True)
    return None, None


def _open_referenced_geometry(stage, container, xform_cache):
    """Open the container's per-mesh reference file and return its Mesh + xform."""
    # Find the authored reference + the layer that authored it (to anchor the
    # relative asset path).
    asset_path = None
    anchor_dir = None
    for spec in container.GetPrimStack():
        ref_list = spec.referenceList
        refs = (
            list(ref_list.prependedItems)
            + list(ref_list.explicitItems)
            + list(ref_list.appendedItems)
        )
        for ref in refs:
            if ref.assetPath:
                asset_path = ref.assetPath
                layer_real = spec.layer.realPath or ""
                anchor_dir = os.path.dirname(layer_real) if layer_real else None
                break
        if asset_path:
            break
    if not asset_path:
        return None, None

    # Resolve relative to the authoring layer's directory (handles the ``//``
    # capture path convention). Normpath collapses the doubled separator.
    resolved = asset_path
    if anchor_dir and not os.path.isabs(asset_path):
        resolved = os.path.normpath(os.path.join(anchor_dir, asset_path.replace("//", "/")))
    sub = Usd.Stage.Open(resolved)
    if sub is None:
        return None, None
    root = sub.GetDefaultPrim() or sub.GetPseudoRoot()
    for prim in Usd.PrimRange(root):
        if prim.GetTypeName() == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            if mesh.GetPointsAttr().Get():
                # The composed container's world xform positions this geometry
                # (the per-mesh file is authored in the container's local space).
                l2w = xform_cache.GetLocalToWorldTransform(container)
                return mesh, l2w
    return None, None


class SurfaceSampler:
    """Closest-point + interpolated-normal queries over a captured mesh.

    Build it once per painted target mesh (cheap; captured chunks are small),
    then query :meth:`closest` per stamp / per clump to conform placements to
    the ground. Geometry is stored in **world space** so queries take the
    picked world position directly.

    Construct via :meth:`from_mesh_prim` (extracts + triangulates a
    ``UsdGeom.Mesh``) or :meth:`build` (from a captured-mesh container path on a
    stage). ``is_valid`` is ``False`` when no usable geometry was found, in which
    case the brush keeps its previous world-up behaviour.
    """

    def __init__(self, triangles) -> None:
        # Each triangle: (p0, p1, p2, n0, n1, n2) as Gf.Vec3d (world space).
        self._tris = triangles or []

    @property
    def is_valid(self) -> bool:
        return bool(self._tris)

    # -- construction ----------------------------------------------------

    @classmethod
    def build(cls, stage, container_path, local_to_world=None) -> "SurfaceSampler":
        """Build from a captured-mesh container path on ``stage`` (or empty).

        ``local_to_world`` overrides the transform applied to the geometry. Pass
        the captured **instance's** object->world matrix here: the geometry is
        authored in the mesh's local space (the container transform is identity),
        but it is rendered -- and picked -- at the instance's world location, so
        the instance transform is what aligns the sampled surface with picks.
        When ``None``, the composed container's own transform is used.
        """
        if not HAS_PXR:
            return cls(None)
        mesh, l2w = resolve_mesh_geometry(stage, container_path)
        if mesh is None:
            return cls(None)
        return cls.from_mesh_prim(mesh, local_to_world if local_to_world is not None else l2w)

    @classmethod
    def from_mesh_prim(cls, mesh, local_to_world=None) -> "SurfaceSampler":
        """Build from a ``UsdGeom.Mesh`` prim, transformed by ``local_to_world``."""
        if not HAS_PXR or mesh is None:
            return cls(None)
        try:
            tris = cls._extract_triangles(mesh, local_to_world)
        except Exception:  # noqa: BLE001 - never let geometry extraction break paint
            _LOGGER.debug("surface: triangle extraction failed", exc_info=True)
            tris = []
        return cls(tris)

    @staticmethod
    def _extract_triangles(mesh, local_to_world):
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:
            return []

        l2w = local_to_world
        # Normal transform = inverse-transpose of the linear part.
        normal_mat = None
        if l2w is not None:
            normal_mat = l2w.GetInverse().GetTranspose()

        def xf_point(p):
            v = Gf.Vec3d(p[0], p[1], p[2])
            return l2w.Transform(v) if l2w is not None else v

        def xf_normal(n):
            v = Gf.Vec3d(n[0], n[1], n[2])
            if normal_mat is not None:
                v = normal_mat.TransformDir(v)
            ln = v.GetLength()
            return v / ln if ln > _EPS else Gf.Vec3d(0.0, 0.0, 1.0)

        world_pts = [xf_point(p) for p in points]

        # Per-vertex (or per-face-vertex) normals -> world. Faceted face normal
        # is the fallback when the mesh carries no usable normals.
        normals = mesh.GetNormalsAttr().Get()
        interp = mesh.GetNormalsInterpolation()
        world_vtx_normals = None
        face_varying = False
        if normals:
            if interp == UsdGeom.Tokens.vertex or interp == UsdGeom.Tokens.varying:
                if len(normals) == len(points):
                    world_vtx_normals = [xf_normal(n) for n in normals]
            elif interp == UsdGeom.Tokens.faceVarying:
                face_varying = True

        tris = []
        idx = 0          # running index into faceVertexIndices
        fv_cursor = 0    # running index into faceVarying normals
        for count in counts:
            if count < 3:
                idx += count
                fv_cursor += count
                continue
            face_idx = [indices[idx + k] for k in range(count)]
            face_fv = [fv_cursor + k for k in range(count)]
            # Fan-triangulate the polygon.
            for t in range(1, count - 1):
                ia, ib, ic = face_idx[0], face_idx[t], face_idx[t + 1]
                pa, pb, pc = world_pts[ia], world_pts[ib], world_pts[ic]
                if world_vtx_normals is not None:
                    na, nb, nc = (
                        world_vtx_normals[ia],
                        world_vtx_normals[ib],
                        world_vtx_normals[ic],
                    )
                elif face_varying and normals and len(normals) >= fv_cursor + count:
                    na = xf_normal(normals[face_fv[0]])
                    nb = xf_normal(normals[face_fv[t]])
                    nc = xf_normal(normals[face_fv[t + 1]])
                else:
                    fn = Gf.Cross(pb - pa, pc - pa)
                    ln = fn.GetLength()
                    fn = fn / ln if ln > _EPS else Gf.Vec3d(0.0, 0.0, 1.0)
                    na = nb = nc = fn
                tris.append((pa, pb, pc, na, nb, nc))
            idx += count
            fv_cursor += count
        return tris

    # -- query -----------------------------------------------------------

    def closest(self, world_point) -> Optional[Tuple[object, object]]:
        """Return ``(surface_point, unit_normal)`` closest to ``world_point``.

        ``surface_point`` snaps the query onto the mesh; ``unit_normal`` is the
        barycentric-interpolated (smooth) surface normal there. Returns ``None``
        when the sampler has no geometry.
        """
        if not self._tris:
            return None
        p = Gf.Vec3d(world_point[0], world_point[1], world_point[2])
        best_d2 = None
        best_pt = None
        best_bary = None
        best_tri = None
        for tri in self._tris:
            cp, bary = closest_point_on_triangle(p, tri[0], tri[1], tri[2])
            d = cp - p
            d2 = d * d  # squared length (dot)
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_pt = cp
                best_bary = bary
                best_tri = tri
        u, v, w = best_bary
        n = best_tri[3] * u + best_tri[4] * v + best_tri[5] * w
        ln = n.GetLength()
        if ln <= _EPS:
            n = best_tri[3]
            ln = n.GetLength() or 1.0
        return best_pt, (n / ln)
