"""Density-driven placement sampling for the scatter brush.

``PlacementSampler`` turns a single surface hit plus the active brush settings
into a list of concrete :class:`~lightspeed.trex.scatter.models.Placement`
values -- the "where and how do instances land around this hit" service
consumed by ``ScatterBrush`` during a stroke (design "Component 5:
PlacementSampler").

Design contract (design "Placement sampling"):
    Preconditions
        - ``hit.normal`` is unit length; ``palette`` is non-empty.
        - ``BrushSettings`` validation rules hold.
    Postconditions
        - Returns between ``0`` and ``count`` placements (0 only if palette
          picks fail).
        - Every placement's ``translate`` lies within ``radius`` of
          ``hit.point`` in the surface tangent plane.
        - Every placement's ``scale`` is within ``scale_range``; ``orient`` is
          normalized.
    Loop invariants
        - All placements appended so far reference a valid palette asset.
        - The RNG is advanced deterministically, so a given ``seed`` reproduces
          the stroke.

``pxr`` is imported behind a guard (mirroring the ``HAS_PXR`` pattern in
``models.py``) so this module stays importable in environments without USD;
sampling itself uses ``pxr.Gf`` for the position/orientation math at runtime.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

from .models import HAS_PXR, BrushSettings, Placement, SurfaceHit
from .palette import AssetPalette

try:  # pragma: no cover - import guard exercised only by environment
    from pxr import Gf  # type: ignore
except ImportError:  # pragma: no cover - exercised only without USD installed
    Gf = None  # type: ignore

__all__ = [
    "PlacementSampler",
    "world_up",
    "blend_normal",
    "project_to_surface_plane",
    "orientation_from_up_and_yaw",
    "tangent_basis",
    "spin_about_axis",
]

# Stage up axis used as the default orientation reference. The brush disc is
# sampled in the local XY plane (Z up), so the world up axis is +Z; this keeps
# the disc, its projection onto the tangent plane, and the orientation math in
# one consistent frame.
_WORLD_UP: Tuple[float, float, float] = (0.0, 0.0, 1.0)

# Below this length a blended/normal vector is considered degenerate and the
# world-up direction is used instead, so orientation is always well defined.
_DEGENERATE_EPS = 1e-9

# Hard cap on instances authored per stamp. ``density`` is the requested count
# per stamp; this just protects against a runaway value stalling the app.
_MAX_PLACEMENTS_PER_STAMP = 100

# Quantization (in 1/100 world unit) applied to the hit point when deriving the
# per-stamp RNG seed. Snapping the cursor position to a grid before seeding is
# what makes a hover *preview* and the eventual *commit* identical: tiny
# sub-quantum cursor jitter between the preview frame and the click maps to the
# same seed, so the same layout is produced (design "preview must EQUAL commit").
_SEED_QUANTIZE = 100.0


def _stamp_seed(point: object, base_seed: int) -> int:
    """Return a deterministic RNG seed for a stamp at ``point``.

    The seed depends only on the (quantized) world position and the brush
    ``seed`` -- never on stroke history -- so a stamp at a given cursor location
    always produces the same placements whether it is being *previewed* (hover)
    or *committed* (click). Quantizing to :data:`_SEED_QUANTIZE` before hashing
    absorbs sub-quantum cursor jitter so the preview frame and the click agree.

    Uses ``hash`` over a tuple of *ints* only: integer/tuple hashing is not
    affected by ``PYTHONHASHSEED`` randomization (unlike ``str``/``bytes``), so
    the seed is stable across processes -- which the offline determinism test
    relies on.
    """
    try:
        qx = int(round(float(point[0]) * _SEED_QUANTIZE))
        qy = int(round(float(point[1]) * _SEED_QUANTIZE))
        qz = int(round(float(point[2]) * _SEED_QUANTIZE))
    except (TypeError, IndexError, ValueError):
        qx = qy = qz = 0
    return hash((qx, qy, qz, int(base_seed)))


def _require_pxr() -> None:
    if not HAS_PXR or Gf is None:
        raise RuntimeError(
            "PlacementSampler requires the USD 'pxr' libraries for placement math"
        )


def world_up() -> "Gf.Vec3d":
    """Return the stage world up axis (+Z) as a ``Gf.Vec3d``."""
    _require_pxr()
    return Gf.Vec3d(*_WORLD_UP)


def blend_normal(up: "Gf.Vec3d", normal: "Gf.Vec3d", blend: float) -> "Gf.Vec3d":
    """Blend ``up`` toward ``normal`` by ``blend`` and return a unit vector.

    ``blend`` runs ``0..1``: ``0`` keeps the world-up direction, ``1`` is fully
    surface-aligned. A degenerate blend (e.g. ``up`` and ``normal`` cancelling)
    falls back to the world-up direction so the result is always unit length.
    """
    _require_pxr()
    blended = up * (1.0 - blend) + normal * blend
    length = blended.GetLength()
    if length <= _DEGENERATE_EPS:
        return Gf.Vec3d(up).GetNormalized()
    return blended.GetNormalized()


def project_to_surface_plane(local: "Gf.Vec3d", normal: "Gf.Vec3d") -> "Gf.Vec3d":
    """Project a local disc offset onto the tangent plane of ``normal``.

    Removes the component of ``local`` along ``normal`` so the offset lies in
    the surface tangent plane. Because the projection is a contraction, the
    projected length never exceeds ``|local|`` -- which keeps placements within
    the brush radius (design Property 2).
    """
    _require_pxr()
    along = local * normal  # Gf.Vec3d.__mul__ with a vector is the dot product
    return local - normal * along


def orientation_from_up_and_yaw(up: "Gf.Vec3d", yaw: float) -> "Gf.Quatf":
    """Build a normalized orientation that aligns +Z to ``up`` then spins ``yaw``.

    ``yaw`` is in degrees and is applied as a rotation about the (already
    aligned) ``up`` axis. The returned ``Gf.Quatf`` is normalized within the
    model layer's tolerance so :class:`Placement` validation passes.
    """
    _require_pxr()
    align = Gf.Rotation(Gf.Vec3d(*_WORLD_UP), up)
    spin = Gf.Rotation(up, float(yaw))
    combined = align * spin
    quat = Gf.Quatf(combined.GetQuat())
    return quat.GetNormalized()


def tangent_basis(normal: "Gf.Vec3d") -> Tuple["Gf.Vec3d", "Gf.Vec3d"]:
    """Return two orthonormal vectors spanning the plane perpendicular to ``normal``.

    Works for *any* surface up direction (Y-up or Z-up stages, sloped terrain),
    so the brush disc is sampled in the actual ground plane rather than assuming
    a fixed world axis. ``normal`` need not be pre-normalized.
    """
    _require_pxr()
    n = Gf.Vec3d(normal).GetNormalized()
    # Choose a reference axis that is not (near) parallel to the normal.
    ref = Gf.Vec3d(1.0, 0.0, 0.0) if abs(n[0]) < 0.9 else Gf.Vec3d(0.0, 1.0, 0.0)
    tangent = ref - n * (ref * n)  # remove the component along n (``*`` is dot)
    if tangent.GetLength() <= _DEGENERATE_EPS:
        ref = Gf.Vec3d(0.0, 0.0, 1.0)
        tangent = ref - n * (ref * n)
    tangent = tangent.GetNormalized()
    bitangent = Gf.Cross(n, tangent).GetNormalized()
    return tangent, bitangent


def spin_about_axis(axis: "Gf.Vec3d", yaw: float) -> "Gf.Quatf":
    """Return a normalized quaternion spinning ``yaw`` degrees about ``axis``.

    Used so scattered assets keep their authored (upright) orientation and are
    only rotated randomly around the surface up axis -- the desired behaviour
    for grass / ground cover, independent of the stage's up-axis convention.
    """
    _require_pxr()
    rotation = Gf.Rotation(Gf.Vec3d(axis).GetNormalized(), float(yaw))
    return Gf.Quatf(rotation.GetQuat()).GetNormalized()


class PlacementSampler:
    """Scatter instances within the brush disc around a surface hit.

    Args:
        rng: A seeded ``random.Random`` instance. All randomness (disc position,
            yaw, uniform scale, and per-placement asset selection) is drawn from
            it, so an identically seeded RNG reproduces a stroke (design
            Property 4 / determinism).
    """

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng
        # Optional per-target surface sampler (set by the extension when a
        # captured mesh is resolved). When present, each clump is snapped onto
        # the real surface and oriented to the interpolated surface normal there
        # -- so placements conform to slopes instead of standing on world-up.
        self._surface = None
        # Manual base-yaw offset (degrees) added to every clump's yaw, set live
        # by the viewport rotate keys (Numpad 4/6). It is a transient authoring
        # aid -- applied AFTER the random draw so it never disturbs the RNG
        # stream, keeping ``preview`` and ``commit`` in lockstep for a given
        # cursor position + base yaw.
        self._base_yaw = 0.0

    def set_surface(self, surface) -> None:
        """Set (or clear) the surface sampler used for slope-conforming normals.

        ``surface`` is a :class:`~lightspeed.trex.scatter.surface.SurfaceSampler`
        (or ``None``). When ``None`` -- or when it reports no geometry -- the
        sampler falls back to the hit's normal (the prior behaviour).
        """
        self._surface = surface if (surface is not None and getattr(surface, "is_valid", False)) else None

    def set_base_yaw(self, degrees: float) -> None:
        """Set the manual base-yaw offset (degrees) applied to every clump.

        Driven by the viewport rotate keys so the user can spin the ghost
        preview before committing; the committed stamp uses the same offset, so
        it lands exactly as previewed. Purely additive on top of the random yaw
        jitter, so it does not advance or perturb the RNG.
        """
        try:
            self._base_yaw = float(degrees)
        except (TypeError, ValueError):
            self._base_yaw = 0.0

    def preview(
        self,
        hit: SurfaceHit,
        settings: BrushSettings,
        palette: AssetPalette,
    ) -> List[Placement]:
        """Return the placements a stamp at ``hit`` *would* author -- without authoring.

        This is the hover-preview entry point used by the viewport overlay to
        draw ghost markers. It delegates to :meth:`sample`, which is pure (it
        only computes and returns placements; authoring is the writer's job), so
        ``preview(hit) == sample(hit)`` for the same cursor position, brush
        settings, palette state, and base yaw -- the hard requirement that the
        ghost preview equal the eventual commit. Only enabled palette assets are
        ever placed (``palette.pick`` skips unticked entries), so the preview
        shows exactly the loaded-and-ticked assets.
        """
        return self.sample(hit, settings, palette)

    def sample(
        self,
        hit: SurfaceHit,
        settings: BrushSettings,
        palette: AssetPalette,
    ) -> List[Placement]:
        """Produce placements for one surface hit (design "Placement sampling").

        Args:
            hit: The world-space surface hit to scatter around. ``hit.normal``
                must be unit length.
            settings: The active brush settings (validated ``BrushSettings``).
            palette: The asset palette; one asset is picked per placement.

        Returns:
            Between ``0`` and ``count`` placements, where ``count = max(1,
            round(density))`` -- i.e. ``density`` is the number of clumps per
            stamp (not scaled by radius), capped by
            :data:`_MAX_PLACEMENTS_PER_STAMP`. The first clump lands exactly at
            ``hit.point``; any extras are scattered within the brush disc.
            Placements are skipped when the palette has no valid asset to pick.
        """
        _require_pxr()
        s = settings

        # Deterministic per-stamp seeding (design "preview must EQUAL commit"):
        # reseed the RNG from the quantized hit position + brush seed at the top
        # of every stamp, so a stamp at a given cursor location yields the SAME
        # layout whether it is previewed (hover) or committed (click). This makes
        # the RNG stream a pure function of (position, seed) rather than of
        # stroke history, which is what keeps ``preview(hit) == commit(hit)``.
        self._rng.seed(_stamp_seed(hit.point, s.seed))

        # ``density`` is the clump count per stamp (intuitive for a stamp tool
        # with large assets); radius only controls how extra clumps spread out.
        count = max(1, int(round(s.density)))
        # Safety cap so one stamp can never try to author thousands of prims.
        count = min(count, _MAX_PLACEMENTS_PER_STAMP)

        # Build a ground-plane basis from the surface up/normal so the disc is
        # sampled in the actual surface plane regardless of the stage up axis.
        normal = Gf.Vec3d(hit.normal).GetNormalized()
        tangent, bitangent = tangent_basis(normal)
        up = world_up()

        # Per-stamp rotation: draw ONE random yaw for the whole stamp so every
        # clump in this stamp shares it (vs the default per-clump randomization).
        # Drawn here -- after the deterministic reseed, before the clump loop --
        # so preview and commit consume the RNG identically and agree.
        stamp_yaw = None
        if getattr(s, "per_stamp_rotation", False):
            stamp_yaw = self._rng.uniform(s.yaw_range[0], s.yaw_range[1])

        # Distribute the stamp's clump slots across the enabled assets in
        # proportion to their weights (deterministic largest-remainder split):
        # an asset at weight 2 fills twice as many of this stamp's clumps as one
        # at weight 1. Falls back to per-clump weighted picks for palettes that
        # don't expose ``allocate`` (duck-typed fakes). The allocation has one
        # entry per clump and is consumed positionally below.
        allocate = getattr(palette, "allocate", None)
        if callable(allocate):
            allocation = allocate(count, self._rng)
        else:
            allocation = [palette.pick(self._rng) for _ in range(count)]
            allocation = [a for a in allocation if a is not None]
        if not allocation:
            return []  # no enabled/valid asset to place

        placements: List[Placement] = []
        for i, asset in enumerate(allocation):
            if i == 0:
                # First clump lands exactly under the cursor (deliberate stamp).
                offset = Gf.Vec3d(0.0, 0.0, 0.0)
            else:
                # Uniform sample in the brush disc (sqrt for uniform area density).
                theta = self._rng.uniform(0.0, 2.0 * math.pi)
                r = s.radius * math.sqrt(self._rng.random()) * s.position_jitter
                # Offset lies in the surface tangent plane (perp to the normal),
                # so |offset| <= radius keeps placements within the brush disc.
                offset = tangent * (r * math.cos(theta)) + bitangent * (r * math.sin(theta))
            translate = hit.point + offset

            # Conform to the real ground: snap this clump onto the surface and
            # read the interpolated normal there (per-clump, so a stroke across
            # a slope follows it). Falls back to the stamp normal when no
            # surface sampler is available.
            clump_normal = normal
            if self._surface is not None:
                snapped = self._surface.closest(translate)
                if snapped is not None:
                    surf_pt, surf_n = snapped
                    translate = surf_pt
                    clump_normal = Gf.Vec3d(surf_n).GetNormalized()

            # Orientation: when aligning to the surface, tilt the asset's up
            # toward the (blended) surface normal then spin a random yaw about
            # it. Otherwise keep the asset upright (spin about world up) -- the
            # right behaviour for grass on flat ground / when align is off.
            yaw = self._rng.uniform(s.yaw_range[0], s.yaw_range[1])
            # Per-stamp rotation overrides the per-clump draw with the single
            # yaw drawn for this stamp, so all clumps face the same way.
            if stamp_yaw is not None:
                yaw = stamp_yaw
            # Manual base-yaw offset (Numpad rotate keys) is added AFTER the
            # random draw so it never perturbs the RNG stream -- preview and
            # commit stay identical for the same (position, seed, base_yaw).
            yaw += self._base_yaw
            if s.align_to_normal:
                oriented_up = blend_normal(up, clump_normal, s.normal_blend)
                orient = orientation_from_up_and_yaw(oriented_up, yaw)
            else:
                orient = spin_about_axis(up, yaw)

            # Asset for this clump comes from the proportional allocation above
            # (weights map directly to how many clumps each asset fills). The
            # per-asset scale range overrides the global one when set, so a mixed
            # brush scales each asset independently (big rocks + small grass).
            # Drawn AFTER the asset is known.
            srange = asset.scale_range_or((s.scale_range[0], s.scale_range[1]))
            scale = self._rng.uniform(srange[0], srange[1])
            placements.append(
                Placement(asset=asset, translate=translate, orient=orient, scale=scale)
            )

        return placements
