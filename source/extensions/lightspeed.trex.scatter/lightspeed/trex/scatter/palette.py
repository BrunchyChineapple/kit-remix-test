"""The brush asset palette.

``AssetPalette`` holds the set of source asset references the brush can scatter
and selects among them. It is backed by an *evolving* library rather than a
fixed set: a modder can browse assets already referenced in the open stage
(``discover_used_assets``), register brand-new art-team assets as they land
(``add_asset``), drop entries (``remove_asset``), and the brush draws one asset
per placement via weighted-random selection (``pick``).

Validation (design "Component 6: AssetPalette", Requirements 2.1/2.3/9.1-9.3):
every added or discovered prim path must resolve to an existing, *referenceable*
prim on the stage. Unresolved paths are rejected by ``add_asset``; entries that
later become unresolved are silently skipped by ``pick`` so a stale palette
entry can never poison a stroke.

The enabled-asset set is capped at ``MAX_ENABLED_ASSETS`` (64, Requirement 2.4);
the minimum of one enabled asset is a precondition for *painting* and is
enforced by the stroke orchestrator at ``begin_stroke`` time, not here, because
an empty palette is a legitimate intermediate editing state.

``pxr`` is imported behind a guard (mirroring ``models.py``) so this module is
importable -- and unit-testable -- without USD installed. The palette never
requires the real ``pxr`` types directly: it talks to the stage through a small
duck-typed surface (``GetPrimAtPath``, ``Traverse``) so tests can inject a fake
stage, and the extension passes the live ``Usd.Stage``.
"""

from __future__ import annotations

import math
import random
import uuid
from typing import Dict, List, NamedTuple, Optional

from .models import AssetRef

try:  # pragma: no cover - import guard exercised only by environment
    from pxr import Usd  # type: ignore  # noqa: F401

    HAS_PXR = True
except ImportError:  # pragma: no cover - exercised only without USD installed
    Usd = None  # type: ignore
    HAS_PXR = False

__all__ = [
    "HAS_PXR",
    "MIN_ENABLED_ASSETS",
    "MAX_ENABLED_ASSETS",
    "SEPARATOR_KEY_PREFIX",
    "PaletteItem",
    "AssetPalette",
]

# Bounds on the enabled-asset set (Requirement 2.4). The maximum is enforced by
# ``add_asset``; the minimum is a stroke precondition enforced upstream.
MIN_ENABLED_ASSETS = 1
MAX_ENABLED_ASSETS = 64

# Separator item keys are prefixed so they can never collide with asset prim
# paths (which always start with "/").
SEPARATOR_KEY_PREFIX = "sep:"


class PaletteItem(NamedTuple):
    """One row in the palette's display order: an asset or a named separator.

    ``kind`` is ``"asset"`` or ``"separator"``. For an asset, ``ref`` is the
    :class:`AssetRef` and ``name`` is ``None``; for a separator, ``ref`` is
    ``None`` and ``name`` is the (possibly empty) group label. ``key`` is the
    item's stable identity in the palette order (an asset prim path, or a
    ``sep:``-prefixed id).
    """

    kind: str
    key: str
    ref: Optional[AssetRef]
    name: Optional[str]


def _prim_path_str(prim: object) -> str:
    """Return a prim's path as a plain string.

    Accepts a ``pxr.Usd.Prim`` (via ``GetPath``) or any object exposing the same
    method; falls back to ``str(prim)`` for minimal fakes.
    """
    get_path = getattr(prim, "GetPath", None)
    if callable(get_path):
        return str(get_path())
    return str(prim)


def _prim_is_referenceable(prim: object) -> bool:
    """Return whether ``prim`` resolves to an existing, referenceable prim.

    A prim is referenceable when it exists on the stage and is valid. ``None``
    (no prim at the path) and invalid prims are rejected. A minimal fake that
    omits ``IsValid`` is treated as valid as long as it is not ``None``.
    """
    if prim is None:
        return False
    is_valid = getattr(prim, "IsValid", None)
    if callable(is_valid):
        return bool(is_valid())
    return True


def _prim_has_references(prim: object) -> bool:
    """Return whether ``prim`` already references/places a source asset.

    Used by discovery to surface "the assets already used in the mod". Prefers
    ``HasAuthoredReferences`` when the prim exposes it; a minimal fake that omits
    it is included as long as it is referenceable.
    """
    has_refs = getattr(prim, "HasAuthoredReferences", None)
    if callable(has_refs):
        return bool(has_refs())
    return True


class AssetPalette:
    """An evolving, weighted set of source asset references for the brush.

    Parameters
    ----------
    stage:
        The open USD stage (``Usd.Stage``) used to validate that asset prim
        paths resolve to existing referenceable prims, and to discover assets
        already used in the mod. May be ``None`` (the extension can set it later
        via :meth:`set_stage`); while no stage is set, path validation is
        skipped because it cannot be performed, and discovery yields nothing.
        Tests inject a duck-typed fake stage exposing ``GetPrimAtPath`` and
        ``Traverse``.
    """

    def __init__(self, stage: object = None) -> None:
        self._stage = stage
        # prim_path -> AssetRef. Lookup table; the display/iteration order is
        # held by ``self._order`` (which interleaves assets and separators).
        self._assets: Dict[str, AssetRef] = {}
        # Subset of prim paths currently active for painting. New assets are
        # enabled by default; the panel exposes a per-asset checkbox so a modder
        # can choose which assets a brush stroke scatters (a stroke mixes all
        # enabled assets by weight).
        self._enabled: set = set()
        # Named separator rows (group dividers), sep_id -> label. These are
        # display-only: they never participate in pick()/allocate()/list_assets()
        # so a stroke can never paint a separator.
        self._separators: Dict[str, str] = {}
        # Combined display order: a list of item keys (asset prim paths and
        # separator ids) interleaved. Single source of truth for ordering.
        self._order: List[str] = []

    # -- stage wiring ----------------------------------------------------

    def set_stage(self, stage: object) -> None:
        """Set or replace the stage used for validation and discovery."""
        self._stage = stage

    # -- discovery -------------------------------------------------------

    def discover_used_assets(self) -> List[AssetRef]:
        """Enumerate referenceable source prims already present in the stage.

        Returns one :class:`AssetRef` per prim that exists, is referenceable,
        and already carries an authored reference (i.e. an asset the mod already
        uses). This is a read-only browse helper -- it does not add anything to
        the enabled palette; the caller (panel) decides what to register. When
        no stage is set, returns an empty list.
        """
        if self._stage is None:
            return []
        traverse = getattr(self._stage, "Traverse", None)
        if not callable(traverse):
            return []

        discovered: List[AssetRef] = []
        seen: set = set()
        for prim in traverse():
            if not _prim_is_referenceable(prim):
                continue
            if not _prim_has_references(prim):
                continue
            prim_path = _prim_path_str(prim)
            if prim_path in seen:
                continue
            seen.add(prim_path)
            discovered.append(
                AssetRef(
                    prim_path=prim_path,
                    layer_id=self._resolve_layer_id(prim),
                    weight=1.0,
                )
            )
        return discovered

    # -- mutation --------------------------------------------------------

    def add_asset(
        self,
        prim_path: str,
        weight: float = 1.0,
        scale_min: object = None,
        scale_max: object = None,
    ) -> None:
        """Register an asset prim in the palette.

        The path must resolve to an existing referenceable prim on the stage;
        unresolved paths are rejected (Requirements 2.3, 9.1). Re-adding an
        existing path updates its selection weight rather than duplicating it.
        Adding a brand-new path is refused once the enabled set already holds
        :data:`MAX_ENABLED_ASSETS` entries (Requirement 2.4).

        ``scale_min``/``scale_max`` set an optional per-asset scale range
        (both or neither). When re-adding an existing asset and they are left
        ``None``, the asset's previously stored per-asset scale is preserved
        (so updating the weight does not clobber the scale).

        Raises
        ------
        ValueError
            If the path does not resolve to a referenceable prim, or adding a
            new entry would exceed the maximum enabled-asset count. ``weight``
            validity (``> 0``) is enforced by :class:`AssetRef`.
        """
        if not isinstance(prim_path, str) or not prim_path:
            raise ValueError(f"prim_path must be a non-empty string, got {prim_path!r}")

        prim = self._get_prim(prim_path)
        if self._stage is not None and not _prim_is_referenceable(prim):
            raise ValueError(
                f"prim_path {prim_path!r} does not resolve to an existing "
                f"referenceable prim on the stage"
            )

        is_new = prim_path not in self._assets
        if is_new and len(self._assets) >= MAX_ENABLED_ASSETS:
            raise ValueError(
                f"cannot enable more than {MAX_ENABLED_ASSETS} assets "
                f"(Requirement 2.4)"
            )

        # Preserve an existing per-asset scale when re-adding without a new one.
        if scale_min is None and scale_max is None and not is_new:
            existing = self._assets[prim_path]
            scale_min, scale_max = existing.scale_min, existing.scale_max

        # AssetRef enforces weight > 0, path/layer_id validity, and scale rules.
        self._assets[prim_path] = AssetRef(
            prim_path=prim_path,
            layer_id=self._resolve_layer_id(prim),
            weight=weight,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        # New assets are active by default and appended to the display order.
        self._enabled.add(prim_path)
        if is_new:
            self._order.append(prim_path)

    def set_asset_scale(
        self, prim_path: str, scale_min: object, scale_max: object
    ) -> None:
        """Set (or clear) a palette asset's per-asset scale range.

        Pass ``(None, None)`` to clear the override so the asset uses the brush's
        global scale range again. No-op if the asset is not in the palette.
        """
        ref = self._assets.get(prim_path)
        if ref is None:
            return
        self._assets[prim_path] = AssetRef(
            prim_path=ref.prim_path,
            layer_id=ref.layer_id,
            weight=ref.weight,
            scale_min=scale_min,
            scale_max=scale_max,
        )

    def remove_asset(self, prim_path: str) -> None:
        """Remove an asset from the palette. No-op if it is not present."""
        self._assets.pop(prim_path, None)
        self._enabled.discard(prim_path)
        if prim_path in self._order:
            self._order.remove(prim_path)

    def move_item(self, key: str, delta: int) -> bool:
        """Reorder any palette item (asset or separator) by ``delta`` positions.

        ``delta`` is a signed shift in the combined display order (negative =
        toward the front / "up", positive toward the back / "down"); the target
        index is clamped to the valid range. Returns ``True`` if the order
        actually changed.
        """
        if not delta or key not in self._order:
            return False
        idx = self._order.index(key)
        new_idx = max(0, min(len(self._order) - 1, idx + int(delta)))
        if new_idx == idx:
            return False
        self._order.pop(idx)
        self._order.insert(new_idx, key)
        return True

    def move_asset(self, prim_path: str, delta: int) -> bool:
        """Reorder an asset within the palette. Alias of :meth:`move_item`."""
        return self.move_item(prim_path, delta)

    def set_order(self, keys: List[str]) -> None:
        """Reorder the palette to match ``keys`` (a sequence of item keys).

        Keys not currently present are ignored; existing keys missing from
        ``keys`` are appended at the end preserving their current relative order.
        Used to restore a persisted ordering after assets + separators are
        re-added.
        """
        present = set(self._order)
        new_order: List[str] = []
        seen: set = set()
        for k in keys:
            if k in present and k not in seen:
                new_order.append(k)
                seen.add(k)
        for k in self._order:
            if k not in seen:
                new_order.append(k)
                seen.add(k)
        self._order = new_order

    # -- separators (named group dividers) -------------------------------

    def add_separator(self, name: str = "", sep_id: Optional[str] = None) -> str:
        """Add a named separator row and return its id.

        Separators are display-only group dividers (e.g. "Rocks", "Grass"); they
        never participate in painting. ``sep_id`` may be supplied to restore a
        persisted separator with its original id; otherwise a fresh id is
        generated. A new separator is appended to the display order.
        """
        if not sep_id:
            sep_id = SEPARATOR_KEY_PREFIX + uuid.uuid4().hex
        is_new = sep_id not in self._separators
        self._separators[sep_id] = str(name or "")
        if is_new and sep_id not in self._order:
            self._order.append(sep_id)
        return sep_id

    def rename_separator(self, sep_id: str, name: str) -> None:
        """Set a separator's label. No-op if the id is unknown."""
        if sep_id in self._separators:
            self._separators[sep_id] = str(name or "")

    def remove_separator(self, sep_id: str) -> None:
        """Remove a separator. No-op if the id is unknown."""
        self._separators.pop(sep_id, None)
        if sep_id in self._order:
            self._order.remove(sep_id)

    def list_separators(self) -> List[tuple]:
        """Return ``(sep_id, name)`` pairs in display order."""
        return [(k, self._separators[k]) for k in self._order if k in self._separators]

    def enable_asset(self, prim_path: str, on: bool = True) -> None:
        """Enable/disable an asset for painting (only enabled assets are picked)."""
        if prim_path not in self._assets:
            return
        if on:
            self._enabled.add(prim_path)
        else:
            self._enabled.discard(prim_path)

    def is_enabled(self, prim_path: str) -> bool:
        """Whether ``prim_path`` is currently active for painting."""
        return prim_path in self._enabled

    def has_enabled(self) -> bool:
        """Whether at least one asset is enabled (paintable)."""
        return bool(self._enabled)

    # -- queries ---------------------------------------------------------

    def list_assets(self) -> List[AssetRef]:
        """Return the assets in display order (a fresh list, separators excluded)."""
        return [self._assets[k] for k in self._order if k in self._assets]

    def list_items(self) -> List[PaletteItem]:
        """Return every palette row (assets + separators) in display order."""
        items: List[PaletteItem] = []
        for k in self._order:
            if k in self._assets:
                items.append(PaletteItem("asset", k, self._assets[k], None))
            elif k in self._separators:
                items.append(PaletteItem("separator", k, None, self._separators[k]))
        return items

    def is_empty(self) -> bool:
        """Return ``True`` when there is nothing to paint (no *enabled* assets).

        A stroke needs at least one enabled asset, so this reports emptiness in
        terms of the enabled set: a palette with entries that are all unchecked
        is treated as empty (the brush then surfaces the "add an asset" warning).
        """
        return not self._enabled

    def __len__(self) -> int:
        return len(self._assets)

    # -- selection -------------------------------------------------------

    def pick(self, rng: random.Random) -> Optional[AssetRef]:
        """Select one asset with probability proportional to its weight.

        Entries whose prim path no longer resolves to a referenceable prim are
        skipped (Requirement 2.3), so a stale entry cannot be returned. Returns
        ``None`` when there is no valid asset to pick (empty palette, or every
        entry currently invalid -- Property 8). Selection is read-only: the
        palette contents are never modified. Determinism follows from ``rng``:
        an identically seeded ``random.Random`` reproduces the pick sequence.
        """
        candidates: List[AssetRef] = []
        weights: List[float] = []
        for asset in self.list_assets():
            if asset.prim_path not in self._enabled:
                continue  # only enabled assets participate in a stroke
            if self._stage is not None and not _prim_is_referenceable(
                self._get_prim(asset.prim_path)
            ):
                continue
            candidates.append(asset)
            weights.append(asset.weight)

        if not candidates:
            return None

        total = sum(weights)
        threshold = rng.random() * total
        cumulative = 0.0
        for asset, weight in zip(candidates, weights):
            cumulative += weight
            if threshold < cumulative:
                return asset
        # Floating-point guard: return the last candidate if rounding made the
        # threshold land at or beyond the cumulative total.
        return candidates[-1]

    def allocate(self, count: int, rng: random.Random) -> List[AssetRef]:
        """Distribute ``count`` clump slots across enabled assets by weight.

        Unlike :meth:`pick` (independent weighted-random draws), this is a
        deterministic *proportional* split using the largest-remainder method:
        e.g. weights ``1`` and ``2`` over ``3`` slots yield exactly one of the
        first asset and two of the second. It generalises to any number of
        assets, any (float) weights, and any ``count`` -- with more slots than
        the exact quotas allow, the leftover slots go to the assets with the
        largest fractional remainders (ties broken by weight, then order, so the
        result is stable). The returned list is shuffled with ``rng`` so the
        assets are spatially mixed across the stamp's clumps; an identically
        seeded ``rng`` reproduces the layout (preview == commit).

        Entries whose path no longer resolves are skipped (as in :meth:`pick`).
        Returns an empty list when ``count <= 0`` or there is no valid enabled
        asset.
        """
        if count <= 0:
            return []
        candidates: List[AssetRef] = []
        weights: List[float] = []
        for asset in self.list_assets():
            if asset.prim_path not in self._enabled:
                continue
            if self._stage is not None and not _prim_is_referenceable(
                self._get_prim(asset.prim_path)
            ):
                continue
            candidates.append(asset)
            weights.append(max(0.0, float(asset.weight)))

        if not candidates:
            return []

        total = sum(weights)
        if total <= 0.0:
            # Degenerate (all weights zero) -> fall back to an equal split.
            weights = [1.0] * len(candidates)
            total = float(len(candidates))

        exact = [count * w / total for w in weights]
        base = [int(math.floor(e)) for e in exact]
        remainder = count - sum(base)
        if remainder > 0:
            # Largest fractional remainder wins the leftover slots; ties broken
            # by weight (desc) then original order (asc) for stable output.
            order = sorted(
                range(len(candidates)),
                key=lambda i: (-(exact[i] - base[i]), -weights[i], i),
            )
            for k in range(remainder):
                base[order[k % len(order)]] += 1

        slots: List[AssetRef] = []
        for asset, n in zip(candidates, base):
            slots.extend([asset] * n)
        # Spatially mix the assets across the stamp's clumps (deterministic).
        rng.shuffle(slots)
        return slots

    # -- internals -------------------------------------------------------

    def _get_prim(self, prim_path: str) -> object:
        """Return the prim at ``prim_path`` on the stage, or ``None``."""
        if self._stage is None:
            return None
        get_prim = getattr(self._stage, "GetPrimAtPath", None)
        if not callable(get_prim):
            return None
        return get_prim(prim_path)

    def _resolve_layer_id(self, prim: object) -> str:
        """Best-effort identifier of the layer providing ``prim``.

        Prefers the strongest spec's layer from the prim stack; falls back to
        the stage root layer, then to an empty string. ``AssetRef`` accepts any
        string (including empty) for ``layer_id``.
        """
        get_stack = getattr(prim, "GetPrimStack", None)
        if callable(get_stack):
            try:
                stack = get_stack()
            except Exception:  # pragma: no cover - defensive against fakes
                stack = None
            if stack:
                layer = getattr(stack[0], "layer", None)
                identifier = getattr(layer, "identifier", None)
                if identifier:
                    return str(identifier)

        if self._stage is not None:
            get_root = getattr(self._stage, "GetRootLayer", None)
            if callable(get_root):
                try:
                    root = get_root()
                except Exception:  # pragma: no cover - defensive against fakes
                    root = None
                identifier = getattr(root, "identifier", None)
                if identifier:
                    return str(identifier)
        return ""
