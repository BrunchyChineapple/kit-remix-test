"""RTX Remix Toolkit "SpeedTree Replace" extension.

Select a captured mesh in the StageCraft viewport and replace it with a SpeedTree
asset, auto-fitted to the original's size and position. The SpeedTree-specific
material correctness (double-sided foliage cards, opacity/alpha state, normal
encoding, up-axis) is handled by :mod:`speedtree_core`; the reference authoring
reuses the toolkit's Asset Replacements core.

Submodules:
    speedtree_core -- .stgmat parsing + material/double-sided/encoding authoring
                      (vendored, self-contained; shared with the offline loader).
    autofit        -- object-space bbox match: scale/translate/up-axis to fit the
                      replacement to the captured mesh.
    replacer       -- selection -> mesh_<hash>, add_new_reference, autofit authoring
                      (toolkit cores; Kit-light, unit-testable pieces isolated).
    ingest         -- best-effort in-process SpeedTree -> ingested USD (lazy backend).
    panel          -- omni.ui window.
    extension      -- omni.ext.IExt entry point wiring it together.

The entry-point class is imported here so Kit discovers it (mirrors the scatter
extension: Kit searches the package module for an ``omni.ext.IExt`` subclass).
"""

from .extension import SpeedTreeReplaceExtension

__all__: list[str] = ["SpeedTreeReplaceExtension"]
