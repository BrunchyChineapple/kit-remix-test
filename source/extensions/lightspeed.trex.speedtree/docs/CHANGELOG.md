# Changelog

## [0.1.0]
### Added
- Initial SpeedTree Replace extension: select a captured mesh, pick a SpeedTree
  asset, and author it as a replacement auto-fitted to the original.
- `.stgmat`-driven material correctness: double-sided foliage (TwoSided flag),
  opacity + foliage alpha state from the color-alpha cutout, tangent-space normal
  encoding (2), up-axis handling.
- Object-space bounding-box auto-fit (diagonal / height / footprint), manual
  scale multiplier with ×25/×50/×100 nudges, drop-to-base, and up-axis (+90 X) fix.
- Best-effort in-app ingest (in-process `ManagerCore`) with graceful fallback to a
  pre-ingested USD; lights/cameras stripped on ingest (no Blender needed).
