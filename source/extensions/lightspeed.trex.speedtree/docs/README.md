# RTX Remix SpeedTree Replace

Select a captured mesh in the StageCraft viewport and replace it with a SpeedTree
asset, auto-fitted to the original's size and position. Handles the SpeedTree
material specifics automatically: double-sided foliage cards, opacity/alpha state
for leaf cutouts, tangent-space normal encoding, and up-axis.

## Usage

1. Open your mod in StageCraft (a replacement/mod layer must be active).
2. Open **Tools → SpeedTree Replace** (or the left sidebar item).
3. Select the captured mesh you want to replace in the viewport, then **Refresh**.
4. **Browse** to a SpeedTree asset:
   - an **ingested `.usd`** (produced by `prepare_speedtree.py` or the loader) — used directly, and
   - a raw **`.stgmat` / `.obj` / `.fbx`** — ingested in-app *when the ingest
     backend is available* (the full RTX Remix app, which loads IngestCraft).
5. Optionally set **Fit** mode, **Scale x** multiplier (×25/×50/×100 quick nudges),
   **Drop to base**, and **Up-axis fix (+90 X)** if the tree lies on its side.
6. **Replace Selected**. Adjust Scale x and Replace again to re-fit.

## Blender is not needed

The ingest step strips imported lights/cameras automatically (what you used
Blender's "purge unused data" for) and applies the SpeedTree material corrections.
For a fully-textured asset without Blender, run the offline ingest once (with the
toolkit closed):

```
python patches/speedtree/prepare_speedtree.py "<...>/Broadleaf_Forest.obj"
```

then Browse to the resulting `.usd` in the tool. In-app ingest-from-raw is a
convenience that works where the ingest backend is loaded.

## Notes

- SpeedTree normal convention is defaulted to tangent-space DirectX (`encoding=2`,
  matching known-good toolkit assets). If normals look inverted in-engine, this is
  the value to revisit.
- The replacement is authored under the captured `mesh_<hash>`, so it appears at
  every instance of that mesh, correctly positioned, automatically.
