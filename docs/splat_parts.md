# Multi-part splat decomposition (research prototype)

Status: prototype, 2026-11-30. Not a node yet.  
Code: `tests/proto_splat_parts.py`  
Outputs: `D:\ComfyUIPortable\ComfyUI\output\splat_parts\`

## Idea

Treat one Gaussian splat as a **sum of parts**: a chest is not one object, it is
boards + iron straps + brass corners + rivets + rim + latch + hinges. If every
part is its own Gaussian layer, each part can be rendered, inspected, edited,
regenerated, or replaced independently, then recomposed and compared.

## Pipeline tested

1. Reference view of the chest: `output/splat_region_proto/front_000.png`.
2. **Qwen 3.5 4B** (Ollama, vision) proposes up to 10 parts with name, material,
   layer, a one-line regeneration prompt, and a 2D bbox.
3. Boxes are converted to 768-space (the VLM returns **1024-space** coordinates,
   scale ×0.75), then to material masks (wood / iron / brass).
4. Each mask is lifted into 3D with `Splat Select Region`: depth-tested seeds,
   3D growth, optional **protrusion** to peel proud hardware off the wood.
5. A priority partition assigns every Gaussian once: hardware > iron > wood,
   then the remaining “other/back” layer.
6. Render each part alone, a color-coded whole object, and the recomposite.

![Part atlas](splat_parts_atlas.png)

![Color-coded decomposition](splat_parts_color.png)

![Recomposite](splat_parts_composite.png)

## Measured

| Part | Gaussians |
|---|---:|
| Wood Boards (front) | 9,987 |
| Iron Straps (lid) | 8,782 |
| Brass Corner Bracket ×3 | 277 / 210 / 203 |
| Rivets | 55 |
| Latch / Lock | 380 |
| Handle | 203 |
| Wood Boards (Inside) | 1,236 |
| Lid Wood | 7,687 |
| other / back | 237,793 |
| **Recomposite PSNR vs full render** | **120 dB** |

The split is a true partition, so the recomposite is lossless — it is the same
Gaussian set in a different order. That is the useful invariant: part edits can
be composed back without changing anything untouched.

## What worked

- **VLM part discovery is real.** Qwen 3.5 named the lid, front boards, interior
  boards, three brass corners, latch, handle, rivets, and lid wood, with usable
  boxes. It also wrote a per-part regeneration prompt.
- **Coordinate-space detection:** boxes came back in 1024-space; ×0.75 aligns
  them to the 768 render almost exactly.
- **Priority layering** keeps hardware from being swallowed by the large wood
  boxes. Hardware gets its full selection first; wood fills only what is left.
- **Lossless recomposition** at 120 dB, by construction.
- PartField produced a 10-cluster split in **8.2 s** at 40k points, but the
  clusters were spatially scattered (see below), so the final split uses the
  VLM boxes + material/protrusion selection.

## What did not work

- **Boxes are not masks.** “Iron Straps” covers the whole lid, so the part still
  contains lid wood; “Wood Boards” contains the latch and brass corners.
- **Material masks overlap.** Brass is warm enough to pass a naive wood test;
  the masks need explicit mutual exclusion and/or a segmentation model.
- **Hardware is fused into the wood** in this single-view TripoSplat asset.
  Protrusion peels the proud bracket/latch, but the parts are still fragmentary
  (a brass corner is 200–600 Gaussians, a rivet is 55).
- **PartField without normals is noisy.** Its splat path feeds zero normals
  (`feat_b = zeros`); KMeans features scatter across the object. The mesh path
  with true normals, or PCA normals, is the fix.
- **91% of Gaussians are “other/back.”** A single view only names the visible
  front; the back, sides, and hidden geometry are unlabeled. Multi-view part
  proposals or a 3D-native segmentation are required for full coverage.

## Next

1. **Real part masks**: install SAM/GroundingDINO weights (models are absent) or
   use a 2D segmentation model; VLM boxes become prompts, not the mask.
2. **Fix PartField**: compute PCA normals or run the mesh path, and add an xyz
   spatial term to the clustering so parts stay connected.
3. **Multi-view fusion**: propose parts on 6–8 rendered views, fuse masks into a
   3D visual hull, then split.
4. **Per-part regeneration**: render one part, generate a new one with
   Flux 2 + TripoSplat, fit it back with `Splat Fit Part`, and compare the
   per-part and whole-object renders.
5. **Package as nodes**: `Part Propose (VLM)`, `Part Split`, `Part Render`,
   `Part Compose`, `Part Compare`.

Run:

```powershell
D:\ComfyUIPortable\python_embeded\python.exe tests\proto_splat_parts.py
```
