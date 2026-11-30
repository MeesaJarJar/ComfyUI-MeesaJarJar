# Multi-part splat decomposition (research prototype)

Status: working nodes, 2026-11-30.  
Nodes: `JarJar: SAM Auto Masks` → `JarJar: Splat Part Split`  
Code: `nodes/splat_part_nodes.py`, prototypes in `tests/`  
Outputs: `D:\ComfyUIPortable\ComfyUI\output\splat_parts\`

## Idea

Treat one Gaussian splat as a **sum of parts**: a chest is not one object, it is
boards + iron straps + brass corners + rivets + rim + latch + hinges. If every
part is its own Gaussian layer, each part can be rendered, inspected, edited,
regenerated, or replaced independently, then recomposed and compared.

## v2: SAM automatic masks (working, 2026-11-30)

The VLM boxes were the weak link. `MeesaMultisMaker` already had the fix: a
ComfyUI SAM pack. Installed into the portable server:

- `custom_nodes/comfyui_segment_anything` (`storyicon/comfyui_segment_anything`)
- `models/sams/sam_vit_b_01ec64.pth`
- `models/grounding-dino/` (SwinT OGC weights + config)
- Python deps: `segment_anything`, `timm`, `addict`, `yapf`

Pipeline:

```text
reference view
  -> SamAutomaticMaskGenerator (30 masks, 20 kept, NMS)
  -> pick 10 diverse pieces (lid rim, lid wood, interior, front panel,
     front strap, side strap, 2 brass corners, brass plate, latch)
  -> project every gaussian; keep all under the mask on the front depth surface
  -> smallest-mask-first partition (nested masks resolve correctly)
  -> render each part alone + color map + recomposite
```

![SAM part atlas](splat_parts_sam_atlas.png)

![SAM color-coded decomposition](splat_parts_sam_color.png)

![SAM recomposite](splat_parts_sam_composite.png)

| Part | Gaussians (assigned) |
|---|---:|
| Lid iron rim | 19,914 |
| Lid wood panel | 17,052 |
| Interior back panel | 9,955 |
| Front wood panel | 4,255 |
| Front iron strap | 6,796 |
| Side iron strap | 2,285 |
| Brass corner left / right | 1,682 / 2,099 |
| Brass diamond plate | 1,869 |
| Latch brass plate | 1,930 |
| other / back | 194,339 |
| **Recomposite PSNR** | **84.97 dB** |

### Nodes

Two nodes wrap the v2 pipeline, both under the `JarJar/3D` category:

| Node | In | Out |
|---|---|---|
| `JarJar: SAM Auto Masks` | image, `model_name`, `points_per_side`, `pred_iou_thresh`, `stability_thresh`, `min_area_px`, `max_masks`, `nms_iou` | `masks` (MASK batch), `count`, `boxes_json`, `preview` |
| `JarJar: Splat Part Split` | splat, `camera_info`, `masks`, `width`, `height`, `depth_tol`, `min_mask_px`, `min_part_pts`, `background` | `atlas`, `color_map`, `composite`, `parts_json`, `count` |

`Splat Part Split` writes `output/3d/splat_parts_<timestamp>/part_XX.ply`, one
standard binary 3DGS file per part with every attribute preserved
(`f_dc`, and `f_rest` when K > 1), so a part can be loaded or regenerated on its
own. Parts under `min_part_pts` are folded back into the base layer instead of
becoming junk pieces; the first run produced a 549-Gaussian sliver of edge
lines, which is now swallowed by the base. The SAM checkpoint is cached on CPU
and only moved to the GPU for the mask pass, so it does not hold ~2.9 GB of VRAM
for the rest of the graph.

Node run on the chest (768×768, 32 points/side, `max_masks` 12, `min_part_pts`
800): **11 parts, base 186,721, recomposite PSNR 84.97 dB**, 1.4 s for the split.
The color map covers the visible front cleanly; the gray base is the unseen
back/sides/hidden shell. Every written part PLY round-trips through
`JarJarSplatLoadPLY` with the same look as its atlas thumbnail.

![Node part atlas](splat_parts_node_atlas.png)

![Node color-coded decomposition](splat_parts_node_color.png)

![Node recomposite](splat_parts_node_composite.png)

### Findings

- **GroundingDINO text prompt was not enough.** “brass corner bracket” returned
  the whole chest. Open-vocabulary detection is too coarse for this stylized
  prop; SAM automatic masks are the right proposal engine.
- **Box prompts clip.** A VLM box on the brass corner cut the bracket in half;
  SAM returned a thin strip.
- **Point prompts hit the wrong material.** The VLM’s “brass corner” box was on
  the iron strap; a point there segmented the strap.
- **SAM automatic masks are clean.** 30 masks, 20 kept, predicted IoU
  0.88–0.99; panels, straps, rivets, brass corners, and the latch all separate.
- **The lift is the C# `FromMask` idea.** Project all Gaussians, keep those under
  the mask whose depth is on the front surface. This fills the whole panel
  instead of only the seed centers.
- **Smallest-mask-first is the right partition.** The lid rim mask contains the
  lid wood; assigning the wood first leaves the rim only the ring.
- **74% of Gaussians are still “other/back.”** A single view only labels the
  visible front; the back, sides, and hidden shell remain. Full coverage needs
  multi-view masks or a 3D-native part model.
- **Licensing:** SAM and GroundingDINO are Apache-2.0; PartField (the other
  splitter) is NVIDIA non-commercial. Keep that in mind before shipping.

### Next

1. Per-part regeneration: render one part, Flux 2 + TripoSplat a new one from
   its VLM prompt, fit it back with `Splat Fit Part`, compare per-part and
   whole-object renders.
2. Widen the mask set to cover the visible surface fully (front planks, bands,
   hinges, all four corners).
3. Multi-view SAM masks fused into a 3D part hull; that is what fills the
   remaining base layer.

## v1: VLM boxes + material masks (coarse)

The first pass used Qwen 3.5 part boxes and material masks. It proved the
lossless-layer idea but the boxes were too coarse. Kept here as the baseline.


### v1 pipeline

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
