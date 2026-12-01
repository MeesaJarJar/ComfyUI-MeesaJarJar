# Multi-part splat decomposition (research prototype)

Status: working nodes (v2) + multi-view and recreation prototypes (v3/v4), 2026-11-30.  
Nodes: `JarJar: SAM Auto Masks` → `JarJar: Splat Part Split`  
Code: `nodes/splat_part_nodes.py`, prototypes in `tests/`  
Outputs: `D:\ComfyUIPortable\ComfyUI\output\splat_parts\`

## Idea

Treat one Gaussian splat as a **sum of parts**: a chest is not one object, it is
boards + iron straps + brass corners + rivets + rim + latch + hinges. If every
part is its own Gaussian layer, each part can be rendered, inspected, edited,
regenerated, or replaced independently, then recomposed and compared.

## v3: Multi-view SAM, 100% coverage (working, 2026-11-30)

The front-view split only labels what one camera sees: 11 parts covering 28.8%
of the gaussians, with the other 71.2% in the base layer. Orbit renders show a
coherent back, sides, lid exterior, interior and underside (TripoSplat
synthesizes them from the single input image), so the base is mostly **unseen
surface**, not hidden geometry.

**The kept result is the seed-and-fill split below (11 pieces, 100% covered).**
The 67-part multi-view atlas that follows is the exploration that led there; it
covers everything but shatters pieces, so it is not the recommended output.

Approach:

```text
10 views: az 0/60/120/180/240/300 at elev 10,
          az 120/300 at elev 55 (top), az 0/180 at elev -35 (underside)
  -> SAM automatic masks per view (32 points/side, <= 16 masks after NMS)
  -> lift each mask to 3D on that view's front depth surface
  -> fuse proposals with 3D IoU >= 0.2 (size-capped union-find)
  -> phase 1: smallest-cluster-first partition, min 800 gaussians
  -> phase 2: whole-object masks, remainder only, split into 3D connected patches
  -> phase 3: anything never seen inherits its nearest labeled gaussian
  -> boundary cleanup: 3D label mode filter (k=12, 2 passes, self-weight 3)
```

![Ten coverage views](splat_parts_multiview_views.png)

![Multi-view part atlas, parts 0-31 (67 parts total)](splat_parts_multiview_atlas_a.png)

![Multi-view part atlas, parts 32-66](splat_parts_multiview_atlas_b.png)

![Color map, front](splat_parts_multiview_color.png)

![Color map, back](splat_parts_multiview_color_back.png)

![Color map from the top views](splat_parts_multiview_color_top.png)

### Coverage

| Measurement | Front-only (v2) | 6-view masks | 10-view + completion |
|---|---:|---:|---:|
| Views x masks | 1 x 12 | 6 x 16 | **10 x 16** |
| Proposals / clusters | 12 | 91 / 53 | **151 / 64** |
| Parts | 11 | 53 | **67** |
| Labeled gaussians | 28.8% | 81.9% | **100%** |
| Base layer | 71.2% | 18.1% | **0%** |
| Evidence | 100% masks | 100% masks | **92.8% masks + 2.4% patches + 4.8% nearest** |
| Recomposite PSNR | 84.97 dB | 95.82 dB | 120.00 dB |
| Runtime | 1.4 s | 27 s cold | 184 s cold, 10 s warm |

The last 7.2% is closed in two steps:

1. **Whole-object remainders (2.4%).** SAM's largest mask in each view covers
   the whole silhouette; after subtracting every real part, what remains is
   *visible surface no part claimed*. Split it into 3D connected patches and
   keep patches >= 800 gaussians. Four such patches appear as `silo` parts.
2. **Nearest-label inheritance (4.8%).** Whatever no view saw - inner faces,
   deep occluded pockets - takes the label of its nearest labeled gaussian.
   This is a completion heuristic, not evidence.

"100% labeled" is not "100% seen": 95.2% is backed by a rendered view, 4.8% is
inherited. `report.json` records the split as `provenance_fraction`.

### The split we kept: 11 good pieces, 100% covered

The 67-part atlas above reaches 100% but **fragments physical pieces** - straps
split into strips, plates into slivers. The front-view pass produced clean,
whole pieces, so the kept split starts from those 11 pieces and fills the rest
without inventing new parts:

```text
front masks -> the 11 visible parts (same masks/order as the v2 node)
hidden gaussians -> the part whose silhouette pixel they project into
outside every mask -> nearest part
```

| | Value |
|---|---:|
| Parts | **11** |
| Visible mask evidence | 29.3% |
| Hidden, assigned by mask silhouette | 53.3% |
| Outside all masks, nearest part | 17.3% |
| Total labeled | **100%** |
| Runtime | 3.4 s (masks cached) |

"Hidden" means the gaussian is behind a part's silhouette from the front
camera; it joins that part, so a board's back face and the volume behind it
stay with the board. The atlas thumbnails render only a part's front-visible
gaussians, so each thumbnail looks like the original clean piece even though
the stored PLY is the full column.

![Kept split: 11 parts](splat_parts_seeded_atlas.png)

![Kept split, front](splat_parts_seeded_color.png)

![Kept split, back](splat_parts_seeded_color_back.png)

![Kept split, top](splat_parts_seeded_color_top.png)

The limit is honest: a single-view asset has no evidence for hidden geometry.
The silhouette-column rule is a heuristic - the lid rim owns 129k gaussians
because everything behind its ring joins it. Splitting hidden geometry
properly needs multi-view input or 3D-native segmentation, not more SAM masks.

### What added the most coverage

| Change | Direct (mask) | Framework |
|---|---:|---|
| 6 views, 10 masks, no completion | 64.8% | v3 first pass |
| 6 views, 16 masks | 81.9% | more masks beat filling |
| 10 views (add top + underside) | **92.8%** | lid exterior and underside claimed |

The two top views (elev 55) own the lid's outer face; the two underside views
(elev -35) claim the chest bottom. Those were the bulk of the old inheritance
share, which fell from 8.9% to 4.8%.

### Boundary cleanup

Multi-view lifts put slightly different gaussians on each side of a boundary,
so raw labels speckle. A **3D mode filter** over the kNN graph (k=12, two
passes, the gaussian's own label counted 3x) changes ~59k labels (22%) and
turns the speckle into clean borders without eroding straps or rivets. One
pass at k=8 was not enough; three passes looked the same as two.

### What was tried for the last gap

- **2D Voronoi expansion of the masks** inside the silhouette (grow 48 px,
  nearest-mask fill). It raised direct coverage, but overlapping masks from
  different views fought over the same gaussians, and every 2D boundary became
  per-gaussian speckle. Dropped in favour of the 3D nearest pass.
- **Whole-object masks as parts without splitting.** One view's remainder was
  26.6k gaussians (a catch-all shell). Splitting it into connected patches cut
  the largest visible-surface part to a coherent region and removed the junk.
- **No whole-object caps.** Allowing the whole-object mask to merge like any
  other proposal creates a transitive 145k "whole chest" blob. Capping
  proposals and merged clusters at 30% of the gaussians prevents it.
- **Loose fusion (3D IoU 0.12).** One cluster swallowed the whole lid, losing
  rim vs wood. 0.2 keeps the pieces separate.

### Merge threshold is the tuning knob

Measured with 10 masks/view, 6 views and no completion:

| 3D IoU | Clusters | Parts | Base | Note |
|---:|---:|---:|---:|---|
| 0.45 | 51 | 50 | 2.2% | over-segmented; 9 merges |
| 0.20 | 32 | 32 | 35.2% | sane pieces; 23 merges |
| 0.20, no caps | 29 | 29 | 2.2% | one 145k "whole chest" catch-all |

Adjacent views of the same part only overlap ~0.3 in 3D (median max partner
IoU; p90 0.63), because a lift keeps a different subset at grazing angles. A
strict threshold duplicates parts; a loose one chains them into blobs.

### Findings

- **Multi-view turns the base into parts.** Back panels, back straps, hinge
  plates, lid exterior, interior and underside all become their own pieces.
- **These are surface patches, not solids.** The lid rim's front and back faces
  are separate parts; a lift only sees one surface per view. A physical part
  needs a thickness merge or a 3D-native grouping.
- **Top and bottom views are the cheapest coverage win.** Six azimuths at one
  elevation leave the lid's outer face and the chest bottom unseen; two views
  at elev +55 and two at -35 claim them.
- **More masks beat clever filling.** Every extra real mask shrinks the
  completion heuristic; SAM had 20-40 candidates per view, so the cap was the
  limit.
- **Fusion is cheap.** The 10-view split is ~10 s once masks exist; SAM is the
  only slow stage (~4 s/view at 32 points/side).

Script: `tests/proto_splat_parts_multiview.py` (env: `REUSE_MASKS=1`,
`VIEWS="az:elev,..."`, `MERGE_IOU`, `MIN_PART_PTS`, `GROW_PX`, `MAX_PER_VIEW`,
`POINTS_PER_SIDE`, `SMOOTH`, `SMOOTH_K`, `SMOOTH_ITERS`, `RUN`, `CHEST`).
Outputs: `output/splat_parts/multiview/` (`atlas.png`, `color_*.png`,
`views.png`, `part_XX.ply`, `report.json`, `masks/*.npy`).

The shipped v2 node is still single-view and keeps its base layer; this
pipeline stays a prototype until a node wraps SAM plus the ten renders.

## v5: Multi-view part node (new, 2026-11-30)

The single-view node cannot see the sides and back. `JarJar: Splat Part Split
(Multi-View)` turns the prototype into a node: it renders N orbit views, runs
SAM in each, lifts the masks, fuses them across views, and layers the result.

```text
8 orbit views (az 0..315, elev 12, fov 45, d = 1.15 * bbox diag)
  -> SAM auto masks per view (24 points/side, <= 8-12 masks)
  -> lift each mask on that view's front depth surface
  -> fuse proposals: 3D IoU >= merge_iou OR containment >= contain_ratio
     (merged clusters capped at 30% of the gaussians)
  -> split each cluster into 3D-connected pieces (kNN graph, >= min_part_pts)
  -> smallest-first layering, then nearest-part completion
```

![Multi-view views](splat_parts_mv_views.png)

![Multi-view atlas (22 parts)](splat_parts_mv_atlas.png)

![Multi-view color map](splat_parts_mv_color.png)

### Presets

| Preset | masks/view | merge_iou | contain | min_part_pts | Parts | Result |
|---|---:|---:|---:|---:|---:|---|
| Many pieces | 12 | 0.15 | 0.7 | 800 | 56 | covers everything, many duplicate surface patches |
| **Balanced** | **8** | **0.30** | **0.50** | **2000** | **22** | coherent front/side pieces, few duplicates |

Both at 8 views, 768², 24 points/side. Runtime ~28-34 s including SAM. The
`views` sheet output shows the eight renders with their az/elev labels.

Camera controls: `elevation` tilts the ring, `azimuth_offset` rotates the whole
ring (default 0), `roll` rolls every camera, and `fov` / `distance_scale`
frame it. `dome` appends two top (+55) and two underside (-35) views.

**`max_parts` is the hard cap on the final output.** 0 = unlimited; otherwise the
node keeps the N largest 3D-connected pieces after fusion and again after the
material split, folding the rest into the nearest kept part (still 100% coverage
when `complete` is on). `max_masks_per_view` is per view, and a fused cluster can
split into several connected pieces, so 4 views x 6 masks can still yield ~26
pieces; `max_parts` is the only setting that guarantees the total.

**Mixing materials in one part.** SAM masks often cover a whole face, so a part
can contain wood, iron and brass. Three controls help:

- `contain_ratio` 0 disables containment merging, which otherwise joins a
  small nested mask to the big mask around it.
- `color_tol` (default 0.25) refuses to fuse proposals whose mean RGB differs
  by more than that distance.
- `material_split` + `material_k` splits each part into colour-coherent
  3D-connected pieces (k-means on the gaussian colours, then kNN components).
  On the chest this turns 16 fused parts into 31 colour pieces, separating
  wood panels from iron bands and brass plates.

The shipped workflow uses `max_parts=16`, `color_tol=0.25`,
`material_split=true`, `material_k=3`.

Outputs: `atlas`, `color_map`, `composite`, `views`, `parts_json`, `count`;
PLYs go to `output/3d/splat_mv_<timestamp>/`, one per part.

### Limits

- **Still surface patches.** The lid rim's front and back faces are separate
  parts; merging them needs a solid/thickness pass.
- **Duplicates across views.** Lowering `merge_iou` / raising `min_part_pts`
  removes most, at the cost of folding small hardware into neighbours.
- **Runtime scales with views × masks.** Eight views at 24 points/side is the
  practical default on a 12 GB card.

Workflow: `workflows/08_splat_parts_multiview.json`, installed as
`JarJar Splat Parts Multi-View`. Builder/validator:
`tests/build_splat_mv_workflow.py`.

## v4: Per-part recreation (Flux 2 + TripoSplat, working, 2026-11-30)

The point of splitting is to be able to **replace one part** and keep the rest
of the object bit-identical. The flow uses only shipped nodes:

```text
chest + SAM mask for one part
  -> SelectView (the view the mask was painted on)
  -> SelectRegion (protrusion peels the metal off the wood)
  -> CutRegion (hole frame: centre/normal/radius in splat space)
  -> plate: render the region alone at the same camera, crop to its mask bbox,
     upscale to 1024 on white
  -> Flux 2 Klein 4B img2img (denoise 0.65, 8 steps, cfg 4.5)
  -> BiRefNet matte -> TripoSplatPreprocessImage -> TripoSplat (64,800 gaussians)
  -> Splat Fit Part (silhouette search, cut remainder, camera + mask)
  -> SaveSplat + renders of the merged result
```

### Result: flat rim band (part_23)

Part IDs below are the phase-1 mask parts of the `multiview_v4` run (the
32-piece pre-completion build). Completion only appends parts, so `part_20`
and `part_23` keep their identity.

| Measurement | Value |
|---|---:|
| Multi-view part / selected region | 6,316 / 2,464 gaussians |
| Cut removed / collar | 1,076 / 3,482 |
| Flux 2 img2img | 8 steps, 1024², 10.1 s |
| TripoSplat | 20 steps, 64,800 gaussians, 32.7 s |
| Fit Part | 0.42 s, **IoU 0.501** (bbox baseline 0.434) |
| Fit area ratio / scale | 0.973 / 0.528 |
| Merged splat | 323,436 gaussians |
| End-to-end | **101.6 s** |

The generated band is a clean engraved brass/iron strip; the fit seats it on the
top rim, follows the silhouette, and the old band is gone. It reads as a
decorative replacement rather than a texture swap.

![Flux 2 recreation of the rim band](splat_parts_recreate_flux.png)

![Before and after (front view)](splat_parts_recreate_before_after.png)

![Fitted band, camera of the source mask](splat_parts_recreate_result.png)

### Result: corner bracket (part_20) - known limit

Flux produced a convincing ornate corner bracket, but `Splat Fit Part` scored
**IoU 0.000** and left it floating beside the chest.

The hole frame is a PCA of the cut region. A corner bracket wraps two faces, so
its mean normal points diagonally out of the corner - measured
`(0.15, -0.63, -0.76)` versus `(-0.01, -0.15, -0.99)` for the flat band - and its
centre sits inside the L-shape rather than on a face. `Fit Part` seats the
part's rear on the rim plane along that averaged normal, which pushes it
outward. The silhouette search only shifts ±12.5% of the hole size, far too
little to recover.

![Flux 2 corner bracket](splat_parts_recreate_corner_flux.png)

![Corner bracket floating: averaged hole normal](splat_parts_recreate_corner.png)

Fixes, in order of effort: cut one flat face at a time and fit per face; fit
with `camera_info=None` so the bbox fallback drives the search; or compute the
hole normal from the dominant normal cluster instead of the mean (a node
change). `match_stats=False` and a silhouette mask are otherwise fine.

### Pitfalls found while testing

- **Never auto-frame a tiny part.** `SelectView` on a 2.5k-gaussian part with
  `distance_scale=1.35` makes single gaussians cover huge screen areas; one
  1024² render took **205 s**. Render the part at the object camera, then crop
  and upscale. Same render then takes 0.1 s.
- **Restart ComfyUI between long generation runs.** On a 12 GB card with 32 GB
  RAM, a second Flux + TripoSplat run reused staged models and `VAEEncode`
  alone took **1056 s** (vs 1.1 s cold); `RemoveBackground` took 393 s. A fresh
  server brings the whole flow back to ~100 s.
- **The generated part is a relief.** TripoSplat turns a single image into a
  shallow 3D plate, so a replacement band has thickness only near its
  silhouette. `match_stats` cannot hide that; a second view or a geometry-aware
  part generator is the next step.
- **Keep the source camera.** Fit uses `camera_info` + `mask` both for the
  silhouette score and for the rim-depth measurement; changing width/height
  after painting the mask breaks the correspondence.

Scripts: `tests/splat_part_recreate_select.py` (extract + plate) and
`tests/splat_part_recreate.py` (full recreate graph).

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
| `JarJar: Splat Part Split` | splat, `camera_info`, `masks`, `width`, `height`, `depth_tol`, `min_mask_px`, `min_part_pts`, `completion`, `background` | `atlas`, `color_map`, `composite`, `parts_json`, `count` |

`completion` (default `mask+nearest`) labels the rest of the splat instead of
leaving a gray base:

- **visible** - gaussians on the front surface under each mask (the v2 split);
- **hidden** - gaussians behind a part's silhouette take that part, so a board's
  back face and the volume behind it stay with the board;
- **nearest** - anything outside every mask takes the nearest part.

On the chest this gives **11 parts, 0 base, 100% labeled**: 29.3% visible,
53.3% hidden silhouette, 17.3% nearest, PSNR 120 dB. `completion=off` restores
the old base-layer behaviour and `nearest` skips the silhouette step. The atlas
thumbnail renders only a part's front-visible gaussians, so a completed part
looks like the original clean piece while its PLY keeps the full column.

`Splat Part Split` writes `output/3d/splat_parts_<timestamp>/part_XX.ply`, one
standard binary 3DGS file per part with every attribute preserved
(`f_dc`, and `f_rest` when K > 1), so a part can be loaded or regenerated on its
own. Parts under `min_part_pts` are folded back into the base layer instead of
becoming junk pieces; the first run produced a 549-Gaussian sliver of edge
lines, which is now swallowed by the base. The SAM checkpoint is cached on CPU
and only moved to the GPU for the mask pass, so it does not hold ~2.9 GB of VRAM
for the rest of the graph.

Node run on the chest (768×768, 32 points/side, `max_masks` 12, `min_part_pts`
800, `completion=mask+nearest`): **11 parts, base 0, PSNR 95.82 dB**, 2.4 s for
the split including all five renders. The color map covers the whole object -
no gray base - while the atlas keeps the original 11 clean pieces. Every written
part PLY round-trips through `JarJarSplatLoadPLY`; the PLY holds the full part
column, the thumbnail holds only the mask's visible face.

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

Both follow-ups shipped as prototypes above: v3 covers the back/sides, v4 puts
a generated part back. The remaining work is a multi-view split node and a
physical-part (thickness) merge.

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
