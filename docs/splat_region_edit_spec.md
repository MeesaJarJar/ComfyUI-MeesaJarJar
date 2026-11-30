# Splat region editing — implementation spec

Status: draft v1 (P0 contract)
Owner: MeesaJarJar
Repo: `D:\repos\ComfyUI-MeesaJarJar`
Target runtime: `D:\ComfyUIPortable\python_embeded\python.exe` (Python 3.13, torch 2.13, RTX 4070 12 GB)

## 1. Goal

Add non-destructive, region-scoped editing to gaussian splats:

1. select a connected region in 3D from a painted 2D view,
2. cut it out cleanly, keeping a boundary collar,
3. retexture just that region (and optionally increase texture density),
4. plan region-centric views for generation,
5. replace the region with a prompt-generated part and fit it back,
6. bake whole-model retextures from arbitrary coverage cameras,
7. evaluate edits with renders and metrics.

All new nodes live under `JarJar/3D` in new files. Do not modify core ComfyUI.

## 2. Hard constraints

- `SPLAT` is `comfy_api.latest._util.geometry_types.SPLAT`:
  `positions (B,N,3)`, `scales (B,N,3) linear`, `rotations (B,N,4) wxyz`,
  `opacities (B,N,1) [0,1]`, `sh (B,N,K,3)`, `counts (B,)` or `None`.
- Support `B == 1` for all edit nodes. Raise a clear error for `B > 1`.
- Preserve SH bands above 0 unless a node explicitly says otherwise.
- PLY save/load stays in core nodes; our nodes never write PLY directly.
- The audit/renderer camera frame is: `_render_gaussian` maps `(x,y,z) -> (x,-y,-z)`
  before camera math. All projection code must use the same transform. Verify
  alignment empirically against a rendered alpha mask before declaring P0 done.
- Existing node pack loads ~59 nodes; keep registration working.
- Do not touch `D:\ComfyUIPortable\ComfyUI\comfy_extras\nodes_gaussian_splat.py`.
- Do not commit or push. The orchestrator reviews, tests, then commits.

## 3. File layout

- `nodes/splat_region_core.py` — pure torch/numpy helpers, no ComfyUI imports.
- `nodes/splat_region_nodes.py` — `IO.ComfyNode` classes + mappings.
- `tests/splat_region_smoke.py` — runnable with the embedded python; no pytest needed.
- `docs/splat_region_edit.md` — user-facing docs, written after P1.
- `workflows/07_splat_region_edit.json` — added after P1.

Register `splat_region_nodes` in `nodes/__init__.py` like the other modules.

## 4. Node list and signatures

### P0

#### `JarJarSplatSelectView`
Render the exact view the user will paint.

Inputs:
- `splat` (SPLAT)
- `camera_info` (Load3DCamera, optional) — if absent, auto-frame a front view
- `width` int 1024 (256..2048, step 8)
- `height` int 1024
- `fov` float 45 (10..100) — only used when auto-framing
- `background` color `#202020`

Outputs:
- `image` (IMAGE) RGB view for MaskEditor
- `alpha` (MASK) splat coverage
- `camera_info` (Load3DCamera) passthrough or generated
- `width`, `height` (INT)
- `view_json` (STRING) camera + dims for bookkeeping

#### `JarJarSplatSelectRegion`
Convert a painted mask into a 3D gaussian region.

Inputs:
- `splat` (SPLAT)
- `camera_info` (Load3DCamera)
- `mask` (MASK) painted at exactly `width` x `height`
- `width`, `height` (INT) — must match the render
- `grow_radius` float 0.02 (0..0.25) — fraction of bbox diagonal, 3D growth
- `grow_px` int 2 (0..32) — dilate the 2D mask before ID lookup
- `color_affinity` float 0.35 (0..1) — 0 disables colour gating
- `max_count` int 40000 (100..500000)
- `include_hidden` bool false — if false, only depth-tested front splats seed

Outputs:
- `region` (SPLAT) selected gaussians
- `remainder` (SPLAT) complement
- `overlay` (IMAGE) ghost + red selection
- `info` (STRING JSON): counts, bbox min/max, center, normal, radius, seed pixels
- `count` (INT)

Algorithm:
1. Project splat centres with the renderer's exact camera math.
2. Build a centre-pixel depth/ID buffer (`scatter_reduce amin`), then propagate IDs
   2-3 px with max-pool. Do not rasterize full anisotropic footprints in P0.
3. Seed IDs = unique IDs under `mask > 0.5`, after `grow_px` dilation.
4. If `include_hidden` is false, keep only seeds whose depth is within a small
   tolerance of the buffer depth at their pixel (front-most).
5. 3D grow with `scipy.spatial.cKDTree`: BFS from seeds over neighbours within
   `grow_radius * bbox_diagonal`, gated by colour distance (Lab or normalized RGB)
   when `color_affinity > 0`, capped by `max_count`.
6. PCA normals from k=16 neighbours (reuse the coverage node's `_rep_normals` idea).
7. Build region/remainder SPLATs and the overlay: full render at 15% + region
   rendered red, same composite as `splat_coverage_nodes.py`.

#### `JarJarSplatCutRegion`
Remove the region plus a margin; keep a collar.

Inputs:
- `region` (SPLAT)
- `remainder` (SPLAT)
- `margin` float 0.01 (0..0.1) — fraction of bbox diagonal
- `collar` float 0.02 (0..0.2)

Outputs:
- `remainder` (SPLAT) with the dilated region removed
- `collar` (SPLAT) ring between margin and margin+collar
- `info` (STRING JSON): hole center, normal, radius, bbox, removed, collar count

Algorithm: KD-tree on region positions; remove remainder points within `margin`
of any region point; collar is the band `(margin, margin + collar]`.

### P1

#### `JarJarSplatRegionViews`
Region-centric macro views for inpainting/retexture.

Inputs:
- `splat` (SPLAT) — usually the cut remainder, so the hole is empty
- `region` (SPLAT) — used only to frame the region
- `count` int 8 (4..24)
- `resolution` int 768 (256..1536, step 8)
- `fov` float 40 (10..90)
- `margin` float 0.35 (0.05..1.0) — framing margin
- `seed` int 0
- `background` color `#808080`

Outputs:
- `images` (IMAGE) RGB, hole visible as background
- `masks` (MASK) 1 where the hole is empty
- `depths` (IMAGE) renderer `render_style="depth"`
- `normals` (IMAGE) renderer `render_style="normal"`
- `cameras_json` (STRING) list of `{eye, target, fov, width, height}`
- `contact_sheet` (IMAGE)

Framing: PCA of region positions -> center + normal. Cameras on a hemisphere
around the normal at 1.4x..2.2x region radius, plus two context views at 3x.

#### `JarJarSplatRegionRetexture`
Bake generated images onto the region only.

Inputs:
- `region` (SPLAT), `remainder` (SPLAT)
- `images` (IMAGE), `cameras_json` (STRING)
- `strength` float 1.0 (0..1)
- `feather` float 0.02 (0..0.2) — fraction of bbox diagonal
- `preserve_light` bool true — keep original low-frequency luminance

Outputs: `splat` (merged), `stats` (STRING JSON)

Algorithm: for each region gaussian, project into each camera, visibility-test
against a coarse depth buffer built from region+remainder, bilinear-sample the
image, weight by facing/depth, solve a weighted mean in linear RGB, convert to
SH DC, blend by `strength` and by distance-to-remainder feather. If
`preserve_light`, replace chroma only and keep the original luminance's
low-frequency component.

#### `JarJarSplatTexelSplit`
Densify the region to a target on-screen texel size.

Inputs:
- `region`, `remainder`, `images`, `cameras_json`
- `target_px` float 3.0 (1..16) — max projected radius per child
- `max_children` int 8 (2..27)
- `color_from_views` bool true

Outputs: `splat`, `stats`

Algorithm: for each region gaussian, compute max projected pixel radius across
cameras; choose `k = clamp(ceil((r / target_px)^2), 1, max_children)`; split in
the tangent plane (2x2 or 3x3 grid) with scale/sqrt(k), opacity/k; sample child
SH DC from views when requested; merge with remainder.

#### `JarJarSplatBakeArbitraryViews`
Whole-model retexture from arbitrary cameras (e.g. `coverage_json`).

Inputs: `splat`, `images`, `cameras_json`, `strength`, `preserve_light`
Outputs: `splat`, `stats`

Same projection/bake as region retexture, all gaussians.

### P2/P3

#### `JarJarSplatFitPart`
Place a generated part into a hole.

Inputs:
- `remainder`, `part` (SPLAT), `info` (STRING from Cut)
- `scale` float 1.0, `rot_x/y/z` float 0, `offset_x/y/z` float 0
- `match_stats` bool true
- `target_scale` float 0 — 0 = match hole bbox

Outputs: `splat` (merged), `part` (transformed), `info`

Transform: map part bbox centre to hole centre, orient the part's up axis to the
hole normal, scale bbox to the hole bbox, apply user offsets. Match median scale
and opacity to the local remainder distribution.

**Part frame (measured).** TripoSplat emits the part with the input image plane
on **y-z** and the view/depth axis on **x**. The front faces **+x**. So the
attachment rotation maps part `+x -> hole normal`, `+y -> surface up`,
`+z -> tangent`. Do not assume y is the long axis.

**Silhouette-matched attachment.** Bbox scaling fails when the generated part
has a different aspect from the hole (a 1:9 drop handle in a 1:1 hole becomes a
6 px sliver). Instead:

1. render the transformed part's alpha from the selection camera,
2. compare it to the hole mask with IoU,
3. search scale (0.4x..2.5x), 2D offset, and optional rotation about the normal,
4. keep the best-scoring transform, then apply the user offsets.

For prompt-driven replacement, generate `candidates` parts and pick the one with
the best silhouette IoU. This rejects semantically wrong shapes automatically.


#### `JarJarSplatLocalFit`
Optional differentiable refinement of the part.

Inputs: `remainder`, `part`, `images`, `cameras_json`, `steps` 200, `lr` 0.01
Outputs: `splat`, `loss_json`

Use a small private differentiable rasterizer (sorted alpha compositing) rather
than patching core. Optimize part positions/scales/rotations/opacities/SH DC
against the images, with the remainder rendered once as a fixed plate or included
frozen. Photometric L1 + alpha + scale/opacity regularization. 512 px max.

#### `JarJarSplatEditEvaluate`
Render before/after at the same cameras and report metrics.

Inputs: `before`, `after`, `cameras_json`, `resolution`
Outputs: `before_images`, `after_images`, `metrics_json`

Metrics: PSNR/SSIM between before/after at held-out views is not meaningful by
itself; report hole coverage, region counts, and a seam gradient score.

## 5. UX contract

P0 selection flow:

1. `JarJar: Preview Splat PLY` -> `camera_info`.
2. `JarJar: Splat Select View` with that camera -> IMAGE at exact W x H.
3. Right-click the image -> Open in MaskEditor -> paint the part -> save.
4. `JarJar: Splat Select Region` with the same camera, W, H, and mask.
5. Check `overlay`; if it bleeds, lower `grow_radius` or raise `color_affinity`.
6. `JarJar: Splat Cut Region` -> `remainder` + `collar` + `info`.

The custom-JS brush modal is a later enhancement; the contract above must work
with stock ComfyUI.

## 6. Acceptance tests (P0)

Use the chest:
`D:\ComfyUIPortable\ComfyUI\output\3d\ComfyUI_TripoSplat_00001_.ply` (262,176 points).

1. Pack imports and registers all previous nodes plus the new ones.
2. `Select View` renders 768x768 with the front lock visible; alpha matches the
   splat silhouette; projection of splat centres aligns with the render within
   2 px for visible points (write a check that projects 200 sampled points and
   compares their pixel colour to the splat colour).
3. Paint a rectangle/ellipse over the front lock in the test. `Select Region`
   returns 500..30,000 gaussians, a compact bbox (diagonal < 35% of the asset),
   and an overlay where the lock is red and the body is not.
4. `Cut Region` removes the selection; rendering the remainder from three angles
   shows a clean hole with no red selected splats and no floating shell.
5. Selection runs in < 10 s; cut in < 5 s on the 4070.

Report exact counts, bboxes, runtimes, and output paths.

## 7. Phase plan

- P0: Select View, Select Region, Cut Region, smoke test, docs stub.
- P1: Region Views, Region Retexture, Texel Split, Bake Arbitrary Views.
- P2: Fit Part, Local Fit, Composite, Evaluate.
- P3: prompt-driven workflow JSON (inpaint -> matte -> TripoSplat -> Fit Part),
  tested through the ComfyUI API if the server can run the installed models.

## 8. Findings log

Append measured results here as phases land. Include failures, not only wins.

### 2026-11-29 — P3 generative stack reconnaissance

Asset: chest `ComfyUI_TripoSplat_00001_.ply`, 262,176 points. Camera: azimuth 0,
elevation 10 deg, fov 45, 768x768, auto-framed at `0.5*diag/tan(fov/2)*1.15`.

**SD1.5 inpainting works.** `512-inpainting-ema.safetensors` +
`InpaintModelConditioning`, 24 steps, cfg 7, denoise 1.0, on a 512 crop around
the handle: plausible brass pull in **5.7 s**. The hole was a 110 x 74 px
ellipse. It filled with a simple drawer pull, not a bail handle.

**Flux 2 Klein 4B is the better part generator.** `flux-2-klein-4b-fp8` +
`qwen_3_4b` (type flux2) + `flux2-vae`, 4 steps, cfg 5, 1024x1024:
- A prompt for "ornate brass handle" alone produced a large decorative plate
  (failure: model reads "ornate" as wall ornament).
- "wide horizontal antique brass bail handle ... isolated on pure white
  background, product photo, front view, wider than tall" produced a clean
  **horizontal bail handle with two mounts**, 3:1 aspect, no background.
- Runtime 10-37 s depending on text-encoder residency; 1024x1024.

**TripoSplat works on the isolated part.** BiRefNet -> `TripoSplatPreprocessImage`
(1024, erode 2) -> `TripoSplatConditioning` -> KSampler 20 steps cfg 3 ->
`VAEDecodeTripoSplat` (64,800 gaussians). Runtime **34 s**, peak ~0.9 GB for the
sampler. Output PLY round-trips through the core parser.

**TripoSplat output frame (important).** The part is generated in a canonical
frame where the **input image plane is y-z** and **x is the view/depth axis**:
- horizontal bail handle image -> bbox `(0.31, 0.28, 0.996)`: length along z,
  height y, thickness x;
- vertical drop handle image -> bbox `(0.114, 0.996, 0.255)`: length along y.
Render at azimuth 90 (camera on +x) shows the part's front, so the front faces
**+x**. `Fit Part` must map part +x -> surface normal, part +y -> surface up,
part +z -> tangent, then scale along the tangent by the hole width.

**First attach test failed in a useful way.** The generated vertical part was
scaled to a square hole; its width collapsed to ~6 px because the part's aspect
was 1:9. Also the initial surface normal was `(0,0,-1)`, which placed the part
inside the chest (the front is +z in the PLY frame). Corrected normal is +z.
Lesson: part generation must be conditioned on the hole's aspect/silhouette,
and candidate parts should be ranked by silhouette IoU against the hole mask.

**Server gotcha.** A background ComfyUI started with a 600 s shell timeout is
killed mid-run. Use a 24 h timeout for long generative tests.
