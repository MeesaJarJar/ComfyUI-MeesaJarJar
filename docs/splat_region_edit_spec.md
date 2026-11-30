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

#### `JarJarSplatHoleBackfill`
Close the hole behind a replacement part with a Gaussian skin graft.

Inputs:
- `remainder` (SPLAT), `region` (SPLAT) — used to reconstruct the pre-cut full splat
- `camera_info` (Load3DCamera), `width`, `height`
- `mask` (MASK, optional) — full-assembly mask; defaults to the region alpha
- `density` float 1.0 (0.5..3.0) — graft points relative to collar spacing
- `layers` int 2 (1..4) — offset layers behind the surface
- `feather` float 0.01

Outputs: `splat`, `info`

Algorithm:
1. fit a plane/quadric to the collar ring (region boundary neighbours),
2. build a 2D grid over the region silhouette at the local gaussian spacing,
3. place 1-3 layers slightly behind the surface,
4. colour each point from a **screen-space inpaint** of the pre-cut render, masked by
   the full region alpha (OpenCV Telea or a diffusion fill). Do not sample the old
   part or the dark iron band; fill the whole assembly mask,
5. copy collar scale/rotation, feather opacity at the rim,
6. merge with the remainder.

The graft geometry was validated: 1,730 points fully cover a 0.2 x 0.18 hole.
The first colour attempt copied collar colours and produced a red-black blur
because the collar included the iron strap. Screen-space inpainting is required.

#### `JarJarSplatFitPart`
Place a generated part into a hole.

Inputs:
- `remainder`, `part` (SPLAT), `info` (STRING from Cut)
- `camera_info` (Load3DCamera, optional) and `mask` (MASK, optional) for silhouette fit
- `width`, `height` (INT, required when silhouette fitting)
- `scale` float 1.0, `rot_x/y/z` float 0, `offset_x/y/z` float 0
- `match_stats` bool true
- `target_scale` float 0 — 0 = anchored hole fit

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

**Anchor the scale.** IoU alone is gameable: an oversized part covers the hole
and wins. Compute the hole extents along the tangent and up axes, set
`s0 = min(hole_w / part_width, hole_h / part_height)`, search only
`0.75..1.25 * s0`, and score `IoU - 0.35 * |area_ratio - 1|`. Search translation
over ~0.25x the hole size, not the whole image.

**Backfill the hole (collar skin graft).** A replacement handle does not cover
the plate-shaped hole left by the old one; the interior shows through as a dark
blob. Before attaching the part:

1. fit a local plane/quadric to the collar ring,
2. sample a grid over the hole at the local gaussian spacing,
3. copy the nearest collar gaussian's colour, normal and scale,
4. place the graft slightly behind the part and feather its opacity at the rim.

This is a Gaussian-native patch, not a mesh. Add `backfill` (bool) and
`backfill_layers` (1-3) to Fit Part; the graft is only visible around the part.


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

### 2026-11-29 — differentiable local fit prototype

Vendored `_render_gaussian` via `inspect.getsource` + 22 exact replacements,
exec'd against a copy of the module namespace. Core untouched. Forward parity
at 512 px: **3.9e-7 max abs diff** on 262k splats (core run-to-run noise is
4e-7). Gradients finite for xyz/scale/opacity/rgb after:
`_linear_to_srgb` clamp_min(1e-12), `trans.mul_` out-of-place, and per-slab
`zero_()` -> fresh zeros. A subtle one: rewriting `x.addcmul_(a,b)` as
`x + a*b` breaks forward parity (PSNR 63 dB) because `musimu - dsimu^2/dsid` is
a 1e6-magnitude cancellation; out-of-place `torch.addcmul` restores it.

Local fit on the front lock (5,819 splats, 512 px, 120 steps, Adam cosine,
L1+0.05(1-SSIM)):

| variant | fit view | masked | held-out +12 deg | s/step | peak VRAM |
|---|---:|---:|---:|---:|---:|
| damaged | 27.47 dB | 23.79 | 27.40 | - | - |
| fit 512/120 | 46.5-46.7 | 42.8 | **35.8** | 0.054 | 1.59 GB |
| fit 512/240 | 48.65 | 44.94 | 35.75 | 0.055 | 1.58 GB |
| fit 256/60 | 44.94 | 41.72 | 35.72 | 0.020 | 0.79 GB |
| + anchor 2.0 | 45.97 | 42.25 | **36.33** | 0.054 | 1.58 GB |

**Per-splat parameters do not converge.** Position error grew 3.2% -> 4.7% of
the region radius; per-splat colour error stayed 0.0199. With ~15 splats per
pixel, the composite averages errors away, so the optimiser repairs the image
by rearranging geometry ("splat soup"). 240 steps adds +1.9 dB at the fit view
and **0** at the held-out view: pure overfit. Honest use: 100-150 steps,
3-8k splats, light anchor ~2.0, float64 exponent for sub-pixel gradients,
optimise colour through sigmoid, and report **held-out** PSNR.

### 2026-11-29 — silhouette attachment prototype

- Bbox scaling collapsed the 1:9 vertical handle to a 6 px sliver; switched to
  scale anchored on the hole extents + area penalty.
- First placement offset used the part's world-X (length) instead of its
  surface-normal axis, shoving it half a length into the chest. Use
  `dmin = (P @ n).min(); P = P + hole_center - n * dmin`.
- Even with a correct fit, the plate-shaped hole remains visible around the new
  bail handle as a dark blob. Backfill is required (see collar skin graft).

### 2026-11-29 — collar skin graft experiments

- 1,730-1,992 graft points on a 4 mm grid fully cover a 0.2 x 0.18 hole; the
  graft-only render is a solid patch, so the geometry works.
- Colour is the hard part. Copying collar colours produced a red-black blur
  (collar includes the iron strap). `cv2.inpaint` and same-row wood sampling
  also stayed dark (mean RGB 0.146/0.120/0.104) because the hole straddles a
  dark iron band and shadowed wood.
- The plate is a separate material from the brass loop: with
  `color_affinity=0.18` the selection was the loop only and the old plate
  remained; `color_affinity=0` selects the full assembly.
- Conclusion: backfill geometry is Gaussian-native and solved; backfill
  appearance must come from a **generative inpaint of the hole image** supplied
  to the node, not from a heuristic. Add `image` (optional) to
  `JarJarSplatHoleBackfill`: when present, sample graft colours from it; when
  absent, fall back to screen-space nearest/inpaint and say so in stats.

### 2026-11-29 — P2 hole backfill + fit part (implemented, measured)

Chest front bail: az=0, elevation 10, fov 45, 768x768, auto-frame radius
`0.5*diag/tan(fov/2)*1.15`; mask ellipse `(445, 523, 50, 45)`, grow 0.012,
grow_px 2, colour affinity 0 (full assembly), max 15000; cut margin 0.008,
collar 0.015. Select **4,720**, cut remainder **256,470**, removed 986, Cut
collar **2,136**.

`JarJarSplatHoleBackfill` with an image plate (cv2 Telea of the full render,
masked by the region alpha):
- reconstructed collar 2,753; uv grid 2,779 points/layer at **0.00442**
  spacing (median collar radius), grow 0.0151; 2 layers -> **5,558 graft**,
  merged **262,028**, remainder bit-identical.
- surface frame `ring_visible` (visible remainder in a ring just outside the
  hole, 90th percentile); rim offset **+0.0182**, hole radius 0.1157, det 1.0.
- alpha coverage of the removed region **1.000** (min 0.9998); runtime
  **0.235 s**. Colour `image_bilinear`, mean RGB **0.293/0.222/0.178**.
- no-image fallback: `cv2_telea_bilinear`, mean **0.287/0.218/0.176**, 0.48 s.
- **Appearance, not geometry, is still the limit.** The cv2 plate is dark at
  the top because the hole's top boundary is the iron band/shadow; the graft
  copies that and reads as a shadow. This confirms the earlier finding: a
  generative plate is the production path.
- First feather version faded the graft *inside* the hole (alpha ~0.9 at the
  rim), so the dark chest interior showed through the top. Feathering only in
  the overlap band **outside** the region hull fixed the coverage. Key lesson:
  opacity must be 1 over the hole and ramp down over the cut margin.

`JarJarSplatFitPart` with the same camera/mask (part 64,800, bbox
`0.312 x 0.278 x 0.996`, +x front):
- hole extents from the mask unprojected onto the surface plane:
  0.1945 x 0.1780. `s0 = min(0.1945/0.996, 0.1780/0.2775)` = **0.1953**.
- the search picked **0.2441 = 1.25*s0**. IoU **0.2221** vs the uniform
  bbox-diagonal baseline **0.2220** (tie) and s0 **0.2001**; area ratio
  **0.315**. A thin bail covers only 31% of the plate-shaped mask, so the
  area penalty is monotonic in scale and the search saturates at the upper
  bound. For a bail in a plate hole the anchor is what keeps the length
  honest; IoU is not a discriminator. A non-uniform bbox fill would score
  higher and look wrong (the gameable case the anchor prevents).
- surface anchor: rim offset **+0.0214** (visible ring, 90th pct), inset
  0.0008. Part depth **0.0206..0.0967** along the normal relative to the hole
  centre: the rear sits flush on the panel, the mount/bar front is 7.6 cm
  proud. Tangent extent 0.243 vs up 0.068 -> **horizontal**.
- `match_stats`: local remainder (graft included) median scale **0.0114** /
  opacity **0.65**; part median 0.00071. Raw scale ratio **16.0**, clamped
  to 4.0 (0.00285), opacity ratio 0.65. TripoSplat parts are ~10x denser
  than the chest; an unclamped 16x match would fatten the part into a blob.
- gaussian rotations are rotated (max quat delta 1.436); SH K=4 preserved on
  the part; runtime **0.36 s** at 65k part / 262k remainder.
- Render inspection: the hole is closed around the part (alpha 1.000), the
  part sits on the panel and is horizontal; the dark backfill plate remains
  visible above the bar as a shadow-like smear (the generative-plate gap).


### 2026-11-29 — background-plate inpainting

SD1.5 inpaint on a 512 crop around the handle, prompt "antique wooden chest
front, horizontal wood planks, dark iron strap, **no handle, no metal loop**",
30 steps, cfg 7.5, produced a **new metal hasp/lock** instead of bare wood. The
model is strongly biased to put hardware in a chest-front hole. For a clean
backfill plate, either mask a larger area and prompt for flat planks, use an
image-edit model with an explicit removal instruction (Flux 2 edit), or clone a
clean symmetric region. The node supports an arbitrary image, so this is a
workflow choice, not a code limitation.

### 2026-11-29 — why the backfill smudged, and the fix

The first site demo removed a large **wood** patch, not just the handle. Three
compounding causes:

1. The mask + `grow_radius` + `color_affinity=0` selected the handle assembly
   **and the wood around it**. The cut then had to reconstruct wood.
2. `Hole Backfill` is a flat, feathered card: it copies collar-sized gaussians
   and colours them from a 2D plate. It cannot reproduce plank grain or
   thickness, so the patch reads as a smooth brown smear. A horizontal clone
   plate adds streaks.
3. The generated part was an **open-loop bail**, so even a good backfill was
   visible through the loop.

Fixes implemented:

- `protrusion` on Select Region: keep only seeds closer than the local surface
  (0.005-0.01 x bbox diagonal). The wood stays; the hole is only the hardware
  footprint. Demo: 3,049 -> **1,481** selected, 673 cut, wood intact.
- `density` was inverted (`higher = coarser`); now `spacing = graft_scale *
  collar_radius / density`, so higher is finer.
- `graft_scale` shrinks the graft gaussians and grid together; default 0.6.
- Prompt a **solid backplate**, not an open-loop bail. The solid oval plate
  covers the footprint: fit scale 0.208, **silhouette IoU 0.81**, no graft
  needed. Final 325,169 gaussians.
- `match_stats=False` for replacement; the clamp otherwise fattens a dense
  TripoSplat part.

Residual: a flat graft still cannot invent wood grain. If a small gap remains,
use a generative plate or a larger solid backplate; do not rely on the
heuristic graft for a large hole.


### 2026-11-29 — P3 end-to-end replacement

One headless ComfyUI graph now does:

```text
Load Splat -> Select View -> mask -> Select Region -> Cut
           -> Hole Backfill (cloned plate)
Flux 2 Klein (4 steps, 1024) -> BiRefNet -> TripoSplat (64.8k)
           -> Fit Part (silhouette, match_stats off) -> Save Splat
```

- Fresh-seed wall time **77.3 s** (part models recomputed); cached chest chain
  plus cached part nodes runs in ~5 s.
- Final splat **326,061** gaussians; saved PLY round-trips.
- Seed 4242 produced a horizontal bail with a wide backplate; seed 7777
  produced a T-bar with a tall ornate backplate. Both fit and cover the hole.
- **The backplate is the key prompt ingredient.** It covers the plate-shaped
  hole that a bare handle cannot, and makes the backfill mostly hidden.
- Remaining limits: single-image parts are reliefs, the backplate can be too
  flat or wrong aspect, and the demo plate is cloned from the chest rather than
  generatively inpainted. A silhouette/AI candidate selector is still the next
  improvement.
- Reproduce: `tests/splat_region_p3_api.py --seed 7777`. Outputs:
  `output/splat_region_api/p3_00002.ply`, `p3_part_00002_.png`,
  `p3b_0_crop.png`.




