# Splat region editing (P0 + P1 + P2 + P3)

Non-destructive, region-scoped editing for gaussian splats. Select a part from a
painted 2D view, cut it out, plan region-centric views, bake generated views back
onto the region, and densify the region to a target texel size. Everything works
with stock ComfyUI nodes; no core files are modified and PLY save/load stays in
the core splat nodes.

All edit nodes accept **batch size 1** and preserve SH bands above 0.

## Nodes

| Node | Purpose |
|---|---|
| `JarJar: Load Splat PLY` | Path -> live `SPLAT` (no mesh reconstruction), with optional stride subsample. |
| `JarJar: Splat Select View` | Render the exact view you will paint; outputs image, alpha, camera, width, height. Orbit angles when no camera is wired. |
| `JarJar: Splat Select Region` | Painted mask -> `region` + `remainder` + red overlay + JSON info. |
| `JarJar: Splat Cut Region` | Remove the region plus a margin, keep a collar; returns the cut `remainder`. |
| `JarJar: Splat Region Views` | 8 region-centric views, hole masks, depth/normal priors, `cameras_json`, contact sheet. |
| `JarJar: Splat Region Retexture` | Bake target images onto the region only (feather + strength + light preservation). |
| `JarJar: Splat Texel Split` | Split region gaussians to a target on-screen radius; sample child colour from the views. |
| `JarJar: Splat Bake Arbitrary Views` | Whole-model bake from any camera list (e.g. `coverage_json`). |
| `JarJar: Splat Hole Backfill` | Close a cut hole with a feathered Gaussian skin graft; colours from an optional plate. |
| `JarJar: Splat Fit Part` | Attach a generated part into the hole (part frame, silhouette scale search, surface seating). |

## Stock-ComfyUI flow

1. `Preview Splat PLY` -> `camera_info`.
2. `Splat Select View` at the final W x H.
3. Right-click the image -> **Open in MaskEditor** -> paint the part -> save.
4. `Splat Select Region` with the same camera/W/H/mask. Check `overlay`; if the
   selection bleeds, lower `grow_radius` or raise `color_affinity`.
5. `Splat Cut Region` -> `remainder` (the `region` is the thing you are replacing).
6. `Splat Region Views` (`splat` = cut remainder, `region` = region):
   - `images` is the remainder plate on `background`; the removed region/hole is
     empty of the old part.
   - `masks` marks the removed region plus any truly empty hole pixels, dilated
     3 px. It never covers the background.
   - `depths` / `normals` are renders of the full (region + remainder) splat and
     keep the old shape as a ControlNet prior.
   - `cameras_json` is a list of `{camera_info, width, height}` and feeds every
     bake node. `coverage_json` and bare `camera_info` lists are accepted too.
7. Inpaint/translate `images` with `masks` (SD1.5 inpainting, Flux Fill, etc.).
8. `Splat Region Retexture` with `region`, cut `remainder`, the generated
   `images` and `cameras_json`.
   - `feather` blends old/new SH DC near the remainder (fraction of the asset
     bbox diagonal).
   - `strength` scales the whole blend.
   - `preserve_light` keeps the old low-frequency luminance and replaces chroma;
     if the frequency split would clamp it falls back to mean-luminance matching
     and says so in `stats`.
9. `Splat Texel Split` (optionally) with the retextured region and the same
   images/cameras to increase texture density before saving.
10. `Save Splat` (core nodes) or `Splat Bake Arbitrary Views` for a
    whole-model retexture from `coverage_json` cameras.

The `splat` outputs are merged as **remainder rows first, then region/children**,
so the untouched geometry is a leading bit-identical block.

## Replace a part with a generated splat (P2)

1. Run the select/cut flow above on the handle you want to replace.
2. Generate a part image (Flux/SDXL) and turn it into a splat with TripoSplat.
3. Optionally inpaint the hole in the Select View image (generative inpaint is
   the production path; `cv2.inpaint` works for tests but stays dark on iron).
4. `Splat Hole Backfill` with the cut `remainder`, removed `region`, the same
   `camera_info`/W/H, the plate as `image`, and (optionally) the painted `mask`.
   - `density` multiplies the median collar spacing (higher = coarser grid;
     points are clamped to 200k).
   - `layers` puts 1-4 copies behind the rim at 0.002..0.01x the bbox diagonal.
   - Opacity is 1 over the region hull and feathers only in the band that
     overlaps the collar, so the hole cannot show through at the rim.
   - Without `image` the node inpaints the pre-cut full splat in screen space and
     reports `cv2_telea_bilinear` / `render_horizontal_nearest` in `info`.
5. `Splat Fit Part` with the backfilled splat, the part, the Cut `info`, and the
   same camera/mask for the silhouette fit.
   - Part frame: TripoSplat emits the image plane on y-z with +x front, so
     `+x -> hole normal`, `+y -> surface up`, `+z -> tangent`; the part's
     gaussians are rotated by the same matrix.
   - Scale is anchored to `s0 = min(hole_w/part_w, hole_h/part_h)` and searched
     over `0.75..max_search * s0`, scoring `IoU - 0.35*|area_ratio-1|` with a
     ~0.25x-hole translation search.
   - The rear is seated on the measured rim surface (never along the part's
     length axis); `scale`, `rot_x/y/z` (hole axes) and `offset_x/y/z` apply on
     top. `match_stats` matches gaussian scale/opacity to the local remainder.
6. Save the merged splat, or feed `part` to a later Local Fit stage.

## Prompt-driven replacement, end-to-end (P3)

One graph, no manual part handling:

1. Select / cut / backfill the chest hole (P2 flow).
2. **Flux 2 Klein 4B** text-to-image: 4 steps, cfg 5, 1024x1024, prompt
   describing the isolated part on white.
3. **BiRefNet** matte -> `TripoSplatPreprocessImage` (1024, erode 2).
4. **TripoSplat**: DINOv3 ViT-H + Flux 2 VAE conditioning, 20 steps cfg 3,
   64,800 gaussians.
5. `Splat Fit Part` (silhouette, `match_stats=False`) -> `Save Splat`.

The part prompt matters. Ask for a **backplate** as well as the handle:
"a single wide horizontal antique brass bail handle ... U-shaped loop with two
round mounting plates ... wider than tall". The backplate is what covers the
plate-shaped hole left by the old handle.

<table><tr>
<td width="50%"><img src="splat_region_p3_part.png" alt="Flux 2 generated backplate bail handle" width="100%"><br>
<em>Flux 2 output, 1024², isolated on white.</em></td>
<td width="50%"><img src="splat_region_p3_result.png" alt="Fitted handle on the chest" width="100%"><br>
<em>Fitted result, 35° view below.</em></td>
</tr></table>

![Fitted result at 35 degrees](splat_region_p3_result_35.png)

Measured on the chest (262,176 points):

| Measurement | Value |
|---|---:|
| Chest part of the graph | cached after the first run; ~5 s when re-executed |
| Flux 2 | 4 steps, 1024², ~10-40 s (text-encoder residency dominates) |
| BiRefNet matte | ~1 s |
| TripoSplat | 20 steps, 64,800 gaussians, ~34 s |
| Fit Part | ~0.4 s, silhouette mode |
| Final splat | 326,061 gaussians |
| Part bbox | 0.76 x 1.00 x 1.03 (position-scaled to the hole) |
| End-to-end wall time, fresh seed | **77.3 s** |

The headless graph is `tests/splat_region_p3_api.py`:

```powershell
D:\ComfyUIPortable\python_embeded\python.exe tests\splat_region_p3_api.py `
  --prompt "a wide horizontal antique brass bail handle with a backplate" `
  --seed 4242
```

It submits the graph to a running ComfyUI, waits, and prints the saved PLY and
preview images. The same chain wires in the UI; the only manual step is painting
the selection mask.

**What worked:** the part frame mapping (image plane y-z, +x front), the
backplate covering the hole, and silhouette scale anchoring. **What still
needs work:** single-image part geometry is a relief, not a full 3D handle; the
backplate can be too flat; the graft plate is cloned from the chest in the demo,
so a generative plate is still preferable for a production result.

## Region Views framing

The region PCA gives centre, normal and radius. Six macro cameras orbit the
normal at `1.4x..2.2x` the region radius (multiplied by `1+margin`), plus two
wider context views at `3x`; `count` includes the two context views. Azimuth,
elevation and distance jitter are deterministic from `seed`.

## Measured results (chest, 262,176 points)

Asset: `ComfyUI_TripoSplat_00001_.ply`; P0 front camera, mask ellipse
`(384, 505, 42, 40)` at 768, region 4,050 gaussians, cut remainder 256,937
(1,189 removed, 2,750 collar). Views 8 x 512, fov 40, margin 0.35.

| Measurement | Value |
|---|---:|
| Region Views masks: hole coverage / inside object | 1.000 / 0.990..1.000 |
| Region Views runtime (8 x 512) | 15.0 s |
| Retexture PSNR vs channel-rolled targets | 18.72 -> **23.08 dB** |
| Retexture per-gaussian colour error (mean/median/p90) | 0.086 / 0.054 / 0.214 |
| Retexture runtime | 0.14 s |
| Texel Split: 4,050 -> 29,908 children | 7.38x growth |
| Texel Split projected radius mean / p90 | 13.46 -> 7.19 px / 26.2 -> 13.5 px |
| Texel Split PSNR vs retexture | -0.60 dB |
| Texel Split runtime | 0.11 s |
| Arbitrary bake: 262,176 splats x 8 orbit views | 0.53 s |
| Arbitrary bake PSNR (mean / min view) | 26.09 / 24.13 dB |
| Arbitrary bake sampled gaussians | 75.5% (unseen back keeps old colour) |

Full JSON: `D:\ComfyUIPortable\ComfyUI\output\splat_region_p1\result.json`.
Re-run with `D:\ComfyUIPortable\python_embeded\python.exe tests\splat_region_p1.py`.

### P2 hole backfill + fit part (front bail, az=0)

Camera: az 0, elevation 10, fov 45, 768; mask ellipse `(445, 523, 50, 45)`,
grow 0.012, colour affinity 0, cut margin 0.008 / collar 0.015. Select 4,720,
cut remainder 256,470. Part: `handle_splat_00001.ply`, 64,800 gaussians,
bbox `0.312 x 0.278 x 0.996` (+x front).

| Measurement | Value |
|---|---:|
| Backfill collar / grid per layer / layers | 2,753 / 2,779 / 2 |
| Backfill graft / merged | 5,558 / 262,028 |
| Backfill spacing / grow / rim offset | 0.00442 / 0.0151 / +0.0182 |
| Backfill hole alpha coverage (min) | 1.000 (0.9998) |
| Backfill runtime (image / fallback) | 0.235 s / 0.480 s |
| Plate colour mean (image) | 0.293 / 0.222 / 0.178 |
| Fit s0 / scale used | 0.1953 / 0.2441 (1.25*s0) |
| Fit IoU (final / bbox baseline / s0) | 0.2221 / 0.2220 / 0.2001 |
| Fit area ratio | 0.315 |
| Fit surface offset / inset | +0.0214 / 0.0008 |
| Part depth along the normal (min..max) | 0.0206 .. 0.0967 |
| Part tangent / up extent | 0.243 / 0.068 (horizontal) |
| match_stats scale ratio (raw / applied) | 16.0 / 4.0 |
| Fit runtime (65k part / 262k remainder) | 0.36 s |

Full JSON: `D:\ComfyUIPortable\ComfyUI\output\splat_region_p2\result.json`.
Re-run with `D:\ComfyUIPortable\python_embeded\python.exe tests/splat_region_p2.py`.

**Known limit.** `cv2.inpaint` of the hole stays dark on the iron band and its
shadow, so the backfilled plate reads as a shadow above the new handle. The
geometry is fully closed (alpha 1.000); the production path is a generative
inpaint passed as `image`. Also, a thin bail covers only 31% of a plate-shaped
mask, so the silhouette score saturates at the upper scale bound and ties the
bbox baseline; the anchored width, not IoU, is what keeps the part honest.

## Implementation notes

- **Close-up rendering needs culling.** The core rasterizer slabs the whole splat
  by depth and early-outs after two slabs with no on-screen front contribution.
  For a close macro camera the nearest surface is outside the narrow frame, which
  blanks the render. `JarJarSplatRegionViews` therefore culls splats to the
  frustum + kernel margin before rendering (`cull_to_view`). The bake/visibility
  path does not need this: it is per gaussian.
- **Mask includes the removed footprint.** The chest's lock is a shallow plate;
  the cut leaves the chest backing behind it, so `full_alpha > 0.5 and remainder
  alpha < 0.5` alone marks only a rim. The mask unions the removed region's own
  coverage, still requiring full-splat coverage, so it covers the removed region
  and never spills onto the background.
- **Child opacity preserves alpha.** The spec's `a / child_count` collapses a
  0.98-opacity parent to 0.12 per child; four overlapping children composite to
  0.41 instead of 0.98. Children use `1-(1-a)^(1/n)` instead (identical to first
  order for small alpha). Measured: 22.48 dB vs 20.03 dB for the literal divide.

