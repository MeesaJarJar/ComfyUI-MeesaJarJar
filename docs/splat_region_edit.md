# Splat region editing (P0 + P1)

Non-destructive, region-scoped editing for gaussian splats. Select a part from a
painted 2D view, cut it out, plan region-centric views, bake generated views back
onto the region, and densify the region to a target texel size. Everything works
with stock ComfyUI nodes; no core files are modified and PLY save/load stays in
the core splat nodes.

All edit nodes accept **batch size 1** and preserve SH bands above 0.

## Nodes

| Node | Purpose |
|---|---|
| `JarJar: Splat Select View` | Render the exact view you will paint; outputs image, alpha, camera, width, height. |
| `JarJar: Splat Select Region` | Painted mask -> `region` + `remainder` + red overlay + JSON info. |
| `JarJar: Splat Cut Region` | Remove the region plus a margin, keep a collar; returns the cut `remainder`. |
| `JarJar: Splat Region Views` | 8 region-centric views, hole masks, depth/normal priors, `cameras_json`, contact sheet. |
| `JarJar: Splat Region Retexture` | Bake target images onto the region only (feather + strength + light preservation). |
| `JarJar: Splat Texel Split` | Split region gaussians to a target on-screen radius; sample child colour from the views. |
| `JarJar: Splat Bake Arbitrary Views` | Whole-model bake from any camera list (e.g. `coverage_json`). |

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
10. `JarJar: Save Splat PLY` (core nodes) or `Splat Bake Arbitrary Views` for a
    whole-model retexture from `coverage_json` cameras.

The `splat` outputs are merged as **remainder rows first, then region/children**,
so the untouched geometry is a leading bit-identical block.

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
