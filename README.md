# ComfyUI-MeesaJarJar

Unified pack merging all JarJar node sets. Base path: `ComfyUI/custom_nodes/ComfyUI-MeesaJarJar/nodes/`.

![ComfyUI-MeesaJarJar](docs/banner.svg)

## Node map

![Node map of the nine node groups](docs/node-map.svg)

## Pipelines

![3D pipelines](docs/pipeline-3d.svg)

![Sprite pipeline](docs/pipeline-image.svg)

## Audio

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarAudioSaveAudio | JarJar Audio Save Audio | `nodes/audio_nodes.py` | Save audio tensor to disk. |
| JarJarAudioLoadSample | JarJar Audio Load Sample | `nodes/audio_nodes.py` | Load audio file as tensor. |

## IO

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarLoadImageByIndex | JarJar Load Image By Index | `nodes/image_io_nodes.py` | Load single image from folder by index. |
| JarJarLoadImageFolder | JarJar Load Image Folder | `nodes/image_io_nodes.py` | Load images from a folder by index. |
| JarJarMeesaLoadImagesFromFolder | JarJar Load Images From Folder (Meesa) | `nodes/image_io_nodes.py` | Rich folder loader (owns no canonical key). |
| JarJarSaveImage | JarJar Save Image | `nodes/image_io_nodes.py` | Save IMAGE with options. |
| JarJarLoadImagesFromFolder | JarJar: Load Images From Folder | `nodes/classic_nodes.py` (`classic_load_images_from_folder.py`) | Classic simple folder loader; owns canonical key. |

## Image

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarResizeImage | JarJar Resize Image | `nodes/image_ops_nodes.py` | Resize IMAGE tensor. |
| JarJarTileImage | JarJar Tile Image | `nodes/image_ops_nodes.py` | Tile images into a grid. |
| JarJarPixelizeImage | JarJar Pixelize Image | `nodes/image_ops_nodes.py` | Pixel-sprite effect (needs optional `pixeloe`). |
| JarJarMakeShadow | JarJar Make Shadow (Auto-Crop) | `nodes/image_ops_nodes.py` | Generate shadow from image. |
| JarJarCompareImages | JarJar: Compare Images (PSNR/SSIM) | `nodes/image_metrics_nodes.py` | Score two images with PSNR/SSIM. |
| JarJarIntToString | JarJar: INT to STRING TEXT | `nodes/classic_nodes.py` (`classic_int_to_string.py`) | Format int as string. |
| JarJarPixelate | JarJar: Pixelate | `nodes/classic_nodes.py` (`classic_pixelate.py`) | Downscale/upscale pixelation. |
| JarJarPaletteReduce | JarJar: Palette Reduce | `nodes/classic_nodes.py` (`classic_palette_reduce.py`) | Reduce image to N colors. |
| JarJarDither | JarJar: Dither | `nodes/classic_nodes.py` (`classic_dither.py`) | Ordered dithering. |
| JarJarOutline | JarJar: Outline | `nodes/classic_nodes.py` (`classic_outline.py`) | Edge outline overlay. |
| JarJarBrightnessContrast | JarJar: Brightness/Contrast | `nodes/classic_nodes.py` (`classic_brightness_contrast.py`) | Adjust brightness/contrast. |
| JarJarRemoveBackground | JarJar: Remove Background | `nodes/classic_nodes.py` (`classic_remove_background.py`) | Dark pixels to transparent; outputs RGBA. |
| JarJarShadow | JarJar: Shadow | `nodes/classic_nodes.py` (`classic_shadow.py`) | Drop shadow effect. |
| JarJar9SliceViewer | JarJar 9 Slice Viewer | `nodes/nine_slice_viewer_nodes.py` | Preview a 9-slice tiling from nine equal thirds. |

## Utils

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarListFiles | JarJar List Files | `nodes/list_utils_nodes.py` | List files in a folder. |
| JarJarFolderFilesByExt | JarJar: Folder Files by Extension | `nodes/list_utils_nodes.py` | List folder files filtered by extension. |
| JarJarTextList | JarJar Text List | `nodes/list_utils_nodes.py` | Build a text list. |
| JarJarCSVFileToList | JarJar CSV File To List | `nodes/list_utils_nodes.py` | Read CSV file into list. |
| JarJarListItem | JarJar List Item | `nodes/list_utils_nodes.py` | Pick item from list by index. |
| JarJarRangeIntLarge | JarJar Range Int Large | `nodes/list_utils_nodes.py` | Large-range int generator. |

## Text

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarSaveText | JarJar Save Text | `nodes/text_nodes.py` | Save string to text file. |

## 3D-Mesh

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarSaveGLB | JarJar Save GLB | `nodes/mesh_nodes.py` | Export TRIMESH to .glb file. |
| JarJarUVUnwrap | JarJar UV Unwrap | `nodes/mesh_nodes.py` | UV unwrap via Blender. |
| JarJarLoadMesh | JarJar: Load Mesh | `nodes/classic_nodes.py` (`classic_load_mesh.py`) | Load mesh/splat/SPZ file as TRIMESH, splats as vertex-colored points. |
| JarJarPreviewMesh | JarJar: Preview Mesh | `nodes/mesh_preview_nodes.py` | View TRIMESH/file in 3D viewport, passthrough. |
| JarJarFrameCamera | JarJar: Frame Camera on Mesh | `nodes/mesh_preview_nodes.py` | Build camera framing a TRIMESH. |
| JarJarPreviewMeshImage | JarJar: Preview Mesh (Image) | `nodes/mesh_preview_nodes.py` | Render shaded orthographic IMAGE views. |
| JarJarMeshRenderImage | JarJar: Render Mesh Image | `nodes/mesh_render_image_nodes.py` | Render a TRIMESH to an IMAGE. |
| JarJarOrientMesh | JarJar: Orient Mesh | `nodes/orient_mesh.py` | Rotate mesh about X/Y/Z degrees. |
| JarJarSplatToMesh | JarJar: Splat PLY to Textured Mesh | `nodes/splat_mesh_export_nodes.py` | Reconstruct textured mesh from splat PLY. |
| JarJarSplatToFilePath | JarJar: Splat to File + Path | `nodes/splat_path_nodes.py` | Write SPLAT to file, return path. |
| JarJarSubmit3D | Submit 3D to JarJar Foundry | `nodes/foundry_nodes.py` (`foundry_submit.py`) | Submit 3D file to Foundry service. |
| JarJarPushImage | JarJar Push Image | `nodes/meesa_assets_nodes.py` | Upload IMAGE to MeesaAssets API. |
| JarJarPushModel | JarJar Push Model | `nodes/meesa_assets_nodes.py` | Upload model file to MeesaAssets API. |
| JarJarPullImage | JarJar Pull Image | `nodes/meesa_assets_nodes.py` | Download image asset as IMAGE. |
| JarJarPushModel3D | JarJar Push Model 3D | `nodes/meesa_assets_nodes.py` | Upload File3D link to MeesaAssets API. |

## 3D-Splat

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarLoadSplatPly | JarJar: Load Splat PLY as Mesh | `nodes/splat_ply_nodes.py` | Load gaussian-splat PLY as textured TRIMESH. |
| JarJarPreviewSplatPly | JarJar: Preview Splat PLY | `nodes/splat_ply_preview_nodes.py` | Preview splat PLY in 3D viewport. |
| JarJarSplatCoverageViews | JarJar: Splat Coverage Views | `nodes/splat_coverage_nodes.py` | Plan cameras to 95% reachable surface coverage and render every view. |
| JarJarSplatAnchorTexture | JarJar: Splat Anchor Texture (front) | `nodes/splat_retexture_nodes.py` | Retexture splats from one front image. |
| JarJarSplatMultiviewTexture | JarJar: Splat Multiview Texture (orbit) | `nodes/splat_retexture_nodes.py` | Retexture splats from orbit views. |
| JarJarSplatBakeVertexTexture | JarJar: Splat Bake Mesh Texture | `nodes/splat_retexture_nodes.py` | Copy mesh vertex colors onto splats. |
| JarJarSplatFillLight | JarJar: Splat Fill Light | `nodes/splat_fill_nodes.py` | Lift dark splats via SH DC term. |
| JarJarUpscaleSplatsSubdivide | JarJar: Upscale Splats (Subdivide) | `nodes/splat_upscale_nodes.py` | Densify splats by subdivision. |
| JarJarUpscaleSplatsAdaptive | JarJar: Upscale Splats (Adaptive Detail) | `nodes/splat_upscale_nodes.py` | Densify splats adaptively by detail. |
| JarJarDownsampleSplatsTopK | JarJar: Downsample Splats (Top-K) | `nodes/splat_upscale_nodes.py` | Keep top-K splats by opacity. |
| JarJarDownsampleSplatsVoxel | JarJar: Downsample Splats (Voxel Merge) | `nodes/splat_upscale_nodes.py` | Merge splats per voxel. |
| JarJarSplatReconstructScore | JarJar: Splat Reconstruction Score | `nodes/splat_upscale_nodes.py` | Score splat render quality. |
| JarJarSplatEnhance | JarJar: Splat Enhance | `nodes/splat_upscale_nodes.py` | Enhance splat sharpness/detail. |

### JarJarSplatCoverageViews

Plan and render a multi-view set directly from a gaussian-splat PLY. Planned cameras are
**coverage-driven and arbitrary** — exterior orbit, surface-normal views of uncovered patches,
surface-targeted rings, and free-space interior cameras. There is no fixed camera path.

- `ply_path` — splat PLY, absolute or relative to the output folder.
- `target_coverage` — target fraction of **potentially visible** surface, default `0.95`. If the
  candidate ceiling is lower, the planner covers the ceiling and reports it.
- `max_views` — total views. If this is below the baseline count, the turntable is skipped and
  every view is chosen for coverage.
- `camera_mode` — `greedy` (coverage-first next-best-view) or `smart` (randomized camera groups,
  best group wins).
- `smart_groups` — smart mode: number of randomized groups to test (default `10`).
- `seed` — smart mode random seed.
- `initial_azimuths` — baseline turntable density; `0` disables the turntable and lets the planner
  choose every camera from coverage alone.
- `min_camera_distance` — minimum distance as a fraction of the bbox diagonal (default `0.70`).
  Keeps views object-framed; `0` allows inside/close-up cameras.
- `transparent` — output RGBA with a transparent background. The node renders over black,
  unpremultiplies by the splat coverage, and writes alpha. `Save Image` preserves it.
- `render_opacity_cutoff` — cull splats below this opacity from the **final render** (default
  `0.01`; raise to remove faint haze). The coverage audit still uses `min_opacity`.
- `splat_size` — multiplier on each projected Gaussian footprint. `1.0` = physical; `0.7–0.9` =
  smaller/crisper; above `1` = softer/fuller.
- `splat_sharpness` — bias overlapping splats toward the nearest one. `1.0` = physical blend;
  `2–4` = crisper texture; high values look hard.
- `voxel_size` — `0` = auto (bbox diagonal / 100).
- Outputs: `images` (IMAGE batch, one per selected view; RGB, or RGBA when `transparent` is on),
  `missed_images` (same views as a 10% ghost with global never-seen surface samples in red),
  `coverage_json` (coverage, camera `eye`/`target`, per-view gains), `view_count`,
  `final_coverage`.
- Every image is rendered with ComfyUI's anisotropic splat rasterizer (`Render Splat` core), not a
  point proxy.

Chest test: 17 views, **97.2% overall** and **100% of potentially visible voxels**; 8.1% earlier
"unreachable" was a candidate-set limit, not a physical one. Connect `images` to `Save Image` or
straight into your multi-view generator.

#### Camera placement

- **Baseline views** (when `initial_azimuths > 0`): 5 azimuths x 3 elevations
  (`-10, 15, 40` degrees), auto-framed at
  `distance = 0.5 * bbox_diagonal / tan(fov/2) * 1.15`, aimed at the bbox center. No roll and no
  per-view zoom; the FOV is fixed.
- **If `max_views` is below the baseline count**, the baseline is skipped entirely. All views are
  chosen by coverage.
- **Planned views** come from an arbitrary candidate pool:
  - exterior orbit (24 azimuths x 6 elevations),
  - surface-normal cameras aimed at uncovered voxels (both sides, several distances),
  - surface-targeted rings around uncovered clusters,
  - free-space interior cameras aimed at the nearest uncovered voxel.
- Each candidate is rendered through a depth pass and scored by **new surface voxels covered**.
  A greedy set cover picks the highest-gain camera, adds it, and repeats until the target or
  `max_views`.
- `min_camera_distance` is the minimum distance from a camera to its target, as a fraction of the
  bbox diagonal; `0` permits interior cameras. Because planned views target surface points, it does
  not guarantee whole-object framing — small values still allow close-ups. FOV and roll are fixed;
  cameras always look at their target.

With `max_views = 6` and `initial_azimuths = 5`, the baseline is skipped and the six cameras are
the six highest-coverage candidates — on the chest that reaches **96.4%** without a turntable at
the default `min_camera_distance = 0.7`, mostly as close-ups.

#### Smart mode

`camera_mode = smart` generates `smart_groups` randomized groups of `max_views` cameras. Each group
is built by randomized greedy selection from the arbitrary camera pool: at each step it randomly
picks among the highest-gain cameras, so every group explores a different set while still being
coverage-driven. Every group is scored by its union coverage; the best group is rendered.

Chest test, `max_views=6`, `smart_groups=10`, `seed=0`, `min_camera_distance=0.7`:

- group scores: 93.8%-95.5%
- best group: **95.5%**
- output: the six cameras from that group

At `min_camera_distance=1.0` the same search scores 94.5%-96.5%, best **96.5%**, versus greedy
**96.1%** — greedy already sits inside the smart distribution, so best-of-10 is a small refinement.
With only six cameras the planner prefers close-ups; coverage falls as cameras are pushed back
(96.4 / 96.1 / 83.7 / 71.9% at `min_camera_distance` 0.7 / 1.0 / 1.6 / 2.2). Raise the distance
for whole-object framing, or use more views.

## Rig

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarUnirig | JarJar UniRig Auto-Rig | `nodes/jarjar_unirig.py` | Auto-rig TRIMESH with UniRig. |

## Segment

| Key | Display | File | Purpose |
| --- | --- | --- | --- |
| JarJarAutoSegmentImage | JarJar Auto Segment Image | `nodes/jarjar_auto_segment_image.py` | Split image into sprite crops + masks. |

## Retired packs

Retired `ComfyUI-JarJarNodes`: all 10 keys now live in `nodes/classic_*.py` via `nodes/classic_nodes.py` (`JarJarIntToString`, `JarJarLoadMesh`, `JarJarPixelate`, `JarJarPaletteReduce`, `JarJarDither`, `JarJarOutline`, `JarJarBrightnessContrast`, `JarJarLoadImagesFromFolder`, `JarJarRemoveBackground`, `JarJarShadow`). `Orient` ported as `JarJarOrientMesh` (`nodes/orient_mesh.py`). `PreviewMesh` split into viewport (`JarJarPreviewMesh`) plus image (`JarJarPreviewMeshImage`, both in `nodes/mesh_preview_nodes.py`).

## Notes

* `JarJarLoadMesh` upgrade: loads meshes plus SPZ and splat PLY as vertex-colored TRIMESH (open3d path when available).
* `JarJarRemoveBackground` fix: outputs RGBA (alpha from threshold mask) instead of dropping alpha.

## Installation

Via ComfyUI Manager: search for "MeesaJarJar" and install. Or manual install:

```
cd ComfyUI/custom_nodes
git clone https://github.com/MeesaJarJar/ComfyUI-MeesaJarJar
```

Then install requirements (portable build: use the embedded python, e.g.
`ComfyUI_Portable/python_embeded/python.exe -m pip install -r requirements.txt`
run from `ComfyUI/custom_nodes/ComfyUI-MeesaJarJar/`):

```
pip install -r requirements.txt
```

Restart ComfyUI.

## License

Released into the public domain under the Unlicense — zero attribution required.
