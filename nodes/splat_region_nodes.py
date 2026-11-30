"""P0 splat region editing nodes: Select View, Select Region, Cut Region.

All three nodes live under ``JarJar/3D`` and never touch core ComfyUI. They
consume/produce the standard ``SPLAT`` type (B=1 only) and keep every SH band
through subset/merge.

Workflow (stock ComfyUI):
    Preview Splat PLY -> camera_info
    Select View (camera_info) -> image/alpha/camera_info/width/height/view_json
    MaskEditor on image -> mask
    Select Region (same camera, W, H, mask) -> region/remainder/overlay/info
    Cut Region -> remainder/collar/info
"""

import json
import logging
import math
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

import comfy.model_management
from comfy_api.latest import IO
from comfy_extras.nodes_gaussian_splat import _lookat_camera_info, _render_gaussian

try:  # imported as a module: nodes/ is on sys.path (smoke test, ad-hoc scripts)
    from splat_region_core import (
        bake_view_colors,
        bbox_of,
        camera_basis,
        centre_buffers,
        contact_sheet,
        cull_to_view,
        derived_counts,
        feather_alpha,
        grow_region,
        hex_to_rgb,
        hole_mask,
        knn_pca_normals,
        make_splat,
        mask_to_seed_ids,
        max_projected_radius,
        merge_splats,
        overlay_composite,
        parse_cameras_json,
        pca_frame,
        preserve_luminance,
        psnr_from_sums,
        region_cameras,
        rgb_to_sh_dc,
        sh_to_rgb,
        split_parents,
        subset_splat,
        complement_splat,
        splat_arrays,
    )
except ImportError:  # imported as part of the pack (`nodes.splat_region_nodes`)
    from .splat_region_core import (
        bake_view_colors,
        bbox_of,
        camera_basis,
        centre_buffers,
        contact_sheet,
        cull_to_view,
        derived_counts,
        feather_alpha,
        grow_region,
        hex_to_rgb,
        hole_mask,
        knn_pca_normals,
        make_splat,
        mask_to_seed_ids,
        max_projected_radius,
        merge_splats,
        overlay_composite,
        parse_cameras_json,
        pca_frame,
        preserve_luminance,
        psnr_from_sums,
        region_cameras,
        rgb_to_sh_dc,
        sh_to_rgb,
        split_parents,
        subset_splat,
        complement_splat,
        splat_arrays,
    )

log = logging.getLogger("jarjar")
_CAT = "JarJar/3D"
_RED = (0.95, 0.18, 0.12)
_DEPTH_TOL_FRAC = 0.01   # front-depth tolerance as a fraction of asset diagonal


# --------------------------------------------------------------------------- helpers
def _world(p):
    """Splat frame -> three.js world frame (the renderer's (x,-y,-z) map)."""
    return np.asarray(p, np.float32) * np.array([1.0, -1.0, -1.0], np.float32)


def _vec(v):
    return [float(x) for x in np.asarray(v).reshape(-1)]


def _camera_summary(camera_info):
    out = {}
    for k in ("position", "target", "quaternion", "fov", "zoom", "cameraType", "aspect"):
        if k in camera_info:
            out[k] = camera_info[k]
    return out


def _auto_front_camera(positions, fov, device):
    """Best-effort front view without a Load3D camera.

    The object is framed on its bbox. The view axis is the shorter horizontal
    bbox axis (a chest is wide and shallow, so its front faces the shallow
    axis); +X is chosen for the X axis and -Z for the Z axis, with a small
    elevation. Wire a Preview Splat PLY camera for full control.
    """
    pts = np.asarray(positions.detach().cpu().numpy(), np.float32)
    lo, hi, diag = bbox_of(pts)
    center_s = (lo + hi) * 0.5
    center_w = _world(center_s)
    ext = hi - lo
    if float(ext[0]) <= float(ext[2]):
        direction = np.array([1.0, 0.10, 0.0], np.float32)     # +X front
    else:
        direction = np.array([0.0, 0.10, -1.0], np.float32)    # -Z front
    direction /= max(float(np.linalg.norm(direction)), 1e-6)
    dist = (0.5 * max(diag, 1e-6)) / math.tan(math.radians(float(fov)) / 2.0) * 1.08
    eye = center_w + direction * dist
    return _lookat_camera_info(eye, center_w, float(fov), device)


def _render_rgb(positions, rgb, opacity, scale, rot, width, height, background, camera_info,
                sharpen=2.0):
    return _render_gaussian(positions, rgb, opacity, scale, rot, int(width), int(height),
                            1.0, background, camera_info, sharpen=float(sharpen))


def _mask_2d(mask, width, height):
    """ComfyUI MASK -> (H,W) numpy, validating the painted resolution."""
    if torch.is_tensor(mask):
        m = mask.detach().float().cpu().numpy()
    else:
        m = np.asarray(mask, np.float32)
    while m.ndim > 2 and m.shape[0] == 1:
        m = m[0]
    if m.ndim == 3 and m.shape[0] > 1:
        raise ValueError(f"mask batch must be 1, got {m.shape[0]} masks.")
    if m.ndim != 2:
        raise ValueError(f"mask must be 2D or (1,H,W), got {m.shape}")
    if m.shape != (int(height), int(width)):
        raise ValueError(
            f"mask is {m.shape[1]}x{m.shape[0]} but width/height are {int(width)}x{int(height)}. "
            "Paint the mask on the exact Select View output and pass the same width and height.")
    return np.ascontiguousarray(m, np.float32)


def _require_b1(splat, name):
    b = int(splat.positions.shape[0])
    if b != 1:
        raise ValueError(
            f"{name} supports batch size 1, got {b}. Split the batch (per-item node) first.")


def _image_batch(images):
    """ComfyUI IMAGE -> (B,H,W,3) float tensor (B is the view count)."""
    img = images if torch.is_tensor(images) else torch.as_tensor(images, dtype=torch.float32)
    img = img.float()
    if img.ndim == 3:
        img = img[None]
    if img.ndim != 4 or img.shape[-1] < 3:
        raise ValueError(f"images must be (B,H,W,3), got {tuple(img.shape)}")
    if img.shape[0] < 1:
        raise ValueError("images is empty; wire at least one target view")
    return img[..., :3].contiguous()


def _prepare_entries(cameras_json, images):
    """Parse cameras_json and validate it against the IMAGE batch size/resolution."""
    h, w = int(images.shape[1]), int(images.shape[2])
    entries = parse_cameras_json(cameras_json, w, h)
    if len(entries) != int(images.shape[0]):
        raise ValueError(
            f"cameras_json has {len(entries)} cameras but images has {int(images.shape[0])} "
            "frames; wire the matching Region Views outputs.")
    for i, e in enumerate(entries):
        if (int(e["width"]), int(e["height"])) != (w, h):
            raise ValueError(
                f"camera {i} renders at {e['width']}x{e['height']} but images are {w}x{h}; "
                "all camera entries must match the IMAGE batch resolution.")
    return entries


def _outward_normals(points_np, tree, union_np, center):
    """kNN PCA normals flipped to point away from ``center`` (per point)."""
    n = knn_pca_normals(points_np, tree, union_np, k=16)
    out = np.asarray(points_np, np.float32) - np.asarray(center, np.float32)
    flip = np.einsum("ij,ij->i", n, out) < 0.0
    n[flip] *= -1.0
    return n


def _radius_stats(r):
    """Projected-radius summary (px) from a torch/numpy vector."""
    a = r.detach().float().cpu().numpy() if torch.is_tensor(r) else np.asarray(r, np.float32)
    a = a.reshape(-1)
    if a.size == 0:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0.0,
                "zero_fraction": 0.0}
    return {
        "count": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
        "zero_fraction": float((a <= 1e-6).mean()),
    }


def _sample_stats(bake):
    """Visible-sample summary from a ``bake_view_colors`` result."""
    c = bake["counts"].detach().cpu().numpy().astype(np.int64)
    vals, freqs = np.unique(c, return_counts=True)
    return {
        "cameras": len(bake["per_camera"]),
        "visible_samples": int(c.sum()),
        "sampled_gaussians": int((c > 0).sum()),
        "unsampled_gaussians": int((c == 0).sum()),
        "sampled_fraction": float((c > 0).mean()) if c.size else 0.0,
        "mean_samples": float(c.mean()) if c.size else 0.0,
        "median_samples": float(np.median(c)) if c.size else 0.0,
        "max_samples": int(c.max()) if c.size else 0,
        "histogram": {str(int(v)): int(f) for v, f in zip(vals, freqs)},
        "per_camera": bake["per_camera"],
    }


def _finite(value, default=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


# --------------------------------------------------------------------------- Select View
class JarJarSplatSelectView(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatSelectView",
            display_name="JarJar: Splat Select View",
            category=_CAT,
            description=(
                "Render the exact view you will paint for region selection. Outputs the RGB "
                "image (open it in MaskEditor), the splat coverage mask, the camera used "
                "(passthrough or auto-framed), and its width/height. Feed the same camera and "
                "size to Splat Select Region."),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Load3DCamera.Input(
                    "camera_info", optional=True,
                    tooltip="Camera from Preview Splat PLY / Load3D. Empty = auto-frame a front view."),
                IO.Int.Input("width", default=1024, min=256, max=2048, step=8),
                IO.Int.Input("height", default=1024, min=256, max=2048, step=8),
                IO.Float.Input("fov", default=45.0, min=10.0, max=100.0, step=1.0,
                               tooltip="Only used when auto-framing (no camera_info)."),
                IO.Color.Input("background", default="#202020"),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.Mask.Output(display_name="alpha"),
                IO.Load3DCamera.Output(display_name="camera_info"),
                IO.Int.Output(display_name="width"),
                IO.Int.Output(display_name="height"),
                IO.String.Output(display_name="view_json"),
            ],
        )

    @classmethod
    def execute(cls, splat, camera_info=None, width=1024, height=1024, fov=45.0,
                background="#202020") -> IO.NodeOutput:
        b = int(splat.positions.shape[0])
        if b != 1:
            raise ValueError(
                f"JarJarSplatSelectView supports batch size 1, got {b}. Split the batch first.")
        width, height = int(width), int(height)
        dev = comfy.model_management.get_torch_device()
        pos, scl, rot, op, sh, _counts, n = splat_arrays(splat)
        if n == 0:
            raise ValueError("JarJarSplatSelectView got an empty splat.")

        auto = camera_info is None
        if auto:
            camera_info = _auto_front_camera(pos, float(fov), dev)
        cam = dict(camera_info)

        rgb = sh_to_rgb(sh)
        bg = hex_to_rgb(background)
        img, mask = _render_rgb(pos, rgb, op, scl, rot, width, height, bg, cam, sharpen=2.0)

        lo, hi, diag = bbox_of(pos.detach().cpu().numpy())
        basis = camera_basis(cam, torch.device("cpu"))
        view = {
            "width": width,
            "height": height,
            "auto_framed": auto,
            "fov": float(cam.get("fov", fov) or 0) or float(fov),
            "camera_info": _camera_summary(cam),
            "eye_splat": _vec(basis["eye"]),
            "bbox_min_splat": _vec(lo),
            "bbox_max_splat": _vec(hi),
            "diagonal": diag,
            "splat_count": n,
            "background": background,
        }
        log.info("Splat Select View: %dx%d, %d splats, auto=%s", width, height, n, auto)
        return IO.NodeOutput(img.float()[None], mask.float()[None], cam, width, height,
                             json.dumps(view, indent=2))


# --------------------------------------------------------------------------- Select Region
class JarJarSplatSelectRegion(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatSelectRegion",
            display_name="JarJar: Splat Select Region",
            category=_CAT,
            description=(
                "Turn a mask painted on the Select View image into a 3D gaussian region. "
                "Projects centres with the renderer's exact camera math, builds a centre-pixel "
                "depth/ID buffer, seeds from the mask and grows a connected region with a "
                "KD-tree (optional colour gate). Outputs region, complement, a ghost+red "
                "overlay for checking bleed, and JSON info."),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Load3DCamera.Input("camera_info"),
                IO.Mask.Input("mask", tooltip="Painted at exactly width x height."),
                IO.Int.Input("width", default=1024, min=256, max=2048, step=8),
                IO.Int.Input("height", default=1024, min=256, max=2048, step=8),
                IO.Float.Input("grow_radius", default=0.02, min=0.0, max=0.25, step=0.001,
                               tooltip="Growth distance from the painted seeds, as a fraction of the asset "
                                       "bbox diagonal. Growth follows connected neighbours inside that ball."),
                IO.Int.Input("grow_px", default=2, min=0, max=32, step=1,
                             tooltip="Dilate the painted mask by this many pixels before ID lookup."),
                IO.Float.Input("color_affinity", default=0.35, min=0.0, max=1.0, step=0.01,
                               tooltip="Max normalized RGB distance from the seed mean colour. 0 disables gating."),
                IO.Int.Input("max_count", default=40000, min=100, max=500000, step=100),
                IO.Boolean.Input("include_hidden", default=False,
                                 tooltip="Off: only splats on the front-most surface seed the region."),
            ],
            outputs=[
                IO.Splat.Output(display_name="region"),
                IO.Splat.Output(display_name="remainder"),
                IO.Image.Output(display_name="overlay"),
                IO.String.Output(display_name="info"),
                IO.Int.Output(display_name="count"),
            ],
        )

    @classmethod
    def execute(cls, splat, camera_info, mask, width=1024, height=1024, grow_radius=0.02,
                grow_px=2, color_affinity=0.35, max_count=40000,
                include_hidden=False) -> IO.NodeOutput:
        t_all = time.perf_counter()
        b = int(splat.positions.shape[0])
        if b != 1:
            raise ValueError(
                f"JarJarSplatSelectRegion supports batch size 1, got {b}. Split the batch first.")
        width, height = int(width), int(height)
        m = _mask_2d(mask, width, height)
        if not (m > 0.5).any():
            raise ValueError("The mask is empty; paint the region to select.")
        dev = comfy.model_management.get_torch_device()
        pos, scl, rot, op, sh, _counts, n = splat_arrays(splat)
        if n == 0:
            raise ValueError("JarJarSplatSelectRegion got an empty splat.")
        pos_np = pos.detach().cpu().numpy().astype(np.float32)
        colour_np = sh_to_rgb(sh).detach().cpu().numpy().astype(np.float32)
        lo, hi, diag = bbox_of(pos_np)
        diagonal = max(diag, 1e-6)

        # 1-2. centre-pixel depth/ID buffers with the renderer's camera math.
        t0 = time.perf_counter()
        bufs = centre_buffers(pos, camera_info, width, height, device=dev, propagate_px=2)
        t_project = time.perf_counter() - t0

        # 3-4. seed ids under the dilated mask, front-most only.
        t0 = time.perf_counter()
        seeds, seed_stats = mask_to_seed_ids(
            m, bufs, include_hidden=bool(include_hidden),
            depth_tol=_DEPTH_TOL_FRAC * diagonal, grow_px=int(grow_px))
        t_seeds = time.perf_counter() - t0
        if seeds.size == 0:
            raise ValueError(
                "No visible gaussian centres fall under the mask. Check width/height match the "
                "Select View render, or enable include_hidden for back-face splats.")
        log.info("Splat Select Region: %d mask px -> %d visible seeds", seed_stats["mask_px"], seeds.size)

        # 5. 3D BFS growth with optional colour gating.
        t0 = time.perf_counter()
        radius_world = float(grow_radius) * diagonal
        indices, grow_stats = grow_region(
            pos_np, colour_np, seeds, radius=radius_world,
            color_affinity=float(color_affinity), max_count=int(max_count))
        t_grow = time.perf_counter() - t0

        # 6. PCA frame + normals (k=16 neighbour PCA, coverage-node idea).
        t0 = time.perf_counter()
        tree = cKDTree(pos_np.astype(np.float64))
        normals = knn_pca_normals(pos_np[indices], tree, pos_np, k=16)
        basis = camera_basis(camera_info, dev)
        view_dir_np = (basis["eye"] - torch.as_tensor(
            pos_np[indices].mean(0), device=basis["eye"].device, dtype=torch.float32))
        frame = pca_frame(pos_np[indices], normals=normals,
                          view_dir=view_dir_np.detach().cpu().numpy())
        t_frame = time.perf_counter() - t0

        # 7. region / remainder SPLATs (all SH bands preserved) + overlay.
        region = subset_splat(splat, indices)
        remainder = complement_splat(splat, indices)

        t0 = time.perf_counter()
        bg = hex_to_rgb("#202020")
        full_img, _ = _render_rgb(pos, sh_to_rgb(sh), op, scl, rot, width, height,
                                  bg, camera_info, sharpen=2.0)
        rpos, rscl, rrot, rop, _rsh, _rc, rn = splat_arrays(region)
        red = torch.tensor(_RED, dtype=torch.float32, device=rpos.device).expand(rn, 3)
        red_img, _ = _render_rgb(rpos, red, rop, rscl, rrot, width, height,
                                 (0.0, 0.0, 0.0), camera_info, sharpen=1.0)
        overlay = overlay_composite(full_img.float(), red_img.float())
        t_render = time.perf_counter() - t0

        total = time.perf_counter() - t_all
        frame_world = {
            "center": _vec(_world(frame["center"])),
            "normal": _vec(_world(frame["normal"])),
        }
        info = {
            "counts": {
                "total": n,
                "seeds": int(seeds.size),
                "region": int(len(indices)),
                "remainder": int(derived_counts(remainder)[0]),
            },
            "bbox": {
                "min": _vec(frame["bbox_min"]),
                "max": _vec(frame["bbox_max"]),
                "diagonal": float(frame["bbox_diag"]),
                "fraction_of_asset": float(frame["bbox_diag"] / diagonal),
                "min_world": _vec(_world(frame["bbox_min"])),
                "max_world": _vec(_world(frame["bbox_max"])),
            },
            "center": _vec(frame["center"]),
            "normal": _vec(frame["normal"]),
            "radius": float(frame["radius"]),
            "center_world": frame_world["center"],
            "normal_world": frame_world["normal"],
            "frame": "splat",
            "seed_pixels": int(seed_stats.get("mask_px", 0)),
            "seeds_occluded": int(seed_stats.get("seeds_occluded", 0)),
            "asset": {"bbox_diag": float(diagonal),
                      "bbox_min": _vec(lo), "bbox_max": _vec(hi)},
            "params": {
                "grow_radius": float(grow_radius),
                "grow_radius_world": float(radius_world),
                "grow_px": int(grow_px),
                "color_affinity": float(color_affinity),
                "max_count": int(max_count),
                "include_hidden": bool(include_hidden),
                "depth_tolerance": float(_DEPTH_TOL_FRAC * diagonal),
                "width": width, "height": height,
            },
            "growth": grow_stats,
            "camera": _camera_summary(camera_info),
            "timings_s": {
                "project_buffers": round(t_project, 4),
                "seeds": round(t_seeds, 4),
                "grow": round(t_grow, 4),
                "frame": round(t_frame, 4),
                "overlay": round(t_render, 4),
                "total": round(total, 4),
            },
        }
        log.info("Splat Select Region: %d splats in %.2f s (grow %.2f s)",
                 len(indices), total, t_grow)
        return IO.NodeOutput(region, remainder, overlay.float()[None], json.dumps(info, indent=2),
                             int(len(indices)))


# --------------------------------------------------------------------------- Cut Region
class JarJarSplatCutRegion(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatCutRegion",
            display_name="JarJar: Splat Cut Region",
            category=_CAT,
            description=(
                "Cut the selected region out of the remainder. Every remainder gaussian within "
                "margin (fraction of the asset diagonal) of a region point is removed; the band "
                "(margin, margin+collar] is returned as the collar and stays in the remainder. "
                "Info carries the hole centre/normal/radius/bbox for later fitting."),
            inputs=[
                IO.Splat.Input("region"),
                IO.Splat.Input("remainder"),
                IO.Float.Input("margin", default=0.01, min=0.0, max=0.1, step=0.001,
                               tooltip="Extra removal distance as a fraction of the asset bbox diagonal."),
                IO.Float.Input("collar", default=0.02, min=0.0, max=0.2, step=0.001,
                               tooltip="Collar band width beyond the margin, same units."),
            ],
            outputs=[
                IO.Splat.Output(display_name="remainder"),
                IO.Splat.Output(display_name="collar"),
                IO.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, region, remainder, margin=0.01, collar=0.02) -> IO.NodeOutput:
        t_all = time.perf_counter()
        if int(region.positions.shape[0]) != 1 or int(remainder.positions.shape[0]) != 1:
            raise ValueError("JarJarSplatCutRegion supports batch size 1 only.")
        rpos, _rs, _rr, _ro, _rsh, _rc, rn = splat_arrays(region)
        rmpos, _ms, _mr, _mo, _msh, _mc, mn = splat_arrays(remainder)
        if rn == 0:
            raise ValueError("JarJarSplatCutRegion got an empty region; select a region first.")
        if mn == 0:
            raise ValueError("JarJarSplatCutRegion got an empty remainder.")

        t0 = time.perf_counter()
        rp = rpos.detach().cpu().numpy().astype(np.float64)
        mp = rmpos.detach().cpu().numpy().astype(np.float64)
        allp = np.concatenate([rp, mp], 0)
        lo, hi, diag = bbox_of(allp)
        diagonal = max(diag, 1e-6)
        margin_w = float(margin) * diagonal
        collar_w = float(collar) * diagonal

        rtree = cKDTree(rp)
        dist, _ = rtree.query(mp, k=1, workers=-1)
        removed = dist <= margin_w
        band = (dist > margin_w) & (dist <= margin_w + collar_w + 1e-9)
        kept = ~removed

        new_remainder = subset_splat(remainder, np.flatnonzero(kept))
        collar_splat = subset_splat(remainder, np.flatnonzero(band))

        # hole frame from the removed region (world + splat frames reported)
        tree = cKDTree(allp)
        normals = knn_pca_normals(rp.astype(np.float32), tree, allp.astype(np.float32), k=16)
        asset_center = (lo + hi) * 0.5
        frame = pca_frame(rp.astype(np.float32), normals=normals, outward_from=asset_center)
        t_cut = time.perf_counter() - t0

        total = time.perf_counter() - t_all
        info = {
            "counts": {
                "region": rn,
                "remainder_before": mn,
                "removed": int(removed.sum()),
                "remainder": int(kept.sum()),
                "collar": int(band.sum()),
            },
            "hole": {
                "center": _vec(frame["center"]),
                "normal": _vec(frame["normal"]),
                "radius": float(frame["radius"]),
                "bbox_min": _vec(frame["bbox_min"]),
                "bbox_max": _vec(frame["bbox_max"]),
                "bbox_diag": float(frame["bbox_diag"]),
                "center_world": _vec(_world(frame["center"])),
                "normal_world": _vec(_world(frame["normal"])),
                "frame": "splat",
            },
            "asset": {"bbox_min": _vec(lo), "bbox_max": _vec(hi), "bbox_diag": float(diagonal)},
            "margin": float(margin),
            "collar": float(collar),
            "margin_world": float(margin_w),
            "collar_world": float(collar_w),
            "collar_in_remainder": True,
            "timings_s": {"cut": round(t_cut, 4), "total": round(total, 4)},
        }
        log.info("Splat Cut Region: removed %d, collar %d, remainder %d in %.3f s",
                 int(removed.sum()), int(band.sum()), int(kept.sum()), t_cut)
        return IO.NodeOutput(new_remainder, collar_splat, json.dumps(info, indent=2))


# --------------------------------------------------------------------------- Region Views
class JarJarSplatRegionViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatRegionViews",
            display_name="JarJar: Splat Region Views",
            category=_CAT,
            description=(
                "Region-centric views for inpainting/retexture. Frames the region with a PCA frame "
                "(centre + normal + radius), places cameras on a hemisphere at 1.4x..2.2x the "
                "region radius plus two wider 3x context views (count includes them), renders the "
                "cut remainder as the RGB plate, and marks the removed region / empty hole with a "
                "dilated mask. Depth and normal renders of the full splat keep the old shape as a "
                "ControlNet prior. Feed cameras_json to Region Retexture, Texel Split or Bake "
                "Arbitrary Views."),
            inputs=[
                IO.Splat.Input("splat", tooltip="Usually the cut remainder (the region is absent)."),
                IO.Splat.Input("region", tooltip="Framing only: centre, normal and radius come from it."),
                IO.Int.Input("count", default=8, min=4, max=24, step=1,
                             tooltip="Total views, including the two wider context views."),
                IO.Int.Input("resolution", default=768, min=256, max=1536, step=8),
                IO.Float.Input("fov", default=40.0, min=10.0, max=90.0, step=1.0),
                IO.Float.Input("margin", default=0.35, min=0.05, max=1.0, step=0.01,
                               tooltip="Framing margin: scales orbit distances by 1+margin."),
                IO.Int.Input("seed", default=0, min=0, max=2147483647, step=1,
                             tooltip="Deterministic azimuth/elevation/distance jitter."),
                IO.Color.Input("background", default="#808080"),
            ],
            outputs=[
                IO.Image.Output(display_name="images"),
                IO.Mask.Output(display_name="masks"),
                IO.Image.Output(display_name="depths"),
                IO.Image.Output(display_name="normals"),
                IO.String.Output(display_name="cameras_json"),
                IO.Image.Output(display_name="contact_sheet"),
            ],
        )

    @classmethod
    def execute(cls, splat, region, count=8, resolution=768, fov=40.0, margin=0.35,
                seed=0, background="#808080") -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(splat, "JarJarSplatRegionViews splat")
        _require_b1(region, "JarJarSplatRegionViews region")
        res = int(resolution)
        count = int(count)
        dev = comfy.model_management.get_torch_device()
        spos, sscl, srot, sop, ssh, _sc, sn = splat_arrays(splat)
        rpos, rscl, rrot, rop, rsh, _rc, rn = splat_arrays(region)
        if rn == 0:
            raise ValueError("JarJarSplatRegionViews got an empty region; select a region first.")
        if sn == 0:
            raise ValueError("JarJarSplatRegionViews got an empty splat (cut remainder).")

        t0 = time.perf_counter()
        s_np = spos.detach().cpu().numpy().astype(np.float32)
        r_np = rpos.detach().cpu().numpy().astype(np.float32)
        union_np = np.concatenate([r_np, s_np], 0)
        lo, hi, diag = bbox_of(union_np)
        centre = (lo + hi) * 0.5
        tree = cKDTree(union_np.astype(np.float64))
        normals = _outward_normals(r_np, tree, union_np, centre)
        frame = pca_frame(r_np, normals=normals, outward_from=centre)
        cams = region_cameras(frame, count=count, fov=float(fov),
                              margin=float(margin), seed=int(seed))
        t_frame = time.perf_counter() - t0

        # full splat (region + cut remainder) for the depth/normal priors
        fpos = torch.cat([rpos, spos], 0).to(dev)
        fscl = torch.cat([rscl, sscl], 0).to(dev)
        frot = torch.cat([rrot, srot], 0).to(dev)
        fop = torch.cat([rop, sop], 0).to(dev)
        frgb = torch.cat([sh_to_rgb(rsh), sh_to_rgb(ssh)], 0).to(dev)
        rpos_d, rscl_d, rrot_d, rop_d = (a.to(dev) for a in (rpos, rscl, rrot, rop))
        rrgb_d = sh_to_rgb(rsh).to(dev)
        spos_d, sscl_d, srot_d, sop_d = (a.to(dev) for a in (spos, sscl, srot, sop))
        srgb_d = sh_to_rgb(ssh).to(dev)
        bg = hex_to_rgb(background)

        t0 = time.perf_counter()
        images, masks, depths, normals_out = [], [], [], []
        for entry in cams:
            cam = entry["camera_info"]
            si = cull_to_view(spos_d, cam, res, res, device=dev)
            img, rem_alpha = _render_gaussian(
                spos_d[si], srgb_d[si], sop_d[si].reshape(-1), sscl_d[si], srot_d[si],
                res, res, 1.0, bg, cam, sharpen=2.0)
            fi = cull_to_view(fpos, cam, res, res, device=dev)
            dep, full_alpha = _render_gaussian(
                fpos[fi], frgb[fi], fop[fi].reshape(-1), fscl[fi], frot[fi],
                res, res, 1.0, (0.0, 0.0, 0.0), cam, sharpen=2.0, render_style="depth")
            nrm, _n_alpha = _render_gaussian(
                fpos[fi], frgb[fi], fop[fi].reshape(-1), fscl[fi], frot[fi],
                res, res, 1.0, (0.0, 0.0, 0.0), cam, sharpen=2.0, render_style="normal")
            ri = cull_to_view(rpos_d, cam, res, res, device=dev)
            _rimg, region_alpha = _render_gaussian(
                rpos_d[ri], rrgb_d[ri], rop_d[ri].reshape(-1), rscl_d[ri], rrot_d[ri],
                res, res, 1.0, (0.0, 0.0, 0.0), cam, sharpen=2.0, render_style="depth")
            m = hole_mask(full_alpha, rem_alpha, dilate_px=3, region_alpha=region_alpha)
            images.append(img.float().cpu())
            masks.append(torch.from_numpy(m))
            depths.append(dep.float().cpu())
            normals_out.append(nrm.float().cpu())
        t_render = time.perf_counter() - t0

        imgs = torch.stack(images, 0).clamp(0.0, 1.0)
        msks = torch.stack(masks, 0).clamp(0.0, 1.0)
        deps = torch.stack(depths, 0).clamp(0.0, 1.0)
        nrms = torch.stack(normals_out, 0).clamp(0.0, 1.0)
        sheet = contact_sheet(imgs, msks, cols=3)

        payload = [{"camera_info": c["camera_info"], "width": res, "height": res}
                   for c in cams]
        total = time.perf_counter() - t_all
        log.info("Splat Region Views: %d views at %d px, region %d, splat %d, %.2f s "
                 "(frame %.2f, render %.2f)",
                 len(cams), res, rn, sn, total, t_frame, t_render)
        return IO.NodeOutput(imgs, msks, deps, nrms, json.dumps(payload, indent=2),
                             sheet[None].float())


# --------------------------------------------------------------------------- Region Retexture
class JarJarSplatRegionRetexture(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatRegionRetexture",
            display_name="JarJar: Splat Region Retexture",
            category=_CAT,
            description=(
                "Bake generated views onto the region only. Projects every region gaussian into "
                "each camera with the P0 projection, depth-tests against region+remainder, "
                "bilinear-samples the image and accumulates a facing- and inverse-depth-weighted "
                "mean linear RGB, converted to SH DC (bands above 0 untouched). A KD-tree feather "
                "blends old/new DC near the remainder, strength scales the blend, and "
                "preserve_light transfers the old low-frequency luminance onto the new chroma. "
                "The remainder is copied bit-identically."),
            inputs=[
                IO.Splat.Input("region"),
                IO.Splat.Input("remainder"),
                IO.Image.Input("images", tooltip="Target RGB views, one per camera entry."),
                IO.String.Input("cameras_json", tooltip="From Splat Region Views (or coverage_json)."),
                IO.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01),
                IO.Float.Input("feather", default=0.02, min=0.0, max=0.2, step=0.001,
                               tooltip="Feather width as a fraction of the asset bbox diagonal."),
                IO.Boolean.Input("preserve_light", default=True,
                                 tooltip="Keep the old low-frequency luminance; replace chroma only."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(cls, region, remainder, images, cameras_json, strength=1.0, feather=0.02,
                preserve_light=True) -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(region, "JarJarSplatRegionRetexture region")
        _require_b1(remainder, "JarJarSplatRegionRetexture remainder")
        rpos, rscl, rrot, rop, rsh, _rc, rn = splat_arrays(region)
        mpos, _mscl, _mrot, _mop, _msh, _mc, mn = splat_arrays(remainder)
        if rn == 0:
            raise ValueError("JarJarSplatRegionRetexture got an empty region; select a region first.")
        imgs = _image_batch(images)
        entries = _prepare_entries(cameras_json, imgs)
        dev = comfy.model_management.get_torch_device()

        t0 = time.perf_counter()
        r_np = rpos.detach().cpu().numpy().astype(np.float32)
        m_np = mpos.detach().cpu().numpy().astype(np.float32)
        union_np = np.concatenate([r_np, m_np], 0) if mn else r_np.copy()
        lo, hi, diag = bbox_of(union_np)
        diagonal = max(float(diag), 1e-6)
        centre = (lo + hi) * 0.5
        tree = cKDTree(union_np.astype(np.float64))
        normals_np = _outward_normals(r_np, tree, union_np, centre)
        tol = _DEPTH_TOL_FRAC * diagonal
        union_d = torch.as_tensor(union_np, dtype=torch.float32, device=dev)
        normals_d = torch.as_tensor(normals_np, dtype=torch.float32, device=dev)
        t_prep = time.perf_counter() - t0

        t0 = time.perf_counter()
        bake = bake_view_colors(rpos.to(dev), entries, imgs, union_d, dev,
                                normals=normals_d, tol=tol)
        t_bake = time.perf_counter() - t0

        t0 = time.perf_counter()
        rsh_d = rsh.to(dev)
        old_rgb = sh_to_rgb(rsh_d)
        sampled = (bake["counts"] > 0)[:, None]
        new_rgb = torch.where(sampled, bake["rgb"], old_rgb)
        pl_info = {"mode": "disabled"}
        if bool(preserve_light):
            new_rgb, pl_info = preserve_luminance(old_rgb, new_rgb, r_np, k=12)
        dc_old = rsh_d[:, 0, :]
        dc_new = rgb_to_sh_dc(new_rgb.clamp(0.0, 1.0))
        feather_w = float(feather) * diagonal
        alpha_np = feather_alpha(r_np, m_np, feather_w)
        alpha = torch.as_tensor(alpha_np, dtype=torch.float32, device=dev)
        blend = alpha * float(strength)
        sh_new = rsh_d.clone()
        sh_new[:, 0, :] = dc_old + (dc_new - dc_old) * blend[:, None]
        t_colour = time.perf_counter() - t0

        t0 = time.perf_counter()
        region_new = make_splat(rpos.to(dev), rscl.to(dev), rrot.to(dev), rop.to(dev),
                                sh_new, region)
        merged = merge_splats(remainder, region_new)
        t_merge = time.perf_counter() - t0

        blend_sum = float(blend.sum())
        mean_delta = (float(((new_rgb - old_rgb).abs() * blend[:, None]).sum())
                      / max(blend_sum * 3.0, 1e-8))
        stats = {
            "node": "JarJarSplatRegionRetexture",
            "params": {"strength": float(strength), "feather": float(feather),
                       "feather_world": feather_w, "preserve_light": bool(preserve_light),
                       "depth_tolerance": tol, "cameras": len(entries)},
            "counts": {
                "region": rn, "remainder": mn,
                "merged": derived_counts(merged)[0],
                "sh_bands": int(sh_new.shape[1]),
                "layout": "remainder rows first, then region",
            },
            "sampling": _sample_stats(bake),
            "colour": {
                "psnr_old_vs_views_db": _finite(psnr_from_sums(old_rgb, bake)),
                "psnr_new_vs_views_db": _finite(psnr_from_sums(new_rgb, bake)),
                "mean_abs_rgb_delta_all": float((new_rgb - old_rgb).abs().mean()),
                "mean_abs_rgb_delta_blended": mean_delta,
                "mean_abs_sh_dc_delta": float(
                    (sh_new[:, 0, :] - rsh_d[:, 0, :]).abs().mean()),
                "changed_fraction": float((blend > 1e-4).float().mean()),
            },
            "feather": {
                "alpha_mean": float(alpha.mean()),
                "alpha_zero_fraction": float((alpha <= 1e-4).float().mean()),
                "alpha_one_fraction": float((alpha >= 1.0 - 1e-4).float().mean()),
            },
            "preserve_light": pl_info,
            "runtime_s": {
                "prepare": round(t_prep, 4), "sample_bake": round(t_bake, 4),
                "colour_feather": round(t_colour, 4), "merge": round(t_merge, 4),
                "total": round(time.perf_counter() - t_all, 4),
            },
        }
        log.info("Splat Region Retexture: %d region -> %d merged, %.2f s (sample %.2f s)",
                 rn, derived_counts(merged)[0], time.perf_counter() - t_all, t_bake)
        return IO.NodeOutput(merged, json.dumps(stats, indent=2))


# --------------------------------------------------------------------------- Texel Split
class JarJarSplatTexelSplit(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatTexelSplit",
            display_name="JarJar: Splat Texel Split",
            category=_CAT,
            description=(
                "Densify the region to a target on-screen texel size. Computes each gaussian's "
                "max projected radius over the cameras, picks k = ceil((r/target_px)^2) capped by "
                "max_children, and splits it into the matching cube grid (2x2x2 for 8, 3x3x3 for "
                "27) on its local covariance axes with scale/cbrt(children). Child SH DC can be "
                "sampled from the views (parent colour as fallback); bands above 0 are preserved. "
                "The remainder is copied bit-identically."),
            inputs=[
                IO.Splat.Input("region"),
                IO.Splat.Input("remainder"),
                IO.Image.Input("images", tooltip="Target RGB views, one per camera entry."),
                IO.String.Input("cameras_json"),
                IO.Float.Input("target_px", default=3.0, min=1.0, max=16.0, step=0.1,
                               tooltip="Target maximum projected radius per child, in pixels."),
                IO.Int.Input("max_children", default=8, min=2, max=27, step=1,
                             tooltip="Cap per gaussian. 8 -> 2x2x2, 27 -> 3x3x3 grids; values "
                                     "between use the largest cube that fits (below 8 = no split)."),
                IO.Boolean.Input("color_from_views", default=True,
                                 tooltip="Sample each child's SH DC from the target views."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(cls, region, remainder, images, cameras_json, target_px=3.0,
                max_children=8, color_from_views=True) -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(region, "JarJarSplatTexelSplit region")
        _require_b1(remainder, "JarJarSplatTexelSplit remainder")
        rpos, rscl, rrot, rop, rsh, _rc, rn = splat_arrays(region)
        mpos, _mscl, _mrot, _mop, _msh, _mc, mn = splat_arrays(remainder)
        if rn == 0:
            raise ValueError("JarJarSplatTexelSplit got an empty region; select a region first.")
        imgs = _image_batch(images)
        entries = _prepare_entries(cameras_json, imgs)
        dev = comfy.model_management.get_torch_device()

        t0 = time.perf_counter()
        r_np = rpos.detach().cpu().numpy().astype(np.float32)
        m_np = mpos.detach().cpu().numpy().astype(np.float32)
        union_np = np.concatenate([r_np, m_np], 0) if mn else r_np.copy()
        lo, hi, diag = bbox_of(union_np)
        centre = (lo + hi) * 0.5
        tree = cKDTree(union_np.astype(np.float64))
        normals_np = _outward_normals(r_np, tree, union_np, centre)
        tol = _DEPTH_TOL_FRAC * max(float(diag), 1e-6)
        union_d = torch.as_tensor(union_np, dtype=torch.float32, device=dev)
        normals_d = torch.as_tensor(normals_np, dtype=torch.float32, device=dev)
        t_prep = time.perf_counter() - t0

        t0 = time.perf_counter()
        r_before = max_projected_radius(rpos.to(dev), rscl.to(dev), entries, dev)
        split = split_parents(rpos.to(dev), rscl.to(dev), rrot.to(dev), rop.to(dev),
                              rsh.to(dev), r_before, target_px=float(target_px),
                              max_children=int(max_children), opacity_mode="preserve")
        t_split = time.perf_counter() - t0

        child_n = int(split["positions"].shape[0])
        rsh_child = split["sh"].clone()
        r_after = max_projected_radius(split["positions"], split["scales"], entries, dev)
        bake = None
        colour_stats = {"color_from_views": bool(color_from_views), "sampled_fraction": 0.0}
        t_sample = 0.0
        if bool(color_from_views) and child_n > 0:
            t0 = time.perf_counter()
            parent_rgb = sh_to_rgb(rsh.to(dev))[split["parent"]]
            parent_nrm = normals_d[split["parent"]]
            bake = bake_view_colors(split["positions"], entries, imgs, union_d, dev,
                                   normals=parent_nrm, tol=tol)
            child_rgb = torch.where((bake["counts"] > 0)[:, None], bake["rgb"], parent_rgb)
            rsh_child[:, 0, :] = rgb_to_sh_dc(child_rgb.clamp(0.0, 1.0))
            t_sample = time.perf_counter() - t0
            colour_stats = {
                "color_from_views": True,
                "sampled_fraction": bake["sampled_fraction"],
                "psnr_parent_vs_views_db": _finite(psnr_from_sums(parent_rgb, bake)),
                "psnr_child_vs_views_db": _finite(psnr_from_sums(child_rgb, bake)),
            }

        t0 = time.perf_counter()
        child_splat = make_splat(split["positions"], split["scales"], split["rotations"],
                                 split["opacities"], rsh_child, region)
        merged = merge_splats(remainder, child_splat)
        t_merge = time.perf_counter() - t0

        grids = split["grid"].detach().cpu().numpy()
        vals, freqs = np.unique(grids, return_counts=True)
        stats = {
            "node": "JarJarSplatTexelSplit",
            "params": {"target_px": float(target_px), "max_children": int(max_children),
                       "color_from_views": bool(color_from_views),
                       "depth_tolerance": tol, "cameras": len(entries)},
            "counts": {
                "region_in": rn, "remainder": mn, "children": child_n,
                "merged": derived_counts(merged)[0],
                "growth": float(child_n / max(rn, 1)),
                "grid_children": {str(int(v)): int(f) for v, f in zip(vals, freqs)},
                "split_parents": int((split["parent"][split["grid"] > 1]).unique().numel())
                if child_n else 0,
                "opacity_mode": "alpha_preserving 1-(1-a)^(1/n)",
                "sh_bands": int(rsh_child.shape[1]),
                "layout": "remainder rows first, then children",
            },
            "radius_px": {
                "before": _radius_stats(r_before), "after": _radius_stats(r_after),
                "mean_ratio": (float(r_after.mean() / max(float(r_before.mean()), 1e-6))
                               if child_n else 1.0),
                "target_px": float(target_px),
            },
            "colour": colour_stats,
            "runtime_s": {
                "prepare": round(t_prep, 4), "radius_split": round(t_split, 4),
                "sample_children": round(t_sample, 4), "merge": round(t_merge, 4),
                "total": round(time.perf_counter() - t_all, 4),
            },
        }
        log.info("Splat Texel Split: %d -> %d children (merged %d), %.2f s",
                 rn, child_n, derived_counts(merged)[0], time.perf_counter() - t_all)
        return IO.NodeOutput(merged, json.dumps(stats, indent=2))


# --------------------------------------------------------------------------- Bake Arbitrary Views
class JarJarSplatBakeArbitraryViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatBakeArbitraryViews",
            display_name="JarJar: Splat Bake Arbitrary Views",
            category=_CAT,
            description=(
                "Whole-model retexture from arbitrary cameras (Region Views, coverage_json or any "
                "camera list). Same vectorized P0-projection bake as Region Retexture, over every "
                "gaussian: visibility against its own front depth buffer, bilinear sampling, "
                "facing * inverse-depth weighting, SH DC conversion with bands above 0 preserved, "
                "optional old low-frequency luminance transfer. The splat count never changes."),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Image.Input("images", tooltip="Target RGB views, one per camera entry."),
                IO.String.Input("cameras_json",
                                tooltip="Region Views output, coverage_json, or a bare camera list."),
                IO.Float.Input("strength", default=1.0, min=0.0, max=1.0, step=0.01),
                IO.Boolean.Input("preserve_light", default=True,
                                 tooltip="Keep the old low-frequency luminance; replace chroma only."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(cls, splat, images, cameras_json, strength=1.0,
                preserve_light=True) -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(splat, "JarJarSplatBakeArbitraryViews splat")
        pos, scl, rot, op, sh, _c, n = splat_arrays(splat)
        if n == 0:
            raise ValueError("JarJarSplatBakeArbitraryViews got an empty splat.")
        imgs = _image_batch(images)
        entries = _prepare_entries(cameras_json, imgs)
        dev = comfy.model_management.get_torch_device()

        t0 = time.perf_counter()
        p_np = pos.detach().cpu().numpy().astype(np.float32)
        lo, hi, diag = bbox_of(p_np)
        diagonal = max(float(diag), 1e-6)
        centre = (lo + hi) * 0.5
        tree = cKDTree(p_np.astype(np.float64))
        normals_np = _outward_normals(p_np, tree, p_np, centre)
        tol = _DEPTH_TOL_FRAC * diagonal
        normals_d = torch.as_tensor(normals_np, dtype=torch.float32, device=dev)
        pos_d = pos.to(dev)
        t_prep = time.perf_counter() - t0

        t0 = time.perf_counter()
        bake = bake_view_colors(pos_d, entries, imgs, pos_d, dev, normals=normals_d, tol=tol)
        t_bake = time.perf_counter() - t0

        t0 = time.perf_counter()
        sh_d = sh.to(dev)
        old_rgb = sh_to_rgb(sh_d)
        new_rgb = torch.where((bake["counts"] > 0)[:, None], bake["rgb"], old_rgb)
        pl_info = {"mode": "disabled"}
        if bool(preserve_light):
            new_rgb, pl_info = preserve_luminance(old_rgb, new_rgb, p_np, k=12)
        dc_old = sh_d[:, 0, :]
        dc_new = rgb_to_sh_dc(new_rgb.clamp(0.0, 1.0))
        sh_new = sh_d.clone()
        sh_new[:, 0, :] = dc_old + (dc_new - dc_old) * float(strength)
        t_colour = time.perf_counter() - t0

        out = make_splat(pos.to(dev), scl.to(dev), rot.to(dev), op.to(dev), sh_new, splat)
        stats = {
            "node": "JarJarSplatBakeArbitraryViews",
            "params": {"strength": float(strength), "preserve_light": bool(preserve_light),
                       "depth_tolerance": tol, "cameras": len(entries)},
            "counts": {"in": n, "out": int(out.positions.shape[1]),
                       "unchanged": int(out.positions.shape[1]) == n,
                       "sh_bands": int(sh_new.shape[1])},
            "sampling": _sample_stats(bake),
            "colour": {
                "psnr_old_vs_views_db": _finite(psnr_from_sums(old_rgb, bake)),
                "psnr_new_vs_views_db": _finite(psnr_from_sums(new_rgb, bake)),
                "mean_abs_rgb_delta": float((new_rgb - old_rgb).abs().mean()),
                "mean_abs_sh_dc_delta": float((sh_new[:, 0, :] - sh_d[:, 0, :]).abs().mean()),
                "changed_fraction": float(((new_rgb - old_rgb).abs().max(-1).values > 1e-4)
                                          .float().mean()),
            },
            "preserve_light": pl_info,
            "runtime_s": {
                "prepare": round(t_prep, 4), "sample_bake": round(t_bake, 4),
                "colour": round(t_colour, 4),
                "total": round(time.perf_counter() - t_all, 4),
            },
        }
        log.info("Splat Bake Arbitrary Views: %d splats x %d views, %.2f s",
                 n, len(entries), time.perf_counter() - t_all)
        return IO.NodeOutput(out, json.dumps(stats, indent=2))


NODE_CLASS_MAPPINGS = {
    "JarJarSplatSelectView": JarJarSplatSelectView,
    "JarJarSplatSelectRegion": JarJarSplatSelectRegion,
    "JarJarSplatCutRegion": JarJarSplatCutRegion,
    "JarJarSplatRegionViews": JarJarSplatRegionViews,
    "JarJarSplatRegionRetexture": JarJarSplatRegionRetexture,
    "JarJarSplatTexelSplit": JarJarSplatTexelSplit,
    "JarJarSplatBakeArbitraryViews": JarJarSplatBakeArbitraryViews,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSplatSelectView": "JarJar: Splat Select View",
    "JarJarSplatSelectRegion": "JarJar: Splat Select Region",
    "JarJarSplatCutRegion": "JarJar: Splat Cut Region",
    "JarJarSplatRegionViews": "JarJar: Splat Region Views",
    "JarJarSplatRegionRetexture": "JarJar: Splat Region Retexture",
    "JarJarSplatTexelSplit": "JarJar: Splat Texel Split",
    "JarJarSplatBakeArbitraryViews": "JarJar: Splat Bake Arbitrary Views",
}
