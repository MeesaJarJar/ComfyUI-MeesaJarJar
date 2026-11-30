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
        bbox_of,
        camera_basis,
        centre_buffers,
        derived_counts,
        grow_region,
        hex_to_rgb,
        knn_pca_normals,
        mask_to_seed_ids,
        overlay_composite,
        pca_frame,
        sh_to_rgb,
        subset_splat,
        complement_splat,
        splat_arrays,
    )
except ImportError:  # imported as part of the pack (`nodes.splat_region_nodes`)
    from .splat_region_core import (
        bbox_of,
        camera_basis,
        centre_buffers,
        derived_counts,
        grow_region,
        hex_to_rgb,
        knn_pca_normals,
        mask_to_seed_ids,
        overlay_composite,
        pca_frame,
        sh_to_rgb,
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


NODE_CLASS_MAPPINGS = {
    "JarJarSplatSelectView": JarJarSplatSelectView,
    "JarJarSplatSelectRegion": JarJarSplatSelectRegion,
    "JarJarSplatCutRegion": JarJarSplatCutRegion,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSplatSelectView": "JarJar: Splat Select View",
    "JarJarSplatSelectRegion": "JarJar: Splat Select Region",
    "JarJarSplatCutRegion": "JarJar: Splat Cut Region",
}
