"""Splat region editing nodes (P0, P1 and P2).

All nodes live under ``JarJar/3D`` and never touch core ComfyUI. They
consume/produce the standard ``SPLAT`` type (B=1 only) and keep every SH band
through subset/merge.

Workflow (stock ComfyUI):
    Preview Splat PLY -> camera_info
    Select View (camera_info) -> image/alpha/camera_info/width/height/view_json
    MaskEditor on image -> mask
    Select Region (same camera, W, H, mask) -> region/remainder/overlay/info
    Cut Region -> remainder/collar/info
    Hole Backfill (optional generated plate) -> splat/info
    Fit Part (Cut info + camera + mask) -> merged splat/part/info
"""

import json
import logging
import math
import os
import time

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

import comfy.model_management
import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_gaussian_splat import (
    _lookat_camera_info,
    _parse_ply_gaussian,
    _render_gaussian,
)

try:  # imported as a module: nodes/ is on sys.path (smoke test, ad-hoc scripts)
    from splat_region_core import (
        bake_view_colors,
        bbox_of,
        bilinear_sample,
        camera_basis,
        centre_buffers,
        contact_sheet,
        cull_to_view,
        derived_counts,
        feather_alpha,
        grow_region,
        hex_to_rgb,
        hole_mask,
        hole_rim_offset,
        hole_surface_frame,
        horizontal_valid_sample,
        hull_signed_distance,
        inpaint_plate,
        knn_pca_normals,
        make_splat,
        mask_to_seed_ids,
        mat_to_quat,
        max_projected_radius,
        merge_splats,
        overlay_composite,
        parse_cameras_json,
        pca_frame,
        plane_basis,
        preserve_luminance,
        project_points,
        psnr_from_sums,
        quat_to_mat,
        region_cameras,
        rgb_to_sh_dc,
        sh_to_rgb,
        split_parents,
        subset_splat,
        complement_splat,
        splat_arrays,
        uv_convex_grid,
    )
except ImportError:  # imported as part of the pack (`nodes.splat_region_nodes`)
    from .splat_region_core import (
        bake_view_colors,
        bbox_of,
        bilinear_sample,
        camera_basis,
        centre_buffers,
        contact_sheet,
        cull_to_view,
        derived_counts,
        feather_alpha,
        grow_region,
        hex_to_rgb,
        hole_mask,
        hole_rim_offset,
        hole_surface_frame,
        horizontal_valid_sample,
        hull_signed_distance,
        inpaint_plate,
        knn_pca_normals,
        make_splat,
        mask_to_seed_ids,
        mat_to_quat,
        max_projected_radius,
        merge_splats,
        overlay_composite,
        parse_cameras_json,
        pca_frame,
        plane_basis,
        preserve_luminance,
        project_points,
        psnr_from_sums,
        quat_to_mat,
        region_cameras,
        rgb_to_sh_dc,
        sh_to_rgb,
        split_parents,
        subset_splat,
        complement_splat,
        splat_arrays,
        uv_convex_grid,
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


def _orbit_view_camera(positions, fov, azimuth_deg, elevation_deg, distance_scale,
                       device):
    """Deterministic orbit camera around the bbox centre, in the viewer frame."""
    pts = np.asarray(positions.detach().cpu().numpy(), np.float32)
    lo, hi, diag = bbox_of(pts)
    center_s = (lo + hi) * 0.5
    center_w = _world(center_s)
    az, el = math.radians(float(azimuth_deg)), math.radians(float(elevation_deg))
    direction = np.array([math.cos(el) * math.sin(az), math.sin(el),
                          math.cos(el) * math.cos(az)], np.float32)
    dist = (0.5 * max(float(diag), 1e-6)) / math.tan(
        math.radians(float(fov)) / 2.0) * float(distance_scale)
    eye = center_w + direction * dist
    return _lookat_camera_info(eye, center_w, float(fov), device)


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


# --------------------------------------------------------------------------- P2 helpers
def _smoothstep(x):
    t = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _camera_up_hint(camera_info):
    """Geometric screen-up direction in the splat frame (default world up)."""
    if camera_info is None:
        return np.array([0.0, -1.0, 0.0], np.float64)
    basis = camera_basis(camera_info, torch.device("cpu"))
    return (-basis["up"]).detach().cpu().numpy().astype(np.float64)


def _image_plate(images, width, height):
    """Optional single IMAGE plate -> (rgb (H,W,3), alpha (H,W,1) or None)."""
    img = images if torch.is_tensor(images) else torch.as_tensor(
        images, dtype=torch.float32)
    img = img.float()
    if img.ndim == 3:
        img = img[None]
    if img.ndim != 4 or img.shape[-1] < 3:
        raise ValueError(f"image must be (1,H,W,3), got {tuple(img.shape)}")
    if int(img.shape[0]) != 1:
        raise ValueError(
            f"Hole Backfill takes one image, got a batch of {int(img.shape[0])}. "
            "Wire a single plate (e.g. the inpainted view).")
    h, w = int(img.shape[1]), int(img.shape[2])
    if (w, h) != (int(width), int(height)):
        raise ValueError(
            f"image is {w}x{h} but width/height are {int(width)}x{int(height)}; "
            "the plate must match the selection render.")
    rgb = img[0, ..., :3].contiguous()
    alpha = img[0, ..., 3:4].contiguous() if img.shape[-1] >= 4 else None
    return rgb, alpha


def _parse_hole_info(info):
    """Cut/Select info STRING -> (hole center, normal, parsed dict).

    Only the splat-frame pair is used: ``hole.center``/``hole.normal`` (Cut)
    or the top-level pair (Select Region). The ``*_world`` copies are ignored.
    """
    data = info
    if isinstance(info, str):
        text = info.strip()
        if not text:
            raise ValueError("info is empty; wire the Cut Region info output.")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"info is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("info must be a JSON object (Cut Region info).")
    src = data.get("hole") if isinstance(data.get("hole"), dict) else data
    center = src.get("center", data.get("center"))
    normal = src.get("normal", data.get("normal"))
    if center is None or normal is None:
        raise ValueError(
            "Fit Part info must carry the hole center/normal in the splat frame "
            "(Cut Region -> hole.center/hole.normal).")
    c = np.asarray(center, np.float64).reshape(3)
    n = np.asarray(normal, np.float64).reshape(3)
    if not np.all(np.isfinite(c)) or not np.all(np.isfinite(n)):
        raise ValueError("Fit Part info center/normal are not finite.")
    ln = float(np.linalg.norm(n))
    if ln < 1e-8:
        raise ValueError("Fit Part info normal is degenerate.")
    return c, n / ln, data, src


def _euler_matrix(rx, ry, rz):
    """Hole-frame Euler rotation (x=normal, y=up, z=tangent), Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], np.float64)
    return Rz @ Ry @ Rx


def _render_alpha(pos, opacities, scales, rotations, camera_info, width, height):
    """Coverage alpha of a gaussian set at the selection camera (numpy HxW)."""
    _img, cov = _render_gaussian(
        pos, torch.ones((pos.shape[0], 3), device=pos.device, dtype=torch.float32),
        opacities.reshape(-1), scales, rotations, int(width), int(height), 1.0,
        (0.0, 0.0, 0.0), camera_info, sharpen=2.0)
    return cov.detach().float().cpu().numpy()


def _mask_world_extents(mask, camera_info, anchor, normal, tangent, up,
                        width, height):
    """Unproject the painted hole mask onto the surface plane -> (w, h, stats).

    Every mask pixel is a ray from the camera; intersecting it with the plane
    through ``anchor`` (the surface point under the hole centre) removes the
    perspective/curvature bias of a plain pixel-extent conversion.
    """
    ys, xs = np.nonzero(np.asarray(mask) > 0.5)
    if xs.size == 0:
        return None
    if xs.size > 40000:
        take = np.linspace(0, xs.size - 1, 40000).astype(np.int64)
        xs, ys = xs[take], ys[take]
    basis = camera_basis(camera_info, torch.device("cpu"))
    eye = basis["eye"].cpu().numpy().astype(np.float64)
    right = basis["right"].cpu().numpy().astype(np.float64)
    up_img = basis["up"].cpu().numpy().astype(np.float64)
    fwd = basis["fwd"].cpu().numpy().astype(np.float64)
    f = (min(int(width), int(height)) / 2.0) / math.tan(
        math.radians(basis["fov"]) / 2.0) * basis["zoom"]
    cx, cy = int(width) / 2.0, int(height) / 2.0
    if basis["is_ortho"]:
        s = f / max(float(np.linalg.norm(basis["target"] - basis["eye"])), 1e-6)
        rays = np.broadcast_to(fwd, (xs.size, 3))
        origins = (eye[None] + right[None] * ((xs - cx) / s)[:, None]
                   + up_img[None] * ((ys - cy) / s)[:, None])
    else:
        rays = (right[None] * ((xs - cx) / f)[:, None]
                + up_img[None] * ((ys - cy) / f)[:, None] + fwd[None])
        origins = np.broadcast_to(eye, (xs.size, 3))
    n = np.asarray(normal, np.float64)
    denom = rays @ n
    keep = np.abs(denom) > 1e-8
    t = ((np.asarray(anchor, np.float64) - origins[keep][:, :3]) @ n) / denom[keep]
    p3 = origins[keep] + rays[keep] * t[:, None]
    du = (p3 - np.asarray(anchor, np.float64)) @ np.asarray(tangent, np.float64)
    dv = (p3 - np.asarray(anchor, np.float64)) @ np.asarray(up, np.float64)
    return {"width": float(du.max() - du.min()), "height": float(dv.max() - dv.min()),
            "pixels": int(xs.size), "plane": "surface"}


def _uv_jacobian(camera_info, anchor, tangent, up, width, height, diagonal):
    """(du,dv)/d(tangent,up) at the hole anchor, for pixel -> world shifts."""
    eps = max(float(diagonal) * 1e-4, 1e-6)
    p0 = project_points(np.asarray(anchor, np.float64)[None], camera_info,
                        width, height, torch.device("cpu"))
    pt = project_points((np.asarray(anchor, np.float64)
                         + np.asarray(tangent, np.float64) * eps)[None],
                        camera_info, width, height, torch.device("cpu"))
    pu = project_points((np.asarray(anchor, np.float64)
                         + np.asarray(up, np.float64) * eps)[None],
                        camera_info, width, height, torch.device("cpu"))
    j = np.array([
        [(float(pt["u"][0]) - float(p0["u"][0])) / eps,
         (float(pu["u"][0]) - float(p0["u"][0])) / eps],
        [(float(pt["v"][0]) - float(p0["v"][0])) / eps,
         (float(pu["v"][0]) - float(p0["v"][0])) / eps],
    ], np.float64)
    return j, float(p0["z"][0])


# --------------------------------------------------------------------------- Hole Backfill
class JarJarSplatHoleBackfill(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatHoleBackfill",
            display_name="JarJar: Splat Hole Backfill",
            category=_CAT,
            description=(
                "Close the hole behind a replacement part with a Gaussian skin graft. Finds the "
                "collar ring in the remainder (KD-tree around the cut region), fits the local "
                "surface plane (PCA normal, camera-up tangent), builds a grid over the region's "
                "uv convex hull at the collar spacing, places 1-4 feathered layers just behind "
                "the rim, and copies collar scale/rotation/SH bands. Colours each graft point "
                "from the optional IMAGE plate (generative or cv2-inpainted); without an image "
                "it falls back to a screen-space inpaint of the pre-cut full splat and reports "
                "the mode. Merge = remainder first, then graft."),
            inputs=[
                IO.Splat.Input("remainder", tooltip="Cut remainder (the hole is already removed)."),
                IO.Splat.Input("region", tooltip="Removed region, used for the hull and the fallback mask."),
                IO.Load3DCamera.Input("camera_info", tooltip="The selection camera (same W x H)."),
                IO.Int.Input("width", default=1024, min=256, max=2048, step=8),
                IO.Int.Input("height", default=1024, min=256, max=2048, step=8),
                IO.Image.Input("image", optional=True,
                               tooltip="Colour plate for the graft. Use a generative inpaint of the "
                                       "hole, or any image covering it. Empty = screen-space fallback."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="Full-assembly mask (defaults to the region alpha)."),
                IO.Float.Input("density", default=1.0, min=0.5, max=4.0, step=0.05,
                               tooltip="Grid density multiplier; higher = finer graft. "
                                       "Spacing = graft_scale * collar_radius / density."),
                IO.Float.Input("graft_scale", default=0.6, min=0.2, max=1.5, step=0.05,
                               tooltip="Graft gaussian size relative to the collar. "
                                       "Smaller = sharper texture, denser grid."),
                IO.Int.Input("layers", default=2, min=1, max=4, step=1,
                             tooltip="Offset copies behind the surface (0.002..0.01 x bbox diagonal)."),
                IO.Float.Input("feather", default=0.01, min=0.0, max=0.1, step=0.001,
                               tooltip="Opacity ramp at the hull rim, as a fraction of the asset "
                                       "bbox diagonal."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, remainder, region, camera_info, width=1024, height=1024,
                image=None, mask=None, density=1.0, layers=2,
                feather=0.01, graft_scale=0.6) -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(remainder, "JarJarSplatHoleBackfill remainder")
        _require_b1(region, "JarJarSplatHoleBackfill region")
        width, height = int(width), int(height)
        layers = max(1, min(4, int(layers)))
        dev = comfy.model_management.get_torch_device()
        rpos, rscl, rrot, rop, rsh, _rc, rn = splat_arrays(region)
        mpos, mscl, mrot, mop, msh, _mc, mn = splat_arrays(remainder)
        if rn == 0:
            raise ValueError("JarJarSplatHoleBackfill got an empty region; select a region first.")
        if mn == 0:
            raise ValueError("JarJarSplatHoleBackfill got an empty remainder.")
        mask_np = _mask_2d(mask, width, height) if mask is not None else None

        # 1. collar ring + local surface plane (shared with Fit Part)
        t0 = time.perf_counter()
        r_np = rpos.detach().cpu().numpy().astype(np.float32)
        m_np = mpos.detach().cpu().numpy().astype(np.float32)
        rscl_np = rscl.detach().cpu().numpy().astype(np.float32)
        up_hint = _camera_up_hint(camera_info)
        FR = hole_surface_frame(r_np, m_np, rscl_np, up_hint,
                                camera_info=camera_info, width=width, height=height)
        center = FR["center"].astype(np.float64)
        normal = FR["normal"].astype(np.float64)
        tangent = FR["tangent"].astype(np.float64)
        up = FR["up"].astype(np.float64)
        diagonal = float(FR["bbox_diag"])
        t_frame = time.perf_counter() - t0

        # 2. grid over the region's uv hull, expanded to overlap the cut margin
        t0 = time.perf_counter()
        ru = (r_np.astype(np.float64) - center) @ tangent
        rv = (r_np.astype(np.float64) - center) @ up
        collar_sigma = float(np.median(np.linalg.norm(
            mscl.detach().cpu().numpy()[FR["collar_index"]], axis=1))) \
            if FR["collar_index"].size else float(FR["med_sigma"])
        collar_sigma = max(collar_sigma, 1e-6)
        spacing_in = (max(float(graft_scale), 0.01) * collar_sigma
                      / max(float(density), 0.01))
        grow = max(float(FR["gap"]), 0.0) + 0.5 * collar_sigma
        grid = uv_convex_grid(np.stack([ru, rv], 1), spacing_in, grow=grow,
                              max_points=max(2, 200000 // layers))
        if grid["uv"].shape[0] < 2:
            raise ValueError(
                "Hole Backfill grid is empty; the region uv hull is degenerate.")
        gu = grid["uv"][:, 0].astype(np.float64)
        gv = grid["uv"][:, 1].astype(np.float64)
        collar_uv = np.stack([
            (FR["collar"].astype(np.float64) - center) @ tangent,
            (FR["collar"].astype(np.float64) - center) @ up], 1)
        if collar_uv.shape[0] == 0:
            raise ValueError("Hole Backfill found no collar points in the remainder.")
        _cdist, clocal = cKDTree(collar_uv).query(np.stack([gu, gv], 1), k=1, workers=-1)
        cidx = torch.as_tensor(FR["collar_index"][clocal], dtype=torch.long, device=dev)
        t_grid = time.perf_counter() - t0

        # 3. feathered layers behind the rim, collar scale/rotation/SH copied
        t0 = time.perf_counter()
        feather_w = float(feather) * diagonal
        # Opacity is 1 over the hole (the region uv hull) and fades only in the
        # overlap band outside it, so the graft never leaves the rim see-through.
        signed = hull_signed_distance(np.stack([gu, gv], 1), np.stack([ru, rv], 1))
        if feather_w > 1e-9:
            alpha_rim = 1.0 - _smoothstep(np.clip(signed, 0.0, None) / feather_w)
        else:
            alpha_rim = np.ones_like(signed, dtype=np.float64)
        depths = np.linspace(0.002, 0.01, layers) * diagonal
        layer_weight = np.array([1.0] + [0.65] * (layers - 1), np.float64)
        base = center[None] + gu[:, None] * tangent[None] + gv[:, None] * up[None]
        g_scale = mscl.to(dev)[cidx] * float(graft_scale)
        g_rot = mrot.to(dev)[cidx]
        g_sh_base = msh.to(dev)[cidx]
        pos_parts, op_parts = [], []
        for li, depth in enumerate(depths):
            pts = base + (float(FR["rim_d"]) - float(depth)) * normal[None]
            pos_parts.append(torch.as_tensor(pts, dtype=torch.float32, device=dev))
            w = alpha_rim * layer_weight[li]
            op_parts.append(torch.as_tensor(w, dtype=torch.float32,
                                           device=dev)[:, None])
        gpos = torch.cat(pos_parts, 0)
        gop = torch.cat(op_parts, 0)
        gscl = g_scale.repeat(layers, 1)
        grot = g_rot.repeat(layers, 1)
        t_geom = time.perf_counter() - t0

        # 4. colour: image plate (production) or screen-space fallback
        t0 = time.perf_counter()
        proj = project_points(gpos, camera_info, width, height, dev)
        colour = {"mode": "none", "alpha_present": False}
        if image is not None:
            rgb_img, alpha_img = _image_plate(image, width, height)
            rgb_t = bilinear_sample(rgb_img, proj["u"], proj["v"])
            alpha_present = alpha_img is not None
            if alpha_present:
                a = bilinear_sample(alpha_img, proj["u"], proj["v"])
                med = rgb_img.reshape(-1, 3).median(0).values.to(rgb_t.device)
                rgb_t = rgb_t * a + med[None] * (1.0 - a)
            rgb = rgb_t.clamp(0.0, 1.0)
            colour = {"mode": "image_bilinear", "alpha_present": bool(alpha_present),
                      "image_resolution": [int(rgb_img.shape[1]), int(rgb_img.shape[0])],
                      "sampled": int(gpos.shape[0])}
        else:
            rpos_d = rpos.to(dev)
            _reg_img, reg_cov = _render_gaussian(
                rpos_d, torch.ones((rn, 3), device=dev, dtype=torch.float32),
                rop.to(dev).reshape(-1), rscl.to(dev), rrot.to(dev), width, height,
                1.0, (0.0, 0.0, 0.0), camera_info, sharpen=2.0)
            hole = reg_cov.detach().float().cpu().numpy() > 0.05
            if mask_np is not None:
                hole = hole | (mask_np > 0.5)
            if hole.any():
                hole = ndimage.binary_dilation(hole, iterations=2)
            full = merge_splats(region, remainder)
            fpos, _fs, _fr, fop, fsh, _fc, fn = splat_arrays(full)
            full_img, _full_cov = _render_gaussian(
                fpos.to(dev), sh_to_rgb(fsh).to(dev), fop.to(dev).reshape(-1),
                _fs.to(dev), _fr.to(dev), width, height, 1.0, (0.0, 0.0, 0.0),
                camera_info, sharpen=2.0)
            plate = inpaint_plate(full_img.detach().float().cpu().numpy(), hole,
                                  radius=5)
            rgb = bilinear_sample(plate["image"], proj["u"], proj["v"]).clamp(0.0, 1.0)
            colour = {"mode": plate["mode"] + "_bilinear",
                      "hole_px": int(plate.get("hole_px", 0)),
                      "moved_fraction": float(plate.get("moved_fraction", 0.0)),
                      "sampled": int(gpos.shape[0])}
        gsh = g_sh_base.repeat(layers, 1, 1).clone()
        gsh[:, 0, :] = rgb_to_sh_dc(rgb.clamp(0.0, 1.0)).to(dev)
        t_colour = time.perf_counter() - t0

        # 5. merge
        t0 = time.perf_counter()
        graft = make_splat(gpos, gscl, grot, gop, gsh, remainder)
        merged = merge_splats(remainder, graft)
        t_merge = time.perf_counter() - t0

        total = time.perf_counter() - t_all
        rgb_mean = rgb.mean(0).detach().cpu().tolist()
        info = {
            "node": "JarJarSplatHoleBackfill",
            "counts": {
                "remainder": mn, "region": rn, "collar": int(FR["collar_index"].size),
                "grid_uv": int(grid["uv"].shape[0]), "layers": layers,
                "graft": int(gpos.shape[0]), "merged": derived_counts(merged)[0],
                "sh_bands": int(gsh.shape[1]),
                "layout": "remainder rows first, then graft (layer by layer)",
            },
            "plane": {
                "center": _vec(center), "normal": _vec(normal),
                "tangent": _vec(tangent), "up": _vec(up),
                "rim_offset": float(FR["rim_d"]),
                "rim_plane_point": _vec(center + normal * float(FR["rim_d"])),
                "surface_mode": FR["surface_mode"],
                "ring_points": int(FR["ring_points"]),
                "hole_radius": float(FR["r_hole"]),
                "det": float(FR["det"]), "up_hint_from_camera": bool(camera_info is not None),
            },
            "collar": {
                "gap": float(FR["gap"]), "radius": float(FR["r_collar"]),
                "median_radius": collar_sigma,
                "region_median_radius": float(FR["med_sigma"]),
                "bbox_diagonal": diagonal,
            },
            "grid": {
                "spacing_requested": float(spacing_in),
                "spacing_used": float(grid["spacing"]),
                "density": float(density),
                "graft_scale": float(graft_scale),
                "grow": float(grid["grow"]),
                "hull_area": float(grid["hull_area"]),
                "used_convex_hull": bool(grid["used_hull"]),
                "feather_world": float(feather_w),
                "layer_depths": [float(d) for d in depths],
            },
            "colour": {**colour, "mean_rgb": [float(v) for v in rgb_mean]},
            "opacity": {
                "alpha_mean": float(alpha_rim.mean()),
                "alpha_one_fraction": float((alpha_rim >= 0.999).mean()),
                "alpha_zero_fraction": float((alpha_rim <= 1e-4).mean()),
                "outside_hull_fraction": float((signed > 0).mean()),
            },
            "runtime_s": {
                "frame": round(t_frame, 4), "grid": round(t_grid, 4),
                "geometry": round(t_geom, 4), "colour": round(t_colour, 4),
                "merge": round(t_merge, 4), "total": round(total, 4),
            },
        }
        log.info("Splat Hole Backfill: %d graft (%d x %d), colour=%s, %.2f s",
                 int(gpos.shape[0]), int(grid["uv"].shape[0]), layers,
                 colour["mode"], total)
        return IO.NodeOutput(merged, json.dumps(info, indent=2))


# --------------------------------------------------------------------------- Fit Part
class JarJarSplatFitPart(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatFitPart",
            display_name="JarJar: Splat Fit Part",
            category=_CAT,
            description=(
                "Attach a generated part into a cut hole. Reads the splat-frame hole "
                "center/normal from Cut Region info, maps the TripoSplat part frame "
                "(+x front -> normal, +y -> surface up, +z -> tangent), rotates the part's "
                "gaussian rotations with the same matrix, anchors the scale on the hole "
                "extents (s0 = min(hole_w/part_w, hole_h/part_h)), and optionally searches "
                "0.75..max_search x s0 plus a 0.25x-hole translation for the best silhouette "
                "IoU - 0.35*|area_ratio-1|. The rear of the part is seated on the local rim "
                "surface (never offset along its length axis), user scale/rot/offset apply on "
                "top, and match_stats rescales gaussian scales/opacities to the local "
                "remainder. Outputs the merged splat and the transformed part."),
            inputs=[
                IO.Splat.Input("remainder"),
                IO.Splat.Input("part", tooltip="Generated part splat (TripoSplat frame)."),
                IO.String.Input("info", tooltip="Cut Region info (uses hole.center/hole.normal, splat frame)."),
                IO.Int.Input("width", default=768, min=256, max=2048, step=8,
                             tooltip="Selection render width (silhouette fit)."),
                IO.Int.Input("height", default=768, min=256, max=2048, step=8),
                IO.Load3DCamera.Input("camera_info", optional=True,
                                      tooltip="Selection camera; enables the silhouette fit."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="Painted hole mask at width x height; enables the silhouette fit."),
                IO.Float.Input("scale", default=1.0, min=0.05, max=10.0, step=0.01,
                               tooltip="User scale on top of the fitted scale."),
                IO.Float.Input("rot_x", default=0.0, min=-180.0, max=180.0, step=1.0,
                               tooltip="Extra rotation about the hole normal (degrees)."),
                IO.Float.Input("rot_y", default=0.0, min=-180.0, max=180.0, step=1.0,
                               tooltip="Extra rotation about surface up (degrees)."),
                IO.Float.Input("rot_z", default=0.0, min=-180.0, max=180.0, step=1.0,
                               tooltip="Extra rotation about the tangent / part length axis (degrees)."),
                IO.Float.Input("offset_x", default=0.0, min=-1.0, max=1.0, step=0.001,
                               tooltip="User offset in splat-frame x (after seating)."),
                IO.Float.Input("offset_y", default=0.0, min=-1.0, max=1.0, step=0.001),
                IO.Float.Input("offset_z", default=0.0, min=-1.0, max=1.0, step=0.001),
                IO.Boolean.Input("match_stats", default=True,
                                 tooltip="Rescale part gaussian scales/opacities to the local remainder."),
                IO.Boolean.Input("silhouette", default=True,
                                 tooltip="Silhouette search when camera+mask are wired; else bbox scale."),
                IO.Float.Input("max_search", default=1.25, min=1.0, max=2.5, step=0.05,
                               tooltip="Upper scale-search bound as a multiple of s0."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Splat.Output(display_name="part"),
                IO.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, remainder, part, info, width=768, height=768, camera_info=None,
                mask=None, scale=1.0, rot_x=0.0, rot_y=0.0, rot_z=0.0,
                offset_x=0.0, offset_y=0.0, offset_z=0.0, match_stats=True,
                silhouette=True, max_search=1.25) -> IO.NodeOutput:
        t_all = time.perf_counter()
        _require_b1(remainder, "JarJarSplatFitPart remainder")
        _require_b1(part, "JarJarSplatFitPart part")
        width, height = int(width), int(height)
        dev = comfy.model_management.get_torch_device()
        c, normal, _data, src = _parse_hole_info(info)
        mpos, mscl, mrot, mop, msh, _mc, mn = splat_arrays(remainder)
        ppos, pscl, prot, pop, psh, _pc, pn = splat_arrays(part)
        if mn == 0:
            raise ValueError("JarJarSplatFitPart got an empty remainder.")
        if pn == 0:
            raise ValueError("JarJarSplatFitPart got an empty part.")
        mask_np = _mask_2d(mask, width, height) if mask is not None else None
        use_silhouette = bool(silhouette) and camera_info is not None and mask_np is not None

        # 1. part frame: +x -> normal, +y -> up, +z -> tangent (det +1)
        t0 = time.perf_counter()
        up_hint = _camera_up_hint(camera_info)
        frame = plane_basis(normal, up_hint)
        n = frame["normal"].astype(np.float64)
        up = frame["up"].astype(np.float64)
        tangent = frame["tangent"].astype(np.float64)
        R_att = frame["matrix"]
        p_np = ppos.detach().cpu().numpy().astype(np.float64)
        pc = (p_np.min(0) + p_np.max(0)) * 0.5
        part_local = p_np - pc
        # Extents in the PART's own axes: x=depth(normal), y=up, z=length(tangent).
        sz = part_local.max(0) - part_local.min(0)
        oriented = part_local @ R_att.T             # world geometry (global axes)
        if min(float(sz[1]), float(sz[2])) < 1e-6:
            raise ValueError("part bbox is degenerate in the up/tangent axes")
        m_np = mpos.detach().cpu().numpy().astype(np.float64)
        union = np.concatenate([m_np, p_np], 0)
        _lo, _hi, diag = bbox_of(union)
        diagonal = max(float(diag), 1e-6)

        # 2. local rim surface: intact surface in a ring just outside the hole
        dist_hole = np.linalg.norm(m_np - c, axis=1)
        kk = int(min(2000, mn))
        near = np.argsort(dist_hole)[:kk]
        r_hole_guess = float(src.get("radius", 0.0) or 0.0)
        if r_hole_guess <= 1e-6:
            # no radius in info: the nearest remaining splat is the hole rim
            r_hole_guess = max(float(dist_hole.min()), 0.02 * diagonal)
        rim_offset, surface_mode, ring_n = hole_rim_offset(
            m_np, c, n, tangent, up, max(r_hole_guess, 1e-6),
            camera_info=camera_info, width=width, height=height)
        inset = 0.0005 * diagonal
        target_d = rim_offset - inset
        anchor = c + n * rim_offset
        t_frame = time.perf_counter() - t0

        # 3. hole extents along tangent/up
        t0 = time.perf_counter()
        extents = None
        if use_silhouette:
            extents = _mask_world_extents(mask_np, camera_info, anchor, n, tangent, up,
                                          width, height)
        if extents is None:
            bmin = src.get("bbox_min")
            bmax = src.get("bbox_max")
            if bmin is not None and bmax is not None:
                bmin = np.asarray(bmin, np.float64).reshape(3)
                bmax = np.asarray(bmax, np.float64).reshape(3)
                corners = np.array([[bmin[0] if i & 1 else bmax[0],
                                     bmin[1] if i & 2 else bmax[1],
                                     bmin[2] if i & 4 else bmax[2]] for i in range(8)])
                du = (corners - c) @ tangent
                dv = (corners - c) @ up
                extents = {"width": float(du.max() - du.min()),
                           "height": float(dv.max() - dv.min()), "plane": "hole_bbox"}
            elif src.get("radius") is not None:
                r = 2.0 * float(src["radius"])
                extents = {"width": r, "height": r, "plane": "hole_radius"}
        if extents is None:
            raise ValueError("Fit Part cannot measure the hole; wire camera_info+mask or Cut info bbox.")
        hole_w = max(float(extents["width"]), 1e-6)
        hole_h = max(float(extents["height"]), 1e-6)
        s0 = min(hole_w / float(sz[2]), hole_h / float(sz[1]))
        s_bbox = math.hypot(hole_w, hole_h) / max(float(np.linalg.norm(sz)), 1e-9)
        t_extent = time.perf_counter() - t0

        # 4. silhouette search (scale anchored on the hole extents)
        t0 = time.perf_counter()
        ppos_d = ppos.to(dev)
        pscl_d = pscl.to(dev)
        prot_d = prot.to(dev)
        pop_d = pop.to(dev)
        target = (mask_np > 0.5) if mask_np is not None else None
        target_area = int(target.sum()) if target is not None else 0
        best = None
        scale_steps = []
        iou_bbox = None
        px_j = None
        z0 = None
        if use_silhouette:
            px_j, z0 = _uv_jacobian(camera_info, anchor, tangent, up, width, height, diagonal)
            f = (min(width, height) / 2.0) / math.tan(
                math.radians(float(camera_info.get("fov", 35.0) or 35.0)) / 2.0) * float(
                camera_info.get("zoom", 1.0) or 1.0)
            shift_w = 0.125 * max(hole_w, hole_h)
            shift_px = int(round(shift_w * f / max(z0, 1e-6)))
            shift_px = max(2, min(shift_px, max(4, min(width, height) // 6)))
            steps = np.linspace(-shift_px, shift_px, 5).round().astype(int)
            lo_s = 0.75 * s0
            hi_s = max(float(max_search), 0.76) * s0
            cand_scales = np.linspace(lo_s, hi_s, 5)
            for s in cand_scales:
                P = oriented * float(s)
                dmin = float((P @ n).min())
                P = P + anchor - n * dmin
                alpha = _render_alpha(
                    torch.as_tensor(P, dtype=torch.float32, device=dev), pop_d,
                    pscl_d * float(s), prot_d, camera_info, width, height) > 0.05
                area = int(alpha.sum())
                step_best = None
                for dy in steps:
                    for dx in steps:
                        S = np.roll(alpha, (int(dy), int(dx)), (0, 1))
                        inter = int((S & target).sum())
                        union_n = int((S | target).sum())
                        iou = inter / max(union_n, 1)
                        ratio = area / max(target_area, 1)
                        score = iou - 0.35 * abs(ratio - 1.0)
                        if step_best is None or score > step_best[0]:
                            step_best = (score, iou, float(s), int(dx), int(dy),
                                         ratio, area)
                scale_steps.append({"scale": float(s), "iou": float(step_best[1]),
                                    "score": float(step_best[0]),
                                    "area_ratio": float(step_best[5]),
                                    "shift_px": [step_best[3], step_best[4]]})
                if best is None or step_best[0] > best[0]:
                    best = step_best
            # bbox-only baseline: uniform diagonal scale, no search
            P = oriented * float(s_bbox)
            dmin = float((P @ n).min())
            P = P + anchor - n * dmin
            alpha = _render_alpha(
                torch.as_tensor(P, dtype=torch.float32, device=dev), pop_d,
                pscl_d * float(s_bbox), prot_d, camera_info, width, height) > 0.05
            inter = int((alpha & target).sum())
            union_n = int((alpha | target).sum())
            iou_bbox = inter / max(union_n, 1)
        t_search = time.perf_counter() - t0

        # 5. final transform: best scale/shift, then user scale/rot/offset
        t0 = time.perf_counter()
        if best is not None:
            s_fit = best[2]
            shift_px = (best[3], best[4])
        else:
            s_fit = float(s_bbox)
            shift_px = (0, 0)
        P = oriented * float(s_fit)
        dmin = float((P @ n).min())
        P = P + anchor - n * dmin
        translation_world = [0.0, 0.0, 0.0]
        if use_silhouette and (shift_px[0] or shift_px[1]):
            delta = np.linalg.solve(px_j, np.array([shift_px[0], shift_px[1]], np.float64))
            P = P + tangent[None] * delta[0] + up[None] * delta[1]
            translation_world = [float(delta[0] * tangent[0] + delta[1] * up[0]),
                                 float(delta[0] * tangent[1] + delta[1] * up[1]),
                                 float(delta[0] * tangent[2] + delta[1] * up[2])]
        R_user_local = _euler_matrix(math.radians(float(rot_x)),
                                     math.radians(float(rot_y)),
                                     math.radians(float(rot_z)))
        # Euler in the hole frame (x=normal, y=up, z=tangent) -> global matrix
        R_user = R_att @ R_user_local @ R_att.T
        pivot = anchor
        P = pivot + ((P - pivot) @ R_user.T) * float(scale)
        dmin = float((P @ n).min())
        target_abs = float(c @ n) + float(target_d)
        P = P + n * (target_abs - dmin)
        P = P + np.array([float(offset_x), float(offset_y), float(offset_z)], np.float64)
        R_total = R_user @ R_att
        R_total_t = torch.as_tensor(R_total, dtype=torch.float32, device=dev)
        q_new = mat_to_quat(R_total_t[None] @ quat_to_mat(prot_d)).to(dev)
        gscl = pscl_d * float(s_fit) * float(scale)
        gop = pop_d.clone()
        t_transform = time.perf_counter() - t0

        # 6. match gaussian statistics to the local remainder
        t0 = time.perf_counter()
        rem_med_scale = float(np.median(np.linalg.norm(
            mscl.detach().cpu().numpy()[near], axis=1)))
        rem_med_op = float(np.median(mop.detach().cpu().numpy()[near]))
        part_med_scale = float(gscl.norm(dim=1).median())
        part_med_op = float(gop.median())
        ratio_scale = rem_med_scale / max(part_med_scale, 1e-9)
        ratio_op = rem_med_op / max(part_med_op, 1e-9)
        applied_scale_ratio = 1.0
        applied_op_ratio = 1.0
        if bool(match_stats):
            applied_scale_ratio = float(np.clip(ratio_scale, 0.25, 4.0))
            gscl = gscl * applied_scale_ratio
            applied_op_ratio = float(np.clip(ratio_op, 0.25, 2.0))
            gop = (gop * applied_op_ratio).clamp(0.0, 1.0)
        t_stats = time.perf_counter() - t0

        # 7. outputs
        t0 = time.perf_counter()
        part_out = make_splat(torch.as_tensor(P, dtype=torch.float32, device=dev),
                              gscl, q_new, gop, psh.to(dev), part)
        merged = merge_splats(remainder, part_out)
        t_merge = time.perf_counter() - t0

        t_final = time.perf_counter() - t_all
        d_rel = (P @ n) - float(c @ n)
        ext_tan = float(((P - c) @ tangent).max() - ((P - c) @ tangent).min())
        ext_up = float(((P - c) @ up).max() - ((P - c) @ up).min())
        out = {
            "node": "JarJarSplatFitPart",
            "hole": {
                "center": _vec(c), "normal": _vec(n), "up": _vec(up),
                "tangent": _vec(tangent), "surface_offset": float(rim_offset),
                "surface_mode": surface_mode, "ring_points": int(ring_n),
                "hole_radius_guess": float(r_hole_guess),
                "anchor": _vec(anchor), "target_depth": float(target_d),
                "inset": float(inset), "frame": "splat",
            },
            "counts": {
                "remainder": mn, "part_in": pn, "part_out": int(P.shape[0]),
                "merged": derived_counts(merged)[0],
                "sh_bands": int(psh.shape[1]),
                "layout": "remainder rows first, then part",
            },
            "part_frame": {
                "bbox_size_local": [float(v) for v in sz],
                "attachment_matrix_det": float(np.linalg.det(R_att)),
                "matrix_columns": {"x": _vec(R_att[:, 0]), "y": _vec(R_att[:, 1]),
                                   "z": _vec(R_att[:, 2])},
            },
            "fit": {
                "mode": "silhouette" if use_silhouette else "bbox",
                "silhouette_requested": bool(silhouette),
                "hole_extents": {"width": hole_w, "height": hole_h,
                                 "source": extents.get("plane", "unknown")},
                "scale_anchor_s0": float(s0),
                "scale_bbox_baseline": float(s_bbox),
                "scale_used": float(s_fit),
                "scale_user": float(scale),
                "scale_final": float(s_fit * float(scale)),
                "iou_final": float(best[1]) if best is not None else None,
                "iou_bbox_baseline": None if iou_bbox is None else float(iou_bbox),
                "iou_s0": next((float(v["iou"]) for v in scale_steps
                                if abs(v["scale"] - s0) < 1e-9), None),
                "score": float(best[0]) if best is not None else None,
                "area_ratio": float(best[5]) if best is not None else None,
                "translation_px": [int(shift_px[0]), int(shift_px[1])],
                "translation_world": translation_world,
                "scale_steps": scale_steps,
                "max_search": float(max_search),
            },
            "placement": {
                "part_depth_min": float(d_rel.min()),
                "part_depth_max": float(d_rel.max()),
                "part_depth_rel_surface": float(d_rel.min() - rim_offset),
                "extent_tangent": ext_tan, "extent_up": ext_up,
                "horizontal": bool(ext_tan > ext_up),
            },
            "stats": {
                "match_stats": bool(match_stats),
                "remainder_median_scale": rem_med_scale,
                "remainder_median_opacity": rem_med_op,
                "part_median_scale_before": part_med_scale,
                "part_median_opacity_before": part_med_op,
                "ratio_scale": float(ratio_scale),
                "ratio_opacity": float(ratio_op),
                "applied_scale_ratio": float(applied_scale_ratio),
                "applied_opacity_ratio": float(applied_op_ratio),
                "part_median_scale_after": float(gscl.norm(dim=1).median()),
                "part_median_opacity_after": float(gop.median()),
            },
            "runtime_s": {
                "frame": round(t_frame, 4), "extents": round(t_extent, 4),
                "silhouette_search": round(t_search, 4),
                "transform": round(t_transform, 4), "stats": round(t_stats, 4),
                "merge": round(t_merge, 4), "total": round(t_final, 4),
            },
        }
        log.info("Splat Fit Part: %d part, mode=%s, scale %.4f, IoU %s, %.2f s",
                 pn, out["fit"]["mode"], s_fit,
                 "n/a" if best is None else f"{best[1]:.3f}", t_final)
        return IO.NodeOutput(merged, part_out, json.dumps(out, indent=2))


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
                IO.Float.Input("azimuth_deg", default=90.0, min=-180.0, max=180.0, step=1.0,
                               advanced=True,
                               tooltip="Orbit azimuth used when camera_info is empty. 90 looks along +X, 0 along +Z (planner frame)."),
                IO.Float.Input("elevation_deg", default=6.0, min=-89.0, max=89.0, step=1.0,
                               advanced=True,
                               tooltip="Orbit elevation used when camera_info is empty."),
                IO.Float.Input("distance_scale", default=1.08, min=0.5, max=4.0, step=0.01,
                               advanced=True,
                               tooltip="Distance multiplier on the bbox-framed orbit distance."),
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
                background="#202020", azimuth_deg=90.0, elevation_deg=6.0,
                distance_scale=1.08) -> IO.NodeOutput:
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
            camera_info = _orbit_view_camera(
                pos, float(fov), float(azimuth_deg), float(elevation_deg),
                float(distance_scale), dev)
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
                IO.Float.Input("protrusion", default=0.0, min=0.0, max=0.1, step=0.001,
                               tooltip="Keep only splats closer than the local surface by this fraction of the "
                                       "bbox diagonal. 0 disables. 0.005-0.02 peels a proud part (handle, plate) "
                                       "off its backing so the wood is not cut."),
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
                include_hidden=False, protrusion=0.0) -> IO.NodeOutput:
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
        peel_stats = {"enabled": False}
        if float(protrusion) > 0.0:
            zs = bufs["proj"]["z"].to(dev)[torch.as_tensor(seeds, device=dev)]
            surface_z = torch.quantile(zs.float(), 0.75)
            keep = (zs < (surface_z - float(protrusion) * diagonal)).detach().cpu().numpy()
            peel_stats = {
                "enabled": True,
                "surface_z": float(surface_z),
                "keep": int(keep.sum()),
                "dropped": int((~keep).sum()),
            }
            if int(keep.sum()) >= 16:
                seeds = seeds[keep]
            else:
                peel_stats["fallback"] = True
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
                "protrusion": float(protrusion),
                "peel": peel_stats,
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


class JarJarSplatLoadPLY(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatLoadPLY",
            display_name="JarJar: Load Splat PLY",
            category=_CAT,
            description=(
                "Load a gaussian-splat PLY from a path into the live SPLAT type "
                "(no mesh reconstruction). Absolute, or relative to the output "
                "folder. Keeps every SH band and all gaussian attributes."
            ),
            inputs=[
                IO.String.Input("file_path", default="", multiline=False,
                                tooltip="Splat PLY path (absolute or relative to the output folder)."),
                IO.Int.Input("max_points", default=0, min=0, max=5000000, step=1000,
                             advanced=True,
                             tooltip="0 = keep every gaussian; otherwise deterministic stride subsample."),
            ],
            outputs=[
                IO.Splat.Output(display_name="splat"),
                IO.Int.Output(display_name="count"),
                IO.String.Output(display_name="info"),
            ],
        )

    @classmethod
    def execute(cls, file_path, max_points=0) -> IO.NodeOutput:
        path = (file_path or "").strip().strip('"').strip("'")
        if not path:
            raise ValueError("JarJarSplatLoadPLY needs a file_path.")
        if not os.path.isabs(path):
            path = os.path.join(folder_paths.get_output_directory(), path)
        if not os.path.isfile(path):
            raise ValueError(f"Splat PLY not found: {path}")
        if os.path.splitext(path)[1].lower() != ".ply":
            raise ValueError(f"JarJarSplatLoadPLY needs a .ply file, got: {path}")
        with open(path, "rb") as fh:
            xyz, scale, rot, opacity, sh = _parse_ply_gaussian(fh.read())
        n_total = int(xyz.shape[0])
        idx = None
        if int(max_points) > 0 and n_total > int(max_points):
            idx = torch.linspace(0, n_total - 1, int(max_points)).long().unique()
            xyz, scale, rot = xyz[idx], scale[idx], rot[idx]
            opacity, sh = opacity[idx], sh[idx]
        dev = comfy.model_management.get_torch_device()
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
        splat = Types.SPLAT(
            t(xyz)[None], t(scale)[None], t(rot)[None],
            t(opacity)[:, None][None], t(sh)[None],
        )
        n = int(splat.positions.shape[1])
        info = {
            "path": path, "count": n, "total": n_total,
            "sh_bands": int(sh.shape[1]), "subsampled": idx is not None,
        }
        log.info("Splat Load PLY: %s -> %d gaussians (K=%d)", path, n, sh.shape[1])
        return IO.NodeOutput(splat, n, json.dumps(info, indent=2))


NODE_CLASS_MAPPINGS = {
    "JarJarSplatLoadPLY": JarJarSplatLoadPLY,
    "JarJarSplatSelectView": JarJarSplatSelectView,
    "JarJarSplatSelectRegion": JarJarSplatSelectRegion,
    "JarJarSplatCutRegion": JarJarSplatCutRegion,
    "JarJarSplatRegionViews": JarJarSplatRegionViews,
    "JarJarSplatRegionRetexture": JarJarSplatRegionRetexture,
    "JarJarSplatTexelSplit": JarJarSplatTexelSplit,
    "JarJarSplatBakeArbitraryViews": JarJarSplatBakeArbitraryViews,
    "JarJarSplatHoleBackfill": JarJarSplatHoleBackfill,
    "JarJarSplatFitPart": JarJarSplatFitPart,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSplatLoadPLY": "JarJar: Load Splat PLY",
    "JarJarSplatSelectView": "JarJar: Splat Select View",
    "JarJarSplatSelectRegion": "JarJar: Splat Select Region",
    "JarJarSplatCutRegion": "JarJar: Splat Cut Region",
    "JarJarSplatRegionViews": "JarJar: Splat Region Views",
    "JarJarSplatRegionRetexture": "JarJar: Splat Region Retexture",
    "JarJarSplatTexelSplit": "JarJar: Splat Texel Split",
    "JarJarSplatBakeArbitraryViews": "JarJar: Splat Bake Arbitrary Views",
    "JarJarSplatHoleBackfill": "JarJar: Splat Hole Backfill",
    "JarJarSplatFitPart": "JarJar: Splat Fit Part",
}
