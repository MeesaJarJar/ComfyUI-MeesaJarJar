"""Pure torch/numpy helpers for splat region editing (P0 + P1).

No ComfyUI imports live here on purpose: everything in this module is testable
with the embedded python alone. The camera math mirrors
``comfy_extras.nodes_gaussian_splat`` exactly:

* ``_render_gaussian`` builds its camera basis from ``camera_info`` in the
  *splat* frame after mapping world ``(x, y, z) -> (x, -y, -z)`` (180 deg
  rotation about X, det +1).
* Perspective projection is ``u = W/2 + f*xc/zc``, ``v = H/2 + f*yc/zc`` with
  ``f = min(W,H)/2 / tan(fov/2) * zoom`` and a front clip at ``zc > 1e-2``.
* Pixel ownership is ``round(u)`` / ``round(v)`` exactly as the rasterizer
  sizes its kernels (``cxr = cx.round()``).

P1 adds: look-at camera construction, deterministic region cameras, liberal
``cameras_json`` parsing, bilinear image sampling, the vectorized multi-view
bake (with facing/inverse-depth weights and a hole-perfect depth test), the
luminance frequency split, feather weights, texel-split children and the
contact sheet composite.

P2 adds: matrix->quaternion (for rotating a part's gaussians), the hole
surface frame shared by backfill and part fitting, a convex-hull uv grid for
the skin graft, and the screen-space colour fallbacks (cv2 inpaint or a
same-row nearest-valid sample).
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

C0 = 0.28209479177387814   # SH band-0 constant (DC -> base RGB)
EPS = 1e-8

__all__ = [
    "C0", "EPS",
    "hex_to_rgb", "sh_to_rgb", "rgb_to_sh_dc",
    "srgb_to_linear", "linear_to_srgb", "luminance",
    "quat_to_mat", "camera_basis", "project_points",
    "look_at_camera_info", "region_cameras",
    "centre_buffers", "mask_to_seed_ids",
    "grow_region", "knn_pca_normals", "pca_frame", "bbox_of",
    "splat_arrays", "make_splat", "subset_splat",
    "complement_splat", "merge_splats", "pad_sh",
    "overlay_composite", "derived_counts",
    "parse_cameras_json", "bilinear_sample", "bake_view_colors", "cull_to_view",
    "psnr_from_sums", "feather_alpha", "knn_mean",
    "preserve_luminance", "max_projected_radius", "split_parents",
    "hole_mask", "contact_sheet", "world_to_splat", "splat_to_world",
    "mat_to_quat", "plane_basis", "hole_surface_frame", "uv_convex_grid",
    "inpaint_plate", "horizontal_valid_sample", "hole_rim_offset",
    "hull_signed_distance",
]


# --------------------------------------------------------------------------- small utils
def hex_to_rgb(value: str) -> tuple[float, float, float]:
    """'#RRGGBB' -> linear-ish 0..1 tuple (same parsing as the core nodes)."""
    h = str(value or "").lstrip("#")
    if len(h) != 6:
        return (0.0, 0.0, 0.0)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def sh_to_rgb(sh: torch.Tensor) -> torch.Tensor:
    """(N, K, 3) SH -> (N, 3) base RGB, clipped (renderer's DC decode)."""
    rgb = sh[:, 0, :] * C0 + 0.5
    return rgb.clamp(0.0, 1.0)


def rgb_to_sh_dc(rgb: torch.Tensor) -> torch.Tensor:
    """(N, 3) display RGB in [0,1] -> SH band-0 coefficients (renderer inverse)."""
    return (rgb - 0.5) / C0


def srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    """Display sRGB -> linear light, exactly like the renderer."""
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    """Linear light -> display sRGB, exactly like the renderer."""
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp_min(0) ** (1 / 2.4) - 0.055)


def luminance(rgb_linear: torch.Tensor) -> torch.Tensor:
    """Rec.709 luminance of linear RGB (..., 3) -> (...)."""
    return (rgb_linear * torch.as_tensor(
        [0.2126, 0.7152, 0.0722], dtype=rgb_linear.dtype,
        device=rgb_linear.device)).sum(-1)


def world_to_splat(p):
    """Three.js world -> splat frame: (x, y, z) -> (x, -y, -z)."""
    return np.asarray(p, np.float32) * np.array([1.0, -1.0, -1.0], np.float32)


def splat_to_world(p):
    """Splat -> three.js world; the same (x,-y,-z) involution."""
    return np.asarray(p, np.float32) * np.array([1.0, -1.0, -1.0], np.float32)



def bbox_of(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(min, max, diagonal) for (N,3) points."""
    pts = np.asarray(points, np.float32)
    if pts.size == 0:
        z = np.zeros(3, np.float32)
        return z, z.copy(), 0.0
    lo, hi = pts.min(0), pts.max(0)
    return lo, hi, float(np.linalg.norm(hi - lo))


def derived_counts(splat):
    """Real lengths per batch item, assuming ``counts`` semantics."""
    if getattr(splat, "counts", None) is not None:
        return [int(c) for c in splat.counts.tolist()]
    return [int(splat.positions.shape[1])] * int(splat.positions.shape[0])


# --------------------------------------------------------------------------- camera
def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    """(N, 4) wxyz -> (N, 3, 3). Verbatim math from the core renderer."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def _view_matrix_t(yaw_deg, pitch_deg, device):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], device=device)
    Rx = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], device=device)
    return Rx @ Ry


def camera_basis(camera_info: dict, device=None):
    """Mirror of ``comfy_extras.nodes_gaussian_splat._camera_basis``.

    Returns a dict in the *splat* frame: eye, target, right (image +x),
    up (image +y = down), fwd (eye -> scene), fov, zoom, is_ortho.
    """
    if not isinstance(camera_info, dict):
        raise ValueError("camera_info must be the LOAD3D_CAMERA dict.")
    device = torch.device("cpu") if device is None else torch.device(device)
    pos, tgt = camera_info.get("position", {}), camera_info.get("target", {})

    def m(d):
        return torch.tensor([float(d.get("x", 0.0)), -float(d.get("y", 0.0)),
                             -float(d.get("z", 0.0))], device=device)

    eye, target = m(pos), m(tgt)

    def mv(v):
        return torch.stack([v[0], -v[1], -v[2]])

    def n(v):
        return v / v.norm().clamp_min(1e-8)

    q = camera_info.get("quaternion")
    if q:
        qwxyz = torch.tensor([float(q.get("w", 1.0)), float(q.get("x", 0.0)),
                              float(q.get("y", 0.0)), float(q.get("z", 0.0))],
                             device=device)
        R = quat_to_mat(qwxyz[None])[0]
        right = n(mv(R[:, 0]))
        up = n(mv(-R[:, 1]))
        fwd = n(mv(-R[:, 2]))
    else:
        fwd = n(target - eye)
        yaw = math.degrees(math.atan2(-float(fwd[0]), float(fwd[2])))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(fwd[1])))))
        W = _view_matrix_t(yaw, pitch, device)
        right, up, fwd = W[0], W[1], W[2]

    return {
        "eye": eye,
        "target": target,
        "right": right,
        "up": up,
        "fwd": fwd,
        "fov": float(camera_info.get("fov", 0) or 0) or 35.0,
        "zoom": float(camera_info.get("zoom", 1.0) or 1.0),
        "is_ortho": str(camera_info.get("cameraType", "")).lower().startswith("ortho"),
    }


def project_points(positions, camera_info: dict, width: int, height: int, device=None):
    """Project splat-frame centres exactly like ``_render_gaussian``.

    ``positions`` is (N,3) torch/numpy in the splat frame (SPLAT.positions).
    Returns dict of float32 tensors on ``device``:
    ``u, v`` (continuous pixel coords, centre at integer+0), ``z`` (camera
    depth), ``valid`` (front clip + rounded pixel in bounds), ``px, py``
    (rounded integer pixels, clamped), ``focal`` and ``basis``.
    """
    dev = torch.device(device) if device is not None else (
        positions.device if torch.is_tensor(positions) else torch.device("cpu"))
    xyz = torch.as_tensor(positions, dtype=torch.float32, device=dev)
    b = camera_basis(camera_info, dev)
    W = torch.stack([b["right"], b["up"], b["fwd"]], 0)      # rows = camera axes
    cam = (xyz - b["eye"]) @ W.T
    xc, yc, zc = cam.unbind(-1)
    f = (min(int(width), int(height)) / 2.0) / math.tan(
        math.radians(b["fov"]) / 2.0) * b["zoom"]
    if b["is_ortho"]:
        s = f / float((b["target"] - b["eye"]).norm().clamp_min(1e-6))
        u = int(width) / 2.0 + s * xc
        v = int(height) / 2.0 + s * yc
    else:
        invz = 1.0 / zc.clamp_min(1e-8)
        u = int(width) / 2.0 + f * xc * invz
        v = int(height) / 2.0 + f * yc * invz
    valid = zc > 1e-2
    px = torch.round(u).long()
    py = torch.round(v).long()
    inb = (px >= 0) & (px < int(width)) & (py >= 0) & (py < int(height))
    valid = valid & inb
    return {
        "u": u, "v": v, "z": zc, "valid": valid,
        "px": px.clamp(0, int(width) - 1), "py": py.clamp(0, int(height) - 1),
        "focal": f, "basis": b,
    }


# --------------------------------------------------------------------------- P1 cameras
def _mat_to_quat_np(m: np.ndarray) -> np.ndarray:
    """(3,3) -> wxyz quaternion; same stable 4-candidate method as the renderer."""
    m00, m11, m22 = m[0, 0], m[1, 1], m[2, 2]
    q2 = np.array([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                   1 - m00 + m11 - m22, 1 - m00 - m11 + m22], np.float64)
    cand = np.stack([
        [q2[0], m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]],
        [m[2, 1] - m[1, 2], q2[1], m[1, 0] + m[0, 1], m[0, 2] + m[2, 0]],
        [m[0, 2] - m[2, 0], m[1, 0] + m[0, 1], q2[2], m[1, 2] + m[2, 1]],
        [m[1, 0] - m[0, 1], m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], q2[3]],
    ], 0)
    q = cand[int(np.argmax(q2))]
    return q / max(float(np.linalg.norm(q)), 1e-12)


def look_at_camera_info(eye, target, fov, zoom=1.0, camera_type="perspective") -> dict:
    """World-frame eye/target -> camera_info dict (renderer's three.js look-at).

    Mirrors ``_lookat_camera_info``: camera local +Z = eye - target, world +Y
    up, quaternion wxyz. Everything in the dict is plain JSON-serializable.
    """
    eye = np.asarray(eye, np.float64).reshape(3)
    target = np.asarray(target, np.float64).reshape(3)
    z = eye - target
    nz = float(np.linalg.norm(z))
    if nz < 1e-9:
        raise ValueError("look_at_camera_info: eye and target are identical")
    z = z / nz
    up0 = np.array([0.0, 1.0, 0.0])
    if abs(float(z @ up0)) > 0.999:
        up0 = np.array([0.0, 0.0, 1.0])
    x = np.cross(up0, z)
    x = x / max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    q = _mat_to_quat_np(np.stack([x, y, z], 1))

    def xyz(v):
        return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}

    return {"position": xyz(eye), "target": xyz(target),
            "quaternion": {"x": float(q[1]), "y": float(q[2]),
                           "z": float(q[3]), "w": float(q[0])},
            "fov": float(fov), "cameraType": str(camera_type), "zoom": float(zoom)}


def region_cameras(frame: dict, count: int = 8, fov: float = 40.0,
                   margin: float = 0.35, seed: int = 0):
    """Deterministic hemisphere of cameras around a region frame.

    ``frame`` is a ``pca_frame`` dict (splat frame). All but two views sit on a
    hemisphere around the region normal at ``1.4x..2.2x`` the region radius
    (scaled by ``1+margin`` as the framing margin); the last two are wider
    context views at ``3x``. The count includes the context views.

    Returns a list of dicts with ``camera_info`` (world frame), ``kind``,
    ``distance``, ``azimuth_deg`` and ``elevation_deg`` (both relative to the
    normal).
    """
    n = int(count)
    if n < 2:
        raise ValueError("region_cameras needs at least 2 views")
    center = np.asarray(frame["center"], np.float64).reshape(3)
    normal = np.asarray(frame["normal"], np.float64).reshape(3)
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    radius = float(frame.get("radius", 0.0) or 0.0)
    if radius <= 1e-6:
        radius = max(float(frame.get("bbox_diag", 0.0)) * 0.5, 1e-4)

    helper = np.array([0.0, 1.0, 0.0]) if abs(float(normal[1])) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(normal, helper)
    t1 = t1 / max(float(np.linalg.norm(t1)), 1e-12)
    t2 = np.cross(normal, t1)
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    n_ctx = 2 if n >= 4 else 0
    n_macro = max(n - n_ctx, 1)
    base_az = float(rng.uniform(0.0, 2.0 * math.pi))
    margin_scale = 1.0 + float(margin)

    center_w = splat_to_world(center)
    out = []

    def add(kind, az, el, dist):
        el = max(0.05, min(math.radians(88.0), el))
        direction = (math.cos(el) * (math.cos(az) * t1 + math.sin(az) * t2)
                     + math.sin(el) * normal)
        eye = center + direction * dist
        world_eye = splat_to_world(eye)
        cam = look_at_camera_info(world_eye, center_w, float(fov))
        out.append({"camera_info": cam, "kind": kind, "distance": float(dist),
                    "azimuth_deg": float(math.degrees(az) % 360.0),
                    "elevation_deg": float(math.degrees(el))})

    for i in range(n_macro):
        step = 2.0 * math.pi / n_macro
        az = base_az + step * i + float(rng.uniform(-0.16, 0.16)) * step
        el = math.radians(22.0 + 46.0 * (i + 0.5) / n_macro
                          + float(rng.uniform(-4.0, 4.0)))
        dist = radius * (1.4 + 0.8 * float(rng.uniform())) * margin_scale
        add("macro", az, el, dist)
    for j in range(n_ctx):
        az = base_az + math.pi + math.pi * j
        el = math.radians(34.0 + 10.0 * float(rng.uniform()))
        add("context", az, el, radius * 3.0 * margin_scale)
    return out


def _camera_xyz(value, where: str) -> dict:
    if isinstance(value, dict):
        try:
            return {"x": float(value.get("x", 0.0)), "y": float(value.get("y", 0.0)),
                    "z": float(value.get("z", 0.0))}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"cameras_json {where} is not numeric: {value!r}") from exc
    if isinstance(value, (list, tuple)) and len(value) == 3:
        return {"x": float(value[0]), "y": float(value[1]), "z": float(value[2])}
    raise ValueError(f"cameras_json {where} must be {{x,y,z}} or [x,y,z], got {value!r}")


def _normalise_camera_info(ci: dict) -> dict:
    """Liberal camera_info normalisation (position/target dicts or eye/target lists)."""
    if not isinstance(ci, dict):
        raise ValueError(f"cameras_json camera entries must be dicts, got {type(ci).__name__}")
    pos = ci.get("position", ci.get("eye"))
    tgt = ci.get("target", ci.get("look_at"))
    if pos is None or tgt is None:
        raise ValueError("cameras_json camera entry needs position+target (or eye+target)")
    out = {
        "position": _camera_xyz(pos, "position"),
        "target": _camera_xyz(tgt, "target"),
        "fov": float(ci.get("fov", 35.0) or 35.0),
        "zoom": float(ci.get("zoom", 1.0) or 1.0),
        "cameraType": str(ci.get("cameraType", "perspective") or "perspective"),
    }
    q = ci.get("quaternion")
    if isinstance(q, dict):
        out["quaternion"] = {"w": float(q.get("w", 1.0)), "x": float(q.get("x", 0.0)),
                             "y": float(q.get("y", 0.0)), "z": float(q.get("z", 0.0))}
    if "useCustomUp" in ci:
        out["useCustomUp"] = bool(ci["useCustomUp"])
    return out


def _camera_entries_from_data(data, default_width, default_height, depth=0):
    if depth > 4:
        raise ValueError("cameras_json nesting is too deep")
    if isinstance(data, dict):
        if "position" in data or "eye" in data:
            ci = _normalise_camera_info(data)
            w = data.get("width", default_width)
            h = data.get("height", default_height)
            return [_entry(ci, w, h, 0)]
        for key in ("cameras", "views", "camera_info", "cameras_json"):
            if key in data:
                w = data.get("width", default_width)
                h = data.get("height", default_height)
                inner = _camera_entries_from_data(data[key], w, h, depth + 1)
                return inner
        raise ValueError(
            "cameras_json dict needs a 'cameras'/'camera_info' list or a single "
            "camera_info with position+target")
    if isinstance(data, (list, tuple)):
        out = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"cameras_json entry {i} must be a dict, got {type(item).__name__}")
            if "camera_info" in item and isinstance(item["camera_info"], dict):
                ci = _normalise_camera_info(item["camera_info"])
                out.append(_entry(ci, item.get("width", default_width),
                                  item.get("height", default_height), i))
            elif "position" in item or "eye" in item:
                # could be a bare camera_info, or coverage meta with eye/target/fov
                if "eye" in item and "position" not in item:
                    fov = float(item.get("fov", 35.0) or 35.0)
                    ci = look_at_camera_info(item["eye"], item["target"], fov,
                                             float(item.get("zoom", 1.0) or 1.0),
                                             str(item.get("cameraType", "perspective")))
                else:
                    ci = _normalise_camera_info(item)
                out.append(_entry(ci, item.get("width", default_width),
                                  item.get("height", default_height), i))
            else:
                raise ValueError(
                    f"cameras_json entry {i} needs 'camera_info' or position/target "
                    f"(or eye/target), got keys {sorted(item)}")
        return out
    raise ValueError(f"cameras_json must be a list or dict, got {type(data).__name__}")


def _entry(ci, width, height, index):
    if width is None or height is None:
        raise ValueError(
            f"cameras_json entry {index} has no width/height and no image size was "
            "supplied to infer them from")
    return {"camera_info": ci, "width": int(width), "height": int(height)}


def parse_cameras_json(cameras_json, default_width: int | None = None,
                       default_height: int | None = None):
    """Parse the cameras_json string into ``[{camera_info,width,height}]``.

    Accepts (liberally):
    * the Region Views output: a list of ``{camera_info, width, height}``;
    * a bare list of camera_info dicts;
    * coverage_json: ``{"camera_info": [{eye,target,fov}, ...], ...}`` with the
      image size supplied as ``default_width``/``default_height``;
    * a single camera_info dict, or ``{"cameras": [...]}``.
    """
    if isinstance(cameras_json, str):
        text = cameras_json.strip()
        if not text:
            raise ValueError("cameras_json is empty; wire the Region Views cameras_json output")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"cameras_json is not valid JSON: {exc}") from exc
    else:
        data = cameras_json
    entries = _camera_entries_from_data(data, default_width, default_height)
    if not entries:
        raise ValueError("cameras_json contains no cameras")
    return entries


# --------------------------------------------------------------------------- buffers
def centre_buffers(positions, camera_info: dict, width: int, height: int,
                   device=None, propagate_px: int = 2):
    """Centre-pixel depth + ID buffers, exactly as the P0 spec describes.

    1. project centres with the renderer's camera math,
    2. ``scatter_reduce(amin)`` depth,
    3. IDs only from splats that sit *on* the front depth (not behind), again
       ``scatter_reduce(amin)``,
    4. fill empty pixels from their 3x3 neighbourhood (max-pool ids, min-pool
       depth) for ``propagate_px`` iterations (2 -> 2 px).

    Returns dict with (H,W) tensors: ``depth`` raw, ``ids`` raw (-1 empty),
    ``ids_fill`` propagated, ``depth_fill`` propagated, ``depth_near`` (7x7 min
    front depth used by the visibility gate), ``proj``.
    """
    dev = torch.device(device) if device is not None else (
        positions.device if torch.is_tensor(positions) else torch.device("cpu"))
    w, h = int(width), int(height)
    proj = project_points(positions, camera_info, w, h, dev)
    ok = proj["valid"]
    flat = proj["py"] * w + proj["px"]
    z = proj["z"]
    idx = torch.arange(int(positions.shape[0]), device=dev, dtype=torch.long)

    depth = torch.full((w * h,), float("inf"), device=dev, dtype=torch.float32)
    depth.scatter_reduce_(0, flat[ok], z[ok], reduce="amin", include_self=True)

    # ID of the nearest splat only: everything deeper than the front depth is
    # an occluded centre and must not own the pixel. The sentinel must be larger
    # than every real id because amin includes self.
    front = ok & (z <= depth[flat] + 1e-6)
    sentinel = int(idx.numel())
    ids = torch.full((w * h,), sentinel, device=dev, dtype=torch.long)
    ids.scatter_reduce_(0, flat[front], idx[front], reduce="amin", include_self=True)
    ids = torch.where(ids >= sentinel, torch.full_like(ids, -1), ids)

    ids_img = ids.view(1, 1, h, w).float()
    dep_img = depth.view(1, 1, h, w)
    ids_fill, depth_fill = ids_img, dep_img
    for _ in range(max(0, int(propagate_px))):
        pooled_ids = F.max_pool2d(ids_fill, 3, 1, 1)
        ids_fill = torch.where(ids_fill < 0, pooled_ids.clamp_min(-1.0), ids_fill)
        pooled_dep = -F.max_pool2d(-depth_fill, 3, 1, 1)     # min over the 3x3 window
        depth_fill = torch.where(torch.isinf(depth_fill), pooled_dep, depth_fill)
    # Nearest front surface around a pixel (7x7 min = 3 px propagation). A
    # pixel can own a deep centre while a nearer surface is covered by
    # neighbouring centres, so the visibility test must compare against the
    # local minimum, not just the exact-pixel depth.
    depth_near = -F.max_pool2d(-dep_img, 7, 1, 3)[0, 0]
    return {
        "depth": depth.view(h, w),
        "ids": ids.view(h, w),
        "ids_fill": ids_fill.view(h, w).long(),
        "depth_fill": depth_fill.view(h, w),
        "depth_near": depth_near,
        "proj": proj,
    }


def mask_to_seed_ids(mask: np.ndarray, buffers: dict, include_hidden: bool,
                     depth_tol: float, grow_px: int = 2):
    """Painted mask -> seed gaussian indices.

    ``mask`` is (H,W) or (1,H,W) in [0,1]; it must match the buffer resolution.
    The mask is dilated by ``grow_px`` before the ID lookup. With
    ``include_hidden=False`` a seed must be within ``depth_tol`` of the nearest
    front depth in its 7x7 neighbourhood (front-most surface only).
    """
    m = np.asarray(mask, np.float32)
    while m.ndim > 2 and m.shape[0] == 1:
        m = m[0]
    if m.ndim != 2:
        raise ValueError(f"mask must be 2D (H,W), got shape {tuple(np.shape(mask))}")
    h, w = buffers["ids_fill"].shape
    if m.shape != (h, w):
        raise ValueError(
            f"mask is {m.shape[1]}x{m.shape[0]} but the camera renders at {w}x{h}; "
            "paint the mask on the exact Select View output (same width/height).")
    if grow_px > 0:
        m = ndimage.binary_dilation(m > 0.5, iterations=int(grow_px)).astype(np.float32)
    else:
        m = (m > 0.5).astype(np.float32)

    ids_np = buffers["ids_fill"].detach().cpu().numpy()
    cand = np.unique(ids_np[m > 0.5])
    cand = cand[cand >= 0].astype(np.int64)
    if cand.size == 0:
        return cand, {"mask_px": int((m > 0.5).sum()), "seeds_visible": 0}

    if include_hidden:
        return cand, {"mask_px": int((m > 0.5).sum()), "seeds_visible": int(cand.size)}

    proj = buffers["proj"]
    z_seed = proj["z"][torch.as_tensor(cand, device=proj["z"].device)].detach().cpu().numpy()
    px = proj["px"][torch.as_tensor(cand, device=proj["px"].device)].detach().cpu().numpy()
    py = proj["py"][torch.as_tensor(cand, device=proj["py"].device)].detach().cpu().numpy()
    # min front depth in the 7x7 window: a nearer covering surface may be owned
    # by a neighbouring centre rather than this exact pixel.
    dep = buffers["depth_near"].reshape(-1)[torch.as_tensor(
        py * w + px, device=buffers["depth_near"].device)]
    dep = dep.detach().cpu().numpy()
    keep = np.isfinite(dep) & (z_seed <= dep + float(depth_tol))
    seeds = cand[keep]
    stats = {
        "mask_px": int((m > 0.5).sum()),
        "seeds_visible": int(seeds.size),
        "seeds_occluded": int(cand.size - seeds.size),
    }
    return seeds, stats


# --------------------------------------------------------------------------- growth
def grow_region(positions: np.ndarray, colours: np.ndarray, seeds: np.ndarray,
                radius: float, color_affinity: float = 0.0, max_count: int = 40000,
                tree=None, centroid: np.ndarray | None = None):
    """KD-tree BFS from seed gaussians, bounded by ``radius`` from the seed set.

    Every accepted gaussian must (a) be reachable from a seed through neighbours
    inside ``radius`` and (b) sit within ``radius`` of the nearest seed (a
    Euclidean ball around the painted seeds). The seed-distance bound is what
    makes ``grow_radius`` a size control: an unbounded BFS floods the whole
    connected surface until ``max_count``, which is not a usable selection.

    With ``color_affinity > 0`` each candidate must also satisfy
    ``||rgb - mean_seed_rgb|| / sqrt(3) <= color_affinity`` (normalized RGB
    distance in [0,1]). Growth stops at ``max_count``; when a frontier would
    overshoot, the candidates closest to the seed centroid are kept.

    Returns (sorted indices, stats dict).
    """
    pos = np.asarray(positions, np.float64)
    n = len(pos)
    seeds = np.unique(np.asarray(seeds, np.int64))
    stats = {"seeds": int(seeds.size), "rounds": 0, "candidates": 0,
             "capped": False, "color_rejected": 0, "distance_rejected": 0}
    if seeds.size == 0 or n == 0:
        return seeds, stats
    radius = float(radius)
    tree = tree if tree is not None else cKDTree(pos)
    seed_tree = cKDTree(pos[seeds])
    limit = max(int(max_count), 1)
    if int(seeds.size) >= limit:
        # keep the most central seeds when the paint itself exceeds the cap
        overshoot = int(seeds.size) > limit
        order = np.argsort(np.linalg.norm(pos[seeds] - pos[seeds].mean(0), axis=1))
        seeds = np.sort(seeds[order[:limit]])
        stats.update({"capped": overshoot, "accepted": int(seeds.size), "rounds": 0})
        return seeds, stats

    visited = np.zeros(n, bool)
    visited[seeds] = True
    accepted = [seeds]
    total = int(seeds.size)

    rgb = np.asarray(colours, np.float32)
    ref = rgb[seeds].mean(0) if color_affinity > 0 else None
    if centroid is None:
        centroid = pos[seeds].mean(0)

    frontier = seeds
    while frontier.size and total < limit:
        stats["rounds"] += 1
        nbrs = tree.query_ball_point(pos[frontier], r=max(radius, 1e-9), workers=-1)
        cand = np.unique(np.concatenate(nbrs)) if len(nbrs) else np.empty(0, np.int64)
        cand = cand[~visited[cand]]
        stats["candidates"] += int(cand.size)
        if cand.size == 0:
            break
        # (b) size bound: keep the ball around the painted seeds
        seed_dist, _ = seed_tree.query(pos[cand], k=1, workers=-1)
        near = seed_dist <= radius + 1e-9
        stats["distance_rejected"] += int((~near).sum())
        cand = cand[near]
        if cand.size == 0:
            break
        if ref is not None:
            dist = np.linalg.norm(rgb[cand] - ref, axis=1) / math.sqrt(3.0)
            keep = dist <= float(color_affinity)
            stats["color_rejected"] += int((~keep).sum())
            cand = cand[keep]
            if cand.size == 0:
                break
        visited[cand] = True
        remaining = limit - total
        if cand.size > remaining:
            order = np.argsort(np.linalg.norm(pos[cand] - centroid, axis=1))
            cand = cand[order[:remaining]]
            stats["capped"] = True
            accepted.append(cand)
            total += int(cand.size)
            break
        accepted.append(cand)
        total += int(cand.size)
        frontier = cand
    out = np.sort(np.concatenate(accepted))
    stats["accepted"] = int(out.size)
    return out, stats


# --------------------------------------------------------------------------- PCA
def knn_pca_normals(points: np.ndarray, tree: cKDTree, all_positions: np.ndarray,
                    k: int = 16) -> np.ndarray:
    """Per-point PCA normals (thinnest covariance axis), k-neighbour hood.

    Same idea as ``splat_coverage_nodes._rep_normals``. ``tree`` must be built
    on ``all_positions``; ``points`` are members of it.
    """
    pts = np.asarray(points, np.float32)
    if len(pts) == 0:
        return np.zeros((0, 3), np.float32)
    k = int(min(max(3, k), len(all_positions)))
    _, idx = tree.query(pts, k=k, workers=-1)
    nb = np.asarray(all_positions, np.float32)[idx]
    c = nb - nb.mean(1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", c, c)
    _, evec = np.linalg.eigh(cov)
    nrm = evec[:, :, 0].astype(np.float32)
    norm = np.linalg.norm(nrm, axis=1, keepdims=True)
    return nrm / np.maximum(norm, EPS)


def pca_frame(points: np.ndarray, normals: np.ndarray | None = None,
              view_dir: np.ndarray | None = None,
              outward_from: np.ndarray | None = None) -> dict:
    """Region frame: centre, normal, bbox, radius.

    ``centre`` is the mean of the points. ``normal`` comes from the mean of the
    per-point PCA normals when supplied, else the region covariance's thinnest
    axis. Its sign is chosen to face ``view_dir`` (camera direction) or, when
    only ``outward_from`` (asset centre) is given, to point away from it.
    """
    pts = np.asarray(points, np.float32)
    if len(pts) == 0:
        z = np.zeros(3, np.float32)
        return {"center": z, "normal": np.array([0, 0, 1], np.float32),
                "bbox_min": z, "bbox_max": z.copy(), "bbox_diag": 0.0,
                "radius": 0.0, "extent": z, "eigenvalues": z}
    center = pts.mean(0).astype(np.float32)
    c = pts - center
    cov = (c.T @ c) / max(len(pts), 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    if normals is not None and len(normals):
        n = np.asarray(normals, np.float32).reshape(-1, 3)
        ref = n[0].copy()
        if np.linalg.norm(ref) < 1e-6:
            ref = vecs[:, 0].astype(np.float32)
        sign = np.where(n @ ref < 0, -1.0, 1.0).astype(np.float32)
        n = (n * sign[:, None]).mean(0)
        normal = n if np.linalg.norm(n) > 1e-4 else vecs[:, 0].astype(np.float32)
    else:
        normal = vecs[:, 0].astype(np.float32)
    normal = normal / max(float(np.linalg.norm(normal)), EPS)
    if view_dir is not None and float(np.dot(normal, view_dir)) < 0:
        normal = -normal
    elif view_dir is None and outward_from is not None and float(
            np.dot(normal, center - np.asarray(outward_from, np.float32))) < 0:
        normal = -normal
    lo, hi, diag = bbox_of(pts)
    radius = float(np.linalg.norm(pts - center, axis=1).max())
    return {
        "center": center, "normal": normal.astype(np.float32),
        "bbox_min": lo, "bbox_max": hi, "bbox_diag": diag,
        "radius": radius,
        "extent": (hi - lo).astype(np.float32),
        "eigenvalues": np.sort(vals).astype(np.float32),
    }


# --------------------------------------------------------------------------- SPLAT helpers
def splat_arrays(splat, require_b1: bool = True):
    """Return (positions, scales, rotations, opacities, sh, counts, length).

    Slices the real ``counts`` length of item 0. Raises for B>1 when
    ``require_b1`` (all P0 edit nodes are B==1).
    """
    b = int(splat.positions.shape[0])
    if require_b1 and b != 1:
        raise ValueError(
            f"Splat region editing supports batch size 1, got {b}. "
            "Split the batch (e.g. with a per-item node) before selecting regions.")
    n = derived_counts(splat)[0]
    return (splat.positions[0, :n], splat.scales[0, :n],
            splat.rotations[0, :n], splat.opacities[0, :n],
            splat.sh[0, :n], getattr(splat, "counts", None), n)


def pad_sh(sh: torch.Tensor, k: int) -> torch.Tensor:
    """Zero-pad (N,K,3) SH to K=k (bands above the source stay zero)."""
    if sh.shape[1] >= k:
        return sh
    pad = sh.new_zeros(sh.shape[0], k - sh.shape[1], sh.shape[2])
    return torch.cat([sh, pad], dim=1)


def make_splat(positions, scales, rotations, opacities, sh, template):
    """Build a B=1 SPLAT of the same class as ``template`` (duck-typed).

    ``template`` is a SPLAT instance and supplies the type only; the module
    never imports ComfyUI itself.
    """
    t = template if isinstance(template, type) else type(template)
    pos = torch.as_tensor(positions)
    scl = torch.as_tensor(scales)
    rot = torch.as_tensor(rotations)
    op = torch.as_tensor(opacities)
    sh_t = torch.as_tensor(sh)
    if op.ndim == 1:
        op = op[:, None]
    return t(pos[None], scl[None], rot[None], op[None], sh_t[None], counts=None)


def subset_splat(splat, idx):
    """Gather a subset of item 0, preserving SH bands and device."""
    if int(splat.positions.shape[0]) != 1:
        raise ValueError("subset_splat supports batch size 1 only.")
    n = derived_counts(splat)[0]
    i = torch.as_tensor(np.asarray(idx, np.int64), device=splat.positions.device)
    if i.numel() and (int(i.min()) < 0 or int(i.max()) >= n):
        raise IndexError("subset index out of range")
    pos = splat.positions[0, :n][i]
    scl = splat.scales[0, :n][i]
    rot = splat.rotations[0, :n][i]
    op = splat.opacities[0, :n][i]
    sh = splat.sh[0, :n][i]
    return type(splat)(pos[None], scl[None], rot[None], op[None], sh[None], counts=None)


def complement_splat(splat, idx):
    """All item-0 splats except ``idx``."""
    n = derived_counts(splat)[0]
    mask = np.ones(n, bool)
    mask[np.asarray(idx, np.int64)] = False
    return subset_splat(splat, np.flatnonzero(mask))


def merge_splats(*splats):
    """Concatenate B=1 SPLATs (padding SH to the highest degree)."""
    gs = [g for g in splats if g is not None]
    if not gs:
        raise ValueError("merge_splats needs at least one splat")
    for g in gs:
        if int(g.positions.shape[0]) != 1:
            raise ValueError("merge_splats supports batch size 1 only.")
    k = max(int(g.sh.shape[2]) for g in gs)
    dev = gs[0].positions.device
    pos = torch.cat([g.positions[0, :derived_counts(g)[0]].to(dev) for g in gs], 0)
    scl = torch.cat([g.scales[0, :derived_counts(g)[0]].to(dev) for g in gs], 0)
    rot = torch.cat([g.rotations[0, :derived_counts(g)[0]].to(dev) for g in gs], 0)
    # tolerate legacy (B,N) opacities as well as the spec's (B,N,1)
    op = torch.cat([g.opacities[0, :derived_counts(g)[0]].reshape(-1, 1).to(dev)
                    for g in gs], 0)
    sh = torch.cat([pad_sh(g.sh[0, :derived_counts(g)[0]].to(dev), k) for g in gs], 0)
    return type(gs[0])(pos[None], scl[None], rot[None], op[None], sh[None], counts=None)


# --------------------------------------------------------------------------- overlay
def overlay_composite(view_rgb, red_rgb, red_threshold: float = 0.15,
                      ghost: float = 0.15, red_weight: float = 0.82):
    """Ghost the full view and paint the red layer over it (coverage-node look).

    ``view_rgb`` / ``red_rgb`` are (H,W,3) tensors or arrays in [0,1]; the red
    layer is black outside the region, so ``max(rgb) > threshold`` selects it.
    Background in the ghost is dimmed to ``ghost`` too, matching
    ``splat_coverage_nodes.py``'s missed-surface overlay.
    """
    base = torch.as_tensor(view_rgb, dtype=torch.float32).clone()
    red = torch.as_tensor(red_rgb, dtype=torch.float32).to(base.device)
    out = base * float(ghost)
    m = red.max(dim=-1).values > float(red_threshold)
    out[m] = float(red_weight) * red[m] + (1.0 - float(red_weight)) * out[m]
    return out.clamp(0, 1)


# --------------------------------------------------------------------------- P1 bake
def cull_to_view(positions, camera_info, width: int, height: int,
                 margin_px: int | None = None, device=None):
    """Indices of splats whose centre is inside the frame plus a kernel margin.

    Workaround for a rasterizer limitation: ``_render_gaussian`` slabs the
    whole splat set by depth and stops after two slabs whose front contribution
    is entirely off-screen. For close-up cameras the nearest surface can be
    outside the narrow frame, which blanks the render. Culling to the frustum
    (plus the maximum kernel radius, so edge footprints survive) makes close
    views correct and is also faster. ``margin_px`` defaults to half the short
    side, comfortably above the renderer's kernel cap (min(W,H)//16).
    """
    w, h = int(width), int(height)
    m = int(margin_px) if margin_px is not None else max(96, min(w, h) // 2)
    proj = project_points(positions, camera_info, w, h, device)
    keep = ((proj["z"] > 1e-2) & (proj["u"] >= -m) & (proj["u"] < w + m)
            & (proj["v"] >= -m) & (proj["v"] < h + m))
    return torch.nonzero(keep, as_tuple=False).flatten()


def bilinear_sample(image, u, v):
    """Bilinear sample an (H,W,3) image at continuous pixel coords (u=x, v=y).

    The renderer's pixel centres are at integer coordinates, so u=12.0 is the
    centre of pixel 12. Out-of-range coords clamp to the border (callers use the
    projection's ``valid`` mask for correctness).
    """
    img = (image if torch.is_tensor(image)
           else torch.as_tensor(image, dtype=torch.float32)).to(dtype=torch.float32)
    h, w = int(img.shape[0]), int(img.shape[1])
    u = torch.as_tensor(u, dtype=torch.float32, device=img.device).reshape(-1)
    v = torch.as_tensor(v, dtype=torch.float32, device=img.device).reshape(-1)
    x0 = torch.floor(u).long()
    y0 = torch.floor(v).long()
    fx = (u - x0.to(u.dtype))[:, None]
    fy = (v - y0.to(v.dtype))[:, None]
    x0c, x1c = x0.clamp(0, w - 1), (x0 + 1).clamp(0, w - 1)
    y0c, y1c = y0.clamp(0, h - 1), (y0 + 1).clamp(0, h - 1)
    p00, p10 = img[y0c, x0c], img[y0c, x1c]
    p01, p11 = img[y1c, x0c], img[y1c, x1c]
    return ((p00 * (1 - fx) + p10 * fx) * (1 - fy)
            + (p01 * (1 - fx) + p11 * fx) * fy)


def bake_view_colors(positions, entries, images, depth_positions, device=None,
                     normals=None, tol=0.01):
    """Vectorized multi-view colour bake for a set of gaussians.

    For every camera: project ``positions`` with the P0 projection, build a
    front depth buffer from ``depth_positions`` (usually region+remainder, so
    the hole's removed shell does not block the region), keep samples with
    ``z <= front_depth + tol``, bilinear-sample the target image, and weight by
    the per-point facing times inverse depth.

    Facing uses ``|normal . view_dir|``. PCA normals have an arbitrary sign and
    closed assets have inward-facing interior walls, so a signed dot would drop
    the chest interior from a whole-model bake; visibility is already enforced
    by the depth test. A small floor keeps grazing-but-visible splats sampled.

    Returns a dict with the weighted mean display RGB (weighted mean of linear
    samples, re-encoded), sample counts, the raw weighted sums (for PSNR-style
    residuals) and per-camera stats.
    """
    dev = torch.device(device) if device is not None else (
        positions.device if torch.is_tensor(positions) else torch.device("cpu"))
    pos = torch.as_tensor(positions, dtype=torch.float32, device=dev)
    dep_pos = torch.as_tensor(depth_positions, dtype=torch.float32, device=dev)
    nrm = None if normals is None else torch.as_tensor(
        normals, dtype=torch.float32, device=dev).reshape(-1, 3)
    n = int(pos.shape[0])
    sum_w = torch.zeros(n, device=dev, dtype=torch.float32)
    sum_rgb = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    sum_rgb2 = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    sum_rgb_lin = torch.zeros(n, 3, device=dev, dtype=torch.float32)
    counts = torch.zeros(n, device=dev, dtype=torch.long)
    per_camera = []
    tol = float(tol)

    for i, entry in enumerate(entries):
        ci = entry["camera_info"]
        w, h = int(entry["width"]), int(entry["height"])
        img = torch.as_tensor(images[i], dtype=torch.float32, device=dev)
        if tuple(img.shape[:2]) != (h, w):
            raise ValueError(
                f"image {i} is {img.shape[1]}x{img.shape[0]} but its camera entry is {w}x{h}")
        bufs = centre_buffers(dep_pos, ci, w, h, device=dev, propagate_px=2)
        proj = project_points(pos, ci, w, h, device=dev)
        px, py = proj["px"], proj["py"]
        front = bufs["depth_near"][py, px]
        vis = proj["valid"] & (proj["z"] <= front + tol)
        rgb = bilinear_sample(img, proj["u"], proj["v"])
        if nrm is not None:
            eye = proj["basis"]["eye"]
            direction = eye[None, :] - pos
            direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            facing = (nrm * direction).sum(-1).abs().clamp_min(0.02)
        else:
            facing = torch.ones(n, device=dev, dtype=torch.float32)
        wgt = facing * (1.0 / proj["z"].clamp_min(1e-4)) * vis.to(torch.float32)
        sum_w += wgt
        sum_rgb += wgt[:, None] * rgb
        sum_rgb2 += wgt[:, None] * rgb * rgb
        sum_rgb_lin += wgt[:, None] * srgb_to_linear(rgb)
        counts += (wgt > 0).to(torch.long)
        per_camera.append({
            "index": i,
            "in_front": int(vis.sum()),
            "sampled": int((wgt > 0).sum()),
            "sampled_fraction": float((wgt > 0).float().mean()) if n else 0.0,
        })
    mean_lin = sum_rgb_lin / sum_w.clamp_min(EPS)[:, None]
    mean_rgb = linear_to_srgb(mean_lin.clamp(0.0, 1.0))
    return {
        "rgb": mean_rgb, "mean_linear": mean_lin, "sum_w": sum_w,
        "sum_rgb": sum_rgb, "sum_rgb2": sum_rgb2,
        "counts": counts, "per_camera": per_camera, "n": n,
        "sampled": int((counts > 0).sum()),
        "sampled_fraction": float((counts > 0).float().mean()) if n else 0.0,
    }


def psnr_from_sums(target_rgb, bake, mask=None) -> float:
    """PSNR (dB) of a constant per-gaussian colour against the baked samples."""
    sw, srgb, srgb2 = bake["sum_w"], bake["sum_rgb"], bake["sum_rgb2"]
    if mask is not None:
        m = torch.as_tensor(mask, device=sw.device, dtype=torch.bool)
        sw, srgb, srgb2 = sw[m], srgb[m], srgb2[m]
        target_rgb = target_rgb[m]
    num = (target_rgb.square() * sw[:, None] - 2.0 * target_rgb * srgb + srgb2).sum()
    den = 3.0 * sw.sum()
    if float(den) <= 0.0:
        return float("nan")
    mse = float(num / den)
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10(1.0 / mse))


def feather_alpha(points, others, feather_world: float):
    """smoothstep(dist / feather_world) from each point to the nearest other.

    Returns 1 where there is nothing to feather against (empty ``others`` or a
    zero feather width).
    """
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    oth = np.asarray(others, np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0, np.float32)
    if len(oth) == 0 or float(feather_world) <= 0.0:
        return np.ones(len(pts), np.float32)
    d, _ = cKDTree(oth).query(pts, k=1, workers=-1)
    t = np.clip(d / float(feather_world), 0.0, 1.0).astype(np.float32)
    return t * t * (3.0 - 2.0 * t)


def knn_mean(values, points, k: int = 12):
    """k-nearest-neighbour mean of a scalar field over points (geometric low-pass)."""
    vals = (values.detach().cpu().numpy() if torch.is_tensor(values)
            else np.asarray(values))
    vals = vals.reshape(-1).astype(np.float64)
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    n = len(vals)
    if n == 0:
        return np.zeros(0, np.float32)
    if pts.shape[0] != n:
        raise ValueError(f"knn_mean: {n} values but {pts.shape[0]} points")
    kk = int(min(max(2, int(k)), n))
    if kk < 2:
        return vals.astype(np.float32)
    tree = cKDTree(pts)
    _, idx = tree.query(pts, k=kk, workers=-1)
    return vals[idx].mean(1).astype(np.float32)


def preserve_luminance(old_rgb, new_rgb, points, k: int = 12,
                       max_clamp_fraction: float = 0.05):
    """Frequency-split lighting transfer from old colours onto new colours.

    ``new_lum_final = highpass(new_lum) + lowpass(old_lum)`` in linear light,
    with chroma taken from ``new_rgb``. If the per-point rescale would clamp for
    more than ``max_clamp_fraction`` of the region, fall back to matching the
    mean luminance and report it (never silently explode).
    """
    if not torch.is_tensor(old_rgb):
        old_rgb = torch.as_tensor(old_rgb, dtype=torch.float32)
    if not torch.is_tensor(new_rgb):
        new_rgb = torch.as_tensor(new_rgb, dtype=torch.float32, device=old_rgb.device)
    else:
        new_rgb = new_rgb.to(old_rgb.device)
    old_lin = srgb_to_linear(old_rgb.clamp(0.0, 1.0))
    new_lin = srgb_to_linear(new_rgb.clamp(0.0, 1.0))
    old_lum = luminance(old_lin)
    new_lum = luminance(new_lin)
    lp_old = torch.as_tensor(knn_mean(old_lum, points, k), device=old_rgb.device)
    lp_new = torch.as_tensor(knn_mean(new_lum, points, k), device=old_rgb.device)
    target = new_lum - lp_new + lp_old
    ratio = target / new_lum.clamp_min(1e-4)
    clamped = (ratio < 0.05) | (ratio > 20.0) | ~torch.isfinite(ratio)
    clamp_fraction = float(clamped.to(torch.float32).mean())
    mean_old = float(old_lum.mean())
    mean_new = float(new_lum.mean())
    fallback = (clamp_fraction > float(max_clamp_fraction)
                or mean_new < 1e-4 or not math.isfinite(mean_new))
    if fallback:
        target = new_lum * (mean_old / max(mean_new, 1e-4))
        mode = "mean_match_fallback"
    else:
        mode = "frequency_split"
    scale = (target / new_lum.clamp_min(1e-4)).clamp(0.05, 20.0)
    out = linear_to_srgb((new_lin * scale[:, None]).clamp(0.0, 1.0))
    info = {
        "mode": mode,
        "lowpass_k": int(min(max(2, int(k)), max(len(old_lum), 2))),
        "clamped_fraction": clamp_fraction,
        "mean_lum_old": mean_old,
        "mean_lum_new": mean_new,
        "mean_lum_final": float(luminance(srgb_to_linear(out)).mean()),
    }
    return out, info


def max_projected_radius(positions, scales, entries, device=None):
    """Max over cameras of the projected Gaussian radius (px): f*max(scale)/z."""
    dev = torch.device(device) if device is not None else (
        positions.device if torch.is_tensor(positions) else torch.device("cpu"))
    pos = torch.as_tensor(positions, dtype=torch.float32, device=dev)
    smax = torch.as_tensor(scales, dtype=torch.float32, device=dev).max(-1).values
    rmax = torch.zeros(pos.shape[0], device=dev, dtype=torch.float32)
    for entry in entries:
        proj = project_points(pos, entry["camera_info"], entry["width"],
                              entry["height"], device=dev)
        r = proj["focal"] * smax / proj["z"].clamp_min(1e-6)
        r = torch.where(proj["valid"], r, torch.zeros_like(r))
        rmax = torch.maximum(rmax, r)
    return rmax


def split_parents(positions, scales, rotations, opacities, sh, max_r_px,
                  target_px: float = 3.0, max_children: int = 8,
                  opacity_mode: str = "preserve"):
    """Texel-split every gaussian into a cube grid of children.

    ``k = clamp(ceil((r_px/target_px)^2), 1, max_children)`` picks the grid
    ``m^3`` with ``m = ceil(cbrt(k))`` (m in 1..3, so 1/8/27 children; other
    ``max_children`` values use the largest cube that fits). Children sit on
    the parent's local covariance axes, spanning the parent's +-1 sigma box,
    with ``scale/m`` and the same rotation/SH.

    ``opacity_mode``:
    * ``"preserve"`` (default): ``1-(1-a)^(1/n)`` so the n children composite
      back to the parent's alpha. With TripoSplat's median opacity 0.977 the
      spec's ``a/n`` would drop 4 overlapping children to alpha 0.41 and
      regress the rendered PSNR; for small alpha both agree to first order.
    * ``"divide"``: the literal ``a / child_count`` from the P1 spec.
    """
    pos = torch.as_tensor(positions, dtype=torch.float32)
    scl = torch.as_tensor(scales, dtype=torch.float32, device=pos.device)
    rot = torch.as_tensor(rotations, dtype=torch.float32, device=pos.device)
    op = torch.as_tensor(opacities, dtype=torch.float32, device=pos.device)
    if op.ndim == 1:
        op = op[:, None]
    sh_t = torch.as_tensor(sh, dtype=torch.float32, device=pos.device)
    r = torch.as_tensor(max_r_px, dtype=torch.float32, device=pos.device).reshape(-1)
    n = int(pos.shape[0])
    if r.numel() != n:
        raise ValueError(f"split_parents: {n} gaussians but {r.numel()} radii")
    max_m = 1
    while (max_m + 1) ** 3 <= int(max_children):
        max_m += 1
    max_m = max(1, min(3, max_m))
    k = torch.ceil((r / max(float(target_px), 1e-3)) ** 2).clamp(1, int(max_children))
    m = torch.ceil(torch.pow(k.to(torch.float64), 1.0 / 3.0)).to(torch.long)
    m = m.clamp(1, max_m)

    out = {"positions": [], "scales": [], "rotations": [], "opacities": [],
           "sh": [], "parent": [], "grid": []}
    for mm in range(1, max_m + 1):
        idx = torch.nonzero(m == mm, as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        if mm == 1:
            out["positions"].append(pos[idx])
            out["scales"].append(scl[idx])
            out["rotations"].append(rot[idx])
            out["opacities"].append(op[idx])
            out["sh"].append(sh_t[idx])
            out["parent"].append(idx)
            out["grid"].append(torch.ones(idx.numel(), device=pos.device, dtype=torch.long))
            continue
        gp = idx.numel()
        R = quat_to_mat(rot[idx])                                  # (Ng,3,3)
        p = pos[idx]
        s = scl[idx]
        # grid coords in [-1+1/m, 1-1/m] * sigma: the m children tile +-1 sigma
        g = ((torch.arange(mm, device=pos.device, dtype=torch.float32) + 0.5)
             / mm - 0.5) * 2.0
        gx, gy, gz = torch.meshgrid(g, g, g, indexing="ij")
        local = torch.stack([gx, gy, gz], -1).reshape(1, mm ** 3, 3) * s[:, None, :]
        world = p[:, None, :] + torch.einsum("nij,ncj->nci", R, local)
        child_scale = (s / mm)[:, None, :].expand(gp, mm ** 3, 3)
        if str(opacity_mode) == "divide":
            child_op = (op[idx] / mm ** 3)[:, None, :].expand(gp, mm ** 3, 1)
        else:
            a = op[idx].clamp(1e-6, 1.0 - 1e-6)
            op_child = 1.0 - torch.pow(1.0 - a, 1.0 / (mm ** 3))
            child_op = op_child[:, None, :].expand(gp, mm ** 3, 1)
        child_rot = rot[idx][:, None, :].expand(gp, mm ** 3, 4)
        child_sh = sh_t[idx][:, None, :, :].expand(gp, mm ** 3, sh_t.shape[1], 3)
        out["positions"].append(world.reshape(-1, 3))
        out["scales"].append(child_scale.reshape(-1, 3))
        out["rotations"].append(child_rot.reshape(-1, 4))
        out["opacities"].append(child_op.reshape(-1, 1))
        out["sh"].append(child_sh.reshape(-1, sh_t.shape[1], 3))
        out["parent"].append(idx[:, None].expand(gp, mm ** 3).reshape(-1))
        out["grid"].append(torch.full((gp * mm ** 3,), mm ** 3, device=pos.device,
                                      dtype=torch.long))

    def _cat(key, shape, dtype):
        vals = out[key]
        if vals:
            return torch.cat(vals, 0).to(dtype)
        return torch.zeros(0, *shape, device=pos.device, dtype=dtype)

    return {
        "positions": _cat("positions", (3,), torch.float32),
        "scales": _cat("scales", (3,), torch.float32),
        "rotations": _cat("rotations", (4,), torch.float32),
        "opacities": _cat("opacities", (1,), torch.float32),
        "sh": _cat("sh", (sh_t.shape[1], 3), torch.float32),
        "parent": _cat("parent", (), torch.long),
        "grid": _cat("grid", (), torch.long),
    }


def hole_mask(full_alpha, remainder_alpha, dilate_px: int = 3, region_alpha=None):
    """1 where the full splat covers a pixel but the remainder does not (the hole).

    ``region_alpha`` (the removed region's own coverage) is optional and is
    unioned in. In the P1 contract the cut leaves a shallow backing surface
    behind the lock, so ``~remainder`` alone marks only a rim; adding the
    removed region's footprint gives the mask that actually covers the removed
    region. Both terms require the *full* splat to cover the pixel, so the mask
    never extends over the background.

    Dilated by ``dilate_px`` (3 px per the P1 contract) so a thin residual shell
    at the boundary is included.
    """
    def _np(a):
        if torch.is_tensor(a):
            a = a.detach().float().cpu().numpy()
        a = np.asarray(a, np.float32)
        while a.ndim > 2 and a.shape[0] == 1:
            a = a[0]
        return a
    fa, ra = _np(full_alpha), _np(remainder_alpha)
    if fa.shape != ra.shape:
        raise ValueError(f"hole_mask: alpha shapes differ ({fa.shape} vs {ra.shape})")
    m = (fa > 0.5) & (ra < 0.5)
    if region_alpha is not None:
        rg = _np(region_alpha)
        if rg.shape != fa.shape:
            raise ValueError(f"hole_mask: region alpha shape {rg.shape} != {fa.shape}")
        m = m | ((fa > 0.5) & (rg > 0.5))
    if m.any() and int(dilate_px) > 0:
        m = ndimage.binary_dilation(m, iterations=int(dilate_px))
    return m.astype(np.float32)


def contact_sheet(images, masks, cols: int = 3, tint=(1.0, 0.12, 0.78),
                  outline=(0.10, 1.0, 0.30), gap: float = 0.08):
    """3-column contact sheet with the hole mask tinted and outlined."""
    imgs = (images if torch.is_tensor(images) else torch.as_tensor(images)).float().detach().cpu()
    ms = (masks if torch.is_tensor(masks) else torch.as_tensor(masks)).float().detach().cpu()
    b, h, w = int(imgs.shape[0]), int(imgs.shape[1]), int(imgs.shape[2])
    if tuple(ms.shape[:3]) != (b, h, w):
        raise ValueError(f"contact_sheet: {b} images {h}x{w} but masks {tuple(ms.shape)}")
    cols = max(1, int(cols))
    rows = int(math.ceil(b / cols))
    canvas = torch.full((rows * h, cols * w, 3), float(gap), dtype=torch.float32)
    tint_t = torch.tensor(tint, dtype=torch.float32)
    out_t = torch.tensor(outline, dtype=torch.float32)
    for i in range(b):
        tile = imgs[i].clone()
        m = (ms[i].detach().cpu().numpy() > 0.5)
        if m.any():
            tile[m] = tile[m] * 0.55 + tint_t * 0.45
            edge = m & ~ndimage.binary_erosion(m, iterations=2)
            tile[edge] = out_t
        r, c = divmod(i, cols)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    return canvas.clamp(0.0, 1.0)


# --------------------------------------------------------------------------- P2 rotation
def mat_to_quat(m) -> torch.Tensor:
    """(N, 3, 3) rotation matrices -> (N, 4) wxyz, inverse of ``quat_to_mat``.

    Uses the same stable four-candidate construction as the P1 numpy helper
    (pick the largest diagonal candidate instead of dividing by a small
    trace). Input need not be perfectly orthonormal; the result is normalised.
    """
    r = torch.as_tensor(m, dtype=torch.float32).reshape(-1, 3, 3).to(torch.float64)
    if r.shape[0] == 0:
        return torch.zeros(0, 4, dtype=torch.float32)
    m00, m01, m02 = r[:, 0, 0], r[:, 0, 1], r[:, 0, 2]
    m10, m11, m12 = r[:, 1, 0], r[:, 1, 1], r[:, 1, 2]
    m20, m21, m22 = r[:, 2, 0], r[:, 2, 1], r[:, 2, 2]
    q2 = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                      1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1)
    cand = torch.stack([
        torch.stack([q2[:, 0], m21 - m12, m02 - m20, m10 - m01], -1),
        torch.stack([m21 - m12, q2[:, 1], m10 + m01, m02 + m20], -1),
        torch.stack([m02 - m20, m10 + m01, q2[:, 2], m12 + m21], -1),
        torch.stack([m10 - m01, m02 + m20, m12 + m21, q2[:, 3]], -1),
    ], 1)                                             # (N, 4, 4) candidates
    idx = q2.argmax(-1)
    q = cand[torch.arange(r.shape[0], device=r.device), idx]
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return q.to(torch.float32)


# --------------------------------------------------------------------------- P2 hole frame
def plane_basis(normal, up_hint=None) -> dict:
    """Orthonormal surface frame from a normal and an up hint.

    Returns ``normal``, ``up`` (up_hint projected into the plane), ``tangent``
    (``normal x up``) and ``matrix`` whose columns are
    ``[normal, up, tangent]`` (det +1). This is the part attachment frame:
    part ``+x -> normal``, ``+y -> up``, ``+z -> tangent``.
    ``up_hint`` defaults to the splat-frame world up ``(0, -1, 0)``.
    """
    n = np.asarray(normal, np.float64).reshape(3)
    n = n / max(float(np.linalg.norm(n)), EPS)
    h = (np.array([0.0, -1.0, 0.0]) if up_hint is None
         else np.asarray(up_hint, np.float64).reshape(3))
    h = h - n * float(n @ h)
    if float(np.linalg.norm(h)) < 1e-5:
        # up hint parallel to the normal: pick the least-aligned world axis
        cand = np.eye(3)[int(np.argmin(np.abs(n)))]
        h = cand - n * float(n @ cand)
    up = h / max(float(np.linalg.norm(h)), EPS)
    tan = np.cross(n, up)
    tan = tan / max(float(np.linalg.norm(tan)), EPS)
    up = np.cross(tan, n)                    # re-orthogonalise (numerical)
    up = up / max(float(np.linalg.norm(up)), EPS)
    mat = np.stack([n, up, tan], 1)
    return {"normal": n.astype(np.float32), "up": up.astype(np.float32),
            "tangent": tan.astype(np.float32), "matrix": mat.astype(np.float64),
            "det": float(np.linalg.det(mat))}


def hole_rim_offset(points, center, normal, tangent, up, r_hole,
                    camera_info=None, width=None, height=None,
                    band=(1.15, 2.1), percentile: float = 90.0) -> tuple:
    """Depth of the intact surface around a hole, relative to its centre.

    Samples the remainder in a ring just outside the hole radius, drops the
    cut wall / interior (anything more than ``0.5*r_hole`` behind the centre),
    and optionally keeps only camera-visible points (so a back wall seen
    through the hole cannot win). Returns
    ``(offset_along_normal, mode, point_count)``.

    The 90th percentile is the outer panel surface: the median of a ring on a
    curved, cut panel is biased toward the cut walls, while the maximum picks
    up protruding straps. Used by both P2 nodes so they agree on where the
    surface is.
    """
    p = np.asarray(points, np.float64).reshape(-1, 3)
    c = np.asarray(center, np.float64).reshape(3)
    n = np.asarray(normal, np.float64).reshape(3)
    t = np.asarray(tangent, np.float64).reshape(3)
    u = np.asarray(up, np.float64).reshape(3)
    r = max(float(r_hole), 1e-6)
    d = (p - c) @ n
    lat = np.hypot((p - c) @ t, (p - c) @ u)
    m = ((lat >= float(band[0]) * r) & (lat <= float(band[1]) * r)
         & (d > -0.5 * r))
    mode = "ring"
    if camera_info is not None and width and height and len(p):
        try:
            bufs = centre_buffers(torch.as_tensor(p, dtype=torch.float32), camera_info,
                                  int(width), int(height))
            proj = bufs["proj"]
            z = proj["z"].detach().cpu().numpy()
            px = proj["px"].detach().cpu().numpy()
            py = proj["py"].detach().cpu().numpy()
            front = bufs["depth_near"].reshape(-1)[torch.as_tensor(
                py * int(width) + px)].detach().cpu().numpy()
            tol = max(0.01 * float(r), 1e-4)
            vis = (z <= front + tol) & proj["valid"].detach().cpu().numpy()
            if (m & vis).sum() >= 32:
                m = m & vis
                mode = "ring_visible"
        except Exception:
            mode = "ring"
    if int(m.sum()) < 64:
        m = (lat <= float(band[1]) * r) & (d > -0.5 * r)
        mode += "_wide"
    if int(m.sum()) < 16:
        return 0.0, "fallback_zero", int(m.sum())
    return float(np.percentile(d[m], float(percentile))), mode, int(m.sum())


def hole_surface_frame(region_points, remainder_points, region_scales=None,
                       up_hint=None, k: int = 16, camera_info=None,
                       width=None, height=None) -> dict:
    """Local surface frame + collar ring for a cut hole (shared P2 helper).

    The normal is the mean of kNN PCA normals over the region, sign-flipped
    away from the asset bbox centre (exactly like ``Cut Region``). The collar
    is the remainder band within a few gaussian radii of the region (this node
    pair does not receive the Cut collar output). ``rim_d`` is the depth of the
    intact surface in a ring just outside the hole, relative to the region
    centre -- i.e. the plane the part/graft should sit on.
    """
    rp = np.asarray(region_points, np.float32).reshape(-1, 3)
    mp = np.asarray(remainder_points, np.float32).reshape(-1, 3)
    if len(rp) == 0:
        raise ValueError("hole_surface_frame: empty region")
    union = np.concatenate([rp, mp], 0) if len(mp) else rp.copy()
    lo, hi, diag = bbox_of(union)
    diagonal = max(float(diag), 1e-6)
    asset_center = (lo + hi) * 0.5
    tree = cKDTree(union.astype(np.float64))
    normals = knn_pca_normals(rp, tree, union, k=k)
    frame = pca_frame(rp, normals=normals, outward_from=asset_center)
    n = np.asarray(frame["normal"], np.float64)
    basis = plane_basis(n, up_hint)
    n = basis["normal"].astype(np.float64)
    tangent = basis["tangent"].astype(np.float64)
    up = basis["up"].astype(np.float64)

    if region_scales is not None and len(region_scales):
        med_sigma = float(np.median(np.linalg.norm(
            np.asarray(region_scales, np.float64), axis=1)))
    else:
        med_sigma = 0.0025 * diagonal
    med_sigma = max(med_sigma, 1e-6)

    if len(mp):
        rtree = cKDTree(rp.astype(np.float64))
        dist_all, _ = rtree.query(mp, k=1, workers=-1)
        # The cut margin removed everything closer, so the minimum is exactly
        # the gap the graft has to bridge to reach the collar.
        gap = float(dist_all.min())
        # Match the Cut collar band width (margin + 0.02*diag) so the copied
        # scale/rotation statistics are not biased toward the cut wall.
        r_collar = gap + 0.02 * diagonal
        r_collar = max(r_collar, 2.0 * gap, 4.0 * med_sigma)
        r_collar = min(r_collar, 0.08 * diagonal)
        collar_idx = np.flatnonzero(dist_all <= r_collar + 1e-9)
        if collar_idx.size < 32:
            kk = min(512, len(mp))
            near = np.argsort(np.linalg.norm(mp - frame["center"], axis=1))[:kk]
            collar_idx = np.sort(near)
    else:
        gap = 0.0
        r_collar = 0.0
        collar_idx = np.zeros(0, np.int64)
    collar = mp[collar_idx].astype(np.float32) if collar_idx.size else np.zeros(
        (0, 3), np.float32)

    r_hole = float(np.percentile(np.hypot(
        (rp.astype(np.float64) - frame["center"]) @ tangent,
        (rp.astype(np.float64) - frame["center"]) @ up), 95)) if len(rp) else 0.0
    if len(mp):
        rim_d, surface_mode, ring_n = hole_rim_offset(
            mp, frame["center"], n, tangent, up, r_hole,
            camera_info=camera_info, width=width, height=height)
    else:
        rim_d, surface_mode, ring_n = 0.0, "no_remainder", 0
    return {
        "center": frame["center"].astype(np.float32),
        "normal": basis["normal"], "up": basis["up"], "tangent": basis["tangent"],
        "matrix": basis["matrix"], "det": basis["det"],
        "rim_d": float(rim_d), "surface_mode": surface_mode, "ring_points": int(ring_n),
        "r_hole": float(r_hole),
        "collar": collar, "collar_index": collar_idx,
        "collar_distance": (np.zeros(0, np.float32) if not len(mp)
                            else np.sort(dist_all[dist_all <= r_collar])),
        "gap": float(gap), "r_collar": float(r_collar),
        "med_sigma": float(med_sigma), "bbox_diag": diagonal,
        "asset_center": asset_center.astype(np.float32),
        "region_frame": frame,
    }


# --------------------------------------------------------------------------- P2 graft grid
def uv_convex_grid(points_uv, spacing: float, grow: float = 0.0,
                   max_points: int = 200000) -> dict:
    """Square grid over a 2D convex hull, optionally expanded outward.

    ``grow`` offsets every hull half-plane outward (a convex Minkowski-ish
    dilation), so the graft can overlap the cut margin between the region and
    the collar. The grid spacing doubles as needed when the point count would
    exceed ``max_points`` (the spec's 200k clamp).
    """
    uv = np.asarray(points_uv, np.float64).reshape(-1, 2)
    lo, hi = uv.min(0), uv.max(0)
    span = np.maximum(hi - lo, 1e-6)
    sp = max(float(spacing), 1e-6)
    used_hull = False
    try:
        if len(uv) >= 3:
            hull = ConvexHull(uv)
            eq = hull.equations
            nrm = np.linalg.norm(eq[:, :2], axis=1)
            eq = eq / nrm[:, None]
            used_hull = True
        else:
            raise ValueError("degenerate")
    except Exception:
        eq = None
        used_hull = False
    pts = np.zeros((0, 2), np.float64)
    for _ in range(12):
        xs = np.arange(lo[0] - grow, hi[0] + grow + sp, sp)
        ys = np.arange(lo[1] - grow, hi[1] + grow + sp, sp)
        if xs.size == 0 or ys.size == 0:
            break
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        cand = np.stack([gx.ravel(), gy.ravel()], -1)
        if used_hull:
            inside = (cand @ eq[:, :2].T + eq[:, 2][None, :] <= grow + 1e-9).all(1)
            pts = cand[inside]
        else:
            pts = cand
        if pts.shape[0] <= int(max_points):
            break
        sp *= math.sqrt(pts.shape[0] / float(max_points))
    if pts.shape[0] > int(max_points):        # final hard guard
        take = np.linspace(0, pts.shape[0] - 1, int(max_points)).astype(np.int64)
        pts = pts[take]
    return {"uv": pts.astype(np.float32), "spacing": float(sp),
            "grow": float(grow), "hull_area": float(
                span[0] * span[1] * (0.785 if used_hull else 1.0)),
            "used_hull": bool(used_hull)}


def hull_signed_distance(points_uv, hull_uv) -> np.ndarray:
    """Signed distance of 2D points to a convex hull (positive outside).

    Inside the hull the value is the (negative) distance to the nearest edge;
    outside it is the distance to the expanded polygon edge. Used to keep the
    graft opaque over the hole and feather only where it overlaps the collar.
    """
    pts = np.asarray(points_uv, np.float64).reshape(-1, 2)
    hull = np.asarray(hull_uv, np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.zeros(0, np.float64)
    try:
        if len(hull) < 3:
            raise ValueError("degenerate hull")
        eq = ConvexHull(hull).equations
    except Exception:
        # axis-aligned bbox fallback
        lo, hi = hull.min(0), hull.max(0)
        d = np.maximum(np.maximum(lo[None] - pts, pts - hi[None]), 0.0)
        inside = np.all((pts >= lo[None]) & (pts <= hi[None]), axis=1)
        out = np.linalg.norm(d, axis=1)
        if inside.any():
            out[inside] = -np.minimum(
                np.minimum(pts[inside] - lo[None], hi[None] - pts[inside]), axis=1).min(1)
        return out.astype(np.float32)
    nrm = np.linalg.norm(eq[:, :2], axis=1)
    eq = eq / nrm[:, None]
    vals = pts @ eq[:, :2].T + eq[:, 2][None, :]
    return vals.max(1).astype(np.float32)


# --------------------------------------------------------------------------- P2 colour fallback
def _as_hwc(image):
    if torch.is_tensor(image):
        a = image.detach().float().cpu().numpy()
    else:
        a = np.asarray(image, np.float32)
    a = np.asarray(a, np.float32)
    while a.ndim > 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    if a.ndim != 3 or a.shape[-1] < 3:
        raise ValueError(f"image must be (H,W,3), got {a.shape}")
    return np.ascontiguousarray(a[..., :3], np.float32)


def _row_nearest_plate(image, hole_mask):
    """Replace masked pixels with the nearest valid pixel in the same row.

    Rows without a valid pixel borrow the nearest valid row. Returns
    ``(filled_image, moved_fraction, max_shift_px, fallback_rows)``.
    """
    img = _as_hwc(image).copy()
    m = np.asarray(hole_mask).astype(bool)
    h, w = m.shape
    valid_rows = np.flatnonzero((~m).any(1))
    if valid_rows.size == 0:
        fill = np.median(img.reshape(-1, 3), axis=0).astype(np.float32)
        img[m] = fill
        return img, 1.0, float(w), 0
    moves = []
    fallback_rows = 0
    for r in np.unique(np.nonzero(m)[0]):
        cols = np.flatnonzero(~m[r])
        row = r
        if cols.size == 0:
            row = int(valid_rows[int(np.argmin(np.abs(valid_rows - r)))])
            cols = np.flatnonzero(~m[row])
            fallback_rows += 1
        targets = np.flatnonzero(m[r])
        pos = np.searchsorted(cols, targets)
        left = cols[np.clip(pos - 1, 0, len(cols) - 1)]
        right = cols[np.clip(pos, 0, len(cols) - 1)]
        pick = np.where(np.abs(left - targets) <= np.abs(right - targets), left, right)
        img[r, targets] = img[row, pick]
        moves.append(np.abs(pick - targets))
    moved = np.concatenate(moves) if moves else np.zeros(0)
    return (img, float(m.sum()) / max(float((~m).sum() + m.sum()), 1.0),
            float(moved.max()) if moved.size else 0.0, int(fallback_rows))


def horizontal_valid_sample(image, hole_mask, u, v) -> dict:
    """Sample an image at (u,v), replacing hole pixels with the same-row plate.

    This is the P2 fallback used when no inpainted/generated plate is wired:
    the pre-cut render still contains the old part, so its pixels under the
    region alpha are replaced by the nearest valid pixel on the same scanline
    (same idea as the validated prototype).
    """
    img = _as_hwc(image)
    m = np.asarray(hole_mask).astype(bool)
    h, w = m.shape
    uu = np.clip(np.rint(np.asarray(u, np.float64)), 0, w - 1).astype(np.int64)
    vv = np.clip(np.rint(np.asarray(v, np.float64)), 0, h - 1).astype(np.int64)
    out = np.zeros((uu.size, 3), np.float32)
    moved = 0
    for r in np.unique(vv):
        q = np.flatnonzero(vv == r)
        cols = np.flatnonzero(~m[r])
        row = int(r)
        if cols.size == 0:
            valid_rows = np.flatnonzero((~m).any(1))
            row = int(valid_rows[int(np.argmin(np.abs(valid_rows - r)))])
            cols = np.flatnonzero(~m[row])
        pos = np.searchsorted(cols, uu[q])
        left = cols[np.clip(pos - 1, 0, len(cols) - 1)]
        right = cols[np.clip(pos, 0, len(cols) - 1)]
        pick = np.where(np.abs(left - uu[q]) <= np.abs(right - uu[q]), left, right)
        if row == r:
            moved += int(m[r, uu[q]].sum())
        out[q] = img[row, pick]
    return {"rgb": out, "mode": "render_horizontal_nearest",
            "moved_fraction": float(moved / max(uu.size, 1))}


def inpaint_plate(image, hole_mask, radius: int = 5) -> dict:
    """Screen-space inpaint of a plate.

    Uses OpenCV Telea when available (the spec's first choice), else the
    same-row nearest-valid fill. Returns the full filled image plus the mode
    and hole statistics.
    """
    img = _as_hwc(image)
    m = np.asarray(hole_mask).astype(bool)
    hole_px = int(m.sum())
    if hole_px == 0:
        return {"image": img, "mode": "none", "hole_px": 0,
                "moved_fraction": 0.0, "max_shift_px": 0.0}
    try:
        import cv2
        u8 = (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        filled = cv2.inpaint(u8, (m.astype(np.uint8) * 255), float(radius),
                             cv2.INPAINT_TELEA)
        return {"image": filled.astype(np.float32) / 255.0, "mode": "cv2_telea",
                "hole_px": hole_px, "radius_px": int(radius),
                "moved_fraction": 1.0, "max_shift_px": 0.0}
    except Exception:
        filled, moved, max_shift, fallback_rows = _row_nearest_plate(img, m)
        return {"image": filled, "mode": "horizontal_row_fill", "hole_px": hole_px,
                "moved_fraction": float(moved), "max_shift_px": float(max_shift),
                "fallback_rows": int(fallback_rows)}

