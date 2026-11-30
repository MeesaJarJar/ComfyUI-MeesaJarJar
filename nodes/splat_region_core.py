"""Pure torch/numpy helpers for splat region editing (P0).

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

Helpers cover: camera basis + projection, centre-pixel depth/ID buffers,
mask -> seed ids, KD-tree region growth (optional colour gate), PCA frame,
SPLAT subset/merge/pad, and the ghost+red overlay composite.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import cKDTree

C0 = 0.28209479177387814   # SH band-0 constant (DC -> base RGB)
EPS = 1e-8

__all__ = [
    "C0", "EPS",
    "hex_to_rgb", "sh_to_rgb",
    "quat_to_mat", "camera_basis", "project_points",
    "centre_buffers", "mask_to_seed_ids",
    "grow_region", "knn_pca_normals", "pca_frame", "bbox_of",
    "splat_arrays", "make_splat", "subset_splat",
    "complement_splat", "merge_splats", "pad_sh",
    "overlay_composite", "derived_counts",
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

    ``template`` supplies the type only (``Types.SPLAT``); the module never
    imports ComfyUI itself.
    """
    t = template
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
    op = torch.cat([g.opacities[0, :derived_counts(g)[0]].to(dev) for g in gs], 0)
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
