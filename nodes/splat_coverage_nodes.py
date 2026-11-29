"""JarJarSplatCoverageViews - plan and render a multi-view set for a splat PLY.

The node:
  1. loads a gaussian-splat PLY with ComfyUI's own parser,
  2. voxelizes the surface and keeps only potentially visible voxels,
  3. audits a 15-view turntable with a torch depth pass,
  4. adds exterior / surface-targeted / interior cameras until 95% of the
     candidate-reachable surface is covered,
  5. renders every selected view with ComfyUI's Render Splat rasterizer.

Output: IMAGE batch + coverage JSON + view count + final coverage.
"""

import json
import logging
import math
import os

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import IO
from comfy_extras.nodes_gaussian_splat import (
    _lookat_camera_info,
    _parse_ply_gaussian,
    _render_gaussian,
)

log = logging.getLogger("jarjar")
_C0 = 0.28209479177387814
_EPS = 1e-8


# --------------------------------------------------------------------------- splat data
def _load_ply(path):
    with open(path, "rb") as fh:
        data = fh.read()
    xyz, scale, rot, opacity, sh = _parse_ply_gaussian(data)
    return dict(xyz=np.asarray(xyz, np.float32),
                scale=np.asarray(scale, np.float32),
                rot=np.asarray(rot, np.float32),
                opacity=np.asarray(opacity, np.float32).reshape(-1),
                sh=np.asarray(sh, np.float32))


def _surface_filter(s, min_opacity):
    scale = s["scale"]
    ss = np.sort(scale, axis=1)
    eff = np.sqrt(ss[:, 2] * ss[:, 1])
    max_scale = ss[:, 2]
    keep = (s["opacity"] > float(min_opacity)) & np.isfinite(s["xyz"]).all(1)
    if keep.any():
        cap = np.quantile(max_scale[keep], 0.999)
        keep &= max_scale <= cap
    return keep, eff


# --------------------------------------------------------------------------- coverage
def _voxelize(pos, col, rad, pitch):
    idx = np.floor((pos - pos.min(0)) / pitch).astype(np.int64)
    _, inv = np.unique(idx, axis=0, return_inverse=True)
    n = int(inv.max()) + 1
    cnt = np.bincount(inv)
    pp = np.zeros((n, 3), np.float32)
    np.add.at(pp, inv, pos); pp /= cnt[:, None]
    cc = np.zeros((n, 3), np.float32)
    np.add.at(cc, inv, col); cc /= cnt[:, None]
    rr = np.zeros(n, np.float32)
    np.maximum.at(rr, inv, rad)
    rr = np.maximum(rr, pitch * 0.55)
    return pp, cc, rr, n


def _pvs_mask(pos, pitch):
    """Potentially visible surface: sealed occupancy shell touching outside air."""
    mn = pos.min(0) - 6 * pitch
    idx = np.floor((pos - mn) / pitch).astype(np.int64)
    shape = idx.max(0) + 7
    occ = np.zeros(shape, bool)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    st = ndimage.generate_binary_structure(3, 1)
    occ = ndimage.binary_closing(occ, st, iterations=1)
    lab, _ = ndimage.label(~occ, structure=np.ones((3, 3, 3)))
    b = np.unique(np.concatenate([
        lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
        lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    b = b[b > 0]
    outside = np.isin(lab, b)
    near = ndimage.binary_dilation(outside, structure=st) & occ
    return near[idx[:, 0], idx[:, 1], idx[:, 2]]


def _look(eye, target, fov, res):
    """World-space look-at; returns (u,v,z,valid,focal)."""
    eye = np.asarray(eye, np.float64)
    target = np.asarray(target, np.float64)
    fwd = target - eye
    fwd /= max(np.linalg.norm(fwd), _EPS)
    up = np.array([0.0, 1.0, 0.0])
    if abs(float(fwd @ up)) > 0.99:
        up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= max(np.linalg.norm(right), _EPS)
    up2 = np.cross(right, fwd)
    rel = None
    return fwd, right, up2, (res / 2.0) / math.tan(math.radians(fov) / 2.0)


def _project(points, eye, target, fov, res):
    fwd, right, up, focal = _look(eye, target, fov, res)
    rel = points - np.asarray(eye, np.float32)
    xc = rel @ right.astype(np.float32)
    yc = rel @ up.astype(np.float32)
    zc = rel @ fwd.astype(np.float32)
    ok = zc > 1e-3
    u = res * 0.5 + (xc / np.maximum(zc, 1e-3)) * focal
    v = res * 0.5 - (yc / np.maximum(zc, 1e-3)) * focal
    ok &= (u >= 0) & (u < res) & (v >= 0) & (v < res)
    return u, v, zc, ok, focal


def _visible(points, eye, target, fov, res, tol, device):
    """Depth-buffer visibility for voxel representatives."""
    xyz = torch.as_tensor(points, device=device, dtype=torch.float32)
    eye_t = torch.as_tensor(eye, device=device, dtype=torch.float32)
    target_t = torch.as_tensor(target, device=device, dtype=torch.float32)
    fwd = target_t - eye_t
    fwd = fwd / fwd.norm().clamp_min(_EPS)
    up = torch.tensor([0.0, 1.0, 0.0], device=device)
    if abs(float(fwd @ up)) > 0.99:
        up = torch.tensor([0.0, 0.0, 1.0], device=device)
    right = torch.linalg.cross(fwd, up)
    right = right / right.norm().clamp_min(_EPS)
    up2 = torch.linalg.cross(right, fwd)
    focal = (res * 0.5) / math.tan(math.radians(fov) / 2.0)
    rel = xyz - eye_t
    xc = rel @ right
    yc = rel @ up2
    zc = rel @ fwd
    ok = zc > 1e-3
    u = res * 0.5 + (xc / zc.clamp_min(1e-3)) * focal
    v = res * 0.5 - (yc / zc.clamp_min(1e-3)) * focal
    ok &= (u >= 0) & (u < res) & (v >= 0) & (v < res)

    pix = (v.long().clamp(0, res - 1) * res + u.long().clamp(0, res - 1))
    zbuf = torch.full((res * res,), float("inf"), device=device)
    offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    for dx, dy in offsets:
        p = pix + dx + dy * res
        m = ok & (p >= 0) & (p < res * res)
        zbuf.scatter_reduce_(0, p[m], zc[m], reduce="amin", include_self=True)
    vis = torch.zeros_like(ok)
    for dx, dy in offsets:
        p = pix + dx + dy * res
        m = ok & (p >= 0) & (p < res * res)
        vis |= m & (zc <= zbuf[p.clamp(0, res * res - 1)] + tol)
    return vis


def _orbit(center, radius, n_az, elevs):
    out = []
    for el_deg in elevs:
        el = math.radians(el_deg)
        for i in range(n_az):
            az = 2.0 * math.pi * i / n_az
            eye = center + radius * np.array([
                math.cos(el) * math.sin(az), math.sin(el),
                math.cos(el) * math.cos(az)])
            out.append((eye.astype(np.float32), center.astype(np.float32)))
    return out


def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi),
                     np.cos(phi),
                     np.sin(theta) * np.sin(phi)], 1)


def _dedup(cams):
    seen, out = set(), []
    for eye, target in cams:
        k = (tuple(np.round(eye, 2)), tuple(np.round(target, 2)))
        if k in seen:
            continue
        seen.add(k); out.append((eye, target))
    return out


def _rep_normals(world, kd, pp, k=16):
    """PCA normal for each voxel representative (direction sign is arbitrary)."""
    _, idx = kd.query(pp, k=k, workers=-1)
    nb = world[idx]
    c = nb - nb.mean(1, keepdims=True)
    cov = c.transpose(0, 2, 1) @ c
    _, evec = np.linalg.eigh(cov)
    return evec[:, :, 0].astype(np.float32)


def _random_group(pp, center, extent, orbit_r, kd, rng, count, min_dist):
    """A randomized but spatially stratified group of valid cameras."""
    mn, mx = pp.min(0), pp.max(0)
    cams = []
    n_orbit = max(1, min(count, int(round(count * 0.65))))
    offset = rng.uniform(0, 2 * math.pi)

    # randomized ring: one camera per azimuth sector, random elevation/radius
    for j in range(n_orbit):
        for _attempt in range(40):
            az = offset + 2 * math.pi * j / n_orbit + rng.normal(0, 0.14)
            el = math.radians(rng.uniform(-20, 75))
            rad = orbit_r * rng.uniform(0.85, 1.45)
            eye = center + rad * np.array([
                math.cos(el) * math.sin(az), math.sin(el),
                math.cos(el) * math.cos(az)])
            target = center.copy()
            if kd.query(eye)[0] >= 0.02 * extent:
                cams.append((eye.astype(np.float32), target.astype(np.float32)))
                break
        else:
            az = offset + 2 * math.pi * j / n_orbit
            eye = center + orbit_r * np.array([math.sin(az), 0.0, math.cos(az)])
            cams.append((eye.astype(np.float32), center.copy()))

    # remaining cameras: random surface-targeted or free-space views
    for _ in range(count - n_orbit):
        for _attempt in range(40):
            if rng.random() < 0.55:
                target = pp[int(rng.integers(len(pp)))].copy()
                d = rng.normal(size=3)
                d /= max(float(np.linalg.norm(d)), 1e-8)
                eye = target + d * (extent * rng.uniform(0.6, 1.5))
            else:
                eye = np.array([rng.uniform(mn[i], mx[i]) for i in range(3)])
                target = pp[int(rng.integers(len(pp)))].copy()
            v = eye - target
            dist = float(np.linalg.norm(v))
            if dist < min_dist and dist > 1e-6:
                eye = target + v / dist * min_dist
            if np.linalg.norm(eye - target) < 0.1 * extent:
                continue
            if kd.query(eye)[0] < 0.02 * extent:
                continue
            cams.append((eye.astype(np.float32), target.astype(np.float32)))
            break
        else:
            az = 2 * math.pi * rng.random()
            eye = center + orbit_r * np.array([math.sin(az), 0.0, math.cos(az)])
            cams.append((eye.astype(np.float32), center.copy()))
    return cams


def _random_greedy_group(vis_list, group_size, rng):
    """Randomized greedy group: pick among the top-gain cameras at each step."""
    n = len(vis_list)
    if n == 0:
        return [], None
    covered = torch.zeros_like(vis_list[0])
    available = np.ones(n, bool)
    chosen = []
    for _ in range(group_size):
        gains = np.array([int((v & ~covered).sum().item()) if available[i] else -1
                          for i, v in enumerate(vis_list)])
        top = np.argsort(gains)[-min(10, n):]
        top = top[gains[top] > 0]
        if len(top) == 0:
            break
        p = gains[top].astype(np.float64)
        p /= p.sum()
        i = int(rng.choice(top, p=p))
        chosen.append(i)
        covered |= vis_list[i]
        available[i] = False
    return chosen, covered


def _candidates(pp, unc, normals, center, extent, pitch, kd, rng, orbit_r, min_dist):
    cand = _orbit(center, orbit_r, 24, [-20, 0, 20, 40, 60, 80])
    if len(unc) == 0:
        return _dedup(cand)

    labels = DBSCAN(eps=0.07 * extent, min_samples=6).fit_predict(pp[unc])
    clusters = []
    for lab in set(labels):
        if lab < 0:
            continue
        ids = unc[labels == lab]
        clusters.append(ids)
    clusters.sort(key=lambda x: -len(x))
    dirs = _fib_dirs(18)
    for ids in clusters[:8]:
        pts = pp[ids]
        reps = [pts[0]]
        for _ in range(min(6, len(pts) - 1)):
            d = np.min(np.linalg.norm(pts[:, None, :] - np.array(reps)[None], axis=2), axis=1)
            reps.append(pts[int(np.argmax(d))])
        for target in reps:
            for r in (0.35, 0.55, 0.8):
                for d in dirs:
                    eye = target + d * (r * extent)
                    if kd.query(eye)[0] < 0.025 * extent:
                        continue
                    cand.append((eye.astype(np.float32), target.astype(np.float32)))

    # front-on cameras along each uncovered surface normal (both sides)
    step_n = max(1, len(unc) // 220)
    for i in unc[::step_n]:
        n = normals[i]
        if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-6:
            continue
        n = n / np.linalg.norm(n)
        for sign in (1.0, -1.0):
            for d in (0.28, 0.45, 0.65):
                eye = pp[i] + sign * n * (d * extent)
                if kd.query(eye)[0] < 0.02 * extent:
                    continue
                cand.append((eye.astype(np.float32), pp[i].astype(np.float32)))

    # free-space interior cameras aimed at the nearest real uncovered surface
    step = max(pitch, 0.03 * extent)
    grid = np.stack(np.meshgrid(
        np.arange(pp[:, 0].min() + 0.08 * extent, pp[:, 0].max() - 0.08 * extent, step),
        np.arange(pp[:, 1].min() + 0.08 * extent, pp[:, 1].max() - 0.08 * extent, step),
        np.arange(pp[:, 2].min() + 0.08 * extent, pp[:, 2].max() - 0.08 * extent, step),
        indexing="ij"), -1).reshape(-1, 3)
    if len(grid) > 20000:
        grid = grid[rng.choice(len(grid), 20000, replace=False)]
    gd, _ = kd.query(grid, workers=-1)
    free = grid[gd > 0.025 * extent]
    unc_tree = cKDTree(pp[unc])
    step_i = max(1, len(free) // 240)
    for eye in free[::step_i]:
        dist, j = unc_tree.query(eye)
        if dist > 0.12 * extent:
            cand.append((eye.astype(np.float32), pp[unc[j]].astype(np.float32)))

    cand = _dedup(cand)
    # keep object-framed views: push cameras back to the minimum distance
    if min_dist > 0:
        pushed = []
        for eye, target in cand:
            v = eye - target
            d = np.linalg.norm(v)
            if d < min_dist and d > 1e-6:
                eye = target + v / d * min_dist
            if kd.query(eye)[0] < 0.01 * extent:
                continue
            pushed.append((eye.astype(np.float32), target.astype(np.float32)))
        cand = _dedup(pushed)
    if len(cand) > 900:
        idx = rng.choice(len(cand), 900, replace=False)
        cand = [cand[i] for i in idx]
    return cand


# --------------------------------------------------------------------------- node
class JarJarSplatCoverageViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatCoverageViews",
            display_name="JarJar: Splat Coverage Views",
            category="JarJar/3D",
            description=(
                "Load a gaussian-splat PLY, audit surface visibility, then add cameras until "
                "95% of the potentially visible surface is covered (or the candidate ceiling is "
                "reached). Renders every selected view with ComfyUI's anisotropic gaussian "
                "rasterizer. Outputs an RGB/RGBA IMAGE batch, a 10% ghost + red missed-surface "
                "overlay batch, and coverage/camera JSON."
            ),
            inputs=[
                IO.String.Input("ply_path", default="", multiline=False,
                                tooltip="Splat PLY path. Absolute, or relative to the ComfyUI output folder."),
                IO.Int.Input("width", default=512, min=128, max=1536, step=8),
                IO.Int.Input("height", default=512, min=128, max=1536, step=8),
                IO.Float.Input("target_coverage", default=0.95, min=0.5, max=1.0, step=0.01,
                               tooltip="Target fraction of potentially visible surface. If the candidate ceiling is lower, the planner covers the ceiling and reports it."),
                IO.Int.Input("max_views", default=80, min=1, max=200, step=1,
                             tooltip="Maximum total views. If this is below the baseline count, the turntable is skipped and every view is chosen for coverage."),
                IO.Combo.Input("camera_mode", options=["greedy", "smart"],
                               default="greedy",
                               tooltip="greedy: coverage-first next-best-view. smart: randomized camera groups weighted toward high-gain candidates; the best-coverage group wins."),
                IO.Int.Input("smart_groups", default=10, min=1, max=50, step=1,
                             tooltip="Smart mode: how many random camera groups to test. The best-coverage group is rendered."),
                IO.Int.Input("seed", default=0, min=0, max=2147483647, step=1, advanced=True,
                             tooltip="Random seed for smart mode."),
                IO.Int.Input("initial_azimuths", default=5, min=0, max=16, step=1, advanced=True,
                             tooltip="Baseline turntable: azimuths per elevation ring. 0 = no static baseline; every camera is chosen for coverage."),
                IO.Float.Input("min_camera_distance", default=0.70, min=0.0, max=2.0, step=0.05, advanced=True,
                               tooltip="Minimum camera distance as a fraction of the bbox diagonal. Keeps views object-framed; 0 allows close-up/interior cameras."),
                IO.Float.Input("voxel_size", default=0.0, min=0.0, max=10.0, step=0.001, advanced=True,
                               tooltip="0 = automatic (bbox diagonal / 100)."),
                IO.Float.Input("fov", default=45.0, min=10.0, max=100.0, step=1.0),
                IO.Float.Input("min_opacity", default=0.5, min=0.0, max=1.0, step=0.01, advanced=True),
                IO.Int.Input("audit_res", default=256, min=128, max=768, step=32, advanced=True),
                IO.Color.Input("background", default="#000000"),
                IO.Boolean.Input("transparent", default=False,
                                 tooltip="Render RGBA with a transparent background. Save Image preserves the alpha channel."),
                IO.Float.Input("render_min_opacity", display_name="render_opacity_cutoff",
                               default=0.01, min=0.0, max=0.5, step=0.01,
                               tooltip="Cull splats below this opacity from the final render. 0.01 keeps almost everything; raise to remove faint haze/floaters."),
                IO.Float.Input("splat_scale", display_name="splat_size",
                               default=1.0, min=0.1, max=5.0, step=0.05,
                               tooltip="Multiplier on each projected Gaussian footprint. 1.0 = physical; 0.7-0.9 = smaller/crisper; above 1 = softer/fuller."),
                IO.Float.Input("sharpen", display_name="splat_sharpness",
                               default=2.0, min=1.0, max=8.0, step=0.5,
                               tooltip="Bias overlapping splats toward the nearest one. 1.0 = physical blend; 2-4 = crisper texture; very high values look hard."),
            ],
            outputs=[
                IO.Image.Output(display_name="images"),
                IO.Image.Output(display_name="missed_images"),
                IO.String.Output(display_name="coverage_json"),
                IO.Int.Output(display_name="view_count"),
                IO.Float.Output(display_name="final_coverage"),
            ],
        )

    @classmethod
    def execute(cls, ply_path, width, height, target_coverage, max_views,
                camera_mode, smart_groups, seed,
                initial_azimuths, min_camera_distance, voxel_size, fov, min_opacity, audit_res,
                background, transparent, render_min_opacity, splat_scale, sharpen) -> IO.NodeOutput:
        ply_path = (ply_path or "").strip().strip('"').strip("'")
        if not ply_path:
            raise ValueError("JarJarSplatCoverageViews needs a ply_path.")
        if not os.path.isabs(ply_path):
            ply_path = os.path.join(folder_paths.get_output_directory(), ply_path)
        if not os.path.isfile(ply_path):
            raise ValueError(f"Splat PLY not found: {ply_path}")

        dev = comfy.model_management.get_torch_device()
        rng = np.random.default_rng(0)
        s = _load_ply(ply_path)
        audit_keep, eff = _surface_filter(s, min_opacity)
        a_xyz = s["xyz"][audit_keep]
        a_scale = s["scale"][audit_keep]
        a_rot = s["rot"][audit_keep]
        a_opacity = s["opacity"][audit_keep]
        a_sh = s["sh"][audit_keep]
        # planner works in world space (three.js Y-up); the renderer consumes splat frame
        world = a_xyz * np.array([1.0, -1.0, -1.0], np.float32)
        reff = eff[audit_keep]

        bbox = world.max(0) - world.min(0)
        extent = float(np.linalg.norm(bbox))
        pitch = float(voxel_size) if voxel_size > 0 else max(extent / 100.0, 1e-4)
        pvs = _pvs_mask(world, pitch)
        # audit uses the potentially visible shell only
        world, reff, a_sh = world[pvs], reff[pvs], a_sh[pvs]
        col = np.clip(0.5 + _C0 * a_sh[:, 0, :], 0, 1)
        pp, cc, rr, nv = _voxelize(world, col, np.maximum(reff * 2.0, pitch * 0.55), pitch)
        if nv == 0:
            raise ValueError("No potentially visible surface voxels (try lower min_opacity).")

        # render uses the full splat set (minus near-transparent noise), not the audit shell
        render_keep = np.isfinite(s["xyz"]).all(1) & (s["opacity"] > float(render_min_opacity))
        r_xyz = s["xyz"][render_keep]
        r_scale = s["scale"][render_keep]
        r_rot = s["rot"][render_keep]
        r_opacity = s["opacity"][render_keep]
        r_sh = s["sh"][render_keep]

        center = ((pp.min(0) + pp.max(0)) / 2).astype(np.float32)
        kd = cKDTree(world)
        orbit_r = (0.5 * extent) / math.tan(math.radians(fov) / 2.0) * 1.15
        tol = max(0.004, pitch * 0.5)
        rng = np.random.default_rng(int(seed))
        initial = []
        covered = torch.zeros(nv, dtype=torch.bool, device=dev)
        planned = []
        group_scores = []
        cov0 = 0.0
        union_frac = None
        reach_cov = None
        goal = float(target_coverage)

        if camera_mode == "smart":
            group_size = max(1, int(max_views))
            unc = np.arange(nv)
            normals = _rep_normals(world, kd, pp)
            cand = _candidates(pp, unc, normals, center, extent, pitch, kd, rng, orbit_r,
                               float(min_camera_distance) * extent)
            vis_list = [_visible(pp, e, t, fov, audit_res, tol, dev) for e, t in cand]
            union = torch.zeros(nv, dtype=torch.bool, device=dev)
            for v in vis_list:
                union |= v
            union_frac = float(union.float().mean())
            best = None
            for g in range(max(1, int(smart_groups))):
                chosen, gcov = _random_greedy_group(vis_list, group_size, rng)
                if not chosen:
                    continue
                cams = [cand[i] for i in chosen]
                score = float(gcov.float().mean())
                group_scores.append({"group": g, "coverage": score,
                                     "cameras": len(cams)})
                if best is None or score > best["score"]:
                    best = dict(score=score, cams=cams, cov=gcov, group=g)
            if best is None:
                raise ValueError("Smart mode could not place any valid cameras.")
            covered = best["cov"]
            planned = [{"eye": e.tolist(), "target": t.tolist(),
                        "group": best["group"]} for e, t in best["cams"]]
            final_cov = best["score"]
            reach_cov = final_cov / max(union_frac, 1e-9)
            goal = min(float(target_coverage), union_frac)
            log.info("Splat coverage (smart): %d groups of %d, best %.1f%%",
                     len(group_scores), group_size, final_cov * 100)
        else:
            initial = _orbit(center, orbit_r, int(initial_azimuths), [-10, 15, 40])
            if len(initial) > max_views:
                # no room for a turntable: let the coverage planner choose every view
                initial = []
            for eye, target in initial:
                covered |= _visible(pp, eye, target, fov, audit_res, tol, dev)
            cov0 = float(covered.float().mean())
            log.info("Splat coverage: %d points -> %d voxels, initial %.1f%%",
                     len(world), nv, cov0 * 100)

            unc = np.flatnonzero(~covered.cpu().numpy())
            normals = _rep_normals(world, kd, pp)
            cand = _candidates(pp, unc, normals, center, extent, pitch, kd, rng, orbit_r,
                               float(min_camera_distance) * extent)
            vis_list = []
            for eye, target in cand:
                vis_list.append(_visible(pp, eye, target, fov, audit_res, tol, dev))
            union = torch.zeros_like(covered)
            for v in vis_list:
                union |= v
            union_frac = float(union.float().mean())
            log.info("Splat coverage: %d candidates, union %.1f%%", len(cand), union_frac * 100)

            max_new = max(0, int(max_views) - len(initial))
            goal = min(float(target_coverage), union_frac)
            for _step in range(max_new):
                gains = [int((v & ~covered).sum().item()) for v in vis_list]
                best_i = int(np.argmax(gains)); gain = gains[best_i]
                if gain < max(4, nv // 5000):
                    break
                eye, target = cand[best_i]
                covered |= vis_list[best_i]
                reach = float(covered.float().mean()) / max(union_frac, 1e-9)
                planned.append({"eye": eye.tolist(), "target": target.tolist(), "gain": gain,
                                "coverage": float(covered.float().mean()),
                                "reachable": reach})
                if float(covered.float().mean()) >= goal:
                    break
            final_cov = float(covered.float().mean())
            reach_cov = final_cov / max(union_frac, 1e-9)
            log.info("Splat coverage: %d views, %.1f%% overall, %.1f%% reachable",
                     len(initial) + len(planned), final_cov * 100, reach_cov * 100)

        missed = ~covered.cpu().numpy()
        missed_idx = np.flatnonzero(missed)
        log.info("Splat coverage: %d views, %.1f%% overall, %d missed voxels",
                 len(initial) + len(planned), final_cov * 100, len(missed_idx))

        # red missed-surface splats, rendered as a second layer over a 10% ghost
        m_xyz = (pp[missed_idx] * np.array([1.0, -1.0, -1.0], np.float32)) if len(missed_idx) else np.zeros((0, 3), np.float32)
        m_scale = np.maximum(rr[missed_idx] * 0.5, pitch * 0.25).astype(np.float32) if len(missed_idx) else np.zeros(0, np.float32)
        m_scale = np.repeat(m_scale[:, None], 3, axis=1)
        m_rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (len(missed_idx), 1))
        m_rgb = np.tile(np.array([0.95, 0.18, 0.12], np.float32), (len(missed_idx), 1))
        m_xyz_t = torch.from_numpy(m_xyz).float().to(dev)
        m_scale_t = torch.from_numpy(m_scale).float().to(dev)
        m_rot_t = torch.from_numpy(m_rot).float().to(dev)
        m_rgb_t = torch.from_numpy(m_rgb).float().to(dev)
        m_op_t = torch.ones(len(missed_idx), device=dev, dtype=torch.float32)

        # render every selected view with the core anisotropic splat rasterizer
        bg = (0.0, 0.0, 0.0) if transparent else tuple(
            int(background.lstrip("#")[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        rgb = np.clip(0.5 + _C0 * r_sh[:, 0, :], 0, 1).astype(np.float32)
        xyz_t = torch.from_numpy(np.ascontiguousarray(r_xyz)).float().to(dev)
        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).float().to(dev)
        op_t = torch.from_numpy(np.ascontiguousarray(r_opacity)).float().to(dev)
        sc_t = torch.from_numpy(np.ascontiguousarray(r_scale)).float().to(dev)
        rot_t = torch.from_numpy(np.ascontiguousarray(r_rot)).float().to(dev)
        cams = initial + [(np.array(p["eye"]), np.array(p["target"])) for p in planned]
        images, missed_images, meta = [], [], []
        pbar = comfy.utils.ProgressBar(len(cams))
        for eye, target in cams:
            cam = _lookat_camera_info(eye, target, fov, dev)
            img, mask = _render_gaussian(
                xyz_t, rgb_t, op_t, sc_t, rot_t, int(width), int(height),
                float(splat_scale), bg, cam, sharpen=float(sharpen))
            if transparent:
                a = mask.clamp(0, 1)[..., None]
                rgb_out = img / a.clamp_min(1e-4)  # unpremultiply the black-background render
                img = torch.cat([rgb_out.clamp(0, 1), a], dim=-1)
            images.append(img)

            ghost = (img[..., :3] * 0.12).clone()
            if len(missed_idx):
                red, _ = _render_gaussian(
                    m_xyz_t, m_rgb_t, m_op_t, m_scale_t, m_rot_t, int(width), int(height),
                    1.0, (0.0, 0.0, 0.0), cam, sharpen=1.0)
                redm = red.max(dim=-1).values > 0.15
                ghost[redm] = 0.82 * red[redm] + 0.18 * ghost[redm]
            missed_images.append(ghost.clamp(0, 1))

            meta.append({"eye": [float(x) for x in eye],
                         "target": [float(x) for x in target],
                         "fov": float(fov)})
            pbar.update(1)
        imgs = torch.stack(images).float().cpu()
        missed_imgs = torch.stack(missed_images).float().cpu()

        report = {
            "ply_path": ply_path,
            "points_total": int(len(s["xyz"])),
            "points_visible": int(len(world)),
            "points_rendered": int(len(r_xyz)),
            "voxel_size": pitch,
            "voxels": nv,
            "initial_views": len(initial),
            "initial_coverage": cov0,
            "planned": planned,
            "total_views": len(cams),
            "final_coverage": final_cov,
            "candidate_union": union_frac,
            "reachable_coverage": reach_cov,
            "target_coverage": float(target_coverage),
            "goal_coverage": (min(float(target_coverage), union_frac)
                              if union_frac is not None else float(target_coverage)),
            "mode": camera_mode,
            "smart_group_scores": group_scores,
            "transparent": bool(transparent),
            "render_min_opacity": float(render_min_opacity),
            "missed_voxels": int(len(missed_idx)),
            "missed_fraction": float(len(missed_idx) / max(nv, 1)),
            "camera_info": meta,
        }
        return IO.NodeOutput(imgs, missed_imgs, json.dumps(report, indent=2),
                             len(cams), final_cov)


NODE_CLASS_MAPPINGS = {
    "JarJarSplatCoverageViews": JarJarSplatCoverageViews,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSplatCoverageViews": "JarJar: Splat Coverage Views",
}
