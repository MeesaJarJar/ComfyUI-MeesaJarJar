"""P0 acceptance smoke test for splat region editing.

Run with the embedded python:

    D:\\ComfyUIPortable\\python_embeded\\python.exe tests/splat_region_smoke.py

It loads the chest PLY, auto-frames and *renders* candidate front views to find
the one showing the lock, renders Select View at 768x768, paints an ellipse
over the lock, runs Select Region and Cut Region, and checks the P0 acceptance
criteria from docs/splat_region_edit_spec.md. Outputs go to
D:\\ComfyUIPortable\\ComfyUI\\output\\splat_region_p0 and result.json records
every measured number. Exit code 1 if any check fails.
"""

import json
import math
import os
import sys
import time
import traceback

REPO = r"D:\repos\ComfyUI-MeesaJarJar"
COMFY = r"D:\ComfyUIPortable\ComfyUI"
PLY = os.path.join(COMFY, r"output\3d\ComfyUI_TripoSplat_00001_.ply")
OUT_DIR = os.path.join(COMFY, r"output\splat_region_p0")

sys.path.insert(0, os.path.join(REPO, "nodes"))
sys.path.insert(0, COMFY)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import comfy.model_management
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import (
    _lookat_camera_info,
    _orbit_camera_info_yaw,
    _parse_ply_gaussian,
    _render_gaussian,
)

import splat_region_core as core
import splat_region_nodes as nodes

# --------------------------------------------------------------------------- config
WIDTH = HEIGHT = 768
SCAN_RES = 256
FOV = 40.0
ELEV_DEG = 6.0
DIST_FACTOR = 1.05
SCAN_AZIMUTHS = list(range(0, 360, 45))
MASK_ELLIPSE = (384, 505, 42, 40)   # cx, cy, rx, ry at 768x768, measured over the lock
GROW_RADIUS = 0.02
GROW_PX = 2
COLOR_AFFINITY = 0.35
MAX_COUNT = 40000
MARGIN = 0.01
COLLAR = 0.02
SAMPLE_POINTS = 200
SEED = 0

EXPECTED_PLY_POINTS = 262176


# --------------------------------------------------------------------------- utils
def log(msg):
    print(msg, flush=True)


def _save_rgb(path, img):
    arr = img.detach().float().cpu().numpy() if torch.is_tensor(img) else np.asarray(img, np.float32)
    arr = np.clip(arr, 0, 1)
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8)).save(path)


def _save_mask(path, mask):
    arr = mask.detach().float().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask, np.float32)
    Image.fromarray((np.clip(arr, 0, 1) * 255.0 + 0.5).astype(np.uint8)).save(path)


def _render_splat(splat, camera_info, width, height, bg=(0.125, 0.125, 0.125)):
    n = splat.positions.shape[1]
    real = int(splat.counts[0]) if splat.counts is not None else n
    return _render_gaussian(
        splat.positions[0, :real], core.sh_to_rgb(splat.sh[0, :real]),
        splat.opacities[0, :real].reshape(-1), splat.scales[0, :real],
        splat.rotations[0, :real], int(width), int(height), 1.0, bg, camera_info,
        sharpen=2.0)


def _local_components(points, k=10):
    """Connected components of `points` under a k-nearest-neighbour graph.

    Returns (sizes_desc, largest_fraction) or ([], 0.0) for an empty set.
    """
    pts = np.asarray(points, np.float32)
    if len(pts) == 0:
        return [], 0.0
    if len(pts) == 1:
        return [1], 1.0
    tree = cKDTree(pts.astype(np.float64))
    kk = int(min(max(2, k), len(pts)))
    _, idx = tree.query(pts, k=kk, workers=-1)
    rows = np.repeat(np.arange(len(pts)), kk - 1)
    cols = idx[:, 1:].reshape(-1)
    g = coo_matrix((np.ones(len(rows), np.int8), (rows, cols)),
                   shape=(len(pts), len(pts)))
    _, labels = connected_components(g, directed=False)
    sizes = np.bincount(labels)
    sizes = np.sort(sizes)[::-1]
    return sizes.tolist(), float(sizes[0] / len(pts))


def _check(checks, name, ok, **detail):
    checks.append({"name": name, "pass": bool(ok), **detail})
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(ok)


def _pack_registration(checks):
    """Import the real pack root (not ComfyUI's nodes.py) and verify registration."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "meesajarjar_pack", os.path.join(REPO, "__init__.py"),
        submodule_search_locations=[REPO])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["meesajarjar_pack"] = mod
    spec.loader.exec_module(mod)
    ids = ["JarJarSplatSelectView", "JarJarSplatSelectRegion", "JarJarSplatCutRegion"]
    present = {i: i in mod.NODE_CLASS_MAPPINGS for i in ids}
    count = len(mod.NODE_CLASS_MAPPINGS)
    _check(checks, "pack registers previous nodes plus the 3 new ones",
           count >= 62 and all(present.values()),
           node_count=count, new_ids=present)
    return mod, count


# --------------------------------------------------------------------------- front scan
def _scan_front(splat, center_w, diag, device, checks):
    """Auto-frame from the bbox and render 8 azimuths; pick the symmetric,
    detail-rich view (the chest's lock sits centre-front)."""
    fov = FOV
    res = SCAN_RES
    dist = (0.5 * diag) / math.tan(math.radians(fov) / 2.0) * DIST_FACTOR
    el = math.radians(ELEV_DEG)
    entries, tiles = [], []
    for az_deg in SCAN_AZIMUTHS:
        az = math.radians(az_deg)
        eye = center_w + dist * np.array(
            [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
            np.float32)
        cam = _lookat_camera_info(eye, center_w, fov, device)
        img, mask = _render_splat(splat, cam, res, res)
        rgb = img.detach().float().cpu().numpy()
        g = rgb.mean(-1)
        fg = (mask.detach().cpu().numpy() > 0.5) & (np.abs(g - 0.125) > 0.03)
        sym = float(np.abs(g - g[:, ::-1])[fg].mean()) if fg.any() else 9.9
        gy, gx = np.gradient(g)
        edge = np.hypot(gx, gy)
        yy = slice(int(0.42 * res), int(0.72 * res))
        cx, half = int(0.5 * res), max(2, int(0.08 * res))
        centre = float(edge[yy, cx - half:cx + half].mean())
        side_l = float(edge[yy, int(0.18 * res):int(0.34 * res)].mean())
        side_r = float(edge[yy, int(0.66 * res):int(0.82 * res)].mean())
        detail = centre - 0.5 * (side_l + side_r)
        entries.append({"azimuth_deg": az_deg, "symmetry_error": round(sym, 5),
                        "centre_edge": round(centre, 5), "detail_score": round(detail, 5),
                        "eye": [float(x) for x in eye]})
        tiles.append((rgb * 255).astype(np.uint8))

    # front = most symmetric silhouette, then most central detail (lock / hasp)
    best_sym = min(e["symmetry_error"] for e in entries)
    candidates = [e for e in entries if e["symmetry_error"] <= best_sym * 1.22]
    pick = max(candidates, key=lambda e: e["detail_score"])
    opposite = next(e for e in entries
                    if e["azimuth_deg"] == (pick["azimuth_deg"] + 180) % 360)
    _check(checks, "front camera chosen from rendered candidates shows the lock",
           pick["detail_score"] > opposite["detail_score"],
           picked_azimuth=pick["azimuth_deg"], detail=pick["detail_score"],
           opposite_azimuth=opposite["azimuth_deg"],
           opposite_detail=opposite["detail_score"])

    grid = np.full((2 * res, 4 * res, 3), 30, np.uint8)
    for i, tile in enumerate(tiles):
        grid[(i // 4) * res:(i // 4 + 1) * res, (i % 4) * res:(i % 4 + 1) * res] = tile
    _save_rgb(os.path.join(OUT_DIR, "front_scan.png"), grid / 255.0)

    az = math.radians(pick["azimuth_deg"])
    eye = center_w + dist * np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        np.float32)
    cam = _lookat_camera_info(eye, center_w, fov, device)
    return cam, pick["azimuth_deg"], entries, dist


# --------------------------------------------------------------------------- projection
def _projection_check(splat, camera_info, image, alpha, device, checks, rng):
    """200 visible points: projected pixel must be on the silhouette and carry
    the splat's colour, within 2 px."""
    t0 = time.perf_counter()
    bufs = core.centre_buffers(splat.positions[0], camera_info, WIDTH, HEIGHT,
                              device=device, propagate_px=2)
    pos = splat.positions[0]
    rgb = core.sh_to_rgb(splat.sh[0])
    proj = bufs["proj"]
    depth = bufs["depth"]
    flat = proj["py"] * WIDTH + proj["px"]
    near = -F.max_pool2d(-depth[None, None], 5, 1, 2)[0, 0]

    z = proj["z"]
    isolated = proj["valid"] & (z <= near.reshape(-1)[flat] + 1e-6)
    cand = torch.nonzero(isolated, as_tuple=False).flatten().cpu().numpy()
    if cand.size < SAMPLE_POINTS:
        _check(checks, "200 visible points available for projection check", False,
               available=int(cand.size))
        return {}
    sel = rng.choice(cand, SAMPLE_POINTS, replace=False)
    sel_t = torch.as_tensor(sel, device=device)
    px = proj["px"][sel_t].cpu().numpy()
    py = proj["py"][sel_t].cpu().numpy()
    spl = rgb.detach().cpu().numpy()[sel]
    img = image.detach().float().cpu().numpy()
    if img.ndim == 4:
        img = img[0]
    a = alpha.detach().float().cpu().numpy()
    if a.ndim == 3:
        a = a[0]

    alpha_hit = float((a[py, px] > 0.5).mean())
    colour_err = np.abs(img[py, px] - spl).mean(1)

    # best colour match inside +-2 px, and the same at a deliberate +3,+3 shift
    best_shift = []
    for i in range(SAMPLE_POINTS):
        x0, y0 = int(px[i]), int(py[i])
        xs = slice(max(0, x0 - 2), min(WIDTH, x0 + 3))
        ys = slice(max(0, y0 - 2), min(HEIGHT, y0 + 3))
        d = np.abs(img[ys, xs] - spl[i]).mean(-1)
        iy, ix = np.unravel_index(np.argmin(d), d.shape)
        best_shift.append(math.hypot(ix + xs.start - x0, iy + ys.start - y0))
    best_shift = np.asarray(best_shift)
    sx = np.clip(px + 3, 0, WIDTH - 1)
    sy = np.clip(py + 3, 0, HEIGHT - 1)
    colour_err_shift = np.abs(img[sy, sx] - spl).mean(1)

    stats = {
        "samples": SAMPLE_POINTS,
        "isolated_candidates": int(cand.size),
        "alpha_hit_fraction": alpha_hit,
        "colour_error_median": float(np.median(colour_err)),
        "colour_error_p90": float(np.percentile(colour_err, 90)),
        "colour_err_fraction_below_0.25": float((colour_err < 0.25).mean()),
        "best_colour_shift_px_median": float(np.median(best_shift)),
        "best_colour_shift_px_p90": float(np.percentile(best_shift, 90)),
        "best_shift_fraction_within_2px": float((best_shift <= 2.0).mean()),
        "shift_control_colour_error_median": float(np.median(colour_err_shift)),
        "runtime_s": round(time.perf_counter() - t0, 4),
    }
    _check(checks, "projected centres land on the rendered silhouette",
           alpha_hit >= 0.98, alpha_hit=round(alpha_hit, 4))
    _check(checks, "splat colour matches the projected pixel (200 visible points)",
           stats["colour_error_median"] <= 0.05 and stats["colour_error_p90"] <= 0.15,
           median=round(stats["colour_error_median"], 4),
           p90=round(stats["colour_error_p90"], 4))
    _check(checks, "colour match is within 2 px at the projected pixel",
           stats["best_colour_shift_px_median"] <= 2.0
           and stats["best_shift_fraction_within_2px"] >= 0.7,
           median_shift_px=round(stats["best_colour_shift_px_median"], 3),
           within_2px=round(stats["best_shift_fraction_within_2px"], 3))
    _check(checks, "3 px offset control is worse than the projection",
           stats["shift_control_colour_error_median"]
           > stats["colour_error_median"] * 2.0 + 0.005,
           at_0px=round(stats["colour_error_median"], 4),
           at_3px=round(stats["shift_control_colour_error_median"], 4))

    # annotate the render for visual inspection
    dbg = (img.copy() * 255).astype(np.uint8)
    pil = Image.fromarray(dbg)
    dr = ImageDraw.Draw(pil)
    for x, y in zip(px, py):
        dr.rectangle([int(x) - 2, int(y) - 2, int(x) + 2, int(y) + 2], outline=(0, 255, 0))
    pil.save(os.path.join(OUT_DIR, "projection_check.png"))
    return stats


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    checks = []
    result = {
        "ply": PLY,
        "spec": os.path.join(REPO, "docs", "splat_region_edit_spec.md"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "output_dir": OUT_DIR,
    }
    log("=" * 78)
    log("Splat region editing P0 smoke test")
    log(f"  python  {sys.executable}")
    log(f"  torch   {torch.__version__}  cuda={torch.cuda.is_available()}")
    log(f"  output  {OUT_DIR}")
    log("=" * 78)

    try:
        # ---- 1. pack registration
        log("\n[1] pack registration")
        _mod, node_count = _pack_registration(checks)
        result["pack"] = {"node_count": node_count,
                          "new_nodes": ["JarJarSplatSelectView",
                                        "JarJarSplatSelectRegion",
                                        "JarJarSplatCutRegion"]}

        # ---- load the chest through core's parser
        log("\n[2] load chest PLY")
        t0 = time.perf_counter()
        xyz, scale, rot, opacity, sh = (np.asarray(a, np.float32)
                                        for a in _parse_ply_gaussian(open(PLY, "rb").read()))
        load_s = time.perf_counter() - t0
        n = len(xyz)
        _check(checks, "chest PLY point count", n == EXPECTED_PLY_POINTS,
               points=n, expected=EXPECTED_PLY_POINTS, load_s=round(load_s, 3))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        splat = Types.SPLAT(t(xyz)[None], t(scale)[None], t(rot)[None],
                            t(opacity).reshape(1, -1, 1), t(sh)[None])
        device = comfy.model_management.get_torch_device()
        lo, hi, diag = core.bbox_of(xyz)
        center_w = ((lo + hi) * 0.5) * np.array([1.0, -1.0, -1.0], np.float32)
        result["asset"] = {
            "points": n,
            "bbox_min_splat": [float(v) for v in lo],
            "bbox_max_splat": [float(v) for v in hi],
            "diagonal": float(diag),
            "sh_bands": int(sh.shape[1]),
            "load_s": round(load_s, 4),
        }

        # ---- 3. front camera scan
        log("\n[3] auto-frame + render candidate front views (256x256)")
        cam, az_deg, scan_entries, cam_dist = _scan_front(splat, center_w, diag, device, checks)
        result["front_scan"] = {"picked_azimuth_deg": az_deg, "fov": FOV,
                                "elevation_deg": ELEV_DEG, "distance": cam_dist,
                                "frames": scan_entries,
                                "file": os.path.join(OUT_DIR, "front_scan.png")}
        log(f"  picked front azimuth {az_deg} deg (camera {cam['position']})")

        # ---- 4. Select View 768x768
        log("\n[4] JarJarSplatSelectView at 768x768")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        view_out = nodes.JarJarSplatSelectView.execute(
            splat, cam, WIDTH, HEIGHT, FOV, "#202020").args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        view_s = time.perf_counter() - t0
        image, alpha, cam_used, out_w, out_h, view_json = view_out
        _check(checks, "Select View returns 768x768 image and alpha",
               tuple(image.shape) == (1, HEIGHT, WIDTH, 3)
               and tuple(alpha.shape) == (1, HEIGHT, WIDTH)
               and (out_w, out_h) == (WIDTH, HEIGHT),
               image_shape=list(image.shape), alpha_shape=list(alpha.shape),
               width=out_w, height=out_h)
        _save_rgb(os.path.join(OUT_DIR, "view.png"), image[0])
        _save_mask(os.path.join(OUT_DIR, "alpha.png"), alpha[0])
        alpha_np = alpha[0].detach().float().cpu().numpy()
        result["view"] = {
            "width": out_w, "height": out_h, "runtime_s": round(view_s, 4),
            "alpha_coverage": float((alpha_np > 0.5).mean()),
            "view_json": json.loads(view_json),
            "files": {"view": os.path.join(OUT_DIR, "view.png"),
                      "alpha": os.path.join(OUT_DIR, "alpha.png")},
        }
        log(f"  alpha coverage {result['view']['alpha_coverage']:.3f}, {view_s:.3f} s")

        # ---- 5. painted mask
        log("\n[5] paint test mask over the lock")
        mask_img = Image.new("L", (WIDTH, HEIGHT), 0)
        cx, cy, rx, ry = MASK_ELLIPSE
        ImageDraw.Draw(mask_img).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask_np = np.asarray(mask_img, np.float32) / 255.0
        _save_mask(os.path.join(OUT_DIR, "mask.png"), mask_np)
        inside = alpha_np[mask_np > 0.5]
        coverage = float((inside > 0.5).mean()) if inside.size else 0.0
        _check(checks, "test mask is fully inside the rendered splat",
               coverage >= 0.99, coverage=round(coverage, 4),
               mask_px=int((mask_np > 0.5).sum()), ellipse=list(MASK_ELLIPSE))
        result["mask"] = {"ellipse_cx_cy_rx_ry": list(MASK_ELLIPSE),
                          "pixels": int((mask_np > 0.5).sum()),
                          "inside_alpha_coverage": coverage,
                          "file": os.path.join(OUT_DIR, "mask.png")}

        # ---- 6. Select Region
        log("\n[6] JarJarSplatSelectRegion")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        sel_out = nodes.JarJarSplatSelectRegion.execute(
            splat, cam, mask_np[None], WIDTH, HEIGHT, GROW_RADIUS, GROW_PX,
            COLOR_AFFINITY, MAX_COUNT, False).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        select_s = time.perf_counter() - t0
        region, remainder, overlay, info_json, count = sel_out
        info = json.loads(info_json)
        _save_rgb(os.path.join(OUT_DIR, "overlay.png"), overlay[0])
        total = int(info["counts"]["total"])
        rem_count = int(info["counts"]["remainder"])
        _check(checks, "region count within 500..30,000",
               500 <= count <= 30000, count=count)
        _check(checks, "region bbox diagonal < 35% of the asset",
               info["bbox"]["fraction_of_asset"] < 0.35,
               fraction=round(info["bbox"]["fraction_of_asset"], 4),
               bbox_diag=round(info["bbox"]["diagonal"], 4),
               asset_diag=round(diag, 4))
        _check(checks, "region + remainder partition the splat exactly",
               count + rem_count == total and total == n,
               region=count, remainder=rem_count, total=total)
        _check(checks, "region preserves SH bands and per-splat data",
               int(region.sh.shape[2]) == int(splat.sh.shape[2])
               and int(remainder.sh.shape[2]) == int(splat.sh.shape[2])
               and int(region.scales.shape[1]) == count
               and int(region.rotations.shape[1]) == count,
               sh_bands=int(region.sh.shape[2]))
        _check(checks, "selection runtime < 10 s", select_s < 10.0,
               runtime_s=round(select_s, 3))

        ov = overlay[0].detach().float().cpu().numpy()
        redness = ov[..., 0] - np.maximum(ov[..., 1], ov[..., 2])
        red_inside = float((redness[mask_np > 0.5] > 0.2).mean())
        red_outside = float((redness[mask_np < 0.5] > 0.2).mean())
        near_ring = ndimage.binary_dilation(mask_np > 0.5, iterations=16) & (mask_np < 0.5)
        far_ring = (ndimage.binary_dilation(mask_np > 0.5, iterations=56)
                    & ~ndimage.binary_dilation(mask_np > 0.5, iterations=32))
        red_near = float((redness[near_ring] > 0.2).mean())
        red_far = float((redness[far_ring] > 0.2).mean())
        _check(checks, "overlay paints the lock red", red_inside >= 0.9,
               red_fraction_inside=round(red_inside, 4))
        _check(checks, "overlay does not paint the body red",
               red_outside <= 0.05 and red_far <= 0.05,
               red_fraction_outside=round(red_outside, 4),
               red_fraction_16px_ring=round(red_near, 4),
               red_fraction_32_56px_ring=round(red_far, 4))
        _check(checks, "region normal faces the camera (+X for the chest front)",
               float(info["normal"][0]) > 0.9,
               normal=[round(v, 3) for v in info["normal"]])
        result["select"] = {
            "count": count,
            "counts": info["counts"],
            "bbox": info["bbox"],
            "center": info["center"],
            "normal": info["normal"],
            "radius": info["radius"],
            "growth": info["growth"],
            "timings_s": info["timings_s"],
            "runtime_s": round(select_s, 4),
            "overlay_red_fraction_inside_mask": red_inside,
            "overlay_red_fraction_outside_mask": red_outside,
            "overlay_red_fraction_ring_16px": red_near,
            "overlay_red_fraction_ring_32_56px": red_far,
            "overlay_file": os.path.join(OUT_DIR, "overlay.png"),
            "info": info,
        }
        log(f"  region {count} splats, bbox {info['bbox']['diagonal']:.3f} "
            f"({info['bbox']['fraction_of_asset']*100:.1f}% of asset), {select_s:.3f} s")

        # ---- 7. projection alignment
        log("\n[7] projection alignment (200 visible points)")
        proj_stats = _projection_check(splat, cam, image, alpha, device, checks, rng)
        result["projection_check"] = proj_stats

        # ---- 8. Cut Region
        log("\n[8] JarJarSplatCutRegion")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        cut_out = nodes.JarJarSplatCutRegion.execute(
            region, remainder, MARGIN, COLLAR).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        cut_s = time.perf_counter() - t0
        cut_remainder, collar_splat, cut_json = cut_out
        cut_info = json.loads(cut_json)
        margin_w = float(cut_info["margin_world"])
        rem_before = int(cut_info["counts"]["remainder_before"])
        rem_after = int(cut_info["counts"]["remainder"])
        removed = int(cut_info["counts"]["removed"])
        collar_n = int(cut_info["counts"]["collar"])
        _check(checks, "cut removes the selection plus margin",
               removed > 0 and rem_after == rem_before - removed
               and rem_after > 0 and collar_n > 0,
               removed=removed, collar=collar_n, remainder=rem_after)
        _check(checks, "cut runtime < 5 s", cut_s < 5.0, runtime_s=round(cut_s, 3))
        _check(checks, "cut preserves SH bands", int(cut_remainder.sh.shape[2]) == int(splat.sh.shape[2]),
               sh_bands=int(cut_remainder.sh.shape[2]))

        # no selected splat survives, and nothing within margin of the region
        rp = region.positions[0].detach().cpu().numpy()
        cp = cut_remainder.positions[0].detach().cpu().numpy()
        ctree = cKDTree(cp.astype(np.float64))
        dmin, _ = ctree.query(rp.astype(np.float64), k=1, workers=-1)
        min_gap = float(dmin.min())
        _check(checks, "no selected splat survives the cut (all >= margin away)",
               min_gap >= margin_w * 0.95,
               min_region_remainder_distance=round(min_gap, 6),
               margin_world=round(margin_w, 6))

        # hole depth gap: the front surface must be gone inside the mask
        bufs_before = core.centre_buffers(splat.positions[0], cam, WIDTH, HEIGHT, device)
        bufs_after = core.centre_buffers(cut_remainder.positions[0], cam, WIDTH, HEIGHT, device)
        mm = mask_np > 0.5
        db = bufs_before["depth"].cpu().numpy()[mm]
        da = bufs_after["depth"].cpu().numpy()[mm]
        before_min = float(np.min(db[np.isfinite(db)]))
        after_min = float(np.min(da[np.isfinite(da)])) if np.isfinite(da).any() else float("inf")
        depth_gap = after_min - before_min
        _check(checks, "hole is open: front surface removed inside the mask",
               depth_gap >= max(0.5 * margin_w, 0.002),
               before_min_depth=round(before_min, 4),
               after_min_depth=round(after_min, 4) if np.isfinite(after_min) else None,
               depth_gap=round(depth_gap, 4))

        # render the cut remainder from three angles
        log("  rendering remainder from 3 angles")
        hole_tiles = []
        for tag, angle in (("left", -35.0), ("front", 0.0), ("right", 35.0)):
            cam_k = cam if angle == 0.0 else _orbit_camera_info_yaw(cam, angle, device)
            im_k, _mask_k = _render_splat(cut_remainder, cam_k, WIDTH, HEIGHT)
            _save_rgb(os.path.join(OUT_DIR, f"hole_{tag}.png"), im_k)
            hole_tiles.append((im_k.detach().float().cpu().numpy() * 255).astype(np.uint8))
        hole_img = np.concatenate(hole_tiles, axis=1)
        _save_rgb(os.path.join(OUT_DIR, "hole_angles.png"), hole_img / 255.0)

        before_img, _ = _render_splat(splat, cam, WIDTH, HEIGHT)
        front_cut, _ = _render_splat(cut_remainder, cam, WIDTH, HEIGHT)
        diff = np.abs(before_img.detach().float().cpu().numpy()
                      - front_cut.detach().float().cpu().numpy()).mean(-1)
        diff_in_mask = float(diff[mm].mean())
        _check(checks, "rendered hole changes the masked pixels",
               diff_in_mask >= 0.08, mean_abs_diff=round(diff_in_mask, 4))

        # collar render (green ring over the ghost)
        ghost = front_cut.detach().float().cpu().numpy() * 0.35
        if int(collar_splat.positions.shape[1]) > 0:
            ncol = collar_splat.positions.shape[1]
            col_rgb = torch.tensor([0.1, 0.95, 0.25]).expand(ncol, 3)
            col_im, _ = _render_gaussian(
                collar_splat.positions[0], col_rgb, collar_splat.opacities[0].reshape(-1),
                collar_splat.scales[0], collar_splat.rotations[0], WIDTH, HEIGHT,
                1.0, (0.0, 0.0, 0.0), cam, sharpen=1.0)
            cim = col_im.detach().float().cpu().numpy()
            m = cim.max(-1) > 0.15
            ghost[m] = 0.8 * cim[m] + 0.2 * ghost[m]
        _save_rgb(os.path.join(OUT_DIR, "collar.png"), ghost)

        # no new floating shell near the hole: local kNN connected components
        hc = np.asarray(cut_info["hole"]["center"], np.float32)
        radius_sel = float(cut_info["hole"]["radius"]) + 0.12 * float(diag)
        nb = np.linalg.norm(cp - hc, axis=1) <= radius_sel
        rb = np.linalg.norm(
            remainder.positions[0].detach().cpu().numpy() - hc, axis=1) <= radius_sel
        sizes_before, frac_before = _local_components(
            remainder.positions[0].detach().cpu().numpy()[rb], k=10)
        sizes_after, frac_after = _local_components(cp[nb], k=10)
        big_before = sum(1 for s in sizes_before if s >= 200)
        big_after = sum(1 for s in sizes_after if s >= 200)
        _check(checks, "no new floating shell near the hole",
               big_after <= big_before and frac_after >= 0.7,
               local_points_before=int(rb.sum()), local_points_after=int(nb.sum()),
               components_before=len(sizes_before), components_after=len(sizes_after),
               big_components_before=big_before, big_components_after=big_after,
               largest_fraction_before=round(frac_before, 4),
               largest_fraction_after=round(frac_after, 4),
               graph="10-nearest-neighbour")

        result["cut"] = {
            "counts": cut_info["counts"],
            "margin": MARGIN, "collar": COLLAR,
            "margin_world": cut_info["margin_world"],
            "collar_world": cut_info["collar_world"],
            "hole": cut_info["hole"],
            "timings_s": cut_info["timings_s"],
            "runtime_s": round(cut_s, 4),
            "min_region_remainder_distance": min_gap,
            "hole_depth_gap": depth_gap,
            "hole_image_diff_in_mask": diff_in_mask,
            "components": {
                "before": {"count": len(sizes_before), "big": big_before,
                           "largest_fraction": frac_before,
                           "sizes_top8": [int(s) for s in sizes_before[:8]]},
                "after": {"count": len(sizes_after), "big": big_after,
                          "largest_fraction": frac_after,
                          "sizes_top8": [int(s) for s in sizes_after[:8]]},
                "graph": "10-nearest-neighbour",
            },
            "files": {
                "hole_front": os.path.join(OUT_DIR, "hole_front.png"),
                "hole_left": os.path.join(OUT_DIR, "hole_left.png"),
                "hole_right": os.path.join(OUT_DIR, "hole_right.png"),
                "hole_angles": os.path.join(OUT_DIR, "hole_angles.png"),
                "collar": os.path.join(OUT_DIR, "collar.png"),
            },
            "info": cut_info,
        }
        log(f"  removed {removed}, collar {collar_n}, remainder {rem_after}, {cut_s:.3f} s")

        # ---- 9. guard rails
        log("\n[9] guard rails")
        auto_out = nodes.JarJarSplatSelectView.execute(
            splat, None, 256, 256, FOV, "#202020").args
        auto_img, auto_alpha, auto_cam, aw, ah, auto_json = auto_out
        auto_view = json.loads(auto_json)
        eye = np.array([auto_cam["position"][k] for k in ("x", "y", "z")], np.float32)
        _check(checks, "auto-frame works without camera_info",
               auto_view["auto_framed"] is True
               and float(auto_alpha.max()) > 0.5
               and eye[0] > 1.0 and abs(float(eye[2])) < 0.5,
               eye=[round(float(v), 3) for v in eye],
               azimuth_heuristic="+X (shallow horizontal bbox axis)",
               alpha_max=round(float(auto_alpha.max()), 3))
        result["auto_frame"] = {"eye": [float(v) for v in eye],
                                "camera_info": auto_cam,
                                "width": aw, "height": ah}
        batched = Types.SPLAT(torch.cat([splat.positions, splat.positions]),
                              torch.cat([splat.scales, splat.scales]),
                              torch.cat([splat.rotations, splat.rotations]),
                              torch.cat([splat.opacities, splat.opacities]),
                              torch.cat([splat.sh, splat.sh]))
        try:
            nodes.JarJarSplatSelectView.execute(batched, cam, 256, 256, FOV, "#202020")
            b_err = None
        except ValueError as e:
            b_err = str(e)
        _check(checks, "B>1 raises a clear error", b_err is not None and "batch size 1" in b_err,
               error=b_err)
        try:
            nodes.JarJarSplatSelectRegion.execute(
                splat, cam, np.zeros((64, 64), np.float32)[None], WIDTH, HEIGHT)
            m_err = None
        except ValueError as e:
            m_err = str(e)
        _check(checks, "mask size mismatch raises a clear error",
               m_err is not None and "mask is" in m_err, error=m_err)

        # merge/pad helper: SH bands padded, counts preserved, nothing dropped
        a = core.subset_splat(splat, np.arange(0, 5))
        sh4 = torch.cat([splat.sh[:, :3].clone(),
                         torch.zeros(1, 3, 3, 3, dtype=splat.sh.dtype)], dim=2)
        b = Types.SPLAT(splat.positions[:, :3].clone(), splat.scales[:, :3].clone(),
                        splat.rotations[:, :3].clone(), splat.opacities[:, :3].clone(), sh4)
        merged = core.merge_splats(a, b)
        pad_ok = bool(torch.count_nonzero(merged.sh[0, 5:, 1:]).item() == 0)
        _check(checks, "merge_splats pads SH and preserves all splats",
               int(merged.positions.shape[1]) == 8
               and int(merged.sh.shape[2]) == 4 and pad_ok,
               merged_count=int(merged.positions.shape[1]),
               sh_bands=int(merged.sh.shape[2]), padded_rows_zero=pad_ok)

        # SH bands > 0 survive the node path (select -> cut)
        k4_sh = torch.cat([splat.sh, torch.zeros(1, splat.sh.shape[1], 3, 3,
                                                 dtype=splat.sh.dtype)], dim=2)
        k4_splat = Types.SPLAT(splat.positions.clone(), splat.scales.clone(),
                               splat.rotations.clone(), splat.opacities.clone(), k4_sh)
        k4_out = nodes.JarJarSplatSelectRegion.execute(
            k4_splat, cam, mask_np[None], WIDTH, HEIGHT, 0.02, 2, 0.35, 500, False).args
        k4_region, k4_remainder, _k4_overlay, _k4_info, k4_count = k4_out
        k4_cut = nodes.JarJarSplatCutRegion.execute(
            k4_region, k4_remainder, MARGIN, COLLAR).args
        k4_cut_rem, k4_collar, _k4_cut_info = k4_cut
        k4_ok = all(int(g.sh.shape[2]) == 4 for g in
                    (k4_region, k4_remainder, k4_cut_rem, k4_collar))
        _check(checks, "nodes preserve SH bands above 0 (K=4 through select+cut)",
               k4_ok and k4_count > 0,
               bands=[int(g.sh.shape[2]) for g in
                      (k4_region, k4_remainder, k4_cut_rem, k4_collar)],
               region_count=k4_count)

    except Exception:
        checks.append({"name": "unhandled exception", "pass": False,
                       "traceback": traceback.format_exc()})
        log("\nEXCEPTION:\n" + traceback.format_exc())
    finally:
        result["checks"] = checks
        result["passed"] = all(c["pass"] for c in checks)
        result["failed_checks"] = [c["name"] for c in checks if not c["pass"]]
        result["generated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(OUT_DIR, "result.json"), "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

    log("\n" + "=" * 78)
    if result["passed"]:
        log(f"PASS: {len(checks)} checks. Results: {os.path.join(OUT_DIR, 'result.json')}")
        return 0
    log(f"FAIL: {len(result['failed_checks'])} of {len(checks)} checks failed")
    for name in result["failed_checks"]:
        log(f"  - {name}")
    log(f"Results: {os.path.join(OUT_DIR, 'result.json')}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
