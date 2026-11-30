"""P1 acceptance test for splat region editing.

Run with the embedded python:

    D:\\ComfyUIPortable\\python_embeded\\python.exe tests/splat_region_p1.py

Loads the chest, reconstructs the P0 smoke test's front camera and mask ellipse,
runs Select Region + Cut Region, then exercises the four P1 nodes:

* JarJarSplatRegionViews   -- 8 views at 512, hole masks, depth/normal priors
* JarJarSplatRegionRetexture -- synthetic channel-roll bake, PSNR + feather
* JarJarSplatTexelSplit    -- density/radius/PSNR checks
* JarJarSplatBakeArbitraryViews -- whole-model orbit bake, count unchanged

Outputs go to D:\\ComfyUIPortable\\ComfyUI\\output\\splat_region_p1 and
result.json records every measurement. Exit code 1 if any check fails.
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
P0_RESULT = os.path.join(COMFY, r"output\splat_region_p0\result.json")
OUT_DIR = os.path.join(COMFY, r"output\splat_region_p1")

sys.path.insert(0, os.path.join(REPO, "nodes"))
sys.path.insert(0, COMFY)

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage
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

DEV = comfy.model_management.get_torch_device()

# --------------------------------------------------------------------------- config
WIDTH = HEIGHT = 768
FOV = 40.0
ELEV_DEG = 6.0
DIST_FACTOR = 1.05
FRONT_AZIMUTH = 90.0
MASK_ELLIPSE = (384, 505, 42, 40)   # cx, cy, rx, ry at 768x768, measured over the lock
GROW_RADIUS = 0.02
GROW_PX = 2
COLOR_AFFINITY = 0.35
MAX_COUNT = 40000
MARGIN = 0.01
COLLAR = 0.02

VIEW_RES = 512
VIEW_COUNT = 8
VIEW_FOV = 40.0
VIEW_MARGIN = 0.35
FEATHER = 0.02
TARGET_PX = 3.0
MAX_CHILDREN = 8

EXPECTED_PLY_POINTS = 262176
EXPECTED_NODES = 69
REGION_NODE_IDS = [
    "JarJarSplatSelectView", "JarJarSplatSelectRegion", "JarJarSplatCutRegion",
    "JarJarSplatRegionViews", "JarJarSplatRegionRetexture",
    "JarJarSplatTexelSplit", "JarJarSplatBakeArbitraryViews",
]
CHANNEL_ROLL = [2, 0, 1]   # display RGB (r,g,b) -> (b,r,g): strong, view-independent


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


def _check(checks, name, ok, **detail):
    checks.append({"name": name, "pass": bool(ok), **detail})
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(ok)


def _down(x):
    """2x2 box downsample of a (H,W,3) array, for compact contact sheets."""
    a = np.asarray(x, np.float32)
    while a.ndim > 3:
        a = a[0]
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2, 3).mean((1, 3))


def _save_triptych(path, targets, afters, masks):
    rows = []
    for tgt, aft, m in zip(targets, afters, masks):
        tgt = tgt.detach().float().cpu().numpy() if torch.is_tensor(tgt) else np.asarray(tgt, np.float32)
        aft = aft.detach().float().cpu().numpy() if torch.is_tensor(aft) else np.asarray(aft, np.float32)
        mm = m.detach().float().cpu().numpy() if torch.is_tensor(m) else np.asarray(m, np.float32)
        diff = np.abs(tgt - aft).mean(-1, keepdims=True).repeat(3, -1)
        far = ndimage.binary_dilation(mm > 0.5, iterations=8)
        # outside the mask the target is the *old* look, so the comparison is
        # only meaningful inside the hole; dim the outside for legibility
        diff_dim = np.where(far[..., None], diff, diff * 0.25)
        vis = np.clip(np.concatenate([tgt, aft, diff_dim * 4.0], 1), 0, 1)
        rows.append(_down(vis))
    if rows:
        _save_rgb(path, np.concatenate(rows, 0))


def _render(splat, camera_info, width, height, bg=(0.5, 0.5, 0.5), style="color",            margin_px=None):
    """Render a SPLAT with frustum culling (needed for close-up cameras)."""
    n = int(splat.positions.shape[1])
    real = int(splat.counts[0]) if splat.counts is not None else n
    p = splat.positions[0, :real]
    idx = core.cull_to_view(p, camera_info, width, height, margin_px=margin_px,
                            device=DEV).cpu()
    return _render_gaussian(
        p[idx], core.sh_to_rgb(splat.sh[0, :real])[idx],
        splat.opacities[0, :real].reshape(-1)[idx], splat.scales[0, :real][idx],
        splat.rotations[0, :real][idx], int(width), int(height), 1.0, bg,
        camera_info, sharpen=2.0, render_style=style)


def _psnr(a, b, mask):
    aa = a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a, np.float32)
    bb = b.detach().float().cpu().numpy() if torch.is_tensor(b) else np.asarray(b, np.float32)
    m = mask.detach().float().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask, np.float32)
    sel = m > 0.5
    if not sel.any():
        return float("nan")
    d = (aa - bb)[sel]
    mse = float((d * d).mean())
    return 99.0 if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse))


def _mean_finite(values):
    v = [x for x in values if x is not None and math.isfinite(float(x))]
    return float(np.mean(v)) if v else float("nan")


def _region_of(merged, remainder_count, region_count):
    """Extract the edited region block from a merged node output."""
    return core.subset_splat(merged, np.arange(int(remainder_count),
                                              int(remainder_count) + int(region_count)))


def _pad_sh(splat, bands=3):
    """Return a copy with zero bands > 0 up to ``bands`` (K=1 -> K=bands+1)."""
    k = int(splat.sh.shape[2])
    target = int(bands) + 1
    if k >= target:
        return splat
    sh = torch.cat([splat.sh, torch.zeros(splat.sh.shape[0], splat.sh.shape[1],
                                          target - k, splat.sh.shape[3],
                                          dtype=splat.sh.dtype)], dim=2)
    return Types.SPLAT(splat.positions, splat.scales, splat.rotations, splat.opacities,
                       sh, counts=None)


def _subset_entries(entries, idx):
    return [{"camera_info": entries[i]["camera_info"],
             "width": entries[i]["width"], "height": entries[i]["height"]}
            for i in idx]


# --------------------------------------------------------------------------- setup
def _pack_registration(checks):
    """Import the real pack root (not ComfyUI's nodes.py) and verify registration."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "meesajarjar_pack", os.path.join(REPO, "__init__.py"),
        submodule_search_locations=[REPO])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["meesajarjar_pack"] = mod
    spec.loader.exec_module(mod)
    present = {i: i in mod.NODE_CLASS_MAPPINGS for i in REGION_NODE_IDS}
    count = len(mod.NODE_CLASS_MAPPINGS)
    _check(checks, "pack registers 68 nodes including the 4 P1 and 2 P2 nodes",
           count == EXPECTED_NODES and all(present.values()),
           node_count=count, expected=EXPECTED_NODES, new_ids=present)
    return mod, count


def _front_camera(splat):
    """Reconstruct the P0 smoke test's front camera (azimuth 90, elev 6, 1.05x)."""
    xyz = splat.positions[0].detach().cpu().numpy()
    lo, hi, diag = core.bbox_of(xyz)
    center_w = ((lo + hi) * 0.5) * np.array([1.0, -1.0, -1.0], np.float32)
    dist = (0.5 * diag) / math.tan(math.radians(FOV) / 2.0) * DIST_FACTOR
    el, az = math.radians(ELEV_DEG), math.radians(FRONT_AZIMUTH)
    eye = center_w + dist * np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        np.float32)
    return _lookat_camera_info(eye, center_w, FOV, DEV), dist


def _targets(entries, splat, width, height, transform=True):
    """Render the full splat from each camera, optionally channel-rolled."""
    imgs, alphas = [], []
    for e in entries:
        img, alpha = _render(splat, e["camera_info"], width, height,
                             bg=(0.5, 0.5, 0.5), style="color")
        imgs.append(img[..., CHANNEL_ROLL] if transform else img)
        alphas.append(alpha)
    return torch.stack(imgs, 0), torch.stack(alphas, 0)


def _render_all(splat, entries, width, height):
    imgs = []
    for e in entries:
        img, _a = _render(splat, e["camera_info"], width, height)
        imgs.append(img)
    return torch.stack(imgs, 0)


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    checks = []
    result = {
        "ply": PLY,
        "spec": os.path.join(REPO, "docs", "splat_region_edit_spec.md"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "output_dir": OUT_DIR,
        "params": {
            "view_count": VIEW_COUNT, "view_res": VIEW_RES, "view_fov": VIEW_FOV,
            "view_margin": VIEW_MARGIN, "feather": FEATHER, "target_px": TARGET_PX,
            "max_children": MAX_CHILDREN, "channel_roll": CHANNEL_ROLL,
            "mask_ellipse": list(MASK_ELLIPSE),
        },
    }
    log("=" * 78)
    log("Splat region editing P1 acceptance test")
    log(f"  python  {sys.executable}")
    log(f"  torch   {torch.__version__}  cuda={torch.cuda.is_available()}")
    log(f"  output  {OUT_DIR}")
    log("=" * 78)

    try:
        # ---- 1. registration
        log("\n[1] pack registration")
        _mod, node_count = _pack_registration(checks)
        result["pack"] = {"node_count": node_count, "new_nodes": REGION_NODE_IDS}

        # ---- 2. load the chest
        log("\n[2] load chest PLY")
        t0 = time.perf_counter()
        xyz, scale, rot, opacity, sh = (
            np.asarray(a, np.float32) for a in _parse_ply_gaussian(open(PLY, "rb").read()))
        load_s = time.perf_counter() - t0
        n = len(xyz)
        _check(checks, "chest PLY point count", n == EXPECTED_PLY_POINTS,
               points=n, expected=EXPECTED_PLY_POINTS, load_s=round(load_s, 3))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
        splat = Types.SPLAT(t(xyz)[None], t(scale)[None], t(rot)[None],
                            t(opacity).reshape(1, -1, 1), t(sh)[None])
        lo, hi, diag = core.bbox_of(xyz)
        result["asset"] = {
            "points": n,
            "bbox_min_splat": [float(v) for v in lo],
            "bbox_max_splat": [float(v) for v in hi],
            "diagonal": float(diag), "sh_bands": int(sh.shape[1]),
            "load_s": round(load_s, 4),
        }

        # ---- 3. front camera from the P0 smoke test
        log("\n[3] P0 front camera")
        cam, cam_dist = _front_camera(splat)
        eye = np.array([cam["position"][k] for k in ("x", "y", "z")], np.float32)
        p0_eye = None
        if os.path.exists(P0_RESULT):
            with open(P0_RESULT, "r", encoding="utf-8") as fh:
                p0 = json.load(fh)
            frame = next(f for f in p0["front_scan"]["frames"]
                         if f["azimuth_deg"] == int(FRONT_AZIMUTH))
            p0_eye = np.asarray(frame["eye"], np.float32)
        _check(checks, "front camera matches the P0 smoke test",
               p0_eye is not None and float(np.abs(eye - p0_eye).max()) < 1e-4,
               eye=[round(float(v), 6) for v in eye],
               p0_eye=None if p0_eye is None else [round(float(v), 6) for v in p0_eye],
               distance=round(cam_dist, 6))
        result["front_camera"] = {"eye": [float(v) for v in eye],
                                  "distance": float(cam_dist),
                                  "camera_info": cam}

        # ---- 4. Select Region + Cut Region (P0 reuse)
        log("\n[4] Select Region + Cut Region")
        mask_img = Image.new("L", (WIDTH, HEIGHT), 0)
        cx, cy, rx, ry = MASK_ELLIPSE
        ImageDraw.Draw(mask_img).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask_np = np.asarray(mask_img, np.float32) / 255.0
        _save_mask(os.path.join(OUT_DIR, "select_mask.png"), mask_np)

        t0 = time.perf_counter()
        region, remainder, _overlay, sel_json, region_count = (
            nodes.JarJarSplatSelectRegion.execute(
                splat, cam, mask_np[None], WIDTH, HEIGHT, GROW_RADIUS, GROW_PX,
                COLOR_AFFINITY, MAX_COUNT, False).args)
        t_select = time.perf_counter() - t0
        t0 = time.perf_counter()
        cut_rem, _collar, cut_json = nodes.JarJarSplatCutRegion.execute(
            region, remainder, MARGIN, COLLAR).args
        t_cut = time.perf_counter() - t0
        cut_info = json.loads(cut_json)
        rem_count = int(cut_rem.positions.shape[1])
        _check(checks, "P0 select+cut still produce a compact region",
               500 <= region_count <= 30000 and rem_count > 0,
               region=region_count, remainder=rem_count,
               removed=cut_info["counts"]["removed"],
               collar=cut_info["counts"]["collar"])
        result["select_cut"] = {
            "region_count": region_count, "remainder_count": rem_count,
            "counts": cut_info["counts"], "hole": cut_info["hole"],
            "runtime_s": {"select": round(t_select, 4), "cut": round(t_cut, 4)},
        }

        # ---- 5. Region Views
        log("\n[5] JarJarSplatRegionViews 8 x 512")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        images, masks, depths, normals, cameras_json, sheet = (
            nodes.JarJarSplatRegionViews.execute(
                cut_rem, region, VIEW_COUNT, VIEW_RES, VIEW_FOV, VIEW_MARGIN, 0,
                "#808080").args)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_views = time.perf_counter() - t0
        entries = core.parse_cameras_json(cameras_json, VIEW_RES, VIEW_RES)
        _check(checks, "Region Views shapes and camera count",
               tuple(images.shape) == (VIEW_COUNT, VIEW_RES, VIEW_RES, 3)
               and tuple(masks.shape) == (VIEW_COUNT, VIEW_RES, VIEW_RES)
               and tuple(depths.shape) == (VIEW_COUNT, VIEW_RES, VIEW_RES, 3)
               and tuple(normals.shape) == (VIEW_COUNT, VIEW_RES, VIEW_RES, 3)
               and len(entries) == VIEW_COUNT,
               images=list(images.shape), masks=list(masks.shape),
               depths=list(depths.shape), normals=list(normals.shape),
               cameras=len(entries),
               contact_sheet=list(sheet.shape))
        _check(checks, "Region Views runtime < 30 s", t_views < 30.0,
               runtime_s=round(t_views, 3))
        _check(checks, "contact sheet is a 3-column grid",
               tuple(sheet.shape) == (1, math.ceil(VIEW_COUNT / 3) * VIEW_RES,
                                      3 * VIEW_RES, 3),
               shape=list(sheet.shape))

        files = {"cameras_json": os.path.join(OUT_DIR, "cameras.json"),
                 "contact_sheet": os.path.join(OUT_DIR, "contact_sheet.png")}
        with open(files["cameras_json"], "w", encoding="utf-8") as fh:
            fh.write(cameras_json)
        _save_rgb(files["contact_sheet"], sheet[0])

        # save per-view outputs and measure masks against the true hole
        view_stats = []
        mask_ok = True
        far_bad = 0.0
        hole_world = np.asarray(cut_info["hole"]["center_world"], np.float32)
        full_splat = core.merge_splats(region, cut_rem)
        for i, e in enumerate(entries):
            cam_i = e["camera_info"]
            ci = int(e["width"])
            eye_w = np.array([cam_i["position"][k] for k in ("x", "y", "z")], np.float32)
            _save_rgb(os.path.join(OUT_DIR, f"view_{i:02d}.png"), images[i])
            _save_mask(os.path.join(OUT_DIR, f"mask_{i:02d}.png"), masks[i])
            _save_rgb(os.path.join(OUT_DIR, f"depth_{i:02d}.png"), depths[i])
            _save_rgb(os.path.join(OUT_DIR, f"normal_{i:02d}.png"), normals[i])

            _full_img, full_alpha = _render(full_splat, cam_i, ci, ci)
            _ri, region_alpha = _render(region, cam_i, ci, ci)
            _remi, rem_alpha = _render(cut_rem, cam_i, ci, ci)
            # removed region + any truly empty remainder pixel, inside the object
            expected = ((full_alpha.numpy() > 0.5)
                        & ((region_alpha.numpy() > 0.5) | (rem_alpha.numpy() < 0.5)))
            m = masks[i].numpy() > 0.5
            fa = full_alpha.numpy()
            cover = float((expected & m).sum() / max(expected.sum(), 1))
            inside = float((m & (fa > 0.5)).sum() / max(m.sum(), 1))
            bg_fraction = float((m & (fa < 0.5)).sum() / max(m.sum(), 1))
            near = ndimage.binary_dilation(expected, iterations=10)
            far = float((m & ~near).sum() / max(m.sum(), 1))
            far_bad = max(far_bad, far)
            ok = (cover >= 0.995 and inside >= 0.97 and bg_fraction <= 0.03
                  and 0.01 <= float(m.mean()) <= 0.9 and far <= 0.03)
            mask_ok = mask_ok and ok
            view_stats.append({
                "index": i, "kind": _kind_list(VIEW_COUNT)[i],
                "width": ci, "height": ci,
                "distance_to_hole": float(np.linalg.norm(eye_w - hole_world)),
                "expected_hole_px": int(expected.sum()),
                "mask_px": int(m.sum()), "mask_fraction": float(m.mean()),
                "hole_coverage": cover, "mask_inside_object": inside,
                "mask_background_fraction": bg_fraction,
                "mask_far_from_hole_fraction": far,
                "mean_depth_inside_mask": float(depths[i][..., 0].numpy()[m].mean())
                if m.any() else None,
            })
            # exact camera round-trip through cameras_json
            rt = _render(cut_rem, cam_i, ci, ci)[0]
            view_stats[-1]["camera_roundtrip_max_abs_diff"] = float(
                (rt - images[i]).abs().max())
        _check(checks, "hole masks cover the removed region and stay on the object",
               mask_ok,
               min_hole_coverage=round(min(v["hole_coverage"] for v in view_stats), 4),
               min_inside_object=round(min(v["mask_inside_object"] for v in view_stats), 4),
               max_background_fraction=round(max(v["mask_background_fraction"] for v in view_stats), 4),
               mask_fraction_range=[round(min(v["mask_fraction"] for v in view_stats), 4),
                                    round(max(v["mask_fraction"] for v in view_stats), 4)],
               max_far_from_hole=round(far_bad, 4))
        _check(checks, "masks are not the whole background",
               max(v["mask_background_fraction"] for v in view_stats) <= 0.03,
               max_background_fraction=round(
                   max(v["mask_background_fraction"] for v in view_stats), 4))
        _check(checks, "cameras_json round-trips to the exact renders",
               max(v["camera_roundtrip_max_abs_diff"] for v in view_stats) <= 0.01,
               max_abs_diff=round(max(v["camera_roundtrip_max_abs_diff"]
                                      for v in view_stats), 6))
        _check(checks, "depth and normal priors are non-empty",
               float(depths.max()) > 0.05 and float(normals.max()) > 0.05
               and bool(torch.isfinite(depths).all()) and bool(torch.isfinite(normals).all()),
               depth_max=round(float(depths.max()), 4),
               normal_max=round(float(normals.max()), 4))
        # images are the remainder plate on the requested background
        bg_rgb = np.array(core.hex_to_rgb("#808080"), np.float32)
        bg_err = 0.0
        for i, e in enumerate(entries):
            _img, ra = _render(cut_rem, e["camera_info"], VIEW_RES, VIEW_RES)
            sel = ra.numpy() < 1e-4
            if sel.any():
                d = np.abs(images[i].numpy()[sel] - bg_rgb).max()
                bg_err = max(bg_err, float(d))
        _check(checks, "empty pixels use the requested #808080 background",
               bg_err <= 0.02, max_abs_error=round(bg_err, 5))

        # deterministic camera placement from seed
        union_np = np.concatenate([region.positions[0].numpy(), cut_rem.positions[0].numpy()], 0)
        tree = cKDTree(union_np.astype(np.float64))
        centre = (core.bbox_of(union_np)[0] + core.bbox_of(union_np)[1]) * 0.5
        normals_np = core.knn_pca_normals(region.positions[0].numpy(), tree,
                                          union_np.astype(np.float32), k=16)
        flip = np.einsum("ij,ij->i", normals_np,
                         region.positions[0].numpy() - centre) < 0
        normals_np[flip] *= -1
        frame = core.pca_frame(region.positions[0].numpy(), normals=normals_np,
                               outward_from=centre)
        cams_a = core.region_cameras(frame, VIEW_COUNT, VIEW_FOV, VIEW_MARGIN, 0)
        cams_b = core.region_cameras(frame, VIEW_COUNT, VIEW_FOV, VIEW_MARGIN, 0)
        _check(checks, "region cameras are deterministic from seed",
               json.dumps([c["camera_info"] for c in cams_a]) ==
               json.dumps([c["camera_info"] for c in cams_b]),
               views=len(cams_a), seed=0)
        result["region_views"] = {
            "runtime_s": round(t_views, 4),
            "images_shape": list(images.shape), "masks_shape": list(masks.shape),
            "contact_sheet_shape": list(sheet.shape),
            "cameras": [{"kind": v["kind"], "distance": round(v["distance_to_hole"], 4)}
                        for v in view_stats],
            "camera_entries": entries,
            "views": view_stats,
            "files": {**files,
                      "images": [os.path.join(OUT_DIR, f"view_{i:02d}.png")
                                 for i in range(VIEW_COUNT)],
                      "masks": [os.path.join(OUT_DIR, f"mask_{i:02d}.png")
                                for i in range(VIEW_COUNT)],
                      "depths": [os.path.join(OUT_DIR, f"depth_{i:02d}.png")
                                 for i in range(VIEW_COUNT)],
                      "normals": [os.path.join(OUT_DIR, f"normal_{i:02d}.png")
                                  for i in range(VIEW_COUNT)]},
        }
        log(f"  views {t_views:.2f} s, mask fraction "
            f"{min(v['mask_fraction'] for v in view_stats):.3f}.."
            f"{max(v['mask_fraction'] for v in view_stats):.3f}")

        # ---- 6. Region Retexture (synthetic channel roll)
        log("\n[6] JarJarSplatRegionRetexture (channel roll target)")
        targets, target_alphas = _targets(entries, splat, VIEW_RES, VIEW_RES)
        for i in range(VIEW_COUNT):
            _save_rgb(os.path.join(OUT_DIR, f"target_{i:02d}.png"), targets[i])

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        ret, ret_json = nodes.JarJarSplatRegionRetexture.execute(
            region, cut_rem, targets, cameras_json, 1.0, FEATHER, False).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_retex = time.perf_counter() - t0
        ret_stats = json.loads(ret_json)

        ret_rem_pos = ret.positions[0, :rem_count]
        rem_same = bool(
            torch.equal(ret_rem_pos, cut_rem.positions[0, :rem_count])
            and torch.equal(ret.scales[0, :rem_count], cut_rem.scales[0, :rem_count])
            and torch.equal(ret.rotations[0, :rem_count], cut_rem.rotations[0, :rem_count])
            and torch.equal(ret.opacities[0, :rem_count], cut_rem.opacities[0, :rem_count])
            and torch.equal(ret.sh[0, :rem_count], cut_rem.sh[0, :rem_count]))
        _check(checks, "retexture merges region + remainder, remainder bit-identical",
               int(ret.positions.shape[1]) == rem_count + region_count and rem_same,
               merged=int(ret.positions.shape[1]),
               expected=rem_count + region_count, remainder_identical=rem_same)
        _check(checks, "retexture samples almost every region gaussian",
               ret_stats["sampling"]["sampled_fraction"] >= 0.95
               and ret_stats["sampling"]["mean_samples"] >= 3.0,
               sampled_fraction=round(ret_stats["sampling"]["sampled_fraction"], 4),
               mean_samples=round(ret_stats["sampling"]["mean_samples"], 3),
               unsampled=ret_stats["sampling"]["unsampled_gaussians"])

        after_imgs = []
        psnr_before, psnr_after = [], []
        for i, e in enumerate(entries):
            before = _render(splat, e["camera_info"], VIEW_RES, VIEW_RES)[0]
            after = _render(ret, e["camera_info"], VIEW_RES, VIEW_RES)[0]
            m = masks[i].numpy()
            psnr_before.append(_psnr(before, targets[i], m))
            psnr_after.append(_psnr(after, targets[i], m))
            after_imgs.append(after)
            _save_rgb(os.path.join(OUT_DIR, f"retexture_{i:02d}.png"), after)
        _save_triptych(os.path.join(OUT_DIR, "retexture_compare.png"),
                       [targets[i] for i in range(VIEW_COUNT)], after_imgs,
                       [masks[i] for i in range(VIEW_COUNT)])
        mean_before = _mean_finite(psnr_before)
        mean_after = _mean_finite(psnr_after)
        _check(checks, "retexture PSNR vs the channel-rolled targets improves and is high",
               mean_after >= 20.0 and mean_after >= mean_before + 2.0,
               psnr_before_db=round(mean_before, 3),
               psnr_after_db=round(mean_after, 3),
               per_view_db=[round(v, 2) for v in psnr_after])

        # per-gaussian colour error vs the expected channel-rolled old colour
        old_rgb = core.sh_to_rgb(region.sh[0])
        expected_rgb = old_rgb[..., CHANNEL_ROLL]
        ret_region = _region_of(ret, rem_count, region_count)
        new_rgb = core.sh_to_rgb(ret_region.sh[0])
        gauss_err = (new_rgb - expected_rgb).abs().mean(-1).numpy()
        _check(checks, "per-gaussian baked colour matches the channel roll",
               float(gauss_err.mean()) <= 0.12,
               mean=round(float(gauss_err.mean()), 4),
               median=round(float(np.median(gauss_err)), 4),
               p90=round(float(np.percentile(gauss_err, 90)), 4),
               max=round(float(gauss_err.max()), 4))
        _check(checks, "feather keeps the hole interior at full strength",
               ret_stats["feather"]["alpha_one_fraction"] >= 0.5
               and ret_stats["feather"]["alpha_mean"] >= 0.6,
               alpha_mean=round(ret_stats["feather"]["alpha_mean"], 4),
               alpha_zero_fraction=round(ret_stats["feather"]["alpha_zero_fraction"], 4),
               alpha_one_fraction=round(ret_stats["feather"]["alpha_one_fraction"], 4),
               feather_world=round(ret_stats["params"]["feather_world"], 5))

        # strength control: half strength -> half the DC delta
        _ret_half, ret_half_json = nodes.JarJarSplatRegionRetexture.execute(
            region, cut_rem, targets, cameras_json, 0.5, FEATHER, False).args
        half_stats = json.loads(ret_half_json)
        ratio = (half_stats["colour"]["mean_abs_sh_dc_delta"]
                 / max(ret_stats["colour"]["mean_abs_sh_dc_delta"], 1e-8))
        _check(checks, "strength scales the DC blend linearly",
               0.42 <= ratio <= 0.58, delta_ratio=round(ratio, 4),
               full_delta=round(ret_stats["colour"]["mean_abs_sh_dc_delta"], 5),
               half_delta=round(half_stats["colour"]["mean_abs_sh_dc_delta"], 5))

        # preserve_light path
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        ret_pl, ret_pl_json = nodes.JarJarSplatRegionRetexture.execute(
            region, cut_rem, targets, cameras_json, 1.0, FEATHER, True).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_pl = time.perf_counter() - t0
        pl_stats = json.loads(ret_pl_json)["preserve_light"]
        lum_ratio = pl_stats["mean_lum_final"] / max(pl_stats["mean_lum_old"], 1e-8)
        _check(checks, "preserve_light keeps the old mean luminance (or reports fallback)",
               pl_stats["mode"] in ("frequency_split", "mean_match_fallback")
               and 0.97 <= lum_ratio <= 1.03
               and bool(torch.isfinite(ret_pl.sh).all()),
               mode=pl_stats["mode"], lowpass_k=pl_stats["lowpass_k"],
               lumen_ratio=round(lum_ratio, 5),
               clamped_fraction=round(pl_stats["clamped_fraction"], 4),
               runtime_s=round(t_pl, 3))

        # SH bands > 0 survive retexture
        region4 = _pad_sh(region)
        remainder4 = _pad_sh(cut_rem)
        tiny_json = json.dumps(_subset_entries(entries, [0, 1]), indent=2)
        tiny_targets = targets[:2]
        ret4, _ret4_json = nodes.JarJarSplatRegionRetexture.execute(
            region4, remainder4, tiny_targets, tiny_json, 1.0, FEATHER, False).args
        ret4_region = _region_of(ret4, rem_count, region_count)
        _check(checks, "retexture preserves SH bands above 0 (K=4)",
               int(ret4.sh.shape[2]) == 4 and int(ret4_region.sh.shape[2]) == 4
               and bool(torch.count_nonzero(ret4_region.sh[:, :, 1:, :]).item() == 0),
               sh_bands=int(ret4.sh.shape[2]),
               higher_bands_zero=bool(torch.count_nonzero(ret4_region.sh[:, :, 1:, :]).item() == 0))

        result["retexture"] = {
            "runtime_s": round(t_retex, 4),
            "stats": ret_stats,
            "psnr_before_db": [round(v, 3) for v in psnr_before],
            "psnr_after_db": [round(v, 3) for v in psnr_after],
            "psnr_before_mean_db": round(mean_before, 3),
            "psnr_after_mean_db": round(mean_after, 3),
            "per_gaussian_error": {
                "mean": float(gauss_err.mean()), "median": float(np.median(gauss_err)),
                "p90": float(np.percentile(gauss_err, 90)),
                "max": float(gauss_err.max()),
            },
            "remainder_identical": rem_same,
            "strength_ratio": float(ratio),
            "preserve_light": pl_stats,
            "preserve_light_runtime_s": round(t_pl, 4),
            "files": {
                "targets": [os.path.join(OUT_DIR, f"target_{i:02d}.png")
                            for i in range(VIEW_COUNT)],
                "renders": [os.path.join(OUT_DIR, f"retexture_{i:02d}.png")
                            for i in range(VIEW_COUNT)],
                "compare": os.path.join(OUT_DIR, "retexture_compare.png"),
            },
        }
        log(f"  retexture {t_retex:.2f} s, PSNR {mean_before:.2f} -> {mean_after:.2f} dB, "
            f"gaussian err {gauss_err.mean():.4f}")

        # ---- 7. Texel Split (on the retextured region)
        log("\n[7] JarJarSplatTexelSplit")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        split_out, split_json = nodes.JarJarSplatTexelSplit.execute(
            ret_region, cut_rem, targets, cameras_json, TARGET_PX, MAX_CHILDREN, True).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_split = time.perf_counter() - t0
        split_stats = json.loads(split_json)

        split_same = bool(
            torch.equal(split_out.positions[0, :rem_count], cut_rem.positions[0, :rem_count])
            and torch.equal(split_out.sh[0, :rem_count], cut_rem.sh[0]))
        children = split_stats["counts"]["children"]
        _check(checks, "texel split grows the region and keeps the remainder identical",
               children > region_count
               and int(split_out.positions.shape[1]) == rem_count + children and split_same,
               region_in=region_count, children=children,
               merged=int(split_out.positions.shape[1]),
               growth=round(split_stats["counts"]["growth"], 3),
               remainder_identical=split_same)
        _check(checks, "texel split reduces the projected radius toward target_px",
               split_stats["radius_px"]["mean_ratio"] <= 0.75
               and split_stats["radius_px"]["after"]["mean"]
               <= max(TARGET_PX * 3.0, split_stats["radius_px"]["before"]["mean"] * 0.75),
               before=split_stats["radius_px"]["before"],
               after=split_stats["radius_px"]["after"],
               mean_ratio=round(split_stats["radius_px"]["mean_ratio"], 4),
               target_px=TARGET_PX)
        _check(checks, "texel split runtime < 30 s", t_split < 30.0,
               runtime_s=round(t_split, 3))

        split_imgs, split_psnr = [], []
        for i, e in enumerate(entries):
            after = _render(split_out, e["camera_info"], VIEW_RES, VIEW_RES)[0]
            split_imgs.append(after)
            split_psnr.append(_psnr(after, targets[i], masks[i].numpy()))
            _save_rgb(os.path.join(OUT_DIR, f"split_{i:02d}.png"), after)
        _save_triptych(os.path.join(OUT_DIR, "split_compare.png"),
                       [targets[i] for i in range(VIEW_COUNT)], split_imgs,
                       [masks[i] for i in range(VIEW_COUNT)])
        mean_split = _mean_finite(split_psnr)
        _check(checks, "texel split rendered PSNR does not regress (> -1 dB)",
               mean_split >= mean_after - 1.0,
               split_mean_db=round(mean_split, 3),
               retexture_mean_db=round(mean_after, 3),
               delta_db=round(mean_split - mean_after, 3),
               per_view_db=[round(v, 2) for v in split_psnr])

        # A/B for the opacity convention: alpha-preserving vs the literal a/n.
        # Same children, same sampled SH, only the opacities differ.
        split_region = _region_of(split_out, rem_count,
                                  int(split_out.positions.shape[1]) - rem_count)
        r_before = core.max_projected_radius(ret_region.positions[0],
                                             ret_region.scales[0], entries, DEV)
        divide = core.split_parents(
            ret_region.positions[0], ret_region.scales[0], ret_region.rotations[0],
            ret_region.opacities[0], ret_region.sh[0], r_before,
            target_px=TARGET_PX, max_children=MAX_CHILDREN, opacity_mode="divide")
        divide_psnr = []
        if int(divide["positions"].shape[0]) == children:
            divide_splat = Types.SPLAT(
                divide["positions"][None], divide["scales"][None],
                divide["rotations"][None], divide["opacities"][None],
                split_region.sh, counts=None)
            divide_out = core.merge_splats(cut_rem, divide_splat)
            for i, e in enumerate(entries):
                after = _render(divide_out, e["camera_info"], VIEW_RES, VIEW_RES)[0]
                divide_psnr.append(_psnr(after, targets[i], masks[i].numpy()))
        mean_divide = _mean_finite(divide_psnr)
        med_op = float(ret_region.opacities.median())
        n_child = 8
        composite_preserve = 1.0 - (1.0 - med_op) ** (4.0 / n_child)
        composite_divide = 1.0 - (1.0 - med_op / n_child) ** 4
        _check(checks, "alpha-preserving child opacity beats the literal a/child_count",
               math.isfinite(mean_divide) and mean_split >= mean_divide + 0.25,
               preserve_db=round(mean_split, 3), divide_db=round(mean_divide, 3),
               delta_db=round(mean_split - mean_divide, 3),
               median_parent_opacity=round(med_op, 4),
               composite_alpha_4_layers_preserve=round(composite_preserve, 4),
               composite_alpha_4_layers_divide=round(composite_divide, 4))

        # SH bands > 0 survive the split
        ret_region4 = _pad_sh(ret_region)
        split4, _split4_json = nodes.JarJarSplatTexelSplit.execute(
            ret_region4, remainder4, tiny_targets, tiny_json, TARGET_PX, MAX_CHILDREN,
            True).args
        split4_region = _region_of(split4, rem_count,
                                   int(split4.positions.shape[1]) - rem_count)
        _check(checks, "texel split preserves SH bands above 0 (K=4)",
               int(split4.sh.shape[2]) == 4 and int(split4_region.sh.shape[2]) == 4
               and bool(torch.count_nonzero(split4_region.sh[:, :, 1:, :]).item() == 0),
               sh_bands=int(split4.sh.shape[2]))

        result["texel_split"] = {
            "runtime_s": round(t_split, 4), "stats": split_stats,
            "psnr_mean_db": round(mean_split, 3),
            "psnr_per_view_db": [round(v, 3) for v in split_psnr],
            "psnr_delta_vs_retexture_db": round(mean_split - mean_after, 3),
            "opacity_ab": {
                "preserve_psnr_db": round(mean_split, 3),
                "divide_psnr_db": round(mean_divide, 3),
                "delta_db": round(mean_split - mean_divide, 3),
                "median_parent_opacity": med_op,
                "composite_alpha_4_layers_preserve": composite_preserve,
                "composite_alpha_4_layers_divide": composite_divide,
            },
            "remainder_identical": split_same,
            "files": {
                "renders": [os.path.join(OUT_DIR, f"split_{i:02d}.png")
                            for i in range(VIEW_COUNT)],
                "compare": os.path.join(OUT_DIR, "split_compare.png"),
            },
        }
        log(f"  split {t_split:.2f} s, {children} children, PSNR {mean_split:.2f} dB")

        # ---- 8. Bake Arbitrary Views (whole model, 8 orbit cameras)
        log("\n[8] JarJarSplatBakeArbitraryViews (8 orbit cameras)")
        orbit_cams = [_orbit_camera_info_yaw(cam, 45.0 * k, DEV) for k in range(8)]
        orbit_json = json.dumps(
            [{"camera_info": c, "width": VIEW_RES, "height": VIEW_RES}
             for c in orbit_cams], indent=2)
        with open(os.path.join(OUT_DIR, "orbit_cameras.json"), "w", encoding="utf-8") as fh:
            fh.write(orbit_json)
        orbit_targets = []
        orbit_alphas = []
        for i, c in enumerate(orbit_cams):
            img, a = _render(splat, c, VIEW_RES, VIEW_RES)
            tf = img[..., CHANNEL_ROLL]
            orbit_targets.append(tf)
            orbit_alphas.append(a)
            _save_rgb(os.path.join(OUT_DIR, f"arbitrary_target_{i:02d}.png"), tf)
        orbit_targets = torch.stack(orbit_targets, 0)

        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        baked, baked_json = nodes.JarJarSplatBakeArbitraryViews.execute(
            splat, orbit_targets, orbit_json, 1.0, False).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_bake = time.perf_counter() - t0
        baked_stats = json.loads(baked_json)
        _check(checks, "arbitrary bake keeps the splat count unchanged",
               int(baked.positions.shape[1]) == n
               and baked_stats["counts"]["unchanged"] is True,
               count=int(baked.positions.shape[1]), expected=n)
        _check(checks, "arbitrary bake 262k x 8 runtime < 20 s", t_bake < 20.0,
               runtime_s=round(t_bake, 3), splats=n, views=len(orbit_cams))

        baked_imgs, baked_psnr = [], []
        for i, c in enumerate(orbit_cams):
            after, _a = _render(baked, c, VIEW_RES, VIEW_RES)
            m = (orbit_alphas[i].numpy() > 0.5)
            m = ndimage.binary_erosion(m, iterations=2)
            baked_imgs.append(after)
            baked_psnr.append(_psnr(after, orbit_targets[i], m))
            _save_rgb(os.path.join(OUT_DIR, f"arbitrary_{i:02d}.png"), after)
        _save_triptych(os.path.join(OUT_DIR, "arbitrary_compare.png"),
                       [orbit_targets[i] for i in range(8)], baked_imgs,
                       [torch.from_numpy(orbit_alphas[i].numpy()) for i in range(8)])
        mean_bake = _mean_finite(baked_psnr)
        _check(checks, "arbitrary bake rendered PSNR is high",
               mean_bake >= 24.0 and min(baked_psnr) >= 20.0,
               mean_db=round(mean_bake, 3),
               min_db=round(min(baked_psnr), 3),
               per_view_db=[round(v, 2) for v in baked_psnr],
               sampled_fraction=round(baked_stats["sampling"]["sampled_fraction"], 4))

        baked_pl, baked_pl_json = nodes.JarJarSplatBakeArbitraryViews.execute(
            splat, orbit_targets, orbit_json, 1.0, True).args
        bpl = json.loads(baked_pl_json)["preserve_light"]
        bpl_ratio = bpl["mean_lum_final"] / max(bpl["mean_lum_old"], 1e-8)
        _check(checks, "arbitrary bake preserve_light path is stable",
               bpl["mode"] in ("frequency_split", "mean_match_fallback")
               and 0.97 <= bpl_ratio <= 1.03
               and bool(torch.isfinite(baked_pl.sh).all()),
               mode=bpl["mode"], lumen_ratio=round(bpl_ratio, 4),
               clamped_fraction=round(bpl["clamped_fraction"], 4))

        splat4 = _pad_sh(splat)
        baked4, _baked4_json = nodes.JarJarSplatBakeArbitraryViews.execute(
            splat4, orbit_targets[:2],
            json.dumps(_subset_entries(core.parse_cameras_json(orbit_json, VIEW_RES, VIEW_RES),
                                       [0, 1]), indent=2), 1.0, False).args
        _check(checks, "arbitrary bake preserves SH bands above 0 (K=4)",
               int(baked4.sh.shape[2]) == 4
               and bool(torch.count_nonzero(baked4.sh[:, :, 1:, :]).item() == 0),
               sh_bands=int(baked4.sh.shape[2]))

        result["arbitrary_bake"] = {
            "runtime_s": round(t_bake, 4),
            "stats": baked_stats,
            "psnr_mean_db": round(mean_bake, 3),
            "psnr_per_view_db": [round(v, 3) for v in baked_psnr],
            "preserve_light": bpl,
            "files": {
                "cameras_json": os.path.join(OUT_DIR, "orbit_cameras.json"),
                "targets": [os.path.join(OUT_DIR, f"arbitrary_target_{i:02d}.png")
                            for i in range(8)],
                "renders": [os.path.join(OUT_DIR, f"arbitrary_{i:02d}.png")
                            for i in range(8)],
                "compare": os.path.join(OUT_DIR, "arbitrary_compare.png"),
            },
        }
        log(f"  arbitrary bake {t_bake:.2f} s, PSNR {mean_bake:.2f} dB, "
            f"{baked_stats['sampling']['sampled_fraction']*100:.1f}% sampled")

        # ---- 9. guard rails
        log("\n[9] guard rails")
        batched = Types.SPLAT(torch.cat([splat.positions, splat.positions]),
                              torch.cat([splat.scales, splat.scales]),
                              torch.cat([splat.rotations, splat.rotations]),
                              torch.cat([splat.opacities, splat.opacities]),
                              torch.cat([splat.sh, splat.sh]))
        try:
            nodes.JarJarSplatRegionViews.execute(batched, region, 4, 256, 40, 0.35, 0, "#808080")
            b_err = None
        except ValueError as e:
            b_err = str(e)
        _check(checks, "Region Views B>1 raises a clear error",
               b_err is not None and "batch size 1" in b_err, error=b_err)

        try:
            nodes.JarJarSplatRegionRetexture.execute(
                region, cut_rem, targets[:3], cameras_json, 1.0, FEATHER, False)
            c_err = None
        except ValueError as e:
            c_err = str(e)
        _check(checks, "camera/image count mismatch raises a clear error",
               c_err is not None and "cameras_json" in c_err and "frames" in c_err,
               error=c_err)

        try:
            core.parse_cameras_json('[{"width": 64, "height": 64}]')
            p_err = None
        except ValueError as e:
            p_err = str(e)
        _check(checks, "malformed camera entries raise a clear error",
               p_err is not None and "camera_info" in p_err, error=p_err)

        # bare list of camera_info dicts is accepted
        bare = json.dumps([e["camera_info"] for e in entries[:3]])
        bare_entries = core.parse_cameras_json(bare, VIEW_RES, VIEW_RES)
        _check(checks, "bare list of camera_info dicts is accepted",
               len(bare_entries) == 3 and bare_entries[0]["width"] == VIEW_RES,
               entries=len(bare_entries))
        # coverage_json style {camera_info: [{eye,target,fov}]} is accepted
        cov = json.dumps({"camera_info": [
            {"eye": [2.0, 0.3, 0.0], "target": [0.0, 0.0, 0.0], "fov": 40.0},
            {"eye": [0.0, 0.3, 2.0], "target": [0.0, 0.0, 0.0], "fov": 40.0}]})
        cov_entries = core.parse_cameras_json(cov, 256, 256)
        _check(checks, "coverage_json style camera_info list is accepted",
               len(cov_entries) == 2 and cov_entries[0]["width"] == 256,
               entries=len(cov_entries))

        # node output types
        _check(checks, "all four P1 nodes are registered with display names",
               all(i in _mod.NODE_CLASS_MAPPINGS for i in REGION_NODE_IDS)
               and len(_mod.NODE_DISPLAY_NAME_MAPPINGS) == node_count,
               display_names=len(_mod.NODE_DISPLAY_NAME_MAPPINGS), nodes=node_count)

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


def _kind_list(count):
    """Camera kinds as the node emits them (context views last)."""
    n_ctx = 2 if count >= 4 else 0
    return ["macro"] * max(count - n_ctx, 1) + ["context"] * n_ctx


if __name__ == "__main__":
    sys.exit(main())

