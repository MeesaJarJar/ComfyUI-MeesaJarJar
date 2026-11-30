"""P2 acceptance test for splat region editing.

Run with the embedded python:

    D:\\ComfyUIPortable\\python_embeded\\python.exe tests/splat_region_p2.py

Uses the chest and the FRONT (az=0) view that shows the bail handle, not the
az=90 smoke-test lock. Pipeline:

    Select Region -> Cut Region -> Hole Backfill (image plate + fallback)
    -> Fit Part (silhouette + bbox baseline)

Outputs go to D:\\ComfyUIPortable\\ComfyUI\\output\\splat_region_p2 and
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
PART_PLY = os.path.join(COMFY, r"output\splat_region_proto\handle_splat_00001.ply")
OUT_DIR = os.path.join(COMFY, r"output\splat_region_p2")

sys.path.insert(0, os.path.join(REPO, "nodes"))
sys.path.insert(0, COMFY)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

import comfy.model_management
from comfy_api.latest import Types
from comfy_extras.nodes_gaussian_splat import (
    _lookat_camera_info,
    _parse_ply_gaussian,
    _render_gaussian,
)

import splat_region_core as core
import splat_region_nodes as nodes

DEV = comfy.model_management.get_torch_device()

# --------------------------------------------------------------------------- config
WIDTH = HEIGHT = 768
FOV = 45.0
ELEV_DEG = 10.0
DIST_FACTOR = 1.15
MASK_ELLIPSE = (445, 523, 50, 45)      # handle + plate at 768x768, az=0 view
GROW_RADIUS = 0.012
GROW_PX = 2
COLOR_AFFINITY = 0.0                   # full assembly: handle + plate
MAX_COUNT = 15000
MARGIN = 0.008
COLLAR = 0.015
DENSITY = 1.0
LAYERS = 2
FEATHER = 0.01

EXPECTED_PLY_POINTS = 262176
EXPECTED_PART_POINTS = 64800
EXPECTED_NODES = 69
P2_NODE_IDS = ["JarJarSplatHoleBackfill", "JarJarSplatFitPart"]
ALL_NODE_IDS = [
    "JarJarSplatSelectView", "JarJarSplatSelectRegion", "JarJarSplatCutRegion",
    "JarJarSplatRegionViews", "JarJarSplatRegionRetexture",
    "JarJarSplatTexelSplit", "JarJarSplatBakeArbitraryViews",
    "JarJarSplatHoleBackfill", "JarJarSplatFitPart",
]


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


def _crop2(path, img, cx, cy, half=110, size=440):
    arr = img.detach().float().cpu().numpy() if torch.is_tensor(img) else np.asarray(img, np.float32)
    arr = np.clip(arr, 0, 1)
    tile = arr[max(0, cy - half):cy + half, max(0, cx - half):cx + half]
    Image.fromarray((tile * 255.0 + 0.5).astype(np.uint8)).resize(
        (size, size), Image.LANCZOS).save(path)


def _check(checks, name, ok, **detail):
    checks.append({"name": name, "pass": bool(ok), **detail})
    log(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(ok)


def _render(splat, camera_info, width, height, bg=(0.12, 0.12, 0.12), style="color"):
    """Render a SPLAT with frustum culling (needed for close-up cameras)."""
    n = int(splat.positions.shape[1])
    real = int(splat.counts[0]) if splat.counts is not None else n
    p = splat.positions[0, :real]
    idx = core.cull_to_view(p, camera_info, width, height, device=DEV).cpu()
    return _render_gaussian(
        p[idx], core.sh_to_rgb(splat.sh[0, :real])[idx],
        splat.opacities[0, :real].reshape(-1)[idx], splat.scales[0, :real][idx],
        splat.rotations[0, :real][idx], int(width), int(height), 1.0, bg,
        camera_info, sharpen=2.0, render_style=style)


def _render_cov(splat, camera_info, width, height):
    """Coverage alpha of a SPLAT (culled), numpy (H,W)."""
    n = int(splat.positions.shape[1])
    real = int(splat.counts[0]) if splat.counts is not None else n
    p = splat.positions[0, :real]
    idx = core.cull_to_view(p, camera_info, width, height, device=DEV).cpu()
    _img, cov = _render_gaussian(
        p[idx], torch.ones((int(idx.numel()), 3), device=p.device),
        splat.opacities[0, :real].reshape(-1)[idx], splat.scales[0, :real][idx],
        splat.rotations[0, :real][idx], int(width), int(height), 1.0, (0, 0, 0),
        camera_info, sharpen=2.0)
    return cov.detach().float().cpu().numpy()


def _load_ply(path):
    xyz, scale, rot, opacity, sh = (
        np.asarray(a, np.float32) for a in _parse_ply_gaussian(open(path, "rb").read()))
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()
    return Types.SPLAT(t(xyz)[None], t(scale)[None], t(rot)[None],
                       t(opacity).reshape(1, -1, 1), t(sh)[None]), len(xyz)


def _pad_sh_nonzero(splat, bands=3, value=0.05):
    """Pad SH to K=bands+1 with a non-zero value, to prove bands are preserved."""
    k = int(splat.sh.shape[2])
    target = int(bands) + 1
    if k >= target:
        return splat
    extra = torch.full((splat.sh.shape[0], splat.sh.shape[1], target - k,
                        splat.sh.shape[3]), float(value), dtype=splat.sh.dtype)
    sh = torch.cat([splat.sh, extra], dim=2)
    return Types.SPLAT(splat.positions, splat.scales, splat.rotations,
                       splat.opacities, sh, counts=None)


def _same_rows(a, b, rows):
    """Bit-identical check for the first ``rows`` of two B=1 splats."""
    return bool(
        torch.equal(a.positions[0, :rows], b.positions[0, :rows])
        and torch.equal(a.scales[0, :rows], b.scales[0, :rows])
        and torch.equal(a.rotations[0, :rows], b.rotations[0, :rows])
        and torch.equal(a.opacities[0, :rows].reshape(-1),
                        b.opacities[0, :rows].reshape(-1))
        and torch.equal(a.sh[0, :rows], b.sh[0, :rows]))


def _region_of(merged, start, count):
    return core.subset_splat(merged, np.arange(int(start), int(start) + int(count)))


# --------------------------------------------------------------------------- setup
def _pack_registration(checks):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "meesajarjar_pack", os.path.join(REPO, "__init__.py"),
        submodule_search_locations=[REPO])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["meesajarjar_pack"] = mod
    spec.loader.exec_module(mod)
    present = {i: i in mod.NODE_CLASS_MAPPINGS for i in ALL_NODE_IDS}
    count = len(mod.NODE_CLASS_MAPPINGS)
    _check(checks, "pack registers 68 nodes including the 2 P2 nodes",
           count == EXPECTED_NODES and all(present.values()),
           node_count=count, expected=EXPECTED_NODES, new_ids=present,
           display_names=len(mod.NODE_DISPLAY_NAME_MAPPINGS))
    return mod, count


def _front_camera(splat):
    """az=0 / elevation 10 view that shows the bail handle (world frame)."""
    xyz = splat.positions[0].detach().cpu().numpy()
    lo, hi, diag = core.bbox_of(xyz)
    center_s = (lo + hi) * 0.5
    center_w = center_s * np.array([1.0, -1.0, -1.0], np.float32)
    radius = 0.5 * diag / math.tan(math.radians(FOV) / 2.0) * DIST_FACTOR
    el = math.radians(ELEV_DEG)
    eye = center_w + radius * np.array([0.0, math.sin(el), math.cos(el)], np.float32)
    return _lookat_camera_info(eye, center_w, FOV, DEV), center_w, radius, eye, diag


# --------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    checks = []
    result = {
        "ply": PLY, "part_ply": PART_PLY,
        "spec": os.path.join(REPO, "docs", "splat_region_edit_spec.md"),
        "torch": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "output_dir": OUT_DIR,
        "params": {
            "width": WIDTH, "height": HEIGHT, "fov": FOV, "elevation_deg": ELEV_DEG,
            "distance_factor": DIST_FACTOR, "mask_ellipse": list(MASK_ELLIPSE),
            "grow_radius": GROW_RADIUS, "grow_px": GROW_PX,
            "color_affinity": COLOR_AFFINITY, "max_count": MAX_COUNT,
            "margin": MARGIN, "collar": COLLAR, "density": DENSITY,
            "layers": LAYERS, "feather": FEATHER,
        },
    }
    log("=" * 78)
    log("Splat region editing P2 acceptance test")
    log(f"  python  {sys.executable}")
    log(f"  torch   {torch.__version__}  cuda={torch.cuda.is_available()}")
    log(f"  output  {OUT_DIR}")
    log("=" * 78)

    try:
        # ---- 1. registration
        log("\n[1] pack registration")
        _mod, node_count = _pack_registration(checks)
        result["pack"] = {"node_count": node_count, "new_nodes": P2_NODE_IDS}

        # ---- 2. load chest + part
        log("\n[2] load chest and generated part")
        t0 = time.perf_counter()
        chest, n = _load_ply(PLY)
        part, pn = _load_ply(PART_PLY)
        load_s = time.perf_counter() - t0
        ppos = part.positions[0].detach().cpu().numpy()
        psz = ppos.max(0) - ppos.min(0)
        _check(checks, "chest and part PLY point counts",
               n == EXPECTED_PLY_POINTS and pn == EXPECTED_PART_POINTS,
               chest=n, part=pn, load_s=round(load_s, 3))
        _check(checks, "part is the horizontal bail (length on z, thin on x)",
               psz[2] > 3.0 * psz[0] and psz[2] > 3.0 * psz[1],
               part_bbox_size=[round(float(v), 4) for v in psz])
        result["asset"] = {
            "chest_points": n, "part_points": pn,
            "part_bbox_size": [float(v) for v in psz],
            "chest_sh_bands": int(chest.sh.shape[2]),
            "part_sh_bands": int(part.sh.shape[2]),
            "load_s": round(load_s, 4),
        }

        # ---- 3. camera + mask + Select/Cut
        log("\n[3] front camera, painted mask, Select Region + Cut Region")
        cam, center_w, radius, eye, diag = _front_camera(chest)
        _save_rgb(os.path.join(OUT_DIR, "view_full_front.png"),
                  _render(chest, cam, WIDTH, HEIGHT)[0])
        mask_img = Image.new("L", (WIDTH, HEIGHT), 0)
        cx, cy, rx, ry = MASK_ELLIPSE
        ImageDraw.Draw(mask_img).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        mask_np = np.asarray(mask_img, np.float32) / 255.0
        mask_t = torch.from_numpy(mask_np)[None]
        _save_mask(os.path.join(OUT_DIR, "select_mask.png"), mask_np)

        t0 = time.perf_counter()
        region, remainder, _overlay, sel_json, region_count = (
            nodes.JarJarSplatSelectRegion.execute(
                chest, cam, mask_t, WIDTH, HEIGHT, GROW_RADIUS, GROW_PX,
                COLOR_AFFINITY, MAX_COUNT, False).args)
        t_select = time.perf_counter() - t0
        t0 = time.perf_counter()
        cut_rem, collar, cut_json = nodes.JarJarSplatCutRegion.execute(
            region, remainder, MARGIN, COLLAR).args
        t_cut = time.perf_counter() - t0
        cut_info = json.loads(cut_json)
        sel_info = json.loads(sel_json)
        rem_count = int(cut_rem.positions.shape[1])
        region_count = int(region_count)
        _check(checks, "select+cut produce the front bail region and hole",
               500 <= region_count <= 20000 and rem_count > 0
               and cut_info["counts"]["removed"] > 0,
               region=region_count, remainder=rem_count,
               removed=cut_info["counts"]["removed"],
               collar=cut_info["counts"]["collar"],
               hole_bbox_diag=round(cut_info["hole"]["bbox_diag"], 4))
        hole_c = np.asarray(cut_info["hole"]["center"], np.float32)
        hole_n = np.asarray(cut_info["hole"]["normal"], np.float32)
        pr = core.project_points(torch.from_numpy(hole_c)[None], cam, WIDTH, HEIGHT,
                                 torch.device("cpu"))
        hole_uv = [float(pr["u"][0]), float(pr["v"][0])]
        _check(checks, "hole centre projects inside the painted ellipse",
               abs(hole_uv[0] - cx) <= rx and abs(hole_uv[1] - cy) <= ry,
               hole_uv=[round(v, 2) for v in hole_uv], mask_centre=[cx, cy])
        result["select_cut"] = {
            "region_count": region_count, "remainder_count": rem_count,
            "counts": cut_info["counts"], "hole": cut_info["hole"],
            "hole_uv": hole_uv,
            "region_bbox_diag": sel_info["bbox"]["diagonal"],
            "runtime_s": {"select": round(t_select, 4), "cut": round(t_cut, 4)},
        }

        # ---- 4. image plate: full render, mask the hole, cv2 inpaint
        log("\n[4] inpainted background plate (cv2 Telea)")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        full_img, _full_alpha = _render(chest, cam, WIDTH, HEIGHT)
        _ri, region_cov_t = _render_gaussian(
            region.positions[0], torch.ones((region_count, 3), device=DEV),
            region.opacities[0].reshape(-1), region.scales[0], region.rotations[0],
            WIDTH, HEIGHT, 1.0, (0.0, 0.0, 0.0), cam, sharpen=2.0)
        region_cov = region_cov_t.detach().float().cpu().numpy()
        hole_alpha = region_cov > 0.05
        # Spec step 4: fill the whole assembly mask, not just the colour-gated
        # hole. The region alpha is always included; the painted mask adds the
        # plate/band area so cv2 does not drag the dark iron band into the fill.
        inpaint_mask = ndimage.binary_dilation(
            hole_alpha | (mask_np > 0.5), iterations=3)
        plate = cv2.inpaint(
            (np.clip(full_img.detach().cpu().numpy(), 0, 1) * 255 + 0.5).astype(np.uint8),
            (inpaint_mask.astype(np.uint8) * 255), 9, cv2.INPAINT_TELEA)
        plate = plate.astype(np.float32) / 255.0
        # Diagnostic: the literal region-alpha-only inpaint (stays dark where
        # the hole straddles the iron band -- see the spec's finding log).
        plate_regionalpha = cv2.inpaint(
            (np.clip(full_img.detach().cpu().numpy(), 0, 1) * 255 + 0.5).astype(np.uint8),
            (ndimage.binary_dilation(hole_alpha, iterations=3).astype(np.uint8) * 255),
            5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        t_plate = time.perf_counter() - t0
        _save_rgb(os.path.join(OUT_DIR, "backfill_plate.png"), plate)
        _save_rgb(os.path.join(OUT_DIR, "backfill_plate_regionalpha.png"), plate_regionalpha)
        _crop2(os.path.join(OUT_DIR, "backfill_plate_crop.png"), plate, cx, cy, 160, 320)
        _save_mask(os.path.join(OUT_DIR, "backfill_inpaint_mask.png"),
                   inpaint_mask.astype(np.float32))
        _check(checks, "plate inpaints the rendered hole and the painted assembly",
               float(inpaint_mask[hole_alpha].mean()) > 0.999
               and float(inpaint_mask[mask_np > 0.5].mean()) > 0.999,
               inpaint_px=int(inpaint_mask.sum()), hole_px=int(hole_alpha.sum()),
               painted_mask_px=int((mask_np > 0.5).sum()),
               hole_mean_rgb=[round(float(v), 4) for v in plate[hole_alpha].mean(0)],
               regionalpha_only_mean_rgb=[round(float(v), 4)
                                          for v in plate_regionalpha[hole_alpha].mean(0)])
        result["plate"] = {
            "inpaint_px": int(inpaint_mask.sum()),
            "hole_px": int(hole_alpha.sum()),
            "hole_mean_rgb": [float(v) for v in plate[hole_alpha].mean(0)],
            "runtime_s": round(t_plate, 4),
            "file": os.path.join(OUT_DIR, "backfill_plate.png"),
        }

        # ---- 5. Hole Backfill (image path)
        log("\n[5] JarJarSplatHoleBackfill (IMAGE plate)")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        backfilled, bf_json = nodes.JarJarSplatHoleBackfill.execute(
            cut_rem, region, cam, WIDTH, HEIGHT, torch.from_numpy(plate)[None].to(DEV),
            mask_t, DENSITY, LAYERS, FEATHER).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_bf = time.perf_counter() - t0
        bf = json.loads(bf_json)
        bf_count = int(backfilled.positions.shape[1])
        graft_count = bf["counts"]["graft"]
        rem_same = _same_rows(backfilled, cut_rem, rem_count)
        _check(checks, "backfill merges remainder + graft, remainder bit-identical",
               bf_count == rem_count + graft_count and rem_same,
               merged=bf_count, expected=rem_count + graft_count,
               graft=graft_count, remainder_identical=rem_same,
               grid_uv=bf["counts"]["grid_uv"], layers=bf["counts"]["layers"])
        _check(checks, "backfill grid is clamped and the plane frame is sane",
               2 <= bf["counts"]["graft"] <= 200000
               and abs(bf["plane"]["det"] - 1.0) <= 1e-4
               and bf["plane"]["surface_mode"] in ("ring_visible", "ring", "ring_wide"),
               graft=bf["counts"]["graft"],
               grid_uv=bf["counts"]["grid_uv"],
               spacing=round(bf["grid"]["spacing_used"], 5),
               det=round(bf["plane"]["det"], 6),
               surface_mode=bf["plane"]["surface_mode"],
               rim_offset=round(bf["plane"]["rim_offset"], 5))
        cov_bf = _render_cov(backfilled, cam, WIDTH, HEIGHT)
        hole_cover = float((cov_bf[hole_alpha] >= 0.5).mean())
        _check(checks, "backfill closes the removed region (alpha coverage)",
               hole_cover >= 0.98,
               hole_px=int(hole_alpha.sum()), covered_fraction=round(hole_cover, 5),
               min_alpha=round(float(cov_bf[hole_alpha].min()), 4),
               mean_alpha=round(float(cov_bf[hole_alpha].mean()), 4))
        _check(checks, "backfill runtime < 5 s", t_bf < 5.0,
               runtime_s=round(t_bf, 4), splats=bf_count)
        _check(checks, "backfill uses the image path and reports its mode",
               bf["colour"]["mode"] == "image_bilinear"
               and bf["colour"]["sampled"] == graft_count,
               colour_mode=bf["colour"]["mode"], sampled=bf["colour"]["sampled"],
               mean_rgb=[round(float(v), 4) for v in bf["colour"]["mean_rgb"]])

        # SH bands above 0 survive the graft (non-zero padding proves it)
        region4 = _pad_sh_nonzero(region)
        remainder4 = _pad_sh_nonzero(cut_rem)
        bf4, bf4_json = nodes.JarJarSplatHoleBackfill.execute(
            remainder4, region4, cam, WIDTH, HEIGHT,
            torch.from_numpy(plate)[None].to(DEV), mask_t, DENSITY, LAYERS,
            FEATHER).args
        bf4_info = json.loads(bf4_json)
        higher = bf4.sh[0, rem_count:, 1:, :]
        _check(checks, "backfill preserves SH bands above 0 (K=4, non-zero)",
               int(bf4.sh.shape[2]) == 4
               and int(bf4_info["counts"]["sh_bands"]) == 4
               and bool(torch.allclose(higher, torch.full_like(higher, 0.05))),
               sh_bands=int(bf4.sh.shape[2]),
               graft_higher_bands_mean=round(float(higher.mean()), 5))

        graft_only = _region_of(backfilled, rem_count, graft_count)
        result["backfill"] = {
            "runtime_s": round(t_bf, 4), "info": bf,
            "merged": bf_count, "remainder_identical": rem_same,
            "hole_coverage": round(hole_cover, 5),
            "min_hole_alpha": round(float(cov_bf[hole_alpha].min()), 5),
            "files": {},
        }

        # ---- 6. Hole Backfill (fallback, no image)
        log("\n[6] JarJarSplatHoleBackfill (no IMAGE, screen-space fallback)")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        backfilled_fb, bf_fb_json = nodes.JarJarSplatHoleBackfill.execute(
            cut_rem, region, cam, WIDTH, HEIGHT, None, mask_t,
            DENSITY, LAYERS, FEATHER).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_bf_fb = time.perf_counter() - t0
        bf_fb = json.loads(bf_fb_json)
        mean_a = np.asarray(bf["colour"]["mean_rgb"], np.float32)
        mean_b = np.asarray(bf_fb["colour"]["mean_rgb"], np.float32)
        _check(checks, "no-image fallback reports an inpaint/horizontal mode",
               bf_fb["colour"]["mode"] in ("cv2_telea_bilinear",
                                           "horizontal_row_fill_bilinear")
               and "image_bilinear" not in bf_fb["colour"]["mode"],
               colour_mode=bf_fb["colour"]["mode"],
               hole_px=bf_fb["colour"].get("hole_px"),
               mean_rgb=[round(float(v), 4) for v in bf_fb["colour"]["mean_rgb"]])
        _check(checks, "fallback differs from the supplied plate and stays in gamut",
               float(np.abs(mean_a - mean_b).max()) > 0.002
               and 0.0 <= float(mean_b.min()) and float(mean_b.max()) <= 1.0,
               image_mean=[round(float(v), 4) for v in mean_a],
               fallback_mean=[round(float(v), 4) for v in mean_b])
        _check(checks, "fallback runtime < 5 s", t_bf_fb < 5.0,
               runtime_s=round(t_bf_fb, 4))
        result["backfill_noimage"] = {
            "runtime_s": round(t_bf_fb, 4), "info": bf_fb,
        }

        # ---- 7. Fit Part (silhouette)
        log("\n[7] JarJarSplatFitPart (silhouette, same camera + mask)")
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t0 = time.perf_counter()
        merged, part_out, fit_json = nodes.JarJarSplatFitPart.execute(
            backfilled, part, cut_json, WIDTH, HEIGHT, cam, mask_t,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, True, 1.25).args
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        t_fit = time.perf_counter() - t0
        fit = json.loads(fit_json)
        merged_count = int(merged.positions.shape[1])
        _check(checks, "fit merges the part after the backfilled remainder",
               merged_count == bf_count + pn
               and int(part_out.positions.shape[1]) == pn
               and _same_rows(merged, backfilled, bf_count),
               merged=merged_count, expected=bf_count + pn,
               part_out=int(part_out.positions.shape[1]),
               remainder_identical=_same_rows(merged, backfilled, bf_count))
        rot_delta = float((part_out.rotations[0].cpu()
                           - part.rotations[0].cpu()).abs().max())
        _check(checks, "part gaussian rotations are rotated by the attachment matrix",
               rot_delta > 0.1, max_quat_delta=round(rot_delta, 4))
        s0 = fit["fit"]["scale_anchor_s0"]
        _check(checks, "silhouette scale stays inside the anchored 0.75..1.25*s0 window",
               0.75 * s0 - 1e-6 <= fit["fit"]["scale_used"] <= 1.25 * s0 + 1e-6,
               s0=round(s0, 5), scale_used=round(fit["fit"]["scale_used"], 5),
               scale_final=round(fit["fit"]["scale_final"], 5),
               mode=fit["fit"]["mode"])
        _check(checks, "silhouette IoU is usable and matches/beats the bbox baseline",
               fit["fit"]["iou_final"] >= 0.15
               and fit["fit"]["iou_final"] >= fit["fit"]["iou_bbox_baseline"] - 0.02,
               iou=round(fit["fit"]["iou_final"], 4),
               bbox_baseline=round(fit["fit"]["iou_bbox_baseline"], 4),
               iou_s0=None if fit["fit"]["iou_s0"] is None else round(fit["fit"]["iou_s0"], 4),
               area_ratio=round(fit["fit"]["area_ratio"], 4),
               hole_extents=[round(fit["fit"]["hole_extents"]["width"], 4),
                             round(fit["fit"]["hole_extents"]["height"], 4)])
        dmin = fit["placement"]["part_depth_min"]
        dmax = fit["placement"]["part_depth_max"]
        _check(checks, "part sits on the surface, not inside and not floating",
               0.0 < dmin < 0.06 and 0.02 < dmax < 0.20
               and abs(fit["placement"]["part_depth_rel_surface"]
                       + fit["hole"]["inset"]) < 0.004,
               depth_min=round(dmin, 5), depth_max=round(dmax, 5),
               surface_offset=round(fit["hole"]["surface_offset"], 5),
               inset=round(fit["hole"]["inset"], 5),
               depth_rel_surface=round(fit["placement"]["part_depth_rel_surface"], 5))
        _check(checks, "part is placed horizontally (tangent extent > up extent)",
               fit["placement"]["horizontal"]
               and fit["placement"]["extent_tangent"]
               > 1.5 * fit["placement"]["extent_up"],
               extent_tangent=round(fit["placement"]["extent_tangent"], 4),
               extent_up=round(fit["placement"]["extent_up"], 4))
        _check(checks, "match_stats reports the local remainder ratios",
               fit["stats"]["match_stats"] is True
               and fit["stats"]["ratio_scale"] > 0.0
               and 0.25 <= fit["stats"]["applied_scale_ratio"] <= 4.0
               and fit["stats"]["remainder_median_opacity"] > 0.0,
               remainder_scale=round(fit["stats"]["remainder_median_scale"], 5),
               remainder_opacity=round(fit["stats"]["remainder_median_opacity"], 4),
               part_scale_before=round(fit["stats"]["part_median_scale_before"], 6),
               ratio_scale=round(fit["stats"]["ratio_scale"], 3),
               applied_scale=round(fit["stats"]["applied_scale_ratio"], 3),
               part_scale_after=round(fit["stats"]["part_median_scale_after"], 6),
               ratio_opacity=round(fit["stats"]["ratio_opacity"], 4))
        _check(checks, "fit runtime < 10 s", t_fit < 10.0,
               runtime_s=round(t_fit, 4), part=pn, remainder=bf_count)

        # user scale/rot/offset apply on top of the fitted transform
        user_merged, user_part, user_json = nodes.JarJarSplatFitPart.execute(
            backfilled, part, cut_json, WIDTH, HEIGHT, cam, mask_t,
            0.8, 0.0, 15.0, 0.0, 0.0, 0.0, 0.01, True, True, 1.25).args
        user_fit = json.loads(user_json)
        _check(checks, "user scale/rotation/offset apply on top of the fit",
               abs(user_fit["fit"]["scale_final"]
                   - 0.8 * user_fit["fit"]["scale_used"]) < 1e-6
               and float((user_part.positions[0].cpu()
                          - part_out.positions[0].cpu()).abs().max()) > 0.005
               and int(user_merged.positions.shape[1]) == bf_count + pn
               and bool(torch.isfinite(user_part.positions).all()),
               scale_final=round(user_fit["fit"]["scale_final"], 5),
               scale_used=round(user_fit["fit"]["scale_used"], 5),
               max_delta=round(float((user_part.positions[0].cpu()
                                      - part_out.positions[0].cpu()).abs().max()), 5))

        # layers/density controls
        bf1, bf1_json = nodes.JarJarSplatHoleBackfill.execute(
            cut_rem, region, cam, WIDTH, HEIGHT, torch.from_numpy(plate)[None].to(DEV),
            mask_t, 1.0, 1, FEATHER).args
        bf1_info = json.loads(bf1_json)
        bf2x, bf2x_json = nodes.JarJarSplatHoleBackfill.execute(
            cut_rem, region, cam, WIDTH, HEIGHT, torch.from_numpy(plate)[None].to(DEV),
            mask_t, 2.0, 1, FEATHER).args
        bf2x_info = json.loads(bf2x_json)
        _check(checks, "layers scales the graft count and higher density halves spacing",
               bf1_info["counts"]["graft"] == bf1_info["counts"]["grid_uv"]
               and abs(bf2x_info["grid"]["spacing_used"]
                       / bf1_info["grid"]["spacing_used"] - 0.5) < 0.02
               and bf2x_info["counts"]["graft"] > bf1_info["counts"]["graft"],
               layers1_graft=bf1_info["counts"]["graft"],
               layers1_grid=bf1_info["counts"]["grid_uv"],
               density1_spacing=round(bf1_info["grid"]["spacing_used"], 5),
               density2_spacing=round(bf2x_info["grid"]["spacing_used"], 5),
               density2_graft=bf2x_info["counts"]["graft"])

        # SH bands above 0 on the part survive the fit
        part4 = _pad_sh_nonzero(part)
        bf4_input = _pad_sh_nonzero(backfilled)
        merged4, part4_out, fit4_json = nodes.JarJarSplatFitPart.execute(
            bf4_input, part4, cut_json, WIDTH, HEIGHT, cam, mask_t,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, True, 1.25).args
        fit4 = json.loads(fit4_json)
        ph = part4_out.sh[0, :, 1:, :]
        _check(checks, "fit preserves SH bands above 0 on the part (K=4, non-zero)",
               int(merged4.sh.shape[2]) == 4 and int(part4_out.sh.shape[2]) == 4
               and bool(torch.allclose(ph, torch.full_like(ph, 0.05))),
               sh_bands=int(merged4.sh.shape[2]),
               part_higher_bands_mean=round(float(ph.mean()), 5))

        # bbox-only fallback path (no camera/mask search) still works
        bbox_merged, bbox_part, bbox_json = nodes.JarJarSplatFitPart.execute(
            cut_rem, part, cut_json, WIDTH, HEIGHT, None, None,
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, True, 1.25).args
        bbox_info = json.loads(bbox_json)
        _check(checks, "bbox-only mode works without camera/mask",
               bbox_info["fit"]["mode"] == "bbox"
               and int(bbox_part.positions.shape[1]) == pn
               and bbox_info["fit"]["iou_final"] is None,
               mode=bbox_info["fit"]["mode"],
               scale_used=round(bbox_info["fit"]["scale_used"], 5),
               depth=[round(bbox_info["placement"]["part_depth_min"], 4),
                      round(bbox_info["placement"]["part_depth_max"], 4)])

        result["fit"] = {
            "runtime_s": round(t_fit, 4), "info": fit,
            "merged": merged_count, "part_out": int(part_out.positions.shape[1]),
            "rotation_quat_delta": rot_delta,
            "bbox_only": {
                "runtime_info": bbox_info,
                "merged": int(bbox_merged.positions.shape[1]),
            },
            "files": {},
        }
        log(f"  fit {t_fit:.2f} s, scale {fit['fit']['scale_used']:.4f} "
            f"(s0 {s0:.4f}), IoU {fit['fit']['iou_final']:.3f} vs bbox "
            f"{fit['fit']['iou_bbox_baseline']:.3f}, area {fit['fit']['area_ratio']:.3f}")
        log(f"  depth {dmin:.4f}..{dmax:.4f} along the normal (hole centre = 0), "
            f"surface {fit['hole']['surface_offset']:.4f}")

        # ---- 8. renders: before/backfill/after/part-only from front and +35
        log("\n[8] composite renders (front, +35 deg, graft-only, part-only)")
        el = math.radians(ELEV_DEG)
        eyes = {
            "front": eye,
            "35": center_w + radius * np.array(
                [math.sin(math.radians(35)) * math.cos(el), math.sin(el),
                 math.cos(math.radians(35)) * math.cos(el)], np.float32),
        }
        cam35 = _lookat_camera_info(eyes["35"], center_w, FOV, DEV)
        views = {}
        files = {}
        for name, e in eyes.items():
            ci = cam if name == "front" else cam35
            views[name] = {}
            files[name] = {}
            for tag, sp in (("before", cut_rem), ("backfill", backfilled),
                            ("after", merged), ("graft", graft_only),
                            ("part", part_out)):
                img, _a = _render(sp, ci, WIDTH, HEIGHT)
                views[name][tag] = img
                path = os.path.join(OUT_DIR, f"{tag}_{name}.png")
                _save_rgb(path, img)
                files[name][tag] = path
                if tag in ("before", "backfill", "after", "graft", "part"):
                    _crop2(os.path.join(OUT_DIR, f"{tag}_{name}_crop.png"), img,
                           cx if name == "front" else 300, cy, 110, 440)
        _save_rgb(os.path.join(OUT_DIR, "backfill_noimage_front.png"),
                  _render(backfilled_fb, cam, WIDTH, HEIGHT)[0])
        _crop2(os.path.join(OUT_DIR, "backfill_noimage_front_crop.png"),
               _render(backfilled_fb, cam, WIDTH, HEIGHT)[0], cx, cy, 110, 440)

        # composite closes the hole around the part: alpha in the hole >= 0.95
        cov_after = _render_cov(merged, cam, WIDTH, HEIGHT)
        uncovered = float((cov_after[hole_alpha] < 0.95).mean())
        _check(checks, "composite covers the hole around the part (alpha >= 0.95)",
               uncovered <= 0.01,
               hole_px=int(hole_alpha.sum()), uncovered_fraction=round(uncovered, 5),
               min_alpha=round(float(cov_after[hole_alpha].min()), 4))
        # and the backfill is visible in the plate around the part
        dark = views["front"]["after"]
        _check(checks, "composite renders are finite and in gamut",
               bool(torch.isfinite(views["front"]["after"]).all())
               and float(views["front"]["after"].min()) >= 0.0
               and float(views["front"]["after"].max()) <= 1.0,
               min=round(float(views["front"]["after"].min()), 4),
               max=round(float(views["front"]["after"].max()), 4))
        # part-only view is non-empty and what it changes is centred on the hole
        part_cov = _render_cov(part_out, cam, WIDTH, HEIGHT)
        part_px = part_cov > 0.5
        ys, xs = np.nonzero(part_px)
        cx_px = float(xs.mean()) if len(xs) else 0.0
        cy_px = float(ys.mean()) if len(ys) else 0.0
        _check(checks, "part-only silhouette is non-empty and centred on the hole",
               part_px.sum() > 500
               and abs(cx_px - hole_uv[0]) < 20 and abs(cy_px - hole_uv[1]) < 30,
               part_px=int(part_px.sum()),
               part_centroid=[round(cx_px, 2), round(cy_px, 2)],
               hole_uv=[round(v, 2) for v in hole_uv])

        result["renders"] = {
            "files": files,
            "composite_hole_uncovered_fraction": round(uncovered, 5),
            "part_silhouette_px": int(part_px.sum()),
            "part_centroid_px": [cx_px, cy_px],
            "cameras": {"front": cam, "35": cam35},
        }

        # ---- 9. guard rails
        log("\n[9] guard rails")
        try:
            nodes.JarJarSplatHoleBackfill.execute(
                (Types.SPLAT(torch.cat([cut_rem.positions, cut_rem.positions]),
                             torch.cat([cut_rem.scales, cut_rem.scales]),
                             torch.cat([cut_rem.rotations, cut_rem.rotations]),
                             torch.cat([cut_rem.opacities, cut_rem.opacities]),
                             torch.cat([cut_rem.sh, cut_rem.sh]))), region, cam,
                WIDTH, HEIGHT, None, mask_t, 1.0, 2, 0.01)
            b_err = None
        except ValueError as e:
            b_err = str(e)
        _check(checks, "Backfill B>1 raises a clear error",
               b_err is not None and "batch size 1" in b_err, error=b_err)

        try:
            nodes.JarJarSplatFitPart.execute(
                cut_rem, part, "{}", WIDTH, HEIGHT, cam, mask_t,
                1.0, 0, 0, 0, 0, 0, 0, True, True, 1.25)
            i_err = None
        except ValueError as e:
            i_err = str(e)
        _check(checks, "fit rejects info without hole center/normal",
               i_err is not None and "center/normal" in i_err, error=i_err)

        try:
            nodes.JarJarSplatHoleBackfill.execute(
                cut_rem, region, cam, WIDTH, HEIGHT,
                torch.zeros(1, 256, 256, 3, device=DEV), mask_t,
                1.0, 2, 0.01)
            s_err = None
        except ValueError as e:
            s_err = str(e)
        _check(checks, "backfill rejects a plate with the wrong resolution",
               s_err is not None and "width/height" in s_err, error=s_err)

        # Select Region info (top-level center/normal) is also accepted
        sel_merged, _sel_part, sel_fit_json = nodes.JarJarSplatFitPart.execute(
            cut_rem, part, sel_json, WIDTH, HEIGHT, cam, mask_t,
            1.0, 0, 0, 0, 0, 0, 0, True, True, 1.25).args
        sel_fit = json.loads(sel_fit_json)
        _check(checks, "fit accepts Select Region info (top-level center/normal)",
               int(sel_merged.positions.shape[1]) == rem_count + pn
               and sel_fit["fit"]["scale_used"] > 0.0,
               scale_used=round(sel_fit["fit"]["scale_used"], 5),
               mode=sel_fit["fit"]["mode"])

        _check(checks, "all nine region nodes are registered with display names",
               all(i in _mod.NODE_CLASS_MAPPINGS for i in ALL_NODE_IDS)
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


if __name__ == "__main__":
    sys.exit(main())

