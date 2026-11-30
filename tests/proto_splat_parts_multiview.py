"""Multi-view SAM part proposal for gaussian splats.

Front-view SAM only labels what you can see from one camera. This prototype
renders six orbit views, proposes parts with SAM on each, lifts every mask to
3D on that view's front surface, fuses proposals that cover the same gaussians
(3D IoU), and partitions smallest-first. The point is to move gaussians out of
the unlabeled "base" layer using the sides and the back.

Run with the ComfyUI embedded python:
  python tests/proto_splat_parts_multiview.py
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

COMFY = r"D:\ComfyUIPortable\ComfyUI"
NODES = r"D:\repos\ComfyUI-MeesaJarJar\nodes"
sys.path.insert(0, COMFY)
sys.path.insert(0, NODES)

from comfy_extras.nodes_gaussian_splat import (  # noqa: E402
    _gaussian_ply_bytes, _lookat_camera_info, _parse_ply_gaussian, _render_gaussian,
)
import splat_region_core as C  # noqa: E402

CHEST = os.path.join(COMFY, "output", "3d", "ComfyUI_TripoSplat_00001_.ply")
SAM_CKPT = os.path.join(COMFY, "models", "sams", "sam_vit_b_01ec64.pth")
OUT = os.path.join(COMFY, "output", "splat_parts", "multiview")
W = H = 768
FOV = 45.0
ELEV = 10.0
DIST_SCALE = 1.15
DEPTH_TOL = 0.0025
MIN_AREA_PX = 500
POINTS_PER_SIDE = 24
MAX_PER_VIEW = 10
NMS_IOU = 0.55
MERGE_IOU = float(os.environ.get("MERGE_IOU", "0.45"))
MIN_PART_PTS = int(os.environ.get("MIN_PART_PTS", "800"))
VIEWS = (0, 60, 120, 180, 240, 300)
C0 = 0.28209479177387814
BG = (0.12, 0.12, 0.13)

torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def font(size=13):
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except Exception:
        return ImageFont.load_default()


def load(p):
    xyz, scl, rot, op, sh = _parse_ply_gaussian(open(p, "rb").read())
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    return t(xyz), t(scl), t(rot), t(op), t(sh)


def camera(yaw_deg, center, radius):
    y = math.radians(yaw_deg)
    el = math.radians(ELEV)
    off = torch.tensor(
        [math.sin(y) * math.cos(el), math.sin(el), math.cos(y) * math.cos(el)],
        device=dev) * radius
    return _lookat_camera_info(center + off, center, FOV, dev)


def render(pos, scl, rot, op, sh, cam, w=W, h=H, bg=BG):
    rgb = (sh[:, 0, :] * C0 + 0.5).clamp(0, 1)
    return _render_gaussian(pos, rgb, op[:, None] if op.dim() == 1 else op,
                            scl, rot, w, h, 1.0, bg, cam, sharpen=2.0)[0]


def lift(pos, cam, mask, diag, w=W, h=H):
    proj = C.project_points(pos, cam, w, h, dev)
    bufs = C.centre_buffers(pos, cam, w, h, dev)
    u = proj["u"].long().clamp(0, w - 1)
    v = proj["v"].long().clamp(0, h - 1)
    inside = proj["valid"] & torch.tensor(mask, device=dev)[v, u]
    front = proj["z"] <= bufs["depth"][v, u] + DEPTH_TOL * diag
    return torch.nonzero(inside & front).flatten().cpu().numpy()


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return float(inter) / max(float(np.logical_or(a, b).sum()), 1.0)


def palette(n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    return np.stack([np.array(cmap(i % 20)[:3]) for i in range(n)], 0)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    t0 = time.time()
    pos, scl, rot, op, sh = load(CHEST)
    n = pos.shape[0]
    world = pos * torch.tensor([1.0, -1.0, -1.0], device=dev)
    mn, mx = world.min(0).values, world.max(0).values
    center = (mn + mx) * 0.5
    diag = float((mx - mn).norm())
    radius = 0.5 * diag / math.tan(math.radians(FOV) / 2) * DIST_SCALE
    log(f"loaded {n:,} gaussians, diag {diag:.3f}, camera radius {radius:.3f}")

    # ---- SAM per view (masks cached on disk so thresholds can be re-tuned fast)
    mask_dir = os.path.join(OUT, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    reuse = os.environ.get("REUSE_MASKS") == "1"
    gen = None
    if not reuse:
        from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
        sam = sam_model_registry["vit_b"](checkpoint=SAM_CKPT).to(dev)
        gen = SamAutomaticMaskGenerator(
            sam, points_per_side=POINTS_PER_SIDE, pred_iou_thresh=0.86,
            stability_score_thresh=0.90, crop_n_layers=0,
            min_mask_region_area=MIN_AREA_PX)

    def bbox_of(m):
        ys, xs = np.nonzero(m)
        return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    views, proposals = [], []
    for az in VIEWS:
        t = time.time()
        cam = camera(az, center, radius)
        img = render(pos, scl, rot, op, sh, cam)
        u8 = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(u8).save(os.path.join(OUT, f"view_{az:03d}.png"))
        cache = os.path.join(mask_dir, f"masks_{az:03d}.npy")
        if reuse and os.path.exists(cache):
            kept = [{"segmentation": m > 0.5, "area": int((m > 0.5).sum()),
                     "bbox": bbox_of(m > 0.5), "predicted_iou": 0.0}
                    for m in np.load(cache)]
        else:
            masks = gen.generate(u8)
            masks = [m for m in masks
                     if int(m["area"]) >= MIN_AREA_PX and int(m["area"]) < 0.6 * W * H]
            masks.sort(key=lambda m: m["area"], reverse=True)
            kept = []
            for m in masks:
                if any(iou(m["segmentation"], k["segmentation"]) > NMS_IOU for k in kept):
                    continue
                kept.append(m)
                if len(kept) >= MAX_PER_VIEW:
                    break
            np.save(cache, np.stack([m["segmentation"] for m in kept], 0).astype(np.float32))
        for mi, m in enumerate(kept):
            ids = lift(pos, cam, m["segmentation"], diag)
            if len(ids) < 32:
                continue
            if len(ids) > 0.30 * n:
                log(f"  skip whole-object proposal view {az} mask {mi} "
                    f"({len(ids):,} gaussians)")
                continue
            proposals.append({
                "view": az, "mask": mi, "ids": ids, "area": int(m["area"]),
                "bbox": [int(v) for v in m["bbox"]], "cam": cam,
                "iou": float(m["predicted_iou"]),
            })
        views.append({"az": az, "found": len(kept), "kept": len(kept),
                      "lifted": sum(1 for p in proposals if p["view"] == az)})
        log(f"view {az:3d}: {len(kept)} masks, "
            f"{sum(1 for p in proposals if p['view'] == az)} lifted, {time.time() - t:.1f}s")

    # ---- fuse proposals that cover the same surface
    p = len(proposals)
    M = np.zeros((p, n), np.uint8)
    for i, pr in enumerate(proposals):
        M[i, pr["ids"]] = 1
    sizes = M.sum(1).astype(np.float64)
    inter = M.astype(np.float32) @ M.T.astype(np.float32)
    union = sizes[:, None] + sizes[None, :] - inter
    iou3d = inter / np.maximum(union, 1.0)
    off = iou3d - np.eye(p)
    max_iou = off.max(1) if p > 1 else np.zeros(p)
    log("3D IoU: " + "  ".join(
        f">={t}: {int((off > t).sum() // 2)} pairs" for t in (0.1, 0.2, 0.3, 0.45)))
    log("max partner IoU per proposal: median "
        f"{np.median(max_iou):.2f} p90 {np.percentile(max_iou, 90):.2f}")
    uf = UF(p)
    chunk = sizes.astype(np.int64).tolist()
    merged = 0
    for i in range(p):
        for j in range(i + 1, p):
            if iou3d[i, j] < MERGE_IOU:
                continue
            ri, rj = uf.find(i), uf.find(j)
            if ri == rj or chunk[ri] + chunk[rj] > 0.30 * n:
                continue
            uf.union(ri, rj)
            chunk[uf.find(ri)] = chunk[ri] + chunk[rj]
            merged += 1
    groups = {}
    for i in range(p):
        groups.setdefault(uf.find(i), []).append(i)
    clusters = []
    for members in groups.values():
        ids = np.flatnonzero(M[members].max(0))
        best = max(members, key=lambda i: proposals[i]["area"])
        clusters.append({
            "ids": ids, "members": members,
            "views": sorted({proposals[i]["view"] for i in members}),
            "best": best,
            "area": proposals[best]["area"],
            "bbox": proposals[best]["bbox"],
            "iou": proposals[best]["iou"],
        })
    clusters.sort(key=lambda c: len(c["ids"]))
    log(f"fused {p} proposals into {len(clusters)} clusters ({merged} merges)")

    # ---- smallest-first partition
    labels = np.full(n, -1, np.int64)
    assigned = np.zeros(n, bool)
    order = []
    for ci, c in enumerate(clusters):
        take = np.setdiff1d(c["ids"], np.flatnonzero(assigned))
        if len(take) < MIN_PART_PTS:
            continue
        labels[take] = ci
        assigned[take] = True
        order.append(ci)
    base = np.flatnonzero(labels == -1)
    labeled = int(assigned.sum())
    log(f"partition: {len(order)} parts, base {len(base):,} "
        f"({100.0 * len(base) / n:.1f}%), labeled {labeled:,} "
        f"({100.0 * labeled / n:.1f}%)")

    # ---- part PLYs + atlas
    cols = palette(max(len(order), 1))
    font13 = font(13)
    thumbs, paths, part_rows = [], [], []
    for out_i, ci in enumerate(order):
        c = clusters[ci]
        ids = np.flatnonzero(labels == ci)
        part = [a[ids] for a in (pos, scl, rot, op, sh)]
        path = os.path.join(OUT, f"part_{out_i:02d}.ply")
        with open(path, "wb") as fh:
            fh.write(_gaussian_ply_bytes(*[a.detach().cpu() for a in part]))
        paths.append(path)
        src = proposals[c["best"]]
        img = render(*part, src["cam"])
        im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"))
        proj = C.project_points(part[0], src["cam"], W, H, dev)
        uu = proj["u"].cpu().numpy()
        vv = proj["v"].cpu().numpy()
        x0, x1 = int(max(0, uu.min() - 18)), int(min(W, uu.max() + 18))
        y0, y1 = int(max(0, vv.min() - 18)), int(min(H, vv.max() + 18))
        im = im.crop((x0, y0, x1, y1)).resize((280, 280), Image.LANCZOS)
        cell = Image.new("RGB", (280, 310), (16, 17, 20))
        cell.paste(im, (0, 30))
        ImageDraw.Draw(cell).text(
            (6, 8), f"{out_i}: {len(ids):,}  v{','.join(str(v) for v in c['views'])}",
            fill=(230, 230, 230), font=font13)
        thumbs.append(cell)
        part_rows.append({"part": f"part_{out_i:02d}", "count": int(len(ids)),
                          "views": c["views"], "source_view": src["view"],
                          "mask_index": src["mask"], "mask_px": c["area"],
                          "path": path})
    with open(os.path.join(OUT, "base.ply"), "wb") as fh:
        fh.write(_gaussian_ply_bytes(pos[base].detach().cpu(), scl[base].detach().cpu(),
                                     rot[base].detach().cpu(), op[base].detach().cpu(),
                                     sh[base].detach().cpu()))

    cols_n = 4
    rows = (len(thumbs) + cols_n - 1) // cols_n
    atlas = Image.new("RGB", (cols_n * 280, rows * 310), (10, 11, 13))
    for i, t in enumerate(thumbs):
        atlas.paste(t, ((i % cols_n) * 280, (i // cols_n) * 310))
    atlas.save(os.path.join(OUT, "atlas.png"))

    # ---- color map from three views + composite PSNR vs the front render
    def color_map(cam, name):
        sh2 = sh.clone()
        for out_i, ci in enumerate(order):
            ids = torch.tensor(np.flatnonzero(labels == ci), device=dev)
            sh2[ids, 0, :] = (torch.tensor(cols[out_i], device=dev, dtype=torch.float32) - 0.5) / C0
        if len(base):
            sh2[torch.tensor(base, device=dev), 0, :] = (
                torch.tensor([0.32, 0.32, 0.34], device=dev) - 0.5) / C0
        img = render(pos, scl, rot, op, sh2, cam)
        Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
            os.path.join(OUT, name))

    front = camera(0, center, radius)
    color_map(camera(120, center, radius), "color_120.png")
    color_map(camera(180, center, radius), "color_180.png")

    sh2 = sh.clone()
    for out_i, ci in enumerate(order):
        ids = torch.tensor(np.flatnonzero(labels == ci), device=dev)
        sh2[ids, 0, :] = (torch.tensor(cols[out_i], device=dev, dtype=torch.float32) - 0.5) / C0
    if len(base):
        sh2[torch.tensor(base, device=dev), 0, :] = (
            torch.tensor([0.32, 0.32, 0.34], device=dev) - 0.5) / C0
    color_img = render(pos, scl, rot, op, sh2, front)
    Image.fromarray((color_img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
        os.path.join(OUT, "color_front.png"))

    idx = torch.tensor(np.concatenate(
        [np.flatnonzero(labels == ci) for ci in order] + [base]), device=dev)
    comp = [a[idx] for a in (pos, scl, rot, op, sh)]
    comp_img = render(*comp, front)
    full_img = render(pos, scl, rot, op, sh, front)
    a = full_img.clamp(0, 1).cpu().numpy()
    b = comp_img.clamp(0, 1).cpu().numpy()
    psnr = 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))
    Image.fromarray((comp_img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
        os.path.join(OUT, "composite_front.png"))

    # ---- contact sheet of the six views
    sheet = Image.new("RGB", (3 * 384, 2 * 384), (10, 11, 13))
    for i, az in enumerate(VIEWS):
        im = Image.open(os.path.join(OUT, f"view_{az:03d}.png")).resize((384, 384), Image.LANCZOS)
        sheet.paste(im, ((i % 3) * 384, (i // 3) * 384))
    sheet.save(os.path.join(OUT, "views.png"))

    payload = {
        "asset": CHEST, "gaussians": int(n), "parts": len(order),
        "base": int(len(base)), "base_fraction": round(len(base) / n, 4),
        "labeled_fraction": round(labeled / n, 4),
        "proposals": p, "clusters": len(clusters), "merges": merged,
        "psnr": round(psnr, 2), "views": views,
        "merge_iou": MERGE_IOU, "min_part_pts": MIN_PART_PTS,
        "part_rows": part_rows,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    log(f"done: {len(order)} parts, base {len(base):,}, PSNR {psnr:.2f} dB, "
        f"{time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
