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

def _asset(name):
    for d in ("output", "output254"):
        p = os.path.join(COMFY, d, "3d", name)
        if os.path.exists(p):
            return p
    return os.path.join(COMFY, "output", "3d", name)


CHEST = os.environ.get("CHEST") or _asset("ComfyUI_TripoSplat_00001_.ply")
SAM_CKPT = os.path.join(COMFY, "models", "sams", "sam_vit_b_01ec64.pth")
OUT = os.path.join(COMFY, "output", "splat_parts",
                   "multiview" + ("_" + os.environ["RUN"] if os.environ.get("RUN") else ""))
W = H = 768
FOV = 45.0
ELEV = 10.0
DIST_SCALE = 1.15
DEPTH_TOL = 0.0025
MIN_AREA_PX = 500
POINTS_PER_SIDE = int(os.environ.get("POINTS_PER_SIDE", "24"))
MAX_PER_VIEW = int(os.environ.get("MAX_PER_VIEW", "10"))
NMS_IOU = 0.55
MERGE_IOU = float(os.environ.get("MERGE_IOU", "0.45"))
MIN_PART_PTS = int(os.environ.get("MIN_PART_PTS", "800"))
GROW_PX = int(os.environ.get("GROW_PX", "0"))
SMOOTH = int(os.environ.get("SMOOTH", "1"))
SMOOTH_K = int(os.environ.get("SMOOTH_K", "12"))
SMOOTH_ITERS = int(os.environ.get("SMOOTH_ITERS", "2"))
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


def _views_from_env():
    raw = os.environ.get("VIEWS")
    if raw:
        return tuple((float(a), float(e)) for a, e in
                     (p.split(":") for p in raw.split(",") if p.strip()))
    return ((0, 10), (60, 10), (120, 10), (180, 10), (240, 10), (300, 10),
            (120, 55), (300, 55), (0, -35), (180, -35))


VIEWS = _views_from_env()


def camera(yaw_deg, elev_deg, center, radius):
    y = math.radians(yaw_deg)
    el = math.radians(elev_deg)
    off = torch.tensor(
        [math.sin(y) * math.cos(el), math.sin(el), math.cos(y) * math.cos(el)],
        device=dev) * radius
    return _lookat_camera_info(center + off, center, FOV, dev)


def render(pos, scl, rot, op, sh, cam, w=W, h=H, bg=BG):
    return render_a(pos, scl, rot, op, sh, cam, w, h, bg)[0]


def render_a(pos, scl, rot, op, sh, cam, w=W, h=H, bg=BG):
    rgb = (sh[:, 0, :] * C0 + 0.5).clamp(0, 1)
    return _render_gaussian(pos, rgb, op[:, None] if op.dim() == 1 else op,
                            scl, rot, w, h, 1.0, bg, cam, sharpen=2.0)


def expand_masks(kept, alpha_np, grow_px, w=W, h=H):
    """Grow SAM masks into unlabeled silhouette pixels (never shrink/overwrite).

    SAM leaves plain areas (large wood faces, lid exterior) unproposed. Inside
    the rendered silhouette those pixels are still visible surface, so assign
    each to the nearest raw mask - but only within `grow_px`, so a mask cannot
    jump across the whole object. Overlapping SAM masks stay overlapping; this
    only adds pixels that no mask covered.
    """
    from scipy.ndimage import distance_transform_edt
    masks = [m["segmentation"] for m in kept]
    if not masks:
        return [], 0
    covered = np.zeros((h, w), bool)
    for m in masks:
        covered |= m
    if grow_px <= 0:
        return masks, 0
    lid = np.zeros((h, w), np.int32)
    for i, m in enumerate(masks):
        lid[m & (lid == 0)] = i + 1          # overlapping pixels: larger mask wins
    need = (alpha_np > 0.5) & ~covered
    dist, idx = distance_transform_edt(~covered, return_indices=True)
    src = lid[tuple(idx)]
    take = need & (dist <= grow_px) & (src > 0)
    out = [m | (take & (src == i + 1)) for i, m in enumerate(masks)]
    return out, int(take.sum())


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


def components(ids, pts_np, min_pts, k=8, mult=3.0):
    """Split a gaussian subset into 3D-connected patches (kNN graph)."""
    if len(ids) < min_pts:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pts = pts_np[ids]
    k = min(k, len(pts))
    tree = cKDTree(pts)
    d, j = tree.query(pts, k=k)
    if k > 1:
        thr = mult * float(np.median(d[:, 1]))
        rows = np.repeat(np.arange(len(ids)), k - 1)
        cols = j[:, 1:].ravel()
        ok = d[:, 1:].ravel() <= thr
        g = coo_matrix((np.ones(int(ok.sum()), np.int8), (rows[ok], cols[ok])),
                       shape=(len(ids), len(ids)))
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.zeros(len(ids), np.int64)
    out = []
    for c in np.unique(lab):
        sel = ids[lab == c]
        if len(sel) >= min_pts:
            out.append(sel)
    out.sort(key=len)
    return out


def smooth_labels(labels, pts_np, k=8, self_weight=3):
    """Mode-filter labels over the 3D kNN graph (self votes count extra).

    Multi-view lifts put slightly different gaussians on each side of a part
    boundary; the mode filter removes that per-gaussian speckle while the
    self-weight keeps thin parts (straps, rivets) from being eaten.
    """
    from scipy.spatial import cKDTree
    n = len(labels)
    tree = cKDTree(pts_np)
    _, j = tree.query(pts_np, k=min(k + 1, n))
    nb = labels[j[:, 1:]] if j.shape[1] > 1 else labels[:, None]
    votes = np.concatenate(
        [np.repeat(labels[:, None], self_weight, 1), nb], axis=1)
    m = int(labels.max()) + 1
    counts = np.zeros((n, m), np.uint8)
    rows = np.arange(n)
    for c in range(votes.shape[1]):
        counts[rows, votes[:, c]] += 1
    return counts.argmax(1).astype(labels.dtype)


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

    views, proposals, whole_props = [], [], []
    for az, el in VIEWS:
        tag = f"a{int(round(az)):03d}_e{int(round(el)):+03d}"
        t = time.time()
        cam = camera(az, el, center, radius)
        img, alpha = render_a(pos, scl, rot, op, sh, cam)
        u8 = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(u8).save(os.path.join(OUT, f"view_{tag}.png"))
        cache = os.path.join(mask_dir, f"masks_{tag}.npy")
        if reuse and os.path.exists(cache):
            raw = [m > 0.5 for m in np.load(cache)]
        else:
            masks = gen.generate(u8)
            masks = [m for m in masks
                     if int(m["area"]) >= MIN_AREA_PX and int(m["area"]) < 0.6 * W * H]
            masks.sort(key=lambda m: m["area"], reverse=True)
            raw = []
            for m in masks:
                if any(iou(m["segmentation"], k) > NMS_IOU for k in raw):
                    continue
                raw.append(m["segmentation"])
                if len(raw) >= MAX_PER_VIEW:
                    break
            np.save(cache, np.stack(raw, 0).astype(np.float32))
        grown, added = expand_masks(
            [{"segmentation": m} for m in raw], alpha.cpu().numpy(), GROW_PX)
        kept = [{"segmentation": m, "area": int(m.sum()), "bbox": bbox_of(m),
                 "predicted_iou": 0.0} for m in grown]
        for mi, m in enumerate(kept):
            ids = lift(pos, cam, m["segmentation"], diag)
            if len(ids) < 32:
                continue
            prop = {
                "view": az, "elev": el, "tag": tag, "mask": mi, "ids": ids,
                "area": int(m["area"]), "bbox": [int(v) for v in m["bbox"]],
                "cam": cam, "iou": float(m["predicted_iou"]),
            }
            if len(ids) > 0.30 * n:
                whole_props.append(prop)
            else:
                proposals.append(prop)
        views.append({"az": az, "elev": el, "kept": len(kept), "added_px": added,
                      "lifted": sum(1 for p in proposals if p["tag"] == tag),
                      "whole": sum(1 for p in whole_props if p["tag"] == tag)})
        log(f"view a{int(round(az)):03d} e{int(round(el)):+03d}: {len(kept)} masks "
            f"(+{added} px), {sum(1 for p in proposals if p['tag'] == tag)} lifted, "
            f"{len(whole_props)} whole, {time.time() - t:.1f}s")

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

    # ---- phase 1: smallest-first over fused mask clusters
    labels = np.full(n, -1, np.int64)
    source = np.zeros(n, np.uint8)          # 1 mask, 2 silhouette, 3 nearest
    assigned = np.zeros(n, bool)
    parts = []                              # dense part index -> spec
    for c in clusters:
        take = np.setdiff1d(c["ids"], np.flatnonzero(assigned))
        if len(take) < MIN_PART_PTS:
            continue
        labels[take] = len(parts)
        source[take] = 1
        assigned[take] = True
        src = proposals[c["best"]]
        parts.append({"ids": take, "view": src["view"], "elev": src["elev"],
                      "cam": src["cam"],
                      "area": c["area"], "bbox": c["bbox"], "views": c["views"],
                      "mask_index": src["mask"], "kind": "mask"})
    log(f"phase 1: {len(parts)} mask parts, labeled {100.0 * assigned.sum() / n:.1f}%")

    # ---- phase 2: whole-object masks, remainder only, split into 3D patches
    whole_props.sort(key=lambda w: len(w["ids"]))
    pos_np = pos.detach().cpu().numpy()
    n_sil = 0
    for w in whole_props:
        take = np.setdiff1d(w["ids"], np.flatnonzero(assigned))
        for patch in components(take, pos_np, MIN_PART_PTS):
            patch = np.setdiff1d(patch, np.flatnonzero(assigned))
            if len(patch) < MIN_PART_PTS:
                continue
            labels[patch] = len(parts)
            source[patch] = 2
            assigned[patch] = True
            n_sil += 1
            parts.append({"ids": patch, "view": w["view"], "elev": w["elev"],
                          "cam": w["cam"],
                          "area": w["area"], "bbox": w["bbox"], "views": [w["view"]],
                          "mask_index": w["mask"], "kind": "silhouette"})
    log(f"phase 2: {n_sil} visible-surface patches, "
        f"{int((source == 2).sum()):,} gaussians, "
        f"{100.0 * assigned.sum() / n:.1f}% total")

    # ---- phase 3: anything never seen inherits its nearest labeled part
    rest = np.flatnonzero(labels < 0)
    if len(rest):
        from scipy.spatial import cKDTree
        lab = np.flatnonzero(labels >= 0)
        tree = cKDTree(pos[lab].detach().cpu().numpy())
        _, j = tree.query(pos[rest].detach().cpu().numpy(), k=1)
        labels[rest] = labels[lab[j]]
        source[rest] = 3
        assigned[rest] = True
    base = np.flatnonzero(labels < 0)
    labeled = int(assigned.sum())
    prov = {"mask": int((source == 1).sum()), "silhouette": int((source == 2).sum()),
            "nearest": int((source == 3).sum())}
    log(f"coverage: {100.0 * labeled / n:.2f}% = "
        f"mask {100.0 * prov['mask'] / n:.1f}% + "
        f"silhouette {100.0 * prov['silhouette'] / n:.1f}% + "
        f"nearest {100.0 * prov['nearest'] / n:.1f}%")

    # ---- boundary cleanup: 3D mode filter, then drop empty parts
    if SMOOTH:
        before = labels.copy()
        for _ in range(max(SMOOTH_ITERS, 1)):
            labels = smooth_labels(labels, pos_np, k=SMOOTH_K)
        moved = int((labels != before).sum())
        keep = [i for i in range(len(parts)) if int((labels == i).sum()) > 0]
        remap = np.full(len(parts), -1, np.int64)
        remap[keep] = np.arange(len(keep))
        labels = remap[labels]
        parts = [parts[i] for i in keep]
        log(f"smooth: {moved:,} labels changed, {len(parts)} parts kept")

    # ---- part PLYs + atlas
    cols = palette(max(len(parts), 1))
    font13 = font(13)
    thumbs, paths, part_rows = [], [], []
    for out_i, spec in enumerate(parts):
        ids = np.flatnonzero(labels == out_i)
        part = [a[ids] for a in (pos, scl, rot, op, sh)]
        path = os.path.join(OUT, f"part_{out_i:02d}.ply")
        with open(path, "wb") as fh:
            fh.write(_gaussian_ply_bytes(*[a.detach().cpu() for a in part]))
        paths.append(path)
        img = render(*part, spec["cam"])
        im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"))
        proj = C.project_points(part[0], spec["cam"], W, H, dev)
        uu = proj["u"].cpu().numpy()
        vv = proj["v"].cpu().numpy()
        x0, x1 = int(max(0, uu.min() - 18)), int(min(W, uu.max() + 18))
        y0, y1 = int(max(0, vv.min() - 18)), int(min(H, vv.max() + 18))
        im = im.crop((x0, y0, x1, y1)).resize((280, 280), Image.LANCZOS)
        cell = Image.new("RGB", (280, 310), (16, 17, 20))
        cell.paste(im, (0, 30))
        ImageDraw.Draw(cell).text(
            (6, 8), f"{out_i}: {len(ids):,}  v{','.join(str(v) for v in spec['views'])}"
                    f"  {spec['kind'][:4]}",
            fill=(230, 230, 230), font=font13)
        thumbs.append(cell)
        part_rows.append({"part": f"part_{out_i:02d}", "count": int(len(ids)),
                          "kind": spec["kind"],
                          "views": spec["views"], "source_view": spec["view"],
                          "source_elev": spec["elev"],
                          "mask_index": spec["mask_index"],
                          "mask_px": spec["area"], "path": path})
    if len(base):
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
        for out_i in range(len(parts)):
            ids = torch.tensor(np.flatnonzero(labels == out_i), device=dev)
            sh2[ids, 0, :] = (torch.tensor(cols[out_i], device=dev, dtype=torch.float32) - 0.5) / C0
        img = render(pos, scl, rot, op, sh2, cam)
        Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
            os.path.join(OUT, name))

    front = camera(0, 10, center, radius)
    color_map(camera(120, 10, center, radius), "color_120.png")
    color_map(camera(180, 10, center, radius), "color_180.png")
    color_map(camera(120, 55, center, radius), "color_top.png")

    sh2 = sh.clone()
    for out_i in range(len(parts)):
        ids = torch.tensor(np.flatnonzero(labels == out_i), device=dev)
        sh2[ids, 0, :] = (torch.tensor(cols[out_i], device=dev, dtype=torch.float32) - 0.5) / C0
    color_img = render(pos, scl, rot, op, sh2, front)
    Image.fromarray((color_img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
        os.path.join(OUT, "color_front.png"))

    idx = torch.tensor(np.flatnonzero(labels >= 0), device=dev)
    comp = [a[idx] for a in (pos, scl, rot, op, sh)]
    comp_img = render(*comp, front)
    full_img = render(pos, scl, rot, op, sh, front)
    a = full_img.clamp(0, 1).cpu().numpy()
    b = comp_img.clamp(0, 1).cpu().numpy()
    psnr = 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))
    Image.fromarray((comp_img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
        os.path.join(OUT, "composite_front.png"))

    # ---- contact sheet of the views
    cols_v = 5
    cell = 320
    rows_v = (len(VIEWS) + cols_v - 1) // cols_v
    sheet = Image.new("RGB", (cols_v * cell, rows_v * cell), (10, 11, 13))
    for i, (az, el) in enumerate(VIEWS):
        tag = f"a{int(round(az)):03d}_e{int(round(el)):+03d}"
        im = Image.open(os.path.join(OUT, f"view_{tag}.png")).resize(
            (cell, cell), Image.LANCZOS)
        sheet.paste(im, ((i % cols_v) * cell, (i // cols_v) * cell))
        ImageDraw.Draw(sheet).text(
            ((i % cols_v) * cell + 6, (i // cols_v) * cell + 6),
            f"a{int(round(az))} e{int(round(el)):+d}", fill=(255, 235, 160),
            font=font(14))
    sheet.save(os.path.join(OUT, "views.png"))

    payload = {
        "asset": CHEST, "gaussians": int(n), "parts": len(parts),
        "base": int(len(base)), "base_fraction": round(len(base) / n, 4),
        "labeled_fraction": round(labeled / n, 4),
        "provenance": {k: v for k, v in prov.items()},
        "provenance_fraction": {k: round(v / n, 4) for k, v in prov.items()},
        "proposals": p, "whole_proposals": len(whole_props),
        "clusters": len(clusters), "merges": merged,
        "psnr": round(psnr, 2), "views": views,
        "merge_iou": MERGE_IOU, "min_part_pts": MIN_PART_PTS, "grow_px": GROW_PX,
        "smooth": bool(SMOOTH),
        "part_rows": part_rows,
        "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    log(f"done: {len(parts)} parts, base {len(base):,}, PSNR {psnr:.2f} dB, "
        f"{time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
