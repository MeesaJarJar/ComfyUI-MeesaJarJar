"""Seed-and-fill part split (the chosen approach).

The multi-view fusion produces many fragments; the single front view produces
clean, whole pieces. This keeps the clean front partition as the part
identities, then fills the rest without inventing new parts:

  1. front masks -> visible parts (same as the v2 node),
  2. hidden gaussians -> the part whose silhouette pixel they project into,
  3. anything outside every mask -> nearest part.

The atlas renders only a part's front-visible gaussians, so a thumbnail looks
like the original clean piece even though the stored part is a full column.

Run (after proto_splat_parts_multiview.py has cached the masks):
  python tests/proto_splat_parts_seeded.py
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

COMFY = r"D:\ComfyUIPortable\ComfyUI"
TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, COMFY)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS), "nodes"))
sys.path.insert(0, TESTS)

import proto_splat_parts_multiview as M  # noqa: E402

OUT = os.path.join(COMFY, "output", "splat_parts", "seeded")
W = H = M.W
SEED_VIEW = "a000_e+10"
SEED_MASKS = 12
MIN_PART = 800
MIN_NEW = 5000
MATCH_FRAC = 0.5
MATCH_PART = 0.15
GROW_CAP = 2.5
SMOOTH = int(os.environ.get("SMOOTH", "0"))
SMOOTH_K = int(os.environ.get("SMOOTH_K", "8"))
MODE = os.environ.get("MODE", "mask")  # mask | solid | grow | shells | extend


def tag_of(az, el):
    return f"a{int(round(az)):03d}_e{int(round(el)):+03d}"


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    pos, scl, rot, op, sh = M.load(M.CHEST)
    n = pos.shape[0]
    pos_np = pos.detach().cpu().numpy()
    world = pos * torch.tensor([1.0, -1.0, -1.0], device=M.dev)
    mn, mx = world.min(0).values, world.max(0).values
    center = (mn + mx) * 0.5
    diag = float((mx - mn).norm())
    radius = 0.5 * diag / math.tan(math.radians(M.FOV) / 2) * M.DIST_SCALE
    cams = {tag_of(az, el): M.camera(az, el, center, radius) for az, el in M.VIEWS}
    masks = {}
    for az, el in M.VIEWS:
        tag = tag_of(az, el)
        p = os.path.join(M.OUT, "masks", f"masks_{tag}.npy")
        if not os.path.exists(p):
            raise SystemExit(f"missing masks {p}; run proto_splat_parts_multiview.py first")
        masks[tag] = np.load(p)
    log = M.log
    log(f"loaded {n:,} gaussians, {len(masks)} views")

    labels = np.full(n, -1, np.int64)
    source = np.zeros(n, np.uint8)      # 1 seed, 2 extended, 3 new, 4 nearest
    parts = []                          # label -> {"view": tag, "kind"}
    counts = []                         # current gaussians per part
    seed_counts = []                    # size at creation, caps later growth

    def add(ids, view, kind):
        ids = np.setdiff1d(ids, np.flatnonzero(labels >= 0))
        if len(ids) < MIN_PART:
            return None
        labels[ids] = len(parts)
        source[ids] = {"seed": 1, "extended": 2, "new": 3, "shell": 3,
                       "surface": 3}[kind]
        parts.append({"view": view, "kind": kind})
        counts.append(len(ids))
        seed_counts.append(len(ids))
        return len(parts) - 1

    def best_view(ids):
        p = pos[ids]
        best, score = SEED_VIEW, -1
        for tag, cam in cams.items():
            proj = M.C.project_points(p, cam, W, H, M.dev)
            s = int(proj["valid"].sum())
            if s > score:
                best, score = tag, s
        return best

    def shape_ok(ids, tag):
        """Reject edge-on slivers: the projected bbox must have a sane aspect."""
        proj = M.C.project_points(pos[ids], cams[tag], W, H, M.dev)
        ok = proj["valid"]
        if int(ok.sum()) < 32:
            return False
        u = proj["u"][ok].cpu().numpy()
        v = proj["v"][ok].cpu().numpy()
        w = float(u.max() - u.min())
        h = float(v.max() - v.min())
        return min(w, h) / max(max(w, h), 1.0) >= 0.25

    def lift_volume(cam, mask):
        """All gaussians whose projection lands in the mask, at any depth."""
        proj = M.C.project_points(pos, cam, W, H, M.dev)
        u = proj["u"].long().clamp(0, W - 1)
        v = proj["v"].long().clamp(0, H - 1)
        inside = proj["valid"] & torch.tensor(mask, device=M.dev)[v, u]
        return torch.nonzero(inside).flatten().cpu().numpy()

    # ---- 1. clean front partition (same masks/order as the v2 node)
    seed = masks[SEED_VIEW][:SEED_MASKS]
    seed = sorted(seed, key=lambda m: int((m > 0.5).sum()))   # smallest first
    owner_px = np.full((H, W), -1, np.int32)
    for m in seed:
        ids = M.lift(pos, cams[SEED_VIEW], m > 0.5, diag)
        pi = add(ids, SEED_VIEW, "seed")
        if pi is not None:
            owner_px[m > 0.5] = pi          # smaller masks overwrite larger
    log(f"seeds: {len(parts)} parts, {100.0 * (labels >= 0).mean():.1f}% labeled")

    if MODE in ("grow", "solid", "mask"):
        if MODE == "mask":
            # Hidden gaussians belong to the part whose silhouette they project into.
            rest = np.flatnonzero(labels < 0)
            proj = M.C.project_points(pos[rest], cams[SEED_VIEW], W, H, M.dev)
            u = proj["u"].long().clamp(0, W - 1).cpu().numpy()
            v = proj["v"].long().clamp(0, H - 1).cpu().numpy()
            own = owner_px[v, u]
            ok = proj["valid"].cpu().numpy() & (own >= 0)
            labels[rest[ok]] = own[ok]
            source[rest[ok]] = 2
            log(f"mask: {int(ok.sum()):,} hidden gaussians took their pixel's part")
        from scipy.spatial import cKDTree
        rest = np.flatnonzero(labels < 0)
        lab = np.flatnonzero(labels >= 0)
        tree = cKDTree(pos_np[lab])
        _, j = tree.query(pos_np[rest], k=1)
        labels[rest] = labels[lab[j]]
        source[rest] = 4
        log(f"{MODE}: {len(rest):,} gaussians took the nearest seed part")
        ext = new = 0
    elif MODE == "shells":
        # Keep the seeds pristine; label the rest by the view that sees it most.
        rest = np.flatnonzero(labels < 0)
        best = np.full(len(rest), -1, np.int64)
        best_score = np.full(len(rest), np.inf, np.float32)
        for vi, (az, el) in enumerate(M.VIEWS):
            tag = tag_of(az, el)
            cam = cams[tag]
            proj = M.C.project_points(pos[rest], cam, W, H, M.dev)
            bufs = M.C.centre_buffers(pos, cam, W, H, M.dev)
            u = proj["u"].long().clamp(0, W - 1)
            v = proj["v"].long().clamp(0, H - 1)
            score = (proj["z"] - bufs["depth"][v, u]).abs()
            score = torch.where(proj["valid"], score,
                                torch.full_like(score, float("inf"))).cpu().numpy()
            upd = score < best_score
            best[upd] = vi
            best_score[upd] = score[upd]
        n_surf = 0
        for vi, (az, el) in enumerate(M.VIEWS):
            ids = rest[best == vi]
            if len(ids) >= MIN_NEW and add(ids, tag_of(az, el), "surface") is not None:
                n_surf += 1
        left = np.flatnonzero(labels < 0)
        if len(left):
            from scipy.spatial import cKDTree
            lab = np.flatnonzero(labels >= 0)
            tree = cKDTree(pos_np[lab])
            _, j = tree.query(pos_np[left], k=1)
            labels[left] = labels[lab[j]]
            source[left] = 4
        log(f"shells: {n_surf} per-view surfaces, {len(left):,} specks inherited")
        ext = new = 0
    else:
        ext = new = 0
    for az, el in M.VIEWS:
        if MODE in ("grow", "solid", "shells"):
            break
        tag = tag_of(az, el)
        view_masks = masks[tag]
        if tag == SEED_VIEW:
            view_masks = view_masks[SEED_MASKS:]           # keep the 12 seeds separate
        for m in view_masks:
            ids = M.lift(pos, cams[tag], m > 0.5, diag)
            if len(ids) < 32 or len(ids) > 0.30 * n:
                continue
            lab = labels[ids]
            known = lab[lab >= 0]
            if len(known):
                counts_here = np.bincount(known, minlength=len(parts))
                best = int(counts_here.argmax())
                frac = counts_here[best] / len(ids)
                part_hit = counts_here[best] / max(counts[best], 1)
            else:
                best, frac, part_hit = -1, 0.0, 0.0
            take = ids[labels[ids] < 0]
            if (best >= 0 and frac >= MATCH_FRAC and part_hit >= MATCH_PART
                    and counts[best] + len(take) <= GROW_CAP * seed_counts[best]
                    and len(take) >= MIN_PART):
                labels[take] = best
                source[take] = 2
                counts[best] += len(take)
                ext += 1
            else:
                rest = ids[labels[ids] < 0]
                for patch in M.components(rest, pos_np, MIN_NEW)[-2:]:
                    if shape_ok(patch, tag) and add(patch, tag, "new") is not None:
                        new += 1
        log(f"{tag}: {len(parts)} parts, {100.0 * (labels >= 0).mean():.1f}% labeled")
    log(f"extended {ext} masks, added {new} pieces")

    # ---- 3. all remaining unseen surface becomes one honest "shell" part
    rest = np.flatnonzero(labels < 0)
    if len(rest):
        add(rest, best_view(rest), "shell")
        log(f"shell: {len(rest):,} gaussians")

    # ---- 4. gentle boundary cleanup
    if SMOOTH:
        before = labels.copy()
        for _ in range(1):
            labels = M.smooth_labels(labels, pos_np, k=SMOOTH_K)
        keep = [i for i in range(len(parts)) if int((labels == i).sum()) > 0]
        remap = np.full(len(parts), -1, np.int64)
        remap[keep] = np.arange(len(keep))
        labels = remap[labels]
        parts = [parts[i] for i in keep]
        log(f"smooth: {int((labels != before).sum()):,} changed, {len(parts)} parts kept")

    # ---- 5. atlas, color maps, PLYs, report
    cols = M.palette(max(len(parts), 1))
    font13 = M.font(13)
    thumbs, rows = [], []
    for i, spec in enumerate(parts):
        ids = np.flatnonzero(labels == i)
        part = [a[ids] for a in (pos, scl, rot, op, sh)]
        path = os.path.join(OUT, f"part_{i:02d}.ply")
        with open(path, "wb") as fh:
            fh.write(M._gaussian_ply_bytes(*[a.detach().cpu() for a in part]))
        cam = cams[spec["view"]]
        # thumbnail: only the part's front surface (hidden volume stays in the PLY)
        proj_all = M.C.project_points(pos[ids], cam, W, H, M.dev)
        bufs = M.C.centre_buffers(pos, cam, W, H, M.dev)
        uu = proj_all["u"].long().clamp(0, W - 1)
        vv = proj_all["v"].long().clamp(0, H - 1)
        front = (proj_all["z"] <= bufs["depth"][vv, uu] + 0.0025 * diag).cpu().numpy()
        vis = ids[front]
        if len(vis) < 32:
            vis = ids
        part = [a[ids] for a in (pos, scl, rot, op, sh)]
        vis_part = [a[vis] for a in (pos, scl, rot, op, sh)]
        img = M.render(*vis_part, cam)
        im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"))
        proj = M.C.project_points(pos[vis], cam, W, H, M.dev)
        uu, vv = proj["u"].cpu().numpy(), proj["v"].cpu().numpy()
        x0, x1 = int(max(0, uu.min() - 18)), int(min(W, uu.max() + 18))
        y0, y1 = int(max(0, vv.min() - 18)), int(min(H, vv.max() + 18))
        im = im.crop((x0, y0, x1, y1)).resize((280, 280), Image.LANCZOS)
        cell = Image.new("RGB", (280, 310), (16, 17, 20))
        cell.paste(im, (0, 30))
        ImageDraw.Draw(cell).text(
            (6, 8), f"{i}: {len(ids):,}  {spec['view'][:4]}  {spec['kind'][:4]}",
            fill=(230, 230, 230), font=font13)
        thumbs.append(cell)
        rows.append({"part": f"part_{i:02d}", "count": int(len(ids)),
                     "kind": spec["kind"], "view": spec["view"], "path": path})
    cols_n = 4
    atlas = Image.new("RGB", (cols_n * 280, ((len(thumbs) + 3) // 4) * 310), (10, 11, 13))
    for i, t in enumerate(thumbs):
        atlas.paste(t, ((i % 4) * 280, (i // 4) * 310))
    atlas.save(os.path.join(OUT, "atlas.png"))

    def color_map(cam, name):
        sh2 = sh.clone()
        for i in range(len(parts)):
            ids = torch.tensor(np.flatnonzero(labels == i), device=M.dev)
            sh2[ids, 0, :] = (torch.tensor(cols[i], device=M.dev,
                                          dtype=torch.float32) - 0.5) / M.C0
        img = M.render(pos, scl, rot, op, sh2, cam)
        Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
            os.path.join(OUT, name))

    front = cams[SEED_VIEW]
    color_map(front, "color_front.png")
    color_map(cams["a180_e+10"], "color_back.png")
    color_map(cams["a120_e+55"], "color_top.png")
    comp = [a[torch.tensor(np.flatnonzero(labels >= 0), device=M.dev)]
            for a in (pos, scl, rot, op, sh)]
    comp_img = M.render(*comp, front)
    full = M.render(pos, scl, rot, op, sh, front)
    a, b = full.clamp(0, 1).cpu().numpy(), comp_img.clamp(0, 1).cpu().numpy()
    psnr = 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))
    Image.fromarray((comp_img.clamp(0, 1).cpu().numpy() * 255).astype("uint8")).save(
        os.path.join(OUT, "composite.png"))

    prov = {k: int((source == v).sum()) for k, v in
            (("visible", 1), ("hidden_mask", 2), ("surface", 3), ("nearest", 4))}
    payload = {"asset": M.CHEST, "gaussians": int(n), "parts": len(parts),
               "labeled_fraction": round(float((labels >= 0).mean()), 4), "base": 0,
               "provenance": prov,
               "provenance_fraction": {k: round(v / n, 4) for k, v in prov.items()},
               "seed_masks": SEED_MASKS, "match_frac": MATCH_FRAC,
               "min_new": MIN_NEW, "smooth": bool(SMOOTH),
               "psnr": round(psnr, 2), "parts_json": rows,
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(payload, fh, indent=2)
    log(f"done: {len(parts)} parts, visible {100.0 * prov['visible'] / n:.1f}% + "
        f"hidden-mask {100.0 * prov['hidden_mask'] / n:.1f}% + "
        f"surface {100.0 * prov['surface'] / n:.1f}% + "
        f"nearest {100.0 * prov['nearest'] / n:.1f}%, {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
