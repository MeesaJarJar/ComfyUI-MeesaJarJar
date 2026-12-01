"""JarJar multi-part splat decomposition.

Two nodes:
  JarJar: SAM Auto Masks    image -> MASK batch + boxes JSON + preview
  JarJar: Splat Part Split  SPLAT + camera + masks -> atlas/color/composite
                            + one PLY per part + parts JSON

The SAM node needs `segment_anything` and a ViT checkpoint in
`ComfyUI/models/sams/`. The split node uses the renderer's own projection and
a front-depth test (the same idea as MeesaMultisMaker's SplatSelect.FromMask),
then partitions by smallest mask first so nested masks resolve correctly.
`completion` then labels the rest: hidden gaussians take the part whose mask
they project into (a silhouette column), and anything outside every mask takes
the nearest part. The base layer disappears unless completion is off.
"""

import json
import logging
import math
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import comfy.model_management
import folder_paths
from comfy_api.latest import IO
from comfy_extras.nodes_gaussian_splat import (
    _gaussian_ply_bytes, _lookat_camera_info, _render_gaussian,
)

try:  # repo test / direct import
    from splat_region_core import (
        centre_buffers, hex_to_rgb, merge_splats, project_points,
        splat_arrays, subset_splat,
    )
except ImportError:
    from .splat_region_core import (
        centre_buffers, hex_to_rgb, merge_splats, project_points,
        splat_arrays, subset_splat,
    )

log = logging.getLogger("jarjar")
_CAT = "JarJar/3D"
_C0 = 0.28209479177387814
_SAM_CACHE = {}


# --------------------------------------------------------------------------- helpers
def _sam_dir():
    return os.path.join(folder_paths.models_dir, "sams")


def _list_sam_models():
    d = _sam_dir()
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".pth", ".pt")))


def _load_sam(model_name):
    try:
        from segment_anything import sam_model_registry
    except Exception as e:
        raise RuntimeError(
            "SAM Auto Masks needs the 'segment_anything' package. Install "
            "comfyui_segment_anything or `pip install segment_anything`."
        ) from e
    path = model_name if os.path.isabs(model_name) else os.path.join(_sam_dir(), model_name)
    if not os.path.isfile(path):
        raise ValueError(f"SAM checkpoint not found: {path}")
    if path in _SAM_CACHE:
        return _SAM_CACHE[path]
    low = os.path.basename(path).lower()
    arch = "vit_h" if "vit_h" in low else ("vit_l" if "vit_l" in low else "vit_b")
    sam = sam_model_registry[arch](checkpoint=path)
    _SAM_CACHE[path] = sam
    return sam


def _image_np(image):
    a = image[0] if image.ndim == 4 else image
    a = a.detach().float().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)
    return (np.clip(a, 0, 1) * 255).astype(np.uint8)


def _mask_iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / max(float(union), 1.0)


def _palette(n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("tab20")
    return np.stack([np.array(cmap(i % 20)[:3]) for i in range(n)], 0)


def _font(size=13):
    try:
        return ImageFont.truetype("segoeui.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _render_rgb(splat, sh, camera_info, w, h, bg):
    if sh.dim() == 3:
        sh = sh[None]
    return _render_gaussian(
        splat.positions[0], (sh[0, :, 0, :] * _C0 + 0.5).clamp(0, 1),
        splat.opacities[0], splat.scales[0], splat.rotations[0],
        int(w), int(h), 1.0, bg, camera_info, sharpen=2.0)[0]


# --------------------------------------------------------------------------- SAM masks
class JarJarSamAutoMasks(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSamAutoMasks",
            display_name="JarJar: SAM Auto Masks",
            category=_CAT,
            description=(
                "Propose object parts with SAM's automatic mask generator. "
                "Returns a MASK batch (one part per mask), boxes JSON and a "
                "color-coded preview. Put a ViT checkpoint in models/sams."),
            inputs=[
                IO.Image.Input("image", tooltip="Reference view of the object."),
                IO.Combo.Input("model_name", options=_list_sam_models() or ["sam_vit_b_01ec64.pth"],
                               tooltip="SAM checkpoint in ComfyUI/models/sams."),
                IO.Int.Input("points_per_side", default=32, min=8, max=64, step=4, advanced=True),
                IO.Float.Input("pred_iou_thresh", default=0.86, min=0.5, max=0.99, step=0.01, advanced=True),
                IO.Float.Input("stability_thresh", default=0.90, min=0.5, max=0.99, step=0.01, advanced=True),
                IO.Int.Input("min_area_px", default=500, min=50, max=20000, step=50, advanced=True),
                IO.Int.Input("max_masks", default=12, min=1, max=32, step=1),
                IO.Float.Input("nms_iou", default=0.55, min=0.1, max=0.95, step=0.05, advanced=True),
            ],
            outputs=[
                IO.Mask.Output(display_name="masks"),
                IO.Int.Output(display_name="count"),
                IO.String.Output(display_name="boxes_json"),
                IO.Image.Output(display_name="preview"),
            ],
        )

    @classmethod
    def execute(cls, image, model_name="sam_vit_b_01ec64.pth", points_per_side=32,
                pred_iou_thresh=0.86, stability_thresh=0.90, min_area_px=500,
                max_masks=12, nms_iou=0.55) -> IO.NodeOutput:
        try:
            from segment_anything import SamAutomaticMaskGenerator
        except Exception as e:
            raise RuntimeError(
                "SAM Auto Masks needs 'segment_anything'. Install "
                "comfyui_segment_anything or pip install segment_anything."
            ) from e
        sam = _load_sam(model_name).to(comfy.model_management.get_torch_device())
        img = _image_np(image)
        h, w = img.shape[:2]
        gen = SamAutomaticMaskGenerator(
            sam, points_per_side=int(points_per_side),
            pred_iou_thresh=float(pred_iou_thresh),
            stability_score_thresh=float(stability_thresh),
            crop_n_layers=0, min_mask_region_area=int(min_area_px))
        try:
            found = gen.generate(img)
        finally:
            sam.to("cpu")
        found = [m for m in found
                 if int(m["area"]) >= int(min_area_px)
                 and int(m["area"]) < 0.6 * w * h]
        found.sort(key=lambda m: m["area"], reverse=True)
        kept = []
        for m in found:
            if any(_mask_iou(m["segmentation"], k["segmentation"]) > float(nms_iou)
                   for k in kept):
                continue
            kept.append(m)
            if len(kept) >= int(max_masks):
                break
        if not kept:
            raise ValueError("SAM found no masks above min_area_px. Lower it or raise points_per_side.")
        masks = np.stack([m["segmentation"] for m in kept], 0).astype(np.float32)
        boxes = [{"index": i, "area": int(m["area"]),
                  "bbox": [int(v) for v in m["bbox"]],
                  "iou": round(float(m["predicted_iou"]), 4)}
                 for i, m in enumerate(kept)]
        cols = _palette(len(kept))
        prev = img.astype(np.float32)
        for i, m in enumerate(kept):
            sel = m["segmentation"]
            prev[sel] = 0.45 * prev[sel] + 0.55 * (cols[i] * 255.0)
        log.info("SAM Auto Masks: %d masks from %d candidates", len(kept), len(found))
        return IO.NodeOutput(
            torch.from_numpy(masks), len(kept), json.dumps(boxes, indent=2),
            torch.from_numpy(prev[None].astype(np.float32) / 255.0))


# --------------------------------------------------------------------------- part split
class JarJarSplatPartSplit(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatPartSplit",
            display_name="JarJar: Splat Part Split",
            category=_CAT,
            description=(
                "Lift SAM masks into 3D: keep every gaussian under each mask "
                "that sits on the front depth surface, partition by smallest "
                "mask, render an atlas/color map/composite, and write one PLY "
                "per part. `completion` labels the rest of the splat: hidden "
                "gaussians join the part whose mask they project into, then "
                "the nearest part, so there is no gray base layer."),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Load3DCamera.Input("camera_info"),
                IO.Mask.Input("masks", tooltip="MASK batch from SAM Auto Masks."),
                IO.Int.Input("width", default=768, min=256, max=2048, step=8),
                IO.Int.Input("height", default=768, min=256, max=2048, step=8),
                IO.Float.Input("depth_tol", default=0.0025, min=0.0005, max=0.05, step=0.0005,
                               tooltip="Front-surface tolerance as a fraction of the bbox diagonal."),
                IO.Int.Input("min_mask_px", default=200, min=16, max=20000, step=16, advanced=True),
                IO.Int.Input("min_part_pts", default=800, min=0, max=100000, step=100,
                             tooltip="Parts with fewer lifted gaussians are folded back into the base layer."),
                IO.Combo.Input("completion", options=["mask+nearest", "nearest", "off"],
                               default="mask+nearest",
                               tooltip="How to label the rest of the splat. mask+nearest: "
                                       "hidden gaussians join the part whose mask they project "
                                       "into, then the nearest part. nearest: nearest part only. "
                                       "off: keep the unlabeled base layer."),
                IO.Color.Input("background", default="#202020"),
            ],
            outputs=[
                IO.Image.Output(display_name="atlas"),
                IO.Image.Output(display_name="color_map"),
                IO.Image.Output(display_name="composite"),
                IO.String.Output(display_name="parts_json"),
                IO.Int.Output(display_name="count"),
            ],
        )

    @classmethod
    def execute(cls, splat, camera_info, masks, width=768, height=768,
                depth_tol=0.0025, min_mask_px=200, min_part_pts=800,
                completion="mask+nearest",
                background="#202020") -> IO.NodeOutput:
        if int(splat.positions.shape[0]) != 1:
            raise ValueError("JarJarSplatPartSplit supports batch size 1.")
        w, h = int(width), int(height)
        dev = comfy.model_management.get_torch_device()
        pos, scl, rot, op, sh, _c, n = splat_arrays(splat)
        if n == 0:
            raise ValueError("JarJarSplatPartSplit got an empty splat.")
        box = pos.max(0).values - pos.min(0).values
        diag = float(box.norm())
        tol = float(depth_tol) * max(diag, 1e-6)
        proj = project_points(pos, camera_info, w, h, dev)
        bufs = centre_buffers(pos, camera_info, w, h, dev)
        u = proj["u"].long().clamp(0, w - 1)
        v = proj["v"].long().clamp(0, h - 1)
        z = proj["z"]
        valid = proj["valid"]
        depth = bufs["depth"]
        m_np = masks.detach().float().cpu().numpy() if torch.is_tensor(masks) else np.asarray(masks)
        if m_np.ndim == 2:
            m_np = m_np[None]
        parts = []
        for i in range(m_np.shape[0]):
            m = m_np[i] > 0.5
            if int(m.sum()) < int(min_mask_px):
                continue
            inside = valid & torch.tensor(m, device=dev)[v, u]
            front = z <= depth[v, u] + tol
            ids = torch.nonzero(inside & front).flatten().cpu().numpy()
            if len(ids) < 32:
                continue
            parts.append({"index": i, "mask_px": int(m.sum()), "ids": ids})
        if not parts:
            raise ValueError("No part masks lifted to gaussians. Check the camera/width/height.")
        labels = np.full(n, -1, np.int64)
        assigned = np.zeros(n, bool)
        for k in sorted(range(len(parts)), key=lambda j: parts[j]["mask_px"]):
            take = np.setdiff1d(parts[k]["ids"], np.flatnonzero(assigned))
            labels[take] = k
            assigned[take] = True
        order = [k for k in range(len(parts)) if (labels == k).sum() >= max(int(min_part_pts), 32)]
        if not order:
            raise ValueError("Every part fell below min_part_pts. Lower it or raise max_masks.")
        keep = np.zeros(n, bool)
        for k in order:
            keep |= labels == k
        labels[~keep] = -1
        base = np.flatnonzero(labels == -1)
        source = np.zeros(n, np.uint8)
        source[labels >= 0] = 1
        prov = None

        # ---- completion: label the rest of the splat instead of a base layer
        if completion != "off" and len(base):
            if completion == "mask+nearest":
                owner = np.full((h, w), -1, np.int32)
                for k in reversed(order):          # largest first, smaller overwrite
                    owner[m_np[parts[k]["index"]] > 0.5] = k
                own = owner[v.cpu().numpy(), u.cpu().numpy()]
                ok_all = valid.cpu().numpy() & (own >= 0)
                hit = base[ok_all[base]]
                labels[hit] = own[hit]
                source[hit] = 2

            rest = np.flatnonzero(labels < 0)
            if len(rest):
                from scipy.spatial import cKDTree
                lab = np.flatnonzero(labels >= 0)
                tree = cKDTree(pos.detach().cpu().numpy()[lab])
                _, j = tree.query(pos.detach().cpu().numpy()[rest], k=1)
                labels[rest] = labels[lab[j]]
                source[rest] = 3
            base = np.flatnonzero(labels < 0)
            prov = {"visible": int((source == 1).sum()),
                    "hidden": int((source == 2).sum()),
                    "nearest": int((source == 3).sum())}

        cols = _palette(len(order))
        bg = hex_to_rgb(background)
        # output folder + per-part PLYs
        out_dir = os.path.join(folder_paths.get_output_directory(), "3d",
                               "splat_parts_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        font = _font(13)
        front_np = (z <= depth[v, u] + tol).cpu().numpy()
        thumbs = []
        paths = []
        for ci, k in enumerate(order):
            ids = np.flatnonzero(labels == k)
            mask_px = m_np[parts[k]["index"]] > 0.5
            inside_np = mask_px[v.cpu().numpy(), u.cpu().numpy()]
            vis = ids[front_np[ids] & inside_np[ids]]   # only the mask's visible face
            if len(vis) < 32:
                vis = ids[front_np[ids]]
            if len(vis) < 32:
                vis = ids
            part = subset_splat(splat, ids)
            view_part = subset_splat(splat, vis)
            img = _render_rgb(view_part, view_part.sh, camera_info, w, h, bg)
            im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"))
            uu, vv = u.cpu().numpy()[vis], v.cpu().numpy()[vis]
            x0, x1 = int(max(0, uu.min() - 18)), int(min(w, uu.max() + 18))
            y0, y1 = int(max(0, vv.min() - 18)), int(min(h, vv.max() + 18))
            im = im.crop((x0, y0, x1, y1)).resize((280, 280), Image.LANCZOS)
            cell = Image.new("RGB", (280, 310), (16, 17, 20))
            cell.paste(im, (0, 30))
            ImageDraw.Draw(cell).text(
                (6, 8), f"{ci}: part_{ci:02d}  ({len(ids):,})", fill=(230, 230, 230), font=font)
            thumbs.append(cell)
            # faithful per-part PLY (all gaussian attributes)
            data = _gaussian_ply_bytes(
                pos[ids].detach().cpu(), scl[ids].detach().cpu(),
                rot[ids].detach().cpu(), op[ids].detach().cpu(),
                sh[ids].detach().cpu())
            path = os.path.join(out_dir, f"part_{ci:02d}.ply")
            with open(path, "wb") as fh:
                fh.write(data)
            paths.append({"part": f"part_{ci:02d}", "mask_index": parts[k]["index"],
                          "count": int(len(ids)), "visible": int(len(vis)),
                          "path": path,
                          "bbox_px": [int(x0), int(y0), int(x1), int(y1)]})
        cols_n = 4
        rows = (len(thumbs) + cols_n - 1) // cols_n
        atlas = Image.new("RGB", (cols_n * 280, rows * 310), (10, 11, 13))
        for i, t in enumerate(thumbs):
            atlas.paste(t, ((i % cols_n) * 280, (i // cols_n) * 310))
        # color-coded full object + composite
        sh2 = splat.sh.clone()
        if sh2.dim() == 3:
            sh2 = sh2[None]
        for ci, k in enumerate(order):
            ids = torch.tensor(np.flatnonzero(labels == k), device=dev)
            sh2[0, ids, 0, :] = (torch.tensor(cols[ci], device=dev, dtype=torch.float32) - 0.5) / _C0
        if len(base):
            sh2[0, torch.tensor(base, device=dev), 0, :] = (
                torch.tensor([0.32, 0.32, 0.34], device=dev) - 0.5) / _C0
        color_img = _render_rgb(splat, sh2, camera_info, w, h, bg)
        subs = [subset_splat(splat, np.flatnonzero(labels == k)) for k in order]
        if len(base):
            subs.append(subset_splat(splat, base))
        comp = merge_splats(*subs)
        comp_img = _render_rgb(comp, comp.sh, camera_info, w, h, bg)
        full_img = _render_rgb(splat, splat.sh, camera_info, w, h, bg)
        a = full_img.clamp(0, 1).cpu().numpy()
        b = comp_img.clamp(0, 1).cpu().numpy()
        psnr = 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))
        payload = {"parts": paths, "base": int(len(base)), "psnr": psnr,
                   "part_count": len(order), "out_dir": out_dir,
                   "completion": completion}
        if prov:
            payload["provenance"] = prov
        log.info("Splat Part Split: %d parts, base %d, PSNR %.2f dB (completion=%s)",
                 len(order), len(base), psnr, completion)
        to_img = lambda t: t.clamp(0, 1).cpu()[None]
        return IO.NodeOutput(
            to_img(color_img.new_tensor(np.asarray(atlas, np.float32) / 255.0)),
            to_img(color_img),
            to_img(comp_img),
            json.dumps(payload, indent=2),
            len(order),
        )


# --------------------------------------------------------------------------- multi-view split
class _UnionFind:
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


def _split_components(ids, pos_np, min_pts, k=8, mult=3.0):
    """Split a gaussian set into 3D-connected patches (kNN graph)."""
    if len(ids) < min_pts:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pts = pos_np[ids]
    kk = min(k, len(pts))
    tree = cKDTree(pts)
    d, j = tree.query(pts, k=kk)
    if kk > 1:
        thr = mult * float(np.median(d[:, 1]))
        rows = np.repeat(np.arange(len(ids)), kk - 1)
        cols = j[:, 1:].ravel()
        ok = d[:, 1:].ravel() <= thr
        g = coo_matrix((np.ones(int(ok.sum()), np.int8), (rows[ok], cols[ok])),
                       shape=(len(ids), len(ids)))
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.zeros(len(ids), np.int64)
    out = [ids[lab == c] for c in np.unique(lab)]
    out = [o for o in out if len(o) >= min_pts]
    out.sort(key=len)
    return out


class JarJarSplatPartSplitMultiView(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarSplatPartSplitMultiView",
            display_name="JarJar: Splat Part Split (Multi-View)",
            category=_CAT,
            description=(
                "Render several orbit views, propose parts with SAM in each, lift "
                "the masks to 3D, fuse overlaps, split clusters into connected "
                "pieces, and layer them smallest-first. Covers the sides and back "
                "that a single view cannot see."),
            inputs=[
                IO.Splat.Input("splat"),
                IO.Combo.Input("model_name", options=_list_sam_models() or ["sam_vit_b_01ec64.pth"],
                               tooltip="SAM checkpoint in ComfyUI/models/sams."),
                IO.Int.Input("views", default=8, min=2, max=12, step=1,
                             tooltip="Number of orbit views around the object."),
                IO.Boolean.Input("dome", default=False,
                                 tooltip="Add two top (+55) and two underside (-35) views."),
                IO.Int.Input("width", default=768, min=256, max=2048, step=8),
                IO.Int.Input("height", default=768, min=256, max=2048, step=8),
                IO.Float.Input("fov", default=45.0, min=10.0, max=120.0, step=1.0),
                IO.Float.Input("elevation", default=12.0, min=-60.0, max=80.0, step=1.0),
                IO.Float.Input("distance_scale", default=1.15, min=0.5, max=3.0, step=0.05),
                IO.Int.Input("points_per_side", default=24, min=8, max=64, step=4, advanced=True),
                IO.Float.Input("pred_iou_thresh", default=0.88, min=0.5, max=0.99, step=0.01, advanced=True),
                IO.Float.Input("stability_thresh", default=0.92, min=0.5, max=0.99, step=0.01, advanced=True),
                IO.Int.Input("min_area_px", default=800, min=50, max=40000, step=50, advanced=True),
                IO.Int.Input("max_masks_per_view", default=12, min=1, max=24, step=1),
                IO.Float.Input("nms_iou", default=0.55, min=0.1, max=0.95, step=0.05, advanced=True),
                IO.Float.Input("depth_tol", default=0.0025, min=0.0005, max=0.05, step=0.0005,
                               tooltip="Front-surface tolerance as a fraction of the bbox diagonal."),
                IO.Float.Input("merge_iou", default=0.15, min=0.0, max=0.9, step=0.05,
                               tooltip="Fuse proposals whose 3D IoU reaches this."),
                IO.Float.Input("contain_ratio", default=0.7, min=0.0, max=1.0, step=0.05,
                               tooltip="Also fuse when one proposal contains this much of another. 0 disables containment merging (keeps nested parts separate)."),
                IO.Int.Input("min_part_pts", default=800, min=0, max=100000, step=100),
                IO.Boolean.Input("complete", default=True,
                                 tooltip="Give every remaining gaussian to its nearest part."),
                IO.Color.Input("background", default="#202020"),
                # new optional inputs stay at the END so older workflows keep their widget order
                IO.Int.Input("max_parts", default=0, min=0, max=256, step=1,
                             optional=True,
                             tooltip="Keep at most this many parts (largest first); "
                                     "0 = unlimited. Dropped pieces fold into the nearest kept part."),
                IO.Float.Input("color_tol", default=0.25, min=0.0, max=1.0, step=0.05,
                               optional=True,
                               tooltip="Do not fuse proposals whose mean colour differs by more than this RGB distance. 0 disables the colour gate."),
                IO.Boolean.Input("material_split", default=False, optional=True,
                                 tooltip="Split each part into colour-coherent 3D-connected pieces "
                                         "(wood / iron / brass) after fusion."),
                IO.Int.Input("material_k", default=3, min=2, max=5, step=1, optional=True,
                             tooltip="Colour clusters per part when material_split is on."),
                IO.Float.Input("azimuth_offset", default=0.0, min=-180.0, max=180.0,
                               step=1.0, optional=True,
                               tooltip="Rotate the whole ring of views around the object."),
                IO.Float.Input("roll", default=0.0, min=-180.0, max=180.0,
                               step=1.0, optional=True,
                               tooltip="Camera roll (degrees) for every view."),
            ],
            outputs=[
                IO.Image.Output(display_name="atlas"),
                IO.Image.Output(display_name="color_map"),
                IO.Image.Output(display_name="composite"),
                IO.Image.Output(display_name="views"),
                IO.String.Output(display_name="parts_json"),
                IO.Int.Output(display_name="count"),
            ],
        )

    @staticmethod
    def _cam(az, el, center, radius, fov, dev, roll=0.0):
        y, e = math.radians(az), math.radians(el)
        off = torch.tensor([math.sin(y) * math.cos(e), math.sin(e),
                            math.cos(y) * math.cos(e)], device=dev) * radius
        return _lookat_camera_info(center + off, center, fov, dev, roll=float(roll))

    @classmethod
    def execute(cls, splat, model_name="sam_vit_b_01ec64.pth", views=8, dome=False,
                width=768, height=768, fov=45.0, elevation=12.0, distance_scale=1.15,
                points_per_side=24, pred_iou_thresh=0.88, stability_thresh=0.92,
                min_area_px=800, max_masks_per_view=12, nms_iou=0.55,
                depth_tol=0.0025, merge_iou=0.15, contain_ratio=0.7,
                color_tol=0.25,
                min_part_pts=800, max_parts=0, complete=True,
                material_split=False, material_k=3,
                azimuth_offset=0.0, roll=0.0,
                background="#202020") -> IO.NodeOutput:
        if int(splat.positions.shape[0]) != 1:
            raise ValueError("JarJarSplatPartSplitMultiView supports batch size 1.")
        try:
            from segment_anything import SamAutomaticMaskGenerator
        except Exception as e:
            raise RuntimeError(
                "Multi-view split needs 'segment_anything'. Install "
                "comfyui_segment_anything or pip install segment_anything.") from e
        w, h = int(width), int(height)
        dev = comfy.model_management.get_torch_device()
        pos, scl, rot, op, sh, _c, n = splat_arrays(splat)
        if n == 0:
            raise ValueError("JarJarSplatPartSplitMultiView got an empty splat.")
        box = pos.max(0).values - pos.min(0).values
        diag = float(box.norm())
        tol = float(depth_tol) * max(diag, 1e-6)
        world = pos * torch.tensor([1.0, -1.0, -1.0], device=dev)
        mn, mx = world.min(0).values, world.max(0).values
        center = (mn + mx) * 0.5
        diag_w = float((mx - mn).norm())
        radius = 0.5 * diag_w / math.tan(math.radians(fov) / 2) * float(distance_scale)
        cam_list = [((360.0 * i / int(views) + float(azimuth_offset)) % 360.0,
                     float(elevation)) for i in range(int(views))]
        if dome:
            cam_list += [(45.0, 55.0), (225.0, 55.0), (90.0, -35.0), (270.0, -35.0)]
        cams = [(az, el, cls._cam(az, el, center, radius, fov, dev, roll=roll))
                for az, el in cam_list]

        bg = hex_to_rgb(background)
        pos_np = pos.detach().cpu().numpy()
        sam = _load_sam(model_name).to(dev)
        gen = SamAutomaticMaskGenerator(
            sam, points_per_side=int(points_per_side),
            pred_iou_thresh=float(pred_iou_thresh),
            stability_score_thresh=float(stability_thresh),
            crop_n_layers=0, min_mask_region_area=int(min_area_px))
        views_info, proposals, view_imgs = [], [], []
        try:
            for vi, (az, el, cam) in enumerate(cams):
                img = _render_rgb(splat, splat.sh, cam, w, h, bg)
                u8 = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                view_imgs.append(Image.fromarray(u8))
                found = gen.generate(u8)
                found = [m for m in found
                         if int(m["area"]) >= int(min_area_px)
                         and int(m["area"]) < 0.6 * w * h]
                found.sort(key=lambda m: m["area"], reverse=True)
                kept = []
                for m in found:
                    if any(_mask_iou(m["segmentation"], k["segmentation"]) > float(nms_iou)
                           for k in kept):
                        continue
                    kept.append(m)
                    if len(kept) >= int(max_masks_per_view):
                        break
                proj = project_points(pos, cam, w, h, dev)
                bufs = centre_buffers(pos, cam, w, h, dev)
                uu = proj["u"].long().clamp(0, w - 1)
                vv = proj["v"].long().clamp(0, h - 1)
                front = proj["z"] <= bufs["depth"][vv, uu] + tol
                inside_all = proj["valid"] & front
                lifted = 0
                for mi, m in enumerate(kept):
                    inside = inside_all & torch.tensor(m["segmentation"], device=dev)[vv, uu]
                    ids = torch.nonzero(inside).flatten().cpu().numpy()
                    if len(ids) < 32 or len(ids) > 0.30 * n:
                        continue
                    proposals.append({"view": vi, "az": az, "el": el, "cam": cam,
                                      "mask": mi, "ids": ids,
                                      "area": int(m["area"]),
                                      "color": (sh[ids, 0, :] * _C0 + 0.5)
                                      .clamp(0, 1).mean(0).cpu().numpy()})
                    lifted += 1
                views_info.append({"index": vi, "az": az, "elev": el,
                                   "masks": len(kept), "lifted": lifted})
        finally:
            sam.to("cpu")

        if not proposals:
            raise ValueError("No part masks across the views. Lower min_area_px or raise points_per_side.")

        # ---- fuse proposals across views (3D IoU or containment)
        p_count = len(proposals)
        M = np.zeros((p_count, n), np.uint8)
        for i, p in enumerate(proposals):
            M[i, p["ids"]] = 1
        sizes = M.sum(1).astype(np.float64)
        inter = M.astype(np.float32) @ M.T.astype(np.float32)
        union = sizes[:, None] + sizes[None, :] - inter
        iou = inter / np.maximum(union, 1.0)
        contain = inter / np.maximum(np.minimum(sizes[:, None], sizes[None, :]), 1.0)
        uf = _UnionFind(p_count)
        chunk = sizes.astype(np.int64).tolist()
        cols_p = np.stack([p["color"] for p in proposals], 0)
        merges = 0
        for i in range(p_count):
            for j in range(i + 1, p_count):
                okiou = iou[i, j] >= float(merge_iou)
                okcontain = (float(contain_ratio) > 0.0
                             and contain[i, j] >= float(contain_ratio))
                if not (okiou or okcontain):
                    continue
                if float(color_tol) > 0.0:
                    if float(np.linalg.norm(cols_p[i] - cols_p[j])) > float(color_tol):
                        continue
                ri, rj = uf.find(i), uf.find(j)
                if ri == rj or chunk[ri] + chunk[rj] > 0.30 * n:
                    continue
                uf.union(ri, rj)
                chunk[uf.find(ri)] = chunk[ri] + chunk[rj]
                merges += 1
        groups = {}
        for i in range(p_count):
            groups.setdefault(uf.find(i), []).append(i)

        # ---- clusters -> 3D-connected parts; keep the proposal that saw most of each
        clusters = []
        for members in groups.values():
            ids = np.flatnonzero(M[members].max(0))
            best = max(members, key=lambda i: int(M[i, ids].sum()))
            for comp in _split_components(ids, pos_np, max(int(min_part_pts), 32)):
                overlap = [int(M[i, comp].sum()) for i in members]
                b = members[int(np.argmax(overlap))]
                clusters.append({"ids": comp, "proposal": b,
                                 "view": proposals[b]["view"],
                                 "az": proposals[b]["az"], "el": proposals[b]["el"],
                                 "cam": proposals[b]["cam"]})
        clusters.sort(key=lambda c: len(c["ids"]))

        # ---- optional total cap: keep the largest parts, fold the rest
        n_clusters = len(clusters)
        if int(max_parts) > 0 and len(clusters) > int(max_parts):
            clusters = sorted(clusters, key=lambda c: len(c["ids"]), reverse=True)[:int(max_parts)]
            clusters.sort(key=lambda c: len(c["ids"]))
            log.info("Splat Part Split MV: capped %d pieces to %d parts",
                     n_clusters, len(clusters))

        # ---- smallest-first layering
        labels = np.full(n, -1, np.int64)
        assigned = np.zeros(n, bool)
        parts = []
        for c in clusters:
            take = np.setdiff1d(c["ids"], np.flatnonzero(assigned))
            if len(take) < max(int(min_part_pts), 32):
                continue
            labels[take] = len(parts)
            assigned[take] = True
            parts.append(c)
        if not parts:
            raise ValueError("Every fused cluster fell below min_part_pts.")

        # ---- optional material split: colour clusters -> connected pieces
        if material_split:
            n_before = len(parts)
            new_parts, new_labels = [], np.full(n, -1, np.int64)
            for pi, c in enumerate(parts):
                ids = np.flatnonzero(labels == pi)
                cols = (sh[ids, 0, :] * _C0 + 0.5).clamp(0, 1).cpu().numpy()
                if len(ids) < 2 * int(min_part_pts) or float(cols.std(0).max()) < 0.03:
                    new_labels[ids] = len(new_parts)
                    new_parts.append(c)
                    continue
                try:
                    from scipy.cluster.vq import kmeans2
                    _, cl = kmeans2(cols, int(material_k), minit="++", seed=0)
                except Exception:
                    new_labels[ids] = len(new_parts)
                    new_parts.append(c)
                    continue
                for ci in range(int(material_k)):
                    for comp in _split_components(ids[cl == ci], pos_np,
                                                  max(200, int(min_part_pts) // 4)):
                        new_labels[comp] = len(new_parts)
                        new_parts.append({**c, "ids": comp, "kind": "material"})
            labels = new_labels
            parts = new_parts
            if not parts:
                raise ValueError("Material split removed every part. Raise material_k or lower min_part_pts.")
            log.info("Material split: %d parts -> %d colour pieces", n_before, len(parts))

        # ---- final cap: max_parts is the total, even after material split
        if int(max_parts) > 0 and len(parts) > int(max_parts):
            keep = sorted(range(len(parts)),
                          key=lambda i: int((labels == i).sum()), reverse=True)[:int(max_parts)]
            remap = np.full(len(parts), -1, np.int64)
            remap[keep] = np.arange(len(keep))
            new_labels = np.full(n, -1, np.int64)
            for old_i, new_i in enumerate(remap):
                if new_i >= 0:
                    new_labels[labels == old_i] = new_i
            labels = new_labels
            parts = [parts[i] for i in keep]
            log.info("Splat Part Split MV: final cap kept %d parts", len(parts))

        source = np.ones(n, np.uint8) * (255 if complete else 0)
        source[labels < 0] = 0
        source[labels >= 0] = 1
        prov = None
        if complete:
            rest = np.flatnonzero(labels < 0)
            if len(rest):
                from scipy.spatial import cKDTree
                lab = np.flatnonzero(labels >= 0)
                tree = cKDTree(pos_np[lab])
                _, j = tree.query(pos_np[rest], k=1)
                labels[rest] = labels[lab[j]]
                source[rest] = 2
            prov = {"mask": int((source == 1).sum()),
                    "nearest": int((source == 2).sum())}
        base = np.flatnonzero(labels < 0)

        # ---- outputs
        out_dir = os.path.join(folder_paths.get_output_directory(), "3d",
                               "splat_mv_" + time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        font = _font(12)
        cols = _palette(len(parts))
        thumbs, paths = [], []
        for ci, c in enumerate(parts):
            ids = np.flatnonzero(labels == ci)
            proj = project_points(pos, c["cam"], w, h, dev)
            bufs = centre_buffers(pos, c["cam"], w, h, dev)
            uu = proj["u"].long().clamp(0, w - 1)
            vv = proj["v"].long().clamp(0, h - 1)
            front = (proj["z"] <= bufs["depth"][vv, uu] + tol).cpu().numpy()
            vis = ids[front[ids]]
            if len(vis) < 32:
                vis = ids
            view_part = subset_splat(splat, vis)
            img = _render_rgb(view_part, view_part.sh, c["cam"], w, h, bg)
            im = Image.fromarray((img.clamp(0, 1).cpu().numpy() * 255).astype("uint8"))
            pu, pv = proj["u"].cpu().numpy()[vis], proj["v"].cpu().numpy()[vis]
            x0, x1 = int(max(0, pu.min() - 16)), int(min(w, pu.max() + 16))
            y0, y1 = int(max(0, pv.min() - 16)), int(min(h, pv.max() + 16))
            im = im.crop((x0, y0, x1, y1)).resize((260, 260), Image.LANCZOS)
            cell = Image.new("RGB", (260, 288), (16, 17, 20))
            cell.paste(im, (0, 26))
            ImageDraw.Draw(cell).text(
                (5, 6), f"{ci}: {len(ids):,}  a{int(c['az'])} e{int(c['el'])}",
                fill=(230, 230, 230), font=font)
            thumbs.append(cell)
            path = os.path.join(out_dir, f"part_{ci:02d}.ply")
            with open(path, "wb") as fh:
                fh.write(_gaussian_ply_bytes(
                    pos[ids].detach().cpu(), scl[ids].detach().cpu(),
                    rot[ids].detach().cpu(), op[ids].detach().cpu(),
                    sh[ids].detach().cpu()))
            paths.append({"part": f"part_{ci:02d}", "count": int(len(ids)),
                          "visible": int(len(vis)), "view": int(c["view"]),
                          "azimuth": float(c["az"]), "elevation": float(c["el"]),
                          "path": path})
        cols_n = 5
        atlas = Image.new("RGB", (cols_n * 260, ((len(thumbs) + cols_n - 1) // cols_n) * 288),
                          (10, 11, 13))
        for i, t in enumerate(thumbs):
            atlas.paste(t, ((i % cols_n) * 260, (i // cols_n) * 288))

        sh2 = splat.sh.clone()
        if sh2.dim() == 3:
            sh2 = sh2[None]
        for ci in range(len(parts)):
            ids = torch.tensor(np.flatnonzero(labels == ci), device=dev)
            sh2[0, ids, 0, :] = (torch.tensor(cols[ci], device=dev,
                                              dtype=torch.float32) - 0.5) / _C0
        front_cam = cams[0][2]
        if len(base):
            sh2[0, torch.tensor(base, device=dev), 0, :] = (
                torch.tensor([0.32, 0.32, 0.34], device=dev) - 0.5) / _C0
        color_img = _render_rgb(splat, sh2, front_cam, w, h, bg)

        subs = [subset_splat(splat, np.flatnonzero(labels == ci)) for ci in range(len(parts))]
        if len(base):
            subs.append(subset_splat(splat, base))
        comp = merge_splats(*subs)
        comp_img = _render_rgb(comp, comp.sh, front_cam, w, h, bg)
        full_img = _render_rgb(splat, splat.sh, front_cam, w, h, bg)
        a = full_img.clamp(0, 1).cpu().numpy()
        b = comp_img.clamp(0, 1).cpu().numpy()
        psnr = 10 * math.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))

        sheet_cols = 5
        cell = 300
        rows = (len(view_imgs) + sheet_cols - 1) // sheet_cols
        sheet = Image.new("RGB", (sheet_cols * cell, rows * cell), (10, 11, 13))
        for i, im in enumerate(view_imgs):
            sheet.paste(im.resize((cell, cell), Image.LANCZOS),
                        ((i % sheet_cols) * cell, (i // sheet_cols) * cell))
            az, el, _ = cams[i]
            ImageDraw.Draw(sheet).text(
                ((i % sheet_cols) * cell + 6, (i // sheet_cols) * cell + 6),
                f"a{int(az)} e{int(el)}", fill=(255, 235, 160), font=_font(13))

        payload = {"parts": paths, "base": int(len(base)), "psnr": psnr,
                   "part_count": len(parts), "out_dir": out_dir,
                   "views": views_info, "proposals": p_count,
                   "pieces": int(n_clusters), "clusters": len(clusters),
                   "merges": merges, "max_parts": int(max_parts),
                   "merge_iou": float(merge_iou), "contain_ratio": float(contain_ratio),
                   "color_tol": float(color_tol),
                   "min_part_pts": int(min_part_pts), "completion": bool(complete),
                   "material_split": bool(material_split), "material_k": int(material_k)}
        if prov:
            payload["provenance"] = prov
        log.info("Splat Part Split MV: %d parts from %d proposals in %d views, "
                 "base %d, PSNR %.2f dB", len(parts), p_count, len(cams),
                 len(base), psnr)
        to_img = lambda t: t.clamp(0, 1).cpu()[None]
        return IO.NodeOutput(
            to_img(color_img.new_tensor(np.asarray(atlas, np.float32) / 255.0)),
            to_img(color_img),
            to_img(comp_img),
            to_img(color_img.new_tensor(np.asarray(sheet, np.float32) / 255.0)),
            json.dumps(payload, indent=2),
            len(parts),
        )


NODE_CLASS_MAPPINGS = {
    "JarJarSamAutoMasks": JarJarSamAutoMasks,
    "JarJarSplatPartSplit": JarJarSplatPartSplit,
    "JarJarSplatPartSplitMultiView": JarJarSplatPartSplitMultiView,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSamAutoMasks": "JarJar: SAM Auto Masks",
    "JarJarSplatPartSplit": "JarJar: Splat Part Split",
    "JarJarSplatPartSplitMultiView": "JarJar: Splat Part Split (Multi-View)",
}



