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
from comfy_extras.nodes_gaussian_splat import _gaussian_ply_bytes, _render_gaussian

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


NODE_CLASS_MAPPINGS = {
    "JarJarSamAutoMasks": JarJarSamAutoMasks,
    "JarJarSplatPartSplit": JarJarSplatPartSplit,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarSamAutoMasks": "JarJar: SAM Auto Masks",
    "JarJarSplatPartSplit": "JarJar: Splat Part Split",
}



