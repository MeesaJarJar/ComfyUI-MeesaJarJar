"""Per-part recreation: replace one splat part with a generated one.

Pipeline (all shipped ComfyUI nodes except the two JarJar part nodes):
  chest -> SelectView(az) -> SelectRegion(SAM mask) -> CutRegion
  cut region rendered alone -> Flux 2 img2img -> BiRefNet matte
  -> TripoSplat -> Splat Fit Part into the cut hole -> save + render.

Run: python tests/splat_part_recreate.py --part part_20 --seed 4242
"""

import argparse
import json
import os
import time

import numpy as np
import requests
from PIL import Image

BASE = "http://127.0.0.1:8188"
COMFY = r"D:\ComfyUIPortable\ComfyUI"
def _asset(name):
    for d in ("output", "output254"):
        p = os.path.join(COMFY, d, "3d", name)
        if os.path.exists(p):
            return p
    return os.path.join(COMFY, "output", "3d", name)


def _run_dir(name):
    for d in ("output", "output254"):
        p = os.path.join(COMFY, d, "splat_parts", name)
        if os.path.isdir(p):
            return p
    return os.path.join(COMFY, "output", "splat_parts", name)


CHEST = os.environ.get("CHEST") or _asset("ComfyUI_TripoSplat_00001_.ply")
MV = _run_dir("multiview_v4")

POS = ("an ornate antique brass corner bracket for a treasure chest, engraved "
       "scrollwork, two round rivets, isolated on pure white background, product "
       "photo, front view, aged metal")
NEG = "chest, box, wood, background, shadow, multiple objects, text, blurry"


def wait_up():
    for _ in range(180):
        try:
            if requests.get(BASE + "/system_stats", timeout=3).ok:
                return
        except Exception:
            pass
        time.sleep(1)
    raise SystemExit("server down")


def run(graph, label):
    r = requests.post(BASE + "/prompt", json={"prompt": graph, "client_id": "jarjar-recreate"},
                      timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"{label}: submit {r.status_code} {r.text[:1500]}")
    pid = r.json()["prompt_id"]
    t0 = time.time()
    for _ in range(1800):
        h = requests.get(f"{BASE}/history/{pid}", timeout=10).json()
        if pid in h:
            st = h[pid].get("status", {})
            for m in st.get("messages", []):
                if m[0] in ("execution_error", "execution_interrupted"):
                    print(label, "ERR", str(m)[:3000])
                    return None
            print(f"{label}: {st.get('status_str')} in {time.time() - t0:.1f}s")
            return h[pid]["outputs"]
        time.sleep(1)
    print(label, "timeout")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="part_20")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--denoise", type=float, default=0.65)
    ap.add_argument("--cfg", type=float, default=4.5)
    args = ap.parse_args()
    wait_up()

    rep = json.load(open(os.path.join(MV, "report.json")))
    row = next(r for r in rep["part_rows"] if r["part"] == args.part)
    view, mask_i = row["source_view"], row["mask_index"]
    m = np.load(os.path.join(MV, "masks", f"masks_{view:03d}.npy"))[mask_i]
    mask_png = os.path.join(COMFY, "input", "splat_parts", f"mask_{args.part}_v{view}.png")
    os.makedirs(os.path.dirname(mask_png), exist_ok=True)
    Image.fromarray((m > 0.5).astype(np.uint8) * 255).save(mask_png)
    ys, xs = np.nonzero(m > 0.5)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = int(min(760, max(xs.max() - xs.min(), ys.max() - ys.min()) * 1.35))
    x0 = int(max(0, min(768 - side, cx - side / 2)))
    y0 = int(max(0, min(768 - side, cy - side / 2)))
    print(f"{args.part}: view {view}, mask {mask_i}, {row['count']} gaussians, "
          f"crop {side}px at ({x0},{y0})")

    tag = f"{args.part}_s{args.seed}"
    g = {
        "1": {"class_type": "JarJarSplatLoadPLY",
              "inputs": {"file_path": CHEST, "max_points": 0}},
        "2": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["1", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#202020", "azimuth_deg": float(view), "elevation_deg": 10.0,
            "distance_scale": 1.15}},
        "3": {"class_type": "LoadImageMask", "inputs": {
            "image": f"splat_parts/mask_{args.part}_v{view}.png", "channel": "red"}},
        "4": {"class_type": "JarJarSplatSelectRegion", "inputs": {
            "splat": ["1", 0], "camera_info": ["2", 2], "mask": ["3", 0],
            "width": 768, "height": 768, "grow_radius": 0.008, "protrusion": 0.005,
            "grow_px": 2, "color_affinity": 0.0, "max_count": 20000,
            "include_hidden": False}},
        "5": {"class_type": "JarJarSplatCutRegion", "inputs": {
            "region": ["4", 0], "remainder": ["4", 1], "margin": 0.008, "collar": 0.016}},
        # clean plate of the part alone at the original camera, then square-crop
        # and upscale. Rendering a tiny part with the auto camera makes single
        # gaussians cover huge screen areas and stalls the rasterizer.
        "6": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["4", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#ffffff", "camera_info": ["2", 2],
            "azimuth_deg": float(view), "elevation_deg": 10.0, "distance_scale": 1.15}},
        "8": {"class_type": "ImageCrop", "inputs": {
            "image": ["6", 0], "width": side, "height": side, "x": x0, "y": y0}},
        "9": {"class_type": "ImageScale", "inputs": {
            "image": ["8", 0], "upscale_method": "lanczos", "width": 1024,
            "height": 1024, "crop": "disabled"}},
        "7": {"class_type": "SaveImage", "inputs": {
            "images": ["9", 0], "filename_prefix": f"splat_parts/recreate_{tag}_plate"}},
        # Flux 2 Klein img2img
        "20": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "21": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "22": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "23": {"class_type": "CLIPTextEncode", "inputs": {"text": POS, "clip": ["21", 0]}},
        "24": {"class_type": "CLIPTextEncode", "inputs": {"text": NEG, "clip": ["21", 0]}},
        "25": {"class_type": "VAEEncode", "inputs": {"pixels": ["9", 0], "vae": ["22", 0]}},
        "26": {"class_type": "KSampler", "inputs": {
            "model": ["20", 0], "seed": args.seed, "steps": args.steps, "cfg": args.cfg,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["23", 0],
            "negative": ["24", 0], "latent_image": ["25", 0], "denoise": args.denoise}},
        "27": {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["22", 0]}},
        "28": {"class_type": "SaveImage", "inputs": {
            "images": ["27", 0], "filename_prefix": f"splat_parts/recreate_{tag}_flux"}},
        # matte + TripoSplat
        "30": {"class_type": "LoadBackgroundRemovalModel", "inputs": {
            "bg_removal_name": "birefnet.safetensors"}},
        "31": {"class_type": "RemoveBackground", "inputs": {
            "bg_removal_model": ["30", 0], "image": ["27", 0]}},
        "32": {"class_type": "TripoSplatPreprocessImage", "inputs": {
            "image": ["27", 0], "mask": ["31", 0], "erode_radius": 2, "size": 1024}},
        "33": {"class_type": "CLIPVisionLoader", "inputs": {
            "clip_name": "dino_v3_vit_h.safetensors"}},
        "34": {"class_type": "TripoSplatConditioning", "inputs": {
            "clip_vision": ["33", 0], "vae": ["22", 0], "image": ["32", 0]}},
        "35": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "triposplat_fp16.safetensors", "weight_dtype": "default"}},
        "36": {"class_type": "KSampler", "inputs": {
            "model": ["35", 0], "seed": args.seed, "steps": 20, "cfg": 3.0,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["34", 0],
            "negative": ["34", 1], "latent_image": ["34", 2], "denoise": 1.0}},
        "37": {"class_type": "VAELoader", "inputs": {
            "vae_name": "triposplat_vae_decoder_fp16.safetensors"}},
        "38": {"class_type": "VAEDecodeTripoSplat", "inputs": {
            "samples": ["36", 0], "vae": ["37", 0], "num_gaussians": 64800,
            "seed": args.seed}},
        # fit back into the hole
        "40": {"class_type": "JarJarSplatFitPart", "inputs": {
            "remainder": ["5", 0], "part": ["38", 0], "info": ["5", 2],
            "width": 768, "height": 768, "camera_info": ["2", 2], "mask": ["3", 0],
            "scale": 1.0, "rot_x": 0.0, "rot_y": 0.0, "rot_z": 0.0,
            "offset_x": 0.0, "offset_y": 0.0, "offset_z": 0.0,
            "match_stats": False, "silhouette": True, "max_search": 1.35}},
        "41": {"class_type": "SplatToFile3D", "inputs": {"splat": ["40", 0], "format": "ply"}},
        "42": {"class_type": "SaveGaussianSplat", "inputs": {
            "model_3d": ["41", 0], "filename_prefix": f"splat_parts/recreated_{tag}",
            "viewport_state": {}, "width": 768, "height": 768}},
        "43": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["40", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#202020", "azimuth_deg": float(view), "elevation_deg": 10.0,
            "distance_scale": 1.15}},
        "44": {"class_type": "SaveImage", "inputs": {
            "images": ["43", 0], "filename_prefix": f"splat_parts/recreate_{tag}_result"}},
        "45": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["40", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#202020", "azimuth_deg": 0.0, "elevation_deg": 10.0,
            "distance_scale": 1.15}},
        "46": {"class_type": "SaveImage", "inputs": {
            "images": ["45", 0], "filename_prefix": f"splat_parts/recreate_{tag}_front"}},
        "47": {"class_type": "JarJarSaveText", "inputs": {
            "filepath": os.path.join(COMFY, "output", "splat_parts", f"recreate_{tag}_fit.json"),
            "text_content": ["40", 2]}},
        "48": {"class_type": "JarJarSaveText", "inputs": {
            "filepath": os.path.join(COMFY, "output", "splat_parts", f"recreate_{tag}_cut.json"),
            "text_content": ["5", 2]}},
        "49": {"class_type": "JarJarSaveText", "inputs": {
            "filepath": os.path.join(COMFY, "output", "splat_parts", f"recreate_{tag}_select.json"),
            "text_content": ["4", 3]}},
    }
    outs = run(g, tag)
    if outs is None:
        raise SystemExit(1)
    for nid, node in outs.items():
        for im in node.get("images", []):
            print(f"  {nid}: {im['subfolder']}/{im['filename']} {im['type']}")


if __name__ == "__main__":
    main()
