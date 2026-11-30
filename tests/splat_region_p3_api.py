"""End-to-end P3 region replacement through the ComfyUI API.

Prompt -> Flux 2 part image -> BiRefNet -> TripoSplat -> fit into the chest hole
-> save PLY. Assumes ComfyUI is running (default http://127.0.0.1:8188).

Example:
  D:\\ComfyUIPortable\\python_embeded\\python.exe tests\\splat_region_p3_api.py \
      --prompt "a wide horizontal antique brass bail handle with a backplate" \
      --seed 4242

The default mask is created automatically at input/splat_region_api/mask_front.png.
If the optional backfill plate is missing, the graph uses the node's fallback.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests
from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8188"
CHEST = r"D:\ComfyUIPortable\ComfyUI\output\3d\ComfyUI_TripoSplat_00001_.ply"
MASK = "splat_region_api/mask_front.png"
PLATE = "splat_region_api/plate.png"
INPUT = r"D:\ComfyUIPortable\ComfyUI\input"
PROMPT = ("a single wide horizontal antique brass bail handle for a treasure chest, "
          "U-shaped loop with two round mounting plates, isolated on pure white background, "
          "product photo, front view, wider than tall, aged metal")


def graph(prompt: str, seed: int, mask_name: str, plate_name: str | None) -> dict:
    g = {
        # chest side
        "1": {"class_type": "JarJarSplatLoadPLY", "inputs": {"file_path": CHEST, "max_points": 0}},
        "2": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["1", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#202020", "azimuth_deg": 0.0, "elevation_deg": 10.0,
            "distance_scale": 1.15}},
        "3": {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"}},
        "4": {"class_type": "JarJarSplatSelectRegion", "inputs": {
            "splat": ["1", 0], "camera_info": ["2", 2], "mask": ["3", 0],
            "width": 768, "height": 768, "grow_radius": 0.008, "grow_px": 2,
            "color_affinity": 0.0, "max_count": 12000, "include_hidden": False}},
        "5": {"class_type": "JarJarSplatCutRegion", "inputs": {
            "region": ["4", 0], "remainder": ["4", 1], "margin": 0.008, "collar": 0.016}},
        "6": {"class_type": "LoadImage", "inputs": {"image": PLATE}},
        "7": {"class_type": "JarJarSplatHoleBackfill", "inputs": {
            "remainder": ["5", 0], "region": ["4", 0], "camera_info": ["2", 2],
            "width": 768, "height": 768, "mask": ["3", 0],
            "density": 1.0, "layers": 2, "feather": 0.012}},
        # part generation
        "20": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "flux-2-klein-4b-fp8.safetensors", "weight_dtype": "default"}},
        "21": {"class_type": "CLIPLoader", "inputs": {
            "clip_name": "qwen_3_4b.safetensors", "type": "flux2", "device": "default"}},
        "22": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "23": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["21", 0]}},
        "24": {"class_type": "CLIPTextEncode", "inputs": {
            "text": "chest, box, wood, background, shadow, multiple objects, plate, shield, vertical, text",
            "clip": ["21", 0]}},
        "25": {"class_type": "EmptyFlux2LatentImage", "inputs": {
            "width": 1024, "height": 1024, "batch_size": 1}},
        "26": {"class_type": "KSampler", "inputs": {
            "model": ["20", 0], "seed": seed, "steps": 4, "cfg": 5.0,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["23", 0],
            "negative": ["24", 0], "latent_image": ["25", 0], "denoise": 1.0}},
        "27": {"class_type": "VAEDecode", "inputs": {"samples": ["26", 0], "vae": ["22", 0]}},
        "28": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
        "29": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["28", 0], "image": ["27", 0]}},
        "30": {"class_type": "TripoSplatPreprocessImage", "inputs": {
            "image": ["27", 0], "mask": ["29", 0], "erode_radius": 2, "size": 1024}},
        "31": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "dino_v3_vit_h.safetensors"}},
        "32": {"class_type": "TripoSplatConditioning", "inputs": {
            "clip_vision": ["31", 0], "vae": ["22", 0], "image": ["30", 0]}},
        "33": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "triposplat_fp16.safetensors", "weight_dtype": "default"}},
        "34": {"class_type": "KSampler", "inputs": {
            "model": ["33", 0], "seed": seed, "steps": 20, "cfg": 3.0,
            "sampler_name": "euler", "scheduler": "simple", "positive": ["32", 0],
            "negative": ["32", 1], "latent_image": ["32", 2], "denoise": 1.0}},
        "35": {"class_type": "VAELoader", "inputs": {"vae_name": "triposplat_vae_decoder_fp16.safetensors"}},
        "36": {"class_type": "VAEDecodeTripoSplat", "inputs": {
            "samples": ["34", 0], "vae": ["35", 0], "num_gaussians": 64800, "seed": seed}},
        # fit + save
        "8": {"class_type": "JarJarSplatFitPart", "inputs": {
            "remainder": ["7", 0], "part": ["36", 0], "info": ["5", 2],
            "width": 768, "height": 768, "camera_info": ["2", 2], "mask": ["3", 0],
            "scale": 1.0, "rot_x": 0.0, "rot_y": 0.0, "rot_z": 0.0,
            "offset_x": 0.0, "offset_y": 0.0, "offset_z": 0.0,
            "match_stats": False, "silhouette": True, "max_search": 1.35}},
        "9": {"class_type": "SplatToFile3D", "inputs": {"splat": ["8", 0], "format": "ply"}},
        "10": {"class_type": "SaveGaussianSplat", "inputs": {
            "model_3d": ["9", 0], "filename_prefix": "splat_region_api/p3",
            "viewport_state": {}, "width": 768, "height": 768}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["27", 0], "filename_prefix": "splat_region_api/p3_part"}},
        "12": {"class_type": "SaveImage", "inputs": {"images": ["4", 2], "filename_prefix": "splat_region_api/p3_overlay"}},
    }
    if plate_name:
        g["6"] = {"class_type": "LoadImage", "inputs": {"image": plate_name}}
        g["7"]["inputs"]["image"] = ["6", 0]
    return g


def _ensure_assets(mask_name: str, plate_name: str) -> str | None:
    """Create the default mask if absent; return a usable plate name or None."""
    mask_path = mask_name if os.path.isabs(mask_name) else os.path.join(INPUT, mask_name)
    if not os.path.isfile(mask_path):
        os.makedirs(os.path.dirname(mask_path) or ".", exist_ok=True)
        im = Image.new("L", (768, 768), 0)
        ImageDraw.Draw(im).ellipse((398, 472, 486, 574), fill=255)
        im.save(mask_path)
        print("created mask", mask_path)
    plate_path = plate_name if os.path.isabs(plate_name) else os.path.join(INPUT, plate_name)
    if not os.path.isfile(plate_path):
        print("no plate at", plate_path, "- using backfill fallback")
        return None
    return plate_name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--server", default=BASE)
    ap.add_argument("--mask", default=MASK)
    ap.add_argument("--plate", default=PLATE)
    args = ap.parse_args()

    plate_name = _ensure_assets(args.mask, args.plate)
    base = args.server.rstrip("/")
    for _ in range(120):
        try:
            if requests.get(base + "/system_stats", timeout=3).ok:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        print("ComfyUI is not up at", base, file=sys.stderr)
        return 1

    body = {"prompt": graph(args.prompt, args.seed, args.mask, plate_name),
            "client_id": "jarjar-p3"}
    r = requests.post(base + "/prompt", json=body, timeout=30)
    print("submit", r.status_code)
    if r.status_code != 200:
        print(r.text[:2000])
        return 1
    pid = r.json()["prompt_id"]
    for _ in range(1800):
        h = requests.get(f"{base}/history/{pid}", timeout=10).json()
        if pid in h:
            status = h[pid].get("status", {})
            print("status", status.get("status_str"), "completed", status.get("completed"))
            for msg in status.get("messages", []):
                if msg[0] in ("execution_error", "execution_interrupted"):
                    print(json.dumps(msg, indent=2)[:3000])
            for node in h[pid].get("outputs", {}).values():
                print(json.dumps(node)[:600])
            return 0 if status.get("status_str") == "success" else 1
        time.sleep(1)
    print("timeout", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
