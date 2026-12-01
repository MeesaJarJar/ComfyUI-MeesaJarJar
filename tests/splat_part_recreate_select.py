"""Extract one part with the shipped select/cut nodes and save a clean plate.

Step 1 of the per-part recreation test: take the SAM mask of the brass corner
from the multi-view run, cut it out of the chest, and render the region alone
on white so it can be used as a Flux 2 image-to-image reference.

Run: python tests/splat_part_recreate_select.py
"""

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


CHEST = _asset("ComfyUI_TripoSplat_00001_.ply")
MV = _run_dir("multiview_v4")
PART = "part_20"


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
        raise SystemExit(f"{label}: submit {r.status_code} {r.text[:800]}")
    pid = r.json()["prompt_id"]
    for _ in range(900):
        h = requests.get(f"{BASE}/history/{pid}", timeout=10).json()
        if pid in h:
            st = h[pid].get("status", {})
            for m in st.get("messages", []):
                if m[0] in ("execution_error", "execution_interrupted"):
                    print(label, "ERR", str(m)[:2000])
                    return None
            print(label, st.get("status_str"))
            return h[pid]["outputs"]
        time.sleep(1)
    print(label, "timeout")
    return None


def main():
    wait_up()
    rep = json.load(open(os.path.join(MV, "report.json")))
    row = next(r for r in rep["part_rows"] if r["part"] == PART)
    view, mask_i = row["source_view"], row["mask_index"]
    m = np.load(os.path.join(MV, "masks", f"masks_{view:03d}.npy"))[mask_i]
    mask_png = os.path.join(COMFY, "input", "splat_parts", f"mask_{PART}_v{view}.png")
    os.makedirs(os.path.dirname(mask_png), exist_ok=True)
    Image.fromarray((m > 0.5).astype(np.uint8) * 255).save(mask_png)
    print(f"{PART}: {row['count']} gaussians, view {view}, mask {mask_i}, "
          f"{int((m > 0.5).sum())} px -> {mask_png}")

    g = {
        "1": {"class_type": "JarJarSplatLoadPLY", "inputs": {"file_path": CHEST, "max_points": 0}},
        "2": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["1", 0], "width": 768, "height": 768, "fov": 45.0,
            "background": "#202020", "azimuth_deg": float(view), "elevation_deg": 10.0,
            "distance_scale": 1.15}},
        "3": {"class_type": "LoadImageMask", "inputs": {
            "image": f"splat_parts/mask_{PART}_v{view}.png", "channel": "red"}},
        "4": {"class_type": "JarJarSplatSelectRegion", "inputs": {
            "splat": ["1", 0], "camera_info": ["2", 2], "mask": ["3", 0],
            "width": 768, "height": 768, "grow_radius": 0.008, "protrusion": 0.005,
            "grow_px": 2, "color_affinity": 0.0, "max_count": 20000,
            "include_hidden": False}},
        "5": {"class_type": "SaveImage", "inputs": {
            "images": ["4", 2], "filename_prefix": "splat_parts/recreate_overlay"}},
        "6": {"class_type": "JarJarSplatSelectView", "inputs": {
            "splat": ["4", 0], "width": 1024, "height": 1024, "fov": 45.0,
            "background": "#ffffff", "azimuth_deg": float(view), "elevation_deg": 10.0,
            "distance_scale": 1.35}},
        "7": {"class_type": "SaveImage", "inputs": {
            "images": ["6", 0], "filename_prefix": "splat_parts/recreate_part_plate"}},
        "9": {"class_type": "JarJarSplatCutRegion", "inputs": {
            "region": ["4", 0], "remainder": ["4", 1], "margin": 0.008, "collar": 0.016}},
        "10": {"class_type": "JarJarSaveText", "inputs": {
            "filepath": os.path.join(COMFY, "output", "splat_parts", f"probe_{PART}_cut.json"),
            "text_content": ["9", 2]}},
    }
    run(g, PART)


if __name__ == "__main__":
    main()
