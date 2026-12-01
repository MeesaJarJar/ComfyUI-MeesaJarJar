"""Build and validate the ComfyUI workflow for the splat part nodes.

Writes:
  workflows/07_splat_parts_sam.json                  (repo copy)
  <ComfyUI>/user/default/workflows/JarJar Splat Part Split.json  (UI copy)

Validation:
  - every node type exists in /object_info
  - every required socket is linked, with a matching type
  - widget order/length matches the node's widget inputs
  - combo values are legal
  - links point at real nodes/slots

Run while ComfyUI is up:  python tests/build_splat_part_workflow.py
"""

import json
import os
import sys

import requests

BASE = "http://127.0.0.1:8188"
COMFY = r"D:\ComfyUIPortable\ComfyUI"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEST = os.path.join(COMFY, "output254", "3d", "ComfyUI_TripoSplat_00001_.ply")

PRIMITIVES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR"}


def q(name):
    r = requests.get(f"{BASE}/object_info/{name}", timeout=10)
    r.raise_for_status()
    return r.json()[name]


def socket_order(info):
    out = []
    for section in ("required", "optional"):
        for name, spec in (info["input"].get(section) or {}).items():
            if spec[0] not in PRIMITIVES:
                out.append((name, spec[0], section == "required"))
    return out


def widget_order(info):
    out = []
    for section in ("required", "optional"):
        for name, spec in (info["input"].get(section) or {}).items():
            if spec[0] in PRIMITIVES:
                out.append((name, spec))
    return out


def combo_options(spec):
    opts = spec[1].get("options") if len(spec) > 1 and isinstance(spec[1], dict) else None
    if opts is None and len(spec) > 1 and isinstance(spec[1], list):
        opts = spec[1]
    return opts


NODES = [
    # id, type, pos, size, widgets
    (1, "JarJarSplatLoadPLY", [40, 80], [360, 110],
     [CHEST, 0]),
    (2, "JarJarSplatSelectView", [440, 80], [340, 270],
     [768, 768, 45.0, "#202020", 0.0, 10.0, 1.15]),
    (3, "JarJarSamAutoMasks", [820, 80], [340, 300],
     ["sam_vit_b_01ec64.pth", 32, 0.86, 0.90, 500, 12, 0.55]),
    (4, "JarJarSplatPartSplit", [1200, 80], [340, 320],
     [768, 768, 0.0025, 200, 800, "mask+nearest", "#202020"]),
    (5, "SaveImage", [1580, 40], [340, 400], ["splat_parts/workflow_atlas"]),
    (6, "SaveImage", [1580, 470], [340, 400], ["splat_parts/workflow_color"]),
    (7, "SaveImage", [1580, 900], [340, 400], ["splat_parts/workflow_composite"]),
    (8, "SaveImage", [440, 390], [340, 400], ["splat_parts/workflow_view"]),
    (9, "SaveImage", [820, 420], [340, 400], ["splat_parts/workflow_sam_preview"]),
]

# (link_id, origin node, origin slot, target node, target slot, type)
LINKS = [
    (1, 1, 0, 2, 0, "SPLAT"),
    (2, 2, 0, 3, 0, "IMAGE"),
    (3, 2, 2, 4, 1, "LOAD3D_CAMERA"),
    (4, 3, 0, 4, 2, "MASK"),
    (5, 4, 0, 5, 0, "IMAGE"),
    (6, 4, 1, 6, 0, "IMAGE"),
    (7, 4, 2, 7, 0, "IMAGE"),
    (8, 2, 0, 8, 0, "IMAGE"),
    (9, 3, 3, 9, 0, "IMAGE"),
    (10, 1, 0, 4, 0, "SPLAT"),
]


def build():
    infos = {t: q(t) for _, t, _, _, _ in NODES}
    order = {nid: i for i, (nid, *_rest) in enumerate(NODES)}
    link_at = {}
    for lid, on, os_, tn, ts, typ in LINKS:
        link_at[(tn, ts)] = (lid, on, os_, typ)

    nodes = []
    for nid, typ, pos, size, widgets in NODES:
        info = infos[typ]
        sockets = socket_order(info)
        wnames = widget_order(info)
        if len(widgets) != len(wnames):
            raise SystemExit(f"{typ}: {len(widgets)} widgets for {len(wnames)} inputs")
        ins = []
        for name, styp, required in sockets:
            hit = link_at.get((nid, len(ins)))
            if hit:
                lid, on, os_, ltyp = hit
                if ltyp != styp:
                    raise SystemExit(f"{typ}.{name}: link type {ltyp} != {styp}")
                ins.append({"name": name, "type": styp, "link": lid,
                            "localized_name": name})
            else:
                if required:
                    raise SystemExit(f"{typ}.{name}: required socket not linked")
                ins.append({"name": name, "type": styp, "link": None,
                            "localized_name": name})
        outs = []
        for i, (oname, otype) in enumerate(zip(info["output_name"], info["output"])):
            links = [l[0] for l in LINKS if l[1] == nid and l[2] == i]
            outs.append({"name": oname, "type": otype, "links": links,
                         "slot_index": i})
        node = {
            "id": nid, "type": typ, "pos": pos, "size": size, "flags": {},
            "order": order[nid], "mode": 0, "inputs": ins, "outputs": outs,
            "properties": {"Node name for S&R": typ},
            "widgets_values": widgets,
        }
        for (wname, spec), val in zip(wnames, widgets):
            ins.append({"name": wname, "type": spec[0], "link": None,
                        "localized_name": wname, "widget": {"name": wname}})
        nodes.append(node)

    wf = {
        "last_node_id": max(n[0] for n in NODES),
        "last_link_id": max(l[0] for l in LINKS),
        "nodes": nodes,
        "links": [list(l) for l in LINKS],
        "groups": [], "config": {}, "extra": {}, "version": 0.4,
    }

    # combo legality
    for nid, typ, _, _, widgets in NODES:
        info = infos[typ]
        for (name, spec), val in zip(widget_order(info), widgets):
            opts = combo_options(spec)
            if opts is not None and val not in opts:
                raise SystemExit(f"{typ}.{name}: '{val}' not in {len(opts)} options")
    return wf


def submit(wf):
    """Convert the UI graph to an API prompt and run it once."""
    infos = {n["type"]: q(n["type"]) for n in wf["nodes"]}
    src = {(l[3], l[4]): (l[1], l[2]) for l in wf["links"]}
    prompt = {}
    for node in wf["nodes"]:
        info = infos[node["type"]]
        vals = dict(zip([w[0] for w in widget_order(info)], node["widgets_values"]))
        socks = {name: i for i, (name, _s, _r) in enumerate(socket_order(info))}
        inputs = {}
        for name, spec in (info["input"].get("required") or {}).items():
            if spec[0] in PRIMITIVES:
                inputs[name] = vals[name]
            else:
                o = src[(node["id"], socks[name])]
                inputs[name] = [str(o[0]), o[1]]
        for name, spec in (info["input"].get("optional") or {}).items():
            if (node["id"], socks[name]) in src:
                o = src[(node["id"], socks[name])]
                inputs[name] = [str(o[0]), o[1]]
            elif spec[0] in PRIMITIVES and name in vals:
                inputs[name] = vals[name]
        prompt[str(node["id"])] = {"class_type": node["type"], "inputs": inputs}
    r = requests.post(f"{BASE}/prompt", json={"prompt": prompt,
                                             "client_id": "jarjar-workflow-test"},
                      timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"submit failed: {r.status_code} {r.text[:1500]}")
    pid = r.json()["prompt_id"]
    print("submitted", pid)
    import time
    for _ in range(900):
        h = requests.get(f"{BASE}/history/{pid}", timeout=10).json()
        if pid in h:
            st = h[pid].get("status", {})
            for m in st.get("messages", []):
                if m[0] in ("execution_error", "execution_interrupted"):
                    raise SystemExit(str(m)[:2000])
            print("status", st.get("status_str"), st.get("completed"))
            for nid, node in h[pid]["outputs"].items():
                for im in node.get("images", []):
                    print(" ", nid, im["subfolder"] + "/" + im["filename"])
            return
        time.sleep(1)
    raise SystemExit("timeout")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true",
                    help="convert to an API prompt and run it once")
    args = ap.parse_args()
    wf = build()
    outs = [os.path.join(REPO, "workflows", "07_splat_parts_sam.json"),
            os.path.join(COMFY, "user", "default", "workflows",
                         "JarJar Splat Part Split.json")]
    for p in outs:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(wf, fh, indent=1)
        print("wrote", p)
    print(f"{len(wf['nodes'])} nodes, {len(wf['links'])} links, "
          f"last_node_id {wf['last_node_id']}")
    if args.submit:
        submit(wf)


if __name__ == "__main__":
    main()
