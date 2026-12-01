"""Build and validate the ComfyUI workflow for the multi-view part split.

Writes:
  workflows/08_splat_parts_multiview.json
  <ComfyUI>/user/default/workflows/JarJar Splat Parts Multi-View.json

Validates against /object_info, then optionally runs it with --submit.
"""

import json
import os
import sys

COMFY = r"D:\ComfyUIPortable\ComfyUI"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_splat_part_workflow as B  # noqa: E402

CHEST = os.path.join(COMFY, "output254", "3d", "ComfyUI_TripoSplat_00001_.ply")

NODES = [
    (1, "JarJarSplatLoadPLY", [40, 80], [360, 110], [CHEST, 0]),
    (2, "JarJarSplatPartSplitMultiView", [440, 80], [380, 620], [
        "sam_vit_b_01ec64.pth", 8, False, 768, 768, 45.0, 12.0, 1.15,
        24, 0.88, 0.92, 800, 8, 0.55, 0.0025, 0.3, 0.5, 2000, True, "#202020",
        16, 0.25, True, 3]),
    (3, "SaveImage", [860, 40], [340, 400], ["splat_mv/workflow_atlas"]),
    (4, "SaveImage", [860, 470], [340, 400], ["splat_mv/workflow_color"]),
    (5, "SaveImage", [860, 900], [340, 400], ["splat_mv/workflow_composite"]),
    (6, "SaveImage", [1220, 40], [340, 400], ["splat_mv/workflow_views"]),
]

LINKS = [
    (1, 1, 0, 2, 0, "SPLAT"),
    (2, 2, 0, 3, 0, "IMAGE"),
    (3, 2, 1, 4, 0, "IMAGE"),
    (4, 2, 2, 5, 0, "IMAGE"),
    (5, 2, 3, 6, 0, "IMAGE"),
]


def build():
    infos = {t: B.q(t) for _, t, _, _, _ in NODES}
    order = {nid: i for i, (nid, *_r) in enumerate(NODES)}
    link_at = {(l[3], l[4]): (l[0], l[1], l[2], l[5]) for l in LINKS}
    nodes = []
    for nid, typ, pos, size, widgets in NODES:
        info = infos[typ]
        sockets = B.socket_order(info)
        wnames = B.widget_order(info)
        if len(widgets) != len(wnames):
            raise SystemExit(f"{typ}: {len(widgets)} widgets for {len(wnames)} inputs")
        ins = []
        for name, styp, required in sockets:
            hit = link_at.get((nid, len(ins)))
            if hit:
                lid, on, os_, ltyp = hit
                if ltyp != styp:
                    raise SystemExit(f"{typ}.{name}: {ltyp} != {styp}")
                ins.append({"name": name, "type": styp, "link": lid,
                            "localized_name": name})
            elif required:
                raise SystemExit(f"{typ}.{name}: required socket not linked")
            else:
                ins.append({"name": name, "type": styp, "link": None,
                            "localized_name": name})
        for (wname, spec), _v in zip(wnames, widgets):
            ins.append({"name": wname, "type": spec[0], "link": None,
                        "localized_name": wname, "widget": {"name": wname}})
        outs = []
        for i, (oname, otype) in enumerate(zip(info["output_name"], info["output"])):
            outs.append({"name": oname, "type": otype,
                         "links": [l[0] for l in LINKS if l[1] == nid and l[2] == i],
                         "slot_index": i})
        nodes.append({"id": nid, "type": typ, "pos": pos, "size": size, "flags": {},
                      "order": order[nid], "mode": 0, "inputs": ins, "outputs": outs,
                      "properties": {"Node name for S&R": typ},
                      "widgets_values": widgets})
    for nid, typ, _, _, widgets in NODES:
        info = infos[typ]
        for (name, spec), val in zip(B.widget_order(info), widgets):
            opts = B.combo_options(spec)
            if opts is not None and val not in opts:
                raise SystemExit(f"{typ}.{name}: '{val}' not in options")
    return {"last_node_id": max(n[0] for n in NODES),
            "last_link_id": max(l[0] for l in LINKS),
            "nodes": nodes, "links": [list(l) for l in LINKS],
            "groups": [], "config": {}, "extra": {}, "version": 0.4}


def submit(wf):
    infos = {n["type"]: B.q(n["type"]) for n in wf["nodes"]}
    src = {(l[3], l[4]): (l[1], l[2]) for l in wf["links"]}
    prompt = {}
    for node in wf["nodes"]:
        info = infos[node["type"]]
        vals = dict(zip([w[0] for w in B.widget_order(info)], node["widgets_values"]))
        socks = {name: i for i, (name, _s, _r) in enumerate(B.socket_order(info))}
        inputs = {}
        for name, spec in (info["input"].get("required") or {}).items():
            if spec[0] in B.PRIMITIVES:
                inputs[name] = vals[name]
            else:
                o = src[(node["id"], socks[name])]
                inputs[name] = [str(o[0]), o[1]]
        for name, spec in (info["input"].get("optional") or {}).items():
            if spec[0] in B.PRIMITIVES:
                if name in vals:
                    inputs[name] = vals[name]
            elif (node["id"], socks[name]) in src:
                o = src[(node["id"], socks[name])]
                inputs[name] = [str(o[0]), o[1]]
        prompt[str(node["id"])] = {"class_type": node["type"], "inputs": inputs}
    import requests
    import time
    r = requests.post(f"{B.BASE}/prompt", json={"prompt": prompt,
                                               "client_id": "jarjar-mv-workflow"},
                      timeout=30)
    if r.status_code != 200:
        raise SystemExit(f"submit failed: {r.status_code} {r.text[:1500]}")
    pid = r.json()["prompt_id"]
    print("submitted", pid)
    for _ in range(1800):
        h = requests.get(f"{B.BASE}/history/{pid}", timeout=10).json()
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
        time.sleep(2)
    raise SystemExit("timeout")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    wf = build()
    outs = [os.path.join(REPO, "workflows", "08_splat_parts_multiview.json"),
            os.path.join(COMFY, "user", "default", "workflows",
                         "JarJar Splat Parts Multi-View.json")]
    for p in outs:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(wf, fh, indent=1)
        print("wrote", p)
    print(f"{len(wf['nodes'])} nodes, {len(wf['links'])} links")
    if args.submit:
        submit(wf)


if __name__ == "__main__":
    main()

