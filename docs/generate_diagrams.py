"""Generate the README diagrams in docs/ as plain SVG (no external assets).

Run with any Python 3.9+:
    python docs/generate_diagrams.py
"""

import pathlib
from html import escape

OUT = pathlib.Path(__file__).resolve().parent

BG = "#0B1220"
CARD = "#111C2E"
CARD2 = "#0E1728"
LINE = "#22304A"
TXT = "#E8EEF7"
MUTED = "#93A4BC"
FONT = "Segoe UI Variable, Segoe UI, Inter, Helvetica Neue, Arial, sans-serif"

C = {
    "IO": "#38BDF8",
    "Image": "#F472B6",
    "Segment": "#FB7185",
    "3D-Mesh": "#A78BFA",
    "3D-Splat": "#34D399",
    "Rig": "#FBBF24",
    "Utils": "#94A3B8",
    "Text": "#60A5FA",
    "Audio": "#F59E0B",
    "Meesa": "#22D3EE",
}

BLURBS = {
    "Segment": ["One sprite sheet in,", "crops + masks per sprite out."],
    "Rig": ["Wraps UniRig:", "mesh in, rigged mesh out."],
    "Text": ["Write a STRING", "straight to a .txt file."],
    "Audio": ["WAV tensors in and out,", "for the audio nodes."],
}


def rrect(x, y, w, h, r=14, fill=CARD, stroke=LINE, sw=1.5, extra=""):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}" {extra}/>'
    )


def text(x, y, s, size=14, fill=TXT, weight=400, anchor="start", spacing=0, opacity=1):
    ls = f' letter-spacing="{spacing}"' if spacing else ""
    op = f' opacity="{opacity}"' if opacity != 1 else ""
    return (
        f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{ls}{op}>{escape(s)}</text>'
    )


def fit(s, width, size, minimum=9.5):
    """Shrink font size until the string fits the card width."""
    est = len(s) * size * 0.56
    if est <= width:
        return size
    return max(minimum, round(size * width / est, 1))


def pill(x, y, label, color, size=12.5, pad=10, h=25):
    w = len(label) * size * 0.56 + pad * 2
    out = (
        f'<rect x="{x}" y="{y}" width="{w:.0f}" height="{h}" rx="{h/2}" '
        f'fill="{color}" fill-opacity="0.13" stroke="{color}" stroke-opacity="0.45" stroke-width="1"/>'
    )
    out += text(x + w / 2, y + h / 2 + size * 0.36, label, size, color, 600, "middle")
    return out, w


def arrow(x1, y1, x2, y2, color="#3B4C68", dashed=False, width=2):
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    mx = (x1 + x2) / 2
    head = max(7, width * 4)
    return (
        f'<path d="M {x1} {y1} C {mx} {y1}, {mx} {y2}, {x2 - head + 2} {y2}" fill="none" '
        f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}/>'
        f'<path d="M {x2} {y2} l {-head} {-head*0.62} l 0 {head*1.24} z" fill="{color}"/>'
    )


def hline_arrow(x1, x2, y, color="#3B4C68", dashed=False):
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    return (
        f'<line x1="{x1}" y1="{y}" x2="{x2-9}" y2="{y}" stroke="{color}" stroke-width="2"'
        f' stroke-linecap="round"{dash}/>'
        f'<path d="M {x2} {y} l -11 -6.5 l 0 13 z" fill="{color}"/>'
    )


def header(title, sub, w):
    return (
        text(60, 74, title, 40, TXT, 700)
        + text(60, 106, sub, 17, MUTED, 400)
        + text(w - 60, 74, "ComfyUI-MeesaJarJar", 15, "#5B6E8C", 600, "end")
    )


# --------------------------------------------------------------------------- banner
def banner():
    w, h = 1280, 300
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="ComfyUI-MeesaJarJar">']
    s.append("<defs>")
    s.append('<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
             '<stop offset="0" stop-color="#0B1220"/><stop offset="0.55" stop-color="#0D1830"/>'
             '<stop offset="1" stop-color="#101A2E"/></linearGradient>')
    s.append('<linearGradient id="bar" x1="0" y1="0" x2="1" y2="0">'
             '<stop offset="0" stop-color="#38BDF8"/><stop offset="0.35" stop-color="#A78BFA"/>'
             '<stop offset="0.7" stop-color="#F472B6"/><stop offset="1" stop-color="#34D399"/></linearGradient>')
    s.append('<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">'
             '<stop offset="0" stop-color="#A78BFA" stop-opacity="0.30"/>'
             '<stop offset="1" stop-color="#A78BFA" stop-opacity="0"/></radialGradient>')
    s.append("</defs>")
    s.append(f'<rect width="{w}" height="{h}" fill="url(#bg)"/>')
    s.append('<circle cx="1080" cy="96" r="230" fill="url(#glow)"/>')
    for i in range(0, w, 32):
        s.append(f'<line x1="{i}" y1="0" x2="{i}" y2="{h}" stroke="#16233A" stroke-width="1" opacity="0.5"/>')
    for j in range(0, h, 32):
        s.append(f'<line x1="0" y1="{j}" x2="{w}" y2="{j}" stroke="#16233A" stroke-width="1" opacity="0.5"/>')

    s.append(text(64, 118, "ComfyUI-MeesaJarJar", 54, "#FFFFFF", 700, spacing="-0.5"))
    s.append(text(64, 158, "Images, sprites, gaussian splats and 3D meshes for ComfyUI", 21, MUTED))

    x = 64
    for label, col in (("3D + splats", C["3D-Splat"]), ("sprite FX", C["Image"]),
                       ("assets", C["Meesa"]), ("utils", C["Utils"])):
        p, pw = pill(x, 190, label, col, 13, 12, 28)
        s.append(p)
        x += pw + 10

    # node-graph motif
    nodes = [
        (872, 92, "SPLAT PLY", C["3D-Splat"]),
        (1042, 150, "MESH", C["3D-Mesh"]),
        (900, 210, "IMAGE", C["Image"]),
    ]
    s.append(f'<path d="M 990 120 C 1030 120, 1000 168, 1042 168" fill="none" stroke="{LINE}" stroke-width="2.5"/>')
    s.append(f'<path d="M 1080 200 C 1080 226, 1010 208, 990 226" fill="none" stroke="{LINE}" stroke-width="2.5"/>')
    for i in range(46):
        px = 940 + (i * 37) % 250
        py = 60 + (i * 61) % 190
        r = 1.6 + (i % 3)
        col = [C["3D-Splat"], C["3D-Mesh"], C["Image"], "#E2E8F0"][i % 4]
        s.append(f'<circle cx="{px}" cy="{py}" r="{r}" fill="{col}" opacity="{0.18 + (i % 5) * 0.09:.2f}"/>')
    for x0, y0, label, col in nodes:
        s.append(rrect(x0, y0, 148, 58, 13, "#0F1A2C", col))
        s.append(f'<rect x="{x0}" y="{y0}" width="6" height="58" rx="3" fill="{col}"/>')
        s.append(text(x0 + 20, y0 + 35, label, 14, TXT, 700, spacing="0.6"))

    s.append(f'<rect x="0" y="{h-6}" width="{w}" height="6" fill="url(#bar)"/>')
    s.append("</svg>")
    return "\n".join(s)


# --------------------------------------------------------------------------- node map
GROUPS = [
    ("IO", "load and save", ["JarJarLoadImagesFromFolder", "JarJarLoadImageFolder",
                             "JarJarLoadImageByIndex", "JarJarSaveImage",
                             "JarJarMeesaLoadImagesFromFolder"], 5),
    ("Image", "sprite FX", ["JarJarResizeImage", "JarJarTileImage", "JarJarPixelizeImage",
                            "JarJarMakeShadow", "JarJarDither", "JarJar9SliceViewer"], 14),
    ("Segment", "cut sprites", ["JarJarAutoSegmentImage"], 1),
    ("3D-Splat", "splat in, splat out", ["JarJarLoadSplatPly", "JarJarPreviewSplatPly",
                                         "JarJarSplatToFilePath", "JarJarSplatAnchorTexture",
                                         "JarJarUpscaleSplatsAdaptive",
                                         "JarJarDownsampleSplatsVoxel"], 12),
    ("3D-Mesh", "mesh in, mesh out", ["JarJarLoadMesh", "JarJarPreviewMesh",
                                      "JarJarPreviewMeshImage", "JarJarMeshRenderImage",
                                      "JarJarOrientMesh", "JarJarUVUnwrap"], 11),
    ("Rig", "auto-rig", ["JarJarUnirig"], 1),
    ("Utils", "lists and paths", ["JarJarListFiles", "JarJarFolderFilesByExt",
                                  "JarJarCSVFileToList", "JarJarListItem",
                                  "JarJarRangeIntLarge", "JarJarTextList"], 6),
    ("Text", "write files", ["JarJarSaveText"], 1),
    ("Audio", "load and save", ["JarJarAudioLoadSample", "JarJarAudioSaveAudio"], 2),
]


def node_map():
    w = 1400
    cw, ch, gap = 400, 272, 40
    x0, y0 = 60, 150
    rows = 3
    h = y0 + rows * ch + (rows - 1) * gap + 24 + 108 + 56
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Node map">']
    s.append(f'<rect width="{w}" height="{h}" fill="{BG}"/>')
    s.append(header("Node map", "Grouped the same way as the ComfyUI Add Node menu (JarJar/*).", w))

    for i, (name, tag, keys, count) in enumerate(GROUPS):
        r, c = divmod(i, 3)
        x = x0 + c * (cw + gap)
        y = y0 + r * (ch + gap)
        col = C[name]
        s.append(rrect(x, y, cw, ch, 16, CARD))
        s.append(f'<rect x="{x}" y="{y}" width="{cw}" height="64" rx="16" fill="{col}" fill-opacity="0.10"/>')
        s.append(f'<rect x="{x}" y="{y+58}" width="{cw}" height="6" fill="{col}" fill-opacity="0.10"/>')
        s.append(f'<rect x="{x}" y="{y}" width="6" height="{ch}" rx="3" fill="{col}"/>')
        s.append(text(x + 26, y + 32, name, 21, col, 700, spacing="0.2"))
        s.append(text(x + 26, y + 52, tag, 12.5, MUTED, 400))

        badge = f"{count}"
        bw = 30 if count < 10 else 38
        s.append(f'<rect x="{x+cw-bw-22}" y="{y+14}" width="{bw}" height="26" rx="13" fill="{col}" fill-opacity="0.18"/>')
        s.append(text(x + cw - bw / 2 - 22, y + 32, badge, 13.5, col, 700, "middle"))

        ty = y + 98
        for k in keys:
            fs = fit(k, cw - 50, 14.5)
            s.append(f'<circle cx="{x+30}" cy="{ty-5}" r="2.6" fill="{col}" opacity="0.75"/>')
            s.append(text(x + 44, ty, k, fs, "#CBD5E1", 500))
            ty += 28
        more = count - len(keys)
        if more > 0:
            s.append(text(x + 44, ty + 2, f"+ {more} more in this group", 13, col, 600, opacity=0.9))
        for li, line in enumerate(BLURBS.get(name, [])):
            s.append(text(x + 30, ty + 4 + li * 21, line, 12.3, "#7F91AB"))

    # Meesa footer strip
    fy = y0 + rows * ch + (rows - 1) * gap + 24
    col = C["Meesa"]
    s.append(rrect(60, fy, w - 120, 108, 16, CARD2))
    s.append(f'<rect x="60" y="{fy}" width="6" height="108" rx="3" fill="{col}"/>')
    s.append(text(88, fy + 34, "Meesa", 19, col, 700))
    s.append(text(88, fy + 57, "push and pull assets via the MeesaAssets API", 13, MUTED))
    mx = 88
    for k in ("JarJarPushImage", "JarJarPullImage", "JarJarPushModel", "JarJarPushModel3D", "MeesaJarJar (compat shim)"):
        fs = 12.5
        pw = len(k) * fs * 0.58 + 26
        s.append(f'<rect x="{mx}" y="{fy+68}" width="{pw:.0f}" height="30" rx="15" fill="{col}" fill-opacity="0.10" stroke="{col}" stroke-opacity="0.35"/>')
        s.append(text(mx + 13, fy + 88, k, fs, "#D6E4F2", 500))
        mx += pw + 10

    s.append(text(60, h - 24, "Regenerate with python docs/generate_diagrams.py", 12.5, "#4A5B76"))
    s.append("</svg>")
    return "\n".join(s)


# --------------------------------------------------------------------------- pipelines
def pipeline(title, sub, rows, notes, width=1400, row_h=118, gap=52, connect=True):
    """rows: list of (caption, [(key, role, group)]) drawn left to right.

    connect=True draws a snake from the end of a row into the start of the next
    row; use it only when the rows are one continuous chain.
    """
    margin = 60
    top = 150
    h = top + len(rows) * (row_h + 116) + 40
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{h}" viewBox="0 0 {width} {h}" role="img" aria-label="{escape(title)}">']
    s.append(f'<rect width="{width}" height="{h}" fill="{BG}"/>')
    s.append(header(title, sub, width))

    row_y, row_cw, row_x0 = [], [], []
    for ri, (caption, nodes) in enumerate(rows):
        y = top + ri * (row_h + 116)
        count = len(nodes)
        cw = (width - margin * 2 - gap * (count - 1)) // count
        row_w = count * cw + (count - 1) * gap
        x = margin + ((width - margin * 2) - row_w) / 2
        row_y.append(y)
        row_cw.append(cw)
        row_x0.append(x)
        s.append(text(margin, y - 18, caption, 15, MUTED, 600, spacing="0.4"))
        for ni, (key, role, group) in enumerate(nodes):
            col = C[group]
            s.append(rrect(x, y, cw, row_h, 14, CARD))
            s.append(f'<rect x="{x}" y="{y}" width="5" height="{row_h}" rx="2.5" fill="{col}"/>')
            fs = fit(key, cw - 30, 15, 9.5)
            s.append(text(x + 18, y + 40, key, fs, "#EDF3FB", 650))
            s.append(text(x + 18, y + 64, role, 12.2, MUTED))
            s.append(text(x + 18, y + row_h - 16, group, 10.5, col, 600, spacing="0.5", opacity=0.85))
            if ni < count - 1:
                s.append(hline_arrow(x + cw + 8, x + cw + gap - 8, y + row_h / 2))
            x += cw + gap

    # snake connector between rows
    if connect:
        for ri in range(len(rows) - 1):
            y1 = row_y[ri] + row_h
            y2 = row_y[ri + 1]
            xr = row_x0[ri] + len(rows[ri][1]) * row_cw[ri] + (len(rows[ri][1]) - 1) * gap - row_cw[ri] / 2
            xl = row_x0[ri + 1] + row_cw[ri + 1] / 2
            mid = (y1 + y2) / 2
            s.append(f'<path d="M {xr} {y1} L {xr} {mid} L {xl} {mid} L {xl} {y2-9}" fill="none" stroke="#3B4C68" stroke-width="2" stroke-linecap="round"/>')
            s.append(f'<path d="M {xl} {y2} l -6.5 -11 l 13 0 z" fill="#3B4C68"/>')

    ny = row_y[-1] + row_h + 62
    s.append(text(margin, ny, "Also in this pack", 13, "#4E607C", 600, spacing="0.6"))
    nx = margin + 160
    for k, colname in notes:
        col = C[colname]
        fs = 12.5
        pw = len(k) * fs * 0.58 + 24
        s.append(f'<rect x="{nx}" y="{ny-18}" width="{pw:.0f}" height="26" rx="13" fill="{col}" fill-opacity="0.08" stroke="{col}" stroke-opacity="0.28"/>')
        s.append(text(nx + 12, ny, k, fs, "#B9C8DC", 500))
        nx += pw + 9

    s.append("</svg>")
    return "\n".join(s)


def pipeline_3d():
    rows = [
        ("track A · splat PLY in, textured mesh out", [
            ("JarJarLoadSplatPly", "load .ply / .splat / .spz", "3D-Splat"),
            ("JarJarSplatToMesh", "reconstruct + bake texture", "3D-Splat"),
            ("JarJarUnirig", "auto-rig the mesh", "Rig"),
            ("JarJarSaveGLB", "write .glb", "3D-Mesh"),
        ]),
        ("track B · existing mesh in, image out", [
            ("JarJarLoadMesh", "load mesh or splat", "3D-Mesh"),
            ("JarJarOrientMesh", "rotate X / Y / Z", "3D-Mesh"),
            ("JarJarUVUnwrap", "Blender smart UV", "3D-Mesh"),
            ("JarJarMeshRenderImage", "mesh to IMAGE", "3D-Mesh"),
            ("JarJarSaveImage", "save PNGs", "IO"),
        ]),
    ]
    notes = [
        ("JarJarSplatFillLight", "3D-Splat"),
        ("JarJarUpscaleSplatsAdaptive", "3D-Splat"),
        ("JarJarSplatAnchorTexture", "3D-Splat"),
        ("JarJarPreviewMeshImage", "3D-Mesh"),
        ("JarJarSplatToFilePath", "3D-Splat"),
    ]
    return pipeline(
        "3D pipelines",
        "Clean up the splats, reconstruct a textured mesh, rig it, then export. Or render an existing mesh to an image.",
        rows,
        notes,
        connect=False,
    )


def pipeline_image():
    rows = [
        ("1 · one sheet in, sprites out", [
            ("JarJarLoadImagesFromFolder", "load sorted batch", "IO"),
            ("JarJarAutoSegmentImage", "cut sprites + masks", "Segment"),
            ("JarJarRemoveBackground", "alpha from dark px", "Image"),
            ("JarJarPixelizeImage", "pixel-sprite scale", "Image"),
            ("JarJarPaletteReduce", "N-colour palette", "Image"),
        ]),
        ("2 · sprite FX, then the 9-slice tile", [
            ("JarJarDither", "ordered dither", "Image"),
            ("JarJarOutline", "edge outline", "Image"),
            ("JarJarMakeShadow", "auto-cropped shadow", "Image"),
            ("JarJar9SliceViewer", "nine-thirds tiling", "Image"),
            ("JarJarSaveImage", "write PNGs", "IO"),
        ]),
    ]
    notes = [
        ("JarJarResizeImage", "Image"),
        ("JarJarTileImage", "Image"),
        ("JarJarCompareImages", "Image"),
        ("JarJarIntToString", "Image"),
        ("JarJarLoadImageByIndex", "IO"),
    ]
    return pipeline(
        "Sprite pipeline",
        "Slice a sheet into sprites, run the pixel-art FX chain, preview the 9-slice tile, save.",
        rows,
        notes,
    )


def main():
    files = {
        "banner.svg": banner(),
        "node-map.svg": node_map(),
        "pipeline-3d.svg": pipeline_3d(),
        "pipeline-image.svg": pipeline_image(),
    }
    for name, svg in files.items():
        (OUT / name).write_text(svg, encoding="utf-8", newline="\n")
        print(f"wrote {name} ({len(svg)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
