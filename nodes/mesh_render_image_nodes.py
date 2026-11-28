"""JarJarMeshRenderImage - render a TRIMESH to a ComfyUI IMAGE.

Why: the 3D viewport nodes (Preview Mesh) emit runtime UI state, so the model
disappears from the widget on reload/restart. This node rasterises the mesh into
an ordinary IMAGE tensor instead, which flows through Preview Image / Save Image
and therefore survives in history like any other result.

Renderer: orthographic, z-buffered, backface-culled triangle rasteriser in numpy.
Samples the material's base colour texture when the mesh has one (uv + image),
otherwise falls back to per-vertex colours. Lambert shading with a fixed camera
key light, two-sided so inward-facing geometry is still visible.
"""

import numpy as np
import torch
import trimesh
from comfy_api.latest import IO

_BACKGROUNDS = ("dark", "grey", "white")
_CLEAR = {
    "dark": (0.05, 0.05, 0.06),
    "grey": (0.32, 0.32, 0.34),
    "white": (0.94, 0.94, 0.95),
}


def _as_trimesh(mesh):
    """Accept a Trimesh, a Scene, or anything with vertices/faces."""
    if isinstance(mesh, trimesh.Scene):
        geoms = [g for g in mesh.geometry.values() if getattr(g, "faces", None) is not None]
        if not geoms:
            raise ValueError("JarJarMeshRenderImage: scene contains no mesh geometry.")
        if len(geoms) > 1:
            return trimesh.util.concatenate(geoms)
        return geoms[0]
    return mesh


def _material_sources(m):
    """-> (uv, texture_rgb_float, vertex_colors_float). Texture path preferred."""
    uv = None
    tex = None
    vis = getattr(m, "visual", None)
    kind = getattr(vis, "kind", "") if vis is not None else ""
    if kind == "texture" and getattr(vis, "uv", None) is not None:
        mat = getattr(vis, "material", None)
        img = None
        if mat is not None:
            img = getattr(mat, "baseColorTexture", None)
            if img is None:
                img = getattr(mat, "image", None)
        if img is not None:
            if hasattr(img, "convert"):
                img = img.convert("RGB")
            arr = np.asarray(img, dtype=np.float32)
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            uv = np.asarray(vis.uv, dtype=np.float64)[:, :2]
            tex = arr[:, :, :3] / 255.0
    vc = None
    try:
        raw = getattr(vis, "vertex_colors", None)
        if raw is not None and len(raw) == len(getattr(m, "vertices", [])):
            raw = np.asarray(raw)
            if raw.shape[1] >= 3:
                vc = raw[:, :3].astype(np.float32) / 255.0
    except Exception:
        vc = None
    return uv, tex, vc


def _rotation(yaw_deg, pitch_deg):
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(y), 0.0, np.sin(y)],
                   [0.0, 1.0, 0.0],
                   [-np.sin(y), 0.0, np.cos(y)]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0],
                   [0.0, np.cos(p), -np.sin(p)],
                   [0.0, np.sin(p), np.cos(p)]], dtype=np.float64)
    return Rx @ Ry


def render_mesh(m, width, height, yaw_deg, pitch_deg, zoom, background,
                shading, flip_texture_v, ambient, supersample=2):
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    if len(F) == 0:
        raise ValueError("JarJarMeshRenderImage: mesh has no faces (point cloud only).")

    uv, tex, vc = _material_sources(m)

    # centred, camera-space projection (orthographic)
    ctr = (V.max(0) + V.min(0)) / 2.0
    P = (V - ctr) @ _rotation(yaw_deg, pitch_deg).T
    span = float(np.abs(P[:, :2]).max()) * 2.0 * 1.08
    if span <= 0:
        raise ValueError("JarJarMeshRenderImage: mesh has zero size.")
    ss = max(1, int(supersample))
    rw, rh = int(width) * ss, int(height) * ss          # render resolution
    sc = (min(rw, rh) * float(zoom)) / span
    sx = P[:, 0] * sc + rw / 2.0
    sy = -P[:, 1] * sc + rh / 2.0

    tri = np.stack([np.stack([sx[F[:, i]], sy[F[:, i]], P[F[:, i], 2]], axis=1)
                    for i in range(3)], axis=1)

    area = ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1])
            - (tri[:, 1, 1] - tri[:, 0, 1]) * (tri[:, 2, 0] - tri[:, 0, 0]))
    keep = np.abs(area) > 1e-12
    if not keep.any():
        raise ValueError("JarJarMeshRenderImage: all triangles degenerate on screen.")
    tri, area, F_used = tri[keep], area[keep], F[keep]

    # camera-space face normals, two-sided lighting
    e1 = P[F_used[:, 1]] - P[F_used[:, 0]]
    e2 = P[F_used[:, 2]] - P[F_used[:, 0]]
    nrm = np.cross(e1, e2)
    nlen = np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)
    nrm /= nlen[:, None]
    if shading:
        light = np.array([0.35, 0.55, 0.75]) / np.linalg.norm([0.35, 0.55, 0.75])
        lam = np.abs(nrm @ light)
        lam = np.clip(lam, 0.0, 1.0) * (1.0 - ambient) + ambient
    else:
        lam = np.ones(len(nrm), dtype=np.float64)

    depth = np.full((rh, rw), -1e18, dtype=np.float64)
    img = np.empty((rh, rw, 3), dtype=np.float32)
    img[:] = np.asarray(_CLEAR.get(background, _CLEAR["dark"]), dtype=np.float32)

    lo = np.clip(np.floor(tri[:, :, :2].min(1)).astype(np.int64), [0, 0], [rw - 1, rh - 1])
    hi = np.clip(np.ceil(tri[:, :, :2].max(1)).astype(np.int64), [0, 0], [rw - 1, rh - 1])

    tex_h, tex_w = (tex.shape[0], tex.shape[1]) if tex is not None else (0, 0)

    for t in range(len(tri)):
        x0, y0 = int(lo[t, 0]), int(lo[t, 1])
        x1, y1 = int(hi[t, 0]), int(hi[t, 1])
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        ax, ay = tri[t, 0, 0], tri[t, 0, 1]
        den = area[t]
        w0 = ((tri[t, 1, 1] - tri[t, 2, 1]) * (gx - tri[t, 2, 0])
              + (tri[t, 2, 0] - tri[t, 1, 0]) * (gy - tri[t, 2, 1])) / den
        w1 = ((tri[t, 2, 1] - tri[t, 0, 1]) * (gx - tri[t, 2, 0])
              + (tri[t, 0, 0] - tri[t, 2, 0]) * (gy - tri[t, 2, 1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        zz = w0 * tri[t, 0, 2] + w1 * tri[t, 1, 2] + w2 * tri[t, 2, 2]
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (zz > sub)
        if not upd.any():
            continue

        if tex is not None and uv is not None:
            f = F_used[t]
            u = w0 * uv[f[0], 0] + w1 * uv[f[1], 0] + w2 * uv[f[2], 0]
            v = w0 * uv[f[0], 1] + w1 * uv[f[1], 1] + w2 * uv[f[2], 1]
            u = np.clip(u, 0.0, 1.0)
            v = np.clip(1.0 - v if flip_texture_v else v, 0.0, 1.0)
            px = np.clip(np.round(u * (tex_w - 1)).astype(np.int64), 0, tex_w - 1)
            py = np.clip(np.round(v * (tex_h - 1)).astype(np.int64), 0, tex_h - 1)
            col = tex[py, px]
        elif vc is not None:
            f = F_used[t]
            col = (w0[..., None] * vc[f[0]] + w1[..., None] * vc[f[1]]
                   + w2[..., None] * vc[f[2]])
        else:
            col = np.full(gx.shape + (3,), 0.72, dtype=np.float32)

        col = col * lam[t]
        sub[upd] = zz[upd]
        img[y0:y1 + 1, x0:x1 + 1][upd] = col[upd]

    if ss > 1:
        # box filter: supersampled pixels -> one output pixel (anti-aliasing)
        img = img.reshape(int(height), ss, int(width), ss, 3).mean(axis=(1, 3))

    return np.clip(img, 0.0, 1.0)


class JarJarMeshRenderImage(IO.ComfyNode):
    """Rasterise a TRIMESH into a plain IMAGE (preview-proof, survives reloads)."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="JarJarMeshRenderImage",
            display_name="JarJar: Render Mesh Image",
            category="JarJar/3D",
            description=(
                "Render a TRIMESH to a normal IMAGE tensor: orthographic, z-buffered, "
                "backface-culled, with the mesh's baked base-colour texture (or vertex "
                "colours) and simple Lambert shading. Wire the IMAGE into Preview Image "
                "or Save Image. Unlike the 3D viewport nodes this output persists in "
                "history and redraws after a reload or server restart."
            ),
            inputs=[
                IO.Custom("TRIMESH").Input("mesh"),
                IO.Int.Input("width", default=768, min=128, max=2048, step=64),
                IO.Int.Input("height", default=768, min=128, max=2048, step=64),
                IO.Float.Input("yaw_deg", default=35.0, min=-180.0, max=180.0,
                               step=1.0,
                               tooltip="Orbit around the vertical axis (degrees)."),
                IO.Float.Input("pitch_deg", default=15.0, min=-89.0, max=89.0,
                               step=1.0,
                               tooltip="Tilt toward the top (+) or bottom (-) of the model."),
                IO.Float.Input("zoom", default=1.0, min=0.2, max=4.0, step=0.05,
                               tooltip="Framing multiplier. 1.0 fits the model with margin."),
                IO.Combo.Input("background", options=list(_BACKGROUNDS),
                               default="dark"),
                IO.Boolean.Input("shading", default=True,
                                 tooltip="Lambert shade from a fixed key light. Off = flat albedo."),
                IO.Float.Input("ambient", default=0.35, min=0.0, max=1.0, step=0.05,
                               tooltip="Floor brightness of shaded pixels."),
                IO.Boolean.Input("flip_texture_v", default=True,
                                 tooltip="Sample V flipped. ON is correct for this pack's "
                                         "baked atlases (they are stored bottom-up); turn "
                                         "it off only for materials that come out mirrored."),
                IO.Int.Input("supersample", default=2, min=1, max=4, step=1,
                             tooltip="Render at N x resolution and box-filter down: "
                                     "anti-aliases edges and texture detail. 2 = good, "
                                     "3-4 = slow. Cost scales roughly with N^2."),
            ],
            outputs=[IO.Image.Output(display_name="image")],
        )

    @classmethod
    def fingerprint_inputs(cls, mesh=None, **kwargs):
        sig = tuple(kwargs.get(k) for k in (
            "width", "height", "yaw_deg", "pitch_deg", "zoom",
            "background", "shading", "ambient", "flip_texture_v", "supersample"))
        try:
            n = len(getattr(mesh, "faces", []))
            v = len(getattr(mesh, "vertices", []))
            return (v, n) + sig
        except Exception:
            return sig

    @classmethod
    def execute(cls, mesh, width=768, height=768, yaw_deg=35.0, pitch_deg=15.0,
                zoom=1.0, background="dark", shading=True, ambient=0.35,
                flip_texture_v=True, supersample=2) -> IO.NodeOutput:
        if mesh is None:
            raise ValueError("JarJarMeshRenderImage: no mesh connected.")
        m = _as_trimesh(mesh)
        arr = render_mesh(m, int(width), int(height), float(yaw_deg), float(pitch_deg),
                          float(zoom), str(background), bool(shading),
                          bool(flip_texture_v), float(ambient), int(supersample))
        return IO.NodeOutput(torch.from_numpy(arr)[None, ...])


NODE_CLASS_MAPPINGS = {
    "JarJarMeshRenderImage": JarJarMeshRenderImage,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarMeshRenderImage": "JarJar: Render Mesh Image",
}
