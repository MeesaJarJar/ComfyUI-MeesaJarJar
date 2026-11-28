"""JarJarLoadSplatPly - Load a 3D Gaussian Splat PLY (no faces) as a textured trimesh.

Splat PLYs (e.g. from TripoSplat / SplatToFile3D / SuperSplat exports) contain only
vertices with properties x,y,z (+optional nx,ny,nz), f_dc_0/1/2 (SH base color),
opacity (pre-sigmoid logit), scale_*, rot_*. They have 0 faces, so trimesh/UniRig/
Hunyuan Paint all reject them.

This loader mirrors the SPZ path in classic_load_mesh.py:
  1) Parse PLY -> xyz + RGB (0.5 + C0*f_dc) + alpha (sigmoid(opacity)).
  2) Filter by opacity cutoff + finite positions.
  3) Poisson path (pymeshlab, screened poisson depth=9): estimate normals, reconstruct
     watertight mesh, transfer nearest-neighbor vertex_colors (opaque) via scipy cKDTree.
     Gives real faces for rigging / UV unwrap / Hunyuan Paint.
  4) Fallback: point-cloud Trimesh with 0 faces but full RGBA vertex_colors
     (previewable / GLB-exportable as points, same as the SPZ fallback).

Requires: plyfile, scipy, trimesh. Poisson path additionally requires pymeshlab.
"""

import logging
import os
from io import BytesIO

import numpy as np
import trimesh
from comfy_api.latest import io
from plyfile import PlyData
from scipy.spatial import cKDTree

log = logging.getLogger("jarjar")

_SH_C0 = 0.28209479177387814  # SH band-0 constant: DC -> base RGB

# Reconstruction modes. "poisson" is the original closed/watertight path;
# the other two keep scan holes open (no invented geometry across openings).
_RECONSTRUCTION_MODES = ("poisson", "ball_pivoting", "vcg_open")


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _signed_volume(verts, faces):
    """Signed mesh volume (>0 = outward winding). 0 faces -> 0.0."""
    if faces is None or len(faces) == 0:
        return 0.0
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces)
    return float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]],
                                  np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6.0)


def ensure_outward_winding(mesh, label="mesh"):
    """Flip face winding when the mesh is inside-out (signed volume < 0).

    pymeshlab's point-cloud normals can orient inward, which makes Poisson
    emit inward-wound faces (viewers with backface culling then show the
    interior, lit from the wrong side). Returns True if flipped.

    This does NOT require a watertight mesh: the divergence-theorem volume is
    still meaningful for a closed-ish surface with small holes, which is what
    decimation produces. The test is skipped only when the volume is too small
    relative to the bounding box to be trustworthy (a flat sheet, an open
    hemisphere, or a genuinely ambiguous shell) -- flipping those blindly would
    be worse than leaving them alone. `flip_faces` on the node remains the
    manual override for those cases.
    """
    try:
        if getattr(mesh, "faces", None) is None or len(mesh.faces) == 0:
            return False
        vol = _signed_volume(mesh.vertices, mesh.faces)
        ext = np.asarray(getattr(mesh, "extents", [0.0, 0.0, 0.0]), dtype=np.float64)
        if ext.size != 3:
            return False
        ref = float(ext[0] * ext[1] * ext[2])
        if not np.isfinite(ref) or ref <= 0.0:
            return False
        if abs(vol) < 0.01 * ref:
            log.info("%s: winding ambiguous (|volume|=%.6f vs bbox %.6f), left as-is",
                     label, abs(vol), ref)
            return False
        if vol < 0:
            mesh.faces = np.ascontiguousarray(
                np.asarray(mesh.faces)[:, ::-1])
            log.info("%s: inside-out winding detected (volume %+.6f), faces flipped",
                     label, vol)
            return True
    except Exception as e:
        log.warning("%s: winding check failed (%s)", label, e)
    return False


def _euler_matrix(rx_deg, ry_deg, rz_deg):
    """Euler rotation matrix (degrees) applied as R = Rz @ Ry @ Rx."""
    rx, ry, rz = np.radians([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _splat_arrays_from_vertex(v):
    """Vertex record array -> (xyz (N,3) float32, rgba (N,4) uint8)."""
    names = set(v.dtype.names or [])
    for req in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"):
        if req not in names:
            raise ValueError(
                "Not a gaussian-splat PLY: missing '{}' "
                "(need x,y,z,f_dc_0/1/2,opacity)".format(req)
            )

    xyz = np.stack([np.asarray(v["x"], dtype=np.float64),
                    np.asarray(v["y"], dtype=np.float64),
                    np.asarray(v["z"], dtype=np.float64)], axis=1).astype(np.float32)
    fdc = np.stack([np.asarray(v["f_dc_0"], dtype=np.float32),
                    np.asarray(v["f_dc_1"], dtype=np.float32),
                    np.asarray(v["f_dc_2"], dtype=np.float32)], axis=1)
    rgb = np.clip(0.5 + _SH_C0 * fdc, 0.0, 1.0)
    alpha = _sigmoid(np.asarray(v["opacity"], dtype=np.float32))

    rgba = np.concatenate([np.round(rgb * 255).astype(np.uint8),
                           np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8)[:, None]], axis=1)
    return xyz, rgba


def _read_splat_ply(file_path: str):
    """Read gaussian-splat PLY from disk. Returns (xyz, rgba)."""
    ply = PlyData.read(file_path)
    if "vertex" not in [e.name for e in ply.elements]:
        raise ValueError("PLY has no 'vertex' element")
    return _splat_arrays_from_vertex(ply["vertex"].data)


def _read_splat_ply_bytes(data: bytes):
    """Read gaussian-splat PLY from in-memory bytes. Returns (xyz, rgba)."""
    ply = PlyData.read(BytesIO(bytes(data)))
    if "vertex" not in [e.name for e in ply.elements]:
        raise ValueError("PLY has no 'vertex' element")
    return _splat_arrays_from_vertex(ply["vertex"].data)


def _subsample_points(xyz, rgba, max_points, seed=0):
    """Deterministic subsample of the reconstruction input. Returns (xyz, rgba)."""
    n = xyz.shape[0]
    try:
        cap = int(max_points or 0)
    except (TypeError, ValueError):
        cap = 0
    if cap > 0 and n > cap:
        rng = np.random.default_rng(seed)
        keep = rng.choice(n, size=cap, replace=False)
        xyz = xyz[keep]
        rgba = rgba[keep]
        log.info("Splat PLY reconstruction: subsampled to %d points", cap)
    return xyz, rgba


def _finish_mesh(verts, faces, tree, rgba):
    """pymeshlab output -> trimesh with nearest-neighbor splat colors. Raises if empty."""
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        raise RuntimeError("reconstruction produced an empty mesh")
    _, nn_idx = tree.query(np.asarray(verts, dtype=np.float64), k=1)
    transferred = rgba[nn_idx].copy()
    transferred[:, 3] = 255  # solid mesh surface
    mesh = trimesh.Trimesh(vertices=verts, faces=faces,
                           vertex_colors=transferred, process=True)
    try:
        mask = mesh.nondegenerate_faces()
        if not mask.all():
            mesh.update_faces(mask)
        mask = mesh.unique_faces()
        if not mask.all():
            mesh.update_faces(mask)
    except Exception:
        pass
    return mesh


def _poisson_via_pymeshlab(xyz, rgba, depth=9, max_points=100000, seed=0,
                           max_faces=80000, preclean=False,
                           samples_per_node=1.5, point_weight=4.0):
    """Reconstruct watertight mesh with pymeshlab. Returns trimesh or raises.

    max_faces caps the pre-decimation Poisson mesh: only simplified when the
    reconstruction exceeds it, and then simplified down to exactly max_faces.
    Pass 0 (or None) to keep the full-resolution Poisson mesh, letting the
    caller's own decimation step decide the final face count.
    """
    import pymeshlab

    xyz, rgba = _subsample_points(xyz, rgba, max_points, seed)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(xyz, dtype=np.float64)))

    ms.compute_normal_for_point_clouds(k=20)
    ms.generate_surface_reconstruction_screened_poisson(
        depth=int(depth),
        preclean=bool(preclean),
        samplespernode=float(samples_per_node),
        pointweight=float(point_weight),
    )

    pm = ms.current_mesh()
    verts = np.asarray(pm.vertex_matrix(), dtype=np.float32)
    faces = np.asarray(pm.face_matrix(), dtype=np.int64)
    if verts.shape[0] == 0 or faces.shape[0] == 0:
        raise RuntimeError("Poisson produced an empty mesh")

    tree = cKDTree(np.asarray(xyz, dtype=np.float64))

    try:
        face_cap = int(max_faces or 0)
    except (TypeError, ValueError):
        face_cap = 0
    if face_cap > 0 and len(faces) > face_cap:
        log.info("Splat PLY poisson simplifying %d -> %d tris", len(faces), face_cap)
        ms2 = pymeshlab.MeshSet()
        ms2.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(verts, dtype=np.float64),
                                    face_matrix=np.asarray(faces, dtype=np.int32)))
        ms2.meshing_decimation_quadric_edge_collapse(targetfacenum=face_cap)
        sm = ms2.current_mesh()
        verts = np.asarray(sm.vertex_matrix(), dtype=np.float32)
        faces = np.asarray(sm.face_matrix(), dtype=np.int64)

    return _finish_mesh(verts, faces, tree, rgba)


def _open_surface_via_pymeshlab(xyz, rgba, mode, max_points=100000, seed=0):
    """Open-surface reconstruction (ball pivoting / VCG) with pymeshlab.

    Both filters need per-vertex normals, estimated on the point cloud first.
    Returns trimesh or raises; callers fall back to Poisson on failure.
    """
    import pymeshlab

    xyz, rgba = _subsample_points(xyz, rgba, max_points, seed)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(xyz, dtype=np.float64)))
    ms.compute_normal_for_point_clouds(k=20)

    if mode == "ball_pivoting":
        # ballradius=0 -> MeshLab auto-estimates it from the point spacing.
        ms.generate_surface_reconstruction_ball_pivoting(
            ballradius=pymeshlab.PureValue(0.0),
            clustering=20.0,
            creasethr=90.0,
            deletefaces=True,
        )
    elif mode == "vcg_open":
        # mergecolor=True enables vertex splatting (VertSplatFlag): the only
        # rasterization path that works on a face-less point cloud. Without it
        # VCG rasterizes 0 faces and returns an empty mesh.
        ms.generate_surface_reconstruction_vcg(
            voxsize=pymeshlab.PercentageValue(1.0),
            openresult=True,
            mergecolor=True,
            normalsmooth=3,
        )
    else:
        raise ValueError("unknown open reconstruction mode {!r}".format(mode))

    pm = ms.current_mesh()
    verts = np.asarray(pm.vertex_matrix(), dtype=np.float32)
    faces = np.asarray(pm.face_matrix(), dtype=np.int64)
    if verts.shape[0] == 0 or faces.shape[0] < 100:
        raise RuntimeError("{} produced {} faces".format(mode, len(faces)))

    tree = cKDTree(np.asarray(xyz, dtype=np.float64))
    return _finish_mesh(verts, faces, tree, rgba)


def _mesh_from_splat_arrays(xyz, rgba, label, file_path="", file_name="",
                              opacity_cutoff=0.05, poisson_depth=9,
                              max_points=100000,
                              rotate_x=0.0, rotate_y=0.0, rotate_z=0.0,
                              max_faces=80000, reconstruction="poisson",
                              poisson_preclean=False,
                              poisson_samples_per_node=1.5,
                              poisson_point_weight=4.0):
    """Shared filter -> reconstruction -> fallback core. Returns (mesh, error)."""
    n_orig = xyz.shape[0]
    alpha = rgba[:, 3].astype(np.float32) / 255.0
    valid = np.isfinite(xyz).all(axis=1) & (alpha > float(opacity_cutoff))
    xyz = xyz[valid]
    rgba = rgba[valid]
    n = xyz.shape[0]
    log.info("Splat PLY %s: %d / %d gaussians kept (opacity>%.3f)",
             label, n, n_orig, opacity_cutoff)
    if n == 0:
        return None, "Splat PLY has no visible gaussians after opacity filter"
    if rotate_x or rotate_y or rotate_z:
        R = _euler_matrix(float(rotate_x), float(rotate_y), float(rotate_z))
        xyz = (np.asarray(xyz, dtype=np.float64) @ R.T).astype(np.float32)
        log.info("Splat PLY rotated: rx=%.1f ry=%.1f rz=%.1f deg",
                 rotate_x, rotate_y, rotate_z)

    mode = str(reconstruction or "poisson").strip().lower()
    if mode not in _RECONSTRUCTION_MODES:
        log.warning("Splat PLY %s: unknown reconstruction %r, using poisson",
                    label, reconstruction)
        mode = "poisson"

    if n < 2000:
        log.info("Splat PLY: only %d points, skipping reconstruction (need 2000+)", n)
    else:
        try:
            import pymeshlab  # noqa: F401
        except ImportError:
            log.info("pymeshlab not available, splat PLY loads as point cloud")
        else:
            mesh = None
            used_mode = mode
            if mode != "poisson":
                try:
                    mesh = _open_surface_via_pymeshlab(
                        xyz, rgba, mode, max_points=max_points)
                except Exception as e:
                    log.warning("Splat PLY %s: %s reconstruction failed (%s), "
                                "falling back to poisson", label, mode, e)
            if mesh is None:
                used_mode = "poisson"
                try:
                    mesh = _poisson_via_pymeshlab(
                        xyz, rgba, depth=poisson_depth,
                        max_points=max_points,
                        max_faces=max_faces,
                        preclean=poisson_preclean,
                        samples_per_node=poisson_samples_per_node,
                        point_weight=poisson_point_weight)
                except Exception as e:
                    log.warning("Splat PLY poisson failed (%s), point-cloud fallback", e)

            if mesh is not None:
                ensure_outward_winding(mesh, label="Splat PLY {}".format(label))
                mesh.metadata["file_path"] = file_path
                mesh.metadata["file_name"] = file_name
                mesh.metadata["file_format"] = ".ply"
                mesh.metadata["splat_gaussians"] = n_orig
                mesh.metadata["splat_vertices"] = n
                mesh.metadata["reconstruction"] = used_mode
                mesh.metadata["reconstruction_requested"] = mode
                log.info("Splat PLY %s final: %d verts %d faces with vertex_colors",
                         used_mode, len(mesh.vertices), len(mesh.faces))
                return mesh, ""

    mesh = trimesh.Trimesh(vertices=np.asarray(xyz, dtype=np.float64),
                           faces=np.zeros((0, 3), dtype=np.int64),
                           vertex_colors=rgba, process=False)
    mesh.metadata["file_path"] = file_path
    mesh.metadata["file_name"] = file_name
    mesh.metadata["file_format"] = ".ply"
    mesh.metadata["splat_gaussians"] = n_orig
    mesh.metadata["splat_vertices"] = n
    mesh.metadata["is_point_cloud"] = True
    log.info("Splat PLY point-cloud fallback: %d verts 0 faces with vertex_colors",
             len(mesh.vertices))
    return mesh, ""


def load_splat_ply_as_mesh(file_path: str, opacity_cutoff=0.05,
                           poisson_depth=9, max_points=100000,
                           rotate_x=0.0, rotate_y=0.0, rotate_z=0.0,
                           max_faces=80000, reconstruction="poisson",
                           poisson_preclean=False,
                           poisson_samples_per_node=1.5,
                           poisson_point_weight=4.0):
    """Load splat PLY -> (mesh, error_message). Never raises."""
    try:
        xyz, rgba = _read_splat_ply(file_path)
    except Exception as e:
        return None, "Error reading splat PLY: {}".format(e)
    return _mesh_from_splat_arrays(
        xyz, rgba, os.path.basename(file_path),
        file_path=file_path, file_name=os.path.basename(file_path),
        opacity_cutoff=opacity_cutoff, poisson_depth=poisson_depth,
        max_points=max_points,
        rotate_x=rotate_x, rotate_y=rotate_y, rotate_z=rotate_z,
        max_faces=max_faces, reconstruction=reconstruction,
        poisson_preclean=poisson_preclean,
        poisson_samples_per_node=poisson_samples_per_node,
        poisson_point_weight=poisson_point_weight)


def load_splat_bytes_as_mesh(data: bytes, opacity_cutoff=0.05,
                             poisson_depth=9, max_points=100000,
                             rotate_x=0.0, rotate_y=0.0, rotate_z=0.0,
                             max_faces=80000, reconstruction="poisson",
                             poisson_preclean=False,
                             poisson_samples_per_node=1.5,
                             poisson_point_weight=4.0):
    """Load splat PLY from in-memory bytes -> (mesh, error_message). Never raises."""
    try:
        xyz, rgba = _read_splat_ply_bytes(data)
    except Exception as e:
        return None, "Error reading splat PLY bytes: {}".format(e)
    return _mesh_from_splat_arrays(
        xyz, rgba, "model_3d",
        file_path="", file_name="model_3d",
        opacity_cutoff=opacity_cutoff, poisson_depth=poisson_depth,
        max_points=max_points,
        rotate_x=rotate_x, rotate_y=rotate_y, rotate_z=rotate_z,
        max_faces=max_faces, reconstruction=reconstruction,
        poisson_preclean=poisson_preclean,
        poisson_samples_per_node=poisson_samples_per_node,
        poisson_point_weight=poisson_point_weight)


def _mm():
    import comfy.model_management
    return comfy.model_management


class JarJarLoadSplatPly(io.ComfyNode):
    """Load a 3D Gaussian Splat PLY (0 faces) as a textured mesh.

    Give the full path to a splat PLY (x,y,z,f_dc_*,opacity,scale_*,rot_*).
    Reconstructs a mesh (pymeshlab) that keeps the splat colors as vertex_colors,
    with faces for rigging / UV unwrap / Hunyuan Paint. `reconstruction` picks
    poisson (closed, watertight, poisson_max_faces cap), ball_pivoting or
    vcg_open (both keep the scan holes open). rotate_x/y/z (degrees,
    R = Rz @ Ry @ Rx) fix orientation up front, applied to the points before
    meshing so faces, normals and colors all agree. Without enough points (or if
    reconstruction fails) it returns a colored point cloud Trimesh instead.
    Outputs TRIMESH compatible with UniRig nodes.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JarJarLoadSplatPly",
            display_name="JarJar: Load Splat PLY as Mesh",
            category="JarJar/3D",
            description=(
                "Load a 3D Gaussian Splat PLY (points only, no faces) and convert it "
                "to a textured mesh. Base color comes from f_dc (SH DC), alpha from "
                "sigmoid(opacity). rotate_x/y/z fix orientation before meshing. "
                "reconstruction=poisson builds a closed watertight surface; "
                "ball_pivoting / vcg_open keep the scan's holes open instead. Colors "
                "are preserved as vertex_colors; on failure it falls back to a "
                "colored point cloud."
            ),
            inputs=[
                io.String.Input(
                    "file_path",
                    default="",
                    multiline=False,
                    tooltip="Absolute path to the splat PLY, e.g. C:\\path\\to\\model.ply",
                ),
                io.Float.Input(
                    "opacity_cutoff",
                    default=0.05,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Drop gaussians with sigmoid(opacity) below this (0-1).",
                ),
                io.Int.Input(
                    "poisson_depth",
                    default=9,
                    min=6,
                    max=12,
                    step=1,
                    tooltip="Poisson reconstruction depth. Higher = more detail, slower.",
                ),
                io.Int.Input(
                    "max_points",
                    default=100000,
                    min=2000,
                    max=500000,
                    step=1000,
                    tooltip="Subsample limit for Poisson input (deterministic seed 0).",
                ),
                io.Float.Input(
                    "rotate_x",
                    default=0.0,
                    min=-180.0,
                    max=180.0,
                    step=1.0,
                    tooltip="Rotate degrees about X, applied to points before meshing. Order: Rz @ Ry @ Rx.",
                ),
                io.Float.Input(
                    "rotate_y",
                    default=0.0,
                    min=-180.0,
                    max=180.0,
                    step=1.0,
                    tooltip="Rotate degrees about Y, applied to points before meshing. Order: Rz @ Ry @ Rx.",
                ),
                io.Float.Input(
                    "rotate_z",
                    default=0.0,
                    min=-180.0,
                    max=180.0,
                    step=1.0,
                    tooltip="Rotate degrees about Z, applied to points before meshing. Order: Rz @ Ry @ Rx.",
                ),
                io.Int.Input(
                    "poisson_max_faces",
                    default=80000,
                    min=0,
                    max=4000000,
                    step=1000,
                    tooltip="Cap on the Poisson mesh before any later decimation. "
                            "0 = uncapped (keep full depth resolution).",
                ),
                # NOTE: appended after poisson_max_faces on purpose. Saved
                # workflows map widget values positionally, so new widgets may
                # only ever be added at the end.
                io.Combo.Input(
                    "reconstruction",
                    options=list(_RECONSTRUCTION_MODES),
                    default="poisson",
                    tooltip="poisson: closed watertight surface (fills holes). "
                            "ball_pivoting / vcg_open: open surface that keeps the "
                            "scan's real holes (no invented geometry).",
                ),
                io.Boolean.Input(
                    "poisson_preclean",
                    default=False,
                    tooltip="Poisson only: pre-clean spurious low-density points "
                            "(pymeshlab preclean). Off = original behaviour.",
                ),
                io.Float.Input(
                    "poisson_samples_per_node",
                    default=1.5,
                    min=0.1,
                    max=10.0,
                    step=0.1,
                    tooltip="Poisson only: samples per octree node (pymeshlab "
                            "samplespernode, 1.5 = default). Higher = more detail/noise.",
                ),
                io.Float.Input(
                    "poisson_point_weight",
                    default=4.0,
                    min=0.1,
                    max=20.0,
                    step=0.1,
                    tooltip="Poisson only: interpolation weight of the samples "
                            "(pymeshlab pointweight, 4.0 = default). Higher = "
                            "surface hugs the points more closely.",
                ),
            ],
            outputs=[
                io.Custom("TRIMESH").Output(display_name="mesh"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        file_path = (kwargs.get("file_path") or "").strip()
        if file_path and os.path.exists(file_path):
            return (os.path.getmtime(file_path), kwargs.get("opacity_cutoff"),
                    kwargs.get("poisson_depth"), kwargs.get("max_points"),
                    kwargs.get("rotate_x"), kwargs.get("rotate_y"),
                    kwargs.get("rotate_z"), kwargs.get("poisson_max_faces"),
                    kwargs.get("reconstruction"),
                    kwargs.get("poisson_preclean"),
                    kwargs.get("poisson_samples_per_node"),
                    kwargs.get("poisson_point_weight"))
        return file_path

    @classmethod
    def execute(cls, file_path, opacity_cutoff=0.05, poisson_depth=9, max_points=100000,
                rotate_x=0.0, rotate_y=0.0, rotate_z=0.0, poisson_max_faces=80000,
                reconstruction="poisson", poisson_preclean=False,
                poisson_samples_per_node=1.5, poisson_point_weight=4.0):
        file_path = (file_path or "").strip()
        if not file_path:
            raise ValueError("File path cannot be empty. Provide the full absolute path to a splat PLY file.")
        if (file_path.startswith('"') and file_path.endswith('"')) or \
           (file_path.startswith("'") and file_path.endswith("'")):
            file_path = file_path[1:-1].strip()
        if not os.path.exists(file_path):
            raise ValueError("File not found: {}".format(file_path))
        if os.path.splitext(file_path)[1].lower() != ".ply":
            raise ValueError("JarJarLoadSplatPly needs a .ply splat file, got: {}".format(file_path))

        _mm().throw_exception_if_processing_interrupted()

        mesh, error = load_splat_ply_as_mesh(
            file_path,
            opacity_cutoff=float(opacity_cutoff),
            poisson_depth=int(poisson_depth),
            max_points=int(max_points),
            rotate_x=float(rotate_x),
            rotate_y=float(rotate_y),
            rotate_z=float(rotate_z),
            max_faces=int(poisson_max_faces),
            reconstruction=reconstruction,
            poisson_preclean=bool(poisson_preclean),
            poisson_samples_per_node=float(poisson_samples_per_node),
            poisson_point_weight=float(poisson_point_weight),
        )
        if mesh is None:
            raise ValueError("Failed to load splat PLY: {}".format(error))

        try:
            n_faces = len(getattr(mesh, "faces", []))
        except Exception:
            n_faces = 0
        log.info("Loaded splat PLY: %s vertices, %s faces", len(mesh.vertices), n_faces)

        return io.NodeOutput(mesh)


NODE_CLASS_MAPPINGS = {
    "JarJarLoadSplatPly": JarJarLoadSplatPly,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "JarJarLoadSplatPly": "JarJar: Load Splat PLY as Mesh",
}
