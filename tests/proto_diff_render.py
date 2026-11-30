#!/usr/bin/env python
"""Feasibility prototype: differentiable gaussian fitting for a splat region editor.

Independent experiment. Nothing outside this file is modified; the core renderer in
`comfy_extras/nodes_gaussian_splat.py` is *vendored at runtime*: `inspect.getsource` pulls the
function source, a short list of string replacements makes it autograd-safe, and the patched
source is `exec`'d into a namespace copied from the core module.

Stages
  fwd   : render the chest at 512 with core + patched renderer, compare bit-level agreement
  fix   : single-fix reversion ablation -- proves which in-place ops actually block backward
  grad  : autograd vs central finite differences on 50 splats (xyz / scale / opacity / rgb)
  fit   : damage a compact front-lock subset, refit it against the original render

Run with the ComfyUI embedded interpreter:
  D:\\ComfyUIPortable\\python_embeded\\python.exe tests\\proto_diff_render.py
  ... --stage all --res 512 --steps 120
  ... --stage fit --res 256 --steps 60 --tag 256

Outputs (PNGs + JSON) go to D:\\ComfyUIPortable\\ComfyUI\\output\\splat_region_proto.
"""

import argparse
import inspect
import json
import math
import os
import sys
import textwrap
import time

COMFY_ROOT = r"D:\ComfyUIPortable\ComfyUI"
PLY_PATH = r"D:\ComfyUIPortable\ComfyUI\output\3d\ComfyUI_TripoSplat_00001_.ply"
OUT_DIR = r"D:\ComfyUIPortable\ComfyUI\output\splat_region_proto"

if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.model_management
from comfy_extras import nodes_gaussian_splat as core

DEVICE = comfy.model_management.get_torch_device()
C0 = core._C0

# --------------------------------------------------------------------------------------------------
# Patched renderer
# --------------------------------------------------------------------------------------------------

# (label, old, new). Every `old` must occur exactly once in the dedented source.
RENDER_FIXES = [
    # ---- inner `splat()` kernel: in-place addcmul_/clamp_ on tensors that feed the exponent ----
    ("splat_ortho_inx",
     "            inx = torch.addcmul(b02 * rz, a00, rx).addcmul_(b01, ry)          # a00 rx + b01 ry + b02 rz",
     "            inx = torch.addcmul(torch.addcmul(b02 * rz, a00, rx), b01, ry)  # a00 rx + b01 ry + b02 rz"),
    ("splat_ortho_rsr",
     "            rSr = torch.addcmul(a22rz * rz, rx, inx).addcmul_(ry, torch.addcmul(b12 * rz, a11, ry))",
     "            rSr = torch.addcmul(torch.addcmul(a22rz * rz, rx, inx), ry, torch.addcmul(b12 * rz, a11, ry))"),
    ("splat_ortho_dsr",
     "            dsr = torch.addcmul(a22rz, c02, rx).addcmul_(c12, ry)",
     "            dsr = torch.addcmul(torch.addcmul(a22rz, c02, rx), c12, ry)"),
    ("splat_ortho_q",
     "            q = torch.addcdiv(rSr, dsr * dsr, a22.clamp_min(1e-12), value=-1).clamp_min_(0)",
     "            q = torch.addcdiv(rSr, dsr * dsr, a22.clamp_min(1e-12), value=-1).clamp_min(0)"),
    ("splat_persp_dsid_dy",
     "            dsid = dsid.addcmul_(dy, torch.addcmul(b12, a11, dy))             # + dy*(a11 dy + b12)",
     "            dsid = torch.addcmul(dsid, dy, torch.addcmul(b12, a11, dy))     # + dy*(a11 dy + b12)"),
    ("splat_persp_dsid_dxdy",
     "            dsid = dsid.addcmul_(b01 * dx, dy)                               # + (2 s01) dx dy",
     "            dsid = torch.addcmul(dsid, b01 * dx, dy)                        # + (2 s01) dx dy"),
    ("splat_persp_dsimu",
     "            dsimu = torch.addcmul(su2, dx, su0).addcmul_(dy, su1)",
     "            dsimu = torch.addcmul(torch.addcmul(su2, dx, su0), dy, su1)"),
    ("splat_persp_q",
     "            q = torch.addcdiv(mus, dsimu * dsimu, dsid.clamp_min(1e-12), value=-1).clamp_min_(0)",
     "            q = torch.addcdiv(mus, dsimu * dsimu, dsid.clamp_min(1e-12), value=-1).clamp_min(0)"),
    ("alpha_clamp",
     "        alpha = (opa * torch.exp(-0.5 * q) * valid).clamp_(0, 0.999)",
     "        alpha = (opa * torch.exp(-0.5 * q) * valid).clamp(0, 0.999)"),
    # ---- per-slab accumulators: reused buffers are the hard blocker (zero_ + index_add_ in a loop) ----
    ("slab_buffer_reset",
     "        a_buf.zero_()\n"
     "        tau_buf.zero_()\n"
     "        crgb.zero_()\n"
     "        if sharp:\n"
     "            wbuf.zero_()\n"
     "        if need_depth:\n"
     "            zslab.zero_()\n"
     "        if need_normal:\n"
     "            nslab.zero_()\n",
     "        a_buf = torch.zeros((flat,), device=dev)\n"
     "        tau_buf = torch.zeros((flat,), device=dev)\n"
     "        crgb = torch.zeros((flat, 3), device=dev)\n"
     "        if sharp:\n"
     "            wbuf = torch.zeros((flat,), device=dev)\n"
     "        if need_depth:\n"
     "            zslab = torch.zeros((flat,), device=dev)\n"
     "        if need_normal:\n"
     "            nslab = torch.zeros((flat, 3), device=dev)\n"),
    ("index_add_a", "                a_buf.index_add_(0, idx, af)",
     "                a_buf = a_buf.index_add(0, idx, af)"),
    ("index_add_tau", "                tau_buf.index_add_(0, idx, (-torch.log1p(-alpha)).reshape(-1))",
     "                tau_buf = tau_buf.index_add(0, idx, (-torch.log1p(-alpha)).reshape(-1))"),
    ("index_add_crgb", "                crgb.index_add_(0, idx, (apw[:, :, None] * rgb[lo:hi, None, :]).reshape(-1, 3))",
     "                crgb = crgb.index_add(0, idx, (apw[:, :, None] * rgb[lo:hi, None, :]).reshape(-1, 3))"),
    ("index_add_wbuf", "                    wbuf.index_add_(0, idx, apw.reshape(-1))",
     "                    wbuf = wbuf.index_add(0, idx, apw.reshape(-1))"),
    ("index_add_zslab", "                    zslab.index_add_(0, idx, (alpha * zc_o[lo:hi, None]).reshape(-1))",
     "                    zslab = zslab.index_add(0, idx, (alpha * zc_o[lo:hi, None]).reshape(-1))"),
    ("index_add_nslab",
     "                    nslab.index_add_(0, idx, (alpha[:, :, None] * nrm_o[lo:hi, None, :]).reshape(-1, 3))",
     "                    nslab = nslab.index_add(0, idx, (alpha[:, :, None] * nrm_o[lo:hi, None, :]).reshape(-1, 3))"),
    # ---- slab compositing / final image ----
    ("cacc_addcmul",
     "        cacc.addcmul_(front[:, None], crgb / denom.clamp_min(1e-8)[:, None])  # cacc += front * (crgb/denom)",
     "        cacc = torch.addcmul(cacc, front[:, None], crgb / denom.clamp_min(1e-8)[:, None])  # cacc += front * (crgb/denom)"),
    ("dacc_addcmul", "                dacc.addcmul_(front, zslab / ainv)",
     "                dacc = torch.addcmul(dacc, front, zslab / ainv)"),
    ("nacc_addcmul", "                nacc.addcmul_(front[:, None], nslab / ainv[:, None])",
     "                nacc = torch.addcmul(nacc, front[:, None], nslab / ainv[:, None])"),
    ("trans_mul", "        trans.mul_(1 - slab_a)", "        trans = trans * (1 - slab_a)"),
    ("img_addcmul", "        img = img.addcmul_(trans.reshape(height, width, 1), bg_comp)",
     "        img = torch.addcmul(img, trans.reshape(height, width, 1), bg_comp)"),
]

L2S_FIX = ("linear_to_srgb_eps",
           "c.clamp_min(0) ** (1 / 2.4)",
           "c.clamp_min(1e-12) ** (1 / 2.4)")

# Optional precision fix: the inverse-covariance precompute produces terms of order 1/sigma^2
# (~1e6 here) whose difference is q (~1). float32 leaves ~0.06 absolute error in q, which makes
# sub-0.1 px position derivatives meaningless. Computing si/simu/musimu and the kernel quadratic
# form in float64 restores finite-difference agreement down to h=1e-7 (see the grad stage).
F64_FIXES = [
    ("    si = torch.linalg.inv(cam_cov)",
     "    si = torch.linalg.inv(cam_cov.double())"),
    ("    simu = (si @ mu[:, :, None])[:, :, 0]  # (N,3)",
     "    simu = (si @ mu.double()[:, :, None])[:, :, 0]  # (N,3)"),
    ("    musimu = (mu * simu).sum(-1)           # (N,)",
     "    musimu = (mu.double() * simu).sum(-1)           # (N,)"),
    ("""            su0, su1, su2, mus = cols[9:]
            dx, dy = (px - cx0) / f, (py - cy0) / f""",
     """            su0, su1, su2, mus = (c.double() for c in cols[9:])
            dx, dy = (px.double() - cx0) / f, (py.double() - cy0) / f"""),
    ("""        cxr_, cyr_, a00, a11, a22, b01, b02, b12, opa = cols[:9]   # a* = Si components; b* = 2 * cross terms""",
     """        cxr_, cyr_ = cols[0], cols[1]
        a00, a11, a22, b01, b02, b12, opa = (c.double() for c in cols[2:9])"""),
    ("""        alpha = (opa * torch.exp(-0.5 * q) * valid).clamp(0, 0.999)""",
     """        alpha = (opa * torch.exp(-0.5 * q) * valid).clamp(0, 0.999).float()"""),
]


def build_patched(skip=(), f64=False):
    """Vendor `_linear_to_srgb` + `_render_gaussian` with the autograd-safe rewrites.

    `skip` is a set of fix labels to leave unapplied (used by the ablation stage).
    `f64` additionally computes the inverse-covariance precompute + kernel in float64.
    Returns (render_fn, applied_labels, source_text).
    """
    skip = set(skip)
    ns = dict(core.__dict__)

    src = textwrap.dedent(inspect.getsource(core._linear_to_srgb))
    label, old, new = L2S_FIX
    if label not in skip:
        assert src.count(old) == 1, "linear_to_srgb anchor not found"
        src = src.replace(old, new)
    exec(src, ns)
    assert "render_ns_srgb" not in ns

    src = textwrap.dedent(inspect.getsource(core._render_gaussian))
    applied = [] if label in skip else [label]
    for label, old, new in RENDER_FIXES:
        if label in skip:
            continue
        if src.count(old) != 1:
            raise RuntimeError(f"fix {label!r}: anchor found {src.count(old)} times")
        src = src.replace(old, new)
        applied.append(label)

    if f64:
        for old, new in F64_FIXES:
            if src.count(old) != 1:
                raise RuntimeError(f"f64 anchor not found: {old[:60]!r}")
            src = src.replace(old, new)
        applied.append("f64_exponent")

    exec(src, ns)
    fn = ns["_render_gaussian"]
    return fn, applied, src


def check_patched_source(src):
    """Hard sanity checks on the vendored text."""
    bad = [p for p in ("addcmul_", "index_add_", ".mul_(", ".zero_()") if p in src]
    assert not bad, f"in-place ops survived patching: {bad}"
    assert "clamp_(" in src  # only the two integer `blevel` / `slab_id` clamps remain
    return True


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def to_img(t):
    a = t.detach().float().clamp(0, 1).cpu().numpy()
    return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))


def save_png(t, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    to_img(t).save(path)
    return path


def psnr(a, b, mask=None):
    d = (a - b).pow(2)
    if mask is not None:
        m = mask[..., None].expand_as(d)
        mse = d[m].mean()
    else:
        mse = d.mean()
    return float(-10.0 * torch.log10(mse.clamp_min(1e-12)))


def dilate(mask, k):
    m = mask[None, None].float()
    m = F.max_pool2d(m, 2 * k + 1, stride=1, padding=k)
    return (m[0, 0] > 0.5)


def ssim_kernel(window=11, sigma=1.5, channels=3):
    c = torch.arange(window, device=DEVICE, dtype=torch.float32) - (window - 1) / 2
    g = torch.exp(-(c * c) / (2 * sigma * sigma))
    g = g / g.sum()
    k = (g[:, None] * g[None, :]).expand(channels, 1, window, window)
    return k.contiguous()


def ssim(a, b, kernel, window=11):
    """a, b: (H,W,3) in [0,1] -> mean SSIM (single scale)."""
    a = a.permute(2, 0, 1)[None]
    b = b.permute(2, 0, 1)[None]
    pad = window // 2
    mu_a = F.conv2d(a, kernel, groups=3, padding=pad)
    mu_b = F.conv2d(b, kernel, groups=3, padding=pad)
    va = F.conv2d(a * a, kernel, groups=3, padding=pad) - mu_a * mu_a
    vb = F.conv2d(b * b, kernel, groups=3, padding=pad) - mu_b * mu_b
    cab = F.conv2d(a * b, kernel, groups=3, padding=pad) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2))
    return s.mean()


def jsonable(x):
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, torch.Tensor):
        return jsonable(x.detach().cpu().tolist())
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return x


# --------------------------------------------------------------------------------------------------
# data / camera
# --------------------------------------------------------------------------------------------------

def load_splats():
    raw = open(PLY_PATH, "rb").read()
    xyz, scale, rot, op, sh = core._parse_ply_gaussian(raw)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=DEVICE)
    d = dict(
        xyz=t(xyz), scale=t(scale), rot=t(rot),
        opacity=t(op).reshape(-1),
        sh_dc=t(sh[:, 0, :]),                    # (N,3) -- this asset is band-0 only
        rgb=t(np.clip(sh[:, 0, :] * C0 + 0.5, 0.0, 1.0)),
    )
    return d, sh.shape


# Camera framing the front lock (world = 3DGS with y,z negated; see `_camera_basis`).
# Subset centre (3DGS frame) ~ (0.33, 0.13, 0.0), radius 0.15.
CAM_EYE = (0.95, 0.0, 0.0)
CAM_TGT = (0.30, -0.13, 0.0)
CAM_FOV = 30.0
SUBSET_CENTER = np.array([0.33, 0.13, 0.0], np.float32)
SUBSET_RADIUS = 0.15

BG = (0.0, 0.0, 0.0)


def fit_camera():
    return core._lookat_camera_info(list(CAM_EYE), list(CAM_TGT), CAM_FOV, DEVICE)


def select_subset(d):
    dist = np.linalg.norm(d["xyz"].detach().cpu().numpy() - SUBSET_CENTER, axis=1)
    idx = torch.as_tensor(dist < SUBSET_RADIUS, device=DEVICE)
    return idx


# --------------------------------------------------------------------------------------------------
# stage: forward parity
# --------------------------------------------------------------------------------------------------

def stage_forward(d, patched, report):
    cam = core._lookat_camera_info([1.6, 0.0, 0.0], [0.0, 0.0, 0.0], 45.0, DEVICE)  # whole chest
    res = 512
    log("forward parity: full chest @ 512 (core vs patched)")
    torch.cuda.synchronize()
    t0 = time.time()
    ref, ref_cov = core._render_gaussian(d["xyz"], d["rgb"], d["opacity"], d["scale"], d["rot"],
                                         res, res, 1.0, (0.05, 0.05, 0.06), cam, 1.0)
    torch.cuda.synchronize()
    t_core = time.time() - t0

    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        got, got_cov = patched(d["xyz"], d["rgb"], d["opacity"], d["scale"], d["rot"],
                               res, res, 1.0, (0.05, 0.05, 0.06), cam, 1.0)
    torch.cuda.synchronize()
    t_patch = time.time() - t0

    full = dict(
        res=res, n=int(d["xyz"].shape[0]),
        max_abs=float((got - ref).abs().max()),
        mean_abs=float((got - ref).abs().mean()),
        psnr=psnr(got, ref),
        cov_max_abs=float((got_cov - ref_cov).abs().max()),
        sec_core=t_core, sec_patched_nograd=t_patch,
    )
    log(f"  max|d|={full['max_abs']:.3e} mean|d|={full['mean_abs']:.3e} psnr={full['psnr']:.2f} "
        f"cov|d|={full['cov_max_abs']:.3e} core={t_core:.2f}s patched={t_patch:.2f}s")

    idx = select_subset(d)
    sub = slice_tensors(d, idx)
    fcam = fit_camera()
    torch.cuda.synchronize()
    t0 = time.time()
    ref_s, _ = core._render_gaussian(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                                     res, res, 1.0, BG, fcam, 1.0)
    torch.cuda.synchronize()
    t_core_s = time.time() - t0
    with torch.no_grad():
        got_s, _ = patched(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                           res, res, 1.0, BG, fcam, 1.0)
    subrep = dict(res=res, n=int(sub["xyz"].shape[0]),
                  max_abs=float((got_s - ref_s).abs().max()),
                  mean_abs=float((got_s - ref_s).abs().mean()),
                  psnr=psnr(got_s, ref_s), sec_core=t_core_s)
    log(f"  subset({sub['xyz'].shape[0]}) @512: max|d|={subrep['max_abs']:.3e} psnr={subrep['psnr']:.2f}")
    report["forward"] = dict(full_chest=full, subset=subrep,
                             tolerance=1e-6,
                             ok=bool(full["max_abs"] < 1e-6 and subrep["max_abs"] < 1e-6))
    save_png(ref, os.path.join(OUT_DIR, "fwd_core_512.png"))
    save_png((got - ref).abs().mean(-1, keepdim=True).expand(-1, -1, 3) * 50.0,
             os.path.join(OUT_DIR, "fwd_diff_512.png"))


def slice_tensors(d, idx):
    return {k: v[idx] for k, v in d.items()}


# --------------------------------------------------------------------------------------------------
# stage: which fixes are actually required
# --------------------------------------------------------------------------------------------------

def stage_fix_ablation(d, report):
    """Revert one fix at a time; record whether forward+backward survives.

    Run twice: a single-slab fast path (50 splats -> 1 depth slab) and a multi-slab case
    (3000 splats -> 3 slabs) where the per-slab accumulator reuse actually bites.
    """
    idx = select_subset(d)
    sub = slice_tensors(d, idx)
    cam = fit_camera()
    res = 96
    g0 = torch.Generator(device=DEVICE).manual_seed(3)

    configs = [dict(name="single_slab", n=50, sharpen=1.0),
               dict(name="multi_slab", n=3000, sharpen=1.0),
               dict(name="multi_slab_sharpen2", n=3000, sharpen=2.0)]
    report["fix_ablation"] = {}
    failures = {}
    for cfg in configs:
        n, sharpen = cfg["n"], cfg["sharpen"]
        xyz = sub["xyz"][:n].clone()
        scl = sub["scale"][:n].clone()
        opa = sub["opacity"][:n].clone()
        rgb = sub["rgb"][:n].clone()
        rot = sub["rot"][:n].clone()
        W = torch.randn(res, res, 3, device=DEVICE, generator=g0)

        def run(skip):
            fn, applied, _ = build_patched(skip=skip)
            for t in (xyz, scl, opa, rgb):
                t.requires_grad_(True)
            try:
                img, _ = fn(xyz, rgb, opa, scl, rot, res, res, 1.0, BG, cam, sharpen)
                loss = (img.to(DEVICE) * W).sum()
                gs = torch.autograd.grad(loss, [xyz, scl, opa, rgb], allow_unused=False)
                nan = sum(int(torch.isnan(g).sum()) for g in gs)
                inf = sum(int(torch.isinf(g).sum()) for g in gs)
                return dict(status="ok" if nan == 0 else "nan", nan=nan, inf=inf,
                            grad_norm=[float(g.norm()) for g in gs])
            except Exception as e:  # noqa: BLE001 - we want the message
                return dict(status="raised", error=f"{type(e).__name__}: {str(e).splitlines()[0][:220]}")
            finally:
                for t in (xyz, scl, opa, rgb):
                    t.requires_grad_(False)

        res_all = {"baseline_all_fixes": run(set())}
        for label, _, _ in [L2S_FIX] + RENDER_FIXES:
            res_all["revert:" + label] = run({label})
        res_all["revert:all_inplace_accum"] = run({lbl for lbl, _, _ in RENDER_FIXES
                                                   if lbl.startswith(("index_add", "cacc", "trans", "img_"))})
        cfg_name = cfg["name"]
        report["fix_ablation"][cfg_name] = dict(n=n, sharpen=sharpen, variants=res_all)
        bad = [k for k, v in res_all.items()
               if k != "baseline_all_fixes" and k != "revert:all_inplace_accum" and v["status"] != "ok"]
        failures[cfg_name] = bad
        log(f"fix ablation [{cfg_name}] n={n} sharpen={sharpen} baseline={res_all['baseline_all_fixes']['status']}: "
            f"{len(bad)} reverts break backward")
        for k in bad:
            log(f"  {k:<34} {res_all[k]['status']:<7} {res_all[k].get('error', '')}")
    report["fix_ablation"]["required"] = failures


# --------------------------------------------------------------------------------------------------
# stage: gradient check
# --------------------------------------------------------------------------------------------------

def _fd_sweep(render_fn, sub, cam, res, grads, params, steps, bg, n_elem=16, n_dir=3, seed=11):
    """Central-difference sweep: analytic vs numeric at several step sizes.

    The rasterizer snaps splat centres to pixels and its float32 exponent carries ~0.06 absolute
    error in q, so very small steps measure rounding structure, not the derivative. The sweep makes
    that visible: the ratio converges to 1 once the step exceeds the noise scale.
    """
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    W = torch.randn(res, res, 3, generator=torch.Generator().manual_seed(seed)).double()
    p0 = {nm: p.detach() for nm, p in params.items()}
    base = {nm: p0[nm].reshape(-1).clone() for nm in p0}
    elems = {nm: torch.randint(0, base[nm].numel(), (min(n_elem, base[nm].numel()),),
                               generator=gen, device=DEVICE).tolist() for nm in p0}
    dirs = {nm: torch.randn(p0[nm].shape, device=DEVICE, generator=gen) for nm in p0}
    if "rgb" in dirs:  # zero out splats parked exactly on the [0,1] gamut edge (one-sided clamp)
        edge = (p0["rgb"] <= 0.0) | (p0["rgb"] >= 1.0)
        dirs["rgb"] = dirs["rgb"].masked_fill(edge, 0.0)
    dirs = {nm: (d / d.norm().clamp_min(1e-12)).reshape(-1) for nm, d in dirs.items()}

    def L_of(vals):
        with torch.no_grad():
            im = render_fn(vals["xyz"], vals["rgb"], vals["opacity"], vals["scale"], vals["rot"],
                           res, res, 1.0, bg, cam, 1.0)[0].to(DEVICE).double().cpu()
            return float((im * W).sum())

    def with_val(nm, vflat):
        vals = dict(sub)
        vals[nm] = vflat.reshape(p0[nm].shape)
        return vals

    rows = []
    for nm in p0:
        g = grads[nm]
        for h in steps[nm]:
            dr, er = [], []
            for k in range(n_dir):
                d = dirs[nm]
                lp = L_of(with_val(nm, base[nm] + h * d))
                lm = L_of(with_val(nm, base[nm] - h * d))
                num = (lp - lm) / (2 * h)
                ana = float((g.reshape(-1) * d).sum())
                if abs(num) > 1e-12:
                    dr.append(ana / num)
            for i in elems[nm]:
                vp, vm = base[nm].clone(), base[nm].clone()
                vp[i] += h
                vm[i] -= h
                num = (L_of(with_val(nm, vp)) - L_of(with_val(nm, vm))) / (2 * h)
                ana = float(g.reshape(-1)[i])
                if abs(num) > 1e-12:
                    er.append(ana / num)
            rows.append(dict(param=nm, h=float(h), n_dirs=len(dr), n_elems=len(er),
                             dir_ratios=dr, dir_median=float(np.median(dr)) if dr else None,
                             elem_median=float(np.median(er)) if er else None,
                             elem_max_dev=float(np.max(np.abs(np.array(er) - 1))) if er else None))
            log(f"    {nm:<8} h={h:<9.2e} dir_median={rows[-1]['dir_median']:>8.3f} "
                f"elem_median={rows[-1]['elem_median']:>8.3f} elem_maxdev={rows[-1]['elem_max_dev']:.3f}")
    return rows


def stage_grad(d, patched, report, res=256, n=50):
    """Autograd vs central differences for xyz / scale / opacity / rgb on 50 splats.

    Two renderers are probed: the shipped float32 one and a float64-exponent variant that removes
    the cancellation in q. The h-sweep shows which regime each is trustworthy in.
    """
    idx = torch.nonzero(select_subset(d)).reshape(-1)[:n]
    sub = {k: v[idx] for k, v in d.items()}
    cam = fit_camera()

    params = dict(
        xyz=sub["xyz"].clone().requires_grad_(True),
        scale=sub["scale"].clone().requires_grad_(True),
        opacity=sub["opacity"].clone().requires_grad_(True),
        rgb=sub["rgb"].clone().requires_grad_(True),
    )
    W32 = torch.randn(res, res, 3, generator=torch.Generator().manual_seed(11))
    img = patched(params["xyz"], params["rgb"], params["opacity"], params["scale"], sub["rot"],
                  res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)
    loss = (img * W32.to(DEVICE)).sum()
    order = ["xyz", "scale", "opacity", "rgb"]
    grads_list = torch.autograd.grad(loss, [params[k] for k in order])
    grads = dict(zip(order, grads_list))

    out = {"n": n, "res": res, "loss": float(loss.detach())}
    for k in order:
        g = grads[k]
        out[k] = dict(shape=list(g.shape), norm=float(g.norm()), absmax=float(g.abs().max()),
                      nan=int(torch.isnan(g).sum()), inf=int(torch.isinf(g).sum()),
                      nonzero_frac=float((g != 0).float().mean()),
                      loss_grad_ratio=float(g.norm() / g.numel() ** 0.5))
    log("  grad norms: " + "  ".join(f"{k}={out[k]['norm']:.3e}" for k in order)
        + f"  nan={sum(out[k]['nan'] for k in order)}")

    # ---- float32 sweep ----
    log("  float32 renderer, step sweep")
    steps32 = dict(xyz=[1e-6, 1e-5, 1e-4, 1e-3], scale=[1e-5, 1e-4, 1e-3, 1e-2, 5e-2],
                   opacity=[1e-5, 1e-4, 1e-3, 1e-2], rgb=[1e-5, 1e-4, 1e-3, 1e-2])
    steps32["scale"] = [s * float(sub["scale"].mean()) for s in steps32["scale"]]
    rows32 = _fd_sweep(patched, sub, cam, res, grads, params, steps32, BG)
    out["sweep_f32"] = rows32

    # ---- float64-exponent variant ----
    fn64, _, _ = build_patched(f64=True)
    with torch.no_grad():
        img64 = fn64(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                     res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)
        img32 = patched(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                        res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)
    out["f64_forward_delta"] = dict(max_abs=float((img64 - img32).abs().max()),
                                    mean_abs=float((img64 - img32).abs().mean()))
    p64 = {k: v.detach().clone().requires_grad_(True) for k, v in params.items()}
    img = fn64(p64["xyz"], p64["rgb"], p64["opacity"], p64["scale"], sub["rot"], res, res, 1.0,
               BG, cam, 1.0)[0].to(DEVICE)
    g64 = dict(zip(order, torch.autograd.grad((img * W32.to(DEVICE)).sum(),
                                              [p64[k] for k in order])))
    log("  float64-exponent renderer, step sweep")
    steps64 = dict(xyz=[1e-7, 1e-6, 1e-5, 1e-4], scale=[1e-6, 1e-5, 1e-4, 1e-3],
                   opacity=[1e-5, 1e-4, 1e-3], rgb=[1e-5, 1e-4, 1e-3])
    steps64["scale"] = [s * float(sub["scale"].mean()) for s in steps64["scale"]]
    out["sweep_f64"] = _fd_sweep(fn64, sub, cam, res, g64, p64, steps64, BG)
    out["grad_norm_f64"] = {k: float(g64[k].norm()) for k in order}

    def best(rows, nm):
        rr = [r for r in rows if r["param"] == nm and r["elem_median"] is not None]
        return min(rr, key=lambda r: abs(r["elem_median"] - 1.0))

    # structure (colour + opacity) must match at every usable step; positions only converge once
    # the step clears the float32 cancellation scale (~0.1 px), and only the f64 variant is
    # trustworthy below that.
    ok_struct = all(abs(best(rows32, nm)["elem_median"] - 1.0) < 0.05 for nm in ("opacity", "rgb"))
    ok_pos32 = abs(best(rows32, "xyz")["elem_median"] - 1.0) < 0.10
    ok64 = all(abs(best(out["sweep_f64"], nm)["elem_median"] - 1.0) < 0.02 for nm in order)
    out["ok_f32_structure"] = bool(ok_struct)
    out["ok_f32_positions_at_coarse_step"] = bool(ok_pos32)
    out["ok_f64"] = bool(ok64)
    out["ok"] = bool(ok_struct and ok_pos32 and ok64 and all(out[k]["nan"] == 0 for k in order))
    report["gradcheck"] = out
    log(f"gradcheck ok={out['ok']} (f32 structure={ok_struct}, f32 positions@coarse={ok_pos32}, "
        f"f64 all groups={ok64})")
# --------------------------------------------------------------------------------------------------
# stage: local fit
# --------------------------------------------------------------------------------------------------

def damage(sub, gen, pos_frac=0.02, scale_lo=0.7, scale_hi=1.4, dc_sigma=0.10):
    R = SUBSET_RADIUS
    dxyz = torch.randn(sub["xyz"].shape, device=DEVICE, generator=gen) * (pos_frac * R)
    fac = scale_lo + (scale_hi - scale_lo) * torch.rand(sub["scale"].shape, device=DEVICE, generator=gen)
    dscale = sub["scale"] * fac
    ddc = sub["sh_dc"] + torch.randn(sub["sh_dc"].shape, device=DEVICE, generator=gen) * dc_sigma
    drgb = (ddc * C0 + 0.5).clamp(0, 1)
    return dict(xyz=sub["xyz"] + dxyz, scale=dscale, sh_dc=ddc, rgb=drgb,
                opacity=sub["opacity"], rot=sub["rot"])


def stage_fit(d, patched, report, res=512, steps=120, ssim_weight=0.05, anchor=0.0, tag=""):
    gen = torch.Generator(device=DEVICE).manual_seed(5)
    idx = select_subset(d)
    sub = slice_tensors(d, idx)
    cam = fit_camera()

    log(f"fit: {sub['xyz'].shape[0]} splats @ {res}px, {steps} steps")
    torch.cuda.synchronize()
    ref, ref_cov = core._render_gaussian(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"],
                                         sub["rot"], res, res, 1.0, BG, cam, 1.0)
    assert ref.dtype == torch.float32

    dmg = damage(sub, gen)

    p_xyz = torch.nn.Parameter(dmg["xyz"].clone())
    p_ls = torch.nn.Parameter(torch.log(dmg["scale"].clone()))
    p_op = torch.nn.Parameter(torch.logit(dmg["opacity"].clamp(1e-4, 1 - 1e-4)))
    p_rgb = torch.nn.Parameter(torch.logit(dmg["rgb"].clamp(1e-4, 1 - 1e-4)))
    rot = sub["rot"]
    ls0 = p_ls.detach().clone()
    xyz0 = p_xyz.detach().clone()
    rgb_init = torch.sigmoid(p_rgb).detach().clone()

    lr = dict(xyz=5e-4, scale=5e-3, op=5e-3, rgb=5e-3)
    opt = torch.optim.Adam([
        dict(params=[p_xyz], lr=lr["xyz"]),
        dict(params=[p_ls], lr=lr["scale"]),
        dict(params=[p_op], lr=lr["op"]),
        dict(params=[p_rgb], lr=lr["rgb"]),
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)
    kern = ssim_kernel()

    def render_params():
        return patched(p_xyz, torch.sigmoid(p_rgb), torch.sigmoid(p_op), torch.exp(p_ls), rot,
                       res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)

    with torch.no_grad():
        before = render_params().detach().clone()

    ref = ref.to(DEVICE)
    mask = dilate(ref_cov.to(DEVICE) > 0.02, 8)

    def metrics(img):
        return dict(psnr=psnr(img, ref), psnr_masked=psnr(img, ref, mask),
                    l1=float((img - ref).abs().mean()),
                    ssim=float(ssim(img, ref, kern)))

    m_before = metrics(before)
    log(f"  before: psnr={m_before['psnr']:.2f} masked={m_before['psnr_masked']:.2f} "
        f"ssim={m_before['ssim']:.4f}")

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    curve, t_step_sum, n_timed = [], 0.0, 0
    t_start = time.time()
    for it in range(steps):
        opt.zero_grad(set_to_none=True)
        img = render_params()
        l1 = (img - ref).abs().mean()
        loss = l1
        if ssim_weight > 0:
            loss = loss + ssim_weight * (1.0 - ssim(img, ref, kern))
        loss = loss + 1e-4 * ((p_ls - ls0) ** 2).mean() + 1e-4 * (((p_xyz - xyz0) / SUBSET_RADIUS) ** 2).mean()
        if anchor > 0:  # optional parameter anchor toward the incoming values
            loss = loss + anchor * (
                ((p_ls - ls0) ** 2).mean()
                + (((p_xyz - xyz0) / SUBSET_RADIUS) ** 2).mean()
                + ((torch.sigmoid(p_rgb) - rgb_init) ** 2).mean()
            )
        torch.cuda.synchronize()
        t0 = time.time()
        loss.backward()
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        if it > 0:
            t_step_sum += time.time() - t0
            n_timed += 1
        curve.append(float(loss.detach()))
        if it == 0 or (it + 1) % max(1, steps // 10) == 0:
            log(f"  step {it + 1:3d}/{steps} loss={curve[-1]:.5f} "
                f"({(time.time() - t_start):.1f}s)")
    torch.cuda.synchronize()
    total = time.time() - t_start

    with torch.no_grad():
        after = render_params().detach().clone()
    m_after = metrics(after)
    peak_alloc = torch.cuda.max_memory_allocated() / 2 ** 20
    peak_res = torch.cuda.max_memory_reserved() / 2 ** 20

    rgb_fit = torch.sigmoid(p_rgb).detach()
    pos_err_b = (dmg["xyz"] - sub["xyz"]).norm(dim=-1)
    pos_err_a = (p_xyz.detach() - sub["xyz"]).norm(dim=-1)
    rgb_err_b = (dmg["rgb"] - sub["rgb"]).abs().mean(-1)
    rgb_err_a = (rgb_fit - sub["rgb"]).abs().mean(-1)
    ls_err_b = (torch.log(dmg["scale"]) - torch.log(sub["scale"])).abs().mean(-1)
    ls_err_a = (p_ls.detach() - torch.log(sub["scale"])).abs().mean(-1)
    clamped_ref = (sub["rgb"] <= 0.001) | (sub["rgb"] >= 0.999)
    out_of_gamut_dmg = ((dmg["rgb"] - sub["rgb"]).abs() > 0) & ((dmg["rgb"] >= 0.999) | (dmg["rgb"] <= 0.001))

    # split position drift into along-view-ray (unobservable from one view) and perpendicular
    eye_t = torch.tensor(CAM_EYE, device=DEVICE)
    tgt_t = torch.tensor(CAM_TGT, device=DEVICE)
    fwd = (tgt_t - eye_t)
    fwd = fwd / fwd.norm().clamp_min(1e-9)
    def split(delta):
        along = (delta * fwd).sum(-1)
        perp = (delta - along[:, None] * fwd).norm(dim=-1)
        return float(along.abs().mean()), float(perp.mean())
    along_b, perp_b = split(dmg["xyz"] - sub["xyz"])
    along_a, perp_a = split(p_xyz.detach() - sub["xyz"])

    log(f"  after : psnr={m_after['psnr']:.2f} masked={m_after['psnr_masked']:.2f} "
        f"ssim={m_after['ssim']:.4f}  ({total:.1f}s, {(t_step_sum / max(1, n_timed)):.3f}s/step)")
    log(f"  pos err {pos_err_b.mean().item():.5f} -> {pos_err_a.mean().item():.5f} world units "
        f"({100 * pos_err_b.mean().item() / SUBSET_RADIUS:.2f}% -> "
        f"{100 * pos_err_a.mean().item() / SUBSET_RADIUS:.2f}% of R)")
    log(f"  pos drift along-ray {along_b:.5f} -> {along_a:.5f}, perpendicular {perp_b:.5f} -> {perp_a:.5f}")
    log(f"  rgb err {rgb_err_b.mean().item():.4f} -> {rgb_err_a.mean().item():.4f}; "
        f"log-scale err {ls_err_b.mean().item():.4f} -> {ls_err_a.mean().item():.4f}")

    # held-out view: does the fitted subset still look right 12 deg off the fit camera?
    ang = math.radians(12.0)
    tgt_w = np.array([CAM_TGT[0], CAM_TGT[1], CAM_TGT[2]], np.float64)
    v = np.array(CAM_EYE, np.float64) - tgt_w
    eye2 = tgt_w + np.array([v[0] * math.cos(ang) - v[2] * math.sin(ang), v[1],
                             v[0] * math.sin(ang) + v[2] * math.cos(ang)])
    cam2 = core._lookat_camera_info(eye2.tolist(), CAM_TGT, CAM_FOV, DEVICE)
    with torch.no_grad():
        ref2, _ = core._render_gaussian(sub["xyz"], sub["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                                        res, res, 1.0, BG, cam2, 1.0)
        before2 = patched(dmg["xyz"], dmg["rgb"], dmg["opacity"], dmg["scale"], sub["rot"],
                          res, res, 1.0, BG, cam2, 1.0)[0].to(DEVICE)
        after2 = patched(p_xyz.detach(), rgb_fit, torch.sigmoid(p_op).detach(), torch.exp(p_ls).detach(),
                         rot, res, res, 1.0, BG, cam2, 1.0)[0].to(DEVICE)
    ref2 = ref2.to(DEVICE)
    novel = dict(psnr_before=psnr(before2, ref2), psnr_after=psnr(after2, ref2),
                 l1_before=float((before2 - ref2).abs().mean()),
                 l1_after=float((after2 - ref2).abs().mean()),
                 yaw_deg=12.0)
    log(f"  held-out view (+12 deg): psnr {novel['psnr_before']:.2f} -> {novel['psnr_after']:.2f} "
        f"(fit-view {m_before['psnr']:.2f} -> {m_after['psnr']:.2f})")

    # isolate the colour part: same (correct) geometry, damaged vs fitted colour
    with torch.no_grad():
        col_b = patched(sub["xyz"], dmg["rgb"], sub["opacity"], sub["scale"], sub["rot"],
                        res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)
        col_a = patched(sub["xyz"], rgb_fit, sub["opacity"], sub["scale"], sub["rot"],
                        res, res, 1.0, BG, cam, 1.0)[0].to(DEVICE)
    colour_only = dict(psnr_damaged=psnr(col_b, ref), psnr_fitted=psnr(col_a, ref))
    log(f"  colour-only (clean geometry): {colour_only['psnr_damaged']:.2f} -> "
        f"{colour_only['psnr_fitted']:.2f} dB")

    rep = dict(
        res=res, steps=steps, n=int(sub["xyz"].shape[0]), ssim_weight=ssim_weight, anchor=anchor,
        camera=dict(eye=CAM_EYE, target=CAM_TGT, fov=CAM_FOV),
        subset=dict(center=SUBSET_CENTER.tolist(), radius=SUBSET_RADIUS),
        damage=dict(pos_sigma_frac=0.02, scale_range=[0.7, 1.4], dc_sigma=0.10),
        lr=lr, seconds_total=total, seconds_per_step=t_step_sum / max(1, n_timed),
        peak_vram_mb=peak_alloc, peak_vram_reserved_mb=peak_res,
        before=m_before, after=m_after, loss_curve=curve,
        pos_err_world_before=float(pos_err_b.mean()), pos_err_world_after=float(pos_err_a.mean()),
        pos_err_frac_R_before=float(pos_err_b.mean() / SUBSET_RADIUS),
        pos_err_frac_R_after=float(pos_err_a.mean() / SUBSET_RADIUS),
        pos_drift_along_ray=dict(before=along_b, after=along_a),
        pos_drift_perpendicular=dict(before=perp_b, after=perp_a),
        novel_view=novel,
        colour_only=colour_only,
        pos_improved_frac=float((pos_err_a < pos_err_b).float().mean()),
        rgb_err_before=float(rgb_err_b.mean()), rgb_err_after=float(rgb_err_a.mean()),
        rgb_improved_frac=float((rgb_err_a < rgb_err_b).float().mean()),
        logscale_err_before=float(ls_err_b.mean()), logscale_err_after=float(ls_err_a.mean()),
        logscale_improved_frac=float((ls_err_a < ls_err_b).float().mean()),
        colour_clamp=dict(
            ref_rgb_at_gamut_edge_frac=float(clamped_ref.float().mean()),
            damaged_pushed_to_edge_frac=float(out_of_gamut_dmg.float().mean()),
            note="renderer clamps base rgb to [0,1]; DC optimised through sigmoid so the clamp is inactive",
        ),
        grad_norm_step0=None,
    )
    report["fit" + (f"_{tag}" if tag else "")] = rep

    # ---- images ----
    sfx = f"_{tag}" if tag else ""
    files = {}
    files["reference"] = save_png(ref, os.path.join(OUT_DIR, f"fit{sfx}_1_reference.png"))
    files["before"] = save_png(before, os.path.join(OUT_DIR, f"fit{sfx}_2_before.png"))
    files["after"] = save_png(after, os.path.join(OUT_DIR, f"fit{sfx}_3_after.png"))
    files["compare"] = save_png(torch.cat([ref, before, after], 1),
                                os.path.join(OUT_DIR, f"fit{sfx}_4_compare.png"))
    files["diff_before"] = save_png((before - ref).abs().mean(-1, keepdim=True).expand(-1, -1, 3) * 6.0,
                                    os.path.join(OUT_DIR, f"fit{sfx}_5_diff_before.png"))
    files["diff_after"] = save_png((after - ref).abs().mean(-1, keepdim=True).expand(-1, -1, 3) * 6.0,
                                   os.path.join(OUT_DIR, f"fit{sfx}_6_diff_after.png"))
    files["novel_view"] = save_png(torch.cat([ref2, before2, after2], 1),
                                   os.path.join(OUT_DIR, f"fit{sfx}_7_heldout_view.png"))
    npz = os.path.join(OUT_DIR, f"fit{sfx}_params.npz")
    torch.save(dict(xyz=p_xyz.detach().cpu(), log_scale=p_ls.detach().cpu(),
                    opacity=torch.sigmoid(p_op).detach().cpu(), rgb=rgb_fit.cpu(),
                    xyz_orig=sub["xyz"].cpu(), rgb_orig=sub["rgb"].cpu()),
               npz.replace(".npz", ".pt"))
    files["params"] = npz.replace(".npz", ".pt")
    rep["files"] = files
    return rep


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "fwd", "fix", "grad", "fit"])
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ssim-weight", type=float, default=0.05)
    ap.add_argument("--anchor", type=float, default=0.0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(0)

    report = dict(
        script=os.path.abspath(__file__),
        started=time.strftime("%Y-%m-%d %H:%M:%S"),
        python=sys.version.split()[0], torch=torch.__version__,
        device=str(DEVICE), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        ply=PLY_PATH,
        comfy_renderer=core.__file__,
    )

    log(f"device={DEVICE} torch={torch.__version__} gpu={report['gpu']}")
    d, sh_shape = load_splats()
    report["asset"] = dict(n=int(d["xyz"].shape[0]), sh_shape=list(sh_shape),
                           bbox_min=d["xyz"].min(0).values.tolist(),
                           bbox_max=d["xyz"].max(0).values.tolist())
    log(f"loaded {d['xyz'].shape[0]} gaussians, sh={tuple(sh_shape)}")

    patched, applied, src = build_patched()
    check_patched_source(src)
    report["patch"] = dict(applied=applied, n_fixes=len(applied),
                           source_lines=len(src.splitlines()),
                           checks="no addcmul_/index_add_/mul_/zero_ in vendored renderer")
    log(f"patched renderer: {len(applied)} fixes, {len(src.splitlines())} lines")

    try:
        if args.stage in ("all", "fwd"):
            stage_forward(d, patched, report)
        if args.stage in ("all", "fix"):
            stage_fix_ablation(d, report)
        if args.stage in ("all", "grad"):
            stage_grad(d, patched, report)
        if args.stage in ("all", "fit"):
            stage_fit(d, patched, report, res=args.res, steps=args.steps,
                      ssim_weight=args.ssim_weight, anchor=args.anchor, tag=args.tag)
    finally:
        report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        report["summary"] = summarize(report, args)
        name = "report.json" if not args.tag else f"report_{args.tag}.json"
        path = os.path.join(OUT_DIR, name)
        with open(path, "w") as f:
            json.dump(jsonable(report), f, indent=1)
        log(f"wrote {path}")
        for line in report["summary"]["lines"]:
            log("  " + line)


def summarize(report, args):
    lines, checks = [], {}
    fwd = report.get("forward")
    if fwd:
        checks["forward_parity_1e-6"] = fwd["ok"]
        lines.append(f"forward: max|d| {fwd['full_chest']['max_abs']:.2e} (chest@512), "
                     f"{fwd['subset']['max_abs']:.2e} (subset) -> parity {fwd['ok']}")
    ab = report.get("fix_ablation")
    if ab:
        req = ab.get("required", {})
        detail = {k: [n.replace("revert:", "") for n in v] for k, v in req.items()}
        lines.append("fixes whose reversion breaks backward: " + "; ".join(
            f"{k}: {', '.join(v)}" for k, v in detail.items()))
        checks["fixes"] = detail
    gc = report.get("gradcheck")
    if gc:
        checks["gradient_check"] = gc["ok"]
        lines.append(f"gradcheck: ok={gc['ok']} (f32 structure={gc['ok_f32_structure']}, "
                     f"f32 positions@coarse={gc['ok_f32_positions_at_coarse_step']}, "
                     f"f64 all={gc['ok_f64']})")
    fit = report.get(f"fit_{args.tag}") if args.tag else report.get("fit")
    if fit:
        lines.append(f"fit @{fit['res']} {fit['steps']} steps: psnr {fit['before']['psnr']:.2f} -> "
                     f"{fit['after']['psnr']:.2f} dB (masked {fit['before']['psnr_masked']:.2f} -> "
                     f"{fit['after']['psnr_masked']:.2f}), ssim {fit['before']['ssim']:.3f} -> "
                     f"{fit['after']['ssim']:.3f}")
        lines.append(f"  {fit['seconds_per_step']:.3f} s/step, peak VRAM {fit['peak_vram_mb']:.0f} MB, "
                     f"held-out(+12deg) {fit['novel_view']['psnr_before']:.2f} -> "
                     f"{fit['novel_view']['psnr_after']:.2f} dB")
        lines.append(f"  per-splat err: pos {fit['pos_err_frac_R_before'] * 100:.2f}% -> "
                     f"{fit['pos_err_frac_R_after'] * 100:.2f}% of R, rgb {fit['rgb_err_before']:.4f} -> "
                     f"{fit['rgb_err_after']:.4f}, log-scale {fit['logscale_err_before']:.4f} -> "
                     f"{fit['logscale_err_after']:.4f}")
    checks["psnr_gain"] = (fit["after"]["psnr"] - fit["before"]["psnr"]) if fit else None
    checks["fit_ok"] = bool(fit and fit["after"]["psnr"] > fit["before"]["psnr"] + 6.0)
    return dict(ok=bool(checks.get("forward_parity_1e-6") and checks.get("gradient_check")
                        and checks.get("fit_ok")), checks=checks, lines=lines)


if __name__ == "__main__":
    main()
