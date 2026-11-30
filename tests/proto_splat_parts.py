"""Semantic part decomposition of a Gaussian splat (research prototype).

Pipeline:
  reference IMAGE -> Qwen3.5-VL (Ollama) parts JSON (up to 10 pieces)
  each bbox -> material mask (brass/iron/wood) -> Splat Select Region with
  surface peel -> per-part Gaussian subsets
  priority layering (hardware > iron > wood) -> lossless partition
  render each part alone, color-code the object, recompose, compare.

This is NOT a node yet. It reads:
  output/splat_parts/parts.json  (VLM output, 1024-space boxes)
  output/3d/ComfyUI_TripoSplat_00001_.ply
  output/splat_region_proto/front_000.png
and writes output/splat_parts/*.

Findings (2026-11-30):
  - VLM boxes are in 1024-space even for a 768 image; scale x0.75.
  - VLM part lists are semantic but boxes are coarse/overlapping; material masks
    + protrusion are needed to isolate hardware.
  - The partition is lossless: recomposite PSNR ~120 dB vs the full render.
  - ~91% of Gaussians stay in the "other/back" layer because a single view only
    labels the visible front, and hardware is fused into the wood.
  - PartField 10-cluster split ran in 8.2 s at 40k points but is spatially noisy
    because the splat path feeds zero normals; not used in this final split.
"""

import sys, os, json, math, torch, numpy as np
sys.path.insert(0, r"D:\ComfyUIPortable\ComfyUI"); sys.path.insert(0, r"D:\repos\ComfyUI-MeesaJarJar\nodes")
from comfy_extras.nodes_gaussian_splat import _parse_ply_gaussian, _render_gaussian, _lookat_camera_info
from comfy_api.latest._util.geometry_types import SPLAT
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy import ndimage
import splat_region_core as C
import splat_region_nodes as N
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
dev=torch.device("cuda"); OUT=r"D:\ComfyUIPortable\ComfyUI\output\splat_parts"
def load(p):
 a=[torch.tensor(t).to(dev) for t in _parse_ply_gaussian(open(p,"rb").read())]
 return SPLAT(a[0][None],a[1][None],a[2][None],a[3][None],a[4][None])
chest=load(r"D:\ComfyUIPortable\ComfyUI\output\3d\ComfyUI_TripoSplat_00001_.ply")
pos=chest.positions[0]; pos_np=pos.detach().cpu().numpy()
W=H=768; fov=45.0
w=pos*torch.tensor([1.,-1.,-1.],device=dev); mn,mx=w.min(0).values,w.max(0).values; center=(mn+mx)/2; diag=float((mx-mn).norm())
el=math.radians(10); rad=0.5*diag/math.tan(math.radians(fov)/2)*1.15
eye=center+rad*torch.tensor([0.,math.sin(el),math.cos(el)],device=dev); cam=_lookat_camera_info(eye,center,fov,dev)
ref=np.array(Image.open(r"D:\ComfyUIPortable\ComfyUI\output\splat_region_proto\front_000.png").convert("RGB")).astype(np.float32)/255.
R,G,B=ref[...,0],ref[...,1],ref[...,2]; lum=0.2126*R+0.7152*G+0.0722*B; sat=ref.max(-1)-ref.min(-1)
wood=(R>G+0.02)&(G>B+0.01)&(R>0.18)&(sat>0.10)
iron=(lum<0.20)&(sat<0.09)
brass=(R>0.35)&(G>0.26)&(B<0.28)&(R>1.30*B)&(G>1.15*B)
metal=iron|brass
def matmask(mat):
 m=str(mat).lower()
 if 'brass' in m or 'gold' in m: return brass
 if 'iron' in m or 'metal' in m or 'steel' in m: return metal
 if 'wood' in m: return wood
 return np.ones((H,W),bool)
parts=json.load(open(os.path.join(OUT,"parts.json")))["parts"]; s=W/1024.0
for p in parts:
 b=[max(0,float(x)*s) for x in p["bbox_2d"]]; b[2]=min(W,b[2]); b[3]=min(H,b[3]); p["_bbox"]=b
if not any('lid wood' in p['name'].lower() for p in parts):
 src=next((p for p in parts if 'iron strap' in p['name'].lower() or 'lid strap' in p['name'].lower()),None)
 if src: parts.append({"name":"Lid Wood","description":"Wooden panel inside the lid iron band","bbox_2d":src["bbox_2d"],"_bbox":src["_bbox"],"material":"wood","layer":"top"})
uniq=[]
for p in parts:
 a=max(1.0,(p["_bbox"][2]-p["_bbox"][0])*(p["_bbox"][3]-p["_bbox"][1])); dup=False
 for q in uniq:
  b=q["_bbox"]; ix=max(0,min(p["_bbox"][2],b[2])-max(p["_bbox"][0],b[0])); iy=max(0,min(p["_bbox"][3],b[3])-max(p["_bbox"][1],b[1])); inter=ix*iy
  if inter/max(1.0,(a+max(1.0,(b[2]-b[0])*(b[3]-b[1]))-inter))>0.9 and p.get("material")==q.get("material"): dup=True; break
 if not dup: uniq.append(p)
parts=uniq; tree=cKDTree(pos_np)
for i,p in enumerate(parts):
 x0,y0,x1,y1=p["_bbox"]; m=np.zeros((H,W),bool); m[int(y0):int(y1),int(x0):int(x1)]=True; m=m&matmask(p.get("material",""))
 if m.sum()<60: m=np.zeros((H,W),bool); m[int(y0):int(y1),int(x0):int(x1)]=True
 m=ndimage.binary_dilation(m,iterations=2); mt=torch.tensor(m,dtype=torch.float32,device=dev)[None]
 mat=str(p.get('material','')).lower(); peel=0.004 if any(k in mat for k in ('brass','gold','iron','metal','steel')) else 0.0
 reg,rem,ov,info,count=N.JarJarSplatSelectRegion.execute(chest,cam,mt,W,H,0.002,1,0.22,80000,False,peel)
 rp=reg.positions[0].detach().cpu().numpy()
 idx=np.zeros(0,np.int64) if len(rp)==0 else tree.query(rp,k=1)[1]
 p["_idx"]=np.unique(idx); p["_mask_px"]=int(m.sum()); p["_count"]=int(len(p["_idx"]))
 print(i,p["name"],p["_count"],"mask",p["_mask_px"])
def prio(p):
 m=str(p.get('material','')).lower()
 if 'brass' in m or 'gold' in m or 'metal' in m or 'steel' in m: return 0
 if 'iron' in m: return 1
 return 2
labels=np.full(len(pos_np),-1,np.int64); assigned=np.zeros(len(pos_np),bool)
for i in sorted(range(len(parts)),key=lambda j:(prio(parts[j]),parts[j]["_mask_px"])):
 take=np.setdiff1d(parts[i]["_idx"],np.flatnonzero(assigned))
 labels[take]=i; assigned[take]=True
order=[i for i in range(len(parts)) if (labels==i).sum()>0]; base=np.flatnonzero(labels==-1)
print("assigned",len(order),"other",len(base),"psnr check")
font=None
try: font=ImageFont.truetype("segoeui.ttf",13)
except Exception: font=ImageFont.load_default()
cmap=plt.get_cmap("tab20"); cols=np.stack([np.array(cmap(i%20)[:3]) for i in range(len(order))],0)
pr=C.project_points(pos,cam,W,H,dev); u=pr["u"].detach().cpu().numpy(); v=pr["v"].detach().cpu().numpy()
thumbs=[]
for k,i in enumerate(order):
 name=parts[i]["name"]; idx=parts[i]["_idx"]
 part=C.subset_splat(chest,idx); rgb=(part.sh[0,:,0,:]*0.28209479177387814+0.5).clamp(0,1)
 img,_=_render_gaussian(part.positions[0],rgb,part.opacities[0],part.scales[0],part.rotations[0],W,H,1.0,(0.12,0.12,0.12),cam,sharpen=2.0)
 im=Image.fromarray((img.clamp(0,1).cpu().numpy()*255).astype("uint8"))
 xu,yu=u[idx],v[idx]; x0,x1=int(max(0,xu.min()-18)),int(min(W,xu.max()+18)); y0,y1=int(max(0,yu.min()-18)),int(min(H,yu.max()+18))
 im=im.crop((x0,y0,x1,y1)).resize((280,280),Image.LANCZOS)
 canvas=Image.new("RGB",(280,310),(16,17,20)); canvas.paste(im,(0,30)); d=ImageDraw.Draw(canvas)
 d.text((6,8),f"{k}: {name[:30]} ({len(idx):,})",fill=(230,230,230),font=font); thumbs.append(canvas)
cols_n=4; rows=(len(thumbs)+cols_n-1)//cols_n
sheet=Image.new("RGB",(cols_n*280,rows*310),(10,11,13))
for i,t in enumerate(thumbs): sheet.paste(t,((i%cols_n)*280,(i//cols_n)*310))
sheet.save(os.path.join(OUT,"part_atlas_final.png"))
sh2=chest.sh.clone()
for k,i in enumerate(order):
 idx=torch.tensor(np.flatnonzero(labels==i),device=dev); sh2[0,idx,0,:]=(torch.tensor(cols[k],device=dev,dtype=torch.float32)-0.5)/0.28209479177387814
sh2[0,torch.tensor(base,device=dev),0,:]=(torch.tensor([0.32,0.32,0.34],device=dev)-0.5)/0.28209479177387814
def rs(splat,sh,cc): return _render_gaussian(splat.positions[0],(sh[0,:,0,:]*0.28209479177387814+0.5).clamp(0,1),splat.opacities[0],splat.scales[0],splat.rotations[0],W,H,1.0,(0.12,0.12,0.12),cc,sharpen=2.0)[0]
Image.fromarray((rs(chest,sh2,cam).clamp(0,1).cpu().numpy()*255).astype("uint8")).save(os.path.join(OUT,"parts_color_final.png"))
subs=[C.subset_splat(chest,np.flatnonzero(labels==i)) for i in order]+[C.subset_splat(chest,base)]
comp=C.merge_splats(*subs); imgc=rs(comp,comp.sh,cam); imgf=rs(chest,chest.sh,cam)
Image.fromarray((imgc.clamp(0,1).cpu().numpy()*255).astype("uint8")).save(os.path.join(OUT,"composite_final.png"))
a=imgf.clamp(0,1).cpu().numpy(); b=imgc.clamp(0,1).cpu().numpy(); psnr=10*math.log10(1/max(float(((a-b)**2).mean()),1e-12))
json.dump({"parts":[{"name":parts[i]["name"],"count":int((labels==i).sum()),"selected":parts[i]["_count"],"mask_px":parts[i]["_mask_px"],"material":parts[i].get("material")} for i in order],"other":int(len(base)),"psnr":psnr},open(os.path.join(OUT,"result_final.json"),"w"),indent=2)
print("psnr",psnr,"saved")
