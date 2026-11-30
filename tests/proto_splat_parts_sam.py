"""Lift SAM part masks into 3D, partition, render atlas/color/composite.

Requires the masks from proto_sam_auto_masks.py and the chest splat.
Reads:  output/splat_parts/sam_auto/all/mask_i.npy
        output/3d/ComfyUI_TripoSplat_00001_.ply
Writes: output/splat_parts/sam_parts2/{part_atlas,parts_color,composite}.png + result.json.
"""

import sys, os, json, math, numpy as np, torch
sys.path.insert(0, r"D:\ComfyUIPortable\ComfyUI"); sys.path.insert(0, r"D:\repos\ComfyUI-MeesaJarJar\nodes")
from comfy_extras.nodes_gaussian_splat import _parse_ply_gaussian, _render_gaussian, _lookat_camera_info
from comfy_api.latest._util.geometry_types import SPLAT
from PIL import Image, ImageDraw, ImageFont
import splat_region_core as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
dev=torch.device("cuda"); OUT=r"D:\ComfyUIPortable\ComfyUI\output\splat_parts\sam_parts2"; os.makedirs(OUT,exist_ok=True)
def load(p):
 a=[torch.tensor(t).to(dev) for t in _parse_ply_gaussian(open(p,"rb").read())]
 return SPLAT(a[0][None],a[1][None],a[2][None],a[3][None],a[4][None])
chest=load(r"D:\ComfyUIPortable\ComfyUI\output\3d\ComfyUI_TripoSplat_00001_.ply"); pos=chest.positions[0]
W=H=768; fov=45.0
w=pos*torch.tensor([1.,-1.,-1.],device=dev); mn,mx=w.min(0).values,w.max(0).values; center=(mn+mx)/2; diag=float((mx-mn).norm())
el=math.radians(10); rad=0.5*diag/math.tan(math.radians(fov)/2)*1.15
eye=center+rad*torch.tensor([0.,math.sin(el),math.cos(el)],device=dev); cam=_lookat_camera_info(eye,center,fov,dev)
proj=C.project_points(pos,cam,W,H,dev); bufs=C.centre_buffers(pos,cam,W,H,dev)
u=proj["u"].long().clamp(0,W-1); v=proj["v"].long().clamp(0,H-1); z=proj["z"]; valid=proj["valid"]
depth=bufs["depth"]; tol=0.0025*diag
SEL=[(0,"Lid iron rim"),(1,"Lid wood panel"),(2,"Interior back panel"),(5,"Front wood panel"),(6,"Front iron strap"),(9,"Side iron strap"),(13,"Brass corner left"),(14,"Brass corner right"),(17,"Brass diamond plate"),(19,"Latch brass plate")]
parts=[]
for idx,name in SEL:
 m=np.load(rf"D:\ComfyUIPortable\ComfyUI\output\splat_parts\sam_auto\all\mask_{idx}.npy")
 inside=valid & torch.tensor(m,device=dev)[v,u]
 front=z <= depth[v,u]+tol
 ids=torch.nonzero(inside&front).flatten().cpu().numpy()
 parts.append({"idx":idx,"name":name,"ids":ids,"mask_px":int(m.sum()),"selected":int(len(ids))})
 print(name,len(ids),"mask",int(m.sum()))
labels=np.full(len(pos),-1,np.int64); assigned=np.zeros(len(pos),bool)
for k in sorted(range(len(parts)),key=lambda j:parts[j]["mask_px"]):
 take=np.setdiff1d(parts[k]["ids"],np.flatnonzero(assigned)); labels[take]=k; assigned[take]=True
order=[k for k in range(len(parts)) if (labels==k).sum()>0]; base=np.flatnonzero(labels==-1)
print("assigned",len(order),"base",len(base))
font=None
try: font=ImageFont.truetype("segoeui.ttf",13)
except Exception: font=ImageFont.load_default()
cmap=plt.get_cmap("tab20"); cols=np.stack([np.array(cmap(i%20)[:3]) for i in range(len(order))],0)
u_np=u.cpu().numpy(); v_np=v.cpu().numpy(); thumbs=[]
for ci,k in enumerate(order):
 p=parts[k]; ids=np.flatnonzero(labels==k)
 part=C.subset_splat(chest,ids); rgb=(part.sh[0,:,0,:]*0.28209479177387814+0.5).clamp(0,1)
 img,_=_render_gaussian(part.positions[0],rgb,part.opacities[0],part.scales[0],part.rotations[0],W,H,1.0,(0.12,0.12,0.12),cam,sharpen=2.0)
 im=Image.fromarray((img.clamp(0,1).cpu().numpy()*255).astype("uint8"))
 xu,yu=u_np[ids],v_np[ids]; x0,x1=int(max(0,xu.min()-18)),int(min(W,xu.max()+18)); y0,y1=int(max(0,yu.min()-18)),int(min(H,yu.max()+18))
 im=im.crop((x0,y0,x1,y1)).resize((280,280),Image.LANCZOS)
 c=Image.new("RGB",(280,310),(16,17,20)); c.paste(im,(0,30)); ImageDraw.Draw(c).text((6,8),f"{ci}: {p['name'][:30]} ({len(ids):,})",fill=(230,230,230),font=font); thumbs.append(c)
cols_n=4; rows=(len(thumbs)+cols_n-1)//cols_n
sheet=Image.new("RGB",(cols_n*280,rows*310),(10,11,13))
for i,t in enumerate(thumbs): sheet.paste(t,((i%cols_n)*280,(i//cols_n)*310))
sheet.save(os.path.join(OUT,"part_atlas.png"))
sh2=chest.sh.clone()
for ci,k in enumerate(order):
 ids=torch.tensor(np.flatnonzero(labels==k),device=dev); sh2[0,ids,0,:]=(torch.tensor(cols[ci],device=dev,dtype=torch.float32)-0.5)/0.28209479177387814
sh2[0,torch.tensor(base,device=dev),0,:]=(torch.tensor([0.32,0.32,0.34],device=dev)-0.5)/0.28209479177387814
def rs(splat,sh,cc): return _render_gaussian(splat.positions[0],(sh[0,:,0,:]*0.28209479177387814+0.5).clamp(0,1),splat.opacities[0],splat.scales[0],splat.rotations[0],W,H,1.0,(0.12,0.12,0.12),cc,sharpen=2.0)[0]
Image.fromarray((rs(chest,sh2,cam).clamp(0,1).cpu().numpy()*255).astype("uint8")).save(os.path.join(OUT,"parts_color.png"))
subs=[C.subset_splat(chest,np.flatnonzero(labels==k)) for k in order]+[C.subset_splat(chest,base)]
comp=C.merge_splats(*subs); imgc=rs(comp,comp.sh,cam); imgf=rs(chest,chest.sh,cam)
Image.fromarray((imgc.clamp(0,1).cpu().numpy()*255).astype("uint8")).save(os.path.join(OUT,"composite.png"))
a=imgf.clamp(0,1).cpu().numpy(); b=imgc.clamp(0,1).cpu().numpy(); psnr=10*math.log10(1/max(float(((a-b)**2).mean()),1e-12))
json.dump({"parts":[{"name":parts[k]["name"],"mask_index":parts[k]["idx"],"selected":parts[k]["selected"],"assigned":int((labels==k).sum()),"mask_px":parts[k]["mask_px"]} for k in order],"base":int(len(base)),"psnr":psnr},open(os.path.join(OUT,"result.json"),"w"),indent=2)
print("psnr",psnr,"saved")

