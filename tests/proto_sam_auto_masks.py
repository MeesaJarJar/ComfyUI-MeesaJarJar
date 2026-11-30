"""SAM automatic part masks for the chest reference.

Requires: segment_anything + models/sams/sam_vit_b_01ec64.pth.
Reads:  output/splat_region_proto/front_000.png
Writes: output/splat_parts/sam_auto/all/mask_i.npy, all_sheet.png, all.json.
"""

import os, json, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
OUT=r"D:\ComfyUIPortable\ComfyUI\output\splat_parts\sam_auto"; os.makedirs(os.path.join(OUT,"all"),exist_ok=True)
img=np.array(Image.open(r"D:\ComfyUIPortable\ComfyUI\output\splat_region_proto\front_000.png").convert("RGB"))
sam=sam_model_registry["vit_b"](checkpoint=r"D:\ComfyUIPortable\ComfyUI\models\sams\sam_vit_b_01ec64.pth")
sam.to("cuda" if torch.cuda.is_available() else "cpu")
gen=SamAutomaticMaskGenerator(sam,points_per_side=32,pred_iou_thresh=0.86,stability_score_thresh=0.90,crop_n_layers=0,min_mask_region_area=200)
masks=gen.generate(img)
masks=[m for m in masks if 500<m["area"]<0.6*img.shape[0]*img.shape[1]]; masks.sort(key=lambda m:m["area"],reverse=True)
font=None
try: font=ImageFont.truetype("segoeui.ttf",12)
except Exception: font=ImageFont.load_default()
thumbs=[]
for i,m in enumerate(masks[:20]):
 np.save(os.path.join(OUT,"all",f"mask_{i}.npy"),m["segmentation"])
 x,y,w,h=[int(v) for v in m["bbox"]]; pad=10
 x0,y0,x1,y1=max(0,x-pad),max(0,y-pad),min(img.shape[1],x+w+pad),min(img.shape[0],y+h+pad)
 seg=m["segmentation"][y0:y1,x0:x1]; crop=img[y0:y1,x0:x1].copy(); crop[~seg]=(18,18,18)
 im=Image.fromarray(crop).resize((240,240),Image.LANCZOS)
 c=Image.new("RGB",(240,276),(16,17,20)); c.paste(im,(0,30)); ImageDraw.Draw(c).text((5,7),f"{i}  area={int(m['area'])}  iou={m['predicted_iou']:.2f}",fill=(235,235,235),font=font); thumbs.append(c)
cols=5; rows=(len(thumbs)+cols-1)//cols
sheet=Image.new("RGB",(cols*240,rows*276),(10,11,13))
for i,t in enumerate(thumbs): sheet.paste(t,((i%cols)*240,(i//cols)*276))
sheet.save(os.path.join(OUT,"all_sheet.png"))
json.dump([{"i":i,"area":int(m["area"]),"bbox":[int(v) for v in m["bbox"]],"iou":round(float(m["predicted_iou"]),3)} for i,m in enumerate(masks[:20])],open(os.path.join(OUT,"all.json"),"w"),indent=2)
print("masks",len(masks),"saved 20")

