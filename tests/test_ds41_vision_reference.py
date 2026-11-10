#!/usr/bin/env python3
"""Bounded CPU differential against the official pure planner and Pillow RGB path."""
import argparse, ast, math, pathlib, random, subprocess, tempfile, types
import numpy as np
from PIL import Image, ImageOps, __version__ as pillow_version
assert pillow_version.split(".")[0] == "13", "RGB byte reference requires Pillow 13 pass ordering"
p=argparse.ArgumentParser();p.add_argument('--binary',required=True,type=pathlib.Path);p.add_argument('--reference',type=pathlib.Path,default=pathlib.Path('/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference/image_processor.py'));a=p.parse_args()
names={'num_image_tokens','llm_grid','solve_resize_ratio','safe_resize','plan_image_grid'}
tree=ast.parse(a.reference.read_text());ns={'math':math};exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(a.reference),'exec'),ns)
args=types.SimpleNamespace(vision_patch_size=14,vision_downsample_ratio=3,vision_max_n_token=1024,vision_min_pixels=295936,vision_max_wh_ratio=None)
def actual(w,h,start=17):
 lines=subprocess.check_output([str(a.binary),str(w),str(h),str(start)],text=True).splitlines();return list(map(int,lines[0].split())),list(map(int,lines[1].split())),list(map(int,lines[2].split()))
plans=[(1,1),(544,544),(1024,1024),(1,65535),(65535,1),(400,50000),(50000,400),(63,997),(997,63)]
rng=random.Random(41);plans += [(rng.randint(1,8000),rng.randint(1,8000))for _ in range(100)]
for w,h in plans:
 lh,lw,bh,bw=ns['plan_image_grid'](w,h,args);got,t,perm=actual(w,h)
 assert got==[bw,bh,bh//14,bw//14,lh,lw,lh*(lw+1)+2],(w,h,got,(lh,lw,bh,bw))
 assert t==[0]+([1]*lw+[2])*lh+[3]
 assert perm==list(range(lh*lw))
 assert got[2]*got[3]<=9216
with tempfile.TemporaryDirectory()as tmp:
 tmp=pathlib.Path(tmp)
 for i,(w,h)in enumerate([(31,17),(544,544),(673,411),(400,50000),(50000,400),(1,65535),(65535,1)]):
  image=np.random.default_rng(i).integers(0,256,size=(h,w,3),dtype=np.uint8);raw=tmp/'input.raw';image.tofile(raw);out=tmp/'out'
  subprocess.run([str(a.binary),'--rgb',str(w),str(h),str(raw),str(out)],check=True)
  lh,lw,bh,bw=ns['plan_image_grid'](w,h,args);expected=np.asarray(ImageOps.pad(Image.fromarray(image),(bw,bh),color=(127,127,127)))
  got=np.fromfile(str(out)+'.rgb',np.uint8).reshape(bh,bw,3);assert np.array_equal(got,expected),(w,h,'RGB',np.count_nonzero(got!=expected))
  normalized=expected.astype(np.float32)/np.float32(255);normalized=(normalized-np.float32(.5))/np.float32(.5)
  x=normalized.transpose(2,0,1).reshape(3,bh//14,14,bw//14,14).transpose(1,3,0,2,4).reshape(-1)
  u=x.view(np.uint32);reference=((u+np.uint32(0x7fff)+((u>>16)&1))>>16).astype(np.uint16)
  got=np.fromfile(str(out)+'.bf16',np.uint16);assert np.array_equal(got,reference),(w,h,'BF16')
print(f'PASS official plans/layouts={len(plans)}, Pillow RGB+all BF16 patch words=7 cases, extreme-aspect and <=9216 patch bound')
