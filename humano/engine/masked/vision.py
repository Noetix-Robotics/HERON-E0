"""Per-task HUMANO training transforms. Keys include the suite to avoid matching names across suites."""
import os,json,hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F, InterpolationMode
from fov_rgb import full_rgb

recipe=os.environ['AUG']
if recipe!='personalized' or os.environ['FOV_MODE']!='A':
    raise ValueError('Personalized recipe expects AUG=personalized and FOV_MODE=A')
from experiment import config as spec,SPECS as base
policy_raw=(base/'policy.json').read_bytes()
policy=json.loads(policy_raw)
digest=hashlib.sha256(policy_raw).hexdigest()
suite=spec['suite']
if digest!=spec['input_recipe']['vision_policy_sha256']:
    raise ValueError('Task policy does not match training spec')
source=Path(os.environ['HUMANO_DATA'])
root=Path(os.environ['RGB_ROOT'])
color=tuple(policy['color'])
jitter=T.ColorJitter(*color)
lambda_jitter=T.ColorJitter(*color[:3],0.)
from aligned_rgb import transform
from training_recipe import draw_mode,RECIPE
assert RECIPE==spec['input_recipe'] and RECIPE['vision_policy_sha256']==digest
rgb=root/'augmented'/digest
@lru_cache(6000)
def route(path):
    rel=Path(path).relative_to(source)
    key='/'.join(rel.parts[:2])
    if suite!='joint' and rel.parts[0]!=suite:raise ValueError(key)
    mode=policy['tasks' if suite=='joint' else 'per_suite'][key]
    episode=int(rel.stem.split('_')[-1])
    assert 0<=episode<50
    return rel,mode,policy['routes'][key][episode]
@lru_cache(256)
def cached(p):
    return np.memmap(p,dtype='uint8',mode='r').reshape(-1,180,320,3)
def native(path,i,axis,value):
    import av
    with av.open(str(path)) as video:
        st=video.streams.video[0]
        st.thread_count=1
        start=st.start_time or 0
        video.seek(start+round(i/(50*st.time_base)),stream=st,backward=True,any_frame=False)
        for image in video.decode(video=0):
            pos=round((image.pts-start)*st.time_base*50)
            if pos<i:continue
            if pos!=i or (image.width,image.height)!=(640,360):raise ValueError((path,i,pos))
            return transform(image.to_ndarray(format='rgb24'),axis,value,base/'ood_sensor_noise.py')
    raise ValueError((path,i))
def original(path,i):
    rel,_,_=route(path)
    dest=root/rel.with_suffix('.rgb')
    if dest.is_file():return cached(dest)[i].copy()
    # Same decoder and resize as the regular RGB cache when uncached.
    from raw_humano import read_frame
    return read_frame(Path(path),i)

def frame(path,i):
    rel,mode,(axis,value)=route(path)
    if axis=='color':
        im=Image.fromarray(original(path,i))
        return np.array((lambda_jitter if mode=='lambda' else jitter)(im))
    dest=rgb/rel.with_suffix('.rgb')
    if dest.is_file():
        return cached(dest)[i].copy()
    return native(path,i,axis,value)

def sample_frame(path,pos,epoch,index):
    if index is None or draw_mode(route(path)[0].parts[1],epoch,index)=='original':
        return original(path,pos)
    return frame(path,pos)
