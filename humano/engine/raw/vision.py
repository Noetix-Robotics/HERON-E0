"""Training-only RGB pipeline. All randomness is redrawn on every window."""
import os
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F, InterpolationMode
recipe=os.environ['AUG']
assert recipe in {'groot','champ','lambda'}
color={'champ':(.2,.2,.2,.05),'groot':(.3,.4,.5,.08),'lambda':(.3,.4,.5,0.)}[recipe]
jitter=T.ColorJitter(*color)
rotate=T.RandomRotation(5,interpolation=InterpolationMode.BILINEAR)
root=Path(os.environ['RGB_ROOT'])
@lru_cache(512)
def cache(p):
    return np.memmap(root/p.relative_to(os.environ['HUMANO_DATA']).with_suffix('.rgb'),dtype='uint8',mode='r').reshape(-1,180,320,3)
def augment(x):
    im=Image.fromarray(x)
    if recipe=='lambda':
        h,w=im.height,im.width
        box=T.RandomCrop.get_params(im,(int(h*.95),int(w*.95)))
        im=F.resized_crop(im,*box,[h,w],interpolation=InterpolationMode.BILINEAR,antialias=True)
        im=rotate(im)
    return np.array(jitter(im))
def frame(path,i):
    if (root/Path(path).relative_to(os.environ['HUMANO_DATA']).with_suffix('.rgb')).is_file():
        return augment(cache(Path(path))[i])
    from raw_humano import read_frame
    return augment(read_frame(Path(path),i))
