"""Full-view conditioning with Qwen image processor alignment. Size tuples are height, width."""
import os,numpy as np
from PIL import Image
mode=os.environ['FOV_MODE']
assert mode in ('A','B')
SMALL=mode=='A'
RAW_HW=(180,320) if SMALL else (360,640)
IMAGE_HW=(192,320) if SMALL else (352,640)
GRID=[1,IMAGE_HW[0]//16,IMAGE_HW[1]//16]
PIXELS=dict(do_resize=True,size=dict(shortest_edge=1024,longest_edge=129600)) if SMALL else dict(do_resize=True)
DESC=('640x360 full -> Lanczos 320x180 -> Qwen 320x192' if SMALL else '640x360 full -> Qwen native 640x352')
def full_rgb(src):
    assert src.shape==(360,640,3) and src.dtype==np.uint8
    if SMALL:
        return np.array(Image.fromarray(src).resize((320,180),Image.Resampling.LANCZOS))
    return np.ascontiguousarray(src)
