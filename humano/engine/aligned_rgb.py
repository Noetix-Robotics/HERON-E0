"""Original 640x360 RGB in, one camera rotation or official blur, then full-frame Lanczos."""
import cv2,numpy as np,hashlib,importlib.util
from functools import lru_cache
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1)
@lru_cache(2048)
def inverse_map(axis,deg):
    c,s=np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))
    r=np.eye(3)
    a='xyz'.index(dict(roll='x',pitch='y',yaw='z')[axis])
    u,v=(a+1)%3,(a+2)%3
    r[u,u]=r[v,v]=c
    r[u,v]=-s
    r[v,u]=s
    # Camera local forward, left, up -> image right, down, forward.
    C=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
    f=320/np.tan(np.deg2rad(55.))
    K=np.array([[f,0.,320.],[0.,f,180.],[0.,0.,1.]])
    return K @ C @ r @ C.T @ np.linalg.inv(K)
@lru_cache(2)
def blur(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!='803a0ad86c2a2190ec00ac053758eb50e77884f2a56f659422ec71350cef15e4':
        raise ValueError('Sensor implementation mismatch')
    spec=importlib.util.spec_from_file_location('train_sensor',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m.gaussian_blur_rgb
def transform(src,axis,value,sensor):
    assert src.shape==(360,640,3) and src.dtype==np.uint8
    if axis=='blur':
        assert value in range(1,11)
        im=blur(sensor)(src,value)
    else:
        im=cv2.warpPerspective(src,inverse_map(axis,value),(640,360),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    return np.array(Image.fromarray(im).resize((320,180),Image.Resampling.LANCZOS))
