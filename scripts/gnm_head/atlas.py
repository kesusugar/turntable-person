"""the game's skin atlas: GNM's uv stretched so that the face gets about 45 % of the picture"""
import sys
from scipy.interpolate import PchipInterpolator as PI
_fu=PI([0,.24,.76,1],[0,.085,.915,1]); _fv=PI([0,.03,.27,.68,.96,1],[0,.012,.115,.86,.99,1])
def atlas(uv):
    """GNM's own uv (0..1, v up) -> the game's skin picture (v down): the face gets about 45 % of it"""
    import numpy as np; uv=np.asarray(uv,float); return np.stack([_fu(np.clip(uv[...,0],0,1)),_fv(np.clip(1-uv[...,1],0,1))],-1)
