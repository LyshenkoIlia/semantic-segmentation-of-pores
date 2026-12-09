"""Build binary separated truth from generator-owned instance masks."""
import numpy as np
from scipy import ndimage as ndi


def make_clean(masks, shape, gap_pixels=1):
    masks = np.asarray(masks,dtype=bool)
    if masks.size == 0:
        return np.full(shape,255,np.uint8),np.zeros(shape,np.int32),np.zeros(shape,np.uint8)
    if masks.ndim != 3 or tuple(masks.shape[1:]) != tuple(shape):
        raise ValueError("Invalid instance mask dimensions")
    labels = np.zeros(shape,np.int32)
    for identity,mask in enumerate(masks,1):
        labels[mask] = identity
    boundary = np.zeros(shape,bool)
    # Remove both sides of every 8-neighbour contact between distinct labels.
    h,w=shape
    for dy,dx in [(0,1),(1,-1),(1,0),(1,1)]:
        y0,y1=max(0,-dy),min(h,h-dy)
        x0,x1=max(0,-dx),min(w,w-dx)
        a=labels[y0:y1,x0:x1]
        b=labels[y0+dy:y1+dy,x0+dx:x1+dx]
        contact=(a>0)&(b>0)&(a!=b)
        boundary[y0:y1,x0:x1] |= contact
        boundary[y0+dy:y1+dy,x0+dx:x1+dx] |= contact
    if gap_pixels < 1:
        raise ValueError("gap_pixels must be at least 1")
    if gap_pixels > 1:
        boundary=ndi.binary_dilation(boundary,structure=np.ones((3,3)),iterations=gap_pixels-1)
    separated=labels.copy()
    separated[boundary]=0
    for identity in range(1,len(masks)+1):
        _,count=ndi.label(separated==identity,structure=np.ones((3,3)))
        if count != 1:
            raise ValueError("Gap erased or fragmented a pore; regenerate sample or reduce gap")
    _,count=ndi.label(separated>0,structure=np.ones((3,3)))
    if count != len(masks):
        raise ValueError("Some pores remain connected")
    attention = boundary.astype(np.uint8)  # 1 where separation/gap is important
    return np.where(separated>0,0,255).astype(np.uint8),separated,attention
