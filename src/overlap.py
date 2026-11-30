"""Positive overlap up to a maximum percentage of the smaller pore."""
import random
import numpy as np
from scipy.signal import fftconvolve


def pair_masks(a,b,target,tolerance=None):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    maximum=float(target)
    if not 0 < maximum <= 100 or not a.any() or not b.any():
        raise ValueError("Invalid masks or maximum overlap")
    smaller=min(int(a.sum()),int(b.sum()))
    counts=np.rint(fftconvolve(a.astype(float),b[::-1,::-1].astype(float),mode="full")).astype(np.int64)
    positions=np.argwhere((counts>0)&(counts*100.0<=maximum*smaller))
    if not len(positions):
        raise RuntimeError("Positive overlap below maximum is not attainable")
    row,col=positions[random.randrange(len(positions))]
    dy,dx=int(row-b.shape[0]+1),int(col-b.shape[1]+1)
    ay,ax=max(0,-dy),max(0,-dx)
    by,bx=ay+dy,ax+dx
    shape=max(ay+a.shape[0],by+b.shape[0]),max(ax+a.shape[1],bx+b.shape[1])
    ma,mb=np.zeros(shape,bool),np.zeros(shape,bool)
    ma[ay:ay+a.shape[0],ax:ax+a.shape[1]]=a
    mb[by:by+b.shape[0],bx:bx+b.shape[1]]=b
    intersection=int((ma&mb).sum())
    if intersection <= 0 or intersection*100>maximum*smaller:
        raise RuntimeError("Overlap verification failed")
    return ma,mb
