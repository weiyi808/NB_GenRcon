"""Categorical provenance checks for the actual bilinear material footprint."""
import numpy as np


def footprint_contamination(source_labels,uv,expected):
    labels = np.asarray(source_labels)
    uv,expected = np.asarray(uv,float),np.asarray(expected)
    if labels.ndim != 2 or uv.shape != (len(expected),2) or not np.isfinite(uv).all():
        raise ValueError('finite UV (N,2), expected (N,) and 2D labels required')
    height,width = labels.shape
    x,y = uv[:,0]*width-.5,(1-uv[:,1])*height-.5
    x0,y0 = np.floor(x).astype(np.int64),np.floor(y).astype(np.int64)
    fx,fy = x-x0,y-y0
    foreign = np.zeros(len(uv))
    for dx,dy,weight in ((0,0,(1-fx)*(1-fy)),(1,0,fx*(1-fy)),
                         (0,1,(1-fx)*fy),(1,1,fx*fy)):
        sampled = labels[(y0+dy)%height,(x0+dx)%width]
        foreign += weight*(sampled!=expected)
    return {'foreign_weight':foreign,'mixed':foreign>1e-5}
