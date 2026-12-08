"""Matched-view detail evidence and bounded single-source color correction."""
import cv2
import numpy as np


def edge_gain(source,prior):
    def gradient(rgb):
        gray = np.asarray(rgb,np.float32).mean(2)
        gray = cv2.GaussianBlur(gray,(0,0),.6)
        x = cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=.125)
        y = cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=.125)
        return np.hypot(x,y)
    if source.shape!=prior.shape or source.ndim!=3 or source.shape[2]!=3:
        raise ValueError('matched RGB images required')
    return cv2.GaussianBlur(gradient(source)-gradient(prior),(0,0),1.)


def surface_offsets(source,prior,surface_ids,background,limit=20.,min_samples=32):
    source,prior = np.asarray(source),np.asarray(prior)
    ids,background = np.asarray(surface_ids),np.asarray(background)
    if source.shape!=prior.shape or source.shape!=(len(ids),3) or background.shape!=ids.shape or background.dtype!=bool:
        raise ValueError('colors (N,3), integer surface ids and boolean background required')
    if not np.issubdtype(ids.dtype,np.integer) or ids.min()<0 or not np.isfinite(limit) or limit<0:
        raise ValueError('invalid surface ID or color bound')
    offsets = np.zeros((int(ids.max())+1,3),np.float32)
    selected = np.flatnonzero(background)
    selected = selected[np.argsort(ids[selected],kind='stable')]
    starts = np.r_[0,np.flatnonzero(np.diff(ids[selected]))+1,len(selected)] if len(selected) else [0]
    for start,stop in zip(starts[:-1],starts[1:]):
        take = selected[start:stop]
        if len(take)<min_samples:
            continue
        # Quantile fit uses only low-detail supported samples; no RGB averaging
        # across cameras or high-frequency residual overlay is introduced.
        difference = prior[take].astype(np.float32)-source[take].astype(np.float32)
        offsets[ids[take[0]]] = np.clip(np.median(difference,axis=0),-limit,limit)
    return offsets


def apply_offsets(colors,surface_ids,offsets):
    return np.rint(np.clip(np.asarray(colors,np.float32)+offsets[surface_ids],0,255)).astype(np.uint8)
