"""Evaluation-only annotation rasterization; no calls from inference modules."""
import cv2
import numpy as np

from .measured_evaluation import normalize_text


def polygon_mask(polygon,shape):
    points = np.asarray(polygon,np.float64)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all() or np.any((points<0)|(points>1)):
        raise ValueError('finite normalized polygon within image required')
    pixels = np.rint(points*[shape[1],shape[0]]).astype(np.int32)
    pixels = np.clip(pixels,[0,0],[shape[1]-1,shape[0]-1])
    mask = np.zeros(shape,np.uint8)
    cv2.fillPoly(mask,[pixels],1)
    return mask.astype(bool)


def surface_image(regions,shape):
    image = np.zeros(shape,np.int32)
    conflict = np.zeros(shape,bool)
    for region in regions:
        identity = region['surface_id']
        if not isinstance(identity,int) or identity<=0:
            raise ValueError('positive physical surface ID required')
        mask = polygon_mask(region['polygon_norm'],shape)
        conflict |= mask&(image!=0)&(image!=identity)
        image[mask] = identity
    image[conflict] = 0
    return image


def text_masks(regions,shape,part,require_reviewed):
    masks,truth,excluded = {},{},[]
    occupied = np.zeros(shape,bool)
    for region in regions:
        if part not in region.get('parts',[]):
            continue
        if require_reviewed and not region.get('reviewed'):
            raise ValueError('independently reviewed text annotations required')
        if len(region['parts'])!=1:
            if require_reviewed:
                raise ValueError('cross-chunk text requires composite rendering; cannot drop it from strict denominator')
            excluded.append({'id':region['id'],'reason':'cross-chunk text requires composite rendering'})
            continue
        transcript = region['transcript']
        if not normalize_text(transcript):
            if require_reviewed:
                raise ValueError('empty normalized transcript')
            excluded.append({'id':region['id'],'reason':'machine transcript empty'})
            continue
        mask = polygon_mask(region['quad_norm'],shape)
        if not mask.any():
            raise ValueError('empty text annotation needs review')
        identity = region['id']
        if identity in masks:
            raise ValueError('duplicate text region ID')
        masks[identity],truth[identity] = mask,transcript
        occupied |= mask
    return masks,truth,excluded


def crop_region(rgb,quad,reference_size):
    normalized = np.asarray(quad,np.float32)
    if normalized.shape!=(4,2) or not np.isfinite(normalized).all():
        raise ValueError('finite ordered text quadrilateral required')
    natural = normalized*np.asarray(reference_size)
    width = max(np.linalg.norm(natural[1]-natural[0]),np.linalg.norm(natural[2]-natural[3]))
    height = max(np.linalg.norm(natural[3]-natural[0]),np.linalg.norm(natural[2]-natural[1]))
    scale = min(1.,2048/max(width,height,1))
    width,height = max(2,round(width*scale)),max(2,round(height*scale))
    source = normalized*[rgb.shape[1],rgb.shape[0]]
    destination = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)
    matrix = cv2.getPerspectiveTransform(source.astype(np.float32),destination)
    return cv2.warpPerspective(rgb,matrix,(width,height),borderMode=cv2.BORDER_CONSTANT,borderValue=(41,41,41))
