"""Pixel-center-correct photograph UVs and a bounded affine interpolation audit."""
import numpy as np


def offset_rgb(image, offset):
    return np.clip(np.asarray(image,dtype=np.int32)+np.asarray(offset,dtype=np.int32),0,255).astype(np.uint8)


def require_unchanged_sources(requested,validated):
    if not np.array_equal(requested,validated):
        raise ValueError('strict export rejected requested sources; no candidate can be promoted')


def material_groups(labels, face_atom, offsets=None):
    labels,face_atom = np.asarray(labels),np.asarray(face_atom)
    shifts = np.zeros((len(labels),3),np.int16) if offsets is None else np.asarray(offsets)
    if shifts.shape!=(len(labels),3) or not np.isfinite(shifts).all() or np.abs(shifts).max(initial=0)>255:
        raise ValueError('finite bounded RGB shifts per atom required')
    shifts = shifts.astype(np.int16).copy()
    shifts[labels==0] = 0
    keys = np.column_stack((labels[face_atom],shifts[face_atom]))
    unique,inverse = np.unique(keys,axis=0,return_inverse=True)
    return {tuple(int(v) for v in key):np.flatnonzero(inverse==i) for i,key in enumerate(unique)}


def cropped_uv(pixels,box):
    pixels = np.asarray(pixels,np.float64)
    x0,y0,x1,y1 = box
    if pixels.ndim!=2 or pixels.shape[1]!=2 or x1<=x0 or y1<=y0 or not np.isfinite(pixels).all():
        raise ValueError('finite source pixels and nonempty crop required')
    return np.column_stack([(pixels[:,0]-x0+.5)/(x1-x0),1-(pixels[:,1]-y0+.5)/(y1-y0)]).astype(np.float32)


def projection_error(triangles,pose,intrinsics):
    triangles = np.asarray(triangles,np.float64)
    barycentric = np.array([[1/3,1/3,1/3],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
    camera = triangles@pose[:3,:3].T+pose[:3,3]
    projected = camera@intrinsics.T
    with np.errstate(divide='ignore',invalid='ignore'):
        uv = projected[:,:,:2]/projected[:,:,2:3]
        points = np.einsum('ki,nij->nkj',barycentric,camera)
        point_uv = points@intrinsics.T
        point_uv = point_uv[:,:,:2]/point_uv[:,:,2:3]
        affine = np.einsum('ki,nij->nkj',barycentric,uv)
        error = np.linalg.norm(point_uv-affine,axis=2).max(1)
    error[(camera[:,:,2]<=0).any(1)|~np.isfinite(error)] = np.inf
    return error


def check_photo_faces(triangles,pose,intrinsics,width,height,rays,rtol=1e-5,max_error=.25):
    triangles = np.asarray(triangles,np.float64)
    if triangles.ndim!=3 or triangles.shape[1:]!=(3,3) or not np.isfinite(triangles).all():
        raise ValueError('finite world-space triangles required')
    if width<2 or height<2 or not np.isfinite(max_error) or max_error<0:
        raise ValueError('valid photo dimensions and finite nonnegative UV guard required')
    barycentric = np.array([[1/3,1/3,1/3],[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
    camera = triangles@pose[:3,:3].T+pose[:3,3]
    homogeneous = camera@intrinsics.T
    with np.errstate(divide='ignore',invalid='ignore'):
        pixels = homogeneous[:,:,:2]/homogeneous[:,:,2:3]
    inside = ((camera[:,:,2]>0)&np.isfinite(pixels).all(2)&(pixels[:,:,0]>=0)&(pixels[:,:,1]>=0)&
        (pixels[:,:,0]<width-1)&(pixels[:,:,1]<height-1)).all(1)
    area = np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    error = projection_error(triangles,pose,intrinsics)
    good = inside&(area>0)&(error<=max_error)
    ids = np.flatnonzero(good)
    if len(ids):
        points = np.einsum('ki,nij->nkj',barycentric,triangles[ids]).reshape(-1,3)
        origin = np.linalg.solve(pose[:3,:3],-pose[:3,3])
        good[ids] &= rays.classify(points,origin,rtol)['visible'].reshape(-1,4).all(1)
    return good,error
