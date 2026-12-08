"""Full-scene depth compatibility and input detection projection helpers."""
import cv2
import numpy as np


def depth_compatible(points_camera,vertices_camera,faces,face_image,intrinsics_norm,rtol=1e-5):
    if not np.isfinite(rtol) or not 0<rtol<=1e-3:
        raise ValueError('depth rtol must be in (0,1e-3]')
    points_camera = np.asarray(points_camera,dtype=np.float64)
    height,width = face_image.shape
    projected = points_camera@np.asarray(intrinsics_norm).T
    uv = np.divide(projected[:,:2],projected[:,2:3],out=np.full((len(projected),2),np.nan),where=projected[:,2:3]!=0)
    uv *= [width,height]
    z = points_camera[:,2]
    valid = np.isfinite(uv).all(1)&(z>0)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<width-1)&(uv[:,1]<height-1)
    offsets = np.flatnonzero(valid)
    # Four neighboring visibility pixels conservatively cover the sampling
    # footprint. Plane depth is evaluated on the exact ray, not pixel-center z.
    for start in range(0,len(offsets),100000):
        take = offsets[start:start+100000]
        ray = points_camera[take]/z[take,None]
        base = np.floor(uv[take]).astype(np.int64)
        keep = np.ones(len(take),bool)
        for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
            visible = face_image[base[:,1]+dy,base[:,0]+dx]
            available = (visible>=0)&(visible<len(faces))
            safe = np.maximum(visible,0)
            if not available.all():
                safe = np.where(available,safe,0)
            triangles = np.asarray(vertices_camera)[np.asarray(faces)[safe]].astype(np.float64)
            normal = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
            length = np.linalg.norm(normal,axis=1)
            normal = np.divide(normal,length[:,None],out=np.zeros_like(normal),where=length[:,None]>0)
            denominator = np.einsum('ij,ij->i',normal,ray)
            surface_z = np.divide(np.einsum('ij,ij->i',normal,triangles[:,0]),denominator,
                out=np.full(len(take),np.nan),where=np.abs(denominator)>1e-12)
            keep &= available&np.isfinite(surface_z)&(surface_z>0)&(np.abs(surface_z-z[take])<=rtol*np.maximum(z[take],1e-6))
        valid[take] = keep
    return valid


def detection_label_image(detections,size):
    result = np.zeros((size,size),np.int32)
    def area(item):
        return abs(cv2.contourArea(np.asarray(item[1]['quad_norm'],np.float32)))
    # Smaller predictions own overlaps; the atom builder separately resolves
    # multi-view proposals and disallows same-camera conflicting merges.
    for index,detection in sorted(enumerate(detections,1),key=area,reverse=True):
        quad = np.asarray(detection['quad_norm'],np.float64)
        if quad.shape != (4,2) or not np.isfinite(quad).all():
            raise ValueError('input detection quadrilateral must be finite (4,2)')
        cv2.fillConvexPoly(result,np.rint(np.clip(quad,0,1)*(size-1)).astype(np.int32),index)
    return result


def proposal_face_ids(label_image,uv_norm,face_ids,valid):
    height,width = label_image.shape
    uv = np.asarray(uv_norm)
    inside = np.asarray(valid)&np.isfinite(uv).all(1)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<1)&(uv[:,1]<1)
    points = np.floor(uv[inside]*[width,height]).astype(int)
    labels = label_image[points[:,1],points[:,0]]
    faces = np.asarray(face_ids)[inside]
    return {int(label):np.unique(faces[labels==label]) for label in np.unique(labels) if label>0}


def complete_surface_proposals(label_image,face_uv_norm,face_depth,face_surface,seeds):
    """Infer membership independently of atlas resolution and hard visibility.

    Trusted visible seeds admit physical surfaces. All faces of those surfaces
    inside the input proposal belong to its core, including hidden/UV-unsampled
    faces. Candidate feasibility is a separate later check.
    """
    height,width = label_image.shape
    uv = np.asarray(face_uv_norm)
    inside = np.isfinite(uv).all(1)&(np.asarray(face_depth)>0)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<1)&(uv[:,1]<1)
    labels = np.zeros(len(uv),np.int32)
    pixels = np.floor(uv[inside]*[width,height]).astype(np.int64)
    labels[inside] = label_image[pixels[:,1],pixels[:,0]]
    result = {}
    for label,seed_faces in seeds.items():
        surfaces = np.unique(face_surface[seed_faces])
        members = np.flatnonzero((labels==label)&np.isin(face_surface,surfaces))
        if len(members):
            result[label] = members
    return result
