"""Physical face connectivity with optional conservative point-normal hints."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from nb_code.texture_projection.regions import build_face_regions


@dataclass(frozen=True)
class SurfaceGraph:
    face_surface: np.ndarray
    centers: np.ndarray
    face_area: np.ndarray
    adjacency: sparse.csr_matrix
    point_supported: np.ndarray
    point_distance: np.ndarray


def component_ids(adjacency):
    count, labels = connected_components(adjacency,directed=False)
    minimum = np.full(count,len(labels),np.int64)
    np.minimum.at(minimum,labels,np.arange(len(labels)))
    order = np.argsort(minimum,kind='stable')
    remap = np.empty(count,np.int32)
    remap[order] = np.arange(count,dtype=np.int32)
    return remap[labels]


def _point_hints(points, centers, normals, max_distance):
    points = np.asarray(points,np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('point hints must be finite (N,3) coordinates in mesh world frame')
    supported = np.zeros(len(centers),bool)
    distances = np.full(len(centers),np.inf)
    hints = np.zeros_like(normals)
    if len(points) < 3:
        return supported,distances,hints
    points = points[::max(1,int(np.ceil(len(points)/200000)))]
    tree = cKDTree(points)
    distances, nearest = tree.query(centers,workers=1)
    sample = points[::max(1,len(points)//10000)]
    spacing = tree.query(sample,k=2,workers=1)[0][:,1]
    positive = spacing[spacing>0]
    radius = float(max_distance) if max_distance is not None else (3*float(np.median(positive)) if len(positive) else 0.)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError('point hint radius must be finite and nonnegative')
    if radius == 0:
        return supported,distances,hints
    unique, inverse = np.unique(nearest,return_inverse=True)
    point_normals = np.zeros((len(unique),3))
    reliable = np.zeros(len(unique),bool)
    for start in range(0,len(unique),5000):
        stop = min(start+5000,len(unique))
        ids = tree.query(points[unique[start:stop]],k=min(12,len(points)),workers=1)[1]
        neighborhoods = points[ids]
        centered = neighborhoods-neighborhoods.mean(1,keepdims=True)
        covariance = np.einsum('nki,nkj->nij',centered,centered)
        eigenvalues,eigenvectors = np.linalg.eigh(covariance)
        point_normals[start:stop] = eigenvectors[:,:,0]
        reliable[start:stop] = (eigenvalues[:,1]>1e-12) & (eigenvalues[:,0] <= .1*eigenvalues[:,1])
    hints = point_normals[inverse]
    agreement = np.abs(np.einsum('ij,ij->i',hints,normals))
    supported = reliable[inverse] & (distances<=radius) & (agreement>=np.cos(np.deg2rad(35)))
    return supported,distances,hints


def build_surfaces(vertices,faces,points=None,normal_angle=20.,point_max_distance=None):
    vertices = np.asarray(vertices,dtype=np.float32)
    faces = np.asarray(faces)
    if not np.issubdtype(faces.dtype,np.integer) or (faces.size and (faces.min()<0 or faces.max()>np.iinfo(np.int32).max)):
        raise ValueError('face indices must be nonnegative int32-compatible integers')
    faces = faces.astype(np.int32,copy=False)
    base = build_face_regions(vertices,faces,normal_angle,connect_uv_seams=True)
    triangles = vertices.astype(np.float64)[faces]
    centers = triangles.mean(1)
    cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    lengths = np.linalg.norm(cross,axis=1)
    normals = np.divide(cross,lengths[:,None],out=np.zeros_like(cross),where=lengths[:,None]>0)
    supported,distances = np.zeros(len(faces),bool),np.full(len(faces),np.inf)
    adjacency = base.face_adjacency
    if points is not None:
        supported,distances,hints = _point_hints(points,centers,normals,point_max_distance)
        upper = sparse.triu(adjacency,k=1).tocoo()
        left,right = upper.row,upper.col
        difference = np.abs(np.einsum('ij,ij->i',hints[left],hints[right]))
        keep = ~(supported[left] & supported[right] & (difference<np.cos(np.deg2rad(35))))
        a,b = left[keep],right[keep]
        adjacency = sparse.csr_matrix((np.ones(2*len(a),np.uint8),
            (np.r_[a,b],np.r_[b,a])),shape=adjacency.shape)
    return SurfaceGraph(component_ids(adjacency),centers,base.face_area,adjacency,supported,distances)
