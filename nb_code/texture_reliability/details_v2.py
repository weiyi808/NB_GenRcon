"""Nonoverlapping physical atoms from input-only face detection proposals."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .surface_v2 import component_ids


@dataclass(frozen=True)
class DetailProposal:
    camera_id: int
    proposal_id: str
    faces: np.ndarray
    confidence: float
    kind: str = 'input_text_detector'


@dataclass(frozen=True)
class AtomicRegions:
    face_atom: np.ndarray
    area: np.ndarray
    is_detail: np.ndarray
    edges: np.ndarray
    boundary_weight: np.ndarray
    is_text: np.ndarray


def _proposal_groups(proposals,face_count):
    rows,columns = [],[]
    for index,proposal in enumerate(proposals):
        ids = np.asarray(proposal.faces)
        if ids.ndim != 1 or not np.issubdtype(ids.dtype,np.integer) or not len(ids):
            raise ValueError('proposal faces must be nonempty integer IDs')
        if ids.min()<0 or ids.max()>=face_count or not np.isfinite(proposal.confidence) or not 0<=proposal.confidence<=1:
            raise ValueError('invalid proposal face or confidence')
        if proposal.kind not in {'input_text_detector','input_edge_region'}:
            raise ValueError('unknown input proposal kind')
        ids = np.unique(ids)
        rows.append(np.full(len(ids),index,np.int32))
        columns.append(ids)
    if not proposals:
        return np.empty(0,np.int32),None
    membership = sparse.csr_matrix((np.ones(sum(map(len,columns)),np.int32),
        (np.concatenate(rows),np.concatenate(columns))),shape=(len(proposals),face_count))
    sizes = np.diff(membership.indptr)
    overlap = sparse.triu(membership@membership.T,k=1).tocoo()
    parent = np.arange(len(proposals))
    cameras = [{p.camera_id} for p in proposals]
    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    candidates = []
    for a,b,count in zip(overlap.row,overlap.col,overlap.data):
        ratio = count/min(sizes[a],sizes[b])
        if ratio>=.6 and proposals[a].camera_id != proposals[b].camera_id and proposals[a].kind==proposals[b].kind:
            candidates.append((-ratio,int(a),int(b)))
    for _,a,b in sorted(candidates):
        a,b = root(a),root(b)
        if a != b and not cameras[a]&cameras[b]:
            a,b = min(a,b),max(a,b)
            parent[b] = a
            cameras[a] |= cameras[b]
    return np.array([root(i) for i in range(len(proposals))],np.int32),membership


def partition_atoms(surface,proposals,cell_size=.1):
    if not np.isfinite(cell_size) or cell_size<=0:
        raise ValueError('cell_size must be finite and positive')
    count = len(surface.face_area)
    roots,membership = _proposal_groups(proposals,count)
    owner = np.full(count,-1,np.int32)
    owner_text = np.zeros(count,bool)
    priority = np.full(count,-np.inf)
    if proposals:
        for index,p in enumerate(proposals):
            ids = membership.indices[membership.indptr[index]:membership.indptr[index+1]]
            score = p.confidence/np.sqrt(len(ids))
            text = p.kind=='input_text_detector'
            better = (text&~owner_text[ids])|((owner_text[ids]==text)&(score>priority[ids]))
            owner[ids[better]] = roots[index]
            owner_text[ids[better]] = text
            priority[ids[better]] = score
    cells = np.floor((surface.centers-surface.centers.min(0))/cell_size).astype(np.int64)
    keys = np.column_stack([owner>=0,np.where(owner>=0,owner,surface.face_surface),
                            np.where(owner_text[:,None],0,cells)])
    _,buckets = np.unique(keys,axis=0,return_inverse=True)
    upper = sparse.triu(surface.adjacency,k=1).tocoo()
    a,b = upper.row,upper.col
    keep = buckets[a] == buckets[b]
    adjacency = sparse.csr_matrix((np.ones(2*keep.sum(),np.uint8),
        (np.r_[a[keep],b[keep]],np.r_[b[keep],a[keep]])),shape=(count,count))
    face_atom = component_ids(adjacency)
    region_count = int(face_atom.max())+1
    area = np.bincount(face_atom,weights=surface.face_area,minlength=region_count)
    detail = np.zeros(region_count,bool)
    np.logical_or.at(detail,face_atom,owner>=0)
    text = np.zeros(region_count,bool)
    np.logical_or.at(text,face_atom,owner_text)
    different = face_atom[a] != face_atom[b]
    edges = np.sort(np.column_stack([face_atom[a[different]],face_atom[b[different]]]),axis=1)
    edges,inverse = np.unique(edges,axis=0,return_inverse=True)
    lengths = np.sqrt(np.minimum(surface.face_area[a[different]],surface.face_area[b[different]]))
    weights = np.bincount(inverse,weights=lengths,minlength=len(edges))
    scale = max(float(np.linalg.norm(np.ptp(surface.centers,axis=0))),1e-12)
    return AtomicRegions(face_atom,area,detail,edges.astype(np.int32),weights/scale,text)
