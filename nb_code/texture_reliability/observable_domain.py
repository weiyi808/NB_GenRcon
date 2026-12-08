"""Conservative primary-visible background replacement, with text/source invariants."""
import numpy as np
from scipy import sparse

from .surface_v2 import component_ids


def replace_background_domain(adjacency,face_atom,labels,offsets,eligible,protected,primary_labels):
    face_atom,labels,offsets = np.asarray(face_atom),np.asarray(labels),np.asarray(offsets)
    eligible,protected,primary = np.asarray(eligible),np.asarray(protected),np.asarray(primary_labels)
    count = len(face_atom)
    if adjacency.shape!=(count,count) or eligible.shape!=(count,) or protected.shape!=(count,) or primary.shape!=(count,):
        raise ValueError('face-domain arrays and physical adjacency must match')
    if eligible.dtype!=bool or protected.dtype!=bool or offsets.shape!=(len(labels),3):
        raise ValueError('boolean eligibility/protection and per-parent RGB offsets required')
    if not np.issubdtype(face_atom.dtype,np.integer) or not np.issubdtype(primary.dtype,np.integer) or (face_atom<0).any() or (face_atom>=len(labels)).any():
        raise ValueError('integer face/primary identity required')
    before = labels[face_atom]
    changed = eligible&~protected&(before==0)&(primary>0)
    ids = np.flatnonzero(changed)
    updated = face_atom.copy()
    combined_labels,combined_offsets = labels.copy(),offsets.copy()
    if len(ids):
        graph = sparse.triu(adjacency[ids][:,ids],k=1).tocoo()
        same = primary[ids[graph.row]]==primary[ids[graph.col]]
        a,b = graph.row[same],graph.col[same]
        graph = sparse.csr_matrix((np.ones(2*len(a),np.uint8),(np.r_[a,b],np.r_[b,a])),shape=(len(ids),len(ids)))
        components = component_ids(graph)
        regions = int(components.max())+1
        first = np.full(regions,len(ids),np.int64)
        np.minimum.at(first,components,np.arange(len(ids)))
        new_labels = primary[ids[first]]
        updated[ids] = len(labels)+components
        combined_labels = np.r_[labels,new_labels]
        combined_offsets = np.concatenate((offsets,np.zeros((regions,3),offsets.dtype)))
    used,inverse = np.unique(updated,return_inverse=True)
    new_labels,new_offsets = combined_labels[used],combined_offsets[used]
    invariant = protected|(before>0)
    if not np.array_equal(new_labels[inverse[invariant]],before[invariant]) or not np.array_equal(new_offsets[inverse[invariant]],offsets[face_atom[invariant]]):
        raise RuntimeError('background replacement changed protected or already observed source')
    return {'face_atom':inverse.astype(np.int32),'labels':new_labels.astype(np.int32),
        'atom_color_offsets':new_offsets.astype(np.int16),'changed_faces':int(changed.sum()),'changed_mask':changed}
