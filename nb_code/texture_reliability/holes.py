"""Complete-source hole proposals with independently checked background compatibility."""
import numpy as np


def enclosed_source_holes(labels,edges,min_neighbors=2):
    neighbors = [[] for _ in labels]
    for a,b in edges:
        neighbors[a].append(int(b))
        neighbors[b].append(int(a))
    result = {}
    for atom in np.flatnonzero(np.asarray(labels)==0):
        ids = np.unique(np.asarray(neighbors[atom],dtype=np.int64))
        sources = np.asarray(labels)[ids]
        positive = sources[sources>0]
        if len(positive)>=min_neighbors and len(np.unique(positive))==1:
            result[int(atom)] = int(positive[0])
    return result


def compatible_offset(anchor,candidate,limit=30.):
    anchor,candidate = np.asarray(anchor,float),np.asarray(candidate,float)
    if anchor.shape!=candidate.shape or anchor.ndim!=2 or anchor.shape[1]!=3 or not len(anchor):
        raise ValueError('matched RGB background samples required')
    difference = anchor-candidate
    offset = np.clip(np.median(difference,axis=0),-limit,limit)
    return np.rint(offset).astype(np.int16),float(np.median(np.abs(difference-offset).mean(1)))
