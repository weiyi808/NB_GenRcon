"""Associate adjacent planar components across chunks without editing geometry."""
import numpy as np


def group_planes(records,max_angle=5.,max_offset=.02,max_gap=.05):
    if not 0<=max_angle<90 or max_offset<0 or max_gap<0:
        raise ValueError('invalid plane grouping tolerances')
    parent = np.arange(len(records))
    def root(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i,a in enumerate(records):
        if not a['planar']:
            continue
        for j in range(i):
            b = records[j]
            if not b['planar']:
                continue
            dot = np.dot(a['normal'],b['normal'])
            if abs(dot)<np.cos(np.deg2rad(max_angle)):
                continue
            sign = 1 if dot>=0 else -1
            if abs(a['offset']-sign*b['offset'])>max_offset:
                continue
            gap = np.maximum(np.maximum(np.asarray(a['low'])-b['high'],np.asarray(b['low'])-a['high']),0)
            if np.linalg.norm(gap)>max_gap:
                continue
            ra,rb = root(i),root(j)
            parent[max(ra,rb)] = min(ra,rb)
    roots = np.array([root(i) for i in range(len(records))])
    return np.unique(roots,return_inverse=True)[1].astype(np.int32)
