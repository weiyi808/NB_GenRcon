"""Shared surface source with exact binary keep/replace decisions per atom."""
import numpy as np

from .joint_v2 import JointResult, solve_joint, potts_energy


def integrity_unary(unary,active,mass,feasible,cost):
    if not np.isfinite(cost) or cost<0:
        raise ValueError('integrity cost must be finite and nonnegative')
    result = np.array(unary,np.float64,copy=True)
    recoverable = np.asarray(active)&np.any(feasible[:,1:],axis=1)
    result[recoverable,0] += cost*np.asarray(mass)[recoverable]
    return result


def solve_surface_anchors(unary,edges,weights,feasible,atom_surface):
    unary,edges,weights = np.asarray(unary),np.asarray(edges),np.asarray(weights)
    atom_surface = np.asarray(atom_surface)
    if atom_surface.shape!=(len(unary),) or not np.issubdtype(atom_surface.dtype,np.integer) or (atom_surface<0).any():
        raise ValueError('nonnegative physical surface ID per atom required')
    if len(edges) and np.any(atom_surface[edges[:,0]]!=atom_surface[edges[:,1]]):
        raise ValueError('anchor graph must not cross physical surface boundaries')
    labels = np.zeros(len(unary),np.int32)
    for surface in np.unique(atom_surface):
        ids = np.flatnonzero(atom_surface==surface)
        selected_edges = atom_surface[edges[:,0]]==surface
        mapping = np.full(len(unary),-1,np.int32)
        mapping[ids] = np.arange(len(ids))
        local_edges,local_weights = mapping[edges[selected_edges]],weights[selected_edges]
        best_energy = float(unary[ids,0].sum())
        best_labels = np.zeros(len(ids),np.int32)
        candidates = np.flatnonzero(np.any(feasible[ids,1:]&(unary[ids,1:]<unary[ids,:1]),axis=0))+1
        for camera in candidates:
            cost = unary[ids][:,[0,camera]]
            allowed = feasible[ids][:,[0,camera]]
            result = solve_joint(cost,local_edges,local_weights,allowed)
            if result.energy<best_energy-1e-12:
                best_energy = result.energy
                best_labels = np.where(result.labels>0,camera,0).astype(np.int32)
        labels[ids] = best_labels
    energy = potts_energy(labels,unary,edges,weights)
    return JointResult(labels,energy,(float(unary[:,0].sum()),energy),True)
