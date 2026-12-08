"""Prior/camera alpha expansion for arbitrary weighted Potts region graphs.

Binary moves use PyMaxflow's mature float min-cut engine. Multi-label output is
an expansion-local optimum, not a guarantee of a global minimum. PyMaxflow and
its underlying solver have their own GPL/citation requirements; see usage docs.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointResult:
    labels: np.ndarray
    energy: float
    trace: tuple
    converged: bool


def potts_energy(labels,unary,edges,weights):
    labels = np.asarray(labels)
    return float(unary[np.arange(len(labels)),labels].sum()+
                 weights[labels[edges[:,0]]!=labels[edges[:,1]]].sum())


def expansion_move(labels,alpha,unary,edges,weights):
    import maxflow
    labels = np.asarray(labels)
    a,b = edges[:,0],edges[:,1]
    e00 = weights*(labels[a]!=labels[b])
    e01 = weights*(labels[a]!=alpha)
    e10 = weights*(alpha!=labels[b])
    capacity = .5*(e01+e10-e00)
    if np.any(capacity < -1e-12):
        raise ValueError('non-submodular binary move')
    capacity = np.maximum(capacity,0.)
    keep = unary[np.arange(len(labels)),labels].copy()
    change = unary[:,alpha].copy()
    np.add.at(change,a,e10-e00-capacity)
    np.add.at(change,b,e01-e00-capacity)
    minimum = np.minimum(keep,change)
    keep -= minimum
    change -= minimum
    graph = maxflow.Graph[float](len(labels),len(edges))
    nodes = graph.add_nodes(len(labels))
    graph.add_grid_tedges(nodes,np.ascontiguousarray(change),np.ascontiguousarray(keep))
    graph.add_edges(np.ascontiguousarray(a,np.int64),np.ascontiguousarray(b,np.int64),
                    np.ascontiguousarray(capacity),np.ascontiguousarray(capacity))
    graph.maxflow()
    switch = graph.get_grid_segments(nodes)
    return np.where(switch,alpha,labels).astype(np.int32)


def solve_joint(unary,edges,weights,feasible,max_cycles=20):
    unary = np.asarray(unary,np.float64)
    edges,weights,feasible = np.asarray(edges),np.asarray(weights,np.float64),np.asarray(feasible)
    if unary.ndim != 2 or not len(unary) or not unary.shape[1] or not np.isfinite(unary).all():
        raise ValueError('unary must be nonempty finite (regions,labels)')
    if feasible.dtype != bool or feasible.shape != unary.shape or not feasible[:,0].all():
        raise ValueError('feasibility must match unary with always-available prior')
    if edges.ndim != 2 or edges.shape[1] != 2 or not np.issubdtype(edges.dtype,np.integer):
        raise ValueError('edges must be integer (E,2)')
    if len(edges) and (edges.min()<0 or edges.max()>=len(unary) or (edges[:,0]>=edges[:,1]).any()):
        raise ValueError('edges must contain ordered distinct valid region IDs')
    if weights.shape != (len(edges),) or not np.isfinite(weights).all() or (weights<0).any():
        raise ValueError('weights must be finite and nonnegative')
    if max_cycles<1:
        raise ValueError('max_cycles must be positive')
    shifted = unary-unary.min(1,keepdims=True)
    # All-prior is feasible; exceeding its shifted energy excludes every
    # forbidden label from any accepted feasible solution.
    bound = float(shifted[:,0].sum()+weights.sum()+1.)
    if not np.isfinite(bound) or bound>1e100:
        raise ValueError('energy dynamic range is unsafe')
    costs = np.where(feasible,shifted,bound)
    labels = np.argmin(costs,axis=1).astype(np.int32)
    energy = potts_energy(labels,unary,edges,weights)
    trace = [energy]
    converged = False
    for _ in range(max_cycles):
        changed = False
        for alpha in range(unary.shape[1]):
            proposed = expansion_move(labels,alpha,costs,edges,weights)
            if not feasible[np.arange(len(labels)),proposed].all():
                continue
            value = potts_energy(proposed,unary,edges,weights)
            if value<energy-1e-12:
                labels,energy = proposed,value
                trace.append(energy)
                changed = True
        if not changed:
            converged = True
            break
    return JointResult(labels,energy,tuple(trace),converged)
