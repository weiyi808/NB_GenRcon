"""Candidate evidence cache and indivisible sampled-core replacement contracts."""
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .protocol_v2 import fingerprint, hash_file, canonical_json


ARRAY_NAMES = {'atom_ids','weights','valid','colors','benefit','camera_ids','prior','visibility_reason'}
FORBIDDEN = {'ground_truth','target_rgb','transcript','heldout_rgb','text_gt','true_surface_ids','test_labels'}


def _check_metadata(value):
    if isinstance(value,dict):
        if FORBIDDEN & set(value):
            raise ValueError('forbidden evaluation evidence in inference cache')
        for child in value.values():
            _check_metadata(child)
    elif isinstance(value,list):
        for child in value:
            _check_metadata(child)


def aggregate_candidates(atom_ids,weights,valid,benefit):
    ids = np.asarray(atom_ids)
    weights,valid,benefit = np.asarray(weights),np.asarray(valid),np.asarray(benefit)
    if ids.ndim != 1 or not len(ids) or not np.issubdtype(ids.dtype,np.integer) or ids.min()<0:
        raise ValueError('atom IDs must be nonempty nonnegative integers')
    if weights.shape != ids.shape or not np.isfinite(weights).all() or (weights<=0).any():
        raise ValueError('sample weights must be positive and finite')
    if valid.dtype != bool or valid.ndim != 2 or valid.shape[1] != len(ids) or benefit.shape != valid.shape:
        raise ValueError('valid/benefit must have shape (cameras,samples); valid must be bool')
    if not np.isfinite(benefit).all():
        raise ValueError('benefits must be finite')
    regions = int(ids.max())+1
    counts = np.bincount(ids,minlength=regions)
    unary = np.zeros((regions,len(valid)+1),np.float64)
    feasible = np.ones(unary.shape,bool)
    for camera in range(len(valid)):
        missing = np.bincount(ids,weights=~valid[camera],minlength=regions)
        feasible[:,camera+1] = (counts>0)&(missing==0)
        unary[:,camera+1] = -np.bincount(ids,weights=benefit[camera]*weights,minlength=regions)
    return unary,feasible


def compose_atomic(prior,atom_ids,labels,camera_ids,observations):
    prior,ids,labels,camera_ids = map(np.asarray,(prior,atom_ids,labels,camera_ids))
    if prior.dtype != np.uint8 or prior.shape != (len(ids),4) or ids.ndim != 1 or not np.issubdtype(ids.dtype,np.integer):
        raise ValueError('prior must be uint8 (samples,4), atom_ids integer (samples,)')
    if not np.issubdtype(labels.dtype,np.integer) or labels.ndim != 1 or (labels<0).any() or (labels>len(camera_ids)).any():
        raise ValueError('invalid atom labels')
    if len(ids) and (ids.min()<0 or ids.max()>=len(labels)):
        raise ValueError('atom IDs out of label range')
    if len(np.unique(camera_ids))!=len(camera_ids):
        raise ValueError('camera IDs must be unique')
    resolved = labels.copy()
    rejected = []
    for column,camera in enumerate(camera_ids,1):
        atoms = np.flatnonzero(resolved==column)
        if not len(atoms):
            continue
        if int(camera) not in observations:
            bad = atoms
        else:
            colors,valid = observations[int(camera)]
            if colors.shape != (len(ids),3) or colors.dtype != np.uint8 or valid.shape != ids.shape or valid.dtype != bool:
                raise ValueError('observation does not match cached sample contract')
            bad = np.intersect1d(atoms,np.unique(ids[~valid]))
        for atom in bad:
            rejected.append((int(atom),column))
        resolved[bad] = 0
    output = prior.copy()
    pixel_labels = resolved[ids]
    source = np.full(len(ids),-1,np.int32)
    for column,camera in enumerate(camera_ids,1):
        selected = pixel_labels==column
        if selected.any():
            output[selected,:3] = observations[int(camera)][0][selected]
            source[selected] = camera
    return {'rgba':output,'support':source>=0,'source':source,'labels':resolved,'rejected':rejected}


def save_candidate_cache(path,metadata,arrays):
    _check_metadata(metadata)
    if not set(arrays)<=ARRAY_NAMES:
        raise ValueError('forbidden array in inference cache')
    for array in arrays.values():
        if np.asarray(array).dtype.hasobject:
            raise ValueError('object arrays are forbidden')
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    staging = Path(tempfile.mkdtemp(prefix=f'.{path.name}.',dir=path.parent))
    try:
        np.savez_compressed(staging/'arrays.npz',**arrays)
        manifest = {'schema_version':2,'metadata':metadata,'fingerprint':fingerprint(metadata),
                    'arrays_sha256':hash_file(staging/'arrays.npz')}
        (staging/'manifest.json').write_text(canonical_json(manifest)+'\n')
        os.rename(staging,path)
    finally:
        shutil.rmtree(staging,ignore_errors=True)


def load_candidate_cache(path,expected_metadata):
    _check_metadata(expected_metadata)
    path = Path(path)
    manifest = json.loads((path/'manifest.json').read_text())
    if manifest.get('schema_version') != 2 or manifest['fingerprint'] != fingerprint(expected_metadata) or fingerprint(manifest['metadata']) != manifest['fingerprint']:
        raise ValueError('candidate cache fingerprint mismatch')
    if hash_file(path/'arrays.npz') != manifest['arrays_sha256']:
        raise ValueError('candidate cache array digest mismatch')
    with np.load(path/'arrays.npz',allow_pickle=False) as archive:
        if not set(archive.files)<=ARRAY_NAMES:
            raise ValueError('forbidden array in inference cache')
        return {name:archive[name] for name in archive.files}
