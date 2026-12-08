"""Frozen experiment roles and explicit prior/reference evaluation limitations."""
import hashlib
import json
from pathlib import Path

import numpy as np


DEVELOPMENT_SCENES = {f'synthetic_v1/scene{i:02d}' for i in range(12)} | {
    'eth3d/office', 'eth3d/delivery_area', 'strings360/books', 'strings360/extinguisher',
    'genrecon/2F-DT-part01_zup'}


def canonical_json(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):
            digest.update(block)
    return digest.hexdigest()


def _ids(values, name):
    if not isinstance(values,list) or any(not isinstance(v,str) or not v for v in values):
        raise ValueError(f'{name} must be a list of nonempty content/scene identifiers')
    if len(set(values)) != len(values):
        raise ValueError(f'{name} contains duplicate identifiers')
    return set(values)


def audit_protocol(document):
    if document.get('schema_version') != 2 or not document.get('scenes'):
        raise ValueError('nonempty schema_version 2 scene protocol required')
    families, scene_ids, reasons, image_splits = {}, set(), [], {}
    for scene in document['scenes']:
        identity, family, split = scene['id'], scene['family'], scene['split']
        if not isinstance(identity,str) or not identity or identity in scene_ids:
            raise ValueError('scene identifiers must be nonempty and unique')
        scene_ids.add(identity)
        if not isinstance(family,str) or not family:
            raise ValueError('scene family is required')
        if split not in {'development','train','validation','test'}:
            raise ValueError('unknown scene split')
        if split == 'test' and (identity in DEVELOPMENT_SCENES or scene.get('used_for_design') is not False):
            raise ValueError('development or unspecified design exposure cannot be a new test')
        if split != 'development':
            old = families.setdefault(family,split)
            if old != split:
                raise ValueError(f'family leakage across splits: {family}')
        conditioning = _ids(scene['conditioning'],'conditioning')
        heldout = _ids(scene['heldout'],'heldout')
        if not conditioning or conditioning & heldout:
            raise ValueError('conditioning must be nonempty and cannot overlap heldout')
        for image in conditioning|heldout:
            old_splits = image_splits.setdefault(image,set())
            combined = old_splits|{split}
            if ('test' in combined and len(combined)>1) or {'train','validation'}<=combined:
                raise ValueError('image identity leakage across scene splits')
            old_splits.add(split)
        if split == 'development':
            reasons.append(f'{identity}: development evidence')
        if not heldout:
            reasons.append(f'{identity}: no heldout views')
        prior = scene.get('prior_views')
        if prior is None:
            reasons.append(f'{identity}: unknown prior input provenance')
        elif not _ids(prior,'prior_views') <= conditioning:
            reasons.append(f'{identity}: prior used non-conditioning views')
        if scene.get('geometry_protocol') != 'provided_geometry':
            reasons.append(f'{identity}: geometry input protocol not declared')
    return {'strict_texture_holdout':not reasons,'limitations':reasons,
            'provenance_check':'declared_manifest_only; prior build must be independently verified',
            'scope':'given-geometry texture evaluation' if not reasons else 'diagnostic_only',
            'network_training_allowed':False,'protocol_sha256':fingerprint(document)}


def freeze_protocol(path, document):
    audit_protocol(document)
    path = Path(path)
    payload = canonical_json(document)+'\n'
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('x') as stream:
            stream.write(payload)
    except FileExistsError:
        if canonical_json(json.loads(path.read_text())) != canonical_json(document):
            raise ValueError('protocol is frozen; choose a new experiment directory') from None
    return fingerprint(document)


def audit_references(records, max_cer=.2):
    if not np.isfinite(max_cer) or max_cer < 0:
        raise ValueError('max_cer must be finite and nonnegative')
    difficult, ids, total = [], set(), 0
    for record in records:
        identity, cer, count = record['id'], record['cer'], record['characters']
        if identity in ids or not isinstance(identity,str) or not identity:
            raise ValueError('reference identifiers must be unique nonempty strings')
        ids.add(identity)
        if not isinstance(count,int) or isinstance(count,bool) or count <= 0:
            raise ValueError('reference character counts must be positive integers')
        if not np.isfinite(cer) or cer < 0:
            raise ValueError('reference CER must be finite and nonnegative')
        total += count
        if cer > max_cer:
            difficult.append(identity)
    return {'total_regions':len(records),'total_characters':total,'difficult_ids':difficult,
            'reference_threshold':float(max_cer),'all_references_readable':bool(records) and not difficult,
            'policy':'Difficult references remain in the end-to-end denominator and separate stratum'}
