"""All observed-atom baseline from frozen ray candidates, without text/gain gating."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.protocol_v2 import hash_file, fingerprint


def choose_observed_labels(feasible, quality, excluded=None):
    feasible, quality = np.asarray(feasible), np.asarray(quality)
    if (feasible.dtype != bool or feasible.ndim != 2 or feasible.shape[1] < 2
            or quality.shape != (feasible.shape[1]-1, feasible.shape[0])
            or not np.isfinite(quality).all() or not feasible[:, 0].all()):
        raise ValueError('finite camera-by-atom quality and boolean atom-by-label feasibility required')
    available = feasible.copy()
    if excluded is not None:
        excluded = np.asarray(excluded)
        if excluded.dtype != bool or excluded.shape != available.shape or excluded[:, 0].any():
            raise ValueError('exclusions must match feasibility and cannot exclude prior')
        available &= ~excluded
    scores = np.where(available[:, 1:], quality.T, -np.inf)
    labels = (np.argmax(scores, axis=1)+1).astype(np.int32)
    labels[~available[:, 1:].any(axis=1)] = 0
    return labels


def validate_cache_pool(state, feasible, expected_camera_ids):
    ids = np.asarray(state['camera_ids'])
    expected = np.asarray(expected_camera_ids)
    if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer)
            or len(np.unique(ids)) != len(ids) or not np.array_equal(ids, expected)
            or feasible.ndim != 2 or feasible.shape[1] != len(ids)+1):
        raise ValueError('cached candidates must cover the exact ordered frozen camera pool')
    choose_observed_labels(feasible, state['view_quality'])


def load_reference(directory):
    report = json.loads((directory/'report.json').read_text())
    verify_artifacts(directory, report)
    base_dir = Path(report['base'])
    base = json.loads((base_dir/'report.json').read_text())
    if base['fingerprint'] != fingerprint({'inputs':base['inputs'], 'config':base['config']}):
        raise ValueError('base fingerprint mismatch')
    if base['config']['visibility_mode'] != 'ray':
        raise ValueError('full-scene ray evidence required')
    verify_artifacts(base_dir, base)
    with np.load(directory/'regions_and_decisions.npz', allow_pickle=False) as z:
        state = {k:z[k] for k in z.files}
    with np.load(base_dir/'regions_and_decisions.npz', allow_pickle=False) as z:
        for key in ['face_atom', 'camera_ids', 'sample_offsets', 'sample_atoms']:
            if not np.array_equal(state[key], z[key]):
                raise ValueError(f'reference/base mapping mismatch: {key}')
        feasible = z['feasible'].copy()
    # Producer feasibility precedes text/gain policy; refined feasibility does not.
    choose_observed_labels(feasible, state['view_quality'])
    return report, state, feasible


def write_selection(directory, reference, state, feasible, excluded, sources):
    labels = choose_observed_labels(feasible, state['view_quality'], excluded)
    available = feasible & ~excluded
    config = {'method':'all-observed-atom-best-quality-v1', 'text_or_gain_gate':False,
              'color_correction':False, 'camera_tie_break':'cached order',
              'source_hashes':sources, 'excluded_pairs':int(excluded.sum())}
    signature = fingerprint({'config':config, 'labels':labels.tolist(), 'code':hash_file(__file__)})
    directory.mkdir(parents=True, exist_ok=False)
    saved = {**state, 'labels':labels, 'feasible':available,
             'atom_color_offsets':np.zeros((len(labels), 3), np.int16)}
    np.savez_compressed(directory/'regions_and_decisions.npz', **saved)
    area = state['atom_area']
    report = {'base':reference['base'], 'fingerprint':signature, 'config':config,
              'scope':'all observed atomic regions; not guaranteed full surface coverage',
              'selected_atoms':int((labels > 0).sum()), 'atoms':len(labels),
              'selected_atom_area_fraction':float(area[labels > 0].sum()/area.sum()),
              'surface_color_offsets':{}, 'network_training_allowed':False,
              'artifacts':{'regions_and_decisions.npz':hash_file(directory/'regions_and_decisions.npz')}}
    (directory/'report.json').write_text(json.dumps(report, indent=2)+'\n')


def run(args):
    from nb_code.scannetpp_pilot import verify_input
    from nb_code.texture_projection.cameras import load_camera_bundle

    args.scene_dir, args.reference, args.output = (
        p.resolve() for p in (args.scene_dir, args.reference, args.output))
    local = getattr(args, 'local_scene', False)
    if local and args.input is not None:
        raise ValueError('Local conditioning mode does not accept a ScanNet++ input split')
    if not local and args.input is None:
        raise ValueError('A frozen ScanNet++ input split is required unless --local-scene is explicit')
    bundle = load_camera_bundle(args.scene_dir/'cameras.json', args.scene_dir/'chunk_transforms.json')
    split_hash = None
    if not local:
        args.input = args.input.resolve()
        manifest = verify_input(args.input)
        if ([c.image_path.name for c in bundle.cameras] != manifest['train']
                or len(bundle.cameras) != 8):
            raise ValueError('texture camera pool must equal the frozen eight input images')
        split_hash = hash_file(args.input/'split_manifest.json')
    if args.output.exists():
        raise FileExistsError('Choose a fresh output directory; baseline runs are immutable')
    transforms = json.loads((args.scene_dir/'chunk_transforms.json').read_text())
    parts = sorted(f'chunk_{int(c["index"]):03d}' for c in transforms['chunks'])
    args.output.mkdir(parents=True)
    status = {'status':'running', 'parts':parts, 'outputs':{}, 'steps':[],
              'scope':('local conditioning-only all-observed-atom baseline; no held-out evaluation' if local
                       else 'all-observed-atom baseline, not official paper evaluation'),
              'split_sha256':split_hash, 'local_scene':local,
              'camera_count':len(bundle.cameras),
              'source_sha256':{n:hash_file(args.scene_dir/n) for n in ['scene.glb', 'cameras.json', 'chunk_transforms.json']},
              'limitations':['Existing atomic partition limits coverage',
                             'Four interior rays and sampled affine UV checks are not continuous visibility proof',
                             ('All provided photos are conditioning inputs; prior ancestry is not independent' if local
                              else 'Frozen full-view COLMAP ancestry is shared with the original baseline')]}
    status_path = args.output/'finalization.json'

    def persist():
        status_path.write_text(json.dumps(status, indent=2)+'\n')

    persist()
    for part in parts:
        reference_dir = args.reference/part/'selection'
        reference, state, feasible = load_reference(reference_dir)
        validate_cache_pool(state, feasible, [c.index for c in bundle.cameras])
        base = Path(reference['base'])
        sources = {'reference':hash_file(reference_dir/'report.json'),
                   'base':hash_file(base/'report.json'),
                   'producer_state':hash_file(base/'regions_and_decisions.npz')}
        excluded = np.zeros_like(feasible)
        for attempt in range(feasible.shape[1]):
            selected = args.output/part/f'selection_{attempt:02d}'
            exported = args.output/part/f'photo_{attempt:02d}'
            write_selection(selected, reference, state, feasible, excluded, sources)
            command = [sys.executable, '-u', '-m', 'nb_code.export_photo_materials',
                       '--scene-dir', str(args.scene_dir), '--selection', str(selected),
                       '--output', str(exported), '--max-pixel-error', '0.25']
            print(f'{part}: export attempt {attempt+1}', flush=True)
            log = args.output/part/f'export_{attempt:02d}.log'
            with log.open('w') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            status['steps'].append({'part':part, 'attempt':attempt, 'command':command,
                                    'exit_code':result.returncode, 'log':str(log)})
            if result.returncode:
                status['status'] = 'failed'
                persist()
                raise RuntimeError(f'export failed: {log}')
            report = json.loads((exported/'report.json').read_text())
            rejected = report['rejected_atomic_sources']
            print(f'{part}: projected {report["projected_faces"]}/{report["faces"]}, '
                  f'rejected pairs {len(rejected)}', flush=True)
            if not rejected:
                status['outputs'][part] = {'glb':str(exported/f'{part}_photo_native.glb'),
                    'report':str(exported/'report.json'), 'glb_sha256':report['glb_sha256'],
                    'projected_faces':report['projected_faces'], 'faces':report['faces']}
                persist()
                break
            old_count = excluded.sum()
            for pair in rejected:
                excluded[int(pair['atom']), int(pair['label'])] = True
            if excluded.sum() <= old_count:
                raise RuntimeError('source rejection made no progress')
            persist()
        else:
            raise RuntimeError(f'{part}: all camera retries exhausted')
    status['status'] = 'complete'
    status['projected_faces'] = sum(v['projected_faces'] for v in status['outputs'].values())
    status['faces'] = sum(v['faces'] for v in status['outputs'].values())
    status['projected_face_fraction'] = status['projected_faces']/status['faces']
    persist()
    if getattr(args,'binary_merge',False):
        from nb_code.merge_photo_scene_binary import merge_photo_scene_binary as merge
    else:
        from nb_code.merge_photo_scene import merge_photo_scene as merge
    merge(status_path, args.output/'scene_photo_native.glb')
    print(json.dumps({k:status[k] for k in ['projected_faces', 'faces', 'projected_face_fraction']}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--input', type=Path, help='Frozen ScanNet++ split directory (default strict mode)')
    parser.add_argument('--local-scene', action='store_true', help='Explicit conditioning-only local scene; no eight-camera or held-out claim')
    parser.add_argument('--binary-merge',action='store_true',help='Stream static native GLBs without decoding/recompressing textures')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
