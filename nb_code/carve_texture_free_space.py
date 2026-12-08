"""Remove grossly contradicted occluders; preserve every retained GLB buffer."""
import argparse
import json
from pathlib import Path

import numpy as np
from pygltflib import GLTF2

from nb_code.export_track_guard_scene import verify_selection_bindings
from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.glb_filter import filter_glb_faces, primitive_indices
from nb_code.texture_reliability.protocol_v2 import hash_file
from nb_code.texture_reliability.track_guard import aggregate_track_risk, compact_surface_ids


def carve(args):
    if args.output.exists():
        raise FileExistsError('Choose a fresh geometry ablation directory')
    audit = json.loads((args.audit / 'report.json').read_text())
    verify_artifacts(args.audit, audit)
    verify_selection_bindings(args.audit, audit)
    status = json.loads(args.finalization.read_text())
    merged_path = args.source.with_suffix('.report.json')
    merged = json.loads(merged_path.read_text())
    if (status['status'] != 'complete' or set(status['parts']) != set(audit['parts']) or
            audit['inputs']['finalization'] != hash_file(args.finalization) or
            merged['finalization_sha256'] != hash_file(args.finalization) or
            merged['glb_sha256'] != hash_file(args.source)):
        raise ValueError('Audit, merged GLB and finalized sources must describe the same run')
    config = {key:audit['config'][key] for key in
              ['depth_rtol', 'min_points', 'min_cameras', 'contradiction_fraction']}
    with np.load(args.audit / 'track_votes.npz', allow_pickle=False) as data:
        risk = aggregate_track_risk(data['surface'], data['point'], data['camera'], data['parameter'],
                                    audit['total_surfaces'], **config)
        if not np.array_equal(risk['blocked'], data['blocked']):
            raise ValueError('Stored geometry risk differs from recomputed track votes')
    masks, removed, source_hashes = {}, {}, {}
    offset = 0
    for name in audit['parts']:
        entry = status['outputs'][name]
        source_report_path = Path(entry['report'])
        report = json.loads(source_report_path.read_text())
        verify_artifacts(source_report_path.parent, report)
        if (report['glb_sha256'] != entry['glb_sha256'] or
                merged['sources'][name]['sha256'] != entry['glb_sha256'] or
                hash_file(source_report_path) != audit['inputs'][name]['export_report']):
            raise ValueError('Immutable source material partition differs from audited geometry')
        selection = Path(report['selection'])
        if hash_file(selection / 'report.json') != audit['inputs'][name]['selection_report']:
            raise ValueError('Audited source selection changed')
        parent = json.loads((selection / 'report.json').read_text())
        verify_artifacts(selection, parent)
        with np.load(selection / 'regions_and_decisions.npz', allow_pickle=False) as data:
            atom_surface, face_atom = data['atom_surface'], data['face_atom']
        with np.load(source_report_path.parent / 'decisions.npz', allow_pickle=False) as data:
            if not np.array_equal(data['face_atom'], face_atom):
                raise ValueError('Finalized face order differs from parent selection')
        local, keys = compact_surface_ids(atom_surface)
        blocked = risk['blocked'][offset:offset + len(keys)]
        if not np.array_equal(keys[blocked], audit['parts'][name]['blocked_surfaces']):
            raise ValueError('Surface layout differs from collected audit')
        offset += len(keys)
        reject = blocked[local[face_atom]]
        with np.load(source_report_path.parent / 'face_partition.npz', allow_pickle=False) as partition:
            seen = []
            for mesh_name in partition.files:
                ids = partition[mesh_name]
                if mesh_name in masks or ids.ndim != 1 or (ids < 0).any() or (ids >= len(face_atom)).any():
                    raise ValueError('Invalid or duplicated source material partition')
                masks[mesh_name] = ~reject[ids]
                seen.append(ids)
            if not np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(face_atom))):
                raise ValueError('Source material faces must cover the part exactly once')
        removed[name] = dict(faces_before=len(reject), faces_removed=int(reject.sum()),
                             removed_surfaces=keys[blocked].tolist())
        source_hashes[name] = hash_file(source_report_path)
    if offset != audit['total_surfaces']:
        raise ValueError('Audit surface layout incomplete')
    gltf = GLTF2().load(str(args.source))
    if len(gltf.meshes) != len(masks):
        raise ValueError('Merged GLB material meshes differ from source partitions')
    for mesh in gltf.meshes:
        if len(mesh.primitives) != 1 or len(primitive_indices(gltf, mesh.primitives[0])) // 3 != len(masks[mesh.name]):
            raise ValueError('Merged GLB face order/partition contract differs')
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'keep_faces.npz', **masks)
    result = filter_glb_faces(args.source, args.output / 'scene_free_space.glb', masks)
    result.update(scope='training free-space geometry cleanup ablation; not automatic promotion',
                  audit_config=audit['config'], parts=removed,
                  inputs=dict(audit_report=hash_file(args.audit / 'report.json'),
                              source=hash_file(args.source), source_merge_report=hash_file(merged_path),
                              finalization=hash_file(args.finalization), source_reports=source_hashes,
                              code=hash_file(__file__), helper=hash_file(Path(__file__).parent / 'texture_reliability/glb_filter.py')),
                  limitations=['No new geometry is created; removal may reveal holes',
                               'Coarse chunk-local surfaces may over-remove correct geometry',
                               'SfM ancestry is full-view; not independent train-only SfM',
                               'Track depth contradiction is a proxy, not GT error-surface annotation'],
                  network_training_allowed=False,
                  artifacts={name:hash_file(args.output / name) for name in
                             ['scene_free_space.glb', 'scene_free_space.report.json', 'keep_faces.npz']})
    (args.output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key:result[key] for key in ['faces_before', 'faces_after', 'removed_faces', 'parts']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['audit', 'source', 'finalization', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    carve(parser.parse_args())


if __name__ == '__main__':
    main()
