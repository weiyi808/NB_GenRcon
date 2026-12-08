"""Bind a development texture run to its provided mesh and training input prior."""
import argparse
import json
from pathlib import Path

from nb_code.run_joint_texture_v2 import calibration_identity, experiment_protocol
from nb_code.texture_projection.cameras import load_camera_bundle
from nb_code.texture_reliability.protocol_v2 import hash_file, freeze_protocol, fingerprint, canonical_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path, required=True)
    parser.add_argument('--prior-args', type=Path, required=True)
    parser.add_argument('--scene-id', default='strings360/books')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit-evidence-root',type=Path,
                        help='Audit immutable earlier evidence against this stronger input binding')
    args = parser.parse_args()
    split = json.loads(args.split_manifest.read_text())
    prior = json.loads(args.prior_args.read_text())
    if Path(prior['path']).resolve() != Path(split['output']).resolve():
        raise ValueError('Prior was not built from this isolated training input directory')
    if set(split['train']) & set(split['test']):
        raise ValueError('Training/test overlap')
    root = args.scene_dir
    bundle = load_camera_bundle(root/'cameras.json', root/'chunk_transforms.json')
    cameras = sorted(bundle.cameras, key=lambda c:c.index)
    if prior['num_imgs_per_scene'] < len(cameras):
        raise ValueError('Prior camera count conflicts with saved inference arguments')
    images = {str(c.index):hash_file(c.image_path) for c in cameras}
    conditioning = sorted(set(images.values()))
    heldout = sorted({hash_file(c['image_path']) for c in split['test_cameras']})
    inputs = dict(mesh=hash_file(root/'scene.glb'),
                  transforms=hash_file(root/'chunk_transforms.json'),
                  cameras=calibration_identity(cameras), points=hash_file(root/'clean_points.ply'),
                  images=images)
    protocol = dict(schema_version=2, producer_inputs=inputs,
        prior_args_sha256=hash_file(args.prior_args),
        split_manifest_sha256=hash_file(args.split_manifest),
        geometry_notes=split['sfm_protocol'],
        provenance_limit='Declared manifests plus checked prior input path; not independent build attestation',
        scenes=[dict(id=args.scene_id, family=args.scene_id, split='development',
                     used_for_design=True, conditioning=conditioning, heldout=heldout,
                     prior_views=conditioning, geometry_protocol='provided_geometry')])
    freeze_protocol(args.output, protocol)
    if args.audit_evidence_root:
        transforms = json.loads((root/'chunk_transforms.json').read_text())
        parts = [f'chunk_{int(c["index"]):03d}' for c in transforms['chunks']]
        reports = {}
        for part in parts:
            path = args.audit_evidence_root/part/'evidence/report.json'
            report = json.loads(path.read_text())
            if report['config']['part']!=part or report['fingerprint']!=fingerprint({
                'inputs':report['inputs'],'config':report['config']}):
                raise ValueError(f'Invalid evidence report: {part}')
            experiment_protocol(args.output,root,report['inputs'])
            for key,value in inputs.items():
                if report['inputs'].get(key)!=value:
                    raise ValueError(f'Current producer association differs for {part}: {key}')
            reports[part] = hash_file(path)
        audit = dict(scope='input association audit only; not numerical validation or prior attestation',
                     protocol_sha256=hash_file(args.output),evidence_reports=reports,
                     inputs_match=True)
        audit_path = args.output.with_name(args.output.stem+'.evidence_audit.json')
        payload = canonical_json(audit)+'\n'
        if audit_path.exists():
            if audit_path.read_text()!=payload:
                raise ValueError('Frozen association audit changed')
        else:
            with audit_path.open('x') as stream:
                stream.write(payload)
        print(f'Bound earlier numeric evidence for {len(reports)} chunks without modifying its files')
    print(f'{args.scene_id}: {len(conditioning)} prior/source image identities; {len(heldout)} held-out identities; development only')


if __name__ == '__main__':
    main()
