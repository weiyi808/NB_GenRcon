"""Export locked guard selections without refilling rejected surfaces."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from nb_code.texture_reliability.artifact_integrity import verify_artifacts
from nb_code.texture_reliability.protocol_v2 import hash_file


def export_command(scene_dir, root, part):
    if not re.fullmatch(r'chunk_\d{3}', part):
        raise ValueError('Safe chunk_NNN part names required')
    return [sys.executable, '-u', '-m', 'nb_code.export_photo_materials',
            '--scene-dir', str(scene_dir), '--selection', str(root / part / 'selection'),
            '--output', str(root / part / 'photo'), '--max-pixel-error', '.25',
            '--require-all-sources']


def verify_selection_bindings(root, report):
    expected = report.get('selection_reports')
    if not isinstance(expected, dict) or set(expected) != set(report['parts']):
        raise ValueError('Root audit must bind every guard selection report')
    for part, digest in expected.items():
        export_command(Path('.'), root, part)
        directory = root / part / 'selection'
        path = directory / 'report.json'
        if hash_file(path) != digest:
            raise ValueError(f'{part}: selection does not belong to this guard audit')
        verify_artifacts(directory, json.loads(path.read_text()))


def publish(scene_dir, root):
    from nb_code.merge_photo_scene import merge_photo_scene
    scene_dir, root = Path(scene_dir).resolve(), Path(root).resolve()
    report = json.loads((root / 'report.json').read_text())
    verify_artifacts(root, report)
    verify_selection_bindings(root, report)
    root_digest = hash_file(root / 'report.json')
    if report['inputs']['scene'] != hash_file(scene_dir / 'scene.glb'):
        raise ValueError('Guard scene changed')
    output = root / 'scene_track_guard.glb'
    if output.exists() or output.with_suffix('.report.json').exists():
        raise FileExistsError(output)
    status_path = root / 'finalization_guard.json'
    status = dict(status='running', scope='development guard ablation; no automatic promotion',
                  parts=sorted(report['parts']), outputs={}, guard_report_sha256=hash_file(root / 'report.json'))
    for part in status['parts']:
        if hash_file(root / 'report.json') != root_digest:
            raise ValueError('Guard audit changed during export')
        verify_selection_bindings(root, report)
        command = export_command(scene_dir, root, part)
        selection = root / part / 'selection'
        verify_artifacts(selection, json.loads((selection / 'report.json').read_text()))
        print(f'{part}: export locked guard', flush=True)
        with (root / f'{part}_export.log').open('a') as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
        directory = root / part / 'photo'
        exported = json.loads((directory / 'report.json').read_text())
        verify_artifacts(directory, exported)
        if exported['rejected_atomic_sources']:
            raise ValueError('Strict locked-source export unexpectedly rejected guarded decisions')
        glb = directory / f'{part}_photo_native.glb'
        status['outputs'][part] = dict(glb=str(glb), report=str(directory / 'report.json'),
                                      glb_sha256=hash_file(glb), projected_faces=exported['projected_faces'])
        status_path.write_text(json.dumps(status, indent=2) + '\n')
    status['status'] = 'complete'
    if hash_file(root / 'report.json') != root_digest:
        raise ValueError('Guard audit changed during export')
    verify_selection_bindings(root, report)
    status_path.write_text(json.dumps(status, indent=2) + '\n')
    merge_photo_scene(status_path, output)
    print(f'Merged guard scene: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    publish(args.scene_dir, args.root)


if __name__ == '__main__':
    main()
