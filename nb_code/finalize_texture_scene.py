"""Repeatable geometry-preserving multi-chunk texture finalization, not auto-promotion."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from nb_code.texture_reliability.protocol_v2 import hash_file


def verify_sources(scene_dir,root,parts):
    from nb_code.texture_projection.cameras import load_camera_bundle
    from nb_code.run_joint_texture_v2 import calibration_identity
    mesh_digest = hash_file(scene_dir/'scene.glb')
    transforms_digest = hash_file(scene_dir/'chunk_transforms.json')
    bundle = None
    checked_images = {}
    for part in parts:
        directory = root/part/'selection'
        report = json.loads((directory/'report.json').read_text())
        if any(hash_file(directory/k)!=v for k,v in report['artifacts'].items()):
            raise ValueError(f'{part}: selection artifact digest mismatch')
        base_dir = Path(report['base'])
        base = json.loads((base_dir/'report.json').read_text())
        expected = base['inputs']
        if mesh_digest!=expected['mesh'] or transforms_digest!=expected['transforms']:
            raise ValueError(f'{part}: current scene geometry/transform differs from cached evidence')
        if expected.get('points') and hash_file(scene_dir/'clean_points.ply')!=expected['points']:
            raise ValueError(f'{part}: current point prior differs from cached evidence')
        if hash_file(base_dir/'regions_and_decisions.npz')!=base['artifacts']['regions_and_decisions.npz']:
            raise ValueError(f'{part}: producer sample mapping digest mismatch')
        if bundle is None:
            bundle = load_camera_bundle(scene_dir/'cameras.json',scene_dir/'chunk_transforms.json')
        cameras = {c.index:c for c in bundle.cameras}
        selected = [cameras[int(i)] for i in base['config']['cameras']]
        if calibration_identity(selected)!=expected['cameras']:
            raise ValueError(f'{part}: camera calibration differs from cached evidence')
        for camera in selected:
            key = str(camera.image_path)
            if key not in checked_images:
                checked_images[key] = hash_file(camera.image_path)
            if checked_images[key]!=expected['images'][str(camera.index)]:
                raise ValueError(f'{part}: source image changed: {camera.index}')


def stage_commands(args):
    if not args.parts or len(set(args.parts))!=len(args.parts) or any(not re.fullmatch(r'chunk_\d{3}',p) for p in args.parts):
        raise ValueError('unique chunk_NNN names required')
    for name in (args.global_name,args.support_name,args.photo_name,args.preview_name):
        if Path(name).name!=name or name in {'.','..','selection','evidence'}:
            raise ValueError('output stage names must be safe, distinct from input directories')
    if len({args.global_name,args.support_name,args.photo_name,args.preview_name})!=4:
        raise ValueError('output stage names must differ')
    shared = ['--scene-dir',str(args.scene_dir)]
    commands = [('scene','reconcile',['nb_code.reconcile_texture_planes',*shared,'--root',str(args.root),
        '--parts',*args.parts,'--output-name',args.global_name,'--integrity-cost',str(args.integrity_cost)])]
    for part in args.parts:
        directory = args.root/part
        commands += [(part,'complete',['nb_code.complete_texture_support',
            '--selection',str(directory/args.global_name),'--original-selection',str(directory/'selection'),
            '--output',str(directory/args.support_name),'--max-color-error',str(args.max_color_error)]),
            (part,'export',['nb_code.export_photo_materials',*shared,'--selection',str(directory/args.support_name),
            '--output',str(directory/args.photo_name),'--max-pixel-error',str(args.max_pixel_error)])]
        if not args.skip_preview:
            if args.comparison_root is None:
                raise ValueError('comparison-root is required unless skip-preview is set')
            commands.append((part,'preview',['nb_code.render_photo_materials',*shared,'--part',part,
                '--glb',str(directory/args.photo_name/f'{part}_photo_native.glb'),
                '--comparison',str(args.comparison_root/'chunks'/part/f'{part}_best_view_atlas.png'),
                '--output',str(directory/args.preview_name),'--cameras',*map(str,args.cameras)]))
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--parts',nargs='+',default=['chunk_006','chunk_007','chunk_008','chunk_009'])
    parser.add_argument('--comparison-root',type=Path)
    parser.add_argument('--global-name',default='coordinated_v2')
    parser.add_argument('--support-name',default='supported_v4')
    parser.add_argument('--photo-name',default='photo_v4')
    parser.add_argument('--preview-name',default='preview_v4')
    parser.add_argument('--integrity-cost',type=float,default=.02)
    parser.add_argument('--max-color-error',type=float,default=6.)
    parser.add_argument('--max-pixel-error',type=float,default=.25)
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--cameras',type=int,nargs='+',default=[11,26,44])
    parser.add_argument('--skip-preview',action='store_true')
    parser.add_argument('--feedback-rounds',type=int,default=2)
    args = parser.parse_args()
    if args.gpu<0 or any(not math.isfinite(v) or v<0 for v in (args.integrity_cost,args.max_color_error,args.max_pixel_error)):
        parser.error('GPU and thresholds must be nonnegative')
    if not 0<=args.feedback_rounds<=10:
        parser.error('feedback-rounds must be between 0 and 10')
    args.root,args.scene_dir = args.root.resolve(),args.scene_dir.resolve()
    if args.comparison_root:
        args.comparison_root = args.comparison_root.resolve()
    commands = stage_commands(args)
    for part in args.parts:
        if not (args.root/part/'selection'/'report.json').is_file():
            parser.error(f'missing {part}/selection; prepare exact-ray evidence and surface selection using 08 first')
    verify_sources(args.scene_dir,args.root,args.parts)
    args.root.mkdir(parents=True,exist_ok=True)
    status_path = args.root/f'finalization_{args.photo_name}.json'
    status = {'scope':'development only; no automatic best-result promotion','network_training_allowed':False,
        'controller_sha256':hash_file(__file__),'steps':[],'parts':args.parts,'status':'running'}
    def persist():
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status,indent=2)+'\n')
        temporary.replace(status_path)
    environment = {**os.environ,'CUDA_VISIBLE_DEVICES':str(args.gpu)}
    final_directories = {part:args.root/part/args.photo_name for part in args.parts}
    feedback_counts = {part:0 for part in args.parts}
    for index,(part,stage,command) in enumerate(commands):
        if stage=='preview':
            command = list(command)
            command[command.index('--glb')+1] = str(final_directories[part]/f'{part}_photo_native.glb')
        log = args.root/f'{part}_{args.photo_name}_{stage}.log'
        step = {'part':part,'stage':stage,'command':command,'log':str(log),'status':'running'}
        status['steps'].append(step)
        persist()
        print(f'{part}: {stage}',flush=True)
        with log.open('a') as stream:
            result = subprocess.run([sys.executable,'-u','-m',*command],stdout=stream,stderr=subprocess.STDOUT,env=environment)
        step.update(exit_code=result.returncode,status='complete' if result.returncode==0 else 'failed')
        if result.returncode:
            status['status'] = 'failed'
            persist()
            raise SystemExit(f'{stage} failed: {log}')
        if stage.startswith('export'):
            directory = Path(command[command.index('--output')+1])
            final_directories[part] = directory
            report = json.loads((directory/'report.json').read_text())
            if report['rejected_atomic_sources'] and feedback_counts[part]<args.feedback_rounds:
                feedback_counts[part] += 1
                round_id = feedback_counts[part]
                selected = args.root/part/f'{args.support_name}_feedback{round_id}'
                exported = args.root/part/f'{args.photo_name}_feedback{round_id}'
                completion = ['nb_code.complete_texture_support','--selection',command[command.index('--selection')+1],
                    '--original-selection',str(args.root/part/'selection'),'--validated-export',str(directory),
                    '--output',str(selected),'--max-color-error',str(args.max_color_error)]
                photo = ['nb_code.export_photo_materials','--scene-dir',str(args.scene_dir),'--selection',str(selected),
                    '--output',str(exported),'--max-pixel-error',str(args.max_pixel_error)]
                commands[index+1:index+1] = [(part,f'complete_feedback{round_id}',completion),(part,f'export_feedback{round_id}',photo)]
        persist()
    status['outputs'] = {}
    for part in args.parts:
        directory = final_directories[part]
        report = json.loads((directory/'report.json').read_text())
        final = directory/f'{part}_photo_native.glb'
        if hash_file(final)!=report['glb_sha256']:
            raise RuntimeError('final GLB digest mismatch')
        status['outputs'][part] = {'glb':str(final),'report':str(directory/'report.json'),
            'glb_sha256':report['glb_sha256'],'projected_faces':report['projected_faces'],
            'complete_predicted_text_regions':report['complete_predicted_text_regions']}
        status['outputs'][part]['feedback_rounds'] = feedback_counts[part]
    status.update(status='complete',promoted=False)
    persist()
    print(f'Completed reproducible development run: {status_path}',flush=True)


if __name__=='__main__':
    main()
