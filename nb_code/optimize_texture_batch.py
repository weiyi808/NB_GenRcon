"""Resumable isolated evidence/refinement/native pipeline; never promotes by coverage."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir',type=Path,required=True)
    parser.add_argument('--detections',type=Path,required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--parts',nargs='+',default=['chunk_007'])
    parser.add_argument('--stage',choices=['collect','refine','native','run'],default='run')
    parser.add_argument('--native-size',type=int,default=4096)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--evidence-map',type=Path,help='Explicit immutable producer caches, validated by refinement')
    parser.add_argument('--protocol',type=Path,help='Explicit producer scene protocol, forwarded during collection')
    parser.add_argument('--comparison-root',type=Path)
    parser.add_argument('--selection-name',default='selection')
    parser.add_argument('--native-name',default='native')
    parser.add_argument('--policy',choices=['text','detail','all'],default='text')
    parser.add_argument('--surface-seed',choices=['text','detail'],default='text')
    parser.add_argument('--proposal-policy',choices=['legacy','typed'],default='legacy')
    parser.add_argument('--cell-size',type=float,default=.15)
    parser.add_argument('--preview-cameras',type=int,nargs='+',default=[11,26,44])
    args = parser.parse_args()
    if any(Path(n).name!=n or n in {'.','..'} for n in (args.selection_name,args.native_name)):
        parser.error('selection/native names must be single directory components')
    names = {f'chunk_{int(entry["index"]):03d}' for entry in json.loads((args.scene_dir/'chunk_transforms.json').read_text())['chunks']}
    if not args.parts or len(set(args.parts))!=len(args.parts) or not set(args.parts)<=names:
        parser.error('parts must be unique scene chunk names')
    mapped = json.loads(args.evidence_map.read_text()) if args.evidence_map else {}
    args.output_root.mkdir(parents=True,exist_ok=True)
    state = {'scope':'development pipeline; acceptance remains explicit', 'parts':{}}
    def persist():
        temporary = args.output_root/'pipeline_state.tmp'
        temporary.write_text(json.dumps(state,indent=2)+'\n')
        temporary.replace(args.output_root/'pipeline_state.json')
    def execute(part,stage,command,directory):
        status = state['parts'][part]
        status.update(stage=stage,status='running')
        persist()
        print(f'{part}: {stage}',flush=True)
        with (directory/f'{stage}.log').open('a') as log:
            result = subprocess.run([sys.executable,'-u','-m',*command],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            status.update(status='failed',exit_code=result.returncode)
            persist()
            raise RuntimeError(f'{part} {stage} failed; see {directory}/{stage}.log')
    for part in args.parts:
        directory = args.output_root/part
        directory.mkdir(exist_ok=True)
        evidence = Path(mapped[part]) if part in mapped else directory/'evidence'
        refined,native = directory/args.selection_name,directory/args.native_name
        state['parts'][part] = {'status':'pending','evidence':str(evidence),'native':str(native)}
        persist()
        try:
            if args.stage in {'collect','run'} and part not in mapped:
                command = ['nb_code.run_joint_texture_v2','--scene-dir',str(args.scene_dir),
                    '--detections',str(args.detections),'--output',str(evidence),'--part',part,
                    '--visibility-mode','ray','--device',args.device,'--proposal-policy',args.proposal_policy,
                    '--cell-size',str(args.cell_size)]
                if args.protocol:
                    command += ['--protocol',str(args.protocol)]
                execute(part,'collect',command,directory)
            if args.stage in {'refine','run'}:
                execute(part,'refine',['nb_code.refine_texture_evidence','--scene-dir',str(args.scene_dir),
                    '--base',str(evidence),'--detections',str(args.detections),'--output',str(refined),
                    '--policy',args.policy,'--surface-seed',args.surface_seed,'--offset-limit','0',
                    '--source-policy','surface','--surface-background'],directory)
            if args.stage in {'native','run'}:
                execute(part,'native',['nb_code.rebake_texture','--scene-dir',str(args.scene_dir),
                    '--experiment',str(refined),'--output',str(native),'--size',str(args.native_size),'--gutter','16'],directory)
                command = ['nb_code.render_texture_comparison','--scene-dir',str(args.scene_dir),'--part',part,
                    '--atlas',f'candidate={native / "joint_atlas.png"}',
                    '--cameras',*map(str,args.preview_cameras),'--output-dir',str(directory/'preview')]
                if args.comparison_root:
                    previous = args.comparison_root/'chunks'/part/f'{part}_best_view_atlas.png'
                    if previous.is_file():
                        command += ['--atlas',f'previous_best={previous}']
                execute(part,'preview',command,directory)
            state['parts'][part].update(status='complete',promoted=False)
            persist()
        except RuntimeError as error:
            print(str(error),flush=True)
    if any(p['status']=='failed' for p in state['parts'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
