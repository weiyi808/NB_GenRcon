"""Run selected chunks sequentially with validated resume and isolated outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from nb_code.full_scene_texture import (
    FullSceneConfig, build_bake_command, build_current_input_summary,
    discover_chunk_names, validate_resumable_chunk, write_chunk_completion_marker,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parts", nargs="+", default=["chunk_006", "chunk_008", "chunk_009"])
    parser.add_argument("--flat-surface-score-floor", type=float, default=1.)
    args = parser.parse_args()
    available = discover_chunk_names(args.scene_dir / "chunk_transforms.json")
    if any(name not in available for name in args.parts):
        parser.error("unknown chunk")
    config = FullSceneConfig(
        scene_dir=args.scene_dir.resolve(), output_dir=args.output_dir.resolve(),
        python=Path(sys.executable), padding_pixels=0, sample_chunk=100000,
        region_min_camera_coverage=.3, connect_uv_seams=True, recover_subpixel_faces=True,
        flat_surface_score_floor=args.flat_surface_score_floor,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = build_current_input_summary(config)
    reports = {}
    for part in args.parts:
        validation = validate_resumable_chunk(config, part, current_inputs=inputs)
        if not validation.valid:
            with (args.output_dir / f"{part}.log").open("w") as log:
                subprocess.run(build_bake_command(config, part), stdout=log, stderr=subprocess.STDOUT, check=True)
            write_chunk_completion_marker(config, part, inputs)
            validation = validate_resumable_chunk(config, part, current_inputs=inputs)
        if not validation.valid:
            raise RuntimeError(validation.reason)
        reports[part] = validation.report
        print(f"{part}: validated", flush=True)
    (args.output_dir / "trial_reports.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
