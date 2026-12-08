"""Run a scene-split causal pilot, with training-only risk fitting and held-out views."""
import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from nb_code.texture_reliability.synthetic import make_fixture, render
from nb_code.texture_reliability.geometry import perturb
from nb_code.texture_reliability.policies import observations, training_rows, ridge_fit, choose_sources
from nb_code.texture_reliability.evaluation import OCR, metrics, decision_gate


def split(scene_id):
    return "train" if scene_id < 6 else "validation" if scene_id < 9 else "test"


def save_image(path, image):
    Image.fromarray(np.rint(np.clip(image,0,1)*255).astype(np.uint8)).save(path)


def run(args):
    cv2.setNumThreads(1)
    output = args.output.resolve()
    if (output / "records.jsonl").exists():
        raise ValueError("choose a fresh output directory; records already exist")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": "planar-causal-v2-known-crop-recognition", "size": args.size,
        "scene_split": {str(i):split(i) for i in range(12)}, "pixel_rms": args.levels,
        "seeds": args.seeds, "kinds": args.kinds, "coverage": args.coverage,
        "views": {"conditioning": [i for i in range(24) if i%6<4],
                  "validation": [i for i in range(24) if i%6==4],
                  "test": [i for i in range(24) if i%6==5]},
        "calibration_seeds": {"train":999,"validation":998},
        "software": {"python":platform.python_version(),"numpy":np.__version__,"opencv":cv2.__version__},
        "source_sha256": {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in [Path(__file__),*sorted(Path(__file__).parent.joinpath('texture_reliability').glob('*.py'))]},
        "limitations": ["Planar analytic fixtures, not general indoor reconstructions",
                        "Blurred/missing-text prior is synthetic, not GenRecon output",
                        "9-point image-plane visibility proxy, not calibrated SLAM covariance",
                        "Applied perturbation scale is supplied, not autonomously estimated",
                        "Bias shares a perturbation direction but is RMS-rescaled per camera",
                        "Synthetic annotations contain Latin text only, not Chinese characters",
                        "External strong baselines are not yet included"]}
    (output / "protocol.json").write_text(json.dumps(manifest, indent=2)+"\n")
    fixtures = [make_fixture(i, args.size) for i in range(12)]
    frames = {}
    for fixture in fixtures:
        directory = output / f"scene_{fixture.scene_id:02d}"
        directory.mkdir()
        save_image(directory / "ground_truth.png", fixture.texture)
        save_image(directory / "synthetic_prior.png", fixture.prior)
        (directory / "text_annotations.json").write_text(json.dumps(fixture.labels, indent=2)+"\n")
        frames[fixture.scene_id] = {i:render(fixture, pose) for i,pose in enumerate(fixture.poses) if i%6<4}

    def data_for(fixture, level, seed, kind):
        camera_ids = sorted(frames[fixture.scene_id])
        calibration_points = fixture.points()[::max(1,args.size*args.size//256)]
        poses = [perturb(fixture.poses[i], calibration_points, fixture.intrinsics, level,
                         seed*1000+(0 if kind=="bias" else i), kind=kind)
                 for i in camera_ids]
        images = [frames[fixture.scene_id][i][0] for i in camera_ids]
        data = observations(fixture, images, poses, level)
        truth_ids = [(pose, frames[fixture.scene_id][i][1]) for pose,i in zip(poses,camera_ids)]
        return data, truth_ids

    rows, targets = [], []
    for fixture in fixtures[:6]:
        for level in (0., 1., 4.):
            data, _ = data_for(fixture, level, 999, "mixed")
            x, y = training_rows(fixture, data)
            rows.append(x)
            targets.append(y)
    coefficients = ridge_fit(np.concatenate(rows), np.concatenate(targets))
    np.save(output / "risk_coefficients.npy", coefficients)

    # Tune the hard policy and graph weight on validation scenes only.
    thresholds = (.01,.025,.05,.1,.2,1.)
    smoothnesses = (0.,.001,.005,.02)
    validation_costs = {"threshold":{}, "smoothness":{}}
    validation_data = {f.scene_id: data_for(f, 1., 998, "mixed")[0] for f in fixtures[6:9]}
    for key, values in (("threshold", thresholds), ("smoothness", smoothnesses)):
        for value in values:
            errors = []
            for fixture in fixtures[6:9]:
                data = validation_data[fixture.scene_id]
                image, support, _ = choose_sources(fixture, data,
                    "hard_tuned" if key=="threshold" else "risk_graph", .75,
                    coefficients=coefficients, threshold=value if key=="threshold" else .05,
                    smoothness=value if key=="smoothness" else 0.)
                # Penalize failure to attain coverage, preventing tuning by fallback.
                errors.append(float(np.abs(image-fixture.texture).mean())+max(0.,.75-support.mean()))
            validation_costs[key][str(value)] = float(np.mean(errors))
    best_threshold = min(thresholds, key=lambda value: validation_costs["threshold"][str(value)])
    best_smoothness = min(smoothnesses, key=lambda value: validation_costs["smoothness"][str(value)])
    (output / "validation_selection.json").write_text(json.dumps({"costs":validation_costs,
        "threshold":best_threshold, "smoothness":best_smoothness}, indent=2)+"\n")
    ocr = OCR(enabled=not args.no_ocr)
    records = []
    with (output / "records.jsonl").open("w") as stream:
        for fixture in fixtures[6:]:
            for kind in args.kinds:
                for level in args.levels:
                    for seed in args.seeds:
                        data, truth_ids = data_for(fixture, level, seed, kind)
                        for coverage in args.coverage:
                            for method in ("hard_fixed","hard_tuned","uncertainty","risk","risk_graph"):
                                image, support, labels = choose_sources(fixture, data, method, coverage,
                                    coefficients, best_threshold if method=="hard_tuned" else .05,
                                    smoothness=best_smoothness if method=="risk_graph" else 0.)
                                measurement = metrics(fixture,image,support,labels,data,truth_ids,ocr)
                                row = {"scene":fixture.scene_id,"split":split(fixture.scene_id),
                                    "kind":kind,"pixel_rms":level,"seed":seed,"requested_coverage":coverage,
                                    "method":method,"metrics":measurement}
                                records.append(row)
                                stream.write(json.dumps(row, allow_nan=False)+"\n")
                                stream.flush()
                                if kind==args.kinds[0] and level in (0.,2.) and seed==args.seeds[0] and coverage==args.coverage[-1]:
                                    directory = output/f"scene_{fixture.scene_id:02d}"
                                    save_image(directory/f"{method}_noise{level:g}.png", image)
                                    save_image(directory/f"{method}_noise{level:g}_support.png", np.repeat(support[...,None],3,axis=2).astype(float))
                                    palette = np.random.default_rng(123).random((len(data['colors']),3))
                                    sources = palette[labels]
                                    sources[~support] = .15
                                    save_image(directory/f"{method}_noise{level:g}_sources.png", sources)
                        print(f"scene={fixture.scene_id} kind={kind} px={level} seed={seed}: measured", flush=True)
    gate = decision_gate(records)
    gate["ocr_error"] = ocr.error
    (output / "gate.json").write_text(json.dumps(gate, indent=2)+"\n")
    rows = ["# Controlled texture reliability pilot", "",
            "This is mechanism evidence on analytic fixtures, not a GenRecon or publication benchmark.", "",
            f"Records: {len(records)}; OCR available: {ocr.engine is not None}.", "",
            f"Network training allowed: {gate['network_training_allowed']}. {gate['reason']}", "",
            "| Method | Test held-out MAE | Test text MAE | Actual coverage | Wrong surface | CER |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method in ("hard_fixed","hard_tuned","uncertainty","risk","risk_graph"):
        subset = [r["metrics"] for r in records if r["split"]=="test" and r["method"]==method]
        mean = lambda key: np.mean([r[key] for r in subset if r[key] is not None]) if any(r[key] is not None for r in subset) else None
        values = [mean(key) for key in ("heldout_mae","heldout_text_mae","coverage","wrong_surface_fraction","cer")]
        rows.append("| "+method+" | "+" | ".join("unavailable" if v is None else f"{v:.5f}" for v in values)+" |")
    (output/"report.md").write_text("\n".join(rows)+"\n")
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--levels", type=float, nargs="+", default=[0.,.25,.5,1.,2.,4.])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0,1,2,3,4])
    parser.add_argument("--kinds", choices=["mixed","rotation","translation","bias"], nargs="+", default=["rotation","translation","bias"])
    parser.add_argument("--coverage", type=float, nargs="+", default=[.25,.5,.75,.9])
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    if args.size < 64 or args.size%8:
        parser.error("size must be >=64 and divisible by 8")
    if not all(np.isfinite(v) and v>=0 for v in args.levels) or not all(0<=v<=1 for v in args.coverage):
        parser.error('levels must be finite/nonnegative and coverage must be in [0,1]')
    if any(seed<0 for seed in args.seeds):
        parser.error('seeds must be nonnegative')
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
