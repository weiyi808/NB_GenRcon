"""Metrics with fixed masks, optional real OCR, and scene-level gates."""
import re
import numpy as np


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, char in enumerate(a, 1):
        current = [i]
        for j, other in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(char != other)))
        previous = current
    return previous[-1]


def replacement_statistics(output, prior, truth, support, text_mask):
    difference = np.abs(output-truth).mean(2)-np.abs(prior-truth).mean(2)
    return {'text_coverage': float(support[text_mask].mean()) if text_mask.any() else None,
            'accepted_improved_fraction': float((difference[support] < -1e-6).mean()) if support.any() else None,
            'accepted_worsened_fraction': float((difference[support] > 1e-6).mean()) if support.any() else None}


class OCR:
    def __init__(self, enabled=True):
        self.engine = None
        self.error = "disabled"
        self.cache = {}
        if enabled:
            try:
                from rapidocr_onnxruntime import RapidOCR
                self.engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
                self.error = None
            except Exception as error:
                self.error = str(error)

    def read(self, rgb):
        import hashlib
        pixels = np.rint(np.clip(rgb, 0, 1)*255).astype(np.uint8)
        key = hashlib.sha256(np.asarray(pixels.shape,dtype=np.int64).tobytes()+pixels.tobytes()).hexdigest()
        if key not in self.cache:
            # Evaluation already has a fixed GT quadrilateral. Re-detecting text
            # in a tiny known crop confounds recognition with detector failure.
            result, _ = self.engine(pixels[...,::-1].copy(), use_det=False)
            self.cache[key] = " ".join(line[0] for line in (result or []))
        return self.cache[key]


def metrics(fixture, output, support, labels, data, true_surface_ids, ocr=None):
    from .synthetic import render
    from .geometry import project
    import cv2
    texture_error = np.abs(output-fixture.texture).mean(2)
    result = {"coverage": float(support.mean()), "surface_mae": float(texture_error.mean()),
              "text_mae": float(texture_error[fixture.text_mask].mean()),
              "support_boundary": int(np.count_nonzero(support[1:] != support[:-1])+
                                      np.count_nonzero(support[:,1:] != support[:,:-1]))}
    result['source_switch_edges'] = int(np.count_nonzero(support[1:] & support[:-1] & (labels[1:] != labels[:-1]))+
                                       np.count_nonzero(support[:,1:] & support[:,:-1] & (labels[:,1:] != labels[:,:-1])))
    accepted_wrong = np.zeros(support.shape, dtype=bool)
    points = fixture.points()
    size = output.shape[0]
    for index, (pose, ids_image) in enumerate(true_surface_ids):
        uv, _ = project(points, pose, fixture.intrinsics)
        uv = uv.reshape(size, size, 2).astype(np.float32)
        sampled = cv2.remap(ids_image.astype(np.float32), uv[...,0], uv[...,1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)
        accepted_wrong |= support & (labels == index) & (sampled != 0)
    result["wrong_surface_fraction"] = float(accepted_wrong.sum()/max(1, support.sum()))
    heldout_errors, text_errors, cer_errors, cer_characters = [], [], 0, 0
    reference_cer_errors = 0
    for index, pose in enumerate(fixture.poses):
        if index % 6 != 5:
            continue
        target, ids = render(fixture, pose)
        prediction, _ = render(fixture, pose, output)
        mask = ids == 0
        heldout_errors.append(float(np.abs(prediction-target)[mask].mean()))
        # Known text quadrilaterals are for evaluation only, not inference.
        for annotation in fixture.labels:
            x0,y0,x1,y1 = annotation["box"]
            corners = np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]], dtype=float)
            world = np.stack([(corners[:,0]/(size-1)-.5)*fixture.width,
                              (.5-corners[:,1]/(size-1))*fixture.height, np.zeros(4)], 1)
            uv, _ = project(world, pose, fixture.intrinsics)
            if not ((uv>=1).all() and (uv<size-2).all()):
                continue
            destination = np.array([[0,0],[x1-x0,0],[x1-x0,y1-y0],[0,y1-y0]], dtype=np.float32)
            warp = cv2.getPerspectiveTransform(uv.astype(np.float32), destination)
            shape = (x1-x0+1,y1-y0+1)
            visible = cv2.warpPerspective(mask.astype(np.float32), warp, shape)
            if visible.mean() < .95:
                continue
            crop = cv2.warpPerspective(prediction, warp, shape)
            reference = cv2.warpPerspective(target, warp, shape)
            text_errors.append(float(np.abs(crop-reference).mean()))
            if ocr and ocr.engine:
                normalize = lambda text: re.sub(r"[^A-Z0-9]", "", text.upper())
                truth = normalize(annotation["text"])
                recognized = normalize(ocr.read(crop))
                cer_errors += edit_distance(truth, recognized)
                reference_cer_errors += edit_distance(truth, normalize(ocr.read(reference)))
                cer_characters += len(truth)
    result.update(heldout_mae=float(np.mean(heldout_errors)),
                  heldout_text_mae=float(np.mean(text_errors)) if text_errors else None,
                  cer=cer_errors/cer_characters if cer_characters else None,
                  reference_cer=reference_cer_errors/cer_characters if cer_characters else None,
                  cer_characters=cer_characters)
    return result


def decision_gate(records, complete_baselines=False, real_data_complete=False):
    """Bootstrap scenes, never correlated views; negative differences are better.

    This is an engineering go/no-go, not a publication significance test. External
    baseline/data flags must be supplied by a verified real-data experiment driver.
    """
    test = [row for row in records if row["split"] == "test"]
    key = lambda r: (r['scene'], r['kind'], r['pixel_rms'], r['seed'], r['requested_coverage'])
    baseline = {key(r): r for r in test if r['method'] == 'hard_tuned'}
    pairs = []
    for row in test:
        other = baseline.get(key(row))
        if row['method'] == 'risk_graph' and other is not None:
            if abs(row['metrics']['coverage']-other['metrics']['coverage']) <= .01:
                pairs.append((row, other))
    noisy = [(a,b) for a,b in pairs if a['pixel_rms'] > 0]
    comparisons = {}
    for metric in ('cer', 'wrong_surface_fraction', 'heldout_text_mae'):
        per_scene = {}
        for a,b in noisy:
            va, vb = a['metrics'].get(metric), b['metrics'].get(metric)
            if va is not None and vb is not None and np.isfinite([va,vb]).all():
                per_scene.setdefault(a['scene'], []).append(va-vb)
        values = np.array([np.mean(v) for v in per_scene.values()])
        ci = None
        if len(values) >= 3:
            draws = np.random.default_rng(20261102).choice(values, (5000,len(values)), replace=True).mean(1)
            ci = np.quantile(draws, [.025,.975]).tolist()
        comparisons[metric] = {'scene_count': len(values),
            'mean_delta': float(values.mean()) if len(values) else None, 'ci95': ci}
    zero = [a['metrics']['heldout_text_mae']-b['metrics']['heldout_text_mae'] for a,b in pairs
            if a['pixel_rms'] == 0 and a['metrics'].get('heldout_text_mae') is not None
            and b['metrics'].get('heldout_text_mae') is not None]
    reasons = []
    if len({a['scene'] for a,b in noisy}) < 3 or len({a['pixel_rms'] for a,b in noisy}) < 2:
        reasons.append('Need >=3 independent test scenes and >=2 nonzero noise levels at matched coverage')
    for metric in ('cer', 'wrong_surface_fraction'):
        ci = comparisons[metric]['ci95']
        if ci is None or ci[1] >= 0:
            reasons.append(f'{metric}: scene-bootstrap upper CI must be negative')
    if not zero or np.mean(zero) > .001:
        reasons.append('Zero-noise text non-regression missing or failed')
    reference_cer = [r['metrics'].get('reference_cer') for r in test]
    if not reference_cer or any(v is None or not np.isfinite(v) or v > .2 for v in reference_cer):
        reasons.append('Clear-reference OCR ceiling missing or CER >0.2')
    mechanism = not reasons
    if not complete_baselines:
        reasons.append('External strong-baseline evaluation pending')
    if not real_data_complete:
        reasons.append('Independent real-dataset evaluation pending')
    return {'network_training_allowed': not reasons, 'mechanism_gate_passed': mechanism,
            'reason': '; '.join(reasons) if reasons else 'All registered gates passed',
            'comparisons': comparisons, 'matched_pairs': len(pairs),
            'zero_noise_text_delta': float(np.mean(zero)) if zero else None,
            'test_scenes': sorted({r['scene'] for r in test}),
            'ocr_available': bool(test) and all(r['metrics'].get('cer') is not None for r in test),
            'status': 'pilot_only_not_publication_evidence' if not real_data_complete else 'real_data_gate'}
