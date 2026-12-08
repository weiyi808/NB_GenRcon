"""Fixed-denominator metrics; independent labels are never inferred from support."""
import unicodedata

import numpy as np

from .evaluation import edit_distance


def normalize_text(value):
    return ''.join(c for c in unicodedata.normalize('NFKC',value).casefold() if c.isalnum())


def surface_statistics(accepted,target_ids,source_ids):
    accepted,target,source = np.asarray(accepted),np.asarray(target_ids),np.asarray(source_ids)
    if accepted.dtype!=bool or target.shape!=accepted.shape or source.shape!=accepted.shape:
        raise ValueError('matched accepted mask and surface label images required')
    if not np.issubdtype(target.dtype,np.integer) or not np.issubdtype(source.dtype,np.integer):
        raise ValueError('surface labels must be integers: zero unknown, positive physical identity')
    count = int(accepted.sum())
    known = accepted&(target>0)&(source!=0)
    wrong = known&(target!=source)
    known_count,wrong_count = int(known.sum()),int(wrong.sum())
    return {'accepted_pixels':count,'known_surface_pixels':known_count,'unknown_surface_pixels':count-known_count,
        'wrong_surface_pixels':wrong_count,'known_label_fraction':known_count/count if count else None,
        'wrong_surface_rate_known':wrong_count/known_count if known_count else None,
        'wrong_surface_lower_bound':wrong_count/count if count else None,
        'wrong_surface_upper_bound':(wrong_count+count-known_count)/count if count else None,
        'scope':'independent physical surface identity agreement; not a visibility proxy'}


def text_statistics(region_masks,source_cameras,mesh_visible,transcripts,recognized=None,reference=None,complete_threshold=.98):
    cameras,visible = np.asarray(source_cameras),np.asarray(mesh_visible)
    if visible.dtype!=bool or cameras.shape!=visible.shape or cameras.ndim!=2:
        raise ValueError('matched two-dimensional source-camera image and boolean visibility required')
    if not np.isfinite(complete_threshold) or not 0<complete_threshold<=1:
        raise ValueError('complete threshold must be in (0,1]')
    accepted = visible&(cameras>=0)
    occupied = np.zeros(visible.shape,bool)
    rows = []
    ocr_complete = bool(region_masks) and recognized is not None and all(k in recognized for k in region_masks)
    reference_complete = bool(region_masks) and reference is not None and all(k in reference for k in region_masks)
    errors,reference_errors,characters,exact_count,readable_count = 0,0,0,0,0
    for identity,value in region_masks.items():
        mask = np.asarray(value)
        if mask.dtype!=bool or mask.shape!=visible.shape or not mask.any():
            raise ValueError('text masks must be nonempty boolean images in the fixed reference frame')
        if identity not in transcripts or not normalize_text(transcripts[identity]):
            raise ValueError('each evaluated text region needs a nonempty transcript')
        occupied |= mask
        total = int(mask.sum())
        coverage = float(accepted[mask].mean())
        full = coverage>=complete_threshold
        sources = np.unique(cameras[mask&accepted])
        switches = 0
        for axis in (0,1):
            left = [slice(None),slice(None)]
            right = left.copy()
            left[axis],right[axis] = slice(None,-1),slice(1,None)
            left,right = tuple(left),tuple(right)
            switches += int((mask[left]&mask[right]&accepted[left]&accepted[right]&(cameras[left]!=cameras[right])).sum())
        truth = normalize_text(transcripts[identity])
        characters += len(truth)
        exact = None
        if ocr_complete:
            prediction = normalize_text(recognized[identity])
            error = edit_distance(truth,prediction)
            errors += error
            exact = prediction==truth
            exact_count += int(exact)
            readable_count += int(exact and full)
        if reference_complete:
            reference_errors += edit_distance(truth,normalize_text(reference[identity]))
        rows.append({'id':identity,'text_region_pixels':total,'covered_pixels':int((mask&accepted).sum()),
            'coverage':coverage,'complete_replacement':bool(full),'partial_replacement':bool(0<coverage<complete_threshold),
            'source_cameras':sources.tolist(),'source_switch_edges':switches,'ocr_exact':exact})
    count = len(rows)
    return {'regions':rows,'text_regions':count,'characters':characters,'complete_threshold':complete_threshold,
        'mask_semantics':'annotated text region, not necessarily glyph core',
        'text_region_pixels_union':int(occupied.sum()),'covered_text_region_pixels_union':int((accepted&occupied).sum()),
        'text_region_coverage':float(accepted[occupied].mean()) if occupied.any() else None,
        'partial_replacement_rate':sum(r['partial_replacement'] for r in rows)/count if count else None,
        'complete_replacement_rate':sum(r['complete_replacement'] for r in rows)/count if count else None,
        'fully_retained_rate':sum(r['coverage']==0 for r in rows)/count if count else None,
        'multi_source_region_rate':sum(len(r['source_cameras'])>1 for r in rows)/count if count else None,
        'ocr_available_regions':sum(k in (recognized or {}) for k in region_masks),
        'cer':errors/characters if ocr_complete and characters else None,
        'reference_cer':reference_errors/characters if reference_complete and characters else None,
        'region_exact_accuracy':exact_count/count if ocr_complete else None,
        'complete_readable_recovery_rate':readable_count/count if ocr_complete else None}
