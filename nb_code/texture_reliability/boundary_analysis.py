"""Separate source switching, prior fallback, and physical segmentation boundaries."""
import numpy as np


def check_render_attribution(evidence,actual):
    visible,faces,sources = evidence['visible'],evidence['original_face_ids'],evidence['source_camera']
    if visible.dtype!=bool or visible.ndim!=2 or faces.shape!=visible.shape or sources.shape!=visible.shape:
        raise ValueError('render attribution arrays do not match')
    if not np.issubdtype(faces.dtype,np.integer) or np.any(faces[visible]<0) or np.any(faces[visible]>=len(actual['face_labels'])):
        raise ValueError('render original face identity is invalid')
    labels = actual['face_labels'][faces[visible]]
    if np.any(labels<0) or np.any(labels>len(actual['camera_ids'])):
        raise ValueError('render face source label is invalid')
    expected = np.full(len(labels),-1,np.int32)
    projected = labels>0
    expected[projected] = actual['camera_ids'][labels[projected]-1]
    if not np.array_equal(sources[visible],expected) or np.any(sources[~visible]!=-2) or np.any(faces[~visible]!=-1):
        raise ValueError('render pixel sources disagree with exported face attribution')


def check_analysis_mapping(state,actual,manifest,exported,base,allow_repartition=False):
    count = len(state['face_atom'])
    if exported.get('geometry_preserved') is not True or exported['faces']!=count or len(actual['face_atom'])!=count:
        raise ValueError('analysis/export geometry count or preservation differs')
    if manifest['inputs']['mesh']!=base['inputs']['mesh'] or manifest['part']!=base['config']['part'] or manifest['inputs']['glb']!=exported['glb_sha256']:
        raise ValueError('render/export/reference geometry identity differs')
    if not np.array_equal(state['camera_ids'],actual['camera_ids']):
        raise ValueError('analysis source-camera label order differs')
    ids = actual['face_atom']
    if np.any(ids<0) or np.any(ids>=len(actual['atom_labels'])) or not np.array_equal(actual['face_labels'],actual['atom_labels'][ids]):
        raise ValueError('export face-source attribution is inconsistent')
    changed = not np.array_equal(state['face_atom'],ids)
    if changed and not allow_repartition:
        raise ValueError('analysis partition differs from final export; explicit repartition analysis required')
    return changed


def boundary_statistics(visible,sources,surfaces):
    visible,sources,surfaces = np.asarray(visible),np.asarray(sources),np.asarray(surfaces)
    if visible.dtype!=bool or visible.ndim!=2 or sources.shape!=visible.shape or surfaces.shape!=visible.shape:
        raise ValueError('matched visibility, source and surface images required')
    counts = {k:0 for k in ('new_prior_edges','same_surface_new_prior_edges','camera_switch_edges','physical_surface_edges')}
    masks = {k:np.zeros(visible.shape,bool) for k in counts}
    for axis in (0,1):
        a,b = [slice(None)]*2,[slice(None)]*2
        a[axis],b[axis] = slice(None,-1),slice(1,None)
        a,b = tuple(a),tuple(b)
        valid = visible[a]&visible[b]
        physical = surfaces[a]!=surfaces[b]
        cut = valid&((sources[a]>=0)!=(sources[b]>=0))
        switches = valid&(sources[a]>=0)&(sources[b]>=0)&(sources[a]!=sources[b])
        for key,value in [('new_prior_edges',cut),('same_surface_new_prior_edges',cut&~physical),
                          ('camera_switch_edges',switches),('physical_surface_edges',valid&physical)]:
            counts[key] += int(value.sum())
            masks[key][a] |= value
            masks[key][b] |= value
    return {'counts':counts,'masks':masks}
