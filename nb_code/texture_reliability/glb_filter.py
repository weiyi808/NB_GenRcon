"""Remove selected triangles by replacing only GLB index accessors."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from pygltflib import GLTF2, Accessor, BufferView

from .protocol_v2 import hash_file


def primitive_indices(gltf, primitive):
    if primitive.mode not in (None, 4) or primitive.indices is None or primitive.extensions:
        raise ValueError('Uncompressed indexed triangle primitives required')
    accessor = gltf.accessors[primitive.indices]
    types = {5121:np.dtype('u1'), 5123:np.dtype('<u2'), 5125:np.dtype('<u4')}
    if accessor.type != 'SCALAR' or accessor.sparse or accessor.componentType not in types:
        raise ValueError('Dense unsigned scalar index accessor required')
    view = gltf.bufferViews[accessor.bufferView]
    dtype = types[accessor.componentType]
    offset = (view.byteOffset or 0) + (accessor.byteOffset or 0)
    stride = view.byteStride or dtype.itemsize
    if view.buffer != 0 or accessor.count % 3 or stride < dtype.itemsize:
        raise ValueError('Malformed embedded triangle index accessor')
    if offset + max(0, accessor.count - 1) * stride + dtype.itemsize > (view.byteOffset or 0) + view.byteLength:
        raise ValueError('Index accessor exceeds its buffer view')
    return np.ndarray((accessor.count,), dtype=dtype, buffer=gltf.binary_blob(),
                      offset=offset, strides=(stride,)).copy()


def filter_glb_faces(source, output, keep_faces):
    source, output = Path(source), Path(output)
    report_path = output.with_suffix('.report.json')
    if output.suffix.lower() != '.glb' or source.resolve() == output.resolve():
        raise ValueError('A distinct GLB output is required')
    if output.exists() or report_path.exists():
        raise FileExistsError(output)
    source_hash = hash_file(source)
    original = GLTF2().load(str(source))
    if (len(original.buffers) != 1 or original.buffers[0].uri is not None or
            original.skins or original.animations or any(getattr(node, 'weights', None) for node in original.nodes)):
        raise ValueError('Static single-buffer embedded GLB required')
    names = [mesh.name for mesh in original.meshes]
    if len(set(names)) != len(names) or set(names) != set(keep_faces):
        raise ValueError('Exactly one mask per uniquely named source mesh required')
    filtered = copy.deepcopy(original)
    old_blob = original.binary_blob()
    blob = bytearray(old_blob)
    masks_digest = hashlib.sha256()
    meshes, mesh_mapping, expected, counts = [], {}, {}, {}
    for index, mesh in enumerate(filtered.meshes):
        if len(mesh.primitives) != 1:
            raise ValueError('Single primitive per material mesh required')
        primitive = mesh.primitives[0]
        indices = primitive_indices(original, original.meshes[index].primitives[0])
        mask = np.asarray(keep_faces[mesh.name])
        if mask.dtype != np.bool_ or mask.shape != (len(indices) // 3,):
            raise ValueError('Boolean per-triangle mask shape differs from source')
        masks_digest.update(json.dumps([mesh.name, len(mask)]).encode('utf-8'))
        masks_digest.update(mask.tobytes())
        kept = indices.reshape(-1, 3)[mask].reshape(-1).astype('<u4')
        counts[mesh.name] = dict(before=len(mask), after=int(mask.sum()))
        if not len(kept):
            mesh_mapping[index] = None
            continue
        mesh_mapping[index] = len(meshes)
        meshes.append(mesh)
        expected[mesh.name] = kept
        blob.extend(b'\0' * ((-len(blob)) % 4))
        view_id = len(filtered.bufferViews)
        filtered.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=kept.nbytes, target=34963))
        blob.extend(kept.tobytes())
        primitive.indices = len(filtered.accessors)
        filtered.accessors.append(Accessor(bufferView=view_id, byteOffset=0, componentType=5125,
                                           count=len(kept), type='SCALAR',
                                           min=[int(kept.min())], max=[int(kept.max())]))
    if not meshes:
        raise ValueError('Refusing to remove the entire scene')
    filtered.meshes = meshes
    for node in filtered.nodes:
        if node.mesh is not None:
            node.mesh = mesh_mapping[node.mesh]
    filtered.buffers[0].byteLength = len(blob)
    filtered.set_binary_blob(bytes(blob))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.face-filter-', dir=output.parent) as temp:
        staged = Path(temp) / 'scene.glb'
        filtered.save_binary(str(staged))
        check = GLTF2().load(str(staged))
        if check.binary_blob()[:len(old_blob)] != old_blob:
            raise ValueError('Filtering modified a source vertex/UV/image buffer')
        for key in ['materials', 'textures', 'images', 'samplers']:
            if [x.to_dict() for x in getattr(check, key)] != [x.to_dict() for x in getattr(original, key)]:
                raise ValueError('Filtering modified texture or material metadata')
        if [node.to_dict() for node in check.nodes] != [node.to_dict() for node in filtered.nodes]:
            raise ValueError('Filtering changed node transforms or mesh references')
        by_name = {mesh.name:mesh for mesh in original.meshes}
        for mesh in check.meshes:
            primitive = mesh.primitives[0]
            if not np.array_equal(primitive_indices(check, primitive), expected[mesh.name]):
                raise ValueError('Filtered triangles differ from the selected source subset')
            before = by_name[mesh.name].primitives[0]
            if vars(primitive.attributes) != vars(before.attributes) or primitive.material != before.material:
                raise ValueError('Retained attributes or material routing changed')
        if hash_file(source) != source_hash:
            raise ValueError('Source changed during filtering')
        before = sum(value['before'] for value in counts.values())
        after = sum(value['after'] for value in counts.values())
        result = dict(scope='geometry-changing free-space ablation; retained buffers unchanged',
                      source_sha256=source_hash, glb_sha256=hash_file(staged), mask_sha256=masks_digest.hexdigest(),
                      faces_before=before, faces_after=after, removed_faces=before-after,
                      counts=counts, retained_buffers_unchanged=True, material_metadata_unchanged=True,
                      geometry_preserved=False)
        staged_report = Path(temp) / 'report.json'
        staged_report.write_text(json.dumps(result, indent=2) + '\n')
        for path in (staged, staged_report):
            with path.open('rb') as stream:
                os.fsync(stream.fileno())
        os.link(staged_report, report_path)
        try:
            os.link(staged, output)
        except BaseException:
            if report_path.exists() and os.path.samefile(report_path, staged_report):
                report_path.unlink()
            raise
        descriptor = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    return result
