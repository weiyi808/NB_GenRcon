"""Merge finalized photo materials without discarding their auxiliary UV set."""
import argparse
import copy
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import trimesh
from pygltflib import GLTF2

from nb_code.texture_projection.atlas_baker import (
    _write_atomic, _snapshot_material_contract, _validate_material, _fsync_directory,
)
from nb_code.texture_reliability.aux_uv import attach_auxiliary_uv
from nb_code.texture_reliability.protocol_v2 import hash_file


def _texture_slots(material):
    pbr = material.pbrMetallicRoughness
    return dict(base=pbr.baseColorTexture if pbr else None,
                metallic_roughness=pbr.metallicRoughnessTexture if pbr else None,
                normal=material.normalTexture,occlusion=material.occlusionTexture,
                emissive=material.emissiveTexture)


def read_texture_bindings(path):
    gltf = GLTF2().load(str(path))
    supported = {'KHR_texture_transform','KHR_materials_unlit'}
    if set(gltf.extensionsRequired or [])-supported:
        raise ValueError('Unsupported required glTF extension')
    result = {}
    for mesh in gltf.meshes:
        if len(mesh.primitives)!=1 or mesh.name in result:
            raise ValueError('Unique single-primitive material meshes required')
        primitive = mesh.primitives[0]
        material = gltf.materials[primitive.material]
        if set(material.extensions or {})-{'KHR_materials_unlit'}:
            raise ValueError('Unsupported material extension')
        samplers = {}
        for key,info in _texture_slots(material).items():
            if info is None:
                continue
            if set(info.extensions or {})-{'KHR_texture_transform'}:
                raise ValueError('Unsupported texture-info extension')
            coord = (info.extensions or {}).get('KHR_texture_transform',{}).get('texCoord',info.texCoord or 0)
            if coord not in (0,1) or (coord==1 and getattr(primitive.attributes,'TEXCOORD_1',None) is None):
                raise ValueError('Texture references an unsupported or missing UV set')
            texture = gltf.textures[info.index]
            if texture.extensions:
                raise ValueError('Unsupported texture extension')
            samplers[key] = copy.deepcopy(gltf.samplers[texture.sampler]) if texture.sampler is not None else None
        result[mesh.name] = dict(material=copy.deepcopy(material),samplers=samplers,
                                used=set(gltf.extensionsUsed or [])&supported,
                                required=set(gltf.extensionsRequired or []))
    return result


def _binding_contract(binding):
    material = copy.deepcopy(binding['material'])
    for info in _texture_slots(material).values():
        if info is not None:
            info.index = None
    return dict(material=material.to_dict(),samplers={
        k:v.to_dict() if v is not None else None for k,v in binding['samplers'].items()})


def _restore_texture_bindings(path,bindings):
    gltf = GLTF2().load(str(path))
    old_materials,old_textures = gltf.materials,gltf.textures
    materials,textures,samplers = [],[],[]
    used,required = set(gltf.extensionsUsed or []),set(gltf.extensionsRequired or [])
    for mesh in gltf.meshes:
        binding = bindings[mesh.name]
        primitive = mesh.primitives[0]
        old_slots = _texture_slots(old_materials[primitive.material])
        material = copy.deepcopy(binding['material'])
        for key,info in _texture_slots(material).items():
            if info is None:
                continue
            if old_slots[key] is None:
                raise ValueError('Merge lost source material texture')
            texture = copy.deepcopy(old_textures[old_slots[key].index])
            sampler = binding['samplers'][key]
            texture.sampler = None
            if sampler is not None:
                texture.sampler = len(samplers)
                samplers.append(copy.deepcopy(sampler))
            info.index = len(textures)
            textures.append(texture)
        primitive.material = len(materials)
        materials.append(material)
        used |= binding['used']
        required |= binding['required']
    gltf.materials,gltf.textures,gltf.samplers = materials,textures,samplers
    gltf.extensionsUsed,gltf.extensionsRequired = sorted(used),sorted(required)
    gltf.save_binary(str(path))


def read_auxiliary_uv(path):
    gltf = GLTF2().load(str(path))
    if len(gltf.buffers)!=1 or gltf.buffers[0].uri is not None:
        raise ValueError('embedded single-buffer GLB required')
    blob = gltf.binary_blob()
    result = {}
    for mesh in gltf.meshes:
        if len(mesh.primitives)!=1:
            raise ValueError('one primitive per photo material required')
        index = getattr(mesh.primitives[0].attributes,'TEXCOORD_1',None)
        if index is None:
            continue
        accessor = gltf.accessors[index]
        if accessor.type!='VEC2' or accessor.componentType!=5126 or accessor.sparse is not None:
            raise ValueError('float32 nonsparse auxiliary UV required')
        view = gltf.bufferViews[accessor.bufferView]
        offset = (view.byteOffset or 0)+(accessor.byteOffset or 0)
        uv = np.ndarray((accessor.count,2),dtype='<f4',buffer=blob,offset=offset,
                        strides=(view.byteStride or 8,4)).copy()
        if mesh.name in result or not np.isfinite(uv).all():
            raise ValueError('duplicate mesh or invalid auxiliary UV')
        result[mesh.name] = uv
    return result


def merge_photo_scene(finalization, output):
    finalization, output = Path(finalization), Path(output)
    if output.suffix.lower()!='.glb':
        raise ValueError('Output must be a GLB file')
    if output.exists() or output.with_suffix('.report.json').exists():
        raise FileExistsError(output)
    status = json.loads(finalization.read_text())
    finalization_digest = hash_file(finalization)
    if status['status']!='complete' or set(status['parts'])!=set(status['outputs']):
        raise ValueError('complete finalization for all requested parts is required')
    scene, expected, auxiliary, sources = trimesh.Scene(), {}, {}, {}
    bindings = {}
    count = 0
    for part, entry in sorted(status['outputs'].items()):
        path = Path(entry['glb'])
        report = json.loads(Path(entry['report']).read_text())
        digest = hash_file(path)
        if digest!=entry['glb_sha256'] or digest!=report['glb_sha256']:
            raise ValueError(f'Source GLB digest mismatch: {part}')
        if not report['geometry_preserved'] or not report['material_partition_disjoint']:
            raise ValueError('disjoint geometry-preserving source materials are required')
        loaded = trimesh.load(path,force='scene',process=False)
        part_faces = 0
        source_aux = read_auxiliary_uv(path)
        source_bindings = read_texture_bindings(path)
        for node in loaded.graph.nodes_geometry:
            transform, name = loaded.graph[node]
            if name in expected:
                raise ValueError(f'Duplicate material mesh name: {name}')
            mesh = loaded.geometry[name].copy(include_cache=True)
            mesh.apply_transform(transform)
            material = mesh.visual.material.copy()
            if material.baseColorTexture is None:
                raise ValueError('photo material must have a base-color texture')
            material.baseColorTexture = material.baseColorTexture.convert('RGBA')
            mesh.visual.material = material
            snapshot = _snapshot_material_contract(material,np.asarray(material.baseColorTexture))
            expected[name] = (mesh,snapshot)
            bindings[name] = source_bindings[name]
            scene.add_geometry(mesh,geom_name=name,node_name=name)
            if name in source_aux:
                uv = source_aux[name].copy()
                uv[:,1] = 1-uv[:,1]
                auxiliary[name] = uv
            part_faces += len(mesh.faces)
        if part_faces!=report['faces']:
            raise ValueError('Source material face count differs from validated export')
        count += part_faces
        sources[part] = {'glb':str(path),'sha256':digest,'faces':part_faces}
    if not expected:
        raise ValueError('No material geometry to merge')

    def validate(path):
        if hash_file(finalization)!=finalization_digest or any(
            hash_file(source['glb'])!=source['sha256'] for source in sources.values()
        ):
            raise ValueError('Source changed during merge')
        loaded = trimesh.load(path,force='scene',process=False)
        if set(loaded.geometry)!=set(expected) or len(loaded.graph.nodes_geometry)!=len(expected):
            raise ValueError('Merged scene lost or duplicated material geometry')
        for node in loaded.graph.nodes_geometry:
            transform,name = loaded.graph[node]
            actual = loaded.geometry[name].copy(include_cache=True)
            actual.apply_transform(transform)
            source,material = expected[name]
            if not np.array_equal(actual.faces,source.faces):
                raise ValueError('Merged scene changed faces')
            for a,b in [(actual.vertices,source.vertices),(actual.visual.uv,source.visual.uv),
                        (actual.vertex_normals,source.vertex_normals)]:
                if not np.allclose(a,b,atol=1e-6,rtol=0):
                    raise ValueError('Merged scene changed geometry or base UV')
            _validate_material(actual.visual.material,material)
        merged_aux = read_auxiliary_uv(path)
        if set(merged_aux)!=set(auxiliary):
            raise ValueError('Merged scene changed auxiliary UV mesh membership')
        for name, uv in auxiliary.items():
            expected_gltf = uv.copy()
            expected_gltf[:,1] = 1-expected_gltf[:,1]
            if not np.allclose(merged_aux[name],expected_gltf,atol=1e-7,rtol=0):
                raise ValueError('Merged scene changed auxiliary UV')
        actual_bindings = read_texture_bindings(path)
        if set(actual_bindings)!=set(bindings) or any(
            _binding_contract(actual_bindings[name])!=_binding_contract(binding)
            for name,binding in bindings.items()
        ):
            raise ValueError('Merged scene changed texture routing or sampling metadata')

    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.photo-merge-',dir=output.parent) as temp:
        staged = Path(temp)/'scene.glb'
        staged.write_bytes(trimesh.exchange.gltf.export_glb(scene,include_normals=True,unitize_normals=False))
        if auxiliary:
            attach_auxiliary_uv(staged,auxiliary)
        _restore_texture_bindings(staged,bindings)
        payload = staged.read_bytes()
        validated = Path(temp)/'validated.glb'
        _write_atomic(validated,'w+b',lambda stream:stream.write(payload),validator=validate,temp_suffix='.glb')
        result = dict(scope='development whole-scene photo texture; not a benchmark score',
                      faces=count,material_meshes=len(expected),auxiliary_uv_preserved=True,
                      geometry_preserved=True,normals_preserved=True,material_pixels_preserved=True,
                      texture_routing_preserved=True,samplers_preserved=True,sources=sources,
                      finalization_sha256=finalization_digest,glb_sha256=hash_file(validated))
        staged_report = Path(temp)/'report.json'
        with staged_report.open('x') as stream:
            stream.write(json.dumps(result,indent=2)+'\n')
            stream.flush()
            os.fsync(stream.fileno())
        report_path = output.with_suffix('.report.json')
        # Exclusive links reserve both names without replacing a concurrent writer.
        os.link(staged_report,report_path)
        try:
            os.link(validated,output)
        except BaseException:
            if report_path.exists() and report_path.samefile(staged_report):
                report_path.unlink()
            _fsync_directory(output.parent)
            raise
        _fsync_directory(output.parent)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finalization',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = merge_photo_scene(args.finalization,args.output)
    print({k:result[k] for k in ('faces','material_meshes','geometry_preserved','auxiliary_uv_preserved')})


if __name__ == '__main__':
    main()
