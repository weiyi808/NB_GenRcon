"""Preserve auxiliary PBR textures using a second glTF UV set, via pygltflib."""
from pathlib import Path
import numpy as np


def attach_auxiliary_uv(path,original_uv_by_mesh):
    from pygltflib import GLTF2, BufferView, Accessor
    path = Path(path)
    gltf = GLTF2().load(str(path))
    if len(gltf.buffers)!=1 or gltf.buffers[0].uri is not None:
        raise ValueError('embedded single-buffer GLB required')
    blob = bytearray(gltf.binary_blob())
    found = set()
    for mesh in gltf.meshes:
        if mesh.name not in original_uv_by_mesh:
            continue
        if len(mesh.primitives)!=1:
            raise ValueError('one primitive per source material required')
        primitive = mesh.primitives[0]
        uv = np.asarray(original_uv_by_mesh[mesh.name],np.float32)
        count = gltf.accessors[primitive.attributes.POSITION].count
        if uv.shape!=(count,2) or not np.isfinite(uv).all():
            raise ValueError('original auxiliary UV count/values mismatch')
        uv = uv.copy()
        # trimesh's in-memory UV has lower-left origin, glTF has upper-left.
        uv[:,1] = 1-uv[:,1]
        uv = np.ascontiguousarray(uv,dtype='<f4')
        blob.extend(b'\0'*((-len(blob))%4))
        start = len(blob)
        blob.extend(uv.tobytes())
        gltf.bufferViews.append(BufferView(buffer=0,byteOffset=start,byteLength=uv.nbytes,target=34962))
        gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews)-1,byteOffset=0,
            componentType=5126,count=count,type='VEC2',min=uv.min(0).tolist(),max=uv.max(0).tolist()))
        primitive.attributes.TEXCOORD_1 = len(gltf.accessors)-1
        material = gltf.materials[primitive.material]
        pbr = material.pbrMetallicRoughness
        if pbr and pbr.baseColorTexture:
            pbr.baseColorTexture.texCoord = 0
        textures = [material.normalTexture,material.occlusionTexture,material.emissiveTexture]
        if pbr:
            textures.append(pbr.metallicRoughnessTexture)
        for texture in textures:
            if texture is not None:
                texture.texCoord = 1
                transform = (texture.extensions or {}).get('KHR_texture_transform')
                if transform is not None and 'texCoord' in transform:
                    transform['texCoord'] = 1
        found.add(mesh.name)
    if found!=set(original_uv_by_mesh):
        raise ValueError('source material mesh missing from exported GLB')
    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    temporary = path.with_name(path.stem+'.dual_uv.glb')
    gltf.save_binary(str(temporary))
    temporary.replace(path)
