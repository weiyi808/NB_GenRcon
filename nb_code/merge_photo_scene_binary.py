"""Stream validated static native GLBs without decoding or recompressing textures."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from nb_code.texture_reliability.protocol_v2 import hash_file


def read_glb(path):
    with Path(path).open('rb') as stream:
        header = stream.read(12)
        magic,version,length = struct.unpack('<4sII',header)
        if magic != b'glTF':
            raise ValueError('GLB magic required')
        json_header = stream.read(8)
        size,kind = struct.unpack('<II',json_header)
        if version!=2 or kind!=0x4e4f534a:
            raise ValueError('GLB 2 JSON chunk required')
        json_bytes = stream.read(size)
        document = json.loads(json_bytes)
        binary_header = stream.read(8)
        size,kind = struct.unpack('<II',binary_header)
        start = stream.tell()
        if kind!=0x004e4942 or size%4 or start+size!=length or length!=Path(path).stat().st_size:
            raise ValueError('Single aligned embedded BIN chunk required')
    buffers = document.get('buffers',[])
    if (len(buffers)!=1 or buffers[0].get('uri') is not None
            or not 0<=size-buffers[0]['byteLength']<=3):
        raise ValueError('Single embedded buffer with valid padding required')
    return document,start,size,header+json_header+json_bytes+binary_header


def _index(value,count,offset):
    if not isinstance(value,int) or isinstance(value,bool) or not 0<=value<count:
        raise ValueError('Invalid glTF index')
    return value+offset


def append_document(merged,source,base):
    allowed = {'KHR_texture_transform','KHR_materials_unlit'}
    if (set(source.get('extensionsUsed',[]))|set(source.get('extensionsRequired',[])))-allowed:
        raise ValueError('Unsupported glTF extension')
    if any(source.get(k) for k in ['animations','skins','cameras','extensions']):
        raise ValueError('Only static embedded photo scenes are supported')
    keys = ['bufferViews','accessors','images','samplers','textures','materials','meshes','nodes']
    offset = {k:len(merged[k]) for k in keys}
    count = {k:len(source.get(k,[])) for k in keys}
    def index(value,key):
        return _index(value,count[key],offset[key])
    for key in keys:
        for original in source.get(key,[]):
            item = copy.deepcopy(original)
            if key=='bufferViews':
                if item.get('buffer',0)!=0 or item.get('extensions'):
                    raise ValueError('Unsupported buffer view')
                start = item.get('byteOffset',0)
                if start<0 or item['byteLength']<0 or start+item['byteLength']>source['buffers'][0]['byteLength']:
                    raise ValueError('Buffer view outside source buffer')
                item.update(buffer=0,byteOffset=start+base)
            elif key=='accessors':
                if item.get('sparse') or item.get('extensions') or 'bufferView' not in item:
                    raise ValueError('Dense native accessors required')
                item['bufferView'] = index(item['bufferView'],'bufferViews')
            elif key=='images':
                if item.get('uri') is not None or item.get('extensions'):
                    raise ValueError('Embedded images required')
                item['bufferView'] = index(item['bufferView'],'bufferViews')
            elif key=='textures':
                if item.get('extensions'):
                    raise ValueError('Unsupported texture extension')
                item['source'] = index(item['source'],'images')
                if item.get('sampler') is not None:
                    item['sampler'] = index(item['sampler'],'samplers')
            elif key=='materials':
                if set(item.get('extensions',{}))-{'KHR_materials_unlit'}:
                    raise ValueError('Unsupported material extension')
                pbr = item.get('pbrMetallicRoughness') or {}
                slots = [item.get(k) for k in ['normalTexture','occlusionTexture','emissiveTexture']]
                slots += [pbr.get(k) for k in ['baseColorTexture','metallicRoughnessTexture']]
                for slot in slots:
                    if slot is not None:
                        if set(slot.get('extensions',{}))-{'KHR_texture_transform'}:
                            raise ValueError('Unsupported texture-info extension')
                        slot['index'] = index(slot['index'],'textures')
            elif key=='meshes':
                for primitive in item['primitives']:
                    if primitive.get('targets') or primitive.get('extensions') or primitive.get('mode',4)!=4:
                        raise ValueError('Static indexed triangles required')
                    primitive['indices'] = index(primitive['indices'],'accessors')
                    primitive['attributes'] = {k:index(v,'accessors') for k,v in primitive['attributes'].items()}
                    if primitive.get('material') is not None:
                        primitive['material'] = index(primitive['material'],'materials')
            elif key=='nodes':
                if any(item.get(k) is not None for k in ['camera','skin']) or item.get('extensions'):
                    raise ValueError('Unsupported scene node')
                if item.get('mesh') is not None:
                    item['mesh'] = index(item['mesh'],'meshes')
                if item.get('children'):
                    item['children'] = [index(v,'nodes') for v in item['children']]
            merged[key].append(item)
    scenes = source.get('scenes',[])
    active = source.get('scene',0)
    if not isinstance(active,int) or not 0<=active<len(scenes):
        raise ValueError('Active source scene required')
    roots = scenes[active].get('nodes',[])
    seen,meshes = set(),[]
    stack = list(roots)
    while stack:
        node_id = stack.pop()
        _index(node_id,count['nodes'],0)
        if node_id in seen:
            raise ValueError('Source scene must be an acyclic node forest')
        seen.add(node_id)
        node = source['nodes'][node_id]
        if node.get('mesh') is not None:
            meshes.append(node['mesh'])
        stack.extend(node.get('children',[]))
    if sorted(meshes)!=list(range(count['meshes'])):
        raise ValueError('Each source material mesh must have one active instance')
    merged['scenes'][0]['nodes'].extend(index(v,'nodes') for v in roots)
    return sum(source['accessors'][p['indices']]['count']//3 for m in source['meshes'] for p in m['primitives'])


def _fsync_dir(path):
    handle = os.open(path,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def merge_photo_scene_binary(finalization,output):
    finalization,output = Path(finalization),Path(output)
    sidecar = output.with_suffix('.report.json')
    if output.suffix.lower()!='.glb':
        raise ValueError('GLB output required')
    if output.exists() or sidecar.exists():
        raise FileExistsError(output)
    frozen_bytes = finalization.read_bytes()
    status = json.loads(frozen_bytes)
    frozen = hashlib.sha256(frozen_bytes).hexdigest()
    if status['status']!='complete' or set(status['parts'])!=set(status['outputs']) or not status['parts']:
        raise ValueError('Complete native exports for all requested parts required')
    merged = dict(asset=dict(version='2.0',generator='GenRecon byte-preserving static merge'),
        buffers=[dict(byteLength=0)],scenes=[dict(nodes=[])],scene=0,
        **{k:[] for k in ['bufferViews','accessors','images','samplers','textures','materials','meshes','nodes']})
    sources,segments,names,used,required = {},[],set(),set(),set()
    total=faces=0
    for part,entry in sorted(status['outputs'].items()):
        path = Path(entry['glb'])
        report = json.loads(Path(entry['report']).read_text())
        digest = hash_file(path)
        if digest!=entry['glb_sha256'] or digest!=report['glb_sha256']:
            raise ValueError('Source GLB digest mismatch')
        if not report['geometry_preserved'] or not report['material_partition_disjoint']:
            raise ValueError('Validated disjoint native source required')
        document,start,size,prefix = read_glb(path)
        local_names = [m.get('name') for m in document.get('meshes',[])]
        if None in local_names or len(set(local_names))!=len(local_names) or names.intersection(local_names):
            raise ValueError('Unique material mesh names required')
        names.update(local_names)
        n = append_document(merged,document,total)
        if n!=report['faces']:
            raise ValueError('Source face count differs from native report')
        faces+=n
        segments.append((part,path,start,size,total,prefix))
        sources[part] = dict(glb=str(path),sha256=digest,faces=n,bin_offset=total,bin_length=size)
        total+=size
        used.update(document.get('extensionsUsed',[]))
        required.update(document.get('extensionsRequired',[]))
    merged['buffers'][0]['byteLength'] = total
    merged['extensionsUsed'],merged['extensionsRequired'] = sorted(used),sorted(required)
    payload = json.dumps(merged,separators=(',',':'),ensure_ascii=True).encode('utf8')
    payload+=b' '*((-len(payload))%4)
    length = 12+8+len(payload)+8+total
    if length>0xffffffff:
        raise ValueError('GLB exceeds the 4 GiB container limit')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.binary-photo-merge-',dir=output.parent) as temp:
        staged = Path(temp)/'scene.glb'
        with staged.open('xb') as target:
            target.write(struct.pack('<4sII',b'glTF',2,length))
            target.write(struct.pack('<II',len(payload),0x4e4f534a));target.write(payload)
            target.write(struct.pack('<II',total,0x004e4942))
            for part,path,start,size,base,prefix in segments:
                digest = hashlib.sha256()
                source_digest = hashlib.sha256(prefix)
                with path.open('rb') as source:
                    source.seek(start)
                    remaining = size
                    while remaining:
                        block = source.read(min(1024*1024,remaining))
                        if not block:
                            raise ValueError('Source binary payload truncated')
                        target.write(block);digest.update(block);source_digest.update(block);remaining-=len(block)
                if source_digest.hexdigest()!=sources[part]['sha256']:
                    raise ValueError('Copied source snapshot differs from pinned GLB')
                sources[part]['bin_sha256'] = digest.hexdigest()
            target.flush();os.fsync(target.fileno())
        actual,start,size,_ = read_glb(staged)
        if actual!=merged or size!=total:
            raise ValueError('Merged JSON contract changed')
        with staged.open('rb') as stream:
            for part,path,source_start,n,base,prefix in segments:
                stream.seek(start+base);remaining=n;digest=hashlib.sha256()
                while remaining:
                    block=stream.read(min(1024*1024,remaining))
                    if not block:
                        raise ValueError('Merged binary payload truncated')
                    digest.update(block);remaining-=len(block)
                if digest.hexdigest()!=sources[part]['bin_sha256'] or hash_file(path)!=sources[part]['sha256']:
                    raise ValueError('Source or merged binary payload changed')
        if hash_file(finalization)!=frozen:
            raise ValueError('Finalization changed during merge')
        result = dict(scope='byte-preserving static native photo merge; not a benchmark score',faces=faces,
            material_meshes=len(names),geometry_preserved=True,normals_preserved=True,auxiliary_uv_preserved=True,
            material_pixels_preserved=True,texture_routing_preserved=True,samplers_preserved=True,
            binary_payloads_preserved=True,validation='JSON index remapping plus exact streamed source BIN SHA256',
            sources=sources,finalization_sha256=frozen,glb_sha256=hash_file(staged))
        report = Path(temp)/'report.json'
        with report.open('x') as stream:
            stream.write(json.dumps(result,indent=2)+'\n');stream.flush();os.fsync(stream.fileno())
        os.link(report,sidecar)
        try:
            os.link(staged,output)
        except BaseException:
            if sidecar.exists() and sidecar.samefile(report):
                sidecar.unlink()
            _fsync_dir(output.parent)
            raise
        _fsync_dir(output.parent)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--finalization',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=merge_photo_scene_binary(args.finalization,args.output)
    print({k:result[k] for k in ['faces','material_meshes','binary_payloads_preserved']})
