"""Decode actual photo-material provenance, independently of evaluation labels."""
import numpy as np


def source_provenance(material_map,uv,names,materials):
    material_map,uv = np.asarray(material_map),np.asarray(uv)
    if uv.shape!=material_map.shape+(2,) or not np.issubdtype(material_map.dtype,np.integer):
        raise ValueError('integer material image and matching UV image required')
    cameras = np.full(material_map.shape,-2,np.int16)
    pixels = np.full(uv.shape,np.nan,np.float32)
    for index,name in enumerate(names):
        selected = material_map==index
        if name not in materials:
            if not name.endswith('_prior'):
                raise ValueError(f'missing source provenance: {name}')
            cameras[selected] = -1
            continue
        info = materials[name]
        x0,y0,x1,y1 = info['crop']
        if x1<=x0 or y1<=y0 or info['camera_index']<0:
            raise ValueError('invalid photograph source metadata')
        cameras[selected] = info['camera_index']
        values = uv[selected]
        pixels[selected,0] = x0+values[:,0]*(x1-x0)-.5
        pixels[selected,1] = y0+(1-values[:,1])*(y1-y0)-.5
    if np.any((material_map>=len(names))|(material_map<-1)):
        raise ValueError('material index outside provenance table')
    return cameras,pixels
