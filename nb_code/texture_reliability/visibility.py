"""Scene-wide exact-center ray visibility via Embree, with explicit failure causes."""
import numpy as np

VISIBLE, MISS, OCCLUDED, BEHIND_TARGET, INVALID, OUTSIDE = range(6)
REASON_NAMES = ['visible','no_hit','occluded','hit_behind_target','invalid_ray','outside_image']


class ExactVisibility:
    def __init__(self,vertices,faces):
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        self.vertices = np.asarray(vertices,np.float64)
        self.faces = np.asarray(faces,np.int64)
        if self.vertices.ndim!=2 or self.vertices.shape[1]!=3 or not np.isfinite(self.vertices).all():
            raise ValueError('finite vertices (V,3) required')
        if self.faces.ndim!=2 or self.faces.shape[1]!=3 or not len(self.faces) or self.faces.min()<0 or self.faces.max()>=len(self.vertices):
            raise ValueError('nonempty valid triangle indices required')
        self.mesh = trimesh.Trimesh(self.vertices,self.faces,process=False,validate=False)
        self.intersector = RayMeshIntersector(self.mesh,scale_to_box=True)

    def classify(self,points,origin,rtol=1e-5,batch_size=100000):
        points,origin = np.asarray(points,np.float64),np.asarray(origin,np.float64)
        if points.ndim!=2 or points.shape[1]!=3 or origin.shape!=(3,) or not np.isfinite(origin).all():
            raise ValueError('points (N,3) and finite origin (3,) required')
        if not np.isfinite(rtol) or not 0<rtol<=1e-3 or batch_size<=0:
            raise ValueError('invalid ray tolerance/batch size')
        direction = points-origin
        length = np.linalg.norm(direction,axis=1)
        finite = np.isfinite(direction).all(1)&(length>1e-12)
        reason = np.full(len(points),INVALID,np.uint8)
        relative_error = np.full(len(points),np.inf,np.float32)
        first_hit_face = np.full(len(points),-1,np.int64)
        ray_parameter = np.full(len(points),np.nan,np.float64)
        offsets = np.flatnonzero(finite)
        for start in range(0,len(offsets),batch_size):
            take = offsets[start:start+batch_size]
            ids = self.intersector.intersects_first(np.broadcast_to(origin,(len(take),3)),direction[take])
            first_hit_face[take] = ids
            reason[take] = MISS
            hit = ids>=0
            target = take[hit]
            if not len(target):
                continue
            tri = self.vertices[self.faces[ids[hit]]]
            normal = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            denominator = np.einsum('ij,ij->i',normal,direction[target])
            numerator = np.einsum('ij,ij->i',normal,tri[:,0]-origin)
            t = np.divide(numerator,denominator,out=np.full(len(target),np.nan),where=np.abs(denominator)>1e-24)
            error = np.abs(t-1)
            ray_parameter[target] = t
            relative_error[target] = error
            reason[target] = INVALID
            good = np.isfinite(t)&(t>0)
            reason[target[good&(t<1-rtol)]] = OCCLUDED
            reason[target[good&(t>1+rtol)]] = BEHIND_TARGET
            reason[target[good&(error<=rtol)]] = VISIBLE
        return {'visible':reason==VISIBLE,'reason':reason,'relative_depth_error':relative_error,
            'first_hit_face':first_hit_face,'ray_parameter':ray_parameter}
