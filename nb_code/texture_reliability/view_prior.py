"""Render the unchanged prior into conditioning cameras for fair edge evidence."""
import numpy as np


class ScreenPrior:
    def __init__(self,vertices,faces,uv,image,device='cuda'):
        import torch
        import nvdiffrast.torch as dr
        self.torch,self.dr = torch,dr
        self.device = device
        self.context = dr.RasterizeCudaContext(device=device)
        self.vertices = torch.as_tensor(np.array(vertices,np.float32),device=device)
        self.faces = torch.as_tensor(np.array(faces,np.int32),device=device)
        self.uv = torch.as_tensor(np.array(uv,np.float32),device=device)
        self.texture = torch.as_tensor(np.asarray(image,np.float32)[::-1].copy()/255.,device=device)

    def render(self,pose,k,size):
        torch,dr = self.torch,self.dr
        with torch.inference_mode():
            pose = torch.as_tensor(np.asarray(pose,np.float32),device=self.device)
            xyz = self.vertices@pose[:3,:3].T+pose[:3,3]
            x,y,z = xyz.unbind(1)
            near,far = .01,1000.
            clip = torch.stack((2*k[0,0]*x+(2*k[0,2]-1)*z,-2*k[1,1]*y+(1-2*k[1,2])*z,
                (far+near)/(far-near)*z-2*near*far/(far-near),z),1)
            rast,_ = dr.rasterize(self.context,clip[None].contiguous(),self.faces,resolution=[size,size],grad_db=False)
            uv,_ = dr.interpolate(self.uv[None],rast,self.faces)
            rgb = dr.texture(self.texture[None],uv,filter_mode='linear')[0]
            return torch.flip(rgb,[0]).cpu().numpy(),torch.flip(rast[0,:,:,3]>0,[0]).cpu().numpy()
