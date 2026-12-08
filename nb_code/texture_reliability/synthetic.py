"""Analytic multi-view wall/occluder fixtures, with true geometry and text.

These are controlled planar fixtures, not GenRecon predictions or a benchmark
of general indoor scene reconstruction. The blurred prior is synthetic.
"""
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from .geometry import look_at, project


FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


@dataclass
class Fixture:
    scene_id: int
    texture: np.ndarray
    prior: np.ndarray
    text_mask: np.ndarray
    labels: list
    occluders: list
    poses: list
    intrinsics: np.ndarray
    width: float = 3.2
    height: float = 2.4

    def points(self):
        size = self.texture.shape[0]
        y, x = np.mgrid[:size, :size]
        return np.stack(((x/(size-1)-.5)*self.width,
                         (.5-y/(size-1))*self.height, np.zeros_like(x)), -1).reshape(-1, 3)


def make_fixture(scene_id, size=512, views=24):
    rng = np.random.default_rng(9000 + scene_id)
    background = tuple(rng.integers(120, 225, size=3).tolist())
    image = Image.new("RGB", (size, size), background)
    draw = ImageDraw.Draw(image)
    labels = []
    mask = Image.new("L", image.size)
    mask_draw = ImageDraw.Draw(mask)
    for index, fraction in enumerate((.17, .43, .72)):
        text = (f"LAB {scene_id:02d}", f"ROOM {100+scene_id}", f"ZONE {chr(65+scene_id)}")[index]
        font = ImageFont.truetype(str(FONT), max(12, int(size*(.043+.017*index))))
        box = draw.textbbox((0, 0), text, font=font)
        x, y = int(size*(.08+.04*rng.random())), int(size*fraction)
        rectangle = (x-5, y-3, min(size-1, x+box[2]+8), min(size-1, y+box[3]+8))
        draw.rectangle(rectangle, fill=(245, 245, 240))
        draw.text((x, y), text, font=font, fill=(20, 25, 35))
        mask_draw.rectangle(rectangle, fill=255)
        labels.append({"text": text, "box": rectangle})
    for _ in range(6):
        x, y = rng.integers(0, size, size=2)
        draw.ellipse((int(x), int(y), int(x+size*.06), int(y+size*.04)), fill=tuple(rng.integers(0, 255, 3).tolist()))
    prior = image.filter(ImageFilter.GaussianBlur(size*.006))
    prior_draw = ImageDraw.Draw(prior)
    prior_draw.rectangle(labels[scene_id % 3]["box"], fill=background)
    occluders = [(-.55+.08*(scene_id % 4), -.75, .42, .13, .9),
                 (.55, .2-.06*(scene_id % 3), .65, .28, .3)]
    poses = [look_at([1.05*np.cos(t), .3*np.sin(2*t), 3.+.15*np.sin(t)])
             for t in np.linspace(0, 2*np.pi, views, endpoint=False)]
    k = np.array([[size*.9, 0, (size-1)/2], [0, size*.9, (size-1)/2], [0, 0, 1.]])
    return Fixture(scene_id, np.asarray(image).copy()/255., np.asarray(prior).copy()/255.,
                   np.asarray(mask)>0, labels, occluders, poses, k)


def render(fixture, pose, texture=None, size=None):
    """Ray/plane intersection with all occluders, returning RGB and surface IDs."""
    texture = fixture.texture if texture is None else texture
    size = fixture.texture.shape[0] if size is None else size
    k = fixture.intrinsics * (size/fixture.texture.shape[0])
    k[2, 2] = 1
    yy, xx = np.mgrid[:size, :size]
    directions = np.stack([xx, yy, np.ones_like(xx)], -1) @ np.linalg.inv(k).T @ pose[:3, :3]
    origin = -pose[:3, :3].T @ pose[:3, 3]
    t = -origin[2] / directions[..., 2]
    points = origin + t[..., None]*directions
    uv = np.stack([(points[...,0]/fixture.width+.5)*(texture.shape[1]-1),
                   (.5-points[...,1]/fixture.height)*(texture.shape[0]-1)], -1)
    rgb = cv2.remap(texture.astype(np.float32), uv[...,0].astype(np.float32), uv[...,1].astype(np.float32), cv2.INTER_LINEAR)
    valid = (t>0) & (np.abs(points[...,0])<=fixture.width/2) & (np.abs(points[...,1])<=fixture.height/2)
    ids = np.where(valid, 0, -1).astype(np.int16)
    closest = np.where(valid, t, np.inf)
    rgb[~valid] = .1
    for index, (cx, cy, z, halfw, halfh) in enumerate(fixture.occluders):
        hit_t = (z-origin[2])/directions[...,2]
        hit = origin + hit_t[...,None]*directions
        selected = (hit_t>0) & (hit_t<closest) & (np.abs(hit[...,0]-cx)<halfw) & (np.abs(hit[...,1]-cy)<halfh)
        rgb[selected] = [.12+.08*index, .35, .65-.2*index]
        ids[selected] = index+1
        closest[selected] = hit_t[selected]
    return rgb, ids


def visible_points(fixture, points, pose):
    origin = -pose[:3,:3].T @ pose[:3,3]
    valid = np.ones(len(points), dtype=bool)
    direction = points-origin
    for cx, cy, z, halfw, halfh in fixture.occluders:
        t = (z-origin[2]) / direction[:,2]
        hit = origin+t[:,None]*direction
        valid &= ~((t>0) & (t<1) & (np.abs(hit[:,0]-cx)<halfw) & (np.abs(hit[:,1]-cy)<halfh))
    uv, depth = project(points, pose, fixture.intrinsics)
    size = fixture.texture.shape[0]
    return valid & (depth>0) & np.isfinite(uv).all(1) & (uv[:,0]>=0) & (uv[:,0]<size-1) & (uv[:,1]>=0) & (uv[:,1]<size-1)
