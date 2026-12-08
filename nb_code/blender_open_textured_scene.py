"""Import one GLB into a fresh Blender session without expensive preview shaders."""

import argparse
from pathlib import Path
import sys
import time


def activate_color_image(material):
    """Workbench displays the active image node, not necessarily base color."""
    if not material.use_nodes or material.node_tree is None:
        return False
    nodes = material.node_tree.nodes
    pending = []
    for node in nodes:
        if node.type == 'BSDF_PRINCIPLED':
            pending.extend(link.from_node for link in node.inputs['Base Color'].links)
        elif node.type == 'EMISSION':
            pending.extend(link.from_node for link in node.inputs['Color'].links)
    seen = set()
    while pending:
        node = pending.pop(0)
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node.type == 'TEX_IMAGE' and node.image is not None:
            for other in nodes:
                other.select = False
            node.select = True
            nodes.active = node
            return True
        for socket in node.inputs:
            pending.extend(link.from_node for link in socket.links)
    return False


def configure_shading(shading, mode='texture'):
    shading.type = 'SOLID'
    shading.color_type = 'SINGLE' if mode == 'single' else 'TEXTURE'
    if mode == 'single':
        shading.single_color = (0.65, 0.65, 0.65)
    shading.light = 'FLAT'
    # Photo partitions are separate objects: Workbench outlines would draw false cracks.
    for name in ('show_shadows', 'show_cavity', 'show_specular_highlight', 'show_object_outline'):
        if hasattr(shading, name):
            setattr(shading, name, False)


def configure_views(bpy, bounds=None, mode='texture'):
    from mathutils import Euler

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            space = area.spaces.active
            configure_shading(space.shading, mode)
            space.overlay.show_overlays = False
            if bounds is not None:
                low, high = bounds
                span = max((high - low).length, 0.01)
                space.clip_start = 0.01
                space.clip_end = max(1000.0, span * 10)
                region = space.region_3d
                region.view_location = (low + high) * 0.5
                region.view_distance = span * 1.2
                region.view_rotation = Euler((1.1, 0, 0.65), 'XYZ').to_quaternion()
                region.view_perspective = 'PERSP'


def main():
    import bpy
    from mathutils import Vector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--mode', choices=('single', 'texture'), default='single')
    parser.add_argument('--texture-limit', choices=('512', '1024', '2048', '4096'), default='1024')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if not args.model.is_file():
        raise FileNotFoundError(args.model)
    start = time.monotonic()
    print('PREVIEW: configuring lightweight viewport', flush=True)
    configure_views(bpy, mode=args.mode)
    # This is a viewport-only preference; embedded source images are not resized.
    preferences = bpy.context.preferences.system
    if hasattr(preferences, 'gl_texture_limit'):
        try:
            preferences.gl_texture_limit = args.texture_limit
        except (TypeError, ValueError):
            print('PREVIEW: texture display limit unavailable in this Blender version', flush=True)
    else:
        print('PREVIEW: this Blender version has no viewport texture limit', flush=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    print('PREVIEW: importing GLB; the window may be unresponsive until import finishes', flush=True)
    result = bpy.ops.import_scene.gltf(filepath=str(args.model.resolve()))
    if 'FINISHED' not in result:
        raise RuntimeError('GLB import did not finish: %r' % result)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not meshes:
        raise RuntimeError('GLB contains no mesh objects')
    active_count = (sum(activate_color_image(mat) for mat in bpy.data.materials)
                    if args.mode == 'texture' else 0)
    points = []
    for obj in meshes:
        if obj.data.uv_layers:
            obj.data.uv_layers.active_index = 0
        points.extend(obj.matrix_world @ Vector(corner) for corner in obj.bound_box)
        obj.select_set(False)
    low = Vector(tuple(min(point[i] for point in points) for i in range(3)))
    high = Vector(tuple(max(point[i] for point in points) for i in range(3)))
    configure_views(bpy, (low, high), mode=args.mode)
    print('READY: %d meshes, %d color-textured materials; %.1fs. '
          'Initial GPU upload may take additional time.'
          % (len(meshes), active_count, time.monotonic() - start), flush=True)
    print('PREVIEW MODE: %s (no interactive mode switching needed)' % args.mode, flush=True)
    print('PREVIEW: object outlines OFF, overlays OFF; material partitions are not drawn as cracks', flush=True)


if __name__ == '__main__':
    main()
