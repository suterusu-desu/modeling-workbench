"""Extract world-space reference geometry, keys, weights and bones inside Blender."""
from pathlib import Path
import json
import numpy as np
def extract(job, out_dir):
    import bpy
    if job.get('import_fbx'):
        bpy.ops.import_scene.fbx(filepath=str(Path(job['import_fbx']).resolve(strict=True)))
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    obj = bpy.data.objects[job['object']] if job.get('object') else max(
        meshes, key=lambda o: len(o.data.shape_keys.key_blocks) if o.data.shape_keys else 0)
    mesh = obj.data; n = len(mesh.vertices)
    M = np.array(obj.matrix_world); L = M[:3, :3]
    co = np.zeros(n * 3, np.float32); mesh.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    loops = np.zeros(len(mesh.loops), np.int32); mesh.loops.foreach_get('vertex_index', loops)
    sizes = np.zeros(len(mesh.polygons), np.int32); mesh.polygons.foreach_get('loop_total', sizes)
    edges = np.zeros(len(mesh.edges) * 2, np.int32); mesh.edges.foreach_get('vertices', edges)
    arrays = {'basis_world': co @ L.T + M[:3, 3], 'loops': loops, 'sizes': sizes, 'edges': edges.reshape(-1, 2),
              'matrix_world': M}
    meta = {'object': obj.name, 'vertices': n, 'polygons': len(mesh.polygons), 'keys': [], 'drivers': [], 'bones': []}
    keys = mesh.shape_keys
    if keys:
        cache = {}

        def key_co(block):
            if block.name not in cache:
                values = np.zeros(n * 3, np.float32); block.data.foreach_get('co', values); cache[block.name] = values.reshape(-1, 3)
            return cache[block.name]
        for i, block in enumerate(keys.key_blocks):
            relative = block.relative_key
            delta = (key_co(block) - key_co(relative)) @ L.T if relative and relative != block else np.zeros((n, 3))
            size = np.linalg.norm(delta, axis=1)
            meta['keys'].append({'index': i, 'name': block.name, 'relative_key': relative.name if relative else None,
                                 'value': block.value, 'slider_min': block.slider_min, 'slider_max': block.slider_max,
                                 'vertex_group': block.vertex_group, 'mute': block.mute,
                                 'max_delta': float(size.max()) if n else 0., 'moved_vertices': int((size > 1e-6).sum())})
            if n and size.max() > 1e-7:
                arrays[f'key{i:04d}'] = delta.astype(np.float32)
        if keys.animation_data:
            for curve in keys.animation_data.drivers:
                meta['drivers'].append({'data_path': curve.data_path, 'type': curve.driver.type,
                                        'expression': curve.driver.expression})
    names = [g.name for g in obj.vertex_groups]; W = np.zeros((n, len(names)), np.float32)
    for v in mesh.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    used = np.flatnonzero(W.max(axis=0) > 0) if len(names) else np.zeros(0, int)
    arrays['vg_weights'] = W[:, used]; meta['vertex_groups'] = [names[i] for i in used]
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE' and modifier.object:
            arm = modifier.object; AM = arm.matrix_world
            for bone in arm.data.bones:
                meta['bones'].append({'armature': arm.name, 'name': bone.name,
                                      'parent': bone.parent.name if bone.parent else None,
                                      'head': list(AM @ bone.head_local), 'tail': list(AM @ bone.tail_local)})
    safe = ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in obj.name)
    np.savez_compressed(Path(out_dir) / f'{safe}.npz', **arrays)
    (Path(out_dir) / f'{safe}.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    return meta
