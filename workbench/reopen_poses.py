"""Evaluate and independently compare saved poses and native tessellation."""
from pathlib import Path
import numpy as np
def pose(reference, values):
    """Set custom-property and shape-key controls, then update the scene."""
    import bpy
    if reference.get('arkit'):
        from .face_native import set_expression
        set_expression(values or {})
        return
    c = reference.get('controls') or {}; s = reference.get('shape_keys') or {}
    for key, value in (values or {}).items():
        if key in c.get('properties', []):
            ob = bpy.data.objects[c['object']]; ob[key] = float(value); ob.update_tag(refresh={'OBJECT'})
        elif key in s.get('keys', []):
            mesh = bpy.data.objects[s['object']]; mesh.data.shape_keys.key_blocks[key].value = float(value)
            mesh.data.shape_keys.update_tag(); mesh.update_tag(refresh={'DATA'})
        else:
            raise ValueError('Unknown control: ' + key)
    bpy.context.view_layer.update()

def evaluated(name, *, with_topology=False):
    """World positions and native triangles; optionally also their evaluated polygon-connectivity witness.

    The default two-tuple is unchanged. With `with_topology=True`, a third value holds the four witness arrays,
    read from the same evaluated mesh as the positions and triangles, before that temporary mesh is cleared.
    """
    import bpy
    ob = bpy.data.objects[name]; graph = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(graph)
    mesh = ev.to_mesh()
    try:
        co = np.empty(len(mesh.vertices) * 3, np.float32); mesh.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        mesh.calc_loop_triangles()
        tri = np.empty(len(mesh.loop_triangles) * 3, np.int32); mesh.loop_triangles.foreach_get('vertices', tri)
        if with_topology:
            topology = {}
            for field, collection, attribute in (
                    ('loops', mesh.loops, 'vertex_index'), ('polygon_starts', mesh.polygons, 'loop_start'),
                    ('polygon_lengths', mesh.polygons, 'loop_total'),
                    ('triangle_polygon', mesh.loop_triangles, 'polygon_index')):
                topology[field] = np.empty(len(collection), np.int32)
                collection.foreach_get(attribute, topology[field])
    finally:
        ev.to_mesh_clear()
    M = np.array(ev.matrix_world)
    result = co @ M[:3, :3].T + M[:3, 3], tri.reshape(-1, 3)
    return (*result, topology) if with_topology else result

def evaluate(objects, poses, reference):
    """Positions, native triangles and polygon witness for every object at every pose, in the order given."""
    arrays = {}
    for phase, values in poses.items():
        pose(reference, values)
        for name in objects:
            co, tri, topology = evaluated(name, with_topology=True)
            arrays[f'{phase}::{name}::co'] = co; arrays[f'{phase}::{name}::tri'] = tri
            arrays.update({f'{phase}::{name}::{key}': value for key, value in topology.items()})
    return arrays

def save(path, arrays):
    np.savez(Path(path), **arrays)
    return str(path)

def compare(saved, actual, tolerance=1e-6):
    if not np.isfinite(tolerance) or tolerance<0:raise ValueError('Invalid position tolerance')
    if set(saved)!=set(actual) or not any(k.endswith('::co') for k in saved):
        raise ValueError('Mismatched or empty pose capture')
    worst=0.
    for key, a in saved.items():
        b=actual[key]
        if a.shape!=b.shape:raise ValueError('Changed topology: '+key)
        if key.endswith('::co'):
            if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite '+key)
            worst=max(worst,float(np.max(abs(a-b),initial=0)))
        elif a.dtype.kind not in 'iu' or b.dtype.kind not in 'iu' or not np.array_equal(a,b):
            raise ValueError('Changed native polygon witness: '+key)
    return {'passed':worst<=tolerance,'max_position_difference':worst,'position_tolerance':tolerance,
            'compared_states':sum(k.endswith('::co') for k in saved)}


def verify(scene, capture, objects, poses, reference, tolerance=1e-6):
    import json
    import tempfile
    from .trials import run_native, fingerprint
    with tempfile.TemporaryDirectory() as directory:
        spec=Path(directory)/'capture.json'
        dest=Path(directory)/'actual.npz'
        spec.write_text(json.dumps([objects,poses,reference]),encoding='utf8')
        digest=fingerprint(scene)
        run_native(scene,"import json; from workbench.reopen_poses import save,evaluate; "
                   "save(sys.argv[-1],evaluate(*json.load(open(sys.argv[-2],encoding='utf8'))))",[spec,dest])
        with np.load(capture,allow_pickle=False) as saved,np.load(dest,allow_pickle=False) as actual:
            report=compare(saved,actual,tolerance)
        if fingerprint(scene)!=digest:raise ValueError('Candidate changed during independent reopen')
        return dict(report,candidate_sha256=digest)
