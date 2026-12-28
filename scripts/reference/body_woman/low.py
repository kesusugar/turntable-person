"""blender -b --factory-startup --python low.py : fine/*.npz -> low/*.npz (P mm, T, uv with corners split, chart): thinned, cut into charts along the seams, unwrapped, packed into one square"""
import bpy, bmesh, numpy as np, os, json
TR = json.load(open('tris.json')); os.makedirs('low', exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True); obs = []
for n, tris in TR['clothes'].items():
    d = np.load('fine/%s.npz' % n); P, T = d['P'].astype(float), d['T'].astype(int); me = bpy.data.meshes.new(n); me.from_pydata((P / 1000).tolist(), [], T.tolist()); o = bpy.data.objects.new(n, me); bpy.context.scene.collection.objects.link(o); at = me.attributes.new('chart', 'FLOAT', 'POINT'); at.data.foreach_set('value', d['chart'].astype(np.float32))
    if 'low' not in d.files:
        vg = o.vertex_groups.new(name='k'); w = np.ones(len(P))
        for x, y, z, r, f in TR.get('keep', {}).get(n, []): w = np.minimum(w, 1 - f * np.clip(1.5 - np.linalg.norm(P - [x, y, z], axis=1) / r, 0, 1))
        [vg.add([i], float(v), 'REPLACE') for i, v in enumerate(w)]; m = o.modifiers.new('d', 'DECIMATE'); m.ratio = tris / len(T); m.vertex_group = 'k'; m.vertex_group_factor = 1.; m2 = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = m2
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); la = bm.verts.layers.float.get('chart'); cf = {}
    K = d['P']; from mathutils import kdtree; k = kdtree.KDTree(len(K)); [k.insert(p / 1000, i) for i, p in enumerate(K)]; k.balance(); ch = d['chart']
    for f in bm.faces: cf[f.index] = int(np.bincount([int(ch[k.find(v.co)[1]]) for v in f.verts]).argmax())
    for _ in range(3):          # (single teeth along a border taken over by their neighbours)
        nw = dict(cf)
        for f in bm.faces:
            q = [cf[g.index] for e in f.edges for g in e.link_faces if g is not f]
            if q and q.count(cf[f.index]) <= 1 and len(q) == 3: c = max(set(q), key=q.count); nw[f.index] = c if q.count(c) >= 2 else cf[f.index]
        cf = nw
    for e in bm.edges: e.seam = len(e.link_faces) == 2 and cf[e.link_faces[0].index] != cf[e.link_faces[1].index]
    lay = bm.faces.layers.int.new('c')
    for f in bm.faces: f[lay] = cf[f.index]
    bm.to_mesh(me); bm.free(); me.uv_layers.new(name='uv') if not me.uv_layers else None; obs.append(o); print('LOW', n, len(me.polygons))
for o in obs: o.select_set(True)
bpy.context.view_layer.objects.active = obs[0]; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='ANGLE_BASED', margin=.002); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=True, margin=.004, shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
for o in obs:
    me = o.data; V = np.array([v.co for v in me.vertices]) * 1000; L = np.array([p.vertices for p in me.polygons]); uv = np.zeros(len(me.loops) * 2); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 3, 2); uv[..., 1] = 1 - uv[..., 1]; key = np.c_[L.ravel(), np.round(uv.reshape(-1, 2) * 1e5)]; _, f, u = np.unique(key, axis=0, return_index=True, return_inverse=True); q = L.ravel()[f]; c = np.zeros(len(me.polygons), int); me.attributes['c'].data.foreach_get('value', c); np.savez('low/%s.npz' % o.name, P=V[q], T=u.reshape(-1, 3), uv=uv.reshape(-1, 2)[f], weld=q, chart=c)
A = 0
for o in obs: d = np.load('low/%s.npz' % o.name); u = d['uv'][d['T']]; A += abs(np.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])).sum() / 2
print('LOW filled', round(A, 2))
