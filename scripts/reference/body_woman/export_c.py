# the project portrait export script, with colours at the points (npz key C -> COLOR_0)
"""The surfaces, the game's bone names, its clips and ARKit's expression names -> one GLB with a far mesh (_low).
blender -b --factory-startup --python export.py -- WORKDIR CONFIG.json person.glb OUT.glb
The bones stand at this person's joints and keep the game's axes, so the NPC's clips play as they are."""
import bpy, sys, json, os, numpy as np
from mathutils import Matrix, Vector, Quaternion
W, CFG, SRC, OUT = sys.argv[sys.argv.index('--') + 1:][:4]; C = json.load(open(CFG, encoding='utf8')); M = json.load(open(W + '/model.json')); pre = 'mixamorig:'
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; sc.render.fps = 30; bpy.ops.import_scene.gltf(filepath=SRC); old = next(o for o in bpy.data.objects if o.type == 'ARMATURE' and len(o.data.bones) > 40)
BONE = {'Root': 'Hips', 'Hips': 'Hips', 'Spine': 'Spine', 'Chest': 'Spine1', 'UpperChest': 'Spine2', 'Neck': 'Neck', 'Head': 'Head', 'Eye.L': 'LeftEye', 'Eye.R': 'RightEye'}
for s, S in (('L', 'Left'), ('R', 'Right')):
    BONE.update({a + '.' + s: S + b for a, b in dict(Shoulder='Shoulder', UpperArm='Arm', Forearm='ForeArm', Hand='Hand', Thigh='UpLeg', Shin='Leg', Foot='Foot', Toes='ToeBase').items()}); BONE.update({'%s%d.%s' % (a, i, s): '%sHand%s%d' % (S, b, i) for a, b in dict(Index='Index', Middle='Middle', Ring='Ring', Little='Pinky', Thumb='Thumb').items() for i in (1, 2, 3)})
tall = [np.load(W + '/game/%s.npz' % n)['P'][:, 1] for n in C['materials']]; KH = C['height'] / (C.get('fine_height') or max(a.max() for a in tall) - min(a.min() for a in tall)); print('HEIGHT', C['height'], 'factor', round(float(KH), 4)); bl = lambda v: Vector((v[0], -v[2], v[1])) * float(KH); J = {BONE[k]: bl(v) for k, v in M['joints'].items() if k != 'Root'}
top = max(np.load(W + '/game/hair.npz')['P'][:, 1].max(), 1.) * float(KH); J['HeadTop_End'] = Vector((J['Head'].x, J['Head'].y, top))
for S in ('Left', 'Right'):
    J[S + 'Toe_End'] = J[S + 'ToeBase'] + (J[S + 'ToeBase'] - J[S + 'Foot']) * Vector((.3, .6, 0)) + Vector((0, 0, -.005))
    for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'): a, b = J['%sHand%s2' % (S, f)], J['%sHand%s3' % (S, f)]; J['%sHand%s4' % (S, f)] = b + (b - a) * .9
Mw = old.matrix_world; names = [b.name for b in old.data.bones]; rest = {b.name: Mw @ b.matrix_local for b in old.data.bones}; headw = {n: m.to_translation() for n, m in rest.items()}; rot0 = {n: m.to_3x3().normalized() for n, m in rest.items()}; par = {b.name: b.parent.name if b.parent else None for b in old.data.bones}; nxt = {}
for s in ('Left', 'Right'):
    for a, b in (('Shoulder', 'Arm'), ('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('Hand', 'HandMiddle1'), ('UpLeg', 'Leg'), ('Leg', 'Foot'), ('Foot', 'ToeBase'), ('ToeBase', 'Toe_End')): nxt[s + a] = s + b
    for f in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
        for i in (1, 2, 3): nxt['%sHand%s%d' % (s, f, i)] = '%sHand%s%d' % (s, f, i + 1)
turn = {}
for n in names: k = n.replace(pre, ''); turn[n] = ((headw[pre + nxt[k]] - headw[n]).normalized().rotation_difference((J[nxt[k]] - J[k]).normalized()) if k in nxt else Quaternion()).to_matrix()
for n in names:
    if n[-1] == '4': turn[n] = turn[n[:-1] + '3']
rot1 = {n: turn[n] @ rot0[n] for n in names}; ad = bpy.data.armatures.new('Armature'); new = bpy.data.objects.new('Armature', ad); sc.collection.objects.link(new); bpy.context.view_layer.objects.active = new; new.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
for n in names: k = n.replace(pre, ''); b = ad.edit_bones.new(n); m = rot1[n].to_4x4(); m.translation = J[k]; ln = max((J[nxt[k]] - J[k]).length if k in nxt else .05, .01); b.head = J[k]; b.tail = J[k] + rot1[n].col[1] * ln; b.matrix = m; b.length = ln
for n in names:
    if par[n]: ad.edit_bones[n].parent = ad.edit_bones[par[n]]
for k in ('LeftEye', 'RightEye'): b = ad.edit_bones.new(pre + k); b.head = J[k]; b.tail = J[k] + Vector((0, -.03, 0)); b.parent = ad.edit_bones[pre + 'Head']
bpy.ops.object.mode_set(mode='OBJECT')
def image(p, data=False): i = bpy.data.images.load(p); i.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; return i
import subprocess
def material(n):
    c = C['materials'][n]; m = bpy.data.materials.new(C['name'] + '_' + n); m.use_nodes = True; t = m.node_tree; p = next(q for q in t.nodes if q.type == 'BSDF_PRINCIPLED'); p.inputs['Specular IOR Level'].default_value = c.get('spec', .4); g = W + '/game/' + n; new_ = t.nodes.new; b = new_('ShaderNodeTexImage'); b.image = image((g + '_use.png' if os.path.exists(g + '_use.png') else g + '.png') if c.get('cut') or c.get('blend') else g + '.jpg'); t.links.new(b.outputs['Color'], p.inputs['Base Color'])
    if c.get('blend'): t.links.new(b.outputs['Alpha'], p.inputs['Alpha'])
    if c.get('cut'): x = new_('ShaderNodeMath'); x.operation = 'GREATER_THAN'; x.inputs[1].default_value = c['cut']; t.links.new(b.outputs['Alpha'], x.inputs[0]); t.links.new(x.outputs[0], p.inputs['Alpha'])
    if c.get('normal'): j = new_('ShaderNodeTexImage'); j.image = image(g + '_n.jpg', True); q = new_('ShaderNodeNormalMap'); q.inputs['Strength'].default_value = c['normal']; t.links.new(j.outputs['Color'], q.inputs['Color']); t.links.new(q.outputs['Normal'], p.inputs['Normal'])
    j = new_('ShaderNodeTexImage'); j.image = image(g + '_orm.jpg', True); q = new_('ShaderNodeSeparateColor'); t.links.new(j.outputs['Color'], q.inputs[0]); t.links.new(q.outputs['Green'], p.inputs['Roughness']); t.links.new(q.outputs['Blue'], p.inputs['Metallic']); m.use_backface_culling = not c.get('two', False); return m
half = lambda P, s: np.clip(.5 + s * P[:, 0] / .016, 0, 1)[:, None]
def keyset(d, P):
    K = {k[4:]: d[k] for k in d.files if k.startswith('key_')}; o = {}
    for a, b in dict(Blink_L='eyeBlinkLeft', Blink_R='eyeBlinkRight', jawOpen='jawOpen', LipsTogether='mouthClose', Purse='mouthPucker', BrowInner='browInnerUp').items():
        if a in K: o[b] = K[a]
    for a, b in dict(Smile='mouthSmile', BrowRaise='browOuterUp', Frown='browDown', CheekRaise='cheekSquint').items():
        if a in K:
            for s, S in ((1, 'Left'), (-1, 'Right')): o[b + S] = K[a] * half(P, s)
    o.update({k: v for k, v in K.items() if k[:3] in ('eye', 'jaw', 'mou', 'bro', 'che', 'nos')})          # (already under the game's names)
    return {k: v for k, v in o.items() if np.abs(v).max() > 1e-4}
MAT = {n: material(n) for n in C['materials']}; tot = [0, 0]
for lv, sfx in ((0, ''), (1, '_low')):
    for n in C['materials']:
        if lv and n not in C['far']: continue
        ready = lv and os.path.exists(W + '/game/%s_far.npz' % n); d = np.load(W + '/game/%s%s.npz' % (n, '_far' if ready else '')); P, T, N, uv, jn, w = (d[k] for k in ('P', 'T', 'N', 'uv', 'J', 'W')); P = P * KH; V = np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1).astype(float); Ng = np.stack([N[:, 0], -N[:, 2], N[:, 1]], -1).astype(float); Ng /= np.linalg.norm(Ng, axis=1, keepdims=True) + 1e-9
        if lv and n == 'skin' and os.path.exists(W + '/game/skin_fixed.json'): T = T[(T < json.load(open(W + '/game/skin_fixed.json'))[4]).all(1)]      # (no teeth far off)
        me = bpy.data.meshes.new(n); me.from_pydata(V.tolist(), [], T.tolist()); u = me.uv_layers.new(name='UVMap'); li = np.zeros(len(me.loops), int); me.loops.foreach_get('vertex_index', li); q = uv[li].astype(np.float32).copy(); q[:, 1] = 1 - q[:, 1]; u.data.foreach_set('uv', q.ravel()); o = bpy.data.objects.new(C['name'] + '_' + n + sfx, me); sc.collection.objects.link(o); (lambda ca: (ca.data.foreach_set('color', np.c_[d['C'], np.ones(len(d['C']))].astype(np.float32).ravel()), setattr(me.color_attributes, 'active_color_index', 0), setattr(me.color_attributes, 'render_color_index', 0)))(me.color_attributes.new('Color', 'FLOAT_COLOR', 'POINT')) if 'C' in d.files else None; me.materials.append(MAT[n]); wt, nn, vj = w, Ng, jn; look = C['materials'][n].get('godot')
        if look: o['look'] = json.dumps(look)          # (how Godot shall draw it: post_import.gd reads it off the node)
        if ready: pass
        elif lv:
            import bmesh; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.to_mesh(me); bm.free(); md = o.modifiers.new('d', 'DECIMATE'); md.ratio = C['far'][n] / len(me.polygons); m2 = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = m2; me = m2; from mathutils import kdtree; k = kdtree.KDTree(len(V)); [k.insert(p, i) for i, p in enumerate(V)]; k.balance(); ix = np.array([k.find(v.co)[1] for v in me.vertices]); wt, nn, vj = w[ix], Ng[ix], jn[ix]
        if not lv:
            ks = {a_: v_ * KH for a_, v_ in keyset(d, P / KH).items()}
            if ks: o.shape_key_add(name='Basis', from_mix=False)
            for kn, v in ks.items(): s = o.shape_key_add(name=kn, from_mix=False); s.value = 0.; s.data.foreach_set('co', (V + np.stack([v[:, 0], -v[:, 2], v[:, 1]], -1)).astype(np.float32).ravel())
            print(n, 'keys', list(ks))
        me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.normals_split_custom_set_from_vertices(nn.tolist()); tot[lv] += len(me.polygons); print('LEVEL', lv, n, len(me.polygons)); acc = {}
        for i in range(len(vj)):
            for a in range(4):
                if wt[i, a] > .003: b = pre + BONE[M['order'][vj[i, a]]]; acc.setdefault(b, {}).setdefault(i, 0.); acc[b][i] += float(wt[i, a])
        for b, q in acc.items():
            g = o.vertex_groups.new(name=b)
            for i, v in q.items(): g.add([i], v, 'REPLACE')
        o.parent = new; md = o.modifiers.new('Armature', 'ARMATURE'); md.object = new
print('TRIANGLES near', tot[0], 'far', tot[1])
acts = list(bpy.data.actions); ratio = J['Hips'].z / headw[pre + 'Hips'].z; loc1 = {n: (rot1[par[n]].transposed() @ rot1[n]) if par[n] else rot1[n] for n in names}; new.animation_data_create(); order, todo = [], [b for b in names if not par[b]]
if not old.animation_data: old.animation_data_create()
while todo: n = todo.pop(0); order.append(n); todo += [b for b in names if par[b] == n]
for t in list(old.animation_data.nla_tracks): t.mute = True
def use(o, a):
    o.animation_data.action = a
    if hasattr(o.animation_data, 'action_slot') and a and len(getattr(a, 'slots', [])): o.animation_data.action_slot = a.slots[0]
for a in acts:
    use(old, a); f0, f1 = (int(round(x)) for x in a.frame_range); nm = a.name.split('_Armature')[0]; b = bpy.data.actions.new('new_' + nm); new.animation_data.action = b; prev = {}
    for f in range(f0, f1 + 1):
        sc.frame_set(f); W0 = {n: Mw @ old.pose.bones[n].matrix for n in names}
        for n in order:
            p = par[n]; R = W0[n].to_3x3().normalized(); Lc = (W0[p].to_3x3().normalized().transposed() @ R) if p else R; q = (loc1[n].transposed() @ Lc).to_quaternion(); pb = new.pose.bones[n]; pb.rotation_mode = 'QUATERNION'
            if n in prev and prev[n].dot(q) < 0: q.negate()
            prev[n] = q.copy(); pb.rotation_quaternion = q; pb.keyframe_insert('rotation_quaternion', frame=f - f0)
            if not p: pb.location = rot1[n].transposed() @ (W0[n].to_translation() * ratio - J['Hips']); pb.keyframe_insert('location', frame=f - f0)
    new.animation_data.action = None; t = new.animation_data.nla_tracks.new(); t.name = nm; t.strips.new(nm, 0, b)
for pb in new.pose.bones: pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0)
for o in [o for o in bpy.data.objects if o is not new and o.parent is not new]: bpy.data.objects.remove(o)
for a in acts: bpy.data.actions.remove(a)
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', export_animations=True, export_animation_mode='NLA_TRACKS', export_force_sampling=False, export_yup=True, export_image_format='AUTO', export_def_bones=False, export_rest_position_armature=True, export_morph=True, export_morph_normal=False, export_morph_animation=False, export_extras=True, export_vertex_color='ACTIVE', export_active_vertex_color_when_no_material=False); print('WROTE', OUT, round(os.path.getsize(OUT) / 1e6, 1), 'MB')
