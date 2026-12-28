"""glb_info.py FILE.glb [--most MB] : what a GLB holds: triangles, materials and expression names per mesh, bones, clips, pictures, size. Exit code 1 when bigger than --most."""
import sys, json, struct, os
if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): print(__doc__); sys.exit(0)
f = sys.argv[1]; d = open(f, 'rb').read(); 
if d[:4] != b'glTF': sys.exit('not a GLB: ' + f)
n = struct.unpack('<I', d[12:16])[0]; J = json.loads(d[20:20 + n]); A = J.get('accessors', []); mb = len(d) / 1048576; tot = 0; mat = [m.get('name', '?') for m in J.get('materials', [])]
for m in J.get('meshes', []):
    t = sum(A[p['indices']]['count'] // 3 if 'indices' in p else A[p['attributes']['POSITION']]['count'] // 3 for p in m['primitives']); tot += t; print('%-28s %7d triangles  %s  %d keys' % (m.get('name', '?'), t, ', '.join(mat[p['material']] if 'material' in p else '-' for p in m['primitives']), len(m['primitives'][0].get('targets', []))))
keys = sorted({k for m in J.get('meshes', []) for k in m.get('extras', {}).get('targetNames', [])}); print('expressions:', ', '.join(keys) or 'none'); print('bones', max([len(s['joints']) for s in J.get('skins', [])] or [0]), 'clips', len(J.get('animations', [])), [a.get('name') for a in J.get('animations', [])][:20])
for i in J.get('images', []): b = J['bufferViews'][i['bufferView']]['byteLength'] / 1e6 if 'bufferView' in i else 0; print('picture %-24s %.2f MB %s' % (i.get('name', '?'), b, i.get('mimeType', '')))
print('all', tot, 'triangles', '%.2f MB (1024 x 1024)' % mb)
if '--most' in sys.argv and mb > float(sys.argv[sys.argv.index('--most') + 1]): print('TOO BIG'); sys.exit(1)