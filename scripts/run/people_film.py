"""people_film.py --people A,B --out DIR [--modes day,night] [--dry] : finished people (rows of your project's character registry) in the real game scene: walking and standing, by day and night: DIR/<mode>/f.avi, stills walk_*.png stand_*.png.
Environment: TP_REPO (your Godot project's checkout), GODOT (4.5.1, the console program on Windows; a display and a graphics card are needed), TP_LOCK (the shared lock folder). About 10 minutes a mode; everything ends by itself.
Host-project files it drives (override any of them with an environment variable): TP_FILM_GD (default TP_REPO/scripts/people_film.gd: a Godot script that films the named people and writes stills to --shots DIR; it must also make them blink near the camera, directly or via TP_BLINK_GD), TP_BLINK_GD (default TP_REPO/scripts/blink.gd), TP_NPC_JSON (default TP_REPO/characters/npc/npc.json: the character registry the names are checked against). Extra arguments your film script needs go in TP_FILM_ARGS (space separated); they are passed through after --people and --shots."""
import argparse, os, sys, subprocess, glob
a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('--people', required=True); a.add_argument('--out', required=True); a.add_argument('--modes', default='day,night'); a.add_argument('--dry', action='store_true'); a = a.parse_args(); E = os.environ; miss = [v for v in ('TP_REPO', 'GODOT') if not E.get(v)]
if miss: sys.exit('set ' + ', '.join(miss))
R, G = E['TP_REPO'], E['GODOT']; lock = E.get('TP_LOCK') or os.path.join(os.path.abspath(a.out), 'godot.lock'); out = os.path.abspath(a.out).replace('\\', '/'); film_gd = E.get('TP_FILM_GD') or R + '/scripts/people_film.gd'; blink_gd = E.get('TP_BLINK_GD') or R + '/scripts/blink.gd'; npc_json = E.get('TP_NPC_JSON') or R + '/characters/npc/npc.json'; need = [film_gd, blink_gd, npc_json]; miss = [f for f in need if not os.path.exists(f)]
if miss: sys.exit('missing in the checkout: ' + ', '.join(miss))
npc = open(npc_json, encoding='utf-8-sig').read(); no = [p for p in a.people.split(',') if '"%s"' % p not in npc]
if no: sys.exit('not in the character registry: ' + ', '.join(no))
film_res = 'res://' + os.path.relpath(film_gd, R).replace('\\', '/'); extra = E.get('TP_FILM_ARGS', '').split()
os.makedirs(out, exist_ok=True); jobs = [('import', [G, '--headless', '--path', R, '--import'], 20), ('check', [G, '--headless', '--path', R, '--check-only', '--script', film_res], 3)]
for m in a.modes.split(','): os.makedirs(out + '/' + m, exist_ok=True); jobs.append((m, [G, '--path', R, '--windowed', '--resolution', '1280x720', '--write-movie', '%s/%s/f.avi' % (out, m), '--fixed-fps', '30', '--', '--people=' + a.people, '--shots=%s/%s' % (out, m)] + extra + (['--night'] if m == 'night' else []), 25))
for n, c, lim in jobs:
    if a.dry: print(n, ' '.join(c)); continue
    log = '%s/%s.log' % (out, n); r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run_locked.py'), '--lock', lock, '--name', 'people_film', '--limit', str(lim), '--log', log, '--'] + c).returncode; t = open(log, encoding='utf-8', errors='replace').read(); print(n, 'exit', r, 'script errors', t.count('SCRIPT ERROR'), [l for l in t.split('\n') if l.startswith('FILM')][:3])
    if r: sys.exit(r)
print('stills:', len(glob.glob(out + '/*/*.png')))