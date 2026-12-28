"""a person's settings: every tool is called with NAME (a folder under TP_WORK, or a path) and reads NAME/person.json. Paths in it are relative to that file."""
import json, os, sys
WORK = os.path.abspath(os.environ.get('TP_WORK', '.')); SHARED = os.path.join(WORK, 'shared').replace('\\', '/')
_m = sys.modules.get('__main__'); _doc = getattr(_m, '__doc__', None) or ''
if '-h' in sys.argv[1:] or '--help' in sys.argv[1:] or (len(sys.argv) < 2 and ' NAME' in _doc): print(_doc.strip() or 'usage: TOOL.py NAME'); sys.exit(0)


def get(name):
    d = os.path.abspath(name if os.path.exists(os.path.join(name, 'person.json')) else os.path.join(WORK, name)).replace('\\', '/')
    if not os.path.exists(d + '/person.json'): sys.exit('no settings: %s/person.json (copy scripts/person.example.json there; set TP_WORK to the folder that holds the people)' % d)
    S = json.load(open(d + '/person.json', encoding='utf-8-sig')); os.makedirs(d + '/head', exist_ok=True)
    for k in ('face', 'body'):
        if S.get(k) and not os.path.isabs(S[k]): S[k] = d + '/' + S[k]
    return d, S