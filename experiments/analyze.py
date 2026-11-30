"""同じ chars/token での F1 を比べる（重み 0→1→5→20 の点を折れ線で補間）。"""
import json, sys
import numpy as np
from pathlib import Path

def curve(res, fam):
    pts = [(res['A_none']['dp']['chars_per_token'], res['A_none']['dp']['F1'])]
    for sfx in ('', '_w5', '_w20'):
        r = res[fam + sfx]['dp']; pts.append((r['chars_per_token'], r['F1']))
    pts.sort()
    return np.array(pts)

def interp(c, x):
    if x < c[0, 0] or x > c[-1, 0]: return None
    return float(np.interp(x, c[:, 0], c[:, 1]))

for pattern in sys.argv[1:]:
    print('##', pattern)
    files = sorted(Path('results').glob(pattern))
    rows = {}
    for f in files:
        res = json.loads(f.read_text())['results']
        cs = {fam: curve(res, fam) for fam in ('B_frog', 'C_ngram', 'D_shuffled')}
        for x in (1.85, 1.8, 1.7, 1.6, 1.5, 1.4):
            vals = {fam: interp(c, x) for fam, c in cs.items()}
            rows.setdefault(x, []).append(vals)
    print('c/t   ' + '  '.join(f'{k:>10}' for k in ('B_frog', 'C_ngram', 'D_shuffled')) + '   B-C    B-D  (n)')
    for x, lst in rows.items():
        def m(fam):
            v = [d[fam] for d in lst if d[fam] is not None]; return (np.mean(v), len(v)) if v else (None, 0)
        ok = [d for d in lst if all(v is not None for v in d.values())]
        bc = np.mean([d['B_frog'] - d['C_ngram'] for d in ok]) if ok else None
        bd = np.mean([d['B_frog'] - d['D_shuffled'] for d in ok]) if ok else None
        cells = []
        for fam in ('B_frog', 'C_ngram', 'D_shuffled'):
            v, n = m(fam); cells.append(f'{v:10.3f}' if v is not None else f'{"-":>10}')
        fmt = lambda v: f'{v:+.3f}' if v is not None else '   -  '
        print(f'{x:4.2f}  ' + '  '.join(cells) + f'  {fmt(bc)} {fmt(bd)}  ({len(ok)})')
