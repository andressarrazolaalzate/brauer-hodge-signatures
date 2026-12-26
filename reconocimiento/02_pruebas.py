"""Pruebas estadísticas y tablas resumen a partir de resultados/*.json.
Uso: python3 02_pruebas.py CARPETA_RESULTADOS [CONJUNTO ...]"""
import sys, os, json, numpy as np
from scipy.stats import wilcoxon

carpeta = sys.argv[1]
conjuntos = sys.argv[2:] or ['MUTAG', 'PTC_MR', 'Mutagenicity', 'IMDB-BINARY']

def holm(ps):
    o = np.argsort(ps); m = len(ps); aj = np.empty(m); prev = 0.0
    for r, i in enumerate(o):
        v = min(1.0, (m - r) * ps[i]); prev = max(prev, v); aj[i] = prev
    return aj

lineas = []
for d in conjuntos:
    f = os.path.join(carpeta, d + '.json')
    if not os.path.exists(f):
        lineas.append(f'# {d}: sin resultados\n'); continue
    j = json.load(open(f)); R = j['repeticiones']; acc = j['exactitud']
    ref = 'B-mu' if 'B-mu' in acc else 'B-1'
    lineas.append(f'\n## {d}  ({R} repeticiones, referencia {ref})\n')
    lineas.append('| método | limpio | borrar 5% | borrar 10% | añadir 5% | añadir 10% | p (Wilcoxon) | p (Holm) |')
    lineas.append('|---|---|---|---|---|---|---|---|')
    otros = [m for m in acc if m != ref]
    ps = []
    for m in otros:
        a = np.array(acc[ref]['limpio0']); b = np.array(acc[m]['limpio0'])
        dif = b - a
        if R >= 6 and np.any(dif != 0):
            ps.append(float(wilcoxon(a, b).pvalue))
        else:
            ps.append(float('nan'))
    aj = holm(np.where(np.isnan(ps), 1.0, ps)) if ps else []
    orden = [ref] + otros
    pmap = dict(zip(otros, zip(ps, aj)))
    for m in orden:
        cel = []
        for k in ['limpio0', 'borrar0.05', 'borrar0.1', 'añadir0.05', 'añadir0.1']:
            v = acc[m].get(k)
            cel.append('%.3f ± %.3f' % (np.mean(v), np.std(v)) if v else '—')
        if m == ref:
            p = ['—', '—']
        else:
            pv, pa = pmap[m]
            p = ['—' if np.isnan(pv) else '%.4f' % pv, '—' if np.isnan(pv) else '%.4f' % pa]
        lineas.append('| %s | %s | %s |' % (m, ' | '.join(cel), ' | '.join(p)))
    if R < 6:
        lineas.append(f'\nCon {R} repeticiones no se aplica la prueba de Wilcoxon: su p mínimo alcanzable '
                      f'({2**-R*2:.2f}) no permite rechazar nada.')
    # criterios del protocolo
    lineas.append('\nCriterios fijados antes de ver los datos:')
    def med(m): return np.mean(acc[m]['limpio0']) if m in acc else None
    for txt, a, b in [('multiplicidades frente a mu=1', 'B-mu', 'B-1'),
                      ('multiplicidades frente a pesos permutados', 'B-mu', 'B-mu-perm'),
                      ('acoplamiento frente a masas diagonales', 'B-mu', 'B-mu-diag'),
                      ('acoplamiento (mu=1) frente a masas diagonales', 'B-1', 'B-1-diag'),
                      ('Brauer frente a Laplaciano ponderado', 'B-mu', 'Lw')]:
        x, yv = med(a), med(b)
        if x is None or yv is None: continue
        lineas.append('- %s: %.4f vs %.4f -> %s' % (txt, x, yv, 'se cumple' if x > yv else 'NO se cumple'))
    t = j.get('tiempos_s', {})
    if t:
        tr = sum(v for k, v in t.items() if '(clasificación)' not in k)
        tc = sum(v for k, v in t.items() if '(clasificación)' in k)
        lineas.append('\nTiempos: rasgos %.0f s en total, clasificación %.0f s en total.' % (tr, tc))

txt = '\n'.join(lineas)
print(txt)
open(os.path.join(carpeta, 'tablas.md'), 'w').write(txt + '\n')
