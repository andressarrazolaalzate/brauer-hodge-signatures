"""Clasificación con validación cruzada anidada según PROTOCOLO.md.
Uso: python3 01_clasificar.py RUTA_DATOS CONJUNTO REPETICIONES"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firmas import *
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV

ruta, d, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
gs, y = cargar(ruta, d)
if d == 'IMDB-BINARY':
    metodos = ['B-1', 'B-1-diag', 'B-1+Stokes-1', 'B-1-diag+Stokes-1-diag', 'Stokes-1', 'Adj', 'NetLSD', 'WL-sin']
else:
    metodos = ['B-mu', 'B-1', 'B-mu-diag', 'B-1-diag', 'B-mu-perm'] + [f'B-mu-s{s}' for s in (1, 2, 3, 5, 8, 16)] + \
              ['Lw', 'Adj', 'NetLSD', 'B-mu+Stokes-mu', 'WL-et', 'WL-sin']
perts = [('limpio', 0, None), ('borrar', .05, 'borrar'), ('borrar', .10, 'borrar'), ('añadir', .05, 'añadir'), ('añadir', .10, 'añadir')]
versiones = {}
for nombre, f, modo in perts:
    rng = np.random.default_rng(12345)
    versiones[(nombre, f)] = gs if modo is None else [perturbar(g, f, modo, rng) for g in gs]

def X_de(m, G):
    if m.startswith('WL'): raise RuntimeError
    partes = m.split('+')
    return np.hstack([np.array([rasgos(g, p, np.random.default_rng(7)) for g in G]) for p in partes])

out = {}; tiempos = {}
for m in metodos:
    t0 = time.time()
    if m.startswith('WL'):
        todos = [g for k in versiones for g in versiones[k]]
        Xall = wl_vectores(todos, etiquetas=(m == 'WL-et'))
        Xall = Xall / np.linalg.norm(Xall, axis=1, keepdims=True)
        N = len(gs); Xv = {k: Xall[i * N:(i + 1) * N] for i, k in enumerate(versiones)}
    else:
        Xv = {k: X_de(m, G) for k, G in versiones.items()}
    tiempos[m] = time.time() - t0
    t1 = time.time(); acc = {f'{k[0]}{k[1]}': [] for k in versiones}
    for r in range(R):
        ext = StratifiedKFold(10, shuffle=True, random_state=r)
        res = {f'{k[0]}{k[1]}': [] for k in versiones}
        X0 = Xv[('limpio', 0)]
        for tr, te in ext.split(X0, y):
            inner = StratifiedKFold(5, shuffle=True, random_state=100 + r)
            if m.startswith('WL'):
                K = lambda a, b: a @ b.T
                gsr = GridSearchCV(SVC(kernel='precomputed'), {'C': [0.1, 1, 10, 100]}, cv=inner, n_jobs=4)
                gsr.fit(K(X0[tr], X0[tr]), y[tr])
                for k in versiones: res[f'{k[0]}{k[1]}'].append(gsr.score(K(Xv[k][te], X0[tr]), y[te]))
            else:
                dim = X0.shape[1]
                gsr = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                                   {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': [g / dim for g in (0.01, 0.1, 1)]},
                                   cv=inner, n_jobs=4)
                gsr.fit(X0[tr], y[tr])
                for k in versiones: res[f'{k[0]}{k[1]}'].append(gsr.score(Xv[k][te], y[te]))
        for k in res: acc[k].append(float(np.mean(res[k])))
    out[m] = acc; tiempos[m + ' (clasificación)'] = time.time() - t1
    print(d, m, 'limpio %.4f ± %.4f' % (np.mean(acc['limpio0']), np.std(acc['limpio0'])),
          'rasgos %.1fs' % tiempos[m], 'cv %.0fs' % (time.time() - t1), flush=True)
    os.makedirs('resultados', exist_ok=True)
    json.dump(dict(conjunto=d, repeticiones=R, exactitud=out, tiempos_s=tiempos),
              open(f'resultados/{d}.json', 'w'), indent=1, ensure_ascii=False)
