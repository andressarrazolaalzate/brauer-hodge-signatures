"""Los tres descriptores decisivos de Mutagenicity con 10 repeticiones, para poder aplicar Wilcoxon.
Mismas particiones y semillas que 01_clasificar.py. Escribe resultados/Mutagenicity_10rep.json.
Uso: python3 05_clave_10rep.py RUTA_DATOS"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firmas import cargar, perturbar, rasgos
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV

ruta, d, R = sys.argv[1], 'Mutagenicity', 10
gs, y = cargar(ruta, d)
metodos = ['B-mu', 'B-1', 'B-mu-perm', 'B-mu-diag', 'Lw']
perts = [('limpio', 0, None), ('borrar', .05, 'borrar'), ('borrar', .10, 'borrar'),
         ('añadir', .05, 'añadir'), ('añadir', .10, 'añadir')]
versiones = {}
for nombre, f, modo in perts:
    rng = np.random.default_rng(12345)
    versiones[(nombre, f)] = gs if modo is None else [perturbar(g, f, modo, rng) for g in gs]

f_json = 'resultados/Mutagenicity_10rep.json'
j = json.load(open(f_json)) if os.path.exists(f_json) else dict(conjunto=d, repeticiones=R, exactitud={}, tiempos_s={})
for m in metodos:
    if m in j['exactitud']: continue
    t0 = time.time()
    Xv = {k: np.array([rasgos(g, m, np.random.default_rng(7)) for g in G]) for k, G in versiones.items()}
    j['tiempos_s'][m] = time.time() - t0
    t1 = time.time(); acc = {f'{k[0]}{k[1]}': [] for k in versiones}
    X0 = Xv[('limpio', 0)]; dim = X0.shape[1]
    for r in range(R):
        ext = StratifiedKFold(10, shuffle=True, random_state=r)
        res = {f'{k[0]}{k[1]}': [] for k in versiones}
        for tr, te in ext.split(X0, y):
            inner = StratifiedKFold(5, shuffle=True, random_state=100 + r)
            gsr = GridSearchCV(make_pipeline(StandardScaler(), SVC()),
                               {'svc__C': [0.1, 1, 10, 100], 'svc__gamma': [g / dim for g in (0.01, 0.1, 1)]},
                               cv=inner, n_jobs=4)
            gsr.fit(X0[tr], y[tr])
            for k in versiones: res[f'{k[0]}{k[1]}'].append(gsr.score(Xv[k][te], y[te]))
        for k in res: acc[k].append(float(np.mean(res[k])))
        print('  %s repeticion %d: %.4f' % (m, r, acc['limpio0'][-1]), flush=True)
    j['exactitud'][m] = acc; j['tiempos_s'][m + ' (clasificación)'] = time.time() - t1
    print(d, m, '10 rep limpio %.4f ± %.4f' % (np.mean(acc['limpio0']), np.std(acc['limpio0'])), flush=True)
    json.dump(j, open(f_json, 'w'), indent=1, ensure_ascii=False)
