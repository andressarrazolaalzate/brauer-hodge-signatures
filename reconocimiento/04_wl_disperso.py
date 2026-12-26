"""Solo los descriptores WL, con histogramas dispersos, y los fusiona en resultados/CONJUNTO.json.
Mismas particiones y semillas que 01_clasificar.py.
Uso: python3 04_wl_disperso.py RUTA_DATOS CONJUNTO REPETICIONES"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from firmas import cargar, perturbar
from scipy.sparse import csr_matrix
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV

ruta, d, R = sys.argv[1], sys.argv[2], int(sys.argv[3])
gs, y = cargar(ruta, d)
metodos = ['WL-sin'] if d == 'IMDB-BINARY' else ['WL-et', 'WL-sin']

perts = [('limpio', 0, None), ('borrar', .05, 'borrar'), ('borrar', .10, 'borrar'),
         ('añadir', .05, 'añadir'), ('añadir', .10, 'añadir')]
versiones = {}
for nombre, f, modo in perts:
    rng = np.random.default_rng(12345)
    versiones[(nombre, f)] = gs if modo is None else [perturbar(g, f, modo, rng) for g in gs]

def wl_disperso(gs, h=5, etiquetas=True):
    dic = {}; datos = []; indices = []; indptr = [0]
    for g in gs:
        A = g['A']; n = len(A); nb = [np.nonzero(A[i])[0] for i in range(n)]
        c = [('a', int(x)) for x in g['nl']] if etiquetas else [('a', 0)] * n
        cnt = {}
        for it in range(h + 1):
            for x in c:
                k = dic.setdefault((it, x), len(dic)); cnt[k] = cnt.get(k, 0) + 1
            c = [(c[i], tuple(sorted((int(g['el'][i, j]) if etiquetas else 0, c[j]) for j in nb[i]))) for i in range(n)]
            c = [('h', hash(x)) for x in c]
        indices.extend(cnt.keys()); datos.extend(cnt.values()); indptr.append(len(indices))
    return csr_matrix((np.array(datos, float), np.array(indices), np.array(indptr)),
                      shape=(len(gs), len(dic)))

f_json = f'resultados/{d}.json'
j = json.load(open(f_json)) if os.path.exists(f_json) else dict(conjunto=d, repeticiones=R, exactitud={}, tiempos_s={})
for m in metodos:
    t0 = time.time()
    todos = [g for k in versiones for g in versiones[k]]
    Xall = wl_disperso(todos, etiquetas=(m == 'WL-et'))
    nrm = np.sqrt(Xall.multiply(Xall).sum(1)).A.ravel(); nrm[nrm == 0] = 1
    Xall = csr_matrix(Xall.multiply(1 / nrm[:, None]))
    N = len(gs); Xv = {k: Xall[i * N:(i + 1) * N] for i, k in enumerate(versiones)}
    j['tiempos_s'][m] = time.time() - t0
    print(d, m, 'columnas %d, rasgos %.0fs' % (Xall.shape[1], j['tiempos_s'][m]), flush=True)
    t1 = time.time(); acc = {f'{k[0]}{k[1]}': [] for k in versiones}
    X0 = Xv[('limpio', 0)]
    for r in range(R):
        ext = StratifiedKFold(10, shuffle=True, random_state=r)
        res = {f'{k[0]}{k[1]}': [] for k in versiones}
        for tr, te in ext.split(np.zeros(N), y):
            inner = StratifiedKFold(5, shuffle=True, random_state=100 + r)
            Ktr = (X0[tr] @ X0[tr].T).toarray()
            gsr = GridSearchCV(SVC(kernel='precomputed'), {'C': [0.1, 1, 10, 100]}, cv=inner, n_jobs=4)
            gsr.fit(Ktr, y[tr])
            for k in versiones:
                res[f'{k[0]}{k[1]}'].append(gsr.score((Xv[k][te] @ X0[tr].T).toarray(), y[te]))
        for k in res: acc[k].append(float(np.mean(res[k])))
        print('  repeticion %d: %.4f' % (r, acc['limpio0'][-1]), flush=True)
    j['exactitud'][m] = acc; j['tiempos_s'][m + ' (clasificación)'] = time.time() - t1
    print(d, m, 'limpio %.4f ± %.4f  cv %.0fs' % (np.mean(acc['limpio0']), np.std(acc['limpio0']), time.time() - t1), flush=True)
    json.dump(j, open(f_json, 'w'), indent=1, ensure_ascii=False)
