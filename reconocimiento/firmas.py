"""Carga de TUDataset y descriptores espectrales (Brauer y alternativas)."""
import numpy as np, scipy.linalg as sl, itertools
from scipy.special import logsumexp

T_GRID = np.logspace(-2, 2, 20)
# multiplicidad por código de enlace, según el README de cada conjunto (simple 2, aromático 3, doble 4, triple 6)
MU = {'MUTAG': {0: 3, 1: 2, 2: 4, 3: 6},
      'PTC_MR': {0: 6, 1: 4, 2: 2, 3: 3},
      'Mutagenicity': {0: 2, 1: 4, 2: 6},
      'IMDB-BINARY': None}

def cargar(ruta, d):
    p = f'{ruta}/{d}/{d}_'
    gi = np.loadtxt(p + 'graph_indicator.txt', dtype=int)
    E = np.loadtxt(p + 'A.txt', dtype=int, delimiter=',') - 1
    y = np.loadtxt(p + 'graph_labels.txt', dtype=int)
    el = np.loadtxt(p + 'edge_labels.txt', dtype=int) if MU[d] else np.zeros(len(E), int)
    nl = np.loadtxt(p + 'node_labels.txt', dtype=int) if MU[d] else np.zeros(len(gi), int)
    inicio = np.searchsorted(gi, np.arange(1, len(y) + 1))
    gs = []
    for g in range(len(y)):
        nodos = np.nonzero(gi == g + 1)[0]; o = nodos[0]; n = len(nodos)
        sel = gi[E[:, 0]] == g + 1
        A = np.zeros((n, n), int); W = np.zeros((n, n), int)
        for (a, b), l in zip(E[sel], el[sel]):
            if a == b: continue
            A[a - o, b - o] = A[b - o, a - o] = 1
            W[a - o, b - o] = W[b - o, a - o] = MU[d][l] if MU[d] else 1
        etiq = np.zeros((n, n), int)
        for (a, b), l in zip(E[sel], el[sel]): etiq[a - o, b - o] = etiq[b - o, a - o] = l
        gs.append(dict(A=A, W=W, nl=nl[nodos], el=etiq))
    return gs, y

def triangulos(A):
    n = len(A); nb = [set(np.nonzero(A[i])[0]) for i in range(n)]
    return [(i, j, k) for i in range(n) for j in nb[i] if j > i for k in nb[i] & nb[j] if k > j]

def aristas(A):
    i, j = np.nonzero(np.triu(A, 1)); return list(zip(i.tolist(), j.tolist()))

def comp2(M, e):
    e = np.array(e).reshape(-1, 2); a, b = e[:, 0], e[:, 1]
    return M[a][:, a] * M[b][:, b] - M[a][:, b] * M[b][:, a]

def comp3(M, t, bloque=1500):
    t = np.array(t).reshape(-1, 3); T = len(t); out = np.empty((T, T))
    for s in range(0, T, bloque):
        r = t[s:s + bloque]
        X = M[r[:, None, :, None], t[None, :, None, :]]
        out[s:s + bloque] = (X[..., 0, 0] * (X[..., 1, 1] * X[..., 2, 2] - X[..., 1, 2] * X[..., 2, 1])
                             - X[..., 0, 1] * (X[..., 1, 0] * X[..., 2, 2] - X[..., 1, 2] * X[..., 2, 0])
                             + X[..., 0, 2] * (X[..., 1, 0] * X[..., 2, 1] - X[..., 1, 1] * X[..., 2, 0]))
    return out

def cob(a, b):
    ix = {s: i for i, s in enumerate(a)}; d = np.zeros((len(b), len(a)))
    for r, t in enumerate(b):
        for q in range(len(t)): d[r, ix[t[:q] + t[q + 1:]]] = (-1) ** q
    return d

def logcalor(lam):
    lam = np.asarray(lam, float)
    if len(lam) == 0: return np.zeros(len(T_GRID))
    return logsumexp(-np.outer(T_GRID, lam), axis=1) - np.log(len(lam))

def brauer_M(A, W, s=4):
    return np.diag(W.sum(1) + s).astype(float) + W

def vert_brauer(A, W, s=4, diag=False):
    M = brauer_M(A, W, s)
    if not diag:
        S = M * (A @ M @ A) - (M @ A) * (A @ M)     # Teorema 1, A sin pesos
    else:
        e = aristas(A)
        if not e: return np.zeros(len(A))
        d0 = cob([(i,) for i in range(len(A))], e)
        S = d0.T @ np.diag(np.diag(comp2(M, e))) @ d0
    return sl.eigh(S, M, eigvals_only=True)

def stokes_brauer(A, W, s=4, diag=False):
    e = aristas(A); t = triangulos(A)
    if not t: return np.zeros(len(e))
    M = brauer_M(A, W, s); M1 = comp2(M, e); M2 = comp3(M, t)
    if diag: M1 = np.diag(np.diag(M1)); M2 = np.diag(np.diag(M2))
    d1 = cob(e, t)
    return sl.eigh(d1.T @ M2 @ d1, M1, eigvals_only=True)

def estruct(A):
    return [len(A), A.sum() / 2, len(triangulos(A))]

def rasgos(g, metodo, rng=None):
    A, W = g['A'], g['W']
    if metodo == 'B-mu': lam = vert_brauer(A, W)
    elif metodo == 'B-1': lam = vert_brauer(A, A)
    elif metodo == 'B-mu-diag': lam = vert_brauer(A, W, diag=True)
    elif metodo == 'B-1-diag': lam = vert_brauer(A, A, diag=True)
    elif metodo == 'B-mu-perm':
        i, j = np.nonzero(np.triu(A, 1)); w = W[i, j].copy(); rng.shuffle(w)
        Wp = np.zeros_like(W); Wp[i, j] = w; Wp = Wp + Wp.T; lam = vert_brauer(A, Wp)
    elif metodo.startswith('B-mu-s'): lam = vert_brauer(A, W, s=int(metodo[6:]))
    elif metodo == 'Lw': lam = np.linalg.eigvalsh(np.diag(W.sum(1)) - W)
    elif metodo == 'Adj': lam = -np.linalg.eigvalsh(A.astype(float))
    elif metodo == 'NetLSD':
        d = A.sum(1); di = np.where(d > 0, 1 / np.sqrt(np.maximum(d, 1)), 0)
        lam = np.linalg.eigvalsh(np.diag((d > 0).astype(float)) - di[:, None] * A * di[None])
    elif metodo == 'Stokes-mu': lam = stokes_brauer(A, W)
    elif metodo == 'Stokes-1': lam = stokes_brauer(A, A)
    elif metodo == 'Stokes-1-diag': lam = stokes_brauer(A, A, diag=True)
    else: raise ValueError(metodo)
    return np.concatenate([logcalor(lam), estruct(A)])

def wl_vectores(gs, h=5, etiquetas=True):
    """Histogramas de subárboles WL (h iteraciones). Con etiquetas: átomo y enlace."""
    dic = {}; filas = []
    cols = []
    for g in gs:
        A = g['A']; n = len(A); nb = [np.nonzero(A[i])[0] for i in range(n)]
        c = [('a', int(x)) for x in g['nl']] if etiquetas else [('a', 0)] * n
        cnt = {}
        for it in range(h + 1):
            for x in c:
                k = dic.setdefault((it, x), len(dic)); cnt[k] = cnt.get(k, 0) + 1
            c = [(c[i], tuple(sorted((int(g['el'][i, j]) if etiquetas else 0, c[j]) for j in nb[i]))) for i in range(n)]
            c = [('h', hash(x)) for x in c]
        filas.append(cnt)
    X = np.zeros((len(gs), len(dic)))
    for r, cnt in enumerate(filas):
        for k, v in cnt.items(): X[r, k] = v
    return X

def perturbar(g, frac, modo, rng):
    A = g['A'].copy(); W = g['W'].copy(); el = g['el'].copy(); n = len(A)
    e = aristas(A); k = int(round(frac * len(e)))
    if modo == 'borrar' and k:
        for idx in rng.choice(len(e), size=k, replace=False):
            a, b = e[idx]; A[a, b] = A[b, a] = W[a, b] = W[b, a] = 0
    if modo == 'añadir' and k:
        no = [(a, b) for a in range(n) for b in range(a + 1, n) if not A[a, b]]
        for idx in rng.choice(len(no), size=min(k, len(no)), replace=False):
            a, b = no[idx]; A[a, b] = A[b, a] = 1; W[a, b] = W[b, a] = 2 if W.max() > 1 else 1
            el[a, b] = el[b, a] = -1
    return dict(A=A, W=W, nl=g['nl'], el=el)
