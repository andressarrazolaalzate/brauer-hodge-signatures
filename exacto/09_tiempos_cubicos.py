"""Tiempo de ensamblado disperso de (M, S_B) en grafos cubicos aleatorios: mediana sobre tres semillas."""
import time, numpy as np, networkx as nx, scipy.sparse as sp
def ensambla(A):
    M = sp.diags(np.asarray(A.sum(1)).ravel() + 4.0, format='csr') + A
    return M, M.multiply(A @ M @ A) - (M @ A).multiply(A @ M)
ensambla(sp.csr_matrix(nx.to_scipy_sparse_array(nx.random_regular_graph(3, 100, seed=9), dtype=float)))
for n in (10**2, 10**3, 10**4):
    t = []
    for s in range(3):
        A = sp.csr_matrix(nx.to_scipy_sparse_array(nx.random_regular_graph(3, n, seed=s), dtype=float))
        t0 = time.perf_counter(); ensambla(A); t.append(time.perf_counter() - t0)
    print(n, 'mediana %.4f s' % np.median(t), [round(x, 5) for x in t])
