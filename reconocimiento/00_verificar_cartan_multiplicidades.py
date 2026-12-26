"""Comprobación numérica de M_mu = D_mu + 4I + A_mu.
La matriz de Cartan se obtiene contando caminos de la base del álgebra de configuración
de Brauer (subcaminos de los ciclos especiales, Green-Schroll / Sierra 2018), no con la
fórmula cerrada. Cada polígono P_v = {alpha_e : v in e} U {tau_v1, tau_v2}; alpha_e tiene
valencia 2 y multiplicidad mu(e); los tau son truncados (valencia 1, mu = 1)."""
import numpy as np, networkx as nx, random, itertools
def cartan_correcto(G, mu, r=2):
    # versión cuidada: por cada símbolo y cada aparición de V (occ = 1 aquí), los caminos
    # salen de una sola posición del ciclo de longitud mu*val
    V = list(G.nodes()); ix = {v: i for i, v in enumerate(V)}; n = len(V)
    C = 2 * np.eye(n, dtype=np.int64)
    for (u, w) in G.edges():
        m = mu[frozenset((u, w))]; ciclo = [u, w] * m; L = len(ciclo)
        for s in (0, 1):                   # una posición por aparición (occ(alpha,V)=1)
            for l in range(1, L):
                C[ix[ciclo[s]], ix[ciclo[(s + l) % L]]] += 1
    return V, C
random.seed(0); fallos = 0; casos = 0
for n in range(3, 11):
    for _ in range(30):
        G = nx.gnp_random_graph(n, 0.5, seed=random.randrange(10**9))
        if any(d == 0 for _, d in G.degree()): continue
        mu = {frozenset(e): random.choice([1, 2, 3, 4, 6]) for e in G.edges()}
        V, C = cartan_correcto(G, mu)
        A = nx.to_numpy_array(G, nodelist=V, dtype=np.int64)
        Amu = np.array([[mu[frozenset((a, b))] if A[i, j] else 0 for j, b in enumerate(V)] for i, a in enumerate(V)])
        D = np.diag(A.sum(1)); Dmu = np.diag(Amu.sum(1))
        P = np.diag(A.sum(1) + 2)          # |P_v| = deg v + r
        M = C + P
        ok_C = np.array_equal(C, 2*np.eye(len(V), dtype=np.int64) + Amu + Dmu - D)
        ok_M = np.array_equal(M, Dmu + 4*np.eye(len(V), dtype=np.int64) + Amu)
        ok_pd = np.linalg.eigvalsh(M.astype(float)).min() > 0
        # dim del álgebra: 2|Gamma1| + sum_alpha val(alpha)(mu val - 1) (Green-Schroll)
        dimL = 2*len(V) + sum(2*(2*mu[frozenset(e)] - 1) for e in G.edges())
        ok_dim = C.sum() == dimL
        casos += 1; fallos += not (ok_C and ok_M and ok_pd and ok_dim)
print("casos", casos, "fallos", fallos)
# mu = 1 reproduce la Cartan 2I + A del artículo
G = nx.petersen_graph(); mu = {frozenset(e): 1 for e in G.edges()}
V, C = cartan_correcto(G, mu); A = nx.to_numpy_array(G, nodelist=V, dtype=np.int64)
print("mu=1 da 2I+A:", np.array_equal(C, 2*np.eye(10, dtype=np.int64) + A))

# Teorema 1 con M_mu: S = d0^T C2(M) d0 frente a M o (AMA) - (MA) o (AM), A sin pesos
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'exacto'))
from nucleo import cl, cob, comp
ok = 0; tot = 0
for n in range(4, 12):
    for _ in range(20):
        G = nx.gnp_random_graph(n, 0.45, seed=random.randrange(10**9))
        if any(d == 0 for _, d in G.degree()): continue
        A = nx.to_numpy_array(G, dtype=np.int64)
        W = np.triu(np.random.default_rng(tot).choice([1,2,3,4,6], size=A.shape), 1); W = (W + W.T) * A
        M = np.diag(W.sum(1) + 4) + W
        v, e = cl(A, 1), cl(A, 2); d0 = cob(v, e); M1 = comp(M, e)
        S1 = d0.T @ M1 @ d0; S2 = M*(A@M@A) - (M@A)*(A@M)
        S3 = M*(W@M@W) - (M@W)*(W@M)
        tot += 1; ok += np.array_equal(S1, S2)
        if tot == 1: print("con A_mu en lugar de A coincide:", np.array_equal(S1, S3))
print("Hadamard con A sin pesos:", ok, "de", tot)
