"""Recuento exacto de firmas de Stokes en los catalogos cubicos, con racionales (Fraction), sin usar el codigo del repositorio.
Espectro no nulo de T = M1^-1 d1^T M2 d1  <->  matriz t x t  (d1 M1^-1 d1^T) M2; se guarda su polinomio caracteristico exacto.
Uso: python stokes_exacto.py catalogo.g6"""
import sys, networkx as nx
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
from multiprocessing import Pool
def det3(m): return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
def solve(A,B):
    n=len(A); W=[[F(x) for x in A[i]]+[F(x) for x in B[i]] for i in range(n)]
    for i in range(n):
        q=next(r for r in range(i,n) if W[r][i]); W[i],W[q]=W[q],W[i]
        v=W[i][i]; W[i]=[x/v for x in W[i]]
        for r in range(n):
            if r!=i and W[r][i]:
                f=W[r][i]; W[r]=[a-f*b if b else a for a,b in zip(W[r],W[i])]
    return [w[n:] for w in W]
def firma(line):
    G=nx.from_graph6_bytes(line); E=[tuple(sorted(e)) for e in G.edges()]; b0=nx.number_connected_components(G)
    T=[c for c in combinations(sorted(G),3) if all(G.has_edge(a,b) for a,b in combinations(c,2))]
    if not T: return b0,0,()
    m=lambda i,j: G.degree(i)+4 if i==j else int(G.has_edge(i,j))
    M1=[[m(a,c)*m(b,d)-m(a,d)*m(b,c) for c,d in E] for a,b in E]
    M2=[[det3([[m(i,j) for j in t] for i in s]) for t in T] for s in T]
    ix={e:k for k,e in enumerate(E)}; d1=[[0]*len(E) for _ in T]
    for r,(a,b,c) in enumerate(T): d1[r][ix[b,c]]=1; d1[r][ix[a,c]]=-1; d1[r][ix[a,b]]=1
    X=solve(M1,[list(x) for x in zip(*d1)]); t=len(T)
    P=[[sum(d1[r][k]*X[k][s] for k in range(len(E)) if d1[r][k]) for s in range(t)] for r in range(t)]
    Q=[[sum(P[r][k]*M2[k][s] for k in range(t)) for s in range(t)] for r in range(t)]
    # Faddeev-LeVerrier
    c=[F(1)]; N=[[F(0)]*t for _ in range(t)]
    for k in range(1,t+1):
        N=[[sum(Q[i][l]*N[l][j] for l in range(t))+(c[-1] if i==j else 0) for j in range(t)] for i in range(t)]
        c.append(-sum(Q[i][l]*N[l][i] for i in range(t) for l in range(t))/k)
    while c and c[-1]==0: c.pop()
    return b0,t,tuple(c[1:])
if __name__=='__main__':
    L=[l.strip() for l in open(sys.argv[1],'rb') if l.strip()]
    with Pool(4) as p: R=p.map(firma,L,20)
    n=len(L); tot=n*(n-1)//2; sep=lambda K: tot-sum(c*(c-1)//2 for c in Counter(K).values())
    S=[r[2] for r in R]; Z=[(r[0],r[2]) for r in R]
    print(n,'espectros no nulos distintos',len(set(S)),'pares',sep(S),'de',tot)
    print('  con dim ker (b0) incluida:',len(set(Z)),'pares',sep(Z))
    print('  sin triangulos',sum(r[1]==0 for r in R),'b0 entre ellos',Counter(r[0] for r in R if r[1]==0))
    if n==540: print('  pares coespectrales',[(R[i-1][0]==R[j-1][0],R[i-1][2]==R[j-1][2],[str(x) for x in R[i-1][2]]) for i,j in((84,471),(208,210),(243,248))])
