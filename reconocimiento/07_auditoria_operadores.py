"""Comprobaciones independientes de los operadores."""
import sys, os, os, numpy as np, itertools, scipy.linalg as sl
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from firmas import brauer_M, aristas, triangulos, comp2, comp3, cob, vert_brauer, stokes_brauer, logcalor, T_GRID
rng=np.random.default_rng(3)

def masa_directa(M,simp):
    """det M[sigma,tau] calculado a mano, sin comp2/comp3."""
    k=len(simp); out=np.empty((k,k))
    for a,s in enumerate(simp):
        for b,t in enumerate(simp):
            out[a,b]=np.linalg.det(M[np.ix_(s,t)])
    return out

print('=== comp2 y comp3 frente al determinante directo ===')
err2=err3=0
for _ in range(40):
    n=rng.integers(4,8); A=np.triu((rng.random((n,n))<0.6).astype(float),1); A=A+A.T
    e=aristas(A); t=triangulos(A)
    if not t: continue
    M=brauer_M(A,A)
    err2=max(err2,np.abs(comp2(M,e)-masa_directa(M,e)).max())
    err3=max(err3,np.abs(comp3(M,t)-masa_directa(M,t)).max())
print('error maximo comp2 %.2e, comp3 %.2e'%(err2,err3))

print()
print('=== L_B,0 por la identidad de Hadamard frente a la definicion M^-1 d0^T M1 d0 ===')
err=0
for _ in range(40):
    n=rng.integers(4,9); A=np.triu((rng.random((n,n))<0.5).astype(float),1); A=A+A.T
    if A.sum()==0: continue
    W=A*rng.integers(1,7,size=A.shape); W=np.triu(W,1); W=W+W.T
    M=brauer_M(A,W); e=aristas(A); d0=cob([(i,) for i in range(n)],e)
    L_def=np.linalg.solve(M, d0.T@comp2(M,e)@d0)
    lam_def=np.sort(np.linalg.eigvals(L_def).real)
    lam_cod=np.sort(vert_brauer(A,W))
    err=max(err,np.abs(lam_def-lam_cod).max())
print('error maximo en el espectro de vertices: %.2e'%err)

print()
print('=== Stokes: el operador preserva ker delta_1 y d1 d0 = 0 ===')
err4=err5=0
for _ in range(30):
    n=rng.integers(4,8); A=np.triu((rng.random((n,n))<0.7).astype(float),1); A=A+A.T
    e=aristas(A); t=triangulos(A)
    if not t: continue
    M=brauer_M(A,A); d0=cob([(i,) for i in range(n)],e); d1=cob(e,t)
    err4=max(err4,np.abs(d1@d0).max())
    M1=comp2(M,e); M2=comp3(M,t)
    T=np.linalg.solve(M1, d1.T@M2@d1)
    # autovalores reales y no negativos
    lam=np.linalg.eigvals(T); err5=max(err5,abs(lam.imag).max(), -min(lam.real)-1e-9)
print('max |d1 d0| = %.2e ; mayor parte imaginaria / autovalor negativo = %.2e'%(err4,err5))

print()
print('=== el rasgo es el LOGARITMO de la traza de calor, no la traza ===')
lam=np.array([0.,1.,4.])
print('logcalor(t=1) = %.6f'%logcalor(lam)[np.argmin(abs(T_GRID-1))])
print('log( media exp(-lam) ) = %.6f'%np.log(np.mean(np.exp(-lam))))
print('media exp(-lam)        = %.6f'%np.mean(np.exp(-lam)))
