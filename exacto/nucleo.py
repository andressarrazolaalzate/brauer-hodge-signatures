import numpy as np, networkx as nx, itertools, sys
from fractions import Fraction
p=1000003
def cl(A,k):
    n=len(A);nb=[set(np.nonzero(A[i])[0]) for i in range(n)]
    c=[(i,) for i in range(n)]
    for _ in range(k-1):
        c=[s+(j,) for s in c for j in sorted(set.intersection(*[nb[i] for i in s])) if j>s[-1]]
    return c
def cob(a,b):
    ix={s:i for i,s in enumerate(a)};d=np.zeros((len(b),len(a)),dtype=np.int64)
    for r,t in enumerate(b):
        for q in range(len(t)): d[r,ix[t[:q]+t[q+1:]]]=(-1)**q
    return d
def comp(M,c):
    c=np.array(c);k=c.shape[1]
    X=M[c[:,None,:,None],c[None,:,None,:]]
    if k==2: return X[...,0,0]*X[...,1,1]-X[...,0,1]*X[...,1,0]
    return (X[...,0,0]*(X[...,1,1]*X[...,2,2]-X[...,1,2]*X[...,2,1])-X[...,0,1]*(X[...,1,0]*X[...,2,2]-X[...,1,2]*X[...,2,0])+X[...,0,2]*(X[...,1,0]*X[...,2,1]-X[...,1,1]*X[...,2,0]))
def solve(M,K):  # mod p; returns det, X
    n=len(M);W=np.concatenate([M,K],1)%p;det=1
    for i in range(n):
        q=i+int(np.nonzero(W[i:,i])[0][0]) if W[i:,i].any() else None
        if q is None:return 0,None
        if q!=i: W[[i,q]]=W[[q,i]];det=-det
        det=det*int(W[i,i])%p
        W[i]=W[i]*pow(int(W[i,i]),-1,p)%p
        f=W[:,i].copy();f[i]=0
        nz=np.nonzero(f)[0];W[nz]=(W[nz]-f[nz,None]*W[i])%p
    return det%p,W[:,n:]
def det(M):
    W=M.copy()%p;n=len(W);d=1
    for i in range(n):
        nz=np.nonzero(W[i:,i])[0]
        if not len(nz):return 0
        q=i+int(nz[0])
        if q!=i:W[[i,q]]=W[[q,i]];d=-d
        d=d*int(W[i,i])%p;iv=pow(int(W[i,i]),-1,p)
        W[i+1:]=(W[i+1:]-(W[i+1:,i]*iv%p)[:,None]*W[i])%p
    return d%p
def Mm(A,s=4,mu=1):return np.diag(A.sum(1)+s)+mu*A
def Sh(A,M):return M*(A@M@A)-(M@A)*(A@M)
def full(A,diag=False,s=4):
    M=Mm(A,s);v,e,t=cl(A,1),cl(A,2),cl(A,3)
    d0=cob(v,e);d1=cob(e,t);M1=comp(M,e);M2=comp(M,t)
    if diag:M1=np.diag(np.diag(M1));M2=np.diag(np.diag(M2))
    return M,d0,d1,M1,M2
def trT(A,diag=False,s=4):
    M,d0,d1,M1,M2=full(A,diag,s)
    dd,X=solve(M1,d1.T@M2@d1); return dd,int(np.trace(X)%p)
def trip(M,S,pts=(1,2,3)):
    iv=pow(det(M),-1,p);return tuple(det(S-j*M)*iv%p for j in pts)
def rd(f):return [nx.to_numpy_array(nx.from_graph6_bytes(l.strip()),dtype=np.int64,nodelist=None) for l in open(f,'rb') if l.strip()]
def g6(s):return nx.to_numpy_array(nx.from_graph6_bytes(s),dtype=np.int64)
