import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from nucleo import *
from collections import defaultdict
rng=np.random.default_rng(1)
bad=0
for _ in range(200):
    n=rng.integers(4,11);A=np.triu(rng.random((n,n))<.5,1).astype(np.int64);A=A+A.T
    if (A.sum(1)==0).any() or len(cl(A,3))==0:continue
    M,d0,d1,M1,M2=full(A);S=d0.T@M1@d0
    bad+=not (S==Sh(A,M)).all()
    N=A@A
    for i in range(n):
        for j in range(n):
            if i!=j and not A[i,j]: bad+= S[i,j]!=-N[i,j]**2
print('hadamard mismatches',bad)
A=g6(b'MhCGGEDoHc@bSoiO?');B=g6(b'MhC?GUDoHc@bT_iO?')
for X in (A,B):
    M=Mm(X);S=Sh(X,M);iv=pow(det(M),-1,p)
    M,d0,d1,M1,M2=full(X,True);Sd=d0.T@M1@d0
    print('deg',set(X.sum(1)),'tri',len(cl(X,3)),'chi(1)',det(S-M),'norm',trip(M,S),'diag',trip(M,Sd),'trT',trT(X),'trTdiag',trT(X,True))
    print(' adj',np.round(np.linalg.eigvalsh(X.astype(float)),4)[:5],'L1up',np.round(np.linalg.eigvalsh((d1.T@d1).astype(float)),4)[-6:])
for f in ('14','16'):
    G=rd(os.path.join(CAT,f'cubic_graph{f}.g6'))
    tr=[];raw=[];cp=defaultdict(list);tf=0;dz=0
    for i,X in enumerate(G):
        M=Mm(X);S=Sh(X,M);dz+=det(M)==0
        tr.append(trip(M,S));raw.append(det(S-M))
        cp[tuple(np.round(np.poly(X.astype(float))).astype(int))].append(i+1);tf+=len(cl(X,3))==0
    print(f,len(G),'regular3',all((X.sum(1)==3).all() for X in G),'distinct triples',len(set(tr)),'norm j=1',len({t[0] for t in tr}),'raw j=1',len(set(raw)),'detM0',dz,'trianglefree',tf)
    c=[v for v in cp.values() if len(v)>1];print(' cospectral classes',len(c),c[:5])
    if f=='14':
        for v in c:
            print(v,[raw[i-1] for i in v],[tr[i-1][0] for i in v],'tri',[len(cl(G[i-1],3)) for i in v])
