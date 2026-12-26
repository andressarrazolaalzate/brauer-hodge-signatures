import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from nucleo import *;import time,scipy.linalg as sl,scipy.sparse as sp
for n in (100,300,1000):
    a=nx.to_numpy_array(nx.random_geometric_graph(n,(10/(np.pi*n))**.5,seed=1),dtype=np.int64);k=a.sum(1)>0;a=a[np.ix_(k,k)]
    A=sp.csr_matrix(a*1.)
    t=time.time();M=sp.diags(a.sum(1)+4.)+A;S=(M.multiply(A@M@A)-(M@A).multiply(A@M));t1=time.time();sl.eigh(S.toarray(),M.toarray(),eigvals_only=True);t2=time.time();sl.eigvalsh(a*1.);t3=time.time()
    o=[len(a),'m',int(a.sum()//2),'S',round(t1-t,4),'eig',round(t2-t1,4),'adj eig',round(t3-t2,4)]
    if n<=300:
        M,d0,d1,M1,M2=full(a);t=time.time();np.trace(sl.cho_solve(sl.cho_factor(M1*1.),(d1.T*1.)@((M2*1.)@d1)));o+=['tri',len(d1),'stokes solve, masses given',round(time.time()-t,3)]
    else:o+=['tri',len(cl(a,3))]
    print(o,flush=True)
