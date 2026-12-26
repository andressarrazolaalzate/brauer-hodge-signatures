import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from nucleo import *
import hashlib
from collections import Counter
MASK=np.uint64
def mix(x):
    x=x.astype(np.uint64);x=(x^(x>>MASK(30)))*MASK(0xbf58476d1ce4e5b9);x=(x^(x>>MASK(27)))*MASK(0x94d049bb133111eb);return x^(x>>MASK(31))
def fwl2(A,maxr=30):
    n=len(A);C=mix((A+2*np.eye(n,dtype=np.int64)+11).astype(np.uint64));k=len(np.unique(C));r=0
    while r<maxr:
        L=mix(C[:,:,None]*MASK(3)+MASK(7)) ; R=C[None]*MASK(0x9e3779b97f4a7c15)
        s=mix(L+np.transpose(R,(0,1,2))).sum(1)   # sum_k h(C[i,k],C[k,j])
        C=mix(C*MASK(5)+mix(s)+MASK(1));r+=1;q=len(np.unique(C))
        if q==k:break
        k=q
    return (r,tuple(sorted(Counter(C.ravel().tolist()).items())))
def cliquevec(A):
    G=nx.from_numpy_array(A);return tuple(sorted(Counter(len(c) for c in nx.enumerate_all_cliques(G)).items()))
def graphlet5(A):
    n=len(A);c=np.array(list(itertools.combinations(range(n),5)));pr=list(itertools.combinations(range(5),2))
    B=np.stack([A[c[:,a],c[:,b]] for a,b in pr],1);code=(B<<np.arange(10)).sum(1)
    cnt=np.bincount(code,minlength=1024);can={}
    out=Counter()
    for x in np.nonzero(cnt)[0]:
        best=min(sum(((int(x)>>pr.index(tuple(sorted((q[a],q[b])))))&1)<<i for i,(a,b) in enumerate(pr)) for q in PER)
        out[best]+=int(cnt[x])
    return tuple(sorted(out.items()))
PER=list(itertools.permutations(range(5)))
def charp(M):  # exact charpoly mod two primes via evaluations not needed: integer rounding avoided
    import sympy; return tuple(int(v) for v in sympy.Matrix(M.tolist()).charpoly().all_coeffs())
def evalp(K):  return tuple(det(K-j*np.eye(len(K),dtype=np.int64)) for j in range(101,107))
def sep(L):n=len(L);return sum(L[i]!=L[j] for i in range(n) for j in range(i))
