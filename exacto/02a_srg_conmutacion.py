import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from nucleo import *
import pickle
def issrg(A):
    return (A@A==12*np.eye(25,dtype=int)+5*A+6*(1-np.eye(25,dtype=int)-A)).all()
def LS(L):
    P=[(i,j,L[i][j]) for i in range(5) for j in range(5)]
    return np.array([[int(a!=b and any(x==y for x,y in zip(a,b))) for b in P] for a in P],dtype=np.int64)
cyc=[[(i+j)%5 for j in range(5)] for i in range(5)]
oth=[[0,1,2,3,4],[1,0,3,4,2],[2,3,4,0,1],[3,4,1,2,0],[4,2,0,1,3]]
seeds=[LS(cyc),LS(oth)]
print([bool(issrg(a)) for a in seeds])
def desc(A):
    n=26;S=np.zeros((n,n),dtype=np.int64);B=np.zeros((n,n),dtype=np.int64);B[1:,1:]=A
    S=1-2*B;np.fill_diagonal(S,0)
    for v in range(n):
        s=S[v].copy();s[v]=1;T=S*s[:,None]*s[None];k=[i for i in range(n) if i!=v]
        X=((1-T)//2)[np.ix_(k,k)];np.fill_diagonal(X,0);yield X
def comple(A):return 1-A-np.eye(len(A),dtype=np.int64)
def gm(A,rng,tries):
    # Godsil-McKay switching sets of size 4 (regular induced; outside 0,2,4)
    for c in itertools.combinations(range(25),4):
        R=A[np.ix_(c,c)]
        if len(set(R.sum(1)))>1:continue
        o=[i for i in range(25) if i not in c];s=A[np.ix_(o,c)].sum(1)
        if not set(s)<={0,2,4} or 2 not in s:continue
        B=A.copy()
        for i,q in zip(o,s):
            if q==2:
                for j in c:B[i,j]=B[j,i]=1-B[i,j]
        yield B
found={};todo=list(seeds)
def add(A):
    if not issrg(A):return
    r=trT(A)[1]
    if r not in found:found[r]=A;todo.append(A);print(len(found),r,flush=True)
q=todo;todo=[]
for a in q:add(a)
while todo and len(found)<15:
    a=todo.pop()
    for f in (desc(a),[comple(a)],gm(a,None,0)):
        seen=set()
        for b in f:
            h=nx.weisfeiler_lehman_graph_hash(nx.from_numpy_array(b),iterations=1) if 0 else tuple(sorted(np.bincount([len(cl(b[np.ix_(np.nonzero(b[i])[0],np.nonzero(b[i])[0])],3)) for i in range(25)])))
            add(b)
            if len(found)==15:break
paper=[819590,53371,955220,140790,363949,185603,175033,713691,51544,461602,707142,873240,783452,921732,29404]
print('match',set(found)==set(paper),len(set(found)&set(paper)),set(found)-set(paper))
pickle.dump({r:found[r] for r in found},open(os.path.join(SAL,'srg.pkl'),'wb'))
