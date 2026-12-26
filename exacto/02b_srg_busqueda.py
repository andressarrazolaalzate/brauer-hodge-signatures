import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from ortools.sat.python import cp_model
import time,random
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'02a_srg_conmutacion.py')).read().split("q=todo")[0]
exec(src)
paper=[819590,53371,955220,140790,363949,185603,175033,713691,51544,461602,707142,873240,783452,921732,29404]
def drain():
    while todo and len(found)<15:
        a=todo.pop()
        for f in (desc(a),[comple(a)],gm(a,None,0)):
            for b in f:add(b)
for a in list(todo):add(a)
drain()
def search(order,fixed,seed,tl):
    n=25;perm=list(range(n))
    for s in range(fixed,n,order):
        for i in range(order):perm[s+i]=s+(i+1)%order
    m=cp_model.CpModel();rep={};x={}
    for i in range(n):
        for j in range(i+1,n):
            if (i,j) in x:continue
            v=m.NewBoolVar('');a,b=i,j
            while (min(a,b),max(a,b)) not in x:
                x[min(a,b),max(a,b)]=v;a,b=perm[a],perm[b]
    X=lambda i,j:x[min(i,j),max(i,j)]
    pr={}
    def P(a,b):
        k=tuple(sorted((a.Index(),b.Index())))
        if k[0]==k[1]:return a
        if k not in pr:
            z=m.NewBoolVar('');m.AddBoolOr([a.Not(),b.Not(),z]);m.AddImplication(z,a);m.AddImplication(z,b);pr[k]=z
        return pr[k]
    for i in range(n):m.Add(sum(X(i,j) for j in range(n) if j!=i)==12)
    for i in range(n):
        for j in range(i+1,n):m.Add(sum(P(X(i,k),X(j,k)) for k in range(n) if k not in(i,j))==6-X(i,j))
    s=cp_model.CpSolver();s.parameters.random_seed=seed;s.parameters.max_time_in_seconds=tl;s.parameters.num_workers=4;s.parameters.randomize_search=True
    r=s.Solve(m)
    if r in(cp_model.OPTIMAL,cp_model.FEASIBLE):
        A=np.zeros((n,n),dtype=np.int64)
        for (i,j),v in x.items():A[i,j]=A[j,i]=s.Value(v)
        return A
t0=time.time();sd=0
while len(found)<15 and time.time()-t0<500:
    sd+=1
    for o,f in((3,1),(3,4),(2,1),(2,5),(3,7)):
        if len(found)==15 or time.time()-t0>500:break
        A=search(o,f,sd,20)
        print(o,f,sd,A is not None,len(found),int(time.time()-t0),flush=True)
        if A is not None:add(A);drain()
print('match',set(found)==set(paper),len(found),set(found)-set(paper))
pickle.dump(found,open(os.path.join(SAL,'srg.pkl'),'wb'))
