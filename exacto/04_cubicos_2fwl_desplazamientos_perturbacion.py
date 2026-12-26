import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from invariantes import *;from scipy.spatial import cKDTree;import scipy.linalg as sl
f=sys.argv[1];G=rd(os.path.join(CAT,f'cubic_graph{f}.g6'));n=len(G)
print(f,'2-FWL distinct',len({fwl2(a) for a in G}),flush=True)
for s in (1,2,3,4,5,8,16):
    T=[];z=0
    for a in G:
        M=Mm(a,s)
        if det(M)==0:z+=1;continue
        T.append(trip(M,Sh(a,M)))
    print(f,'shift',s,'distinct',len(set(T)),'of',len(T),'singular mod p',z,flush=True)
sp=np.array([sl.eigh(Sh(a,Mm(a)).astype(float),Mm(a).astype(float),eigvals_only=True) for a in G])
d,_=cKDTree(sp).query(sp,k=2,p=np.inf);print(f,'NN spectra Linf min/median',d[:,1].min(),np.median(d[:,1]),'max eig',sp.max())
t=np.geomspace(1e-3,1,60);H=np.exp(-sp[:,:,None]*t).sum(1);d,_=cKDTree(H).query(H,k=2,p=np.inf);print(f,'NN heat curve min/median',d[:,1].min(),np.median(d[:,1]))
ad=np.array([np.linalg.eigvalsh(a.astype(float)) for a in G]);da,_=cKDTree(ad).query(ad,k=2,p=np.inf);print(f,'adj distinct NN<1e-8:',(da[:,1]<1e-8).sum(),'adj NN median',np.median(da[:,1]))
# robustness: one degree-preserving double edge swap vs nearest other catalog graph
rng=np.random.default_rng(0);R=[];Ra=[]
for i in rng.choice(n,300,replace=n<300):
    a=G[i].copy()
    while 1:
        E=np.argwhere(np.triu(a));e,g=E[rng.choice(len(E),2,replace=False)];x,y=e;u,v=g
        if len({x,y,u,v})==4 and not a[x,u] and not a[y,v]:break
    b=a.copy();b[x,y]=b[y,x]=b[u,v]=b[v,u]=0;b[x,u]=b[u,x]=b[y,v]=b[v,y]=1
    w=sl.eigh(Sh(b,Mm(b)).astype(float),Mm(b).astype(float),eigvals_only=True);R.append(np.abs(w-sp[i]).max());Ra.append(np.abs(np.linalg.eigvalsh(b.astype(float))-ad[i]).max())
print(f,'swap change median brauer',np.median(R),'adj',np.median(Ra))
if f=='14':
    for i,j in((84,471),(208,210),(243,248)):
        X,Y=G[i-1],G[j-1];q=[]
        for a in(X,Y):
            c=cob(cl(a,2),cl(a,3));q.append((evalp(c.T@c),fwl2(a),trT(a)[1]))
        print(i,j,'L1up equal',q[0][0]==q[1][0],'2fwl differ',q[0][1]!=q[1][1],'stokes tr',q[0][2],q[1][2],'graphlet eq',graphlet5(X)==graphlet5(Y))
