import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from invariantes import *;from collections import defaultdict,Counter
f=sys.argv[1];G=rd(os.path.join(CAT,f'cubic_graph{f}.g6'))
T=[];D=defaultdict(list)
for i,a in enumerate(G):
    if not cl(a,3):T.append(())
    else:
        M,d0,d1,M1,M2=full(a)
        X=np.linalg.solve(M1*1.,(d1.T@M2@d1)*1.);w=np.sort(np.linalg.eigvals(X).real);T.append(tuple(np.round(w[w>1e-6],5)))
    b=a.astype(object);P=np.eye(len(a),dtype=object);t=[]
    for _ in range(len(a)):P=P.dot(b);t.append(int(np.trace(P)))
    D[tuple(t)].append(i)
c=[len(v) for v in D.values()];print(f,'adj classes',Counter(c),'pairs',sum(x*(x-1)//2 for x in c),'of',len(G)*(len(G)-1)//2)
print(f,'distinct Stokes spectra',len(set(T)),'largest class',Counter(T).most_common(3))
if f=='14':print([(T[i-1],T[j-1]) for i,j in((84,471),(208,210),(243,248))])
