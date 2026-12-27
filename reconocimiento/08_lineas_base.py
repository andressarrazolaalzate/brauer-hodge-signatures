"""Lineas base anadidas tras fijar el protocolo: solo n, m y triangulos (Tabla II) y L1-up de peso unidad.
Mismas particiones que 01_clasificar.py. Uso: python3 08_lineas_base.py RUTA_DATOS CONJUNTO REPETICIONES PROCESOS"""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from firmas import *
import json,time
from joblib import Parallel,delayed
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
d,R,J=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]);gs,y=cargar(sys.argv[1],sys.argv[2])
print(d,'grafos con vertices aislados',sum((g['A'].sum(1)==0).any() for g in gs),'mayoria %.4f'%(np.unique(y,return_counts=True)[1].max()/len(y)),flush=True)
X={'solo n,m,t':np.array([estruct(g['A']) for g in gs],float)}
if d=='IMDB-BINARY':
    def l1(g):
        e=aristas(g['A']);t=triangulos(g['A'])
        if not t:return logcalor(np.zeros(len(e)))
        q=cob(e,t);return logcalor(np.linalg.eigvalsh(q.T@q))
    B=np.array([rasgos(g,'B-1') for g in gs]);t0=time.time();L=np.array([l1(g) for g in gs]);print('ms/grafo L1up',time.time()-t0)
    X['B-1 (control)']=B;X['B-1 + L1up peso unidad']=np.hstack([B,L,X['solo n,m,t']]);X['L1up solo']=np.hstack([L,X['solo n,m,t']])
def fold(Z,r,tr,te):
    dim=Z.shape[1];g=GridSearchCV(make_pipeline(StandardScaler(),SVC()),{'svc__C':[.1,1,10,100],'svc__gamma':[v/dim for v in(.01,.1,1)]},cv=StratifiedKFold(5,shuffle=True,random_state=100+r),n_jobs=1)
    return g.fit(Z[tr],y[tr]).score(Z[te],y[te])
for k,Z in X.items():
    jobs=[(r,tr,te) for r in range(R) for tr,te in StratifiedKFold(10,shuffle=True,random_state=r).split(Z,y)]
    s=np.array(Parallel(J)(delayed(fold)(Z,*j) for j in jobs)).reshape(R,10).mean(1)
    print(d,k,'%.4f +- %.4f'%(s.mean(),s.std()),flush=True);json.dump(s.tolist(),open(f"resultados/base_{d}_{k.replace(' ','_').replace(',','')}.json",'w'))
