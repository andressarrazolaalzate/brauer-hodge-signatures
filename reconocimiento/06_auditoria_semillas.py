"""Control de pesos barajados con otras semillas, solo datos limpios, 3 repeticiones."""
import sys, os, os, json, time, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from firmas import cargar, vert_brauer, logcalor, estruct
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV

gs,y = cargar(os.environ.get('DATOS','datos'),'Mutagenicity')
def feats(sem):
    X=[]
    for g in gs:
        A,W=g['A'],g['W']
        if sem is None: lam=vert_brauer(A,W)
        else:
            i,j=np.nonzero(np.triu(A,1)); w=W[i,j].copy(); np.random.default_rng(sem).shuffle(w)
            Wp=np.zeros_like(W); Wp[i,j]=w; Wp=Wp+Wp.T; lam=vert_brauer(A,Wp)
        X.append(np.concatenate([logcalor(lam),estruct(A)]))
    return np.array(X)
def cv(X,R=10):
    acc=[]; dim=X.shape[1]
    for r in range(R):
        ext=StratifiedKFold(10,shuffle=True,random_state=r); f=[]
        for tr,te in ext.split(X,y):
            inner=StratifiedKFold(5,shuffle=True,random_state=100+r)
            gsr=GridSearchCV(make_pipeline(StandardScaler(),SVC()),
                {'svc__C':[0.1,1,10,100],'svc__gamma':[g/dim for g in (0.01,0.1,1)]},cv=inner,n_jobs=4)
            gsr.fit(X[tr],y[tr]); f.append(gsr.score(X[te],y[te]))
        acc.append(float(np.mean(f)))
    return acc
res={}
for nom,sem in [('perm semilla 1 (10 rep)',1)]:
    t0=time.time(); X=feats(sem); a=cv(X)
    res[nom]=a; print('%-26s %.4f +- %.4f   (%.0f s)'%(nom,np.mean(a),np.std(a),time.time()-t0), flush=True)
    json.dump(res,open('resultados/auditoria_semillas.json','w'),indent=1,ensure_ascii=False)
