import sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
CAT=os.environ.get('CATALOGOS',os.path.join(os.path.dirname(os.path.abspath(__file__)),'datos'))
SAL=os.path.join(os.path.dirname(os.path.abspath(__file__)),'salida')
os.makedirs(SAL,exist_ok=True)
from invariantes import *;import pickle
F=pickle.load(open(os.path.join(SAL,'srg.pkl'),'rb'));r=list(F);G=[F[x] for x in r]
cv=[cliquevec(a) for a in G];print('clique',sep(cv),'graphlet',sep([graphlet5(a) for a in G]),'2fwl',sep([fwl2(a) for a in G]),fwl2(G[0]))
print('140790',cv[r.index(140790)],'461602',cv[r.index(461602)])
u=[];ok=True;rk=set();L=[]
for a in G:
    M,d0,d1,M1,M2=full(a);S=d0.T@M1@d0
    ok&=(S==3924*np.eye(25,dtype=int)-252*a-36).all();rk.add((np.linalg.matrix_rank(d1),d1.shape))
    u.append(evalp(d1.T@d1));L.append(np.trace(np.linalg.solve(M1.astype(float),(d1.T@M2@d1).astype(float))))
print('S formula',ok,'rank',rk,'L1up',sep(u));L=sorted(L);print('real traces',np.round(L,4),'min gap',min(np.diff(L)))
print('graph6 lookup');
for s in (1,2,3,4,5,8,16):
    t=[trT(a,s=s) for a in G];print('shift',s,'stokes trace separates',sep([x[1] for x in t]),'singular',sum(x[0]==0 for x in t))
A=g6(b'MhCGGEDoHc@bSoiO?');B=g6(b'MhC?GUDoHc@bT_iO?')
print('pair: 2fwl differs',fwl2(A)!=fwl2(B),'charpoly equal',charp(A)==charp(B),'clq',cliquevec(A)==cliquevec(B),'graphlet',graphlet5(A)==graphlet5(B),'L1up',[evalp(cob(cl(X,2),cl(X,3)).T@cob(cl(X,2),cl(X,3))) for X in (A,B)])
for s in (1,2,3,4,5,8,16):print(s,[(trip(Mm(X,s),Sh(X,Mm(X,s))),trT(X,s=s)[1]) for X in(A,B)])
sp=[np.sort(np.linalg.eigvals(np.linalg.solve(Mm(X)*1.,Sh(X,Mm(X))*1.)).real) for X in(A,B)];print('pair spec diff',np.abs(sp[0]-sp[1]).max(),sp[0].max())
