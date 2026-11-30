"""2026-11-20 ruler fix: reweight val (exp1118m_oof, val_v3c2 OOF) so y moments match test (E[y]=.115, E[y^2]=.0736, from public-score identities in exp1120_calib), score = weighted RMSE; compare corr with public RMSE across 5 submitted vectors (REF x1, REF x.5, HUR x.5, MASK x.5, const .1). Mac only, no submission."""
import numpy as np, json
from scipy.optimize import least_squares
o=np.load('results/exp1118m_oof.npz'); y=o['y']
V={'W2':o['REF'],'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK'],'const0.1':np.full_like(y,.1)}
pub={'W2':0.694937,'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'const0.1':0.7539}
pr=np.array([1-pub[k] for k in V])
def rm(p,w=None):
    w=np.ones_like(y) if w is None else w
    return np.array([np.sqrt((w*(v-y)**2).sum()/w.sum()) for v in V.values()])
def cor(a): return float(np.corrcoef(a,pr)[0,1])
def spear(a): 
    r=lambda x: np.argsort(np.argsort(x)); return float(np.corrcoef(r(a),r(pr))[0,1])
res={}
base=rm(None); res['plain']=(cor(base),spear(base),base.round(4).tolist())
z=y==0
w65=np.where(z,.65/z.mean(),.35/(1-z.mean())); b=rm(None,w65); res['pi0.65']=(cor(b),spear(b),b.round(4).tolist())
# moment match tilt
def f(t):
    w=np.exp(t[0]*y+t[1]*y*y); w/=w.sum(); return [(w*y).sum()-.115,(w*y*y).sum()-.0736]
s=least_squares(f,[-3,0]); w=np.exp(s.x[0]*y+s.x[1]*y*y); w/=w.sum()
print('tilt',s.x,'moments',(w*y).sum(),(w*y*y).sum(),'ESS',1/(w**2).sum())
t=rm(None,w*len(y)); res['moment_tilt']=(cor(t),spear(t),t.round(4).tolist())
print('public rmse',pr.round(4).tolist())
for k,v in res.items(): print(k,'pearson %.3f spearman %.3f'%v[:2],v[2])
# 4 non-const only
json.dump({k:{'pearson':v[0],'spearman':v[1],'rmse':v[2]} for k,v in res.items()}|{'public':pr.tolist(),'tilt':s.x.tolist(),'ESS':float(1/(w**2).sum())},open('results/exp1120_ruler.json','w'),indent=1)
