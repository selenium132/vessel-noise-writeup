"""2026-11-27 ruler v2: moment-tilted (E[y]=.115,E[y2]=.0736 from public identities) and y-binned reweights of val_v3c2 OOF, 4 same-scale (x0.5) submitted candidates vs public RMSE. Mac, no Test read."""
import numpy as np, json
from scipy.optimize import least_squares
from scipy.stats import spearmanr
o=np.load('results/exp1118m_oof.npz'); y=o['y']; g=np.load('results/exp1121c_valpreds.npz')
V={'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK'],'rankMG03':.5*g['rank_M_G_0.3']}
pub={'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'rankMG03':0.807171}
pr=np.array([1-pub[k] for k in V])
def f(t):
    w=np.exp(t[0]*y+t[1]*y*y); w/=w.sum(); return [(w*y).sum()-.115,(w*y*y).sum()-.0736]
s=least_squares(f,[-3,0]); w=np.exp(s.x[0]*y+s.x[1]*y*y); w/=w.sum()
z=y==0; w65=np.where(z,.65/z.mean(),.35/(1-z.mean())); w65/=w65.sum()
out={}
for nm,ww in [('plain',np.full(len(y),1/len(y))),('pi0.65',w65),('moment_tilt',w)]:
    r=np.array([np.sqrt((ww*(v-y)**2).sum()) for v in V.values()])
    out[nm]=dict(rmse=r.round(4).tolist(),spearman=float(spearmanr(r,pr)[0]))
    print(nm,r.round(4).tolist(),'spearman %.2f'%spearmanr(r,pr)[0])
print('tilt moments',(w*y).sum(),(w*y*y).sum(),'ESS',1/(w**2).sum(),'public',pr.round(4).tolist())
json.dump(out|{'public':pr.tolist(),'order':list(V)},open('results/exp1127k_ruler_tilt4.json','w'),indent=1)
