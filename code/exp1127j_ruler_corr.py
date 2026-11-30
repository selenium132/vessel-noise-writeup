"""2026-11-27 ruler check: public RMSE vs several local metrics on the same-scale (x0.5) submitted candidates. Mac only, Test not read for metrics."""
import numpy as np, json
from scipy.stats import spearmanr, pearsonr
o=np.load('results/exp1118m_oof.npz'); y=o['y']; g=np.load('results/exp1121c_valpreds.npz'); print(g.files)
V={'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK']}
pub={'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327}
pr=np.array([1-pub[k] for k in V])
def M(p):
    z=y==0
    return {'allRMSE':np.sqrt(((p-y)**2).mean()),'E[p2]-2E[py]':(p**2).mean()-2*(p*y).mean(),
     'corr':np.corrcoef(p,y)[0,1],'RMSE_y>=.5':np.sqrt(((p-y)[y>=.5]**2).mean()),'RMSE_y<.1':np.sqrt(((p-y)[y<.1]**2).mean()),'RMSE_zero':np.sqrt((p[z]**2).mean()),
     'meanp':p.mean(),'Ey2':(y**2).mean(),'Ey':y.mean()}
R={k:M(v) for k,v in V.items()}
for m in R['MASK']:
    a=[R[k][m] for k in V]; print(m,np.round(a,4).tolist(),'pearson vs public %.2f spearman %.2f'%(pearsonr(a,pr)[0],spearmanr(a,pr)[0]))
print('public',pr.round(4).tolist())
json.dump({'public_rmse':pr.tolist(),'metrics':R},open('results/exp1127j_ruler_corr.json','w'),indent=1,default=float)
