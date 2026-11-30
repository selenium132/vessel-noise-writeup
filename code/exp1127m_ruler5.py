"""2026-11-27 ruler v3: 5 submitted candidates incl. W2 unscaled (x1.0) vs public RMSE; moment-tilt reweight and y=0-only diagnostic of val_v3c2 OOF. Mac, no Test read."""
import numpy as np, json
from scipy.optimize import least_squares
from scipy.stats import spearmanr, pearsonr
o=np.load('results/exp1118m_oof.npz'); y=o['y']; g=np.load('results/exp1121c_valpreds.npz')
V={'W2x1':o['REF'],'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK'],'rankMG03':.5*g['rank_M_G_0.3']}
pub={'W2x1':0.694937,'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'rankMG03':0.807171}
pr=np.array([1-pub[k] for k in V]); n=len(y)
def tilt(m1,m2):
    f=lambda t:[(lambda w:[(w*y).sum()-m1,(w*y*y).sum()-m2])(np.exp(t[0]*y+t[1]*y*y)/np.exp(t[0]*y+t[1]*y*y).sum())][0]
    s=least_squares(f,[-3,0]); w=np.exp(s.x[0]*y+s.x[1]*y*y); return w/w.sum()
z=y==0
designs={'plain':np.full(n,1/n),'moment_tilt':tilt(.115,.0736)}
# design B: tilt to Test moments but zero share fixed at various values (E[y],E[y2] fixed => solve zero-share by 2-group weights)
for zs in (.5,.65,.8):
    w=np.where(z,zs/z.mean(),(1-zs)/(1-z.mean())); designs[f'pi{zs}']=w/w.sum()
w0=np.where(z,1.,0.); designs['y0_only(E[p2])']=w0/w0.sum()
out={}
for nm,ww in designs.items():
    r=np.array([np.sqrt((ww*(v-y)**2).sum()) for v in V.values()])
    sp=float(spearmanr(r,pr)[0]); pe=float(pearsonr(r,pr)[0])
    out[nm]=dict(rmse=r.round(4).tolist(),spearman=sp,pearson=pe,ess=float(1/(ww**2).sum()))
    print(nm,r.round(4).tolist(),'sp %.2f pe %.2f ess %.0f'%(sp,pe,1/(ww**2).sum()))
print('order',list(V),'public',pr.round(4).tolist(),'val zero share',z.mean())
json.dump(out|{'public':pr.tolist(),'order':list(V)},open('results/exp1127m_ruler5.json','w'),indent=1)
