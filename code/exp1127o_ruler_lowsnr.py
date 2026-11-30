"""2026-11-27 06:15 R1: val_v3c2 OOF reweighted toward the low-y (low-SNR) side seen in Test; spearman vs public for 4-5 submitted vectors. Mac, no Test read, no fit."""
import numpy as np, json
from scipy.stats import spearmanr
o=np.load('results/exp1118m_oof.npz'); y=o['y']; g=np.load('results/exp1121c_valpreds.npz')
V={'W2x1':o['REF'],'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK'],'rankMG03':.5*g['rank_M_G_0.3']}
pub={'W2x1':0.694937,'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'rankMG03':0.807171}
pr=np.array([1-pub[k] for k in V]); n=len(y); lo=y<0.1
D={'plain':np.ones(n)}
for f in (0.0,0.1,0.25):
    D[f'y<0.1 + {f} of y>=0.1']=np.where(lo,1.0,f*lo.sum()/max(1,(~lo).sum())*(1 if f>0 else 0))
for q in (0.5,0.25):  # y>=0.1 windows kept only with prob-weight q relative
    D[f'hi_x{q}']=np.where(lo,1.0,q)
out={}
sc=[k for k in V if k!='W2x1']
for nm,w in D.items():
    w=w/w.sum(); r=np.array([np.sqrt((w*(v-y)**2).sum()) for v in V.values()])
    sp5=float(spearmanr(r,pr)[0]); sp4=float(spearmanr(r[1:],pr[1:])[0])
    ym=float((w*y).sum()); ysd=float(np.sqrt((w*y*y).sum()-ym**2))
    out[nm]=dict(rmse=r.round(4).tolist(),spearman5=sp5,spearman4=sp4,y_mean=ym,y_sd=ysd,ess=float(1/(w**2).sum()))
    print(nm,r.round(4).tolist(),'sp5 %.2f sp4 %.2f ymean %.3f ysd %.3f ess %.0f'%(sp5,sp4,ym,ysd,1/(w**2).sum()))
print('low-y share',lo.mean(),'n',n)
json.dump(out|{'public_rmse':pr.tolist(),'order':list(V),'lo_share':float(lo.mean())},open('results/exp1127o_ruler_lowsnr.json','w'),indent=1)
