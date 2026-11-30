"""2026-11-20 19:15 ruler C (diagnostic only, no submission, no training change): importance-weight the val_v3c2 windows by a domain classifier on fixed window features (features.make_features), target = (a) real SA background windows (no Test input used; rule-safe) and (b) Test inputs (descriptive diagnostic of the ruler only, not used for any model/calibration/pseudo-label). Score 5 submitted vectors by weighted RMSE and correlate with public RMSE."""
import numpy as np, pandas as pd, json
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from features import make_features
from common import DATA, WORK
o=np.load('results/exp1118m_oof.npz'); y=o['y']
V={'W2':o['REF'],'W2x.5':.5*o['REF'],'HUR':.5*o['HUR'],'MASK':.5*o['MASK'],'const0.1':np.full_like(y,.1)}
pub={'W2':0.694937,'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'const0.1':0.7539}
pr=np.array([1-pub[k] for k in V])
Xv=np.load(WORK/'sim_val_v3c2.npz')['X'].astype(np.float64)
Xb=np.load(WORK/'sa_windows.npz')['X'].astype(np.float64)
Xt=pd.read_csv(DATA/'Test.csv',dtype={'ID':str}).drop(columns='ID').to_numpy(np.float64).reshape(-1,15,25)
cols=["level_total_med","temporal_tot_range","temporal_tot_sd","temporal_tot_peak","temporal_band_coherence","excess_q10","excess_q00","spectral_slope","spectral_frac_low","spectral_frac_high","level_med_b00","level_med_b12","level_med_b24"]
def F(X):
    f=make_features(X); return np.column_stack([np.nan_to_num(np.asarray(f[c],float)) for c in cols])
Fv,Fb,Ft=F(Xv),F(Xb),F(Xt)
rng=np.random.RandomState(0)
def weights(Ftarget):
    n=min(len(Ftarget),6000); T=Ftarget[rng.choice(len(Ftarget),n,replace=False)]
    X=np.vstack([Fv,T]); d=np.r_[np.zeros(len(Fv)),np.ones(len(T))]
    # out-of-fold probs for val to avoid overfit weights
    from sklearn.model_selection import cross_val_predict
    clf=HistGradientBoostingClassifier(max_depth=3,max_iter=80,learning_rate=0.05,random_state=0)
    p=cross_val_predict(clf,X,d,cv=5,method='predict_proba')[:len(Fv),1]
    p=np.clip(p,0.02,0.98); w=(p/(1-p))*(len(Fv)/n); w=np.clip(w,0,np.quantile(w,0.98)); return w/w.mean()
def rm(w): return np.array([np.sqrt((w*(v-y)**2).sum()/w.sum()) for v in V.values()])
def stats(a): 
    r=lambda x: np.argsort(np.argsort(x)); return float(np.corrcoef(a,pr)[0,1]),float(np.corrcoef(r(a),r(pr))[0,1])
res={}
for name,Ftg in (('target_real_bg',Fb),('target_test_diag',Ft)):
    w=weights(Ftg); b=rm(w); res[name]={'pearson':stats(b)[0],'spearman':stats(b)[1],'rmse':b.round(4).tolist(),'ESS':float(w.sum()**2/(w**2).sum()),'w_mean_y':float((w*y).sum()/w.sum()),'w_mean_y2':float((w*y*y).sum()/w.sum())}
    print(name,res[name])
res['public']=pr.tolist(); res['plain']=rm(np.ones_like(y)).round(4).tolist()
json.dump(res,open('results/exp1120b_ruler_dw.json','w'),indent=1)
