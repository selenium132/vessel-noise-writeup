"""2026-11-27: decompose public MSE of 5 submitted vectors into bias / slope / correlation parts (Test read for inference vectors only; no fit) and compare with val-side."""
import numpy as np, pandas as pd, json
from scipy.stats import spearmanr
R='results/'
S={'W2x.5':'submission_M1_gbm_all_v2_W2_s0.5.csv','HUR':'submission_exp1118_hurdle_x0.5.csv','MASK':'submission_exp1118m_mask_x0.5.csv','W2':'submission_M1_gbm_all_v2_W2.csv','M2':'submission_M2_gbm_all_plus_cells_v2.csv'}
pub={'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'W2':0.694937,'M2':0.692846}
P=pd.DataFrame({k:pd.read_csv(R+v).set_index('ID').iloc[:,0] for k,v in S.items()})
ybar=0.115
A=(P**2).mean(); m=P.mean(); mse={k:(1-pub[k])**2 for k in P}
a1,a2,m1,m2=A['W2'],A['W2x.5'],mse['W2'],mse['W2x.5']
b=(a1-a2-(m1-m2))/2; s=m2-a2+2*b; vy=s-ybar**2
o=np.load(R+'exp1118m_oof.npz'); y=o['y']
out={}
for k in P:
    B=(A[k]+s-mse[k])/2; cov=B-m[k]*ybar; vp=A[k]-m[k]**2
    rho=cov/np.sqrt(vp*vy); bias=m[k]-ybar; slope=cov/vp
    # MSE = bias^2 + (sd_p - rho sd_y)^2 + (1-rho^2) sd_y^2
    sdp,sdy=np.sqrt(vp),np.sqrt(vy)
    out[k]=dict(pub_rmse=1-pub[k],rho_test=rho,bias2=bias**2,scale_term=(sdp-rho*sdy)**2,unexplained=(1-rho**2)*vy,mean_p=m[k],sd_p=sdp,slope=slope)
    print(k,{kk:round(float(v),4) for kk,v in out[k].items()})
print('implied y: mean',ybar,'sd',round(float(sdy),4))
# val side (3 vectors with OOF in file: REF=W2 family, HUR, MASK) at x0.5 scale
mp={'W2x.5':('REF',.5),'HUR':('HUR',.5),'MASK':('MASK',.5)}
vs={}
for k,(nm,l) in mp.items():
    p=l*o[nm]; vs[k]=dict(val_corr=float(np.corrcoef(p,y)[0,1]),val_bias=float(p.mean()-y.mean()),val_rmse=float(np.sqrt(((p-y)**2).mean())),val_mean_y=float(y.mean()),val_sd_y=float(y.std()),val_sd_p=float(p.std()))
    print(k,{kk:round(v,4) for kk,v in vs[k].items()})
ks=['W2x.5','HUR','MASK']
print('corr test vs val ranks: test rho',[round(float(out[k]['rho_test']),3) for k in ks],'val corr',[round(vs[k]['val_corr'],3) for k in ks])
json.dump({'test':{k:{a:float(b) for a,b in v.items()} for k,v in out.items()},'val':vs,'val_y_mean':float(y.mean()),'test_y_mean_implied':ybar,'test_y_sd_implied':float(sdy)},open(R+'exp1127n_decomp.json','w'),indent=1)
