"""2026-11-20 ruler B: predict public MSE of a test vector p from test-side moments (A=E[p^2], m=E[p]) + fixed ybar=.115, s=E[y^2]=.0736 + assumed test corr rho: MSE=A-2(m*ybar+rho*sqrt(vp*vy))+s. Leave-one-family-out rho. 5 submitted vectors. No submission."""
import numpy as np, pandas as pd, json
R='results/'
S={'W2x.5':'submission_M1_gbm_all_v2_W2_s0.5.csv','HUR':'submission_exp1118_hurdle_x0.5.csv','MASK':'submission_exp1118m_mask_x0.5.csv','W2':'submission_M1_gbm_all_v2_W2.csv','M2':'submission_M2_gbm_all_plus_cells_v2.csv'}
pub={'W2x.5':0.809035,'HUR':0.808858,'MASK':0.801327,'W2':0.694937,'M2':0.692846}
P=pd.DataFrame({k:pd.read_csv(R+v).set_index('ID').iloc[:,0] for k,v in S.items()}); P=P.reindex(P['MASK'].index)
ybar,s=.115,.0736; vy=s-ybar**2
cal=json.load(open(R+'exp1120_calib.json'))
fam={'W2x.5':'W2','W2':'W2','HUR':'HUR','MASK':'MASK','M2':'M2'}
def pred(p,rho):
    A=(p**2).mean(); m=p.mean(); vp=A-m*m
    return float(np.sqrt(max(A-2*(m*ybar+rho*np.sqrt(vp*vy))+s,0)))
out=[];act=[]
for k in P:
    others=[cal[j]['rho'] for j in P if fam[j]!=fam[k]]
    r=float(np.mean(others)); pr=pred(P[k],r); out.append(pr); act.append(1-pub[k]); print(k,'pred',round(pr,4),'actual',round(1-pub[k],4),'rho_loo',round(r,3))
print('pearson',np.corrcoef(out,act)[0,1])
rk=lambda x:np.argsort(np.argsort(x))
print('spearman',np.corrcoef(rk(out),rk(act))[0,1])
json.dump({'pearson':float(np.corrcoef(out,act)[0,1]),'pred':out,'actual':act,'pairs':5},open(R+'exp1120_ruler2.json','w'))
# scale-only candidates: p'=c*p, optimal c=B/A
for k in ('HUR','MASK','W2x.5'):
    p=P[k]; A=(p**2).mean(); B=cal[k]['B']; c=B/A
    print(k,'c*',round(c,3),'implied rmse',round(np.sqrt(c*c*A-2*c*B+s),4),'now',round(1-pub[k],4))
