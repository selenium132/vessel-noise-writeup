import json,re,collections,lightgbm as lgb
b=lgb.Booster(model_file="work/model_M1_gbm_all_v2_W2_s0.5.txt")
g=b.feature_importance("gain");n=b.feature_name();t=g.sum()
top=sorted(zip(n,g/t),key=lambda x:-x[1])[:8]
grp=collections.defaultdict(float)
for k,v in zip(n,g/t):
    grp[re.sub(r"_b\d+$","",k)]+=v
out=dict(n_features=len(n),n_trees=b.num_trees(),top=[(a,round(float(c),4)) for a,c in top],
 by_family={k:round(v,4) for k,v in sorted(grp.items(),key=lambda x:-x[1])[:10]})
json.dump(out,open("results/imp_1211.json","w"),indent=1);print(json.dumps(out,indent=1))
