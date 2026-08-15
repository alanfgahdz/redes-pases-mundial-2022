
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from common import SEGMENTS_REG

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/"results"/"tables"
metrics=pd.read_csv(RT/"metricas_red.csv")
comm=pd.read_csv(RT/"comunidades_metricas.csv")
tab=metrics[metrics.segment.isin(SEGMENTS_REG)].copy()
lou=comm[(comm.algorithm=="louvain")&(comm.segment.isin(SEGMENTS_REG))][["match_id","team","segment","modularity","n_communities"]]
tab=tab.merge(lou,on=["match_id","team","segment"],how="left")
features=["passes_completed","nodes","edges","density","avg_degree","avg_clustering_undirected","weak_components","strong_components","largest_weak_component","largest_strong_component","avg_shortest_path_largest_scc","modularity","n_communities"]
for c in features: tab[c]=tab[c].replace([np.inf,-np.inf],np.nan).fillna(tab[c].median())
lab={"loss":0,"draw":1,"win":2};tab["label"]=tab.team_result.map(lab)
X=tab[features].to_numpy(float);y=tab.label.to_numpy(int);groups=tab.match_id.to_numpy()
gkf=GroupKFold(5); scorer=make_scorer(f1_score,average="macro")
rows=[]
for fold,(tr,te) in enumerate(gkf.split(X,y,groups),1):
    model=RandomForestClassifier(n_estimators=250,random_state=42,class_weight="balanced",min_samples_leaf=2)
    model.fit(X[tr],y[tr])
    pi=permutation_importance(model,X[te],y[te],scoring=scorer,n_repeats=20,random_state=100+fold)
    for feat,mean,std in zip(features,pi.importances_mean,pi.importances_std):
        rows.append([fold,feat,mean,std])
perm=pd.DataFrame(rows,columns=["fold","feature","importance_mean","importance_std"])
perm.to_csv(RT/"xai_rf_permutation_folds.csv",index=False,encoding="utf-8-sig")
sm=perm.groupby("feature",as_index=False).agg(
    importance_mean=("importance_mean","mean"),
    importance_std_across_folds=("importance_mean","std")
).sort_values("importance_mean",ascending=False)
sm.to_csv(RT/"xai_rf_permutation_summary.csv",index=False,encoding="utf-8-sig")
print(sm.head(10).round(4).to_string(index=False))
