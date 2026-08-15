
from pathlib import Path
import pandas as pd, numpy as np, random
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import torch, torch.nn as nn, torch.nn.functional as F
from common import SEGMENTS_REG

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"processed"; RT=ROOT/"results"/"tables"; RM=ROOT/"results"/"models"

metrics=pd.read_csv(RT/"metricas_red.csv")
comm=pd.read_csv(RT/"comunidades_metricas.csv")
passes=pd.read_csv(DATA/"pases_completados_mundial_2022.csv")

tab=metrics[metrics.segment.isin(SEGMENTS_REG)].copy()
lou=comm[(comm.algorithm=="louvain")&(comm.segment.isin(SEGMENTS_REG))][["match_id","team","segment","modularity","n_communities"]]
tab=tab.merge(lou,on=["match_id","team","segment"],how="left")
features=["passes_completed","nodes","edges","density","avg_degree","avg_clustering_undirected","weak_components","strong_components","largest_weak_component","largest_strong_component","avg_shortest_path_largest_scc","modularity","n_communities"]
for c in features: tab[c]=tab[c].replace([np.inf,-np.inf],np.nan).fillna(tab[c].median())
lab={"loss":0,"draw":1,"win":2}; tab["label"]=tab.team_result.map(lab)
X=tab[features].to_numpy(float); y=tab.label.to_numpy(int); groups=tab.match_id.to_numpy()
gkf=GroupKFold(5)
rows=[]
for name,model in {
    "LogisticRegression":Pipeline([("scaler",StandardScaler()),("clf",LogisticRegression(max_iter=2000,class_weight="balanced"))]),
    "RandomForest":RandomForestClassifier(n_estimators=250,random_state=42,class_weight="balanced",min_samples_leaf=2)
}.items():
    for fold,(tr,te) in enumerate(gkf.split(X,y,groups),1):
        model.fit(X[tr],y[tr]); pr=model.predict(X[te])
        rows.append([name,fold,accuracy_score(y[te],pr),balanced_accuracy_score(y[te],pr),f1_score(y[te],pr,average="macro")])

# graph tensors
passes=passes.dropna(subset=["match_id","team","segment_15m","player_id","recipient_id"])
passes=passes[passes.segment_15m.isin(SEGMENTS_REG)].copy()
passes.match_id=passes.match_id.astype(int); passes.player_id=passes.player_id.astype(int); passes.recipient_id=passes.recipient_id.astype(int)
lookup={(int(r.match_id),r.team,str(r.segment)):int(r.label) for r in tab.itertuples()}
samples=[]; maxn=0
for (mid,team,seg),g in passes.groupby(["match_id","team","segment_15m"],sort=False):
    key=(int(mid),team,str(seg))
    if key not in lookup: continue
    ps=sorted(set(g.player_id).union(set(g.recipient_id))); idx={p:i for i,p in enumerate(ps)}
    n=len(ps); maxn=max(maxn,n)
    f=np.zeros((n,7),np.float32)
    for pid,i in idx.items():
        o=g[g.player_id==pid]; inn=g[g.recipient_id==pid]
        f[i]=[len(inn),len(o),len(inn)+len(o),
              0 if o.x.isna().all() else o.x.mean()/120,
              0 if o.y.isna().all() else o.y.mean()/80,
              0 if o.pass_length.isna().all() else o.pass_length.mean()/60,
              0 if len(o)==0 else float(o.under_pressure.mean())]
    for j in [0,1,2]:
        mx=f[:,j].max()
        if mx>0:f[:,j]/=mx
    A=np.zeros((n,n),np.float32)
    for (u,v),w in g.groupby(["player_id","recipient_id"]).size().items(): A[idx[int(u)],idx[int(v)]]+=w
    if A.max()>0:A/=A.max()
    samples.append((f,A,lookup[key],int(mid)))
N=len(samples)
Xg=np.zeros((N,maxn,7),np.float32); Ag=np.zeros((N,maxn,maxn),np.float32); Mg=np.zeros((N,maxn,1),np.float32); yg=np.zeros(N,np.int64); gg=np.zeros(N,np.int64)
for i,(f,A,l,mid) in enumerate(samples):
    n=len(f);Xg[i,:n]=f;Ag[i,:n,:n]=A;Mg[i,:n]=1;yg[i]=l;gg[i]=mid
Xt=torch.tensor(Xg);At=torch.tensor(Ag);Mt=torch.tensor(Mg);Yt=torch.tensor(yg)
torch.manual_seed(42);np.random.seed(42);random.seed(42)

class GCN(nn.Module):
    def __init__(self): super().__init__(); self.l1=nn.Linear(7,24); self.l2=nn.Linear(24,24); self.out=nn.Linear(24,3)
    def forward(self,x,A,m):
        B,N,_=A.shape; I=torch.eye(N).unsqueeze(0);Ah=A+I;d=Ah.sum(-1);inv=(d+1e-8).pow(-.5);An=inv.unsqueeze(2)*Ah*inv.unsqueeze(1)
        h=F.relu(self.l1(torch.bmm(An,x)));h=F.relu(self.l2(torch.bmm(An,h)));h=h*m;g=h.sum(1)/m.sum(1).clamp(min=1);return self.out(g)
class SAGE(nn.Module):
    def __init__(self): super().__init__(); self.l1=nn.Linear(14,24);self.l2=nn.Linear(48,24);self.out=nn.Linear(24,3)
    def neigh(self,h,A):
        As=((A+A.transpose(1,2))>0).float();d=As.sum(-1,keepdim=True).clamp(min=1);return torch.bmm(As,h)/d
    def forward(self,x,A,m):
        h=F.relu(self.l1(torch.cat([x,self.neigh(x,A)],-1)));h=F.relu(self.l2(torch.cat([h,self.neigh(h,A)],-1)));h=h*m;g=h.sum(1)/m.sum(1).clamp(min=1);return self.out(g)
def fit(cls,tr,te):
    model=cls();opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=1e-4)
    cnt=np.bincount(yg[tr],minlength=3);w=cnt.sum()/np.maximum(cnt,1);w=w/w.mean()
    lossfn=nn.CrossEntropyLoss(weight=torch.tensor(w,dtype=torch.float32))
    for _ in range(80):
        model.train();opt.zero_grad();z=model(Xt[tr],At[tr],Mt[tr]);loss=lossfn(z,Yt[tr]);loss.backward();opt.step()
    model.eval()
    with torch.no_grad(): pr=model(Xt[te],At[te],Mt[te]).argmax(1).numpy()
    return model,pr

dummy=np.zeros((N,1))
for name,cls in [("GCN",GCN),("GraphSAGE",SAGE)]:
    for fold,(tr,te) in enumerate(gkf.split(dummy,yg,gg),1):
        model,pr=fit(cls,tr,te)
        rows.append([name,fold,accuracy_score(yg[te],pr),balanced_accuracy_score(yg[te],pr),f1_score(yg[te],pr,average="macro")])
        torch.save(model.state_dict(),RM/f"{name}_fold{fold}.pt")

cv=pd.DataFrame(rows,columns=["model","fold","accuracy","balanced_accuracy","macro_f1"])
cv.to_csv(RT/"modelos_cv.csv",index=False,encoding="utf-8-sig")
sm=cv.groupby("model",as_index=False).agg(
    accuracy_mean=("accuracy","mean"),accuracy_std=("accuracy","std"),
    balanced_accuracy_mean=("balanced_accuracy","mean"),balanced_accuracy_std=("balanced_accuracy","std"),
    macro_f1_mean=("macro_f1","mean"),macro_f1_std=("macro_f1","std"))
sm.to_csv(RT/"comparacion_modelos.csv",index=False,encoding="utf-8-sig")
print(sm.sort_values("macro_f1_mean",ascending=False).round(4).to_string(index=False))
