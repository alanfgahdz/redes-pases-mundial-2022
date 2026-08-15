
from pathlib import Path
import pandas as pd, numpy as np
from common import SEGMENTS_REG, build_graph

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"processed"
RT=ROOT/"results"/"tables"
passes=pd.read_csv(DATA/"pases_completados_mundial_2022.csv").dropna(subset=["player_id","recipient_id"])
allp=pd.read_csv(DATA/"pases_mundial_2022.csv")

order={s:i for i,s in enumerate(SEGMENTS_REG)}
rng=np.random.default_rng(42)
rows=[]
for (mid,team),g in passes[passes.segment_15m.isin(SEGMENTS_REG)].groupby(["match_id","team"]):
    cats=g.segment_15m.map(order).to_numpy()
    pairs=np.array([f"{int(a)}-{int(b)}" for a,b in zip(g.player_id,g.recipient_id)],dtype=object)
    nodes=np.column_stack([g.player_id.astype(int).to_numpy(),g.recipient_id.astype(int).to_numpy()])
    for ci,s in enumerate(SEGMENTS_REG):
        mask=cats<=ci
        oe=len(np.unique(pairs[mask])); on=len(np.unique(nodes[mask])); od=oe/(on*(on-1)) if on>1 else np.nan
        ne=[]; nd=[]
        for _ in range(100):
            sc=rng.permutation(cats); m=sc<=ci
            e=len(np.unique(pairs[m])); n=len(np.unique(nodes[m]))
            ne.append(e); nd.append(e/(n*(n-1)) if n>1 else np.nan)
        rows.append([mid,team,s,oe,np.mean(ne),od,np.nanmean(nd)])
cmp=pd.DataFrame(rows,columns=["match_id","team","checkpoint_segment","observed_edges","null_edges_mean","observed_density","null_density_mean"])
cmp.to_csv(RT/"modelo_nulo_por_red.csv",index=False,encoding="utf-8-sig")
sm=cmp.groupby("checkpoint_segment",as_index=False).agg(
    observed_edges_mean=("observed_edges","mean"),null_edges_mean=("null_edges_mean","mean"),
    observed_density_mean=("observed_density","mean"),null_density_mean=("null_density_mean","mean"))
sm["checkpoint_segment"]=pd.Categorical(sm.checkpoint_segment,SEGMENTS_REG,ordered=True)
sm.sort_values("checkpoint_segment").to_csv(RT/"modelo_nulo_resumen.csv",index=False,encoding="utf-8-sig")

# possessions
pa=allp[(allp.completed==True)].dropna(subset=["match_id","team","possession","period","minute"]).copy()
poss=pa.groupby(["match_id","team","possession"],as_index=False).agg(
    period=("period","first"),start_minute=("minute","min"),completed_passes=("event_id","count"),
    start_x=("x","first"),end_x=("end_x","last"),mean_pass_length=("pass_length","mean"),
    under_pressure_share=("under_pressure","mean"))
up=pa.groupby(["match_id","team","possession"]).apply(
    lambda g:len(pd.unique(pd.concat([g.player_id,g.recipient_id]).dropna())),include_groups=False
).rename("unique_players").reset_index()
poss=poss.merge(up,on=["match_id","team","possession"],how="left")
from common import segment_period_aware
poss["segment_15m"]=[segment_period_aware(p,m) for p,m in zip(poss.period,poss.start_minute)]
poss["net_x_progression"]=poss.end_x-poss.start_x
reach=(pa.assign(reach=(pa.x.ge(80)|pa.end_x.ge(80))).groupby(["match_id","team","possession"],as_index=False).reach.max())
poss=poss.merge(reach,on=["match_id","team","possession"])
poss.to_csv(RT/"propagacion_posesiones.csv",index=False,encoding="utf-8-sig")
print("dynamic analysis complete")
