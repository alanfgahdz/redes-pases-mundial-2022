
from pathlib import Path
import pandas as pd, numpy as np, itertools
from scipy import stats
from common import SEGMENTS_REG, holm_adjust

ROOT=Path(__file__).resolve().parents[1]
RT=ROOT/"results"/"tables"
metrics=pd.read_csv(RT/"metricas_red.csv")
comm=pd.read_csv(RT/"comunidades_metricas.csv")
rob=pd.read_csv(RT/"robustez_resumen.csv")

# merge full
full=metrics[metrics.segment=="FULL"].copy()
lou=comm[(comm.segment=="FULL")&(comm.algorithm=="louvain")][["match_id","team","modularity","n_communities"]]
full=full.merge(lou,on=["match_id","team"],how="left")

# reconstruct result from existing metric table
rmets=["passes_completed","density","avg_degree","avg_clustering_undirected","avg_shortest_path_largest_scc","modularity","n_communities"]
kw=[]
post=[]
for met in rmets:
    gs=[full.loc[full.team_result==g,met].dropna().values for g in ["win","draw","loss"]]
    H,p=stats.kruskal(*gs)
    n=sum(map(len,gs)); eps=max(0,(H-3+1)/(n-3))
    kw.append([met,H,p,eps,p<.05])
    if p<.05:
        prs=[]; pv=[]
        for a,b in itertools.combinations(["win","draw","loss"],2):
            xa=full.loc[full.team_result==a,met].dropna().values
            xb=full.loc[full.team_result==b,met].dropna().values
            U,pu=stats.mannwhitneyu(xa,xb,alternative="two-sided")
            gt=sum((x>xb).sum() for x in xa); lt=sum((x<xb).sum() for x in xa)
            delta=(gt-lt)/(len(xa)*len(xb))
            prs.append([met,a,b,U,pu,delta]); pv.append(pu)
        adj=holm_adjust(pv)
        for r,pa in zip(prs,adj): r.extend([pa,pa<.05]); post.append(r)
pd.DataFrame(kw,columns=["metric","H","p_value","epsilon_squared","significant_0_05"]).to_csv(RT/"kruskal_resultado.csv",index=False,encoding="utf-8-sig")
pd.DataFrame(post,columns=["metric","group_a","group_b","U","p_raw","cliffs_delta","p_holm","significant"]).to_csv(RT/"posthoc_resultado.csv",index=False,encoding="utf-8-sig")

# temporal
temp=metrics[metrics.segment.isin(SEGMENTS_REG)].copy()
lt=comm[(comm.algorithm=="louvain")&(comm.segment.isin(SEGMENTS_REG))][["match_id","team","segment","modularity","n_communities"]]
temp=temp.merge(lt,on=["match_id","team","segment"],how="left")
tmets=["passes_completed","density","avg_degree","avg_clustering_undirected","avg_shortest_path_largest_scc","modularity","n_communities"]
fr=[]
for met in tmets:
    pv=temp.pivot_table(index=["match_id","team"],columns="segment",values=met,aggfunc="first").reindex(columns=SEGMENTS_REG).dropna()
    q,p=stats.friedmanchisquare(*[pv[s].values for s in SEGMENTS_REG])
    W=q/(len(pv)*(len(SEGMENTS_REG)-1))
    fr.append([met,len(pv),q,p,W,p<.05])
pd.DataFrame(fr,columns=["metric","n_team_matches","chi_square","p_value","kendalls_W","significant_0_05"]).to_csv(RT/"friedman_segmentos.csv",index=False,encoding="utf-8-sig")

# communities full paired
cf=comm[comm.segment=="FULL"].pivot_table(index=["match_id","team"],columns="algorithm",values="modularity",aggfunc="first")[["louvain","greedy_modularity","label_propagation"]].dropna()
q,p=stats.friedmanchisquare(cf.louvain,cf.greedy_modularity,cf.label_propagation)
pd.DataFrame([["modularity",len(cf),q,p,q/(len(cf)*2),p<.05]],columns=["metric","n_networks","chi_square","p_value","kendalls_W","significant"]).to_csv(RT/"comunidades_friedman.csv",index=False,encoding="utf-8-sig")

# robustness paired
rp=rob.pivot_table(index=["match_id","team"],columns="strategy",values="robustness_auc",aggfunc="first")[["target_betweenness","target_pagerank","target_strength","random_50_mean"]].dropna()
q,p=stats.friedmanchisquare(rp.target_betweenness,rp.target_pagerank,rp.target_strength,rp.random_50_mean)
pd.DataFrame([["robustness_auc",len(rp),q,p,q/(len(rp)*3),p<.05]],columns=["metric","n_networks","chi_square","p_value","kendalls_W","significant"]).to_csv(RT/"robustez_friedman.csv",index=False,encoding="utf-8-sig")
print("statistics complete")
