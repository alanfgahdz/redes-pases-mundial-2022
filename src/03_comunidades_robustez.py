
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from common import build_graph

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"processed"
RT=ROOT/"results"/"tables"
passes=pd.read_csv(DATA/"pases_completados_mundial_2022.csv").dropna(subset=["player_id","recipient_id"])

spec=[]
for (mid,team),g in passes.groupby(["match_id","team"]):
    spec.append((int(mid),team,"FULL",g))
for (mid,team,seg),g in passes.groupby(["match_id","team","segment_15m"]):
    if seg=="OTHER": continue
    spec.append((int(mid),team,str(seg),g))

comm_rows=[]
for mid,team,seg,g in spec:
    G=build_graph(g)
    U=nx.Graph()
    for n,d in G.nodes(data=True): U.add_node(n,**d)
    for u,v,d in G.edges(data=True):
        w=float(d.get("weight",1))
        if U.has_edge(u,v): U[u][v]["weight"] += w
        else: U.add_edge(u,v,weight=w)
    for alg in ["louvain","greedy_modularity","label_propagation"]:
        if U.number_of_nodes()==0:
            cs=[]; mod=np.nan
        elif alg=="louvain":
            cs=list(nx.community.louvain_communities(U,weight="weight",seed=42))
            mod=nx.community.modularity(U,cs,weight="weight") if U.number_of_edges() else 0
        elif alg=="greedy_modularity":
            cs=list(nx.community.greedy_modularity_communities(U,weight="weight"))
            mod=nx.community.modularity(U,cs,weight="weight") if U.number_of_edges() else 0
        else:
            cs=list(nx.community.asyn_lpa_communities(U,weight="weight",seed=42))
            mod=nx.community.modularity(U,cs,weight="weight") if U.number_of_edges() else 0
        comm_rows.append({
            "match_id":mid,"team":team,"segment":seg,"algorithm":alg,
            "modularity":mod,"n_communities":len(cs),
            "largest_community":max((len(c) for c in cs),default=0)
        })

comm=pd.DataFrame(comm_rows)
comm.to_csv(RT/"comunidades_metricas.csv",index=False,encoding="utf-8-sig")

# Robustness on full networks only
rng=np.random.default_rng(42)
rob_rows=[]; curve_rows=[]
for (mid,team),g in passes.groupby(["match_id","team"]):
    G0=build_graph(g)
    n0=G0.number_of_nodes()
    if n0<2: continue
    pr=nx.pagerank(G0,weight="weight")
    btw=nx.betweenness_centrality(G0,weight=None)
    strength=dict(G0.degree(weight="weight"))
    orders={
        "target_pagerank":sorted(G0.nodes,key=lambda x:pr[x],reverse=True),
        "target_betweenness":sorted(G0.nodes,key=lambda x:btw[x],reverse=True),
        "target_strength":sorted(G0.nodes,key=lambda x:strength[x],reverse=True),
    }
    random_curves=[]
    for _ in range(50):
        o=list(G0.nodes); rng.shuffle(o)
        vals=[]
        G=G0.copy()
        vals.append(1.0)
        for node in o:
            G.remove_node(node)
            frac=max((len(c) for c in nx.weakly_connected_components(G)),default=0)/n0
            vals.append(frac)
        random_curves.append(vals)
    rand=np.mean(random_curves,axis=0)
    x=np.arange(n0+1)/n0
    auc=float(np.trapezoid(rand,x))
    rob_rows.append({"match_id":mid,"team":team,"strategy":"random_50_mean","robustness_auc":auc})
    for step,val in enumerate(rand):
        curve_rows.append({"match_id":mid,"team":team,"strategy":"random_50_mean","removed_fraction":x[step],"largest_component_fraction":val})

    for name,o in orders.items():
        G=G0.copy(); vals=[1.0]
        for node in o:
            G.remove_node(node)
            vals.append(max((len(c) for c in nx.weakly_connected_components(G)),default=0)/n0)
        auc=float(np.trapezoid(vals,x))
        rob_rows.append({"match_id":mid,"team":team,"strategy":name,"robustness_auc":auc})
        for step,val in enumerate(vals):
            curve_rows.append({"match_id":mid,"team":team,"strategy":name,"removed_fraction":x[step],"largest_component_fraction":val})

rob=pd.DataFrame(rob_rows)
curves=pd.DataFrame(curve_rows)
rob.to_csv(RT/"robustez_resumen.csv",index=False,encoding="utf-8-sig")
curves.to_csv(RT/"robustez_curvas.csv",index=False,encoding="utf-8-sig")
print("community rows",len(comm),"robustness rows",len(rob))
