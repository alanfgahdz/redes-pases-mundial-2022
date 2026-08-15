
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx
from common import build_graph, network_metrics, team_result

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"/"processed"
RT = ROOT/"results"/"tables"
RN = ROOT/"results"/"networks"
RT.mkdir(parents=True, exist_ok=True); RN.mkdir(parents=True, exist_ok=True)

passes = pd.read_csv(DATA/"pases_completados_mundial_2022.csv").dropna(subset=["player_id","recipient_id"])
matches = pd.read_csv(DATA/"partidos_mundial_2022.csv")
meta = {int(r.match_id):r for r in matches.itertuples()}

spec = []
for (mid,team),g in passes.groupby(["match_id","team"]):
    spec.append((int(mid),team,"FULL",g))
for (mid,team,seg),g in passes.groupby(["match_id","team","segment_15m"]):
    if seg == "OTHER": 
        continue
    spec.append((int(mid),team,str(seg),g))

metric_rows=[]
cent_rows=[]
for mid,team,seg,g in spec:
    G=build_graph(g)
    mr=meta[mid]
    row={"match_id":mid,"team":team,"segment":seg,**network_metrics(G,len(g))}
    row.update({
        "match_date":mr.match_date,"competition_stage":mr.competition_stage,
        "home_team":mr.home_team,"away_team":mr.away_team,
        "home_score":mr.home_score,"away_score":mr.away_score,
        "team_result":team_result(team,mr.home_team,mr.away_team,mr.home_score,mr.away_score)
    })
    metric_rows.append(row)

    if seg=="FULL":
        nx.write_graphml(G, RN/f"{mid}_{team.replace(' ','_')}.graphml")

    if G.number_of_nodes():
        degc=nx.degree_centrality(G)
        indegc=nx.in_degree_centrality(G)
        outdegc=nx.out_degree_centrality(G)
        btw=nx.betweenness_centrality(G, normalized=True, weight=None)
        close=nx.closeness_centrality(G)
        pr=nx.pagerank(G, weight="weight")
        instr=dict(G.in_degree(weight="weight"))
        outstr=dict(G.out_degree(weight="weight"))
        for n in G.nodes:
            cent_rows.append({
                "match_id":mid,"team":team,"segment":seg,"player_id":n,
                "player":G.nodes[n].get("name"),
                "degree_centrality":degc.get(n,0),
                "in_degree_centrality":indegc.get(n,0),
                "out_degree_centrality":outdegc.get(n,0),
                "betweenness":btw.get(n,0),
                "closeness":close.get(n,0),
                "pagerank":pr.get(n,0),
                "in_strength":instr.get(n,0),
                "out_strength":outstr.get(n,0),
                "total_strength":instr.get(n,0)+outstr.get(n,0),
            })

metrics=pd.DataFrame(metric_rows)
central=pd.DataFrame(cent_rows)
metrics.to_csv(RT/"metricas_red.csv",index=False,encoding="utf-8-sig")
central.to_csv(RT/"centralidades_jugadores.csv",index=False,encoding="utf-8-sig")

summary=pd.DataFrame([
    ["full_networks", int((metrics.segment=="FULL").sum())],
    ["temporal_networks", int((metrics.segment!="FULL").sum())],
    ["regulation_temporal_networks", int(metrics.segment.isin(["00-15","15-30","30-45","45-60","60-75","75-90"]).sum())],
    ["centrality_records", len(central)],
], columns=["metric","value"])
summary.to_csv(RT/"02_grafos_resumen.csv",index=False,encoding="utf-8-sig")
print(summary.to_string(index=False))
