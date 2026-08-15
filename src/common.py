
from pathlib import Path
import pandas as pd
import numpy as np
import networkx as nx

SEGMENTS_REG = ["00-15","15-30","30-45","45-60","60-75","75-90"]

def segment_period_aware(period, minute):
    if pd.isna(period) or pd.isna(minute):
        return None
    period, minute = int(period), int(minute)
    if period == 1:
        return "00-15" if minute < 15 else "15-30" if minute < 30 else "30-45"
    if period == 2:
        return "45-60" if minute < 60 else "60-75" if minute < 75 else "75-90"
    if period == 3:
        return "90-105"
    if period == 4:
        return "105-120"
    return "OTHER"

def build_graph(df):
    G = nx.DiGraph()
    for r in df.itertuples():
        u, v = int(r.player_id), int(r.recipient_id)
        if not G.has_node(u):
            G.add_node(u, name=str(r.player))
        if not G.has_node(v):
            G.add_node(v, name=str(r.recipient))
        if G.has_edge(u, v):
            G[u][v]["weight"] += 1
        else:
            G.add_edge(u, v, weight=1)
    return G

def network_metrics(G, pass_count):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    U = G.to_undirected()
    largest_scc = max(nx.strongly_connected_components(G), key=len) if n else set()
    if len(largest_scc) >= 2:
        avg_path = nx.average_shortest_path_length(G.subgraph(largest_scc))
    else:
        avg_path = np.nan
    return {
        "passes_completed": int(pass_count),
        "nodes": n,
        "edges": m,
        "density": nx.density(G) if n > 1 else np.nan,
        "avg_degree": sum(dict(G.degree()).values()) / n if n else np.nan,
        "avg_clustering_undirected": nx.average_clustering(U) if n > 1 else np.nan,
        "weak_components": nx.number_weakly_connected_components(G) if n else 0,
        "strong_components": nx.number_strongly_connected_components(G) if n else 0,
        "largest_weak_component": max((len(c) for c in nx.weakly_connected_components(G)), default=0),
        "largest_strong_component": len(largest_scc),
        "avg_shortest_path_largest_scc": avg_path,
    }

def team_result(team, home_team, away_team, home_score, away_score):
    if team == home_team:
        return "win" if home_score > away_score else "loss" if home_score < away_score else "draw"
    if team == away_team:
        return "win" if away_score > home_score else "loss" if away_score < home_score else "draw"
    return None

def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        adj = (m-rank) * pvals[idx]
        running = max(running, adj)
        adjusted[idx] = min(running, 1.0)
    return adjusted
