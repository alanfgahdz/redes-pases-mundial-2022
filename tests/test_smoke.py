
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"processed"
RT=ROOT/"results"/"tables"

matches=pd.read_csv(DATA/"partidos_mundial_2022.csv")
passes=pd.read_csv(DATA/"pases_mundial_2022.csv")
comp=pd.read_csv(DATA/"pases_completados_mundial_2022.csv")
metrics=pd.read_csv(RT/"metricas_red.csv")

checks = {
    "matches_64": matches.match_id.nunique()==64,
    "pass_events_68515": len(passes)==68515,
    "completed_passes_56346": len(comp)==56346,
    "full_networks_128": int((metrics.segment=="FULL").sum())==128,
    "temporal_networks_788": int((metrics.segment!="FULL").sum())==788,
    "regulation_temporal_768": int(metrics.segment.isin(["00-15","15-30","30-45","45-60","60-75","75-90"]).sum())==768,
}
for k,v in checks.items():
    print(f"{k}: {'OK' if v else 'FAIL'}")
if not all(checks.values()):
    raise SystemExit(1)
