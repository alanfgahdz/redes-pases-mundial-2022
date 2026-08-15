
from pathlib import Path
import json, zipfile
import pandas as pd
from common import segment_period_aware

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"data"/"raw"
OUT = ROOT/"data"/"processed"
OUT.mkdir(parents=True, exist_ok=True)

matches_raw = json.loads((RAW/"106.json").read_text(encoding="utf-8"))
match_rows = []
for m in matches_raw:
    match_rows.append({
        "match_id": m["match_id"],
        "match_date": m.get("match_date"),
        "kick_off": m.get("kick_off"),
        "competition_stage": m.get("competition_stage",{}).get("name"),
        "home_team": m.get("home_team",{}).get("home_team_name"),
        "away_team": m.get("away_team",{}).get("away_team_name"),
        "home_score": m.get("home_score"),
        "away_score": m.get("away_score"),
        "match_status": m.get("match_status"),
    })
matches = pd.DataFrame(match_rows)
matches.to_csv(OUT/"partidos_mundial_2022.csv", index=False, encoding="utf-8-sig")

pass_rows = []
with zipfile.ZipFile(RAW/"Mundial_2022_Events.zip") as zf:
    names = [n for n in zf.namelist() if n.lower().endswith(".json")]
    for name in names:
        match_id = int(Path(name).stem)
        events = json.loads(zf.read(name).decode("utf-8"))
        for idx, e in enumerate(events):
            if e.get("type",{}).get("name") != "Pass":
                continue
            p = e.get("pass",{})
            recipient = p.get("recipient") or {}
            player = e.get("player") or {}
            loc = e.get("location") or [None,None]
            end = p.get("end_location") or [None,None]
            outcome = p.get("outcome")
            completed = (outcome is None) and bool(recipient.get("id"))
            row = {
                "match_id": match_id,
                "event_id": e.get("id"),
                "event_index": idx,
                "period": e.get("period"),
                "minute": e.get("minute"),
                "second": e.get("second"),
                "timestamp": e.get("timestamp"),
                "possession": e.get("possession"),
                "possession_team": (e.get("possession_team") or {}).get("name"),
                "team": (e.get("team") or {}).get("name"),
                "player_id": player.get("id"),
                "player": player.get("name"),
                "recipient_id": recipient.get("id"),
                "recipient": recipient.get("name"),
                "x": loc[0] if len(loc)>0 else None,
                "y": loc[1] if len(loc)>1 else None,
                "end_x": end[0] if len(end)>0 else None,
                "end_y": end[1] if len(end)>1 else None,
                "pass_length": p.get("length"),
                "pass_angle": p.get("angle"),
                "pass_height": (p.get("height") or {}).get("name"),
                "body_part": (p.get("body_part") or {}).get("name"),
                "pass_type": (p.get("type") or {}).get("name"),
                "play_pattern": (e.get("play_pattern") or {}).get("name"),
                "under_pressure": bool(e.get("under_pressure", False)),
                "completed": bool(completed),
                "outcome": (outcome or {}).get("name") if isinstance(outcome,dict) else None,
            }
            row["segment_15m"] = segment_period_aware(row["period"], row["minute"])
            pass_rows.append(row)

passes = pd.DataFrame(pass_rows)
passes.to_csv(OUT/"pases_mundial_2022.csv", index=False, encoding="utf-8-sig")
passes[passes["completed"]].to_csv(OUT/"pases_completados_mundial_2022.csv", index=False, encoding="utf-8-sig")

summary = pd.DataFrame([
    ["matches", matches["match_id"].nunique()],
    ["teams", len(set(matches["home_team"]).union(set(matches["away_team"])))],
    ["pass_events", len(passes)],
    ["completed_passes", int(passes["completed"].sum())],
    ["incomplete_passes", int((~passes["completed"]).sum())],
], columns=["metric","value"])
summary.to_csv(ROOT/"results"/"tables"/"01_ingesta_resumen.csv", index=False, encoding="utf-8-sig")
print(summary.to_string(index=False))
