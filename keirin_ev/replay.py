"""答え合わせのレース再現用：確定データ（着順・決まり手・S/B・短評）→ site/replay/{日付}.json

{race_id: {o: [着順どおりの車番（着外・失格は後ろ）], B: 最終バック先頭の車番, S: スタートで前を取った車番, k: 1着の決まり手, rs: {車番: 短評}}}
"""
import glob
import json
import os

import pandas as pd

from .ridermkt import key
from .kdreams import VENUE_JA as VN

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
OUT = os.path.join(ROOT, "site", "replay")


def build_day(date, log=print):
    y, m, _ = date.split("-")
    out = {}
    for d in sorted(glob.glob(os.path.join(DAILY, y, m, "*"))):
        f, g = os.path.join(d, "finish.csv.gz"), os.path.join(d, "races.csv.gz")
        if not (os.path.exists(f) and os.path.exists(g)) or os.path.getsize(f) < 40:
            continue
        G = pd.read_csv(g, dtype={"race_id": str})
        ids = set(G.race_id[G.date.astype(str) == date])
        if not ids:
            continue
        F = pd.read_csv(f, dtype={"race_id": str})
        F = F[F.race_id.isin(ids)].drop_duplicates(["race_id", "car"])
        ef = os.path.join(d, "entries.csv.gz")
        E = pd.read_csv(ef, dtype={"race_id": str}) if os.path.exists(ef) else pd.DataFrame(columns=["race_id"])
        E = E[E.race_id.isin(ids)].drop_duplicates(["race_id", "car"])
        Gi = G.set_index("race_id")
        for rid, R in F.groupby("race_id"):
            R = R.assign(rk=pd.to_numeric(R["rank"], errors="coerce").fillna(99)).sort_values(["rk", "car"])
            sb = R.sb.fillna("").astype(str)
            b, s = R.car[sb.str.contains("B")], R.car[sb.str.contains("S")]
            w = R[R.rk == 1]
            rs = {str(int(c)): str(t) for c, t in zip(R.car, R.reason) if isinstance(t, str) and t.strip()}
            e = E[E.race_id == rid]
            nm = {str(int(c)): key(a, b, t) for c, a, b, t in zip(e.car, e.name, e.pref, e.term)} if len(e) else {}
            gr = {str(int(c)): float(g) for c, g in zip(e.car, e.get("gear", [])) if pd.notna(g)} if len(e) and "gear" in e else {}
            ln = []
            if len(e) and "line_id" in e:
                for _, g2 in e.dropna(subset=["line_id"]).groupby("line_id"):
                    ln.append([int(c) for c in g2.sort_values("line_pos").car])
            out[rid] = dict(v=VN.get(str(Gi.venue.get(rid, "")), str(Gi.venue.get(rid, ""))), no=int(Gi.race_no.get(rid, 0) or 0), nm=nm, gr=gr, ln=ln, o=[int(c) for c in R.car], B=int(b.iloc[0]) if len(b) else None, S=int(s.iloc[0]) if len(s) else None,
                            k=str(w.kimarite.iloc[0]) if len(w) and isinstance(w.kimarite.iloc[0], str) else None, rs=rs)
    if not out:
        return 0
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{date}.json"), "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"答え合わせ {date}: {len(out)}レース")
    return len(out)


def build(days=7, log=print):
    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize()
    n = 0
    for i in range(days):
        n += build_day((today - pd.Timedelta(days=i)).strftime("%Y-%m-%d"), log)
    return n
