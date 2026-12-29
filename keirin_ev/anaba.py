"""穴の狙い目（若い先行の2車単）の記録 → site/anaba.json

条件（走る前に分かることだけ）：
  ・2人以上のラインの先頭が 25歳未満 で、記者の展開予想が「先行」または「押え先」
  ・そのラインが、市場（確定前の3連単オッズから出した1着の見込みの合計）で 一番強いラインではない
  買い目：2車単 先頭→番手（100円）

見つけ方（2026-12-29）：2024/11〜2026/12 の約5万6千レースで、本命以外のラインの「先頭→番手」の2車単を
先頭の年齢・展開予想ごとに調べた。全体は回収80〜82%、先行型の先頭は84〜86%で、25歳未満の先行型だけ
2年で回収106%（7,381点・95%区間 91〜121%、四半期9回のうち6回で100%超）。年齢を上げると下がる（26〜27歳 76〜79%）。
締切1分前→確定のオッズの変化は ×0.99（同じオッズ帯の2車単全体は ×1.10）で、直前に買っても割安さが残る。
たくさんの条件を試して見つけたものなので、偶然の可能性がある。2026-12-30 以降を「記録開始後」として分けて数え、
その成績で本当に続くかを確かめる。
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .kdreams import VENUE_JA

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
OUT = os.path.join(ROOT, "site", "anaba.json")
START = "2026-12-30"          # 記録開始（ここから後の成績で確かめる）
AGE = 25
TACTIC = ("先行", "押え先")


def _one(d):
    try:
        e = pd.read_csv(d + "/entries.csv.gz", dtype={"race_id": str},
                        usecols=["race_id", "car", "name", "age", "tactic", "line_id", "line_pos", "line_size"])
        r = pd.read_csv(d + "/results.csv.gz", dtype={"race_id": str}, usecols=["race_id", "ex_combo", "ex_payout"])
        rc = pd.read_csv(d + "/races.csv.gz", dtype={"race_id": str}, usecols=["race_id", "date", "venue", "race_no"])
        t = pd.read_csv(d + "/odds_trifecta.csv.gz", dtype={"race_id": str})
        ex = pd.read_csv(d + "/odds_exacta.csv.gz", dtype={"race_id": str})
    except Exception:
        return None
    for o in (t, ex):
        if "snapshot" in o:
            o.drop(o.index[o.snapshot != "final"], inplace=True)
    t = t[t.odds > 0].copy()
    if t.empty:
        return None
    t["a"] = t.combo.str.split("-").str[0].astype(int)
    t["w"] = 1 / t.odds
    t["w"] /= t.groupby("race_id").w.transform("sum")
    m1 = t.groupby(["race_id", "a"]).w.sum().rename("m1")
    e = e.join(m1, on=["race_id", "car"]).fillna({"m1": 0})
    ln = e[e.line_size >= 2]
    st = ln.groupby(["race_id", "line_id"]).m1.sum().rename("lp").reset_index()
    st["lrank"] = st.groupby("race_id").lp.rank(ascending=False, method="first")
    h = ln[ln.line_pos == 1].merge(st, on=["race_id", "line_id"])
    h = h[(h.age < AGE) & h.tactic.isin(TACTIC) & (h.lrank >= 2)]
    if h.empty:
        return None
    b = ln[ln.line_pos == 2][["race_id", "line_id", "car", "name"]].rename(columns={"car": "b_car", "name": "b_name"})
    x = h.merge(b, on=["race_id", "line_id"]).merge(rc, on="race_id").merge(r, on="race_id")
    x["combo"] = x.car.astype(int).astype(str) + "-" + x.b_car.astype(int).astype(str)
    x = x.merge(ex[["race_id", "combo", "odds"]].drop_duplicates(["race_id", "combo"]), on=["race_id", "combo"], how="left")
    x["ret"] = np.where(x.ex_combo.astype(str) == x.combo, x.ex_payout / 100, 0.0)
    return x


def _stats(d):
    if not len(d):
        return dict(n=0, hit=0, roi=None)
    v = d.ret.values
    out = dict(n=int(len(v)), hit=int((v > 0).sum()), roi=round(float(v.mean()), 3))
    if len(v) >= 50:
        rng = np.random.default_rng(0)
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
        out["ci"] = [round(float(np.quantile(bs, .025)), 3), round(float(np.quantile(bs, .975)), 3)]
    return out


def build(write=True):
    ds = sorted(glob.glob(os.path.join(DAILY, "*", "*", "*")))
    with ProcessPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
        parts = [p for p in ex.map(_one, ds, chunksize=8) if p is not None]
    x = pd.concat(parts, ignore_index=True).drop_duplicates(["race_id", "combo"]) if parts else pd.DataFrame()
    if x.empty:
        print("穴の狙い目：データなし"); return None
    x["date"] = x.date.astype(str)
    x["q"] = pd.PeriodIndex(x.date, freq="Q").astype(str)
    before, after = x[x.date < START], x[x.date >= START]
    recent = x.sort_values("date").tail(30).iloc[::-1]
    doc = dict(
        updated=str(x.date.max()), rule=f"{AGE}歳未満・先行型（先行・押え先）がラインの先頭・そのラインが本命ではない → 2車単 先頭→番手",
        start=START, found=_stats(before), after=_stats(after),
        quarters=[dict(q=q, **_stats(g)) for q, g in before.groupby("q")],
        recent=[[r.date[5:].replace("-", "/"), VENUE_JA.get(r.venue, r.venue), int(r.race_no), r.combo,
                 None if r.odds != r.odds else float(r.odds), int(r.ret * 100)] for r in recent.itertuples()])
    if write:
        with open(OUT, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    f, a = doc["found"], doc["after"]
    print(f"穴の狙い目：見つけた期間 {f['n']}点 回収{f['roi']}・記録開始後 {a['n']}点 回収{a['roi']} → {OUT}")
    return doc
