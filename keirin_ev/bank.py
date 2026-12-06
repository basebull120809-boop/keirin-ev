"""EV BANK 独自データ：バンク（競輪場）ごとの傾向 → site/bank.json

過去2年の確定データ（着順・決まり手・S/B・並び・風）を場ごとに集計し、同じ周長（333/400/500）の平均と比べる。
バンクの攻略本・記事にある「この場は逃げ有利」「差しが5割」などを、実際の数字で確かめる用。

  v[場] = dict(races, bank, nige, makuri, sashi,   … 1着の決まり手の割合
               s1, s3, b1, b3,                     … S（スタート）・B（最終バック先頭）を取った選手の1着率・3着内率
               l12, bn,                            … 1・2着が同じライン／番手1着・先頭2着（番手差し・先行残り）の割合
               head, bante, single,                … 1着の位置（先頭・番手・単騎）
               wind_n, nige_w, nige_c)             … 風3m以上のレース数・そのときの逃げ／3m未満の逃げ
  avg[周長] = 同じ周長の場の平均（レース数で重み）
"""
import json
import os

import numpy as np
import pandas as pd

from .kdreams import VENUE_JA
from .tenkai import _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "bank.json")


def _stats(W, X):
    k = W.kimarite
    d = dict(races=int(W.race_id.nunique()), nige=(k == "逃").mean(), makuri=(k == "捲").mean(), sashi=(k == "差").mean(),
             l12=W.l12.mean(), bn=W.bn.mean(), head=(W.role == "先頭").mean(), bante=(W.role == "番手").mean(), single=(W.role == "単騎").mean(),
             s1=X[X.S].w.mean(), s3=X[X.S].in3.mean(), b1=X[X.B].w.mean(), b3=X[X.B].in3.mean())
    sw = W[W.wind >= 3]; cw = W[W.wind < 3]
    d.update(wind_n=int(len(sw)), nige_w=(sw.kimarite == "逃").mean() if len(sw) else None, nige_c=(cw.kimarite == "逃").mean() if len(cw) else None)
    return {a: (round(float(b), 3) if isinstance(b, (float, np.floating)) and b == b else b) for a, b in d.items()}


def build(days=730):
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    E = _read("entries.csv.gz", ["race_id", "car", "line_id", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date", "venue", "bank_len", "wind"]).drop_duplicates("race_id")
    G = G[G.date.astype(str) >= since]
    X = F.merge(E, on=["race_id", "car"], how="left").merge(G, on="race_id")
    sb = X.sb.fillna("")
    X["S"] = sb.str.contains("S"); X["B"] = sb.str.contains("B")
    X["in3"] = X["rank"] <= 3; X["w"] = X["rank"] == 1
    X["role"] = np.where(X.line_size <= 1, "単騎", np.where(X.line_pos == 1, "先頭", np.where(X.line_pos == 2, "番手", "3番手以降")))
    W = X[X.w].drop_duplicates("race_id")
    S2 = X[X["rank"] == 2].drop_duplicates("race_id")[["race_id", "line_id", "line_pos"]].rename(columns={"line_id": "l2", "line_pos": "p2"})
    W = W.merge(S2, on="race_id", how="left")
    W["l12"] = (W.line_id == W.l2) & (W.line_size > 1)
    W["bn"] = (W.role == "番手") & W.l12 & (W.p2 == 1)
    v, avg = {}, {}
    for ven, g in W.groupby("venue"):
        st = _stats(g, X[X.venue == ven]); st["bank"] = int(g.bank_len.mode().iloc[0])
        v[VENUE_JA.get(ven, ven)] = st
    for bk, g in W.groupby(W.bank_len.astype(int)):
        avg[str(bk)] = _stats(g, X[X.bank_len == bk])
    doc = dict(updated=str(G.date.max()), period=f"{G.date.min()}〜{G.date.max()}", races=int(W.race_id.nunique()),
               all=_stats(W, X), avg=avg, v=v)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"バンクの傾向：{len(v)}場・{doc['races']}レース（{doc['period']}）→ {OUT}")
    return doc


def venue_rates(until=None):
    """予想モデル用：場（slug）ごとの傾向（逃げ・まくり・差しの割合、S/Bを取った選手の3着内率、位置ごとの1着率）。
    until より前のデータだけで計算。レース数が少ない場は全体の値へ寄せる（200レース分）"""
    E = _read("entries.csv.gz", ["race_id", "car", "line_id", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date", "venue"]).drop_duplicates("race_id")
    G["date"] = G.date.astype(str)
    if until:
        G = G[G.date < until]
    X = F.merge(E, on=["race_id", "car"], how="left").merge(G, on="race_id")
    sb = X.sb.fillna("")
    X["S"] = sb.str.contains("S"); X["B"] = sb.str.contains("B"); X["in3"] = X["rank"] <= 3; X["w"] = X["rank"] == 1
    X["role"] = np.where(X.line_size <= 1, 0, X.line_pos.clip(upper=3))
    W = X[X.w].drop_duplicates("race_id")
    def rates(w, x):
        return dict(nige=(w.kimarite == "逃").mean(), makuri=(w.kimarite == "捲").mean(), sashi=(w.kimarite == "差").mean(),
                    s3=x[x.S].in3.mean(), b3=x[x.B].in3.mean(), **{f"r{i}": (w.role == i).mean() for i in range(4)})
    allw, k, out = rates(W, X), 200, {}
    for ven, g in W.groupby("venue"):
        n, raw = len(g), rates(g, X[X.venue == ven])
        out[ven] = {a: round(float((raw[a] * n + allw[a] * k) / (n + k)), 4) for a in raw}
    return out
