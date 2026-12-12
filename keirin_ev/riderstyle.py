"""選手の走りの性格（言葉で表示する用）→ site/rider_style.json

直近1年の確定データ（着順・ライン・短評）から、選手ごとに次の割合を数え、全選手の中で上位2割・下位2割のものだけを文章にする。
  独りよがり … 先頭で走って自分が3着内のとき、番手が4着以下だった割合（低い＝番手を連れてくる）
  突っ張り   … 先頭で走ったレースの短評に「突張・突っ張」がある割合
  インネバ   … 短評に「イン」「内」（「ライン」は除く）がある割合
  離れ       … 番手で走ったレースの短評に「離れ」がある割合
  前を残さない … 番手で1着のとき、前（先頭）が4着以下だった割合
研究（2年分）では、どれも予想を当てる力は小さい（インネバだけ少し：1着は人気より来にくく、2着は来やすい）。選手を知る材料として表示する。
"""
import json
import os

import pandas as pd

from .ridermkt import key
from .tenkai import _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "rider_style.json")


def build(days=365, log=print):
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_id", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "reason"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    G = G[G.date.astype(str) >= since]
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id")
    X["rank"] = pd.to_numeric(X["rank"], errors="coerce")
    X["rs"] = X.reason.fillna("").astype(str).str.normalize("NFKC")
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    X["lk"] = X.race_id + "_" + X.line_id.astype(str)
    hr = X[(X.line_pos == 1) & (X.line_size >= 2)].set_index("lk")["rank"]; br = X[X.line_pos == 2].set_index("lk")["rank"]
    hr = hr[~hr.index.duplicated()]; br = br[~br.index.duplicated()]
    X["h_rank"] = X.lk.map(hr); X["b_rank"] = X.lk.map(br)
    head = (X.line_pos == 1) & (X.line_size >= 2); bante = X.line_pos == 2; com = X.rs != ""
    defs = {
        "solo": (head & (X["rank"] <= 3) & X.b_rank.notna(), X.b_rank >= 4),
        "tsuppari": (head & com, X.rs.str.contains("突張|突っ張")),
        "inneba": (com, X.rs.str.contains(r"(?<!ラ)イン|内")),
        "hanare": (bante & com, X.rs.str.contains("離れ")),
        "nokosazu": (bante & (X["rank"] == 1) & X.h_rank.notna(), X.h_rank >= 4),
    }
    out, base = {}, {}
    for nm, (m, c) in defs.items():
        g = X[m].assign(c=c[m].astype(float)).groupby("k").c.agg(["sum", "count"])
        g = g[g["count"] >= 8]
        r = g["sum"] / g["count"]
        base[nm] = dict(avg=round(float(g["sum"].sum() / g["count"].sum()), 3), hi=round(float(r.quantile(.8)), 3), lo=round(float(r.quantile(.2)), 3))
        for k, (s, n) in g.iterrows():
            out.setdefault(k, {})[nm] = [round(float(s / n), 3), int(n)]
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), since=since, base=base, riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"選手の走りの性格：{len(out)}人（{since}〜）→ {OUT}  基準 {base}")
    return doc
