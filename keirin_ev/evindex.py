"""EV BANK 独自の指標（選手）→ site/ev_index.json

  oshi   押し切り力   … 最終バックを先頭で通った（B）レースのうち、3着以内に残った割合
  maku   捲り届き力   … 自分が先頭（単騎含む）で、自分もラインもBを取れなかったレースのうち、捲りで3着以内に届いた割合
  shigoto 番手の仕事度 … 番手で自分が3着以内に来たとき、前（ラインの先頭）も3着以内に残した割合
  sashi  差し強度     … 番手で、前（ラインの先頭）が3着以内に残ったレースのうち、前を抜いて先着した割合
                        （前が粘る展開でも差し切れるか。前の強さはページ側で前の押し切り力と合わせて見る）

直近1年で数え、5段階（S＝上位1割・A＝次の2割・B＝中ほど4割・C＝次の2割・D＝下位1割）にする。
check()：1年目で指標を数え、2年目で同じ場面になったとき、Sの選手とDの選手で実際の割合が違うかを確かめる。
"""
import json
import os

import numpy as np
import pandas as pd

from .ridermkt import key
from .tenkai import _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "ev_index.json")
MIN = {"oshi": 5, "maku": 6, "shigoto": 5, "sashi": 5}
NAMES = {"oshi": "押し切り力", "maku": "捲り届き力", "shigoto": "番手の仕事度", "sashi": "差し強度"}


def load():
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_id", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id")
    X["date"] = X.date.astype(str)
    X["rank"] = pd.to_numeric(X["rank"], errors="coerce")
    X["B"] = X.sb.fillna("").astype(str).str.contains("B")
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    X["lk"] = X.race_id + "_" + X.line_id.astype(str)
    multi = X.line_size >= 2
    H = X[(X.line_pos == 1) & multi].drop_duplicates("lk").set_index("lk")
    X["h_rank"] = X.lk.map(H["rank"]); X["h_B"] = X.lk.map(H["B"]).fillna(False).astype(bool)
    X["lineB"] = X.groupby("lk").B.transform("any") & multi
    return X


def scenes(X):
    """指標ごとの（場面, 成功）"""
    head = (X.line_pos == 1) | (X.line_size <= 1)
    return {
        "oshi": (X.B & X["rank"].notna(), X["rank"] <= 3),
        "maku": (head & ~X.B & ~X.lineB & X["rank"].notna(), (X.kimarite == "捲") & (X["rank"] <= 3)),
        "shigoto": ((X.line_pos == 2) & (X.line_size >= 2) & (X["rank"] <= 3) & X.h_rank.notna(), X.h_rank <= 3),
        "sashi": ((X.line_pos == 2) & (X.line_size >= 2) & X["rank"].notna() & (X.h_rank <= 3), X["rank"] < X.h_rank),
    }


def rates(X, nm):
    m, c = scenes(X)[nm]
    g = X[m].assign(c=c[m].astype(float)).groupby("k").c.agg(["sum", "count"])
    g = g[g["count"] >= MIN[nm]]
    return g


def grade(r):
    q = r.rank(pct=True)
    return pd.cut(q, [0, .1, .3, .7, .9, 1.0001], labels=["D", "C", "B", "A", "S"]).astype(str)


def check(log=print):
    X = load()
    ds = sorted(X.date.unique()); cut = ds[len(ds) // 2]
    A, B = X[X.date < cut], X[X.date >= cut]
    out = {}
    for nm in NAMES:
        g = rates(A, nm); gr = grade(g["sum"] / g["count"])
        m, c = scenes(B)[nm]
        b = B[m].assign(c=c[m].astype(float), g=B.k.map(gr))
        t = b.groupby("g").c.agg(["mean", "count"]).reindex(["S", "A", "B", "C", "D"])
        out[nm] = {k: [round(float(v["mean"]), 3), int(v["count"])] for k, v in t.iterrows() if v["count"] > 0}
        log(f"{NAMES[nm]}（1年目で決めた段階 → 2年目の同じ場面の割合）: " + "  ".join(f"{k} {v[0]*100:.0f}%（{v[1]}回）" for k, v in out[nm].items()))
    return out


def build(days=365, log=print, chk=None):
    X = load()
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    X = X[X.date >= since]
    riders, base = {}, {}
    for nm in NAMES:
        g = rates(X, nm); r = g["sum"] / g["count"]; gr = grade(r)
        base[nm] = dict(avg=round(float(g["sum"].sum() / g["count"].sum()), 3), name=NAMES[nm])
        for k in g.index:
            riders.setdefault(k, {})[nm] = [gr[k], int(g.loc[k, "sum"]), int(g.loc[k, "count"])]
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), since=since, base=base, riders=riders)
    if chk:
        doc["check"] = chk
    elif os.path.exists(OUT):
        try:
            doc["check"] = json.load(open(OUT, encoding="utf-8")).get("check")
        except Exception:
            pass
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"EV BANK 独自の指標：{len(riders)}人（{since}〜）→ {OUT}")
    return doc
