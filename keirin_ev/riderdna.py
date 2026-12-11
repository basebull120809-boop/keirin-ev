"""選手の走りの型（研究C：選手の走りのDNA）→ site/rider_dna.json

直近1年の確定データ（最終バック先頭・スタート・ラインの位置・上がり・決まり手）から選手ごとの特徴を作り、
models/rider_dna.json の7つの型の中心のうち一番近い型を付ける。予想を当てる力は確かめられなかった（型のずれは研究の予想に入っている内容と同じ）ので、
選手を知る材料として表示だけに使う。キーは ridermkt.key（名前|府県|期）。
"""
import json
import os

import numpy as np
import pandas as pd

from .ridermkt import key
from .tenkai import _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "rider_dna.json")


def build(days=365, log=print):
    M = json.load(open(os.path.join(ROOT, "models", "rider_dna.json"), encoding="utf-8"))
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "agari", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    G = G[G.date.astype(str) >= since]
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id")
    X["agari"] = pd.to_numeric(X.agari, errors="coerce"); X["rank"] = pd.to_numeric(X["rank"], errors="coerce")
    X["ag_rel"] = X.agari - X.groupby("race_id").agari.transform("median")
    sb = X.sb.fillna(""); X["B"] = sb.str.contains("B"); X["S"] = sb.str.contains("S")
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    t3 = X["rank"] <= 3; X["in3"] = t3
    for nm, ch in (("逃げ", "逃"), ("まくり", "捲"), ("差し", "差"), ("マーク", "ク")):
        X[nm] = t3 & (X.kimarite == ch)
    X["先頭"] = (X.line_pos == 1) & (X.line_size > 1); X["番手"] = X.line_pos == 2; X["単騎"] = X.line_size <= 1
    g = X.groupby("k")
    f = pd.DataFrame({"n": g.size(), "B率": g.B.mean(), "S率": g.S.mean(), "先頭率": g["先頭"].mean(), "番手率": g["番手"].mean(), "単騎率": g["単騎"].mean(),
                      "上がり差": g.ag_rel.mean(), "上がりのばらつき": g.agari.std(), "3着内率": g.in3.mean(),
                      "逃げ": g["逃げ"].mean(), "まくり": g["まくり"].mean(), "差し": g["差し"].mean(), "マーク": g["マーク"].mean()})
    f = f[f.n >= 15].dropna()
    Z = (f[M["cols"]].values - np.array(M["mean"])) / np.array(M["scale"])
    C = np.array(M["centers"]); lab = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    out = {k: [int(t), int(n)] for k, t, n in zip(f.index, lab, f.n)}
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), since=since, names=M["names"], riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"選手の走りの型：{len(out)}人（{since}〜）→ {OUT}")
    return doc
