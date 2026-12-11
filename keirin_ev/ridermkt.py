"""選手ごとの市場とのずれ（研究テーマ10）→ site/rider_mkt.json

過去2年の確定オッズ（3連単）から、各選手の1着・2着・3着の市場の見込みを出し、実際の着と比べる。
選手ごとに log((実際+10)/(見込み+10)) を1着・2着・3着で持つ（少ない選手は0＝市場どおりに寄せる）。
1年目のずれは2年目にも続き（1着の相関0.21）、研究の予想に入れると2年目の精度が上がった（−3.9751→−3.9741）。
キーは 名前|府県|期（府県の全角空白は除く）。
"""
import glob
import json
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "rider_mkt.json")
A = 10


def key(name, pref, term):
    try:
        term = str(int(float(term)))
    except (TypeError, ValueError):
        term = str(term)
    return f"{str(name).replace(' ', '').replace('　', '')}|{str(pref).replace('　', '').strip()}|{term}"


def build(days=730, log=print):
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    acc = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "data", "daily", "*", "*", "*"))):
        if os.path.basename(d) < since:
            continue
        try:
            O = pd.read_csv(os.path.join(d, "odds_trifecta.csv.gz"), dtype={"race_id": str})
            R = pd.read_csv(os.path.join(d, "results.csv.gz"), dtype={"race_id": str}).drop_duplicates("race_id").set_index("race_id")
            E = pd.read_csv(os.path.join(d, "entries.csv.gz"), dtype={"race_id": str}, usecols=["race_id", "car", "name", "pref", "term"]).drop_duplicates(["race_id", "car"])
        except Exception:
            continue
        if "snapshot" in O:
            O = O[O.snapshot == "final"]
        O = O[O.odds > 0].drop_duplicates(["race_id", "combo"])
        names = {(r, int(c)): key(n, p, t) for r, c, n, p, t in E[["race_id", "car", "name", "pref", "term"]].values}
        for rid, g in O.groupby("race_id"):
            if rid not in R.index or R.loc[rid]["first"] != R.loc[rid]["first"]:
                continue
            x = R.loc[rid]; win = (int(x["first"]), int(x["second"]), int(x["third"]))
            sp = g.combo.str.split("-", expand=True).astype(int).values; q = 1 / g.odds.values; q = q / q.sum()
            for c in np.unique(sp):
                k = names.get((rid, int(c)))
                if not k:
                    continue
                a = acc.setdefault(k, [0.0] * 7)
                for j in range(3):
                    a[j] += q[sp[:, j] == c].sum(); a[3 + j] += int(win[j] == c)
                a[6] += 1
    out = {k: [round(math.log((a[3] + A) / (a[0] + A)), 4), round(math.log((a[4] + A) / (a[1] + A)), 4), round(math.log((a[5] + A) / (a[2] + A)), 4), int(a[6])]
           for k, a in acc.items() if a[6] >= 5}
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), since=since, a=A, riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"選手ごとの市場とのずれ：{len(out)}人（{since}〜）→ {OUT}")
    return doc
