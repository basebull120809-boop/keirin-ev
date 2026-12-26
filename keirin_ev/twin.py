"""そっくり100レース：過去の本物のレースを「並びの形×1着の人気」で引けるように、並びの形ごとの小さな表にする。
サイト（index.html の twinHTML）が、今日のレースに近い100本をこの表から探す。オッズは確定の3連単から1着の見込みに直す。

1行＝日付6桁・場2桁・レース番号2桁・各枠の√見込み（1文字ずつ）・1〜3着の枠（3桁）・3連単の払戻
枠の順：ラインの長い順 → 同じ長さなら1着の見込みの合計が高い順 → ライン内の並び順
"""
import glob
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from .kdreams import VENUE_JA

OUT = Path("site/twin")
VS = sorted(VENUE_JA)


def load(root="data/daily"):
    rows = []
    for d in sorted(glob.glob(f"{root}/*/*/*")):
        try:
            e = pd.read_csv(d + "/entries.csv.gz", usecols=["race_id", "car", "class", "line_id", "line_pos"])
            r = pd.read_csv(d + "/results.csv.gz", usecols=["race_id", "first", "second", "third", "tri_payout"]).dropna()
            o = pd.read_csv(d + "/odds_trifecta.csv.gz", usecols=["race_id", "combo", "odds"])
            g = pd.read_csv(d + "/races.csv.gz", usecols=["race_id", "date", "venue", "race_no"])
        except Exception:
            continue
        o = o[o.odds > 0]
        w = (1 / o.odds).groupby([o.race_id, o.combo.str[0].astype(int)]).sum()
        w = (w / w.groupby(level=0).transform("sum")).to_dict()
        g = {x.race_id: x for x in g.itertuples()}
        r = r.drop_duplicates("race_id", keep=False)          # 同着は除く
        r = {x.race_id: x for x in r.itertuples()}
        for rid, q in e.dropna(subset=["line_id", "line_pos"]).groupby("race_id"):
            x, m = r.get(rid), g.get(rid)
            if x is None or m is None or m.venue not in VS or q["class"].astype(str).str.startswith("L").any():
                continue
            p = {int(c): w.get((rid, int(c))) for c in q.car}
            if len(p) < 5 or any(v is None for v in p.values()):    # 欠車などで人気が出ない選手がいるレースは使わない
                continue
            key, slots = shape([[int(c) for c in l.sort_values("line_pos").car] for _, l in q.groupby("line_id")], p)
            try:
                res = [slots.index(int(c)) for c in (x.first, x.second, x.third)]
            except ValueError:
                continue
            rows.append((key, str(m.date), m.venue, int(m.race_no) % 100, [p[c] for c in slots], res, int(x.tri_payout)))
    return rows


def shape(lines, p):
    L = sorted(lines, key=lambda l: (-len(l), -sum(p[c] for c in l)))
    return "".join(str(len(l)) for l in L), [c for l in L for c in l]


def enc(v):
    return chr(35 + int(round(np.sqrt(v) * 90)))


def build():
    rows, by = load(), {}
    for k, d, v, n, p, res, pay in rows:
        by.setdefault(k, []).append(f"{d[2:4]}{d[5:7]}{d[8:10]}{VS.index(v):02d}{n:02d}{''.join(map(enc, p))}{''.join(map(str, res))}{pay}")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.gz"):
        f.unlink()
    n = 0
    for k, L in by.items():
        if len(L) >= 300:                                    # 近い100本を選べるだけの本数がある形だけ
            (OUT / f"{k}.txt.gz").write_bytes(gzip.compress("\n".join(L).encode(), 9, mtime=0)); n += len(L)
    print("並びの形", len(list(OUT.glob("*.gz"))), "レース", n, "/", len(rows))
