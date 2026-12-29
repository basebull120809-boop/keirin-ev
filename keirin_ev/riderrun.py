"""選手の走りの記録 → site/rider_run.json（レースページの「走りの記録」に出す）

過去2年の確定データ（出走表・並び・着順・S/B・決まり手・上がり・勝敗因・確定3連単オッズ）から、選手ごとに次を作る。
キーは選手名（rider_profile と同じ）。

  p   位置ごとの成績 {"単": [...], "先": [...], "番": [...], "3": [...]}
        [走った回数, 3着内の率%, 市場の見積もり%, ずれ（実際−市場を回数で0に寄せたもの, ポイント）, 1着の率%]
        単＝単騎、先＝2人以上のラインの先頭、番＝番手、3＝3番手以降
  hd  先頭のときのクセ：先頭で走ったときの「実際−市場」から、選手全体の「実際−市場」を引いたもの（ポイント, 0に寄せたもの）
  bt  先頭で走ったとき、番手の選手が3着以内に来た「実際−市場」（回数で0に寄せたもの, ポイント）と回数 [ずれ, 回数]
        ＝番手を連れてくる力。2026-12-29 の検証（その日より前のデータだけで作り、2026/03〜12 で確かめた）：
        番手本人のずれだけの予想の改善 0.38 → 先頭のこの値を足すと 8.35（1万分の, ログ損失）。
        下位10%の先頭の番手は3着内が市場より −4.1pt（39.3%／43.4%）、上位10%は +2.5pt（52.9%／50.4%）。
        下位10%の先頭のライン（先頭=番手の2車複・2車単・3連複2頭軸）は回収 58〜73%、上位は 73〜80%。
  nd  先頭で走ったときの「後方のまま何もできず」の率 [率%, 勝敗因のあるレース数]（全体の率へ10回分寄せる）
        勝敗因に 後方・置かれ・動けず・〜のまま・殿・仕掛けれず・仕掛け逸・脚を余し・見せ場なく などがあるもの。
        検証（2025/09〜2026/12、その日より前のデータだけで作った率）：率の高い2割の先頭のラインは、3着内の人数が
        市場より −0.022／−0.028（前半／後半）、低い2割は +0.023／+0.040。番手を連れてくる力・先頭のクセに足しても
        後の期間の説明力が 16.4 → 19.6（1万分の）に上がる。
  tg  直近1年の勝敗因の分類と回数 [[分類, 回数], ...]（多い順・最大6つ）
  lg  直近6走 [[月/日, 会場, 位置, 着, S/B, 決まり手, 上がり順位, 勝敗因], ...]（新しい順）

検証（2026-12-29、2024/11〜2026/12）：その日より前のデータだけで作ったクセを、後の期間（2026/03〜12）で確かめた。
  ・先頭で走ったときの選手のずれは、選手全体のずれとは別に続く（3着内の予想の改善が 0.31→2.71（1万分の, ログ損失）。
    係数は 先頭のずれ +1.49・全体のずれ −0.89 ＝ 先頭のときは「先頭のときの成績」で見るほうが良い）。
  ・単騎・番手・3番手のときのずれは、選手全体のずれ以上には続かない（係数 +0.01・+0.03・−0.26）。表示は参考。
  ・位置ごとの市場のくせ（前半／後半, 3着内）：単騎 −0.7／−0.8pt、先頭 +0.6／+0.7pt、番手 −0.5／−0.7pt、3番手以降 +0.5／+1.0pt。
  ・3番手以降で、直近6走の上がり平均がレースで3位以内の選手は、3着内が市場より +0.8〜+2.3pt（前半・後半とも）。
    単騎で上がり最速の選手は市場どおり（+0.1／−1.3pt）＝単騎の上がりの速さはオッズに入っている。
"""
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .kdreams import VENUE_JA

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
OUT = os.path.join(ROOT, "site", "rider_run.json")
K = 30        # 0に寄せる強さ（回数）
DAYS = 730
TAGS = [      # 勝敗因の分類（上から順に当てはめ、当たったものを全部付ける）
    ("先行", r"先行(?!.*捲られ)|逃|突張|突っ張|先制|正攻法"),
    ("先行して捲られ", r"(先行|突張|叩き|先制).*捲られ|捲られ"),
    ("捲り", r"捲(?!られ|れず|り不発|り進まず|り張られ|り併され)"),
    ("捲り不発", r"捲れず|捲り不発|捲り進まず|捲り張られ|捲り併され|不発"),
    ("差し・追込", r"差|追込|追上|伸び|外回し|中割|強襲"),
    ("内を突く", r"内|イン|掬|すく"),
    ("前に離れ", r"離れ|千切|ちぎ|付け切|付切"),
    ("前を残す", r"前残|番手有利|前ワンツー|前に続|流れ込|目標と一緒|１着マーク"),
    ("目標が不発", r"目標|共倒"),
    ("後方・置かれ", r"後方|置かれ|最後方|動けず|立ち遅|立遅"),
    ("早めに仕掛け", r"鐘|赤板|ＨＳ|ホーム|ロング|カマシ|早"),
    ("詰まり", r"詰"),
    ("競り", r"競"),
    ("落車・失格", r"落|失格|棄"),
]
POS_KEYS = ["単", "先", "番", "3"]


def _one(d):
    try:
        e = pd.read_csv(d + "/entries.csv.gz", dtype={"race_id": str},
                        usecols=["race_id", "car", "name", "line_id", "line_pos", "line_size"])
        r = pd.read_csv(d + "/results.csv.gz", dtype={"race_id": str}, usecols=["race_id", "first", "second", "third"])
        f = pd.read_csv(d + "/finish.csv.gz", dtype={"race_id": str},
                        usecols=["race_id", "car", "rank_txt", "agari", "kimarite", "sb", "reason"])
        rc = pd.read_csv(d + "/races.csv.gz", dtype={"race_id": str}, usecols=["race_id", "date", "venue"])
        o = pd.read_csv(d + "/odds_trifecta.csv.gz", dtype={"race_id": str})
    except Exception:
        return None
    if "snapshot" in o:
        o = o[o.snapshot == "final"]
    o = o[o.odds > 0].copy()
    if o.empty:
        return None
    o["q"] = 1 / o.odds
    o["q"] /= o.groupby("race_id").q.transform("sum")
    c = o.combo.str.split("-", expand=True).astype(int)
    m3 = pd.concat([pd.DataFrame({"race_id": o.race_id, "car": c[i], "q": o.q}) for i in range(3)]) \
        .groupby(["race_id", "car"]).q.sum().rename("m3")
    x = e.merge(rc, on="race_id").merge(r, on="race_id").merge(f, on=["race_id", "car"], how="left")
    x = x.join(m3, on=["race_id", "car"])
    x = x[x.m3.notna()].copy()
    x["ag_rank"] = x.assign(a=x.agari.where(x.agari < 15)).groupby("race_id").a.rank(method="min")
    return x


def _load(since):
    ds = [d for d in sorted(glob.glob(os.path.join(DAILY, "*", "*", "*"))) if os.path.basename(d) >= since]
    with ProcessPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
        parts = [p for p in ex.map(_one, ds, chunksize=8) if p is not None]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def tags_of(reason):
    s = str(reason or "")
    if not s or s == "-" or s == "nan":
        return []
    return [t for t, pat in TAGS if re.search(pat, s)]


def build(days=DAYS, write=True):
    since = str(date.today() - timedelta(days=days))
    x = _load(since)
    if x.empty:
        print("走りの記録：データなし"); return None
    x["date"] = x.date.astype(str)
    x["y1"] = (x.car == x["first"]).astype(int)
    x["y3"] = ((x.car == x["first"]) | (x.car == x.second) | (x.car == x.third)).astype(int)
    x["res"] = x.y3 - x.m3
    x["pk"] = np.where(x.line_size <= 1, "単", np.where(x.line_pos == 1, "先", np.where(x.line_pos == 2, "番", "3")))
    x["name"] = x.name.astype(str)
    active = set(x[x.date >= str(date.today() - timedelta(days=180))].name)   # 半年以内に走った選手だけ載せる
    x = x[x.name.isin(active)]
    year_ago = str(date.today() - timedelta(days=365))
    x = x.sort_values(["date", "race_id"])
    riders = {}
    allg = x.groupby("name").res.agg(["sum", "count"])
    s_all = (allg["sum"] / (allg["count"] + K))
    pos = x.groupby(["name", "pk"]).agg(n=("y3", "size"), y3=("y3", "mean"), m3=("m3", "mean"), rs=("res", "sum"), y1=("y1", "mean"))
    # 番手を連れてくる力：先頭で走ったレースの、番手の「実際−市場」
    hd_ = x[(x.line_size >= 2) & (x.line_pos == 1)][["race_id", "line_pos", "name", "car"]]
    bn_ = x[(x.line_size >= 2) & (x.line_pos == 2)][["race_id", "res", "car"]]
    lid = x[["race_id", "car"]].assign(lid=x.get("line_id"))
    if "line_id" in x:
        hd_ = hd_.merge(lid, on=["race_id", "car"]); bn_ = bn_.merge(lid, on=["race_id", "car"])
        hb = hd_.merge(bn_[["race_id", "lid", "res"]], on=["race_id", "lid"])
        bt = hb.groupby("name").res.agg(["sum", "count"])
    else:
        bt = pd.DataFrame(columns=["sum", "count"])
    NADA = r"後方|置かれ|動けず|のまま|殿|仕掛けれず|仕掛けられず|仕掛られず|仕掛け逸|脚使えず|脚を余|見せ場なく|何も"
    hr = x[(x.line_size >= 2) & (x.line_pos == 1) & x.reason.notna() & (x.reason != "-")]
    nd = hr.assign(v=hr.reason.str.contains(NADA)).groupby("name").v.agg(["sum", "count"])
    nd_base = float(nd["sum"].sum() / max(nd["count"].sum(), 1))
    x["tg"] = x.reason.map(tags_of)
    recent = x[x.date >= year_ago]
    tg = recent[["name", "tg"]].explode("tg").dropna().groupby(["name", "tg"]).size()
    last = x.groupby("name").tail(6)
    for nm, g in pos.groupby(level=0):
        p = {}
        for (_, k), v in g.iterrows():
            p[k] = [int(v.n), round(v.y3 * 100, 1), round(v.m3 * 100, 1), round(v.rs / (v.n + K) * 100, 1), round(v.y1 * 100, 1)]
        d = dict(p=p)
        if "先" in p:
            hd = g.loc[(nm, "先")]
            d["hd"] = round((hd.rs / (hd.n + K) - float(s_all.get(nm, 0))) * 100, 1)
        riders[nm] = d
    for nm, s in tg.groupby(level=0):
        riders.setdefault(nm, {})["tg"] = [[t, int(c)] for (_, t), c in s.sort_values(ascending=False).head(6).items()]
    for nm, g in last.groupby("name"):
        lg = []
        for _, r in g.iloc[::-1].iterrows():
            ag = None if r.ag_rank != r.ag_rank else int(r.ag_rank)
            lg.append([r.date[5:].replace("-", "/"), VENUE_JA.get(r.venue, r.venue), r.pk,
                       None if r.rank_txt != r.rank_txt else str(r.rank_txt), "" if r.sb != r.sb else str(r.sb),
                       "" if r.kimarite != r.kimarite else str(r.kimarite), ag,
                       "" if r.reason != r.reason or r.reason == "-" else str(r.reason)])
        riders.setdefault(nm, {})["lg"] = lg
    # 先頭のクセの目安（上位・下位15%）
    for nm, v in bt.iterrows():
        if nm in riders:
            riders[nm]["bt"] = [round(v["sum"] / (v["count"] + K) * 100, 1), int(v["count"])]
    for nm, v in nd.iterrows():
        if nm in riders:
            riders[nm]["nd"] = [round((v["sum"] + 10 * nd_base) / (v["count"] + 10) * 100, 1), int(v["count"])]
    nds = np.array([v["nd"][0] for v in riders.values() if "nd" in v and v["nd"][1] >= 8])
    nd_cut = round(float(np.quantile(nds, .8)), 1) if len(nds) else 9.0
    bts = np.array([v["bt"][0] for v in riders.values() if "bt" in v and v["bt"][1] >= 10])
    bt_cut = [round(float(np.quantile(bts, .1)), 1), round(float(np.quantile(bts, .9)), 1)] if len(bts) else [-3, 3]
    hds = np.array([v["hd"] for v in riders.values() if "hd" in v and v["p"].get("先", [0])[0] >= 10])
    cut = [round(float(np.quantile(hds, .15)), 1), round(float(np.quantile(hds, .85)), 1)] if len(hds) else [-2, 2]
    base = {k: round(float(x[x.pk == k].res.mean() * 100), 2) for k in POS_KEYS}
    doc = dict(updated=str(x.date.max()), period=f"{x.date.min()}〜{x.date.max()}", races=int(x.race_id.nunique()),
               hd_cut=cut, bt_cut=bt_cut, nd_cut=nd_cut, nd_base=round(nd_base * 100, 1), pos_bias=base, riders=riders)
    if write:
        with open(OUT, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"走りの記録 {len(riders)}人（{doc['period']}・{doc['races']}レース）→ {OUT} {os.path.getsize(OUT) // 1024 if write else 0}KB")
    return doc
