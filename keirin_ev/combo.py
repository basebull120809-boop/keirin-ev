"""EV BANK 独自データ：連携実績（ラインのコンビ）と番手の仕事（前残し）

全体の表は大きい（約5MB）ので保存しない。予習（site/yoshu/日付.json）を書き出すときに attach() で
その日の出走選手の分だけ各レースに付ける。site/combo.json には集計期間・基準値・確認結果だけを書く。

確定データ（出走表の並び・着順）から、過去2年分を集計する。ページの「並びとライン」「選手の癖」に出す。

  pairs  "前の選手|後ろの選手" → [回数, ワンツー, 2人とも3着内, 前が1着, 後ろが1着, 2人とも着外]
         同じラインで前後に並んだ2人（先頭-番手、番手-3番手 など）。並びは記者の予想（Kドリームス）。
  bw     番手の選手 → [番手の回数, 前の3着内 実際%, 前の3着内 ふだん%, 差（ポイント・寄せた値）, 自分の3着内%, ワンツー%]
         「ふだん」＝その前の選手が、ラインの先頭を走ったときの3着内率（このレースを除く）。
         差は回数が少ないと0に寄せる（20回分）。プラスなら、この選手が番手のとき前が残りやすい。
  check  前半・後半の期間に分けたときの、差の続きやすさ（相関）。名前で集計（同名は区別できない）。
"""
import json
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .ridertraits import _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "combo.json")
RP = os.path.join(ROOT, "site", "rider_profile.json")
_DOC = None
SHRINK = 20


def _load(since):
    e = _read("entries.csv.gz", ["race_id", "car", "name", "line_id", "line_pos", "line_size"], since)
    f = _read("finish.csv.gz", ["race_id", "car", "rank"], since)
    r = _read("races.csv.gz", ["race_id", "date"], since).drop_duplicates("race_id")
    e = e.merge(f, on=["race_id", "car"]).merge(r, on="race_id")
    e = e[e["rank"].notna() & e.line_pos.notna() & e.name.notna()].copy()
    e = e[~e.name.astype(str).str.contains("[Ѐ-ӿ]")]
    e["in3"] = e["rank"] <= 3
    return e


def _bw(e):
    """番手の仕事：番手の選手ごとに、前（先頭）の3着内が ふだんより どれだけ多いか"""
    hd = e[(e.line_pos == 1) & (e.line_size >= 2)][["race_id", "line_id", "name", "in3", "rank"]]
    hd = hd.rename(columns={"name": "h_name", "in3": "h_in3", "rank": "h_rank"})
    # 先頭の「ふだん」の3着内率（このレースを除く）
    g = hd.groupby("h_name").h_in3
    hd["h_n"] = g.transform("size"); hd["h_sum"] = g.transform("sum")
    hd["h_base"] = np.where(hd.h_n > 1, (hd.h_sum - hd.h_in3) / (hd.h_n - 1).clip(lower=1), np.nan)
    bt = e[(e.line_pos == 2) & (e.line_size >= 2)].merge(hd, on=["race_id", "line_id"])
    bt = bt[bt.h_base.notna() & (bt.h_n >= 6)]
    bt["d"] = bt.h_in3.astype(float) - bt.h_base
    bt["onetwo"] = (bt["rank"] <= 2) & (bt.h_rank <= 2)
    return bt


def build(days=730, write=True, until=None):
    """until を渡すと、その日より前のデータだけで集計（予想モデルの確認用。答えを混ぜない）"""
    since = ((date.fromisoformat(until) if until else date.today()) - timedelta(days=days)).isoformat()
    e = _load(since)
    if until:
        e = e[e.date.astype(str) < until]
    e = e.sort_values(["race_id", "line_id", "line_pos"])
    # 連携実績：同じラインで隣り合う2人
    a = e[e.line_size >= 2][["race_id", "date", "line_id", "line_pos", "name", "rank", "in3"]]
    b = a.drop(columns="date").copy(); b["line_pos"] -= 1
    p = a.merge(b, on=["race_id", "line_id", "line_pos"], suffixes=("_f", "_b"))
    p["onetwo"] = (p.rank_f <= 2) & (p.rank_b <= 2)
    p["both"] = p.in3_f & p.in3_b
    p["f1"] = p.rank_f == 1; p["b1"] = p.rank_b == 1
    p["none"] = ~p.in3_f & ~p.in3_b
    pg = p.groupby(["name_f", "name_b"]).agg(n=("race_id", "size"), ot=("onetwo", "sum"), bo=("both", "sum"),
                                             f1=("f1", "sum"), b1=("b1", "sum"), no=("none", "sum")).reset_index()
    pairs = {f"{r.name_f}|{r.name_b}": [int(r.n), int(r.ot), int(r.bo), int(r.f1), int(r.b1), int(r.no)]
             for r in pg.itertuples()}
    base_pair = dict(onetwo=round(float(p.onetwo.mean()) * 100, 1), both=round(float(p.both.mean()) * 100, 1))

    # 番手の仕事
    bt = _bw(e)
    bw = {}
    for name, g in bt.groupby("name"):
        n = len(g)
        if n < 5:
            continue
        d = g.d.sum() / (n + SHRINK)
        bw[name] = [n, round(float(g.h_in3.mean()) * 100), round(float(g.h_base.mean()) * 100), round(float(d) * 100, 1),
                    round(float(g.in3.mean()) * 100), round(float(g.onetwo.mean()) * 100)]
    # 続きやすさの確認：期間を前半・後半に分けて、同じ選手の差の相関
    mid = sorted(bt.date.unique())[len(bt.date.unique()) // 2]
    h1 = bt[bt.date < mid].groupby("name").d.agg(["sum", "size"]); h2 = bt[bt.date >= mid].groupby("name").d.agg(["sum", "size"])
    j = h1.join(h2, lsuffix="1", rsuffix="2", how="inner")
    j = j[(j.size1 >= 10) & (j.size2 >= 10)]
    corr = float(np.corrcoef(j.sum1 / j.size1, j.sum2 / j.size2)[0, 1]) if len(j) > 30 else None
    # 連携のワンツー率も同じく
    p["half"] = p.date >= mid
    q = p.groupby(["name_f", "name_b", "half"]).onetwo.agg(["mean", "size"]).unstack("half")
    q = q[(q[("size", False)] >= 4) & (q[("size", True)] >= 4)]
    corr_p = float(np.corrcoef(q[("mean", False)], q[("mean", True)])[0, 1]) if len(q) > 30 else None

    doc = dict(updated=str(e.date.max()), period=f"{e.date.min()}〜{e.date.max()}", races=int(e.race_id.nunique()),
               base=dict(pair=base_pair, bw_in3=round(float(bt.h_in3.mean()) * 100, 1)),
               check=dict(bw_corr=None if corr is None else round(corr, 3), bw_riders=int(len(j)),
                          pair_corr=None if corr_p is None else round(corr_p, 3), pair_n=int(len(q))),
               pairs=pairs, bw=bw)
    if write:
        with open(OUT, "w", encoding="utf-8") as fp:
            json.dump({k: v for k, v in doc.items() if k not in ("pairs", "bw")}, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"連携実績 {len(pairs)}組・番手の仕事 {len(bw)}人（{doc['period']}・{doc['races']}レース）"
          f" 続きやすさ：番手の前残し 相関{doc['check']['bw_corr']}（{len(j)}人）・コンビのワンツー 相関{doc['check']['pair_corr']}（{len(q)}組）→ {OUT}")
    return doc


def table():
    global _DOC
    if _DOC is None:
        _DOC = build(write=False)
    return _DOC


def attach(races, log=print):
    """予習の各レースに、連携実績・番手の仕事・選手の中長期評価（rider_profile）を付ける。失敗しても予習は出す"""
    try:
        T = table()
    except Exception as ex:
        log(f"連携実績なし: {ex}"); return None
    try:
        RPD = json.load(open(RP, encoding="utf-8"))
    except Exception:
        RPD = {"riders": {}, "base": {}}
    P, B, RR = T["pairs"], T["bw"], RPD.get("riders", {})
    for r in races:
        nm = {x["car"]: x["name"] for x in r["riders"]}
        cb = []
        for ln in r["lines"]:
            cs = ln["cars"]
            for i in range(len(cs) - 1):
                f, b = cs[i], cs[i + 1]
                cb.append(dict(f=f, b=b, v=P.get(f"{nm.get(f)}|{nm.get(b)}")))
        r["combo"] = cb
        for x in r["riders"]:
            if x["name"] in B:
                x["bwk"] = B[x["name"]]
            rp = RR.get(x["name"])
            if rp:
                x["rp"] = {k: rp[k] for k in ("sm", "bw", "nf", "mm", "jr", "ag", "ls") if k in rp}
                # 巻き返し（内容◎・着順×）は「直前の1走」のときだけ。評価の集計より後に走っていたら外す
                nf = x["rp"].get("nf")
                last = max((h.get("d") or "" for h in x.get("hist") or []), default="")
                if nf and last and last.replace("-", "/") > nf[0]:
                    x["rp"].pop("nf")
                    x["rp"]["mm"] = [m for m in x["rp"].get("mm", []) if "内容は良いのに" not in m]
    return dict(period=T["period"], races=T["races"], base=T["base"], check=T["check"],
                rp_period=RPD.get("period"), rp_base=RPD.get("base"), nf=RPD.get("nf"))


def rolling():
    """予想モデルの学習用：レースごとに「そのレースより前だけ」で数えた番手の仕事・連携実績（答えを混ぜない）
    戻り値 (bwr, prr)
      bwr: race_id, name, bw_n, bw_d, bw_own3, bw_ot   … この選手が番手だった過去のレースの集計
      prr: race_id, name_f, name_b, pn, pot            … 同じ2人が前後に並んだ過去の回数・ワンツー回数"""
    e = _load("2000-01-01")
    e["date"] = e.date.astype(str)
    e = e.sort_values(["date", "race_id"])
    order = {r: i for i, r in enumerate(e.race_id.drop_duplicates())}
    e["ord"] = e.race_id.map(order)
    # 先頭の「ふだん」：その日より前の、先頭で走ったときの3着内率
    hd = e[(e.line_pos == 1) & (e.line_size >= 2)][["race_id", "ord", "line_id", "name", "in3", "rank"]].sort_values("ord")
    hd = hd.rename(columns={"name": "h_name", "in3": "h_in3", "rank": "h_rank"})
    g = hd.groupby("h_name").h_in3
    hd["h_cnt"] = g.cumcount(); hd["h_cum"] = g.cumsum() - hd.h_in3
    hd["h_base"] = np.where(hd.h_cnt >= 5, hd.h_cum / hd.h_cnt.clip(lower=1), np.nan)
    bt = e[(e.line_pos == 2) & (e.line_size >= 2)][["race_id", "ord", "line_id", "name", "in3", "rank"]].merge(
        hd[["race_id", "line_id", "h_in3", "h_rank", "h_base"]], on=["race_id", "line_id"]).sort_values("ord")
    bt["d"] = (bt.h_in3.astype(float) - bt.h_base).fillna(0); bt["dn"] = bt.h_base.notna().astype(int)
    bt["ot"] = ((bt["rank"] <= 2) & (bt.h_rank <= 2)).astype(int); bt["i3"] = bt.in3.astype(int)
    gb = bt.groupby("name")
    for c in ["d", "dn", "ot", "i3"]:
        bt["c_" + c] = gb[c].cumsum() - bt[c]
    bt["c_n"] = gb.cumcount()
    # 各レースの各選手に「そのレースより前」の値を付ける（番手でないレースにも直前までの値を引き継ぐ）
    allr = e[["race_id", "ord", "name"]].copy()
    last = bt[["ord", "name", "c_n", "c_d", "c_dn", "c_ot", "c_i3", "d", "dn", "ot", "i3"]].copy()
    # 番手で走ったレースの「後」の累計（次のレースから使える値）
    last["n_after"] = last.c_n + 1; last["d_after"] = last.c_d + last.d; last["dn_after"] = last.c_dn + last.dn
    last["ot_after"] = last.c_ot + last.ot; last["i3_after"] = last.c_i3 + last.i3
    last = last.sort_values("ord")
    allr = allr.sort_values("ord")
    m = pd.merge_asof(allr, last[["ord", "name", "n_after", "d_after", "dn_after", "ot_after", "i3_after"]],
                      on="ord", by="name", allow_exact_matches=False)
    n = m.n_after.fillna(0)
    m["bw_n"] = n; m["bw_d"] = np.where(n >= 5, m.d_after / (m.dn_after.fillna(0) + SHRINK) * 100, np.nan)
    m["bw_own3"] = np.where(n >= 5, m.i3_after / n.clip(lower=1) * 100, np.nan)
    m["bw_ot"] = np.where(n >= 5, m.ot_after / n.clip(lower=1) * 100, np.nan)
    bwr = m[["race_id", "name", "bw_n", "bw_d", "bw_own3", "bw_ot"]]
    # 連携実績
    a = e[e.line_size >= 2][["race_id", "ord", "line_id", "line_pos", "name", "rank"]]
    b = a.drop(columns="ord").copy(); b["line_pos"] -= 1
    p = a.merge(b, on=["race_id", "line_id", "line_pos"], suffixes=("_f", "_b")).sort_values("ord")
    p["ot"] = ((p.rank_f <= 2) & (p.rank_b <= 2)).astype(int)
    gp = p.groupby(["name_f", "name_b"])
    p["pn"] = gp.cumcount(); p["pot"] = gp.ot.cumsum() - p.ot
    prr = p[["race_id", "name_f", "name_b", "pn", "pot"]]
    return bwr, prr
