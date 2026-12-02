"""選手の中長期評価 → site/rider_profile.json（ページの「選手」と各レースの「選手の評価」に出す）

競走得点や人気だけでは見えない「走りの中身」を、選手ごとに数字と短いメモにする。
直近1年の確定データ（出走表・着順・バック/スタート・決まり手・勝敗因）から作る。

  i   [級班, 脚質, 府県, 期]
  n   直近1年の出走数
  jr  自力度（%）：出走表の決まり手回数のうち 逃げ＋捲り の割合
  sm  攻めの姿勢 [2車以上のラインの先頭で走った回数, そのときB（バック）を取った率%, S（スタート）を取った率%,
                  仕掛けが早めだった率%, 仕掛けが遅れた率%]（率は全体の率へ10回分寄せる）
  bw  番手の仕事 [番手の回数, 前の先頭と1・2着の率%, 離れた率%, 自分で仕掛けた率%]
  ag  上がりの速さ：レース内の上がりタイム順位の平均（1が最速）
  ls  直近3走 [[月日, 会場, 着, 位置, S/B, 決まり手, 勝敗因], ...]（新しい順）
  nf  内容◎・着順×：直近の走り（5日以内）が次のどちらかなら [月日, 会場, 着, 種類]
        "B" バック（B）を取ったのに4着以下（先行・捲りで主導権を取って粘れず）
        "上" 上がりタイムがレース内2位以内なのに4着以下（展開不向きでも最後の伸びは良かった）
      過去検証（2024/11〜2026/11、同じ開催の次走。前半・後半どちらでも同じ向き）：
        市場の見積もりより3着内が "B" は+2.8ポイント（1着+2.2）、"上" は+1.2ポイント
        （Bを取って3着内だった選手は+1.4、それ以外の4着以下は±0）。着順だけ見る人が多く、オッズが甘くなる
  mm  振り返りメモ（上の数字から作る短い文。最大4つ）

入れなかったもの（過去データで確かめて、先の成績につながらなかった）：
  直近3か月の「3着内 実際−市場」（調子）→ 次の30日との順位相関 −0.00（2025/03〜2026/10、約3.8万人月）
  バンクの長さごとの得意不得意 → 前半・後半で続かない（ridertraits の検証）
出すのは直近120日に走った選手だけ。名前が文字化けした行（18行）は除く。
"""
import json
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .kdreams import VENUE_JA
from .ridertraits import EARLY, LATE, HANARE, JIRIKI, _read

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "rider_profile.json")
KS = 10
K = 30
ROLE = {0: "単", 1: "先", 2: "番", 3: "3", 4: "4"}
NF = {"B": 2.8, "上": 1.2}   # 内容◎・着順×の次走（同じ開催）：3着内 実際−市場（ポイント）


def _rate(x, n, base):
    return int(round((x + KS * base) / (n + KS) * 100))


def build(days=365):
    since = (date.today() - timedelta(days=days)).isoformat()
    e = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "class", "style", "line_id", "line_pos",
                                 "line_size", "nige", "makuri", "sashi", "mark"], since)
    f = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb", "reason", "agari"], since)
    r = _read("races.csv.gz", ["race_id", "date", "venue"], since).drop_duplicates("race_id")
    e = e.merge(f, on=["race_id", "car"]).merge(r, on="race_id")
    e = e[e["rank"].notna()].copy()
    sb = e.sb.fillna("")
    e["B"] = sb.str.contains("B"); e["S"] = sb.str.contains("S")
    rs = e.reason.fillna("").replace("-", "")
    e["rs"] = rs
    e["late"] = rs.str.contains(LATE); e["early"] = rs.str.contains(EARLY) & ~e.late
    e["hanare"] = rs.str.contains(HANARE); e["jiriki"] = rs.str.contains(JIRIKI)
    e["agr"] = e.groupby("race_id").agari.rank(method="min")
    e["role"] = np.where(e.line_size <= 1, 0, e.line_pos.clip(upper=4)).astype(int)
    e = e.sort_values(["date", "race_id"])
    last_day = e.date.max()
    nf_since = (pd.Timestamp(last_day) - pd.Timedelta(days=5)).strftime("%Y-%m-%d")

    hd = e[(e.line_pos == 1) & (e.line_size >= 2)]
    hdr = hd[hd.rs != ""]
    base = dict(B=hd.B.mean(), S=e.S.mean(), early=hdr.early.mean(), late=hdr.late.mean())
    bt = e[(e.line_pos == 2) & (e.line_size >= 2)].copy()
    key = ["race_id", "line_id"]
    bt = bt.merge(hd[key + ["rank"]].rename(columns={"rank": "h_rank"}), on=key, how="left")
    bt["onetwo"] = (bt["rank"] <= 2) & (bt.h_rank <= 2)
    btr = bt[bt.rs != ""]
    base.update(onetwo=bt.onetwo.mean(), hanare=btr.hanare.mean(), jiriki=btr.jiriki.mean())

    out = {}
    g_hd = dict(tuple(hd.groupby("name")))
    g_hdr = dict(tuple(hdr.groupby("name")))
    g_bt = dict(tuple(bt.groupby("name")))
    g_btr = dict(tuple(btr.groupby("name")))
    active = (pd.Timestamp(last_day) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    e = e[~e.name.astype(str).str.contains("[\u0400-\u04ff]")]
    for name, g in e.groupby("name"):
        lr = g.iloc[-1]
        if lr.date < active:
            continue
        d = dict(i=[str(lr["class"]) if pd.notna(lr["class"]) else "", str(lr["style"]) if pd.notna(lr["style"]) else "",
                    str(lr.pref) if pd.notna(lr.pref) else "", int(lr.term) if pd.notna(lr.term) else None],
                 n=len(g))
        km = [lr.nige, lr.makuri, lr.sashi, lr.mark]
        if all(pd.notna(v) for v in km) and sum(km) > 0:
            d["jr"] = round((km[0] + km[1]) / sum(km) * 100)
        S = _rate(g.S.sum(), len(g), base["S"])
        if name in g_hd:
            h = g_hd[name]; hr = g_hdr.get(name, h.iloc[0:0])
            d["sm"] = [len(h), _rate(h.B.sum(), len(h), base["B"]), S,
                       _rate(hr.early.sum(), len(hr), base["early"]), _rate(hr.late.sum(), len(hr), base["late"])]
        if name in g_bt and len(g_bt[name]) >= 3:
            b = g_bt[name]; br = g_btr.get(name, b.iloc[0:0])
            d["bw"] = [len(b), _rate(b.onetwo.sum(), len(b), base["onetwo"]), _rate(br.hanare.sum(), len(br), base["hanare"]),
                       _rate(br.jiriki.sum(), len(br), base["jiriki"])]
        a = g.agr.dropna()
        if len(a) >= 5:
            d["ag"] = round(float(a.mean()), 1)
        ls = []
        for x in g.tail(3).iloc[::-1].itertuples():
            ls.append([x.date[5:].replace("-", "/"), VENUE_JA.get(x.venue, x.venue), int(x.rank), ROLE[x.role],
                       ("S" if x.S else "") + ("B" if x.B else ""), x.kimarite if isinstance(x.kimarite, str) else "",
                       x.rs[:16]])
        d["ls"] = ls
        if lr.date >= nf_since and lr["rank"] >= 4 and (lr.B or lr.agr <= 2):
            d["nf"] = [lr.date[5:].replace("-", "/"), VENUE_JA.get(lr.venue, lr.venue), int(lr["rank"]), "B" if lr.B else "上"]
        d["mm"] = memo(d, base)
        out[name] = d
    doc = dict(updated=str(last_day), period=f"{e.date.min()}〜{last_day}", races=int(e.race_id.nunique()),
               base={k: round(v * 100, 1) for k, v in base.items()}, nf=NF, riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"選手の中長期評価：{len(out)}人・{doc['races']}レース（{doc['period']}）→ {OUT}")
    return doc


def memo(d, base):
    """数字から「次走へのメモ」を作る（言い切らず、根拠の数字を添える）"""
    m = []
    sm, bw = d.get("sm"), d.get("bw")
    if d.get("nf"):
        x = d["nf"]
        how = "Bを取って" if x[3] == "B" else "上がり上位の伸びで"
        m.append(f"{x[0]} {x[1]}は{how}{x[2]}着。内容は良いのに着が悪く、次は人気が甘くなりやすい")
    if sm and sm[0] >= 8:
        b, s, er, lt = sm[1], sm[2], sm[3], sm[4]
        if b >= base["B"] * 100 + 15 and s >= base["S"] * 100 + 5:
            m.append(f"前受けから突っ張る意欲が高い（先頭でB {b:.0f}%・S {s:.0f}%）")
        elif b >= base["B"] * 100 + 15:
            m.append(f"先頭なら主導権を取りに行く（B {b:.0f}%）")
        if er >= base["early"] * 100 + 10:
            m.append(f"赤板・打鐘から早めに仕掛けることが多い（{er:.0f}%）")
        if lt >= base["late"] * 100 + 8:
            m.append(f"仕掛け遅れ・後方に置かれることがある（{lt:.0f}%）")
    if bw and bw[0] >= 8:
        if bw[1] >= base["onetwo"] * 100 + 8:
            m.append(f"番手で前と一緒にゴールしやすい（ワンツー {bw[1]:.0f}%）")
        if bw[2] >= base["hanare"] * 100 + 6:
            m.append(f"番手で離れることがある（{bw[2]:.0f}%）")
        if bw[3] >= base["jiriki"] * 100 + 6:
            m.append(f"番手からでも自分で仕掛けることがある（{bw[3]:.0f}%）")
    if d.get("ag") is not None and d["ag"] <= 2.6 and d["n"] >= 15:
        m.append(f"上がりが速い（レース内の順位 平均{d['ag']:.1f}位）。後ろからでも外を伸びる脚")
    return m[:4]
