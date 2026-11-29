"""選手ごとのクセの記録 → site/rider_traits.json（予想ページの「選手の記録」に出す）

直近1年の確定データから、選手ごとに次を数える（市場＝確定3連単オッズから出した各車の3着内確率）。
  b  番手のとき   [回数, 先頭残し, 自分の3着内, 別ラインのまくり1着, 競り負け・捌かれ, 牽制・援護などの仕事]
                  先頭残し・自分は「実際 − 市場」、まくりは同じ条件（先頭の脚質・ライン人数・頭数）の平均との差。
                  どれも回数が少ない選手ほど0に寄せる（K回分の0を足す）。単位はポイント（%の差）。
                  競り負け・仕事は勝敗因の文に出た回数。
  t3 3番手のとき  [回数, 3着内 実際 − 市場]
  ng 脚質「逃」で先頭のとき [回数, 3着内 実際 − 市場]
  lc 地元のとき   [回数, 3着内 実際 − 市場]
  sk 2車以上のラインの先頭のとき、勝敗因から見た仕掛けの早さ
                  [勝敗因のある回数, 遅れの回数, 早めの回数, 遅れの率, 早めの率]（率は全体の率へ10回分寄せた%）
                  遅れ＝仕掛けられず・仕掛け逸し・立ち遅れ・後方置かれ・動けず・中団のまま など
                  早め＝赤板・打鐘・鐘・ＨＳ／ホーム・ロング・早め・カマシ
                  前半・後半で確かめると、早めは続くクセ（順位相関 +0.39）、遅れは弱く続く（+0.15）。
  bk 番手のとき（勝敗因のあるレース）[回数, 離れた回数, 自分で仕掛けた回数, 離れの率, 自分で仕掛けの率]
                  離れ＝離れ・千切れ・付け切れず、自分で仕掛け＝番手捲り・番手発進・自ら など。どちらも弱く続く（+0.11・+0.10）。
  tk 3番手のとき（勝敗因のあるレース）[回数, 離れた回数, 離れの率]（弱く続く +0.11）
  bn バンクの長さごとの得意不得意 {"333": [回数, 差], "400": [...], "500": [...]}
                  差＝そのバンクでの3着内（実際 − 市場）− ほかのバンクでの3着内（実際 − 市場）。どちらも回数が少ないほど0に寄せる。
                  前半・後半で確かめると続かない（333 +0.05・500 +0.01）。参考の記録。
  hd 2車以上のラインの先頭のとき（直近1年の実際の成績）[回数, 1着, 3着内, 逃げ1着, バック（B）を取った回数, 後ろの番手が3着内]
  bt 番手のとき（直近1年の実際の成績）[回数, 1着, 3着内, 差し・マークで1着, 前の先頭と2人で1・2着, 前の先頭が3着内]
  km 直近の出走表の数字 [逃, 捲, 差, マ, S, B]（いちばん新しい出走のもの）
  hd_base・bt_base（文書の直下）位置ごとの全選手の率（%）
  venue_bank（文書の直下）会場名 → バンクの区分（333・400・500。335は333に入れる）

注意：2024/10〜2026/11 のデータを前半・後半に分けて確かめたところ、b・t3・ng・lc のクセは後半まで続く力が弱かった
（順位相関 +0.01〜+0.06）。予想には使わず、参考の記録として出す。
"""
import glob
import json
import os
from datetime import date, timedelta

import pandas as pd

from .kdreams import VENUE_JA
from .perspectives import VENUE_PREF

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
OUT = os.path.join(ROOT, "site", "rider_traits.json")
K = 30          # 0に寄せる強さ（回数）
KS = 10         # 仕掛けの率を全体の率へ寄せる強さ（回数）
LATE = "仕掛られず|仕掛けられず|仕掛け逸|仕掛けれず|仕掛機なく|仕掛け遅|遅仕掛|立ち遅れ|立遅れ|捲りは遅|後方置かれ|殿尻置かれ|動けず|中団のまま|後方のまま|脚使えず|脚を余"
EARLY = "赤板|打鐘|鐘|ＨＳ|ホーム|ロング|早め|早逃|カマシ"
HANARE = "離れ|千切|ちぎ|付け切れ|付切れ"
JIRIKI = "番手捲|番手発進|番手から捲|自ら|番手カマシ|番手出|自力"
DAYS = 365


def _read(pattern, cols, since):
    out = []
    for f in sorted(glob.glob(os.path.join(DAILY, "*", "*", "*", pattern))):
        day = os.path.basename(os.path.dirname(f))
        if day < since or os.path.getsize(f) < 40:
            continue
        try:
            out.append(pd.read_csv(f, usecols=cols, dtype={"race_id": str}))
        except Exception:
            continue
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def _market_top3(since):
    o = _read("odds_trifecta.csv.gz", ["race_id", "combo", "odds"], since)
    o = o[o.odds > 0].copy()
    o["q"] = 1 / o.odds
    o["q"] /= o.groupby("race_id").q.transform("sum")
    c = o.combo.str.split("-", expand=True).astype(int)
    pair = pd.concat([pd.DataFrame({"race_id": o.race_id, "car": c[i], "q": o.q}) for i in range(3)])
    return pair.groupby(["race_id", "car"]).q.sum().rename("m3").reset_index()


def _shr(s, n):
    return round(float(s) / (n + K) * 100, 1)


def build(days=DAYS):
    since = (date.today() - timedelta(days=days)).isoformat()
    e = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "style", "line_id", "line_pos", "line_size",
                                 "nige", "makuri", "sashi", "mark", "s_cnt", "back_cnt"], since)
    f = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb", "reason"], since)
    r = _read("races.csv.gz", ["race_id", "date", "venue", "n_riders", "bank_len"], since).drop_duplicates("race_id")
    e = e.merge(f, on=["race_id", "car"]).merge(_market_top3(since), on=["race_id", "car"]).merge(r, on="race_id")
    e["top3"] = (e["rank"] <= 3).astype(float)
    e["d3"] = e.top3 - e.m3
    e["local"] = e.pref.astype(str) == e.venue.map(VENUE_PREF)

    key = ["race_id", "line_id"]
    hd = e[e.line_pos == 1][key + ["top3", "m3", "style"]].rename(columns={"top3": "h_top3", "m3": "h_m3", "style": "h_style"})
    win = e[e["rank"] == 1][["race_id", "line_id", "kimarite"]].rename(columns={"line_id": "w_line", "kimarite": "w_kim"})
    b = e[(e.line_pos == 2) & (e.line_size >= 2)].merge(hd, on=key).merge(win, on="race_id")
    b["dh"] = b.h_top3 - b.h_m3
    b["om"] = ((b.w_kim == "捲") & (b.w_line != b.line_id)).astype(float)
    b["om"] -= b.groupby(["h_style", "line_size", "n_riders"]).om.transform("mean")
    rs = b.reason.fillna("")
    b["lose"] = rs.str.contains("競負|捌かれ")
    b["work"] = rs.str.contains("牽制し|牽制堪|仕事|援護|捲止|止め|ブロック|張って")

    out = {}

    def slot(name):
        return out.setdefault(name, {})

    for name, g in b.groupby("name"):
        n = len(g)
        slot(name)["b"] = [n, _shr(g.dh.sum(), n), _shr(g.d3.sum(), n), _shr(g.om.sum(), n), int(g.lose.sum()), int(g.work.sum())]
    for tag, sub in (("t3", e[e.line_pos == 3]), ("ng", e[(e.line_pos == 1) & (e["style"] == "逃")]), ("lc", e[e.local])):
        for name, g in sub.groupby("name"):
            slot(name)[tag] = [len(g), _shr(g.d3.sum(), len(g))]
    h = e[(e.line_pos == 1) & (e.line_size >= 2)].copy()
    hr = h.reason.fillna("")
    h = h[(hr != "") & (hr != "-")].copy()
    h["late"] = h.reason.str.contains(LATE)
    h["early"] = h.reason.str.contains(EARLY) & ~h.late
    bl, be = h.late.mean(), h.early.mean()
    for name, g in h.groupby("name"):
        n, lt, er = len(g), int(g.late.sum()), int(g.early.sum())
        slot(name)["sk"] = [n, lt, er, round((lt + KS * bl) / (n + KS) * 100, 1), round((er + KS * be) / (n + KS) * 100, 1)]
    # 先頭・番手の実際の成績（市場との比較ではなく、そのままの回数）
    key = ["race_id", "line_id"]
    e["win"] = (e["rank"] == 1); e["t2"] = (e["rank"] <= 2)
    hd = e[(e.line_pos == 1) & (e.line_size >= 2)].copy()
    bt = e[(e.line_pos == 2) & (e.line_size >= 2)].copy()
    hd = hd.merge(bt[key + ["top3"]].rename(columns={"top3": "f_top3"}), on=key, how="left")
    bt = bt.merge(hd[key + ["top3", "t2"]].rename(columns={"top3": "h_top3", "t2": "h_t2"}), on=key, how="left")
    hd["nige_w"] = hd.win & (hd.kimarite == "逃")
    hd["B"] = hd.sb.fillna("").str.contains("B")
    bt["sashi_w"] = bt.win & bt.kimarite.isin(["差", "マ"])
    bt["onetwo"] = bt.t2 & bt.h_t2.fillna(False).astype(bool)
    for name, g in hd.groupby("name"):
        slot(name)["hd"] = [len(g), int(g.win.sum()), int(g.top3.sum()), int(g.nige_w.sum()), int(g.B.sum()), int(g.f_top3.fillna(0).sum())]
    for name, g in bt.groupby("name"):
        slot(name)["bt"] = [len(g), int(g.win.sum()), int(g.top3.sum()), int(g.sashi_w.sum()), int(g.onetwo.sum()), int(g.h_top3.fillna(0).sum())]
    hd_base = [round(x * 100, 1) for x in (hd.win.mean(), hd.top3.mean(), hd.nige_w.mean(), hd.B.mean(), hd.f_top3.fillna(0).mean())]
    bt_base = [round(x * 100, 1) for x in (bt.win.mean(), bt.top3.mean(), bt.sashi_w.mean(), bt.onetwo.mean(), bt.h_top3.fillna(0).mean())]
    lastrow = e.sort_values("race_id").groupby("name").tail(1)
    for x in lastrow.itertuples():
        vals = [getattr(x, c) for c in ("nige", "makuri", "sashi", "mark", "s_cnt", "back_cnt")]
        if all(pd.notna(v) for v in vals):
            slot(x.name)["km"] = [int(v) for v in vals]
    e["bank"] = e.bank_len.map(lambda x: "333" if x < 380 else "400" if x < 450 else "500")
    for name, g in e.groupby("name"):
        tot_n, tot_s = len(g), g.d3.sum()
        bn = {}
        for bk, x in g.groupby("bank"):
            n, sm = len(x), x.d3.sum()
            rest_n, rest_s = tot_n - n, tot_s - sm
            bn[bk] = [n, round((sm / (n + 15) - (rest_s / (rest_n + 15) if rest_n else 0)) * 100, 1)]
        slot(name)["bn"] = bn
    vb = e.drop_duplicates("venue").set_index("venue").bank
    venue_bank = {VENUE_JA.get(v, v): b for v, b in vb.items()}
    rr = e.reason.fillna("")
    w = e[(rr != "") & (rr != "-")].copy()
    w["hanare"] = w.reason.str.contains(HANARE)
    w["jiriki"] = w.reason.str.contains(JIRIKI)
    b2 = w[(w.line_pos == 2) & (w.line_size >= 2)]
    b3 = w[(w.line_pos == 3) & (w.line_size >= 3)]
    bh, bj, th = b2.hanare.mean(), b2.jiriki.mean(), b3.hanare.mean()
    for name, g in b2.groupby("name"):
        n, hn, jr = len(g), int(g.hanare.sum()), int(g.jiriki.sum())
        slot(name)["bk"] = [n, hn, jr, round((hn + KS * bh) / (n + KS) * 100, 1), round((jr + KS * bj) / (n + KS) * 100, 1)]
    for name, g in b3.groupby("name"):
        n, hn = len(g), int(g.hanare.sum())
        slot(name)["tk"] = [n, hn, round((hn + KS * th) / (n + KS) * 100, 1)]
    last = e.date.max()
    doc = dict(updated=str(last), period=f"{e.date.min()}〜{last}", races=int(e.race_id.nunique()), k=K,
               sk_base=[round(bl * 100, 1), round(be * 100, 1)],
               bk_base=[round(bh * 100, 1), round(bj * 100, 1)], tk_base=[round(th * 100, 1)], venue_bank=venue_bank,
               hd_base=hd_base, bt_base=bt_base, riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"選手の記録：{len(out)}人・{doc['races']}レース（{doc['period']}）→ {OUT}")
    return doc
