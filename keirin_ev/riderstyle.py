"""選手の走りの性格（言葉で表示する用・研究の予想の補正にも使う）→ site/rider_style.json

直近1年の確定データ（着順・ライン・短評・決まり手・S/B）から、選手ごとに次の割合を数える。
  solo     独りよがり … 先頭で走って自分が3着内のとき、番手が4着以下だった割合（低い＝番手を連れてくる）
  tsuppari 突っ張り   … 先頭で走ったレースの短評に「突張・突っ張」がある割合
  inneba   インネバ   … 短評に「イン」「内」（「ライン」は除く）がある割合
  hanare   離れ       … 番手で走ったレースの短評に「離れ」がある割合
  nokosazu 前を残さない … 番手で1着のとき、前（先頭）が4着以下だった割合
  sashi    番手の差し … 番手で、先頭が最終バック先頭（B）を取ったレースのうち、先頭を抜いて2着以内に来た割合
  makuri   捲り       … 自分もラインの先頭もBを取れなかったレース（先頭で走ったとき）で、捲って3着内に来た割合
  yoko_p / yoko_m 横の強さ・弱さ … 短評に競り勝ち・牽制・中割り・すくい／捌かれ・すくわれ・競り負け がある割合
  tate_p / tate_m 縦の強さ・弱さ … 短評に伸び・強襲・一気（先頭以外のとき）／伸びず・置かれ がある割合
  tsuke    付け切り   … 番手で、先頭が1着のとき自分が2着に付いてきた割合（低い＝先頭が勝っても付いてこない）
  hitori   自分だけ勝つ … 2人以上のラインで1着のとき、同じラインが2・3着に1人もいなかった割合
研究（1年目で性格を数え、2年目の前半で重み、後半で確かめ）では、差せない番手の1着・捲れない選手の1着・インネバ（1着は来にくく2着は来やすい）が
研究の予想の精度を上げた（−3.96638→−3.96566）。ほかは選手を知る材料として表示する。
"""
import json
import os

import pandas as pd

from .ridermkt import key
from .tenkai import _read

YP = r"競勝|競り勝|牽制|仕事し|仕事する|ブロック|中割|中を割|内掬い|掬い|すくう|飛付き|飛付競勝|割込"   # 横の動きで勝つ
YM = r"競負|競り負|捌かれ|掬われ|掬れ|すくわれ|飛び付かれ|飛付かれ|割込まれ|弾かれ|外弾|併され"  # 横の動きで負ける
TP = r"伸び(?!ず)|一気|強襲|突込|追込|急追|鋭く|猛追"                                           # 縦（直線）で伸びる
TM = r"伸びず|伸欠|伸び欠|踏遅|踏み遅|反応遅|置かれ|出脚"                                           # 縦で伸びない・置かれる
ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "rider_style.json")


def build(days=365, log=print):
    since = (pd.Timestamp.now(tz="Asia/Tokyo") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_id", "line_pos", "line_size"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "reason", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    G = G[G.date.astype(str) >= since]
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id")
    X["rank"] = pd.to_numeric(X["rank"], errors="coerce")
    X["rs"] = X.reason.fillna("").astype(str).str.normalize("NFKC")
    X["B"] = X.sb.fillna("").astype(str).str.contains("B")
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    X["lk"] = X.race_id + "_" + X.line_id.astype(str)
    H = X[(X.line_pos == 1) & (X.line_size >= 2)].drop_duplicates("lk").set_index("lk")
    br = X[X.line_pos == 2].drop_duplicates("lk").set_index("lk")["rank"]
    X["mates3"] = X.lk.map(X[X["rank"] <= 3].groupby("lk").size()).fillna(0) - (X["rank"] <= 3)   # 同じラインで自分以外の3着内の人数
    X["h_rank"] = X.lk.map(H["rank"]); X["b_rank"] = X.lk.map(br); X["head_B"] = X.lk.map(H["B"]).fillna(False).astype(bool)
    head = (X.line_pos == 1) & (X.line_size >= 2); bante = X.line_pos == 2; com = X.rs != ""
    defs = {
        "solo": (head & (X["rank"] <= 3) & X.b_rank.notna(), X.b_rank >= 4),
        "tsuppari": (head & com, X.rs.str.contains("突張|突っ張")),
        "inneba": (com, X.rs.str.contains(r"(?<!ラ)イン|内")),
        "hanare": (bante & com, X.rs.str.contains("離れ")),
        "nokosazu": (bante & (X["rank"] == 1) & X.h_rank.notna(), X.h_rank >= 4),
        "sashi": (bante & X.head_B & X.h_rank.notna(), (X["rank"] < X.h_rank) & (X["rank"] <= 2)),
        "makuri": ((X.line_pos == 1) & ~X.B & ~X.head_B, (X.kimarite == "捲") & (X["rank"] <= 3)),
        "yoko_p": (com, X.rs.str.contains(YP) & ~X.rs.str.contains("掬われ|掬れ|すくわれ")),
        "yoko_m": (com, X.rs.str.contains(YM)),
        "tate_p": (com & (X.line_pos != 1), X.rs.str.contains(TP) & ~X.rs.str.contains("伸欠")),
        "tate_m": (com, X.rs.str.contains(TM)),
        "tsuke": (bante & (X.h_rank == 1), X["rank"] == 2),
        "hitori": ((X.line_size >= 2) & (X["rank"] == 1), X.mates3 == 0),
    }
    mins = {"tsuke": 5, "hitori": 5}   # 1着が条件なので回数が少ない。5回から数える
    out, base = {}, {}
    for nm, (m, c) in defs.items():
        g = X[m].assign(c=c[m].astype(float)).groupby("k").c.agg(["sum", "count"])
        g = g[g["count"] >= mins.get(nm, 8)]
        r = g["sum"] / g["count"]
        base[nm] = dict(avg=round(float(g["sum"].sum() / g["count"].sum()), 3), hi=round(float(r.quantile(.8)), 3), lo=round(float(r.quantile(.2)), 3),
                        mean=round(float(r.mean()), 4), std=round(float(r.std()), 4))
        for k, (s, n) in g.iterrows():
            out.setdefault(k, {})[nm] = [round(float(s / n), 3), int(n)]
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), since=since, base=base, riders=out)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"選手の走りの性格：{len(out)}人（{since}〜）→ {OUT}  基準 {base}")
    return doc


def flags(style, x):
    """研究の予想用：その選手の [差せない番手か, 捲れない選手か, インネバの偏差] """
    from .ridermkt import key as k_
    v = (style.get("riders") or {}).get(k_(x.get("name"), x.get("pref"), x.get("term")))
    B = style.get("base") or {}
    if not v or not B:
        return 0, 0, 0.0
    s = v.get("sashi"); m = v.get("makuri"); i = v.get("inneba")
    sl = int(bool(s and s[1] >= 8 and s[0] <= B["sashi"]["lo"]))
    ml = int(bool(m and m[1] >= 8 and m[0] <= B["makuri"]["lo"]))
    iz = (i[0] - B["inneba"]["mean"]) / B["inneba"]["std"] if i and i[1] >= 8 and B["inneba"]["std"] else 0.0
    return sl, ml, iz
