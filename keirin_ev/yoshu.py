"""予習（オッズを使わない予想）。

出走表・並び・記者の印・前走までの成績・ネット競輪の条件別成績だけで、各車の1着・2着・3着の確率を出す。
オッズを使わないので、前日の夜に予想・レースの型・3連単の作戦ごとの買い目まで決められる。

- train()      : 過去データで学習 → models/yoshu_*.txt, models/yoshu_meta.json（作戦×型の過去の回収率も入れる）
- build(date)  : その日の出走表を取って予想 → site/yoshu/{date}.json（ページが読む）
"""
import json
import math
import re
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from . import store

MODEL_DIR = Path("models")
OUT_DIR = Path("site/yoshu")
CLASS_ORD = {"SS": 6, "S1": 5, "S2": 4, "A1": 3, "A2": 2, "A3": 1, "L1": 0}
STYLE_ORD = {"逃": 0, "両": 1, "追": 2}
TAC_ORD = {"先行": 0, "押え先": 1, "自在": 2, "まくり": 3, "捲り": 3, "追込": 4, "差し": 5, "マーク": 6}
TIP_SCORE = {"◎": 3.0, "○": 2.0, "▲": 1.5, "△": 1.0, "注": 1.0, "×": 0.5}
NK_CATS = ["class", "perimeter", "deemed", "jyo", "position", "time", "schedule", "grade", "samepref"]
NK_JA = dict(class_="レース種目", perimeter="周長", deemed="見なし直線", jyo="この場", position="位置",
             time="時間帯", schedule="日程", grade="グレード", samepref="同県")
SPLIT = "2026-07-01"          # これより前で学習・後で確かめる（確認用）


# ---------------- 特徴量 ----------------
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def features(ent, races, hist=None, nk=None):
    """ent: 出走表（並び・記者の予想つき）, races: race_id ごとの n_riders/bank_len/venue, hist: 前走まで, nk: 条件別成績"""
    e = ent.copy()
    e["race_id"] = e["race_id"].astype(str)
    for c in ["score", "win_rate", "ren_rate", "san_rate", "gear", "age", "term", "s_cnt", "back_cnt",
              "nige", "makuri", "sashi", "mark", "n1", "n2", "n3", "nout", "line_pos", "line_size", "evaluation", "kiai"]:
        e[c] = _num(e[c]) if c in e else np.nan
    r = races[["race_id", "n_riders", "bank_len", "venue"]].copy()
    r["race_id"] = r["race_id"].astype(str)
    e = e.merge(r, on="race_id", how="left")
    g = e.groupby("race_id")
    X = pd.DataFrame(index=e.index)
    X["n_riders"] = e["n_riders"].fillna(g["car"].transform("count"))
    X["bank_len"] = e["bank_len"]
    X["cls"] = e["class"].map(CLASS_ORD)
    X["cls_rel"] = X["cls"] - X.groupby(e["race_id"])["cls"].transform("mean")
    X["score"] = e["score"]
    X["score_rel"] = e["score"] - g["score"].transform("mean")
    X["score_rank"] = g["score"].rank(ascending=False, method="min")
    X["score_gap1"] = e["score"] - g["score"].transform("max")
    for c in ["win_rate", "ren_rate", "san_rate", "gear", "age", "term", "s_cnt", "back_cnt", "evaluation", "kiai"]:
        X[c] = e[c]
    X["win_rel"] = e["win_rate"] - g["win_rate"].transform("mean")
    X["san_rel"] = e["san_rate"] - g["san_rate"].transform("mean")
    X["b_rank"] = g["back_cnt"].rank(ascending=False, method="min")
    X["s_rank"] = g["s_cnt"].rank(ascending=False, method="min")
    kt = e[["nige", "makuri", "sashi", "mark"]].sum(axis=1)
    for c in ["nige", "makuri", "sashi", "mark"]:
        X[c] = e[c]; X[c + "_sh"] = e[c] / kt.replace(0, np.nan)
    nt = e[["n1", "n2", "n3", "nout"]].sum(axis=1).replace(0, np.nan)
    X["r1"] = e["n1"] / nt; X["r3"] = (e["n1"] + e["n2"] + e["n3"]) / nt
    X["style"] = e["style"].map(STYLE_ORD)
    tac = e.get("tactic", pd.Series(index=e.index, dtype=object)).fillna("")
    X["tactic"] = tac.map(lambda t: next((v for k, v in TAC_ORD.items() if k in t), np.nan))
    X["tip"] = e.get("tip", pd.Series(index=e.index, dtype=object)).map(TIP_SCORE).fillna(0)
    X["tip_rank"] = X.groupby(e["race_id"])["tip"].rank(ascending=False, method="min")
    # 並び
    X["line_pos"] = e["line_pos"]; X["line_size"] = e["line_size"]
    X["tanki"] = (e["line_size"] == 1).astype(float)
    key = e["race_id"] + "_" + e["line_id"].astype(str)
    X["line_score"] = e.groupby(key)["score"].transform("sum")
    X["line_max"] = e.groupby(key)["score"].transform("max")
    X["line_rank"] = X.groupby(e["race_id"])["line_max"].rank(ascending=False, method="min")
    X["n_lines"] = e.groupby("race_id")["line_id"].transform("nunique")
    head = e[e["line_pos"] == 1].set_index(key[e["line_pos"] == 1])
    X["head_score"] = key.map(head["score"]).values
    X["head_style"] = key.map(head["style"].map(STYLE_ORD)).values
    X["head_b"] = key.map(head["back_cnt"]).values
    prev = e.assign(line_pos=e["line_pos"] + 1)
    pk = prev["race_id"] + "_" + prev["line_id"].astype(str) + "_" + prev["line_pos"].astype(str)
    me = e["race_id"] + "_" + e["line_id"].astype(str) + "_" + e["line_pos"].astype(str)
    front = pd.Series(prev["score"].values, index=pk.values)
    front = front[~front.index.duplicated()]
    X["front_score"] = me.map(front).values
    # 番手の競り（記者の戦法が「競り」）：当事者は来にくく、そのラインの先頭は残りやすい（後半1万レースの確認より）
    seri = tac.str.contains("競").astype(int)
    X["is_seri"] = seri.values
    X["line_seri"] = seri.groupby(key).transform("max").values
    X["race_seri"] = seri.groupby(e["race_id"]).transform("max").values
    jir = e["style"].isin(["逃", "両"]).astype(int)
    X["n_jiriki"] = jir.groupby(e["race_id"]).transform("sum")
    X["head_jiriki_lines"] = (jir * (e["line_pos"] == 1)).groupby(e["race_id"]).transform("sum")
    # 研究テーマ1「先行争いの構造」：先行を狙うライン（先頭の作戦が先行・押え先・カマシ）が1本だけだと、その先頭の1着は市場の見込みの1.12倍、
    # 先頭1着・番手2着は1.18倍（過去2年5万4千レース、前半・後半とも）
    sen = ((e["line_pos"] == 1) & (e["line_size"] > 1) & tac.isin(["先行", "押え先", "カマシ"])).astype(int)
    X["n_sen"] = sen.groupby(e["race_id"]).transform("sum").values
    sl = sen.groupby(key).transform("max").values
    X["sole_sen_line"] = (sl * (X["n_sen"].values == 1)).astype(int)
    X["sole_sen_pos"] = X["sole_sen_line"] * e["line_pos"].fillna(0).values
    # 研究テーマ2「選手コメント」：言い回しの種類（3番手で「〇〇3番手」は1着が市場の0.81倍、「自力。」だけは1.06倍・「自力自在。」は0.98倍など）
    com = e.get("comment", pd.Series(index=e.index, dtype=object)).fillna("").astype(str).str.normalize("NFKC").str.strip()
    X["c_jiriki_only"] = (com == "自力。").astype(int).values
    X["c_jizai"] = com.str.contains("自力自在").astype(int).values
    X["c_area_bante"] = com.str.contains(r"[2-4]番手").astype(int).values
    X["c_mae"] = com.str.contains("前で|前々|前から").astype(int).values
    X["c_tanki"] = com.str.contains("単騎|1人|一人|ひとり").astype(int).values
    X["c_nanika"] = com.str.contains("何か|一発|奇襲").astype(int).values
    X["c_kun"] = com.str.contains("君|さん|任せ|目標").astype(int).values
    # 前走まで（今場所・前場所）
    if hist is not None and len(hist):
        h = hist.copy(); h["race_id"] = h["race_id"].astype(str)
        h["rank"] = _num(h["rank"]); h["agari"] = _num(h["agari"])
        k = h.groupby(["race_id", "car"])
        agg = pd.DataFrame({"h_rank": k["rank"].mean(), "h_n": k["rank"].count(),
                            "h_agari": k["agari"].mean(),
                            "h_now": h[h["which"] == "今"].groupby(["race_id", "car"])["rank"].mean(),
                            "h_last": h.sort_values("date").groupby(["race_id", "car"])["rank"].last()}).reset_index()
        m = e[["race_id", "car"]].merge(agg, on=["race_id", "car"], how="left")
        for c in ["h_rank", "h_n", "h_agari", "h_now", "h_last"]:
            X[c] = m[c].values
        X["h_agari_rel"] = X["h_agari"] - X.groupby(e["race_id"])["h_agari"].transform("mean")
        # 上がりタイム：今節の平均・いちばん速い上がり・直前の上がり（落車などの極端な値は除く）
        ha = h[(h["agari"] > 8) & (h["agari"] < 14.5)]
        ka = ha.groupby(["race_id", "car"])
        ag = pd.DataFrame({"ag_min": ka["agari"].min(), "ag_now": ha[ha["which"] == "今"].groupby(["race_id", "car"])["agari"].mean(),
                           "ag_last": ha.sort_values("date").groupby(["race_id", "car"])["agari"].last()}).reset_index()
        m2 = e[["race_id", "car"]].merge(ag, on=["race_id", "car"], how="left")
        for c in ["ag_min", "ag_now", "ag_last"]:
            X[c] = m2[c].values
    else:
        for c in ["h_rank", "h_n", "h_agari", "h_now", "h_last", "h_agari_rel", "ag_min", "ag_now", "ag_last"]:
            X[c] = np.nan
    # 上がりのレース内の順位（1＝いちばん速い）
    rg = e["race_id"].values
    X["ag_rank"] = X["h_agari"].groupby(rg).rank(method="min").values
    X["ag_now_rank"] = X["ag_now"].groupby(rg).rank(method="min").values
    X["ag_min_rank"] = X["ag_min"].groupby(rg).rank(method="min").values
    X["ag_now_rel"] = (X["ag_now"] - X["ag_now"].groupby(rg).transform("mean")).values
    # ネット競輪の条件別成績（今回の条件の行）
    if nk is not None and len(nk):
        n = nk[nk["main"].astype(str) == "True"].copy()
        n["race_id"] = n["race_id"].astype(str)
        for c in ["first", "second", "third", "n"]:
            n[c] = _num(n[c])
        n["w"] = n["first"] / n["n"].replace(0, np.nan)
        n["t3"] = (n["first"] + n["second"] + n["third"]) / n["n"].replace(0, np.nan)
        pv = n.pivot_table(index=["race_id", "car"], columns="category", values=["w", "t3"], aggfunc="first")
        pv.columns = [f"nk_{a}_{b}" for a, b in pv.columns]
        m = e[["race_id", "car"]].merge(pv.reset_index(), on=["race_id", "car"], how="left")
        for c in NK_CATS:
            for a in ["w", "t3"]:
                col = f"nk_{a}_{c}"
                X[col] = m[col].values if col in m else np.nan
    else:
        for c in NK_CATS:
            X[f"nk_w_{c}"] = np.nan; X[f"nk_t3_{c}"] = np.nan
    # 場の特性（バンクごとの傾向）：逃げ・まくり・差しの割合、S/B を取った選手の3着内率、この選手の位置での1着率
    vr = e["venue"].map(lambda v: (VENUE_RATES or {}).get(v) or {})
    for a in ["nige", "makuri", "sashi", "s3", "b3"]:
        X[f"v_{a}"] = vr.map(lambda d: d.get(a, np.nan)).values
    role = np.where(e["line_size"] <= 1, 0, e["line_pos"].clip(upper=3)).astype(float)
    X["v_role_w"] = [d.get(f"r{int(r)}", np.nan) if r == r else np.nan for d, r in zip(vr, role)]
    st = X["style"].fillna(0)
    X["v_style_fit"] = np.where(st >= 3, X["v_nige"], np.where(st == 2, X["v_makuri"], X["v_sashi"]))
    if COMBO is not None or ROLL is not None:          # 独自データ：番手の仕事・連携実績
        nm = e["name"].astype(str)
        if ROLL is not None:                             # 学習：そのレースより前だけで数えた値
            bwr, prr = ROLL
            mm = e[["race_id", "name"]].astype(str).merge(bwr.astype({"race_id": str, "name": str}).drop_duplicates(["race_id", "name"]), on=["race_id", "name"], how="left")
            for c in ["bw_d", "bw_own3", "bw_ot", "bw_n"]:
                X[c] = mm[c].values
            X["bw_n"] = X["bw_n"].fillna(0)
            PRK = {(r, a, b): (n, o) for r, a, b, n, o in prr.astype({"race_id": str}).itertuples(index=False)}
        else:                                            # 予想：今までの全部
            BW = COMBO["bw"]
            bw = nm.map(lambda n: BW.get(n))
            X["bw_d"] = [b[3] if b and b[0] >= 5 else np.nan for b in bw]
            X["bw_own3"] = [b[4] if b and b[0] >= 5 else np.nan for b in bw]
            X["bw_ot"] = [b[5] if b and b[0] >= 5 else np.nan for b in bw]
            X["bw_n"] = [b[0] if b else 0 for b in bw]
            PRK = None
        # 自分の後ろ（番手）の選手の bw_d：先頭の選手にとって、番手が前を残すタイプか
        key2 = e["race_id"] + "_" + e["line_id"].astype(str) + "_" + (e["line_pos"] + 1).astype(str)
        mek = e["race_id"] + "_" + e["line_id"].astype(str) + "_" + e["line_pos"].astype(str)
        dmap = pd.Series(X["bw_d"].values, index=mek.values); dmap = dmap[~dmap.index.duplicated()]
        X["behind_bw_d"] = key2.map(dmap).values
        # 連携実績：前の選手との、後ろの選手とのワンツー率（回数で寄せる）
        nmap = pd.Series(nm.values, index=mek.values); nmap = nmap[~nmap.index.duplicated()]
        keyp = e["race_id"] + "_" + e["line_id"].astype(str) + "_" + (e["line_pos"] - 1).astype(str)
        fr, bh = keyp.map(nmap).values, key2.map(nmap).values
        rids = e["race_id"].astype(str).values
        def rate(rid, a, b):
            if not (isinstance(a, str) and isinstance(b, str)):
                return (np.nan, 0)
            if PRK is not None:
                v = PRK.get((rid, a, b)); v = (v[0], v[1]) if v else None
            else:
                v = COMBO["pairs"].get(f"{a}|{b}"); v = (v[0], v[1]) if v else None
            return (np.nan, 0) if not v or v[0] == 0 else ((v[1] + .14 * 5) / (v[0] + 5), v[0])
        f2 = [rate(r, a, b) for r, a, b in zip(rids, fr, nm)]; b2 = [rate(r, a, b) for r, a, b in zip(rids, nm, bh)]
        X["pair_front_ot"] = [x[0] for x in f2]; X["pair_front_n"] = [x[1] for x in f2]
        X["pair_back_ot"] = [x[0] for x in b2]; X["pair_back_n"] = [x[1] for x in b2]
    return X


COMBO = None             # 独自データ（番手の仕事・連携実績）の全期間の集計。予想のときに使う
ROLL = None              # 同じく、レースごとに「それより前だけ」で数えたもの。学習のときに使う


VENUE_RATES = None       # 場の特性（models/yoshu_venue.json）。学習・予想のときに読み込む
VENUE_FILE = MODEL_DIR / "yoshu_venue.json"

# ---------------- データの読み込み ----------------
def load_days(days, with_odds=False, log=print):
    E, R, RES, H, N, O = [], [], [], [], [], []
    for i, d in enumerate(days):
        ent = store.read(d, "entries")
        if ent.empty:
            continue
        E.append(ent); R.append(store.read(d, "races")); RES.append(store.read(d, "results"))
        H.append(store.read(d, "history"))
        try:
            N.append(pd.read_csv(store.day_dir(d) / "nk_data.csv.gz", dtype={"race_id": str}))
        except (FileNotFoundError, pd.errors.EmptyDataError):
            pass
        if with_odds:
            O.append(store.read(d, "odds_trifecta"))
        if i % 100 == 0:
            log(f"  読み込み {d}")
    cat = lambda xs: pd.concat([x for x in xs if len(x)], ignore_index=True) if xs else pd.DataFrame()
    E, R, RES = cat(E), cat(R), cat(RES)
    for d in (E, R, RES):
        d["race_id"] = d["race_id"].astype(str)
    return (E.drop_duplicates(["race_id", "car"]).reset_index(drop=True), R.drop_duplicates("race_id"),
            RES.drop_duplicates("race_id"), cat(H), cat(N), cat(O))


def labels(ent, res):
    r = res[["race_id", "first", "second", "third"]].copy(); r["race_id"] = r["race_id"].astype(str)
    m = ent[["race_id", "car"]].astype({"race_id": str}).merge(r, on="race_id", how="left")
    rank = np.where(m["car"] == m["first"], 1, np.where(m["car"] == m["second"], 2, np.where(m["car"] == m["third"], 3, 9)))
    return pd.Series(rank, index=ent.index), m["first"].notna().values


# ---------------- 確率 ----------------
# 上がりがレースでいちばん速い選手は、AIの見込みより来ている（後半1万869レースの確認：3番手の1着 実際3.5%・AI2.7%、
# 先頭 27.2%・25.6% など）。位置ごとに [1着, 3着内] の倍率をかけて補正する（0単騎 1先頭 2番手 3三番手以降）
AGARI_BOOST = {0: (1.03, 1.02), 1: (1.06, 1.03), 2: (1.0, 1.0), 3: (1.3, 1.065)}


def agari_boost(raw, X):
    raw = np.array(raw, dtype=float)
    if "ag_rank" not in X:
        return raw
    ls, lp, rk = X["line_size"].values, X["line_pos"].values, X["ag_rank"].values
    for i in np.where(rk == 1)[0]:
        role = 0 if ls[i] <= 1 else int(min(lp[i], 3)) if lp[i] == lp[i] else None
        if role is None:
            continue
        fw, f3 = AGARI_BOOST[role]
        raw[i, 0] *= fw; raw[i, 1] *= (fw + f3) / 2; raw[i, 2] *= f3
    return raw


def race_probs(rids, raw):
    """raw: 各車の [1着, 2着内, 3着内] の素の確率 → レース内で合計1・2・3にそろえて、1着・2着・3着の確率に直す"""
    df = pd.DataFrame(raw, columns=["a", "b", "c"]); df["rid"] = np.asarray(rids)
    out = np.zeros((len(df), 3))
    for rid, idx in df.groupby("rid").indices.items():
        x = df.iloc[idx]
        p1 = x["a"].values / x["a"].sum()
        p2 = np.clip(x["b"].values / x["b"].sum() * 2, 0, .999); p2 = np.maximum(p2, p1)
        p3 = np.clip(x["c"].values / x["c"].sum() * 3, 0, .999); p3 = np.maximum(p3, p2)
        out[idx, 0] = p1; out[idx, 1] = p2 - p1; out[idx, 2] = p3 - p2
    return out


def trifecta(cars, P, lines=None, adj=None):
    """各車の1着・2着・3着の確率 P（cars と同じ順）→ 3連単すべての並びの確率。
    2着は「1着以外での2着の確率」、3着は「残りでの3着の確率」の比で配る。adj：同じラインの連動の補正"""
    idx = {c: i for i, c in enumerate(cars)}
    q1, q2, q3 = P[:, 0], np.maximum(P[:, 1], 1e-6), np.maximum(P[:, 2], 1e-6)
    out = {}
    for a, b, c in permutations(cars, 3):
        i, j, k = idx[a], idx[b], idx[c]
        s2 = q2.sum() - q2[i]; s3 = q3.sum() - q3[i] - q3[j]
        p = q1[i] * q2[j] / s2 * q3[k] / s3
        if adj and lines:
            p *= adj.get(_pair_kind(lines, a, b), 1.0)
        out[f"{a}-{b}-{c}"] = p
    t = sum(out.values())
    return {k: v / t for k, v in out.items()}


def _pair_kind(lines, a, b):
    la, lb = lines.get(a), lines.get(b)
    if not la or not lb or la[0] != lb[0] or la[2] == 1:
        return "other"
    return "same_next" if lb[1] == la[1] + 1 else "same_line"


# ---------------- レースの型・作戦 ----------------
TYPES = ["固い", "普通", "荒れ", "大荒れ"]
STRATS = [  # id, 表示名, 説明
    ("honmei", "本命勝負", "AIの1番手の並び1点"),
    ("jishin", "自信レース", "1着をAIの本命に固定して、2着・3着を上位から6点"),
    ("hit", "的中重視", "確率の高い順に、当たる見込み50%まで＋その2着・3着を入れ替えた並びも買う（多くても30点）"),
    ("balance", "バランス", "確率の高い順に12点"),
    ("genkaku", "点数厳選", "確率の高い順に6点（AIと仮想レースで1着の本命が割れたレースは、1着2人・それぞれ上位4点の8点）"),
    ("honsen", "本線", "1着候補2人から、確率の高い順に10点"),
    ("ana", "穴狙い", "AIの上位3人だけで決まる並びを外して18点"),
    ("man", "万車券狙い", "AIの上位3人のうち2人以上が絡まない並びから18点"),
    ("form", "印フォーメーション", "1着◎○▲・2着◎○▲・3着◎○▲△の12点（上位3人が順番違いで来ても拾う）"),
]


def race_type(top_p1, th):
    """AIの本命の1着確率で4段階"""
    return 0 if top_p1 >= th[0] else 1 if top_p1 >= th[1] else 2 if top_p1 >= th[2] else 3


def strategies(probs, rank_cars):
    """probs: {並び: 確率}, rank_cars: AIの1着確率の高い順の車番 → {作戦: [並び]}"""
    srt = sorted(probs.items(), key=lambda x: -x[1])
    top3 = set(rank_cars[:3]); fav = rank_cars[0]
    out = {"honmei": [srt[0][0]]}
    out["jishin"] = [k for k, _ in srt if k.startswith(f"{fav}-")][:6]
    hit, cum = [], 0
    for k, p in srt:
        if cum >= .5 or len(hit) >= 30:
            break
        hit.append(k); cum += p
    # 2着・3着の入れ替え（裏）も足す：5-2-4 を買うなら 5-4-2 も
    for k in list(hit):
        a, b, c = k.split("-"); r = f"{a}-{c}-{b}"
        if r not in hit:
            hit.append(r)
    out["hit"] = sorted(hit, key=lambda k: -probs.get(k, 0))[:30]   # 多くても30点（確率の高い順に残す：的中55.1%・回収81.0%）
    out["balance"] = [k for k, _ in srt[:12]]
    out["genkaku"] = [k for k, _ in srt[:6]]
    heads = set(rank_cars[:2])
    out["honsen"] = [k for k, _ in srt if int(k.split("-")[0]) in heads][:10]
    out["ana"] = [k for k, _ in srt if not set(map(int, k.split("-"))) <= top3][:18]
    out["man"] = [k for k, _ in srt if len(set(map(int, k.split("-"))) & top3) <= 1][:18]
    # 印のフォーメーション：1着◎○▲・2着◎○▲・3着◎○▲△（印＝1着を重く2,3着を軽く足した見込みの順。ページの印と同じ）
    m = {}
    for k, p in probs.items():
        a, b, c = map(int, k.split("-")); m[a] = m.get(a, 0) + p; m[b] = m.get(b, 0) + .5 * p; m[c] = m.get(c, 0) + .25 * p
    o = sorted(m, key=lambda x: -m[x])
    out["form"] = sorted([f"{a}-{b}-{c}" for a in o[:3] for b in o[:3] for c in o[:4] if len({a, b, c}) == 3], key=lambda k: -probs.get(k, 0))
    return out


MARKS = [(1.0, "◎"), (.9, "○"), (.8, "△"), (0, "×")]


def mark_of(roi, best):
    if roi is None:
        return ""
    if best:
        return "◎"
    return "○" if roi >= .9 else "△" if roi >= .8 else "×"


# ---------------- 学習 ----------------
FEATS = None
PARAMS = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=200,
              feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)


def _fit(X, y, rounds):
    import lightgbm as lgb
    return lgb.train(PARAMS, lgb.Dataset(X, y), num_boost_round=rounds)


def train(split=None, log=print):
    """split を渡すと「その日より前で学習・後で確認」。渡さなければ全期間で学習して保存"""
    days = store.collected_dates()
    log(f"{len(days)}日分を読み込み中")
    ent, races, res, hist, nk, odds = load_days(days, with_odds=True, log=log)
    ent = ent[ent["class"] != "L1"].reset_index(drop=True)            # ガールズは除く
    y, ok = labels(ent, res)
    ent, y = ent[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
    global VENUE_RATES, ROLL
    from .bank import venue_rates
    from . import combo
    ROLL = combo.rolling()                               # 番手の仕事・連携実績（レースごとに、それより前だけで数えた値）
    cut = split or SPLIT
    VENUE_RATES = venue_rates(until=cut)                 # 確認用：学習期間のデータだけで場の特性を計算
    X = features(ent, races, hist, nk)
    date = ent["race_id"].astype(str).map(dict(zip(races["race_id"].astype(str), races["date"])))
    tr = (date < cut).values
    te = ~tr
    log(f"学習 {tr.sum()}行 / 確認 {te.sum()}行（{cut} で区切り）")
    ms = [_fit(X[tr], (y[tr] <= k).astype(int), 400) for k in (1, 2, 3)]
    raw = agari_boost(np.column_stack([m.predict(X) for m in ms]), X)
    P = race_probs(ent["race_id"].astype(str), raw)
    # 同じラインの連動の補正（学習期間で、実際の並びの出方 ÷ 補正なしの見込み）
    lines = {rid: {int(c): (li, lp, ls) for c, li, lp, ls in g[["car", "line_id", "line_pos", "line_size"]].values}
             for rid, g in ent.groupby(ent["race_id"].astype(str))}
    rr = res.astype({"race_id": str}).set_index("race_id")
    adj = _fit_adj(ent[tr], P[tr], lines, rr)
    log(f"ラインの連動の補正: {adj}")
    meta = dict(adj=adj)
    # 確認期間で：型の区切り・作戦×型の回収率
    ev = _evaluate(ent[te], P[te], lines, rr, odds, adj, log)
    meta.update(ev)
    meta["check_period"] = f"{date[te].min()}〜{date[te].max()}"     # レースの日付（race_id の日付は開催初日なので使わない）
    if split is None:                                  # 全期間で学習し直して保存（場の特性も全期間で）
        VENUE_RATES = venue_rates()
        X = features(ent, races, hist, nk)
        ms = [_fit(X, (y <= k).astype(int), 400) for k in (1, 2, 3)]
        VENUE_FILE.write_text(json.dumps(VENUE_RATES, ensure_ascii=False), encoding="utf-8")
        MODEL_DIR.mkdir(exist_ok=True)
        for k, m in zip((1, 2, 3), ms):
            m.save_model(str(MODEL_DIR / f"yoshu_{k}.txt"))
        meta["features"] = list(X.columns)
        meta["trained_at"] = pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M")
        meta["period"] = f"{days[0]}〜{days[-1]}"
        (MODEL_DIR / "yoshu_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    return meta


def _fit_adj(ent, P, lines, rr):
    from collections import defaultdict
    exp, act = defaultdict(float), defaultdict(float)
    groups = list(ent.groupby(ent["race_id"].astype(str)).indices.items())
    groups = groups[-8000:]                                # 直近8,000レースで十分（時間短縮）
    for rid, idx in groups:
        if rid not in rr.index:
            continue
        cars = ent["car"].values[idx].astype(int).tolist()
        pr = trifecta(cars, P[idx], lines.get(rid), None)
        L = lines.get(rid)
        for k, p in pr.items():
            a, b, _ = map(int, k.split("-")); exp[_pair_kind(L, a, b)] += p
        x = rr.loc[rid]
        act[_pair_kind(L, int(x["first"]), int(x["second"]))] += 1
    return {k: round(act[k] / exp[k], 3) for k in exp if exp[k] > 0}


def _evaluate(ent, P, lines, rr, odds, adj, log):
    """確認期間の各レースで、型と作戦ごとの買い目を作り、確定オッズで100円ずつ買ったときの成績を出す"""
    od = odds[odds["snapshot"] == "final"].astype({"race_id": str}) if len(odds) else odds
    od_by = {rid: dict(zip(g["combo"], g["odds"])) for rid, g in od.groupby("race_id")} if len(od) else {}
    recs = []
    for rid, idx in ent.groupby(ent["race_id"].astype(str)).indices.items():
        if rid not in rr.index or rid not in od_by:
            continue
        cars = ent["car"].values[idx].astype(int).tolist()
        pr = trifecta(cars, P[idx], lines.get(rid), adj)
        order = [cars[i] for i in np.argsort(-P[idx, 0])]
        x = rr.loc[rid]; win = f"{int(x['first'])}-{int(x['second'])}-{int(x['third'])}"
        o = od_by[rid]
        rec = dict(rid=rid, top=float(P[idx, 0].max()), ll=math.log(max(pr.get(win, 1e-9), 1e-9)),
                   mll=math.log(max(.75 / o[win], 1e-9)) if o.get(win) else None)
        for s, ks in strategies(pr, order).items():
            rec[s + "_n"] = len(ks)
            rec[s + "_pay"] = o.get(win, 0) * 100 if win in ks else 0
            rec[s + "_hit"] = int(win in ks)
        recs.append(rec)
    df = pd.DataFrame(recs)
    q = df["top"].quantile([.8, .5, .15]).values             # 上位20%を固い、…下位15%を大荒れ
    th = [round(float(v), 4) for v in q]
    df["type"] = df["top"].map(lambda v: race_type(v, th))
    log(f"確認 {len(df)}レース  型の区切り（本命の1着確率）: {th}")
    m = df.dropna(subset=["mll"])
    log(f"当たった並びの平均対数確率  AI {m['ll'].mean():.3f} ／ オッズ {m['mll'].mean():.3f}（大きいほど良い）")
    table = {}
    for t in range(4):
        d = df[df["type"] == t]
        row = {}
        for s, _, _ in STRATS:
            st = (d[s + "_n"] * 100).sum()
            row[s] = dict(races=int(len(d)), hit=round(float(d[s + "_hit"].mean()), 4) if len(d) else None,
                          roi=round(float(d[s + "_pay"].sum() / st), 4) if st else None, pts=round(float(d[s + "_n"].mean()), 1) if len(d) else None)
        best = max((s for s in row if row[s]["roi"] is not None), key=lambda s: row[s]["roi"])
        for s in row:
            row[s]["mark"] = mark_of(row[s]["roi"], s == best)
        table[TYPES[t]] = dict(rec=best, strats=row, share=round(len(d) / len(df), 3))
        log(f"  {TYPES[t]}（{len(d)}R）: " + "　".join(f"{s} {row[s]['roi']:.0%}/{row[s]['hit']:.0%}" for s in row if row[s]['roi'] is not None) + f"　→ おすすめ {best}")
    allrow = {}
    for s, _, _ in STRATS:
        st = (df[s + "_n"] * 100).sum(); allrow[s] = dict(roi=round(float(df[s + "_pay"].sum() / st), 4), hit=round(float(df[s + "_hit"].mean()), 4))
    dates = sorted(ent["race_id"].astype(str).str[2:10].unique())
    return dict(thresholds=th, table=table, overall=allrow, check_period=f"{dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:]}〜{dates[-1][:4]}-{dates[-1][4:6]}-{dates[-1][6:]}",
                check_races=int(len(df)), ll_ai=round(float(m["ll"].mean()), 4), ll_mkt=round(float(m["mll"].mean()), 4))


# ---------------- 予習の作成（前日の夜・当日の朝） ----------------
_MODELS = None


def _load():
    global _MODELS
    if _MODELS is None:
        import lightgbm as lgb
        meta = json.loads((MODEL_DIR / "yoshu_meta.json").read_text(encoding="utf-8"))
        global VENUE_RATES, COMBO
        if "bw_d" in meta.get("features", []):
            from . import combo
            COMBO = combo.table()                          # 番手の仕事・連携実績（今までの全部）
        if VENUE_FILE.exists():
            VENUE_RATES = json.loads(VENUE_FILE.read_text(encoding="utf-8"))
        _MODELS = ([lgb.Booster(model_file=str(MODEL_DIR / f"yoshu_{k}.txt")) for k in (1, 2, 3)], meta)
    return _MODELS


def predict(ent, races, hist=None, nk=None):
    ms, meta = _load()
    XF = features(ent, races, hist, nk)
    X = XF[meta["features"]]
    raw = agari_boost(np.column_stack([m.predict(X) for m in ms]), XF)
    return race_probs(ent["race_id"].astype(str), raw)


def _f(v, d=None):
    try:
        v = float(v)
        return None if math.isnan(v) else (round(v, d) if d is not None else v)
    except (TypeError, ValueError):
        return None


def race_json(rid, venue, deadline, ent, P, hist, nk, meta, st=None):
    """1レース分の予習データ（ページが読む形）"""
    from .kdreams import VENUE_JA
    cars = ent["car"].astype(int).tolist()
    lines = {int(c): (li, lp, ls) for c, li, lp, ls in ent[["car", "line_id", "line_pos", "line_size"]].values}
    pr = trifecta(cars, P, lines, meta.get("adj"))
    order = [cars[i] for i in np.argsort(-P[:, 0])]
    t = race_type(float(P[:, 0].max()), meta["thresholds"])
    S = strategies(pr, order)
    tb = meta["table"][TYPES[t]]
    riders = []
    for i, r in enumerate(ent.itertuples()):
        h = hist[hist["car"] == r.car] if hist is not None and len(hist) else pd.DataFrame()
        riders.append(dict(
            car=int(r.car), name=r.name, pref=getattr(r, "pref", None), age=_f(getattr(r, "age", None), 0), term=_f(getattr(r, "term", None), 0),
            cls=ent.iloc[i]["class"], style=r.style, gear=_f(r.gear, 2), score=_f(r.score, 2),
            s=_f(r.s_cnt, 0), b=_f(r.back_cnt, 0), nige=_f(r.nige, 0), makuri=_f(r.makuri, 0), sashi=_f(r.sashi, 0), mark=_f(r.mark, 0),
            n1=_f(r.n1, 0), n2=_f(r.n2, 0), n3=_f(r.n3, 0), nout=_f(r.nout, 0),
            win=_f(r.win_rate, 1), ren=_f(r.ren_rate, 1), san=_f(r.san_rate, 1),
            line=int(r.line_id), pos=int(r.line_pos), lsize=int(r.line_size),
            tip=getattr(r, "tip", None) if isinstance(getattr(r, "tip", None), str) else None,
            ev=_f(getattr(r, "evaluation", None), 1), kiai=_f(getattr(r, "kiai", None), 0),
            tactic=getattr(r, "tactic", None) if isinstance(getattr(r, "tactic", None), str) else None,
            comment=getattr(r, "comment", None) if isinstance(getattr(r, "comment", None), str) else None,
            zenken=getattr(r, "zenken", None) if isinstance(getattr(r, "zenken", None), str) else None,
            hist=[dict(w=x.which, d=str(x.date)[5:], ev=x.event, r=x.rank_txt, ag=_f(x.agari, 1)) for x in h.sort_values("date").itertuples()][-6:] if len(h) else [],
            p=[round(float(v), 4) for v in P[i]]))
    nkt = {}
    if nk is not None and len(nk):
        for x in nk.itertuples():
            if str(x.main) != "True" and x.category != "position":
                continue
            if int(x.n) == 0:
                continue
            nkt.setdefault(x.category, {}).setdefault(str(int(x.car)), []).append(
                dict(item=x.item, f=int(x.first), s=int(x.second), t=int(x.third), n=int(x.n), main=str(x.main) == "True"))
    L = []
    for li, g in ent.sort_values(["line_id", "line_pos"]).groupby("line_id", sort=False):
        L.append(dict(cars=g["car"].astype(int).tolist(), p=round(float(P[[cars.index(int(c)) for c in g["car"]], 0].sum()), 4)))
    srt = sorted(pr.items(), key=lambda x: -x[1])
    tri = {}   # 3連複（順不同）：3連単の確率を組ごとに足す
    for k, v in pr.items():
        kk = "=".join(str(c) for c in sorted(int(c) for c in k.split("-")))
        tri[kk] = tri.get(kk, 0) + v
    tsrt = sorted(tri.items(), key=lambda x: -x[1])
    return dict(
        venue=VENUE_JA.get(venue, venue), slug=venue, race_no=int(rid[-4:]), race_id=rid, deadline=deadline,
        type=TYPES[t], top_p1=round(float(P[:, 0].max()), 4), rec=tb["rec"],
        riders=riders, lines=L, start=st, nk=nkt,
        top=[dict(c=k, p=round(v, 5)) for k, v in srt[:20]],
        trio=[dict(c=k, p=round(v, 5)) for k, v in tsrt[:10]],
        strats={s: [dict(c=k, p=round(pr[k], 5)) for k in ks] for s, ks in S.items()})


def build(date, refresh_nk=False, log=print, fill=False, remain=False):
    """その日の全レースの予習を作る → site/yoshu/{date}.json。条件別成績は data/yoshu/{date}/nk.csv.gz に取っておき、朝は使い回す
    remain=True：作成済みの予習のうち、締切10分以上前のレースだけを今のモデルで作り直す（終わったレースの予想は変えない）
    fill=True：作成済みの予習のうち、記者の並び予想がまだ無かったレース（全員単騎）で、締切10分以上前のものだけ取り直して差し替える。
    （ミッドナイトなどは朝の時点で並びが出ていないことがある。締切が近い・終わったレースの予想は変えない）"""
    from . import kdreams, netkeirin
    from .kdreams import soup, parse_entries, parse_lines, parse_yosou, parse_deadline, parse_history
    try:
        from . import start as startmod
        smodel = startmod.load()
    except Exception as e:
        startmod, smodel = None, None
        log(f"スタート予想なし: {e}")
    _, meta = _load()
    kdreams.SLEEP_SEC = 1.5
    netkeirin.SLEEP_SEC = 1.0
    nkf = Path("data/yoshu") / date / "nk.csv.gz"
    nk_old = pd.read_csv(nkf, dtype={"race_id": str}) if nkf.exists() and not refresh_nk else pd.DataFrame()
    ids = kdreams.race_ids_of_day(date)
    keep, new_ids, soon = [], set(), "00:00"
    if remain:
        fill = True
    if fill:
        f = OUT_DIR / f"{date}.json"
        if not f.exists():
            log(f"{date}: 予習がまだないので全部作る"); fill = False
        else:
            old = json.loads(f.read_text(encoding="utf-8"))["races"]
            now = pd.Timestamp.now(tz="Asia/Tokyo")
            soon = (now + pd.Timedelta(minutes=10)).strftime("%H:%M") if now.strftime("%Y-%m-%d") == date else "00:00"
            def need(r):
                if remain:
                    return (r.get("deadline") or "99:99") > soon
                return all(len(l["cars"]) == 1 for l in r["lines"]) and (r.get("deadline") or "99:99") > soon
            want = {str(r["race_id"]) for r in old if need(r)}
            keep = [r for r in old if str(r["race_id"]) not in want]
            have = {str(r["race_id"]) for r in old}
            new_ids = {rid for _, rid in ids if rid not in have}     # 前の晩に出走表が出ていなかった場など、予習にまだ無いレースも足す（締切前のものだけ）
            ids = [(v, rid) for v, rid in ids if rid in want or rid in new_ids]
            log(f"{date}: {'締切前のレースを作り直し' if remain else '並びの無いレースを取り直し'} {len(ids)}レース")
            if not ids:
                return 0
    else:
        log(f"{date}: {len(ids)}レース")
    out, NK = [], []
    for venue, rid in ids:
        try:
            html = kdreams.fetch(f"/{venue}/racedetail/{rid}/", refresh=True)
            s = soup(html)
            ent = parse_entries(s, rid)
            if (ent["class"] == "L1").all():
                continue                                       # ガールズは出さない
            ent = ent.merge(parse_lines(s, ent), on=["race_id", "car"], how="left")
            try:
                ent = ent.merge(parse_yosou(s, rid).drop(columns="race_id"), on="car", how="left")
            except Exception:
                pass
            dl = parse_deadline(s)
            dl = f"{dl[0]:02d}:{dl[1]:02d}" if dl else None
            try:                                               # ネット競輪の前検コメント（前検日の談話）
                from . import nkcomment
                zc = nkcomment.fetch_race(rid, int(rid[-4:]), date)
                ent["zenken"] = ent["car"].astype(int).map(zc)
            except Exception as e:
                log(f"  {rid} 前検コメントなし: {e}")
            if fill and rid in new_ids and (dl or "00:00") <= soon:
                continue                                       # 締切が近い・過ぎたレースの予想を後から作らない
            his = parse_history(s, rid)
            nk = nk_old[nk_old["race_id"] == rid] if len(nk_old) else pd.DataFrame()
            if nk.empty:
                try:
                    nk = netkeirin.fetch_race(rid, int(rid[-4:]), date, log=log)
                    nk["race_id"] = rid
                except Exception as e:
                    log(f"  {rid} 条件別成績なし: {e}"); nk = pd.DataFrame()
            if len(nk):
                NK.append(nk)
            races = pd.DataFrame([dict(race_id=rid, n_riders=len(ent), bank_len=kdreams.BANK.get(venue, 400), venue=venue)])
            P = predict(ent, races, his, nk if len(nk) else None)
            st = None
            if startmod and smodel:
                try:
                    r = startmod.race_start(ent, smodel)
                    st = dict(riders=[[c, round(p, 3)] for c, p in r["riders"][:3]], lines=[[c, round(p, 3)] for c, p in r["lines"]])
                except Exception as e:
                    log(f"  {rid} スタート予想失敗: {e}")
            out.append(race_json(rid, venue, dl, ent, P, his, nk, meta, st))
        except Exception as e:
            log(f"  ! {venue} {rid}: {e}")
    if fill:
        got = {str(r["race_id"]) for r in out}
        out = keep + out + [r for r in json.loads((OUT_DIR / f"{date}.json").read_text(encoding="utf-8"))["races"]
                            if str(r["race_id"]) not in got and r not in keep]
        changed = sum(1 for r in out if str(r["race_id"]) in got and not all(len(l["cars"]) == 1 for l in r["lines"]))
        log(f"  並びが入ったレース: {changed}")
    elif NK:
        nkf.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(NK, ignore_index=True).drop(columns=["name"], errors="ignore").to_csv(nkf, index=False, compression="gzip")
    write(date, out, meta)
    log(f"{date}: 予習 {len(out)}レースを書き出し")
    return len(out)


def _attach_sim(races, adj, date=None):
    """仮想レース：各レースを10000回走らせた結果を付ける（展開シナリオ→決まり方→着順の順に作る）。
    AIと仮想レースで1着の本命が割れたレースは、点数厳選を「1着2人・それぞれ上位4点」の8点にする
    （後半1万944レースの検証：割れたレースで的中26.6%→30.4%・回収89.0%→91.3%、全体で85.1%→86.1%）。
    当日の作り直しでは、締切を過ぎたレースの買い目は変えない"""
    try:
        from . import sim
    except Exception as e:
        print(f"仮想レースなし: {e}"); return
    now = pd.Timestamp.now(tz="Asia/Tokyo")
    soon = now.strftime("%H:%M") if date == now.strftime("%Y-%m-%d") else "00:00"
    for r in races:
        try:
            r["sim"] = sim.simulate(r, adj)
        except Exception:
            r["sim"] = None
        try:
            s = r["sim"]
            if not s or not r.get("strats") or (r.get("deadline") or "99:99") <= soon:
                continue
            R = r["riders"]; cars = [x["car"] for x in R]
            a1 = max(R, key=lambda x: x["p"][0])["car"]; s1 = int(max(s["win"], key=lambda k: s["win"][k]))
            r["split"] = a1 != s1
            if a1 == s1:
                continue
            P = np.array([x["p"] for x in R]); L = {x["car"]: (x.get("line"), x.get("pos"), x.get("lsize")) for x in R}
            pr = trifecta(cars, P, L, adj)
            srt = sorted(pr.items(), key=lambda z: -z[1])
            ks = [k for k, _ in srt if int(k.split("-")[0]) == a1][:4] + [k for k, _ in srt if int(k.split("-")[0]) == s1][:4]
            r["strats"]["genkaku"] = [dict(c=k, p=round(pr[k], 5)) for k in sorted(ks, key=lambda k: -pr[k])]
            r["split_heads"] = [a1, s1]
        except Exception:
            pass


def write(date, races, meta):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f0 = OUT_DIR / f"{date}.json"
    if not races:                                       # 0レース（まだ出走表が出ていない・取得に失敗）のときは書かない。作成済みの予習も消さない
        print(f"{date}: 0レースだったので書き出さない")
        return
    try:
        from . import tenkai
        for r in races:
            try:
                r["tenkai"] = tenkai.from_json(r); r["tenkai_s"] = tenkai.RACE_S.get(str(r["race_id"]))
            except Exception as e:
                r["tenkai"] = None
        tk_meta = tenkai._models()[2]
    except Exception as e:
        print(f"展開シナリオなし: {e}"); tk_meta = None
    _attach_sim(races, meta.get("adj"), date)
    try:
        from . import combo
        orig = combo.attach(races)
    except Exception as e:
        print(f"独自データを付けられず: {e}"); orig = None
    doc = dict(orig=orig, tenkai=tk_meta, date=date, updated_at=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"),
               model=dict(trained_at=meta.get("trained_at"), period=meta.get("period"), check_period=meta.get("check_period"),
                          check_races=meta.get("check_races"), thresholds=meta.get("thresholds")),
               table=meta["table"], strat_names={s: [n, d] for s, n, d in STRATS},
               races=sorted(races, key=lambda r: (r["deadline"] or "99:99", r["venue"])))
    (OUT_DIR / f"{date}.json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    idx = sorted({p.stem for p in OUT_DIR.glob("20*.json")}, reverse=True)[:14]
    for old in sorted(OUT_DIR.glob("20*.json")):
        if old.stem not in idx:
            old.unlink()
    (OUT_DIR / "index.json").write_text(json.dumps(dict(dates=idx), ensure_ascii=False), encoding="utf-8")


def reattach(date, log=print):
    """作成済みの予習に、独自データ（連携実績・番手の仕事・選手評価）を付け直す。予想そのものは変えない"""
    f = OUT_DIR / f"{date}.json"
    doc = json.loads(f.read_text(encoding="utf-8"))
    from . import combo, tenkai
    for r in doc["races"]:
        try:
            r["tenkai"] = tenkai.from_json(r); r["tenkai_s"] = tenkai.RACE_S.get(str(r["race_id"]))
        except Exception:
            r["tenkai"] = None
    try:
        doc["tenkai"] = tenkai._models()[2]
    except Exception:
        doc["tenkai"] = None
    _attach_sim(doc["races"], doc.get("model", {}).get("adj") or json.loads((MODEL_DIR / "yoshu_meta.json").read_text(encoding="utf-8")).get("adj"), date)
    doc["orig"] = combo.attach(doc["races"])
    f.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"{date}: 独自データを付け直し（{len(doc['races'])}レース）")


def build_past(date, log=print):
    """取得済みの日（data/daily）から予習を作り直す（画面の確認・復習用。通信なし）"""
    from .kdreams import VENUE_JA  # noqa: F401
    _, meta = _load()
    if store.read(date, "entries").empty:
        return 0
    ent, races, res, hist, nk, _ = load_days([date], log=lambda *a: None)
    ent = ent[ent["class"] != "L1"]
    try:
        from . import start as startmod
        smodel = startmod.load()
    except Exception:
        startmod, smodel = None, None
    out = []
    rc = races.set_index("race_id")
    for rid, g in ent.groupby("race_id"):
        g = g.sort_values("car").reset_index(drop=True)
        h = hist[hist["race_id"].astype(str) == rid] if len(hist) else hist
        n = nk[nk["race_id"].astype(str) == rid] if len(nk) else nk
        P = predict(g, races[races["race_id"] == rid], h, n if len(n) else None)
        st = None
        if smodel:
            try:
                r = startmod.race_start(g, smodel)
                st = dict(riders=[[c, round(p, 3)] for c, p in r["riders"][:3]], lines=[[c, round(p, 3)] for c, p in r["lines"]])
            except Exception:
                pass
        out.append(race_json(rid, rc.loc[rid, "venue"], None, g, P, h, n, meta, st))
    write(date, out, meta)
    return len(out)
