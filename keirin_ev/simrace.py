"""EV BANK レースシミュレーター（3つのレイヤー）→ site/sim_model.json

  レイヤー1 選手の力   … 競走得点・勝率・3連対率・逃げ/捲り/差し/マークの回数・S/B の回数・脚質・ラインの位置
  レイヤー2 ラインと主導権 … どのラインが最終バックを取るか・そのとき勝ち方は 逃げ切り/番手/捲り/差し のどれか
                              （展開シナリオ tenkai.py のモデル。場の特性も入っている）
  レイヤー3 バンク     … 場ごとの決まり方の割合（tenkai の venue_table）と周長

ここでは「主導権ラインと勝ち方が決まったあと、誰が1着・2着・3着になるか」を学ぶ（勝ち方ごとの条件付きロジット）。
  1着：勝ち方の候補（逃げ切り＝主導権ラインの先頭、番手＝主導権ラインの2番目以降、捲り・差し＝ほかのライン）の中から
  2着：1着の選手との関係（同じラインの直後・前・ほか）、主導権ラインかどうか など
  3着：1着・2着の選手との関係 など
サイト（index.html の simRace）は、レースごとの展開シナリオ（r.tenkai）とこの重みで仮想レースを1万回走らせる。
学習は期間の前2/3、確認は後ろ1/3（3連単の当たりやすさを市場・均等と比べる）。
"""
import json
import os

import numpy as np
import pandas as pd

from .tenkai import _read, _num

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "sim_model.json")
KS = ["nige", "bante", "makuri", "sashi"]
# 全体の確認（展開シナリオも前2/3で学習し直し、後ろ1/3の18,066レースで。研究ノートのテーマ19）
FULL = dict(races=17731, ll_sim=-4.2076, ll_mkt=-3.9682, ll_uniform=-5.3831, top1_sim=0.442, top1_mkt=0.484,
            calib=[[0.024, 0.021], [0.073, 0.073], [0.144, 0.146], [0.245, 0.254], [0.346, 0.351], [0.445, 0.434], [0.545, 0.514], [0.686, 0.694], [0.869, 0.857]],
            with_mkt=dict(ll=-3.9486, ll_mkt=-3.9527),
            form=dict(note="直近の調子（前走2着以内・前走6着以下・直近2走とも6着以下）を入れると、11段階中10段階で当たりやすさが上がった（1レースあたり+0.0044）"))
BASE = ["sc", "win", "san", "nige", "makuri", "sashi", "mark", "s", "b", "head", "bante", "third", "single", "nigeT"]
FORM = ["p1good", "p1bad", "p12bad"]   # 直近の調子：前走2着以内／前走6着以下・落車など／直近2走とも6着以下
CTX1 = ["inL", "inL_h"]
CTX2 = ["inL", "inL_h", "w_next", "w_prev", "w_same"]
CTX3 = ["inL", "inL_h", "w_next", "w_prev", "w_same", "s_next", "s_prev", "s_same"]


def rider_feats(R):
    """R: 1レースの選手（DataFrame：car, score, win, san, nige, makuri, sashi, mark, s, b, pos, lsize, style, line）→ 基本の特徴"""
    sc = _num(R.score); sc = (sc - sc.mean()) / 5
    f = pd.DataFrame(index=R.index)
    f["sc"] = sc.fillna(0)
    f["win"] = _num(R.win).fillna(0) / 100; f["san"] = _num(R.san).fillna(0) / 100
    for c in ["nige", "makuri", "sashi", "mark", "s", "b"]:
        f[c] = np.log1p(_num(R[c]).fillna(0).clip(0))
    multi = _num(R.lsize).fillna(1) > 1; pos = _num(R.pos).fillna(1)
    f["head"] = (multi & (pos == 1)).astype(float); f["bante"] = (multi & (pos == 2)).astype(float)
    f["third"] = (multi & (pos >= 3)).astype(float); f["single"] = (~multi).astype(float)
    f["nigeT"] = (R["style"] == "逃").astype(float)
    p1, p2 = _num(R.get("p1", pd.Series(index=R.index, dtype=float))), _num(R.get("p2", pd.Series(index=R.index, dtype=float)))
    has1 = R.get("h1", pd.Series(False, index=R.index)).astype(bool); has2 = R.get("h2", pd.Series(False, index=R.index)).astype(bool)
    bad1 = has1 & (p1.isna() | (p1 >= 6)); bad2 = has2 & (p2.isna() | (p2 >= 6))
    f["p1good"] = (has1 & (p1 <= 2)).astype(float); f["p1bad"] = bad1.astype(float); f["p12bad"] = (bad1 & bad2).astype(float)
    if os.environ.get("SIM_NOFORM"):          # 比べるため：調子を使わない版
        f[FORM] = 0.0
    return f


def _rel(line, pos, multi, a, b):
    """b は a と同じラインの直後か・直前か・同じラインのほかか"""
    if not (multi[a] and multi[b] and line[a] == line[b]):
        return 0, 0, 0
    d = pos[b] - pos[a]
    return int(d == 1), int(d == -1), int(abs(d) > 1)


def candidates(k, L, cars, pos, multi):
    """勝ち方 k・主導権ライン L のときの1着の候補"""
    inl = [c for c in cars if c in L]
    if k == "nige":
        return [L[0]]
    if k == "bante":
        return L[1:] if len(L) > 1 else [L[0]]
    out = [c for c in cars if c not in L]
    return out or cars


def dataset():
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "style", "score", "s_cnt", "back_cnt", "nige", "makuri", "sashi", "mark",
                                 "win_rate", "san_rate", "line_id", "line_pos", "line_size", "tactic"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    E = E.rename(columns={"s_cnt": "s", "back_cnt": "b", "win_rate": "win", "san_rate": "san", "line_pos": "pos", "line_size": "lsize", "line_id": "line"})
    F["rank"] = _num(F["rank"]); F["B"] = F.sb.fillna("").astype(str).str.contains("B")
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id")
    # 直近の調子：同じ選手の前走・前々走の着（落車・失格などは着なし＝悪い扱い）
    from .ridermkt import key
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    X = X.sort_values(["k", "date", "race_id"])
    g = X.groupby("k")["rank"]
    X["p1"], X["p2"] = g.shift(1), g.shift(2)
    X["h1"] = X.groupby("k").cumcount() >= 1; X["h2"] = X.groupby("k").cumcount() >= 2
    X = X[X.pos.notna()]
    X = X[X.groupby("race_id").tactic.transform(lambda s: s.notna().any())]
    return X


def race_rows(R):
    """1レース → (主導権ライン, 勝ち方, 1着・2着・3着, 選手の情報)。主導権・着順が決まらないレースは None"""
    R = R.sort_values("car")
    cars = [int(c) for c in R.car]
    rk = dict(zip(cars, R["rank"]))
    fin = sorted([c for c in cars if rk[c] in (1, 2, 3)], key=lambda c: rk[c])
    if len(fin) != 3 or [rk[c] for c in fin] != [1, 2, 3]:
        return None
    bb = [int(c) for c in R.car[R.B]]
    if len(bb) != 1:
        return None
    line = dict(zip(cars, R.line.fillna(-1))); pos = dict(zip(cars, _num(R.pos).fillna(1).astype(int)))
    multi = dict(zip(cars, _num(R.lsize).fillna(1) > 1))
    br = bb[0]
    L = sorted([c for c in cars if multi[br] and line[c] == line[br]] or [br], key=lambda c: pos[c])
    w = fin[0]; kim = R.kimarite[R.car == w].iloc[0]
    k = "nige" if w == br else "bante" if w in L else "makuri" if kim == "捲" else "sashi"
    if k == "nige" and w != L[0]:
        k = "bante"            # 番手が主導権（番手捲り）で逃げ切り → 番手扱い
    return dict(L=L, k=k, fin=fin, cars=cars, line=line, pos=pos, multi=multi)


def stage_rows(info, F, stage):
    """stage 1/2/3 の候補行：特徴（基本＋関係）と選ばれたか"""
    L, k, fin, cars = info["L"], info["k"], info["fin"], info["cars"]
    line, pos, multi = info["line"], info["pos"], info["multi"]
    if stage == 1:
        cand = candidates(k, L, cars, pos, multi); y = fin[0]
    elif stage == 2:
        cand = [c for c in cars if c != fin[0]]; y = fin[1]
    else:
        cand = [c for c in cars if c not in fin[:2]]; y = fin[2]
    if y not in cand or len(cand) < 2:
        return None
    rows = []
    for c in cand:
        b = F.loc[c].tolist()
        ctx = [int(c in L), int(c == L[0])]
        if stage >= 2:
            ctx += list(_rel(line, pos, multi, fin[0], c))
        if stage == 3:
            ctx += list(_rel(line, pos, multi, fin[1], c))
        rows.append(b + ctx)
    return np.array(rows, np.float32), cand.index(y)


def fit(groups, lam=1.0):
    from scipy.optimize import minimize
    X = np.concatenate([g[0] for g in groups]); sizes = np.array([len(g[0]) for g in groups])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]); widx = starts + np.array([g[1] for g in groups])

    def nll(w):
        z = X @ w; m = np.maximum.reduceat(z, starts); z = z - np.repeat(m, sizes); e = np.exp(z); Z = np.add.reduceat(e, starts)
        p = e / np.repeat(Z, sizes)
        return -(z[widx] - np.log(Z)).sum() + lam * (w ** 2).sum(), -(X[widx].sum(0) - (p[:, None] * X).sum(0)) + 2 * lam * w
    return minimize(nll, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def score(groups, w):
    """平均の対数確率"""
    s = 0.0
    for X, y in groups:
        z = X @ w; z = z - z.max(); s += z[y] - np.log(np.exp(z).sum())
    return s / max(len(groups), 1)


def build(log=print):
    X = dataset()
    ds = sorted(X.date.astype(str).unique()); cut = ds[2 * len(ds) // 3]
    infos = {}
    for rid, R in X.groupby("race_id"):
        inf = race_rows(R)
        if inf:
            Rs = R.sort_values("car").set_index(R.sort_values("car").car.astype(int))
            inf["F"] = rider_feats(Rs.rename(columns={}))
            inf["date"] = str(R.date.iloc[0]); infos[rid] = inf
    log(f"シミュレーター：{len(infos)}レース（確認は {cut}〜）")
    W, chk = {}, {}
    names = {1: BASE + FORM + CTX1, 2: BASE + FORM + CTX2, 3: BASE + FORM + CTX3}
    for st in (1, 2, 3):
        for k in KS:
            tr, te = [], []
            for rid, inf in infos.items():
                if inf["k"] != k:
                    continue
                g = stage_rows(inf, inf["F"], st)
                if g is None:
                    continue
                (tr if inf["date"] < cut else te).append(g)
            if st == 1 and k == "nige":
                continue
            w = fit(tr)
            # 比べる相手：均等
            u = float(np.mean([-np.log(len(g[0])) for g in te]))
            chk[f"{st}_{k}"] = dict(n=len(te), ll=round(score(te, w), 4), ll_uniform=round(u, 4))
            log(f"  {st}着 {k:6s} 学習{len(tr)} 確認{len(te)} 平均対数確率 {score(te, w):.4f}（均等 {u:.4f}）")
            W[f"{st}_{k}"] = dict(zip(names[st], [round(float(v), 4) for v in w]))
    # 全期間で学習し直して保存
    for st in (1, 2, 3):
        for k in KS:
            if st == 1 and k == "nige":
                continue
            gs = [g for inf in infos.values() if inf["k"] == k for g in [stage_rows(inf, inf["F"], st)] if g is not None]
            W[f"{st}_{k}"] = dict(zip(names[st], [round(float(v), 4) for v in fit(gs)]))
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"), period=f"{ds[0]}〜{ds[-1]}", check_from=cut,
               races=len(infos), w=W, check=chk, full=FULL)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"→ {OUT}")
    return doc, infos
