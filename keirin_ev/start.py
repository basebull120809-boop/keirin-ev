"""スタート予想：誰が S（スタートで誘導員の後ろ）を取るか ＝ どのラインが前受け（初手で前）になるか

選手単位の条件付きロジット。正解は結果の「S」印（1レースにちょうど1人）。
特徴量：S回数（レース内の偏差・最多か・合計に占める割合・log）、B回数、競走得点、車番、
        ライン内の位置（先頭・番手・3番手以降・単騎）、ラインの人数、ライン内でS最多か、ラインのS合計、
        ライン先頭のB回数、記者の展開予想（先行／押え先／カマシ…）、脚質（逃／両）、コメント（前受け系・後ろ攻め系）
検証（2026-07-16〜 約9,800レース、学習に使っていない期間）：
        S を取る選手の的中 54%（S回数最多の選手を選ぶだけだと 42%）、前受けラインの的中 64%
初手の並び全体（2番目以降のラインの位置）は結果に記録がないので予想しない
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PATH = "models/start.json"
TACTICS = ["先行", "押え先", "カマシ", "自在", "まくり", "追込", "追上", "競り"]
FEATURES = ["z_s_cnt", "s_top", "s_share", "ls_cnt", "z_back_cnt", "b_top", "z_score",
            "is_single", "is_head", "is_2nd", "is_3rd", "s_line_top", "line_s_sum_z", "z_line_head_b"] + \
           ["t_" + k for k in TACTICS] + ["st_逃", "st_両", "c_mae", "c_ushiro"] + \
           [f"car{c}" for c in range(1, 9)] + ["ls_size", "ls_size_head"]
NOTE_MIN = 0.30          # 一言解説に出す S 確率の下限（これ未満は「読みにくい」と書く）


def _z(g, c):
    sd = g[c].transform(lambda s: s.std(ddof=0)).replace(0, 1).fillna(1)
    return ((g.obj[c] - g[c].transform("mean")) / sd).fillna(0)


def features(ent):
    """出走表（1レース以上）→ 選手単位の特徴量（race_id・car・lkey 付き）"""
    e = ent.copy()
    e["race_id"] = e["race_id"].astype(str)
    for c in ["s_cnt", "back_cnt", "score", "line_pos", "line_size", "car", "line_id"]:
        e[c] = pd.to_numeric(e[c], errors="coerce") if c in e else np.nan
    e["s_cnt"] = e["s_cnt"].fillna(0)
    e["back_cnt"] = e["back_cnt"].fillna(0)
    e["score"] = e["score"].fillna(e.groupby("race_id")["score"].transform("mean")).fillna(0)
    e["line_size"] = e["line_size"].fillna(1)
    e["line_pos"] = e["line_pos"].fillna(1)
    g = e.groupby("race_id")
    for c in ["s_cnt", "back_cnt", "score"]:
        e["z_" + c] = _z(g, c)
    e["s_top"] = (g["s_cnt"].rank(ascending=False, method="min") == 1).astype(float)
    e["s_share"] = e["s_cnt"] / (g["s_cnt"].transform("sum") + 1)
    e["ls_cnt"] = np.log1p(e["s_cnt"])
    e["b_top"] = (g["back_cnt"].rank(ascending=False, method="min") == 1).astype(float)
    single = e["line_size"] <= 1
    e["is_single"] = single.astype(float)
    e["is_head"] = ((e["line_pos"] == 1) & ~single).astype(float)
    e["is_2nd"] = ((e["line_pos"] == 2) & ~single).astype(float)
    e["is_3rd"] = ((e["line_pos"] >= 3) & ~single).astype(float)
    e["lkey"] = np.where(single, "s" + e["car"].astype("Int64").astype(str), "l" + e["line_id"].astype("Int64").astype(str))
    gl = e.groupby(["race_id", "lkey"])
    e["s_line_top"] = ((gl["s_cnt"].rank(ascending=False, method="min") == 1) & (e["s_cnt"] > 0)).astype(float)
    e["line_s_sum"] = gl["s_cnt"].transform("sum")
    e["line_s_sum_z"] = _z(e.groupby("race_id"), "line_s_sum")
    hb = e[e["line_pos"] == 1].drop_duplicates(["race_id", "lkey"]).set_index(["race_id", "lkey"])["back_cnt"]
    e["line_head_b"] = pd.Series(list(zip(e["race_id"], e["lkey"])), index=e.index).map(hb).fillna(0)
    e["z_line_head_b"] = _z(e.groupby("race_id"), "line_head_b")
    t = e["tactic"].fillna("").astype(str) if "tactic" in e else pd.Series("", index=e.index)
    for k in TACTICS:
        e["t_" + k] = t.str.contains(k).astype(float)
    st = e["style"].fillna("").astype(str) if "style" in e else pd.Series("", index=e.index)
    for k in ["逃", "両"]:
        e["st_" + k] = st.str.contains(k).astype(float)
    cm = e["comment"].fillna("").astype(str) if "comment" in e else pd.Series("", index=e.index)
    e["c_mae"] = cm.str.contains("前受|前から|前々|S取|スタート|ＳＴ|前で").astype(float)
    e["c_ushiro"] = cm.str.contains("後ろから|後方から|後ろ攻め|後攻め|カマシ|中団から").astype(float)
    for c in range(1, 9):
        e[f"car{c}"] = (e["car"] == c).astype(float)
    e["ls_size"] = e["line_size"].astype(float)
    e["ls_size_head"] = e["ls_size"] * e["is_head"]
    for c in FEATURES:
        e[c] = e[c].astype(float)
    return e


def _fit(X, gi, y, l2=0.003):
    G = gi.max() + 1

    def f(b):
        u = X @ b
        m = np.full(G, -1e9); np.maximum.at(m, gi, u)
        ex = np.exp(u - m[gi]); s = np.zeros(G); np.add.at(s, gi, ex)
        lp = u - m[gi] - np.log(s[gi])
        w = np.exp(lp)[:, None] * X
        return -lp[y].sum() / G + l2 * (b ** 2).sum(), (-X[y].sum(0) + w.sum(0)) / G + 2 * l2 * b
    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def predict(F, beta):
    u = F[FEATURES].values @ np.asarray(beta)
    rid = F["race_id"].values
    u = u - pd.Series(u).groupby(rid).transform("max").values
    z = np.exp(u)
    return z / pd.Series(z).groupby(rid).transform("sum").values


def _data():
    from . import store
    E = []
    for d in store.collected_dates():
        e, f = store.read(d, "entries"), store.read(d, "finish")
        if e.empty or f.empty or "sb" not in f:
            continue
        f = f[["race_id", "car", "sb"]].assign(race_id=f["race_id"].astype(str))
        E.append(e.assign(race_id=e["race_id"].astype(str)).merge(f, on=["race_id", "car"], how="left"))
    e = pd.concat(E, ignore_index=True)
    e["y"] = e["sb"].fillna("").astype(str).str.contains("S")
    e = e[e.groupby("race_id")["y"].transform("sum") == 1]
    F = features(e)
    return F.sort_values(["race_id", "car"]).reset_index(drop=True)


def train(path=PATH, log=print):
    F = _data()
    day = F["race_id"].str[2:10]
    days = sorted(day.unique())
    cut = days[int(len(days) * 0.8)]
    tr, te = F[day < cut], F[day >= cut].reset_index(drop=True)
    _, gtr = np.unique(tr["race_id"], return_inverse=True)
    b = _fit(tr[FEATURES].values, gtr, tr["y"].values)
    te = te.assign(p=predict(te, b))
    top = te.loc[te.groupby("race_id")["p"].idxmax()]
    base = te.loc[te.groupby("race_id")["s_cnt"].idxmax()]
    ln = te.groupby(["race_id", "lkey"]).agg(p=("p", "sum"), y=("y", "any")).reset_index()
    lt = ln.loc[ln.groupby("race_id")["p"].idxmax()]
    oos = dict(cut=cut, races=int(te["race_id"].nunique()), rider=round(float(top["y"].mean()), 4),
               s_max=round(float(base["y"].mean()), 4), line=round(float(lt["y"].mean()), 4))
    _, gi = np.unique(F["race_id"], return_inverse=True)
    beta = _fit(F[FEATURES].values, gi, F["y"].values)
    d = dict(features=FEATURES, beta=list(map(float, beta)), n_races=int(F["race_id"].nunique()), oos=oos,
             trained_at=f"{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"スタート予想 学習 {d['n_races']}レース  検証期間（{cut}〜 {oos['races']}R）S的中 {oos['rider']:.1%}"
        f"（S回数最多 {oos['s_max']:.1%}）前受けライン的中 {oos['line']:.1%}")
    return d


def load(path=PATH):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d["features"] != FEATURES:
        raise ValueError("スタート予想の特徴量が変わっています。python main.py start で学習し直してください")
    return d


def race_start(ent, model=None):
    """1レース分：選手ごとの S 確率と前受けライン。{"riders": [(car, p)...], "lines": [(cars, p)...]}"""
    model = model or load()
    F = features(ent.assign(race_id=ent["race_id"] if "race_id" in ent else "r"))
    F = F.assign(p=predict(F, model["beta"]))
    riders = sorted(((int(r.car), float(r.p)) for r in F.itertuples()), key=lambda x: -x[1])
    L = []
    for _, g in F.groupby("lkey"):
        g = g.sort_values("line_pos")
        L.append(([int(c) for c in g["car"]], float(g["p"].sum())))
    return dict(riders=riders, lines=sorted(L, key=lambda x: -x[1]))


def race_note(ent, model=None):
    """一言解説：「S予想：1 ◯◯ 45%（次点 2 ◯◯ 22%）→ 前受け 1-6 ライン 58%」"""
    r = race_start(ent, model)
    nm = dict(zip(pd.to_numeric(ent["car"]).astype(int), ent["name"])) if "name" in ent else {}
    (c1, p1), (c2, p2) = r["riders"][0], r["riders"][1]
    cars, lp = r["lines"][0]
    head = f"S（スタート）予想：{c1} {nm.get(c1, '')} {p1:.0%}（次点 {c2} {nm.get(c2, '')} {p2:.0%}）"
    if p1 < NOTE_MIN:
        head += "＝読みにくい"
    line = f"単騎 {cars[0]}" if len(cars) == 1 else f"{'-'.join(map(str, cars))} ライン"
    return f"{head} → 前受けは {line}（{lp:.0%}）"
