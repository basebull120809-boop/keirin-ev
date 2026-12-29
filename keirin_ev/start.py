"""スタート予想：誰が S（スタートで誘導員の後ろ）を取るか ＝ どのラインが前受け（初手で前）になるか

選手単位の条件付きロジット。正解は結果の「S」印（1レースにちょうど1人）。
特徴量：S回数（レース内の偏差・最多か・合計に占める割合・log）、B回数、競走得点、車番、
        ライン内の位置（先頭・番手・3番手以降・単騎）、ラインの人数、ライン内でS最多か、ラインのS合計、
        ライン先頭のB回数、記者の展開予想（先行／押え先／カマシ…）、脚質（逃／両）、コメント（前受け系・後ろ攻め系）
検証（2026-07-16〜 約9,800レース、学習に使っていない期間）：
        S を取る選手の的中 54%（S回数最多の選手を選ぶだけだと 42%）、前受けラインの的中 64%
初手の並び全体（2番目以降のラインの位置）は結果に記録がないので予想しない

2026-12-30 改良：選手ごとの「過去のS実績」を足し、LightGBM の順位学習（レース単位）に替えた（models/start_rank.txt）。
  足した特徴量：直前の出走でSを取ったか、直近10走・30走のS率、今回の位置（単騎・先頭・番手）でのS率、
  ラインの中で一番高いS率、頭数・ライン数・先行型の数
  検証（2026-08-08〜 9,980R、学習に使っていない期間）：S 的中 54.7%→58.3%、前受けライン 64.8%→67.4%
  選手のS実績は models/start_hist.json（選手ごとに直近30走の [位置, Sを取ったか]）。無ければ前のモデルで予想する
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PATH = "models/start.json"
RANK_PATH = "models/start_rank.txt"
HIST_PATH = "models/start_hist.json"
HIST_FEATS = ["s_prev1", "z_s_r10", "z_s_r30", "r10_top", "z_line_r10", "line_prev1", "z_sr_now", "sr_now", "sr_now_top",
              "z_line_sr", "n_r", "n_lines", "n_sen", "s_cnt", "back_cnt"]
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
    RK = _rank_model() if {"name", "pref", "term"} <= set(ent.columns) else False
    if RK:
        try:
            bst, H, tau, X = RK
            F["k"] = [_key(a, b, c) for a, b, c in zip(ent["name"], ent["pref"], ent["term"])]
            F = _hist_feats(F, H)
            F = F.assign(p=_softmax(bst.predict(F[X]), F["race_id"].values, tau))
        except Exception:
            F = F.assign(p=predict(F, model["beta"]))
    else:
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

# ---- 2026-12-30 改良：過去のS実績 + 順位学習 ----
def _key(name, pref, term):
    return f"{name}|{str(pref).replace('　', '').strip()}|{term}"


def _role(F):
    return np.select([F["is_single"] == 1, F["is_head"] == 1, F["is_2nd"] == 1], ["単", "先", "番"], "3")


def _hist_feats(F, H):
    """F（features の結果に k 列）に、選手のS実績 H {k: [[役割, 0/1], ...]（古い順）} から特徴量を足す"""
    role = _role(F)
    v = {c: [] for c in ["s_prev1", "s_r10", "s_r30", "sr_単", "sr_先", "sr_番"]}
    for k in F["k"]:
        h = H.get(k) or []
        ys = [y for _, y in h]
        v["s_prev1"].append(float(ys[-1]) if ys else 0.0)
        v["s_r10"].append(float(np.mean(ys[-10:])) if ys else 0.0)
        v["s_r30"].append(float(np.mean(ys[-30:])) if ys else 0.0)
        for r in ["単", "先", "番"]:
            yr = [y for rr, y in h if rr == r]
            v["sr_" + r].append((sum(yr) + 0.1) / (len(yr) + 1))
    for c, a in v.items():
        F[c] = a
    return _more(F, role)


def _more(F, role):
    F["sr_now"] = np.select([role == "単", role == "先", role == "番"], [F["sr_単"], F["sr_先"], F["sr_番"]], 0.05)
    g = F.groupby("race_id")
    F["z_s_r10"] = _z(g, "s_r10"); F["z_s_r30"] = _z(g, "s_r30")
    F["r10_top"] = (g["s_r10"].rank(ascending=False, method="min") == 1).astype(float)
    F["z_sr_now"] = _z(g, "sr_now"); F["sr_now_top"] = (g["sr_now"].rank(ascending=False, method="min") == 1).astype(float)
    gl = F.groupby(["race_id", "lkey"])
    F["line_r10_max"] = gl["s_r10"].transform("max"); F["line_prev1"] = gl["s_prev1"].transform("max")
    F["line_sr_max"] = gl["sr_now"].transform("max")
    g = F.groupby("race_id")
    F["z_line_r10"] = _z(g, "line_r10_max"); F["z_line_sr"] = _z(g, "line_sr_max")
    F["n_r"] = g["car"].transform("size"); F["n_lines"] = g["lkey"].transform("nunique")
    F["n_sen"] = g["t_先行"].transform("sum") + g["t_押え先"].transform("sum")
    return F


def _data_hist():
    """学習用：選手ごとに「そのレースより前」のS実績を数えた特徴量つきのデータと、最新のS実績表"""
    from . import store
    E = []
    for d in store.collected_dates():
        e, f = store.read(d, "entries"), store.read(d, "finish")
        if e.empty or f.empty or "sb" not in f:
            continue
        f = f[["race_id", "car", "sb"]].assign(race_id=f["race_id"].astype(str))
        E.append(e.assign(race_id=e["race_id"].astype(str)).merge(f, on=["race_id", "car"], how="left"))
    e = pd.concat(E, ignore_index=True).drop_duplicates(["race_id", "car"])
    e["y"] = e["sb"].fillna("").astype(str).str.contains("S")
    e["k"] = [_key(a, b, c) for a, b, c in zip(e["name"], e["pref"], e["term"])]
    F = features(e)
    F["k"] = e["k"].values; F["y"] = e["y"].values
    role = _role(F)
    F["role"] = role
    F = F.sort_values(["k", "race_id"]).reset_index(drop=True)
    gy = F.groupby("k")["y"]
    F["s_prev1"] = gy.shift(1).fillna(0).astype(float)
    F["s_r10"] = gy.transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean()).fillna(0)
    F["s_r30"] = gy.transform(lambda x: x.shift(1).rolling(30, min_periods=1).mean()).fillna(0)
    for r in ["単", "先", "番"]:
        m = (F["role"] == r).astype(float); yy = F["y"].astype(float) * m
        F["sr_" + r] = (yy.groupby(F["k"]).cumsum() - yy + 0.1) / (m.groupby(F["k"]).cumsum() - m + 1)
    H = {k: [[r, int(y)] for r, y in zip(g["role"], g["y"])][-30:] for k, g in F.groupby("k")}
    F = _more(F, F["role"].values)
    F = F[F.groupby("race_id")["y"].transform("sum") == 1]
    return F.sort_values(["race_id", "car"]).reset_index(drop=True), H


def _ranker():
    import lightgbm as lgb
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=.03, num_leaves=31, min_child_samples=50,
                          subsample=.8, subsample_freq=1, colsample_bytree=.8, verbose=-1)


def _softmax(s, rid, tau):
    s = np.asarray(s) / tau
    s = s - pd.Series(s).groupby(rid).transform("max").values
    z = np.exp(s)
    return z / pd.Series(z).groupby(rid).transform("sum").values


def train_rank(log=print):
    """過去のS実績つきの順位学習モデル → models/start_rank.txt・start_hist.json、検証は models/start.json の oos_rank"""
    F, H = _data_hist()
    X = FEATURES + HIST_FEATS
    day = F["race_id"].str[2:10]; days = sorted(day.unique()); cut = days[int(len(days) * 0.8)]
    tr, te = F[day < cut], F[day >= cut].reset_index(drop=True)
    m = _ranker(); m.fit(tr[X], tr["y"].astype(int), group=tr.groupby("race_id", sort=False).size().values)
    s = m.predict(te[X])
    taus = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5]
    nll = [(-np.log(_softmax(s, te["race_id"].values, t)[te["y"].values].clip(1e-9)).mean(), t) for t in taus]
    tau = min(nll)[1]
    te = te.assign(p=_softmax(s, te["race_id"].values, tau))
    top = te.loc[te.groupby("race_id")["p"].idxmax()]
    ln = te.groupby(["race_id", "lkey"]).agg(p=("p", "sum"), y=("y", "any")).reset_index()
    lt = ln.loc[ln.groupby("race_id")["p"].idxmax()]
    oos = dict(cut=cut, races=int(te["race_id"].nunique()), rider=round(float(top["y"].mean()), 4), line=round(float(lt["y"].mean()), 4), tau=tau)
    m = _ranker(); m.fit(F[X], F["y"].astype(int), group=F.groupby("race_id", sort=False).size().values)
    Path(RANK_PATH).parent.mkdir(parents=True, exist_ok=True)
    m.booster_.save_model(RANK_PATH)
    Path(HIST_PATH).write_text(json.dumps(dict(updated=str(day.max()), riders=H), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    try:
        d = json.loads(Path(PATH).read_text(encoding="utf-8")); d["oos_rank"] = oos; d["rank_features"] = X
        Path(PATH).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass
    log(f"スタート予想（順位学習）検証（{cut}〜 {oos['races']}R）S的中 {oos['rider']:.1%} 前受けライン的中 {oos['line']:.1%} 温度 {tau}")
    return oos


_RANK = None


def _rank_model():
    global _RANK
    if _RANK is None:
        import lightgbm as lgb
        try:
            d = json.loads(Path(PATH).read_text(encoding="utf-8"))
            _RANK = (lgb.Booster(model_file=RANK_PATH), json.loads(Path(HIST_PATH).read_text(encoding="utf-8"))["riders"],
                     d.get("oos_rank", {}).get("tau", 0.6), d.get("rank_features", FEATURES + HIST_FEATS))
        except Exception:
            _RANK = False
    return _RANK


def refresh_hist(log=print):
    """選手のS実績表（models/start_hist.json）だけ最新にする（毎日。モデルの学習はしない）"""
    F, H = _data_hist()
    Path(HIST_PATH).write_text(json.dumps(dict(updated=str(F["race_id"].str[2:10].max()), riders=H), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"スタート予想：選手のS実績 {len(H)}人 → {HIST_PATH}")
