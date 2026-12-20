"""EV BANK 独自データ：展開シナリオ（どのラインが主導権を取り、どう決まるか）。場の特性（venue_table）も使う

過去の確定データ（出走表・記者の並びと展開予想の戦法・着順・B・決まり手）から、2つのモデルを学習する。

  ① 主導権モデル：最終バックを先頭で通過する（B を取る）のはどのラインか（ラインごとの確率。レース内で合計1）
  ② 決着モデル ：主導権ラインが決まったとき、勝ち方は次のどれか
        nige  … 主導権を取った選手がそのまま1着（逃げ切り）
        bante … 主導権ラインの後ろ（番手・3番手）が1着（番手まくり・差し）
        makuri… 別のラインが まくり で1着
        sashi … 別のラインが 差し・追い込み で1着

学習は期間の前2/3、確認は後ろ1/3（記者の戦法だけを使う単純な見方と比べる）。予習（yoshu）を作るときに
各レースへ tenkai を付ける：[{line, p, out:{nige,bante,makuri,sashi}, who:{nige,bante,makuri,sashi}}]
"""
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
MODEL_DIR = os.path.join(ROOT, "models")
META = os.path.join(MODEL_DIR, "tenkai_meta.json")
OUTS = ["nige", "bante", "makuri", "sashi"]
TAC = {"先行": 5, "カマシ": 5, "押え先": 4, "まくり": 3, "自在": 2, "追上": 1, "イン待": 0, "競り": 0, "追込": 0}
STY = {"逃": 3, "両": 2, "追": 1}
GR = {"GP": 6, "G1": 5, "G2": 4, "G3": 3, "F1": 2, "F2": 1, "S1": 2, "S2": 2, "A1": 1, "A2": 1, "A3": 1, "L1": 1}
_M = None
_STY = None
_MBS = None
RACE_S = {}   # race_id → {前受けのライン: {ライン: 主導権の見込み}}


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def line_table(ent, races=None):
    """出走表（1レース分でも複数でも）→ ラインごとの特徴（1行＝1ライン）"""
    e = ent.copy()
    for c in ["score", "s_cnt", "back_cnt", "nige", "makuri", "sashi", "mark", "line_id", "line_pos", "line_size"]:
        e[c] = _num(e.get(c))
    e["tac"] = e.get("tactic").map(TAC) if "tactic" in e else np.nan
    e["sty"] = e.get("style").map(STY)
    e["line_id"] = e.line_id.fillna(-1)
    hd = e[e.line_pos == 1].copy()
    nd = e[e.line_pos == 2][["race_id", "line_id", "score", "sashi", "mark", "car"]].rename(
        columns={"score": "b_score", "sashi": "b_sashi", "mark": "b_mark", "car": "b_car"})
    L = hd.merge(nd, on=["race_id", "line_id"], how="left")
    tot = e.groupby(["race_id", "line_id"]).agg(l_score=("score", "sum"), l_n=("car", "size"), cars=("car", lambda s: list(map(int, s))),
                                                 l_pos=("line_pos", lambda s: list(map(int, s))))
    L = L.join(tot, on=["race_id", "line_id"])
    L["cars"] = [list(np.array(c)[np.argsort(p)]) for c, p in zip(L.cars, L.l_pos)]
    g = L.groupby("race_id")
    L["n_lines"] = g.car.transform("size")
    L["order"] = g.line_id.rank(method="first")
    for c in ["score", "back_cnt", "s_cnt", "nige", "makuri", "tac"]:
        L[f"{c}_rk"] = g[c].rank(ascending=False, method="min")
        L[f"{c}_mx_o"] = g[c].transform(lambda s: s.sum() - s.max() if len(s) else 0)  # 置き換えは下で
    # 他ラインの最大値（自分を除く）
    for c in ["score", "back_cnt", "nige", "makuri", "tac", "l_score"]:
        mx = g[c].transform("max"); m2 = g[c].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else np.nan)
        L[f"{c}_oth"] = np.where(L[c] >= mx, m2, mx)
        L[f"{c}_d"] = L[c] - L[f"{c}_oth"]
    L["n_sen"] = g.tac.transform(lambda s: (s >= 4).sum())
    if races is not None:
        L = L.join(races.set_index("race_id")[[c for c in ["n_riders", "bank_len", "grade", "venue"] if c in races]], on="race_id")
    L["gr"] = L.get("grade").map(GR) if "grade" in L else np.nan
    L = L.drop(columns=[c for c in L.columns if c.endswith("_mx_o")])
    return L


VFEATS = ["v_nige", "v_bante", "v_makuri", "v_sashi", "v_bhead"]


FORM = ["h_bad1", "h_bb", "h_good1", "b_bad1", "b_good1", "h_bb_o", "h_good1_o"]   # 決着モデルだけに使う直近の調子（先頭・番手・他ラインの先頭）
FEATS_O = None   # 下で FEATS + FORM
STYC = ["r_tsu", "r_tat", "r_kam", "r_tak", "r_sen"]   # 先頭選手の戦い方の癖（前の期間の短評から：突っ張り・叩き・カマシ・叩かれ・先行）
STY_F = STYC + [c + "_o" for c in STYC]
STY_FILE = os.path.join(ROOT, "site", "tenkai_style.json")
_STY_PAT = dict(tsu="突張|突っ張(?!られ)", tat="叩き.*逃|叩いて|叩き先", kam="カマシ(?!不発)|カマして", tak="叩かれ|カマされ|突っ張られ", sen="先行|逃げ|逃|先制|主導権")


def style_table(upto=None, cumulative=False):
    """選手ごとの戦い方の癖（ラインの先頭で走ったレースの短評の割合。少ない人は全体へ寄せる）。
    cumulative=True：各レースの時点で、それより前のレースだけで数えた値（学習用）→ (race_id, car, r_*)"""
    from .ridermkt import key
    E = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_pos"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "reason"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date"]).drop_duplicates("race_id")
    X = E.merge(F, on=["race_id", "car"]).merge(G, on="race_id"); X["date"] = X.date.astype(str)
    if upto:
        X = X[X.date < upto]
    X["k"] = [key(a, b, c) for a, b, c in X[["name", "pref", "term"]].values]
    r = X.reason.fillna("").astype(str).str.normalize("NFKC"); head = ((X.line_pos == 1) & (r != "")).astype(float)
    X = X.assign(head=head).sort_values(["k", "date", "race_id"])
    r = X.reason.fillna("").astype(str).str.normalize("NFKC")
    out, base = {}, {}
    for c, pat in _STY_PAT.items():
        v = (r.str.contains(pat) & (X["head"] > 0)).astype(float); base[c] = float(v.sum() / max(X["head"].sum(), 1))
        if cumulative:
            cs = v.groupby(X.k).cumsum() - v; cn = X["head"].groupby(X.k).cumsum() - X["head"]
            X["r_" + c] = (cs + 10 * base[c]) / (cn + 10)
        else:
            out[c] = (v.groupby(X.k).sum(), X["head"].groupby(X.k).sum())
    if cumulative:
        return X[["race_id", "car"] + STYC]
    tab = {}
    for c, (sv, nv) in out.items():
        rr = (sv + 10 * base[c]) / (nv + 10)
        for k, v in rr.items():
            tab.setdefault(k, {})[c] = round(float(v), 4)
    n = X.groupby("k")["head"].sum()
    for k in tab:
        tab[k]["n"] = int(n.get(k, 0))
    return dict(base={c: round(v, 4) for c, v in base.items()}, riders=tab)


def add_style(L):
    g = L.groupby("race_id")
    for c in STYC:
        if c not in L:
            L[c] = np.nan
        mx = g[c].transform("max"); m2 = g[c].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else np.nan)
        L[c + "_o"] = np.where(L[c] >= mx, m2, mx)
    return L


def add_form(L, R):
    """L：ライン表、R：選手ごと（race_id, car, line_id, line_pos, p1, p2, h1, h2）→ 調子の列を足す"""
    R = R.copy()
    for c in ["p1", "p2"]:
        R[c] = _num(R.get(c))
    h1 = R.get("h1", False); h2 = R.get("h2", False)
    R["bad1"] = (h1 & (R.p1.isna() | (R.p1 >= 6))).astype(float); R["bad2"] = (h2 & (R.p2.isna() | (R.p2 >= 6))).astype(float)
    R["good1"] = (h1 & (R.p1 <= 2)).astype(float); R["bb"] = R.bad1 * R.bad2
    R["line_id"] = _num(R.line_id).fillna(-1); R["line_pos"] = _num(R.line_pos)
    H = R[R.line_pos == 1][["race_id", "line_id", "bad1", "bb", "good1"]].rename(columns={"bad1": "h_bad1", "bb": "h_bb", "good1": "h_good1"})
    B2 = R[R.line_pos == 2][["race_id", "line_id", "bad1", "good1"]].rename(columns={"bad1": "b_bad1", "good1": "b_good1"})
    L = L.drop(columns=[c for c in FORM if c in L], errors="ignore").merge(H.drop_duplicates(["race_id", "line_id"]), on=["race_id", "line_id"], how="left") \
        .merge(B2.drop_duplicates(["race_id", "line_id"]), on=["race_id", "line_id"], how="left")
    for c in ["h_bad1", "h_bb", "h_good1", "b_bad1", "b_good1"]:
        L[c] = L[c].fillna(0)
    for c in ["h_bb", "h_good1"]:
        L[c + "_o"] = L.groupby("race_id")[c].transform("sum") - L[c]
    return L


def venue_table(L):
    """場の特性：主導権ラインの決まり方の割合と、主導権を取るのが記者の戦法でいちばん前向きなラインだった割合（少ない場は全体へ寄せる）"""
    b = L[L.y_b]
    k = 100
    allr = np.bincount(b.y_o, minlength=4) / len(b)
    out = {}
    for v, g in b.groupby("venue"):
        c = np.bincount(g.y_o, minlength=4)
        out[v] = dict(zip(VFEATS[:4], map(float, (c + k * allr) / (len(g) + k))))
    t = L.assign(mx=L.groupby("race_id").tac.transform("max"))
    t = t[t.y_b]; hb = (t.tac == t.mx).groupby(t.venue).agg(["sum", "size"]); base = float((t.tac == t.mx).mean())
    for v, r in hb.iterrows():
        out.setdefault(v, {})["v_bhead"] = float((r["sum"] + k * base) / (r["size"] + k))
    return out


def add_venue(L, vt):
    for f in VFEATS:
        L[f] = L["venue"].map(lambda v: (vt.get(v) or {}).get(f, np.nan)) if "venue" in L else np.nan
    return L


FEATS = ["line_size", "order", "n_lines", "n_sen", "score", "s_cnt", "back_cnt", "nige", "makuri", "sashi", "mark", "tac", "sty",
         "b_score", "b_sashi", "b_mark", "l_score", "score_rk", "back_cnt_rk", "s_cnt_rk", "nige_rk", "makuri_rk", "tac_rk",
         "score_oth", "score_d", "back_cnt_oth", "back_cnt_d", "nige_oth", "nige_d", "makuri_oth", "makuri_d", "tac_oth", "tac_d",
         "l_score_oth", "l_score_d", "n_riders", "bank_len", "gr"] + VFEATS
FEATS_O = FEATS + FORM
FEATS_B = FEATS + STY_F   # 主導権モデル用


def _read(pattern, cols):
    out = []
    for f in sorted(glob.glob(os.path.join(DAILY, "*", "*", "*", pattern))):
        if os.path.getsize(f) < 40:
            continue
        try:
            out.append(pd.read_csv(f, usecols=lambda c: c in cols, dtype={"race_id": str}))
        except Exception:
            pass
    return pd.concat(out, ignore_index=True)


def dataset():
    E = _read("entries.csv.gz", ["race_id", "car", "name", "style", "score", "s_cnt", "back_cnt", "nige", "makuri", "sashi", "mark",
                                 "line_id", "line_pos", "line_size", "tactic"]).drop_duplicates(["race_id", "car"])
    F = _read("finish.csv.gz", ["race_id", "car", "rank", "kimarite", "sb"]).drop_duplicates(["race_id", "car"])
    G = _read("races.csv.gz", ["race_id", "date", "n_riders", "bank_len", "grade", "venue"]).drop_duplicates("race_id")
    F["B"] = F.sb.fillna("").str.contains("B")
    b = F[F.B].drop_duplicates("race_id")[["race_id", "car"]].rename(columns={"car": "b_rider"})
    w = F[F["rank"] == 1].drop_duplicates("race_id")[["race_id", "car", "kimarite"]].rename(columns={"car": "winner"})
    ok = set(b.race_id) & set(w.race_id) & set(G.race_id)
    E = E[E.race_id.isin(ok) & E.line_pos.notna()]
    E = E[E.groupby("race_id").tactic.transform(lambda s: s.notna().any())]       # 記者の展開予想があるレースだけ
    L = line_table(E, G)
    L = L.merge(b, on="race_id").merge(w, on="race_id").merge(G[["race_id", "date"]], on="race_id")
    L["y_b"] = [br in c for br, c in zip(L.b_rider, L.cars)]
    sr = F[F.sb.fillna("").astype(str).str.contains("S")].drop_duplicates("race_id").set_index("race_id").car
    L["is_s"] = [float(x in c) if pd.notna(x) else np.nan for x, c in zip(L.race_id.map(sr), L.cars)]
    L = L[L.groupby("race_id").y_b.transform("sum") == 1]
    # 決着（主導権ラインの行だけ）
    def out(r):
        if r.winner == r.b_rider:
            return 0
        if r.winner in r.cars:
            return 1
        return 2 if r.kimarite == "捲" else 3
    L["y_o"] = [out(r) if r.y_b else -1 for r in L.itertuples()]
    # 直近の調子（同じ選手の前走・前々走の着）
    from .ridermkt import key
    P = _read("entries.csv.gz", ["race_id", "car", "name", "pref", "term", "line_id", "line_pos"]).drop_duplicates(["race_id", "car"])
    P = P.merge(F[["race_id", "car", "rank"]], on=["race_id", "car"]).merge(G[["race_id", "date"]], on="race_id")
    P["rank"] = _num(P["rank"]); P["k"] = [key(a, b, c) for a, b, c in P[["name", "pref", "term"]].values]
    P = P.sort_values(["k", "date", "race_id"]); g = P.groupby("k")["rank"]; n = P.groupby("k").cumcount()
    P["p1"], P["p2"], P["h1"], P["h2"] = g.shift(1), g.shift(2), n >= 1, n >= 2
    L = add_form(L, P[P.race_id.isin(set(L.race_id))])
    L = add_style(L.merge(style_table(cumulative=True), on=["race_id", "car"], how="left"))
    return L


def train(log=print):
    import lightgbm as lgb
    L = dataset()
    ds = sorted(L.date.unique()); cut = ds[2 * len(ds) // 3]
    tr, te = L[L.date < cut].copy(), L[L.date >= cut].copy()
    vt = venue_table(tr); tr = add_venue(tr, vt); te = add_venue(te, vt)
    pa = dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=80, feature_fraction=.8, bagging_fraction=.8,
              bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1)
    pb = dict(objective="multiclass", num_class=4, learning_rate=.05, num_leaves=31, min_data_in_leaf=80, feature_fraction=.8,
              bagging_fraction=.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=1)
    NA, NB = 400, 300
    ma = lgb.train(pa, lgb.Dataset(tr[FEATS_B], tr.y_b.astype(int)), NA)
    tb = tr[tr.y_b]; ma_te = te.copy()
    mb = lgb.train(pb, lgb.Dataset(tb[FEATS_O], tb.y_o), NB)
    # 確認：主導権
    ma_te["p"] = ma.predict(te[FEATS_B]); ma_te["p"] /= ma_te.groupby("race_id").p.transform("sum")
    top = ma_te.loc[ma_te.groupby("race_id").p.idxmax()]
    acc = float(top.y_b.mean())
    ll = float(-np.log(ma_te[ma_te.y_b].p.clip(1e-6)).mean())
    # 比べる相手：記者の戦法がいちばん前向き（先行・カマシ＞押え先＞まくり…）のライン。同点は等分
    bt = te.copy(); bt["s"] = bt.tac.fillna(0)
    bt["mx"] = bt.groupby("race_id").s.transform("max"); bt["q"] = (bt.s == bt.mx).astype(float)
    bt["q"] /= bt.groupby("race_id").q.transform("sum")
    acc_b = float(bt[bt.y_b].q.mean())
    # 確認：決着
    eb = te[te.y_b]; pr = mb.predict(eb[FEATS_O])
    ll_o = float(-np.log(pr[np.arange(len(eb)), eb.y_o.values].clip(1e-6)).mean())
    fr = np.bincount(tb.y_o, minlength=4) / len(tb)
    ll_o0 = float(-np.log(fr[eb.y_o.values]).mean())
    # 確率の当てはまり（主導権：予測を10段に分けて実際の割合）
    ma_te["bin"] = pd.cut(ma_te.p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0])
    cal = ma_te.groupby("bin", observed=True).agg(p=("p", "mean"), y=("y_b", "mean"), n=("p", "size")).round(3)
    # 全期間で学習し直して保存（場の特性も全期間で）
    vt = venue_table(L); L = add_venue(L, vt)
    with open(os.path.join(MODEL_DIR, "tenkai_venue.json"), "w", encoding="utf-8") as fp:
        json.dump(vt, fp, ensure_ascii=False)
    ma = lgb.train(pa, lgb.Dataset(L[FEATS_B], L.y_b.astype(int)), NA)
    Ls = L[L.groupby("race_id").is_s.transform("sum") == 1]
    lgb.train(pa, lgb.Dataset(Ls[FEATS_B + ["is_s"]], Ls.y_b.astype(int)), NA).save_model(os.path.join(MODEL_DIR, "tenkai_bs.txt"))
    with open(STY_FILE, "w", encoding="utf-8") as fp:
        json.dump(style_table(), fp, ensure_ascii=False, separators=(",", ":"))
    lb = L[L.y_b]; mb = lgb.train(pb, lgb.Dataset(lb[FEATS_O], lb.y_o), NB)
    os.makedirs(MODEL_DIR, exist_ok=True)
    ma.save_model(os.path.join(MODEL_DIR, "tenkai_b.txt")); mb.save_model(os.path.join(MODEL_DIR, "tenkai_o.txt"))
    meta = dict(trained=str(ds[-1]), period=f"{ds[0]}〜{ds[-1]}", check_period=f"{cut}〜{ds[-1]}", races=int(L.race_id.nunique()),
                check=dict(races=int(te.race_id.nunique()), top_acc=round(acc, 3), base_acc=round(acc_b, 3), logloss=round(ll, 3),
                           out_logloss=round(ll_o, 3), out_logloss_base=round(ll_o0, 3),
                           calib=[[float(r.p), float(r.y), int(r.n)] for r in cal.itertuples()]),
                out_rate={k: round(float(v), 3) for k, v in zip(OUTS, fr)})
    with open(META, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False)
    log(f"展開シナリオ：{meta['races']}レース（{meta['period']}）確認 {meta['check_period']} {meta['check']['races']}レース")
    log(f"  主導権ラインの的中（いちばん高いライン）{acc:.1%}（記者の戦法だけ {acc_b:.1%}）")
    log(f"  決着の見込み 対数損失 {ll_o:.3f}（全体の割合だけ {ll_o0:.3f}。小さいほど良い）")
    log("  主導権の確率の当てはまり：" + " ".join(f"{r.p:.2f}→{r.y:.2f}({r.n})" for r in cal.itertuples()))
    return meta


def _models():
    global _M
    if _M is None:
        import lightgbm as lgb
        vf = os.path.join(MODEL_DIR, "tenkai_venue.json")
        _M = (lgb.Booster(model_file=os.path.join(MODEL_DIR, "tenkai_b.txt")), lgb.Booster(model_file=os.path.join(MODEL_DIR, "tenkai_o.txt")),
              json.load(open(META, encoding="utf-8")), json.load(open(vf, encoding="utf-8")) if os.path.exists(vf) else {})
    return _M


def race(ent, race_info):
    """1レースの出走表（並び・記者の戦法つき）→ 展開シナリオ。並びが無ければ None"""
    if ent.line_pos.isna().all() or ("tactic" in ent and ent.tactic.isna().all()):
        return None
    ma, mb, _, vt = _models()
    e = ent.copy(); e["race_id"] = e["race_id"].astype(str)
    L = line_table(e, race_info)
    L = add_venue(L, vt)
    for c in FEATS:
        if c not in L:
            L[c] = np.nan
    if "name" in e and os.path.exists(STY_FILE):
        global _STY
        if _STY is None:
            _STY = json.load(open(STY_FILE, encoding="utf-8"))
        from .ridermkt import key
        B0 = _STY["base"]
        for c in STYC:
            L[c] = [(_STY["riders"].get(key(nm, pf, tm)) or {}).get(c[2:], B0[c[2:]]) for nm, pf, tm in
                    zip(L["car"].map(dict(zip(e.car, e.name))), L["car"].map(dict(zip(e.car, e.get("pref", [None] * len(e))))), L["car"].map(dict(zip(e.car, e.get("term", [None] * len(e))))))]
    L = add_style(L)
    p = ma.predict(L[FEATS_B]); p = p / p.sum()
    global _MBS
    if _MBS is None and os.path.exists(os.path.join(MODEL_DIR, "tenkai_bs.txt")):
        import lightgbm as lgb
        _MBS = lgb.Booster(model_file=os.path.join(MODEL_DIR, "tenkai_bs.txt"))
    ps = {}
    if _MBS is not None:
        for j in range(len(L)):
            L["is_s"] = (np.arange(len(L)) == j).astype(float); q = _MBS.predict(L[FEATS_B + ["is_s"]]); q = q / q.sum()
            ps["-".join(str(int(c)) for c in L.cars.iloc[j])] = {"-".join(str(int(c)) for c in cs): round(float(v), 3) for cs, v in zip(L.cars, q)}
    RACE_S[str(e.race_id.iloc[0])] = ps
    L = add_form(L, e) if "p1" in e else L
    for c in FORM:
        if c not in L:
            L[c] = 0.0
    po = mb.predict(L[FEATS_O])
    E = e.set_index("car")
    out = []
    for i, r in enumerate(L.itertuples()):
        cars = [int(c) for c in r.cars]
        oth = L[L.line_id != r.line_id]
        # 誰が勝つか：逃げ＝先頭、番手＝2番目、まくり＝他ラインでまくり回数の多い先頭、差し＝他ラインの番手で差し回数の多い選手
        mk = oth.sort_values(["makuri", "score"], ascending=False)
        sa = e[(e.car.astype(int).isin([c for cs in oth.cars for c in cs])) & (_num(e.line_pos) >= 2)].copy()
        sa["k"] = _num(sa.sashi).fillna(0) + _num(sa.mark).fillna(0) * .5
        sa = sa.sort_values(["k", "score"], ascending=False)
        who = dict(nige=cars[0], bante=cars[1] if len(cars) > 1 else None,
                   makuri=int(mk.car.iloc[0]) if len(mk) else None, sashi=int(sa.car.iloc[0]) if len(sa) else None)
        out.append(dict(line=cars, p=round(float(p[i]), 3), out={k: round(float(v), 3) for k, v in zip(OUTS, po[i])}, who=who))
    return sorted(out, key=lambda x: -x["p"])


def _form_of(x):
    """予習の選手の近走（hist：古い順）→ 前走・前々走の着（落車などは着なし）"""
    h = x.get("hist") or []
    def rk(z):
        try:
            return float(str(z.get("r", "")).replace("着", ""))
        except ValueError:
            return float("nan")
    return dict(p1=rk(h[-1]) if len(h) >= 1 else float("nan"), p2=rk(h[-2]) if len(h) >= 2 else float("nan"), h1=len(h) >= 1, h2=len(h) >= 2)


def from_json(r):
    """予習のレース（site/yoshu の1レース）→ 展開シナリオ。予習を書き出すときに使う"""
    rows = []
    for x in r["riders"]:
        rows.append(dict(race_id=str(r["race_id"]), car=x["car"], name=x.get("name"), pref=x.get("pref"), term=x.get("term"), style=x.get("style"), score=x.get("score"),
                         s_cnt=x.get("s"), back_cnt=x.get("b"), nige=x.get("nige"), makuri=x.get("makuri"), sashi=x.get("sashi"),
                         mark=x.get("mark"), line_id=x.get("line"), line_pos=x.get("pos"), line_size=x.get("lsize"), tactic=x.get("tactic"),
                         **_form_of(x)))
    ent = pd.DataFrame(rows)
    cls = pd.Series([x.get("cls") for x in r["riders"]]).dropna()
    from .kdreams import BANK
    info = pd.DataFrame([dict(race_id=str(r["race_id"]), n_riders=len(rows), bank_len=BANK.get(r.get("slug"), 400), venue=r.get("slug"),
                              grade=cls.mode().iloc[0] if len(cls) else None)])
    return race(ent, info)
