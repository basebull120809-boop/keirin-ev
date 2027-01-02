"""独自の視点の解説データ（サイトの「解説」と、レースごとの一言解説）

すべて「実際の結果」と「市場（オッズ）の評価」の差で見る。
市場の評価は3連単オッズから逆算した確率（1着確率・3着内確率）。
"""
import numpy as np
import pandas as pd
from . import store

POS_ORDER = ["先頭", "番手", "3番手", "4番手以降", "単騎"]


def position(line_pos, line_size):
    if line_size is None or line_size != line_size or line_size <= 1:
        return "単騎"
    return {1: "先頭", 2: "番手", 3: "3番手"}.get(int(line_pos), "4番手以降")


def market_marginals(odds):
    """3連単オッズ → 各選手の 市場1着確率・市場3着内確率"""
    o = odds.copy()
    o["q"] = (1 / o["odds"]) / (1 / o["odds"]).groupby(o["race_id"]).transform("sum")
    cs = o["combo"].str.split("-", expand=True).astype(int)
    w = o.assign(car=cs[0]).groupby(["race_id", "car"])["q"].sum().rename("mkt_win")
    t = pd.concat([o.assign(car=cs[i])[["race_id", "car", "q"]] for i in range(3)])
    t = t.groupby(["race_id", "car"])["q"].sum().rename("mkt_top3")
    return pd.concat([w, t], axis=1).fillna(0).reset_index()


def load_all():
    E, R, O, F, H = [], [], [], [], []
    for d in store.collected_dates():
        E.append(store.read(d, "entries").assign(date=d))
        R.append(store.read(d, "results")); O.append(store.read(d, "odds_trifecta"))
        F.append(store.read(d, "finish")); H.append(store.read(d, "history"))
    cat = lambda x: pd.concat([y for y in x if len(y)], ignore_index=True) if any(len(y) for y in x) else pd.DataFrame()
    return cat(E), cat(R), cat(O), cat(F), cat(H)


def rider_table():
    e, r, o, f, h = load_all()
    if e.empty or r.empty:
        return None
    e = e[e["class"] != "L1"]
    x = e.merge(r[["race_id", "first", "second", "third"]], on="race_id")
    x = x.merge(market_marginals(o), on=["race_id", "car"], how="left")
    x["win"] = x["car"] == x["first"]
    x["top3"] = x["car"].isin([]) | (x["car"] == x["first"]) | (x["car"] == x["second"]) | (x["car"] == x["third"])
    x["位置"] = [position(p, z) for p, z in zip(x["line_pos"], x["line_size"])]
    x["rider"] = x["name"].astype(str) + "|" + x["pref"].astype(str) + "|" + x["term"].astype(str)
    return x


def position_stats(x):
    g = x.groupby("位置").agg(n=("car", "size"), win=("win", "mean"), mkt_win=("mkt_win", "mean"),
                              top3=("top3", "mean"), mkt_top3=("mkt_top3", "mean")).reindex(POS_ORDER).dropna()
    # 差の標準誤差（ざっくり：二項分布）
    g["se_top3"] = np.sqrt(g["top3"] * (1 - g["top3"]) / g["n"])
    g["se_win"] = np.sqrt(g["win"] * (1 - g["win"]) / g["n"])
    return [dict(pos=k, n=int(v.n), win=v.win, mkt_win=v.mkt_win, top3=v.top3, mkt_top3=v.mkt_top3,
                 se_top3=v.se_top3, se_win=v.se_win) for k, v in g.iterrows()]


def banate_ranking(x, min_n=3, k=8, top=10):
    """番手巧者：番手のときの3着内が、市場の評価をどれだけ上回ったか（回数で縮めた値）"""
    b = x[x["位置"] == "番手"]
    g = b.groupby("rider").agg(n=("car", "size"), top3=("top3", "sum"), exp=("mkt_top3", "sum"),
                               score=("score", "last"), cls=("class", "last"))
    g = g[g["n"] >= min_n]
    g["plus"] = (g["top3"] - g["exp"]) / (g["n"] + k)     # 1走あたりの上積み（少ない回数は0に寄せる）
    g = g.sort_values("plus", ascending=False).head(top)
    out = []
    for rid, v in g.iterrows():
        name, pref, term = rid.split("|")
        out.append(dict(name=name, pref=pref, term=term.replace(".0", ""), cls=v.cls, n=int(v.n),
                        top3=int(v.top3), exp=round(float(v.exp), 2), plus=float(v.plus)))
    return out


def agari_index(history, race_id_cars=None, last_n=6):
    """直近の上がりタイム（最後の200m）の平均。小さいほど脚がある"""
    if history is None or history.empty:
        return pd.DataFrame(columns=["race_id", "car", "agari_avg", "agari_n"])
    h = history.dropna(subset=["agari"]).sort_values("date")
    h = h[(h["agari"] > 8) & (h["agari"] < 16)]
    g = h.groupby(["race_id", "car"]).tail(last_n).groupby(["race_id", "car"])["agari"]
    return pd.DataFrame({"agari_avg": g.mean(), "agari_n": g.size()}).reset_index()


def agari_stats(x, h):
    """上がり順位（レース内で上がり平均が速い順）別の成績と市場評価"""
    a = agari_index(h)
    if a.empty:
        return None
    y = x.merge(a, on=["race_id", "car"])
    if y.empty:
        return None
    y["agari_rank"] = y.groupby("race_id")["agari_avg"].rank(method="first")
    y["band"] = pd.cut(y["agari_rank"], [0, 1, 2, 3, 9], labels=["最速", "2位", "3位", "4位以下"])
    g = y.groupby("band", observed=True).agg(n=("car", "size"), win=("win", "mean"), mkt_win=("mkt_win", "mean"),
                                             top3=("top3", "mean"), mkt_top3=("mkt_top3", "mean"))
    return [dict(band=str(k), n=int(v.n), win=v.win, mkt_win=v.mkt_win, top3=v.top3, mkt_top3=v.mkt_top3)
            for k, v in g.iterrows()]


def build():
    x = rider_table()
    if x is None:
        return None
    _, _, _, _, h = load_all()
    return dict(n_races=int(x["race_id"].nunique()), n_entries=int(len(x)),
                period=f"{x['date'].min()}〜{x['date'].max()}",
                position=position_stats(x), banate=banate_ranking(x), agari=agari_stats(x, h))


# ---------- レースごとの一言解説（当日運用で使う） ----------
def race_notes(P, T, ent, his, odds, date=None, venue=None):
    """P: このレースの3連単確率(504,)  T: RaceTensor(1レース)  ent: 出走表  his: 前場所までの成績"""
    from .model import COMBOS, MAXN
    notes = []
    cars = T.cars[0]
    k = int(T.mask[0].sum())
    p1 = np.zeros(MAXN); p3 = np.zeros(MAXN)
    for n, (i, j, l) in enumerate(COMBOS):
        if P[n] > 0:
            p1[i] += P[n]; p3[i] += P[n]; p3[j] += P[n]; p3[l] += P[n]
    m = market_marginals(odds)
    mk = m.set_index("car")
    e = ent.set_index("car")
    # ラインの1着確率
    lines = {}
    for idx in range(k):
        c = int(cars[idx]); lid = e.loc[c, "line_id"]
        lines.setdefault(lid, []).append((e.loc[c, "line_pos"], c, p1[idx]))
    lp = sorted([(sum(v[2] for v in vs), [v[1] for v in sorted(vs)]) for vs in lines.values()], reverse=True)
    line_probs = [dict(cars=c, p=float(p)) for p, c in lp]
    if lp:
        notes.append(f"1着が出るライン：{'-'.join(map(str, lp[0][1]))} が {lp[0][0]:.0%}")
    # 番手の評価差
    for idx in range(k):
        c = int(cars[idx])
        if position(e.loc[c, "line_pos"], e.loc[c, "line_size"]) == "番手" and c in mk.index:
            d = p3[idx] - mk.loc[c, "mkt_top3"]
            if d >= 0.05:
                notes.append(f"番手 {c} {e.loc[c, 'name']}：3着内 {p3[idx]:.0%}（市場 {mk.loc[c, 'mkt_top3']:.0%}）で過小評価")
    # 上がり最速
    a = agari_index(his)
    if len(a) >= 2:
        a = a.sort_values("agari_avg")
        c = int(a.iloc[0]["car"]); gap = a.iloc[1]["agari_avg"] - a.iloc[0]["agari_avg"]
        notes.append(f"上がり最速：{c} {e.loc[c, 'name'] if c in e.index else ''}（直近平均 {a.iloc[0]['agari_avg']:.1f}秒、2位と{gap:.1f}秒差）")
    # いろんな視点（S・B・番手巧者・調子・地元）
    try:
        notes += view_notes(ent, his, date, venue, p1, p3, cars, k)
    except Exception as ex:
        print("視点の解説失敗:", ex, flush=True)
    # 単騎の過大評価
    for idx in range(k):
        c = int(cars[idx])
        if position(e.loc[c, "line_pos"], e.loc[c, "line_size"]) == "単騎" and c in mk.index:
            d = p1[idx] - mk.loc[c, "mkt_win"]
            if d <= -0.04:
                notes.append(f"単騎 {c} {e.loc[c, 'name']}：1着は市場ほど高くない（{p1[idx]:.0%}／市場 {mk.loc[c, 'mkt_win']:.0%}）")
    try:
        notes += tanki_notes(e, mk, cars, k)
    except Exception as ex:
        print("単騎・3番手の解説失敗:", ex, flush=True)
    return notes, line_probs


# 単騎と2・3着の目安（2025/07〜2026/12 の約4万8千人。比＝実際÷市場の見込み）
#   単騎：3着内の見込み15%未満は 1着0.72・2〜3着0.88 ／ 15〜30%は 1着0.74・2〜3着1.00 ／ 30%以上は 1着1.02・2〜3着0.98
#         追込タイプの単騎は 2〜3着0.95、前検で「単騎」と言う単騎は 2〜3着0.92
#   役割：3番手以降の2〜3着は1.07（単騎がいるレースでも1.05）、ライン先頭の1着は1.05
def tanki_notes(e, mk, cars, k):
    notes, third = [], []
    for idx in range(k):
        c = int(cars[idx])
        if c not in mk.index or c not in e.index:
            continue
        m3 = float(mk.loc[c, "mkt_top3"]); nm = e.loc[c, "name"]
        pos = position(e.loc[c, "line_pos"], e.loc[c, "line_size"])
        if pos == "単騎":
            sty = str(e.loc[c, "style"]) if "style" in e.columns else ""
            cm = str(e.loc[c, "zenken"] if "zenken" in e.columns and isinstance(e.loc[c, "zenken"], str) else
                     e.loc[c, "comment"] if "comment" in e.columns and isinstance(e.loc[c, "comment"], str) else "")
            weak = "追込タイプ" if "追" in sty else "前検で単騎宣言" if "単騎" in cm else None
            if m3 < 0.15:
                notes.append(f"単騎 {c} {nm}：3着内の見込み{m3:.0%}で、1着も2・3着も市場の見込みほど来ない。外してよい")
            elif m3 < 0.30:
                notes.append(f"単騎 {c} {nm}：1着は割高（市場の見込みの0.74倍）。" +
                             (f"{weak}なので2・3着も市場の見込みほど来ない。外してよい" if weak else "入れるなら2・3着まで"))
            else:
                notes.append(f"単騎 {c} {nm}：3着内の見込み{m3:.0%}。この強さなら1着候補にしてよい（市場並み）")
        elif pos in ("3番手", "4番手以降"):
            third.append((m3, c, nm))
    if third:
        m3, c, nm = max(third)
        notes.append(f"2・3着に迷ったら3番手の {c} {nm}（3着内 市場{m3:.0%}）：3番手は2・3着が市場の見込みより約7%多く来ている")
    return notes


def view_notes(ent, his, date, venue, p1, p3, cars, k):
    """S・B・前の先行力・番手巧者・調子・地元 の一言"""
    from .perspectives import rider_key, banate_skill, history_stats, VENUE_PREF
    e = ent.copy()
    for c in ("s_cnt", "back_cnt"):
        e[c] = pd.to_numeric(e.get(c), errors="coerce")
    e = e.set_index("car")
    nm = lambda c: f"{c} {e.loc[c, 'name']}"
    idx_of = {int(cars[i]): i for i in range(k)}
    out = []
    s = e["s_cnt"].dropna().sort_values(ascending=False)
    s_note = None
    try:                                         # スタート予想（models/start.json）。無ければ S回数だけの一言
        from .start import race_note
        s_note = race_note(ent)
    except Exception as ex:
        print("スタート予想失敗:", ex, flush=True)
    if s_note:
        out.append(s_note)
    elif len(s) >= 2 and s.iloc[0] >= 3 and s.iloc[0] - s.iloc[1] >= 2:
        out.append(f"S（スタート）は {nm(s.index[0])} が取りやすい（S {int(s.iloc[0])}回、次点 {int(s.iloc[1])}回）")
    b = e["back_cnt"].dropna().sort_values(ascending=False)
    if len(b) >= 2 and b.iloc[0] >= 3:
        c = int(b.index[0]); msg = f"B（バック）最多 {nm(c)}（{int(b.iloc[0])}回）＝主導権を取りやすい"
        if e.loc[c, "line_pos"] == 1 and e.loc[c, "line_size"] > 1:
            fol = e[(e["line_id"] == e.loc[c, "line_id"]) & (e["line_pos"] == 2)]
            if len(fol):
                f = int(fol.index[0]); msg += f"。番手 {nm(f)} に展開が向く"
                if f in idx_of:
                    msg += f"（3着内 {p3[idx_of[f]]:.0%}）"
        out.append(msg)
    if date and {"name", "pref"} <= set(e.columns):
        x = e.reset_index()
        x["banate_plus"] = banate_skill(pd.DataFrame({"rider": rider_key(x), "date": date}, index=x.index))
        for r in x[(x["line_pos"] == 2) & (x["banate_plus"] >= 0.03)].itertuples():
            out.append(f"番手巧者 {r.car} {r.name}：番手で市場の見積もりより1走あたり+{r.banate_plus:.2f}回 3着内に来ている")
    hs = history_stats(his)
    if len(hs) >= 3:
        hs = hs.dropna(subset=["form_avg"]).sort_values("form_avg")
        if len(hs) >= 2 and hs.iloc[1]["form_avg"] - hs.iloc[0]["form_avg"] >= 0.8:
            c = int(hs.iloc[0]["car"])
            if c in e.index:
                out.append(f"調子が良い {nm(c)}（直近の平均 {hs.iloc[0]['form_avg']:.1f}着）")
    if venue in VENUE_PREF:
        loc = [int(c) for c in e.index if str(e.loc[c, "pref"]) == VENUE_PREF[venue]]
        if loc:
            out.append("地元：" + "・".join(nm(c) for c in loc))
    return out


KIM = [("nige", "逃げ"), ("makuri", "まくり"), ("sashi", "差し")]
# 1着の決まり手は 逃げ・まくり・差し の3つ（マークは2着だけに付く）。マークの回数は差しに足す。
# 回数が無い・少ない選手は、位置ごとの目安に寄せる（単騎・先頭は自力、番手より後ろは差し）
KIM_PRIOR = {"単騎": (0.3, 0.5, 0.2), "先頭": (0.55, 0.4, 0.05), "番手": (0.02, 0.1, 0.88),
             "3番手": (0.02, 0.2, 0.78), "4番手以降": (0.02, 0.2, 0.78)}


def kim_share(row, prior_n=2.0):
    """出走表の決まり手の回数（逃・捲・差・マ）→ 1着になったときの 逃げ・まくり・差し の割合"""
    g = lambda k: pd.to_numeric(row.get(k), errors="coerce")
    cnt = np.nan_to_num(np.array([g("nige"), g("makuri"), g("sashi") + np.nan_to_num(g("mark"))], dtype=float), nan=0.0).clip(min=0)
    pr = np.array(KIM_PRIOR[position(row.get("line_pos"), row.get("line_size"))], dtype=float)
    return (cnt + prior_n * pr) / (cnt.sum() + prior_n)


def race_forecast(P, T, ent):
    """予想着順（各車の1着・2着・3着の確率）と、予想決まり手率の目安

    決まり手率 = Σ 各車の1着確率 × その選手の決まり手の割合（出走表の回数から。少ない選手は位置の目安に寄せる）
    モデルが決まり手そのものを予測しているわけではない。
    """
    from .model import COMBOS, MAXN
    P = np.asarray(P, dtype=float)
    if P.sum() <= 0:
        return None
    P = P / P.sum()
    cars = T.cars[0]; k = int(T.mask[0].sum())
    pr = np.zeros((MAXN, 3))
    for pos in range(3):
        np.add.at(pr[:, pos], COMBOS[:, pos], P)
    e = ent.set_index("car")
    rank, kim = [], np.zeros(len(KIM))
    for idx in range(k):
        c = int(cars[idx])
        rank.append(dict(car=c, p=[round(float(x), 4) for x in pr[idx]]))
        if c in e.index:
            kim += pr[idx, 0] * kim_share(e.loc[c])
    rank.sort(key=lambda r: -(r["p"][0] + r["p"][1] + r["p"][2]))
    kim = kim / kim.sum() if kim.sum() > 0 else kim
    return dict(rank=rank, kim=[dict(k=lab, p=round(float(p), 4)) for (_, lab), p in zip(KIM, kim)])


def _num(v, nd=2):
    v = pd.to_numeric(v, errors="coerce")
    return None if v is None or v != v else round(float(v), nd)


def race_details(P, T, ent, his, odds):
    """レースカードに出す追加情報（選手の比較表・市場との差・ラインが崩れる確率）

    riders  : 選手ごとの 競走得点・ギヤ・S/B回数・直近の上がり平均・直近の平均着順 と、
              モデルの1着・3着内の確率（p1・p3）と市場（3連単オッズから逆算）の確率（m1・m3）
    collapse: 2人以上のラインごとに「ラインの誰も3着に入らない」確率（モデル p・市場 m）
    """
    from .model import COMBOS
    from .perspectives import history_stats
    P = np.asarray(P, dtype=float)
    if P.sum() <= 0:
        return None
    P = P / P.sum()
    cars = T.cars[0]; k = int(T.mask[0].sum())
    car_of = np.array([int(cars[i]) if i < k else -1 for i in range(len(cars))])
    cc = car_of[COMBOS]                                  # (504,3) 車番
    # 市場の3連単確率（同じ並び）
    Q = np.zeros(len(COMBOS))
    if odds is not None and len(odds):
        o = odds[pd.to_numeric(odds["odds"], errors="coerce") > 0]
        look = {f"{a}-{b}-{c}": n for n, (a, b, c) in enumerate(cc) if min(a, b, c) > 0}
        for cmb, od in zip(o["combo"].astype(str), o["odds"].astype(float)):
            n = look.get(cmb)
            if n is not None:
                Q[n] = 1 / od
        Q = Q / Q.sum() if Q.sum() > 0 else Q
    e = ent.copy(); e["car"] = e["car"].astype(int); e = e.set_index("car")
    hs = history_stats(his) if his is not None else pd.DataFrame()
    hs = hs.set_index(hs["car"].astype(int)) if len(hs) else hs
    riders = []
    for i in range(k):
        c = car_of[i]
        if c not in e.index:
            continue
        r = e.loc[c]
        in3 = (cc == c).any(1)
        riders.append(dict(
            car=int(c), name=str(r.get("name", "")), cls=str(r.get("class", "") or ""), style=str(r.get("tactic", "") or r.get("style", "") or ""),
            score=_num(r.get("score")), gear=_num(r.get("gear")), s=_num(r.get("s_cnt"), 0), b=_num(r.get("back_cnt"), 0),
            agari=_num(hs.loc[c, "agari_avg"]) if len(hs) and c in hs.index else None,
            form=_num(hs.loc[c, "form_avg"], 1) if len(hs) and c in hs.index else None,
            p1=round(float(P[cc[:, 0] == c].sum()), 4), p3=round(float(P[in3].sum()), 4),
            m1=round(float(Q[cc[:, 0] == c].sum()), 4) if Q.sum() > 0 else None,
            m3=round(float(Q[in3].sum()), 4) if Q.sum() > 0 else None))
    collapse = []
    if {"line_id", "line_pos", "line_size"} <= set(e.columns):
        for lid, g in e[e.index.isin(car_of[:k])].groupby("line_id"):
            if len(g) < 2:
                continue
            mem = [int(c) for c in g.sort_values("line_pos").index]
            none3 = ~np.isin(cc, mem).any(1)
            collapse.append(dict(cars=mem, p=round(float(P[none3].sum()), 4),
                                 m=round(float(Q[none3].sum()), 4) if Q.sum() > 0 else None))
        collapse.sort(key=lambda x: -x["p"])
    return dict(riders=riders, collapse=collapse)


def race_roles(ent, fc):
    """展開予想（ページ用）：誘導を切って先行（H）・バック（B）を取るラインの確率と、まくり・差しで1着になる確率

    lead / back : 展開予想モデル（tenkai.py。ライン先頭の B・S回数、逃げ・捲り回数、得点、記者の展開予想などから）。
                  H は検証期間の本命的中70%（B回数最多の選手なら63%）、B は62%（同57%）
    makuri / sashi : 各車の1着の確率 × 選手の決まり手の割合（race_forecast と同じ考え方）
    tactic : 記者の展開予想（出走表の「先行」「まくり」「追込」など）
    """
    from . import tenkai
    out = {}
    e = ent.copy(); e["car"] = e["car"].astype(int)
    for key, path in (("lead", tenkai.PATH_H), ("back", tenkai.PATH)):
        try:
            m = tenkai.load(path)
            H, ee = tenkai.lines(e)
            if H.empty:
                continue
            H = H.assign(p=tenkai.predict(H, m["beta"])).sort_values("p", ascending=False)
            mem = ee.sort_values("line_pos").groupby("lkey")["car"].apply(lambda s: [int(x) for x in s]).to_dict()
            out[key] = [dict(head=int(r.car), cars=mem.get(r.lkey, [int(r.car)]), p=round(float(r.p), 4)) for r in H.itertuples()][:4]
        except Exception as ex:
            print("展開予想の計算失敗:", key, ex, flush=True)
    if fc and fc.get("rank"):
        es = e.set_index("car")
        mk, ss = [], []
        for r in fc["rank"]:
            c = r["car"]
            if c not in es.index:
                continue
            sh = kim_share(es.loc[c])
            mk.append(dict(car=c, p=round(float(r["p"][0] * sh[1]), 4)))
            ss.append(dict(car=c, p=round(float(r["p"][0] * sh[2]), 4)))
        out["makuri"] = sorted(mk, key=lambda x: -x["p"])[:4]
        out["sashi"] = sorted(ss, key=lambda x: -x["p"])[:4]
    if "tactic" in e:
        out["tactic"] = {int(c): str(t) for c, t in zip(e["car"], e["tactic"].fillna("")) if str(t)}
    return out
