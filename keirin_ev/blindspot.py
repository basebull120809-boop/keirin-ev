"""EV BANK 独自データ：市場の盲点マップ → site/blindspot.json

過去の確定3連単オッズ（全通り）と結果から、「どんな形の買い目が、オッズの割に来ているか」を集計する。
3連単を全通り100円ずつ買ったと考え、場面ごとの回収率（払戻÷購入）を出す。控除があるので全体は約60%、
人気どころ（30倍未満）でも約77%。それを上回る場面が「市場の盲点」。

  maps   人気帯（確定オッズ）× 形（ライン決着の形・1着の位置・記者◎の有無・何車立て）ごとの回収率
  spots  あらかじめ決めた「盲点の候補」（下の SPOTS）の回収率と、期間を3つに分けたときの回収率
         3つの期間すべてで、その人気帯の平均を上回っているものだけ ok=True（ページで買い目に印を付ける）

候補は、人気帯と2つまでの条件の組み合わせ（約2000通り）から、期間の前半・後半どちらでも高かったものを選び、
さらに3期間に分けて確かめた（2026-12 時点）。毎日の集計で数字だけ更新する（候補の入れ替えは手で行う）。
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
DAILY = os.path.join(ROOT, "data", "daily")
OUT = os.path.join(ROOT, "site", "blindspot.json")
BANDS = [0, 10, 30, 100, 300, 1000, 1e9]
BAND_NAMES = ["10倍未満", "10〜30倍", "30〜100倍", "100〜300倍", "300〜1000倍", "1000倍以上"]

# 盲点の候補：ページでも同じ条件で買い目を判定する（キーはページと共通）
#   ob=人気帯 nr=何車立て s12=1着と2着の関係 s3=3着 r1=1着の位置 hon=記者◎（アオケイ）
SPOTS = [
    dict(id="nine_low_line", name="9車立て・10倍未満・3着も同じライン", ob="10倍未満", nr=9, s3="same"),
    dict(id="low_head_hon23", name="10倍未満・ラインの先頭が1着・記者◎が2・3着", ob="10倍未満", r1="head", hon="23"),
    dict(id="mid_nohon_head", name="10〜30倍・記者◎が絡まない・ラインの先頭が1着", ob="10〜30倍", hon="none", r1="head"),
    dict(id="mid_nohon_line", name="10〜30倍・記者◎が絡まない・1着→2着が同じライン（前→後）", ob="10〜30倍", hon="none", s12="fwd"),
    dict(id="mid_nohon", name="10〜30倍・記者◎が絡まない", ob="10〜30倍", hon="none"),
    dict(id="low_line3", name="10倍未満・ライン3車で決着（前→後・3着も同じライン）", ob="10倍未満", s12="fwd", s3="same"),
    dict(id="hi_nohon", name="30〜100倍・記者◎が絡まない", ob="30〜100倍", hon="none"),
    dict(id="hi_single", name="30〜100倍・単騎が1着", ob="30〜100倍", r1="single"),
]


def _one(day):
    try:
        o = pd.read_csv(f"{day}/odds_trifecta.csv.gz", usecols=["race_id", "combo", "odds"], dtype={"race_id": str})
        r = pd.read_csv(f"{day}/results.csv.gz", usecols=["race_id", "first", "second", "third"], dtype={"race_id": str})
        e = pd.read_csv(f"{day}/entries.csv.gz", usecols=["race_id", "car", "line_id", "line_pos", "line_size", "tip"], dtype={"race_id": str})
        g = pd.read_csv(f"{day}/races.csv.gz", usecols=["race_id", "date", "n_riders"], dtype={"race_id": str})
    except Exception:
        return None
    o = o[o.odds > 0]
    c = o.combo.str.split("-", expand=True)
    if len(o) == 0 or c.shape[1] != 3:
        return None
    o = o.assign(a=c[0].astype("int8"), b=c[1].astype("int8"), c=c[2].astype("int8")).drop(columns="combo")
    return o, r, e, g


def load():
    days = sorted(glob.glob(os.path.join(DAILY, "*", "*", "*")))
    with ProcessPoolExecutor(min(8, os.cpu_count() or 2)) as ex:
        res = [x for x in ex.map(_one, days, chunksize=8) if x is not None]
    O = pd.concat([x[0] for x in res], ignore_index=True)
    R = pd.concat([x[1] for x in res]).dropna(subset=["first", "second", "third"]).drop_duplicates("race_id")
    E = pd.concat([x[2] for x in res]).drop_duplicates(["race_id", "car"])
    G = pd.concat([x[3] for x in res]).drop_duplicates("race_id").set_index("race_id")
    # 結果があり、オッズが全通り（95%以上）そろっているレースだけ
    O = O[O.race_id.isin(R.race_id)]
    cnt = O.groupby("race_id").size(); nr = G.n_riders.reindex(cnt.index)
    ok = cnt[cnt >= nr * (nr - 1) * (nr - 2) * .95].index
    O = O[O.race_id.isin(ok)].copy()
    O["odds"] = O.odds.astype("float32")
    w = R.set_index("race_id")[["first", "second", "third"]].astype(int)
    O = O.join(w, on="race_id")
    O["hit"] = (O.a == O["first"]) & (O.b == O["second"]) & (O.c == O["third"])
    O = O.drop(columns=["first", "second", "third"])
    E = E[E.race_id.isin(ok)].copy()
    E["role"] = np.where(E.line_size <= 1, 0, E.line_pos.clip(upper=3)).astype("int8")
    E["lid"] = E.line_id.fillna(-1).astype("int16"); E["hon"] = (E.tip == "◎").astype("int8")
    key = E.set_index(["race_id", "car"])[["lid", "role", "line_pos", "hon"]]
    for x in "abc":
        O = O.join(key.rename(columns=lambda k: f"{k}_{x}"), on=["race_id", x])
    O = O.dropna(subset=["lid_a", "lid_b", "lid_c"])
    ab = (O.lid_a == O.lid_b) & (O.role_a > 0)
    O["s12"] = np.select([ab & (O.line_pos_a < O.line_pos_b), ab & (O.line_pos_a > O.line_pos_b)], ["fwd", "rev"], "diff")
    O["s3"] = np.where(((O.lid_a == O.lid_c) & (O.role_a > 0)) | ((O.lid_b == O.lid_c) & (O.role_b > 0)), "same", "diff")
    O["r1"] = O.role_a.map({0: "single", 1: "head", 2: "second", 3: "third"})
    O["hon"] = np.select([O.hon_a == 1, (O.hon_b == 1) | (O.hon_c == 1)], ["1", "23"], "none")
    O["ob"] = pd.cut(O.odds, BANDS, labels=BAND_NAMES).astype(str)
    O = O.join(G[["date", "n_riders"]], on="race_id")
    O["nr"] = O.n_riders.astype(int)
    O["date"] = O.date.astype(str)
    O["pay"] = np.where(O.hit, O.odds, 0.0).astype("float32")
    return O[["race_id", "date", "ob", "nr", "s12", "s3", "r1", "hon", "hit", "pay"]]


def _cell(x, cuts):
    n = len(x)
    if not n:
        return None
    per = []
    for lo, hi in cuts:
        y = x[(x.date >= lo) & (x.date < hi)]
        per.append(round(float(y.pay.sum() / len(y) * 100), 1) if len(y) else None)
    return dict(n=int(n), hit=int(x.hit.sum()), roi=round(float(x.pay.sum() / n * 100), 1), per=per, races=int(x.race_id.nunique()))


def build():
    O = load()
    ds = sorted(O.date.unique())
    t1, t2 = ds[len(ds) // 3], ds[2 * len(ds) // 3]
    cuts = [("0", t1), (t1, t2), (t2, "9")]
    band = {b: _cell(O[O.ob == b], cuts) for b in BAND_NAMES}
    LAB = dict(s12={"fwd": "1→2着が同じライン（前→後）", "rev": "1→2着が同じライン（後→前）", "diff": "1着と2着が別のライン"},
               s3={"same": "3着も同じライン", "diff": "3着は別のライン"},
               r1={"head": "先頭が1着", "second": "番手が1着", "third": "3番手以降が1着", "single": "単騎が1着"},
               hon={"1": "記者◎が1着", "23": "記者◎が2・3着", "none": "記者◎が絡まない"},
               nr={7: "7車立て", 9: "9車立て"})
    maps = {}
    for k, lab in LAB.items():
        rows = []
        for v, name in lab.items():
            cells = []
            for b in BAND_NAMES[:4]:
                c = _cell(O[(O.ob == b) & (O[k] == v)], cuts)
                cells.append(c)
            rows.append(dict(v=str(v), name=name, cells=cells))
        maps[k] = rows
    spots = []
    for s in SPOTS:
        m = O.ob == s["ob"]
        if "nr" in s: m &= O.nr == s["nr"]
        for k in ("s12", "s3", "r1", "hon"):
            if k in s: m &= O[k] == s[k]
        c = _cell(O[m], cuts)
        base = band[s["ob"]]
        ok = bool(c and c["hit"] >= 200 and all(p is not None and bp is not None and p > bp for p, bp in zip(c["per"], base["per"])))
        spots.append({**s, **(c or {}), "base": base["roi"], "ok": ok})
    spots.sort(key=lambda s: -(s.get("roi") or 0))
    doc = dict(updated=ds[-1], period=f"{ds[0]}〜{ds[-1]}", races=int(O.race_id.nunique()), combos=int(len(O)),
               cuts=[f"{ds[0]}〜", f"{t1}〜", f"{t2}〜{ds[-1]}"], all=_cell(O, cuts), bands=band, band_names=BAND_NAMES,
               maps=maps, spots=spots)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    print(f"市場の盲点マップ：{doc['races']}レース・{doc['combos']}通り（{doc['period']}）全体 {doc['all']['roi']}%")
    for s in spots:
        print(f"  {'○' if s['ok'] else '×'} {s['name']}：回収 {s.get('roi')}%（{s.get('hit')}的中・3期間 {s.get('per')}・人気帯平均 {s['base']}%）")
    return doc
