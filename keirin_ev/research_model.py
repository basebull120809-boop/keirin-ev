"""研究の予想：3連単の市場の見込み（オッズ）に、研究の見方の補正を掛けて正規化する（site/research_model.json の重み）

サイトの「研究の予想」カード（index.html の rsModel）と同じ計算。予想の実績（record.py）で使う。
重みは1年目のデータで決め、2年目で市場より当たることを確かめた（平均対数確率 −3.9809→−3.9756）。
"""
import json
import math
import os
import re

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEN = ("先行", "押え先", "カマシ")
BUY_EV, BUY_OMAX = 0.9, 100


def load():
    M = json.load(open(os.path.join(ROOT, "site", "research_model.json"), encoding="utf-8"))
    try:
        M["riders"] = json.load(open(os.path.join(ROOT, "site", "rider_mkt.json"), encoding="utf-8"))["riders"]
    except Exception:
        M["riders"] = {}
    try:
        M["style"] = json.load(open(os.path.join(ROOT, "site", "rider_style.json"), encoding="utf-8"))
    except Exception:
        M["style"] = {}
    return M


def probs(riders, odds, bank=None, M=None):
    """riders: 予習のriders、odds: {並び: オッズ} → {並び: 研究の予想の確率}"""
    M = M or load()
    L = {x["car"]: x for x in riders}
    multi = lambda c: (L[c].get("lsize") or 1) > 1
    same = lambda a, b: multi(a) and L[a]["line"] == L[b]["line"]
    heads = [x for x in riders if x["pos"] == 1 and (x.get("lsize") or 1) > 1 and x.get("tactic") in SEN]
    nl = len({x["line"] for x in riders if (x.get("lsize") or 1) > 1}); nR = len(riders); nsg = sum((x.get("lsize") or 1) <= 1 for x in riders)
    s1 = sum(x.get("cls") == "S1" for x in riders) * 2 > nR
    many = nl >= 4 or nR >= 9 or len(heads) >= 3 or s1 or nl == 3; bmany = nR >= 9 or nsg == 0
    area3 = {x["car"] for x in riders if x["pos"] == 3 and re.search(r"[2-4２-４]番手", x.get("comment") or "")}
    bstr, bstr_sp = set(), set()
    for ln in {x["line"] for x in riders if (x.get("lsize") or 1) > 1}:
        m = sorted([x for x in riders if x["line"] == ln], key=lambda x: x["pos"])
        if len(m) >= 2 and m[0]["pos"] == 1 and m[1]["pos"] == 2:
            try:
                if float(m[1]["score"]) > float(m[0]["score"]):
                    bstr.add((m[0]["car"], m[1]["car"]))
                    if (m[0].get("pref") or "").replace("　", "").strip() == (m[1].get("pref") or "").replace("　", "").strip():
                        bstr_sp.add((m[0]["car"], m[1]["car"]))
            except (TypeError, ValueError):
                pass
    hc = heads[0]["car"] if len(heads) == 1 else None
    from .ridermkt import key as rkey
    RM = M.get("riders") or {}
    rv = {x["car"]: RM.get(rkey(x.get("name"), x.get("pref"), x.get("term")), [0, 0, 0, 0]) for x in riders}   # 選手ごとのずれ（テーマ10）
    fall = {x["car"]: int(any(h.get("r") == "落" for h in (x.get("hist") or [])[-3:])) for x in riders}   # 直近3走に落車（落車明け）
    from .riderstyle import flags
    sty = {x["car"]: flags(M.get("style") or {}, x) for x in riders}      # 差せない番手・捲れない選手・インネバ（テーマ18）
    sl = {c: int(v[0] and multi(c) and L[c]["pos"] == 2) for c, v in sty.items()}
    rank = {k: i + 1 for i, (k, _) in enumerate(sorted(odds.items(), key=lambda kv: kv[1]))}
    Z0 = sum(1 / v for v in odds.values()); W, a = M["w"], M["alpha"]
    win1 = {}
    for k, o in odds.items():
        c0 = int(k.split("-")[0]); win1[c0] = win1.get(c0, 0) + 1 / o
    fav = max(win1, key=win1.get) if win1 else None                # 市場の1着の本命
    z = {}
    for k, o in odds.items():
        x, y, c = map(int, k.split("-"))
        if x not in L or y not in L or c not in L:
            continue
        s12, s23, s13 = same(x, y), same(y, c), same(x, c)
        HB = s12 and L[x]["pos"] == 1 and L[y]["pos"] == 2
        f = dict(HB=HB, HBT=HB and s23 and L[c]["pos"] == 3, line123=s12 and s23, bara=not s12 and not s23 and not s13,
                 sole_h1=x == hc, sole_hb=HB and x == hc, bstr_hb=HB and (x, y) in bstr, bstr_sp_hb=HB and (x, y) in bstr_sp,
                 area3_1=x in area3, b1=multi(x) and L[x]["pos"] == 2, t1=multi(x) and L[x]["pos"] >= 3,
                 line123_many=many and s12 and s23, bara_many=bmany and not s12 and not s23 and not s13, hb_333=bank == 333 and HB,
                 rank100=rank[k] > 100, rank300=rank[k] > 300,
                 HH12=multi(x) and multi(y) and not s12 and L[x]["pos"] == 1 and L[y]["pos"] == 1, fav1=x == fav)
        z[k] = a * math.log(1 / o / Z0) + sum(W.get(n, 0) for n, v in f.items() if v) \
            + W.get("r1", 0) * rv[x][0] + W.get("r2", 0) * rv[y][1] + W.get("r3", 0) * rv[c][2] \
            + W.get("fall1", 0) * fall[x] + W.get("fall23", 0) * (fall[y] + fall[c]) \
            + W.get("sashi_lo1", 0) * sl[x] + W.get("makuri_lo1", 0) * sty[x][1] + W.get("inn1", 0) * sty[x][2] + W.get("inn2", 0) * sty[y][2]
    if not z:
        return {}
    mx = max(z.values()); e = {k: math.exp(v - mx) for k, v in z.items()}; S = sum(e.values())
    return {k: v / S for k, v in e.items()}


def buys(p, odds):
    return [k for k, v in p.items() if v * odds[k] >= BUY_EV and odds[k] <= BUY_OMAX]


Q_EV, Q_OMAX = 1.0, 50


def quinella(p):
    """3連単の研究の見込み → 2車複の見込み"""
    out = {}
    for k, v in p.items():
        a, b, _ = map(int, k.split("-")); kk = f"{min(a, b)}={max(a, b)}"; out[kk] = out.get(kk, 0) + v
    return out


def q_buys(pq, qodds):
    """2車複の研究の買い目（試験中）：期待値1.0以上・50倍以下"""
    return [k for k, o in qodds.items() if pq.get(k, 0) * o >= Q_EV and o <= Q_OMAX]
