"""EV BANK の実績：サイトに出した予想（site/yoshu/{日付}.json）と結果を毎日照らし合わせる → site/record.json

予想はレース前に公開したもの（締切を過ぎたレースは作り直さない）をそのまま使う。数えるもの：
  tenkai  … 展開シナリオで一番見込みの高かったラインが、実際に最終バック先頭（B）を取ったか（確定データの S/B が入った日だけ）
  honmei  … AIの本命（1着の見込みが一番高い選手）が1着になったか
  rec     … その型のおすすめ作戦を100円ずつ買ったときの点数・的中・払戻
  hit     … 的中重視を100円ずつ買ったとき
  line3   … ライン3人・50倍以下（締切前オッズ）の並びを100円ずつ買ったとき。市場の見込みの合計と、実際に来た数も
"""
import glob
import json
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "site", "record.json")
KEYS = ("tenkai", "honmei", "rec", "hit", "line3", "rs_sole1", "rs_sole12", "rs_area3", "rs_bante")
RS = ("rs_sole1", "rs_sole12", "rs_area3", "rs_bante")   # 研究の見方：該当数・市場の見込みの合計・実際に来た数
KEYS = KEYS + ("rsm", "rsq", "rsa1")   # rsa1：A級1班のレースだけの研究の買い目（勝てる隙の候補：2年目の検証で回収103%）   # 研究の予想：締切前オッズでの精度（市場と比べる）と、研究の買い目（期待値0.9以上・100倍以下）の成績


try:
    BANKS = {k: v.get("bank") for k, v in json.load(open(os.path.join(ROOT, "site", "bank.json"), encoding="utf-8"))["v"].items()}
except Exception:
    BANKS = {}


QLATE, QRES = {}, {}


def _qload(date):
    """締切1分前の2車複オッズと2車複の結果"""
    f = os.path.join(ROOT, "data", "live", date, "odds_late_quinella.csv.gz")
    if os.path.exists(f):
        Q = pd.read_csv(f, dtype={"race_id": str}); Q = Q[Q.odds > 0]
        Q = Q[Q.taken_at == Q.groupby("race_id").taken_at.transform("max")]
        QLATE[date] = {rid: dict(zip(g.combo, g.odds)) for rid, g in Q.groupby("race_id")}
    f = os.path.join(ROOT, "data", "live", date, "results.csv")
    if os.path.exists(f):
        R = pd.read_csv(f, dtype={"race_id": str})
        if "qn_combo" in R:
            QRES[date] = {x.race_id: (str(x.qn_combo), float(x.qn_payout)) for x in R.itertuples() if x.qn_combo == x.qn_combo and x.qn_payout == x.qn_payout}


def _late(date):
    f = os.path.join(ROOT, "data", "live", date, "odds_late_trifecta.csv.gz")
    if not os.path.exists(f):
        return {}
    L = pd.read_csv(f, dtype={"race_id": str})
    L = L[L.odds > 0].sort_values("taken_at").groupby("race_id").apply(lambda g: g[g.taken_at == g.taken_at.max()], include_groups=False).reset_index(level=0)
    return {rid: dict(zip(g.combo, g.odds)) for rid, g in L.groupby("race_id")}


def _results(date):
    f = os.path.join(ROOT, "data", "live", date, "results.csv")
    out = {}
    if os.path.exists(f):
        for x in pd.read_csv(f, dtype={"race_id": str}).itertuples():
            out[x.race_id] = (f"{int(x.first)}-{int(x.second)}-{int(x.third)}", float(x.tri_payout))
    for f in glob.glob(os.path.join(ROOT, "data", "daily", "*", "*", date, "results.csv.gz")):
        for x in pd.read_csv(f, dtype={"race_id": str}).itertuples():
            if x.race_id not in out and x.first == x.first:
                out[x.race_id] = (f"{int(x.first)}-{int(x.second)}-{int(x.third)}", float(x.tri_payout))
    return out


def _bcar(date):
    """確定データの S/B から、最終バック先頭（B）の選手"""
    out = {}
    for f in glob.glob(os.path.join(ROOT, "data", "daily", "*", "*", date, "finish.csv.gz")):
        F = pd.read_csv(f, dtype={"race_id": str}, usecols=["race_id", "car", "sb"])
        for x in F[F.sb.fillna("").str.contains("B")].itertuples():
            out[x.race_id] = int(x.car)
    return out


def _empty():
    return dict(tenkai=dict(n=0, hit=0), honmei=dict(n=0, hit=0), rec=dict(n=0, pts=0, hit=0, pay=0.0),
                hit=dict(n=0, pts=0, hit=0, pay=0.0), line3=dict(n=0, pts=0, hit=0, pay=0.0, mkt=0.0),
                **{k: dict(n=0, mkt=0.0, hit=0) for k in RS}, rsm=dict(n=0, ll_m=0.0, ll_r=0.0, races=0, pts=0, hit=0, pay=0.0), rsq=dict(races=0, pts=0, hit=0, pay=0.0), rsa1=dict(races=0, pts=0, hit=0, pay=0.0))


def _add(t, s):
    for k in KEYS:
        for a, v in s[k].items():
            t[k][a] = t[k][a] + v


def day(date):
    f = os.path.join(ROOT, "site", "yoshu", f"{date}.json")
    if not os.path.exists(f):
        return None
    doc = json.load(open(f, encoding="utf-8"))
    res, late, bc = _results(date), _late(date), _bcar(date)
    _qload(date)
    for r in doc.get("races", []):
        r["_date"] = date
    s = _empty()
    for r in doc.get("races", []):
        rid = str(r.get("race_id"))
        if rid not in res:
            continue
        win, pay = res[rid]
        R = r.get("riders") or []
        if R:
            fav = max(R, key=lambda x: x["p"][0])["car"]
            s["honmei"]["n"] += 1; s["honmei"]["hit"] += int(win.split("-")[0] == str(fav))
        T = r.get("tenkai") or []
        if T and rid in bc:
            s["tenkai"]["n"] += 1; s["tenkai"]["hit"] += int(bc[rid] in T[0]["line"])
        for key, strat in (("rec", r.get("rec")), ("hit", "hit")):
            ks = [c["c"] for c in (r.get("strats") or {}).get(strat) or []]
            if ks:
                s[key]["n"] += 1; s[key]["pts"] += len(ks)
                if win in ks:
                    s[key]["hit"] += 1; s[key]["pay"] += pay
        o = late.get(rid)
        if o and R:
            L = {x["car"]: x for x in R}
            same = lambda a, b: L.get(a) and L.get(b) and L[a]["lsize"] > 1 and L[a]["line"] == L[b]["line"]
            Z = sum(1 / v for v in o.values())
            ks = [k for k, v in o.items() if v <= 50 and (lambda a, b, c: same(a, b) and same(b, c))(*map(int, k.split("-")))]
            if ks:
                s["line3"]["n"] += 1; s["line3"]["pts"] += len(ks); s["line3"]["mkt"] += sum(1 / o[k] / Z for k in ks)
                if win in ks:
                    s["line3"]["hit"] += 1; s["line3"]["pay"] += pay
            _research(s, R, r.get("combo") or [], o, Z, win)
            _rsm(s, r, R, o, Z, win, pay)
    return s


_M = None


def _model():
    global _M
    if _M is None:
        from . import research_model as rm
        _M = rm.load()
        try:
            _M["_rider_updated"] = json.load(open(os.path.join(ROOT, "site", "rider_mkt.json"), encoding="utf-8"))["updated"]
        except Exception:
            _M["_rider_updated"] = "9999"
    return _M


def _rsm(s, r, R, o, Z, win, pay):
    import math
    from . import research_model as rm
    try:
        bank = BANKS.get(r.get("venue"))
        M = _model()
        if r.get("_date", "") <= M.get("_rider_updated", ""):
            M = dict(M, riders={})                # 選手ごとのずれは、計算に使った日より後のレースだけに使う（答えを知った採点にしない）
        p = rm.probs(R, o, bank, M)
    except Exception:
        return
    if not p or win not in p or win not in o:
        return
    t = s["rsm"]; t["n"] += 1; t["ll_m"] += math.log(1 / o[win] / Z); t["ll_r"] += math.log(p[win])
    b = rm.buys(p, o)
    if b:
        t["races"] += 1; t["pts"] += len(b)
        if win in b:
            t["hit"] += 1; t["pay"] += pay
    cls = [x.get("cls") for x in R]
    if b and max(set(cls), key=cls.count) == "A1":
        u = s["rsa1"]; u["races"] += 1; u["pts"] += len(b)
        if win in b:
            u["hit"] += 1; u["pay"] += pay
    # 2車複の研究の買い目（試験中）：締切1分前の2車複オッズ
    qo = QLATE.get(r.get("_date"), {}).get(str(r.get("race_id")))
    qx = QRES.get(r.get("_date"), {}).get(str(r.get("race_id")))
    if qo and qx:
        qb = rm.q_buys(rm.quinella(p), qo); u = s["rsq"]
        if qb:
            u["races"] += 1; u["pts"] += len(qb)
            if qx[0] in qb:
                u["hit"] += 1; u["pay"] += qx[1]


def _research(s, R, combo, o, Z, win):
    """研究の見方（サイトの研究カードと同じ条件）ごとに、締切前オッズの見込みの合計と実際に来た数を数える"""
    import re
    w = list(map(int, win.split("-")))
    def add(key, f):
        m = sum(1 / v / Z for k, v in o.items() if f(list(map(int, k.split("-")))))
        s[key]["n"] += 1; s[key]["mkt"] += m; s[key]["hit"] += int(f(w))
    heads = [x for x in R if x["pos"] == 1 and (x["lsize"] or 0) > 1 and x.get("tactic") in ("先行", "押え先", "カマシ")]
    if len(heads) == 1:
        h = heads[0]; mem = sorted([x for x in R if x["line"] == h["line"]], key=lambda x: x["pos"])
        add("rs_sole1", lambda k: k[0] == h["car"])
        if len(mem) > 1:
            add("rs_sole12", lambda k, b=mem[1]["car"]: k[0] == h["car"] and k[1] == b)
    for x in R:
        if x["pos"] == 3 and re.search(r"[2-4２-４]番手", x.get("comment") or ""):
            add("rs_area3", lambda k, c=x["car"]: k[0] == c)
    for ln in {x["line"] for x in R if (x["lsize"] or 0) > 1}:
        m = sorted([x for x in R if x["line"] == ln], key=lambda x: x["pos"])
        if len(m) < 2 or m[0]["pos"] != 1 or m[1]["pos"] != 2:
            continue
        try:
            if not float(m[1]["score"]) > float(m[0]["score"]):
                continue
        except (TypeError, ValueError):
            continue
        add("rs_bante", lambda k, h=m[0]["car"], b=m[1]["car"]: k[0] == h and k[1] == b)


def build(log=print):
    dates = json.load(open(os.path.join(ROOT, "site", "yoshu", "index.json"), encoding="utf-8")).get("dates", [])
    old = {}
    if os.path.exists(OUT):                               # 予習のファイルは古いものから消えるので、前に数えた日は残す
        old = {x["date"]: x for x in json.load(open(OUT, encoding="utf-8")).get("days", [])}
    for d in sorted(dates):
        s = day(d)
        if s and s["honmei"]["n"]:
            s["line3"]["mkt"] = round(s["line3"]["mkt"], 3)
            for k in ("rsm", "rsq", "rsa1"):                 # 研究の予想の採点は、一度数えた日は数え直さない（後から作った補正で過去を採点しない）
                if d in old and (old[d].get(k) or {}).get("pts") is not None and (old[d].get(k) or {}).get("races"):
                    s[k] = old[d][k]
            old[d] = dict(date=d, **s)
    days, tot = [old[d] for d in sorted(old)], _empty()
    for x in days:
        for k, v in _empty().items():
            x.setdefault(k, v)
        for k in RS:
            x[k]["mkt"] = round(x[k]["mkt"], 3)
        x["rsm"] = {a: (round(v, 3) if isinstance(v, float) else v) for a, v in x["rsm"].items()}
        x["rsq"] = {a: (round(v, 3) if isinstance(v, float) else v) for a, v in x["rsq"].items()}
        x["rsa1"] = {a: (round(v, 3) if isinstance(v, float) else v) for a, v in x["rsa1"].items()}
        _add(tot, x)
    tot["line3"]["mkt"] = round(tot["line3"]["mkt"], 3)
    for k in RS:
        tot[k]["mkt"] = round(tot[k]["mkt"], 3)
    tot["rsm"]["ll_m"] = round(tot["rsm"]["ll_m"], 3); tot["rsm"]["ll_r"] = round(tot["rsm"]["ll_r"], 3); tot["rsm"]["pay"] = round(tot["rsm"]["pay"]); tot["rsq"]["pay"] = round(tot["rsq"]["pay"]); tot["rsa1"]["pay"] = round(tot["rsa1"]["pay"])
    tot["rec"]["pay"] = round(tot["rec"]["pay"]); tot["hit"]["pay"] = round(tot["hit"]["pay"]); tot["line3"]["pay"] = round(tot["line3"]["pay"])
    doc = dict(updated=pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d %H:%M"), days=days[::-1], total=tot)
    with open(OUT, "w", encoding="utf-8") as fp:
        json.dump(doc, fp, ensure_ascii=False, separators=(",", ":"))
    log(f"実績：{len(days)}日分 → {OUT}")
    return doc
