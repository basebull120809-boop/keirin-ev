"""サイト（Claudeのページ）に流すデータを site/dashboard.json に書き出す"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("site/dashboard.json")
TARGET_FIRST = "2024-11-01"


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if (o != o) else round(float(o), 4)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def load():
    try:
        return json.loads(OUT.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save(d):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d["updated_at"] = f"{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}"
    OUT.write_text(json.dumps(_clean(d), ensure_ascii=False, indent=1), encoding="utf-8")


def _int(v):
    try:
        return None if v != v or v is None else int(v)
    except Exception:
        return None


def _bl(g, kind):
    out = []
    for b in g[g["kind"] == kind].itertuples():
        d = dict(combo=b.combo, stake=int(b.stake), odds=float(b.odds), p=float(b.p), ev=float(b.ev),
                 hit=None if b.hit != b.hit else bool(b.hit))
        if isinstance(getattr(b, "role", None), str):
            d["role"] = b.role
        if kind == "pool" and getattr(b, "ratio", None) == getattr(b, "ratio", None) and getattr(b, "ratio", None) is not None:
            d["ratio"] = float(b.ratio)
        if kind == "hit4" and getattr(b, "synth", None) == getattr(b, "synth", None) and getattr(b, "synth", None) is not None:
            d["synth"] = float(b.synth)
        if kind == "tenkai":                     # 展開予想：lead＝主導権確率、p＝2車単の的中率見込み（lead 導入前の記録は p が主導権確率）
            lead = getattr(b, "lead", None)
            if lead is None or lead != lead:
                d.update(lead=d["p"], p=None)
            else:
                d["lead"] = float(lead)
        out.append(d)
    return out


REC_START = "2026-11-24"   # 的中重視の1方式（strategy=hit）だけにした日
BET_KEYS = ("bets", "invest", "ex", "trio", "qn", "wide", "tenkai", "pool", "hit4")   # おすすめ以外は空にする券種（evr3・evr2 は紙上記録として残す）


def only_rec(r):
    """出すのはおすすめの1券種だけ。おすすめが無いレースは買い目を出さない"""
    keep = {{"yoso": "bets"}.get(r.get("rec"), r.get("rec")), r.get("rec2")}   # rec2：期待値買いで2車複と3連複の両方を買うレース
    for k in BET_KEYS:
        if k not in keep and k in r:
            r[k] = []
    return r


def _wide_result(r, g):
    """ワイドの結果（当たりは3組）。買った目が当たっていればその組と配当、外れなら1組目"""
    cs, ps = r.get("wide_combos"), r.get("wide_payouts")
    if not isinstance(cs, str) or not cs:
        return None
    pay = dict(zip(cs.split("|"), str(ps).split("|")))
    mine = [c for c in g.loc[g["kind"] == "wide", "combo"] if c in pay]
    c = mine[0] if mine else cs.split("|")[0]
    return dict(combo=c, payout=_int(pay.get(c)), all=cs.replace("|", "・"))


def _mi(g):
    """見送り推奨の買い目（kind が「券種_m」。紙上の参考記録で、収支には入れない）"""
    ks = [k for k in g["kind"].unique() if str(k).endswith("_m")]
    if not ks:
        return {}
    k = ks[0]
    return dict(mi=k[:-2], mi_bets=_bl(g, k))


def day_races(pb, last):
    """指定日の買い目（レースごと・結果つき）"""
    from .kdreams import VENUE_JA
    races = []
    for rid, g in pb[pb["date"] == last].groupby("race_id", sort=False):
        r = g.iloc[0]
        res = None
        if isinstance(r.get("win"), str):
            res = dict(combo=r["win"], payout=int(r["tri_payout"]) if r["tri_payout"] == r["tri_payout"] else None)
        races.append(dict(venue=VENUE_JA.get(r["venue"], r["venue"]), venue_slug=r["venue"], race_no=int(r["race_no"]),
                          deadline=str(r.get("deadline", "") or ""), judged_at=str(r["taken_at"]),
                          result=res,
                          bets=[dict(combo=b.combo, stake=int(b.stake), odds=float(b.odds),
                                     p=float(b.p), ev=float(b.ev),
                                     hit=None if b.hit != b.hit else bool(b.hit))
                                for b in g[g["kind"] == "yoso"].itertuples()],
                          invest=_bl(g, "invest"), ex=_bl(g, "ex"), trio=_bl(g, "trio"), qn=_bl(g, "qn"), wide=_bl(g, "wide"),
                          wide_result=_wide_result(r, g),
                          tenkai=_bl(g, "tenkai"), pool=_bl(g, "pool"), hit4=_bl(g, "hit4"),
                          evr3=_bl(g, "evr3"), evr2=_bl(g, "evr2"), cmp2=_bl(g, "cmp2"),
                          evr3x=_bl(g, "evr3x"), evr2x=_bl(g, "evr2x"),
                          evk3=_bl(g, "evk3"), evk2=_bl(g, "evk2"), pro=_bl(g, "pro"),
                          hit_side=_bl(g, "hit2") or _bl(g, "hit3"),
                          hit_side_kind="qn" if (g["kind"] == "hit2").any() else "trio" if (g["kind"] == "hit3").any() else None,
                          **_mi(g),
                          qn_result=dict(combo=r["qn_combo"], payout=_int(r.get("qn_payout")))
                          if isinstance(r.get("qn_combo"), str) else None,
                          ex_result=dict(combo=r["ex_combo"], payout=_int(r.get("ex_payout")))
                          if isinstance(r.get("ex_combo"), str) else None,
                          trio_result=dict(combo=r["trio_combo"], payout=_int(r.get("trio_payout")))
                          if isinstance(r.get("trio_combo"), str) else None))
    notes = {}
    f = Path("data/live") / last / "notes.jsonl"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                n = json.loads(line); notes[str(n["race_id"])] = n
            except Exception:
                pass
    rid_of = {(r["venue"], r["race_no"]): rid for rid, r in
              ((rid, g.iloc[0]) for rid, g in pb[pb["date"] == last].groupby("race_id"))}
    for r in races:
        n = notes.get(str(rid_of.get((r["venue_slug"], r["race_no"]), "")), {})
        r["notes"] = n.get("notes", []); r["lines"] = n.get("lines", []); r["names"] = n.get("names", {})
        if n.get("fc"):
            r["fc"] = n["fc"]
        r["rec"] = n.get("rec"); r["rec_reason"] = n.get("rec_reason", ""); r["cand"] = n.get("cand", {})
        if n.get("rec2"):
            r["rec2"] = n["rec2"]
        if not r["rec"] and r.get("mi_bets"):     # 見送り推奨：予想は出すが収支には入れない
            r["mi"] = n.get("mi") or r.get("mi"); r["mi_reason"] = n.get("mi_reason", "")
            r["skip_reason"] = n.get("reason", "")
        else:
            r.pop("mi", None); r.pop("mi_bets", None)
        r.pop("venue_slug", None)
        only_rec(r)
    races.sort(key=lambda x: x["deadline"] or x["judged_at"])
    return races


def picks_and_paper():
    """当日（最新日）の買い目と、紙上運用の通算成績"""
    from .live import paper_results
    from .kdreams import VENUE_JA
    pb = paper_results()
    if pb is None:
        return None, None
    pb["race_id"] = pb["race_id"].astype(str)
    last = pb["date"].max()
    picks = dict(date=last, races=day_races(pb, last))
    paper = {}
    done = pb.dropna(subset=["hit"])
    done = done[~done["kind"].astype(str).str.endswith("_m")]   # 見送り推奨は収支に入れない
    groups = list(done.groupby("kind"))
    if "rec" in done:                          # おすすめ券種だけを買った場合
        rr = done[done["rec"].astype(str).str.lower().isin(["true", "1"])]
        rr = rr[rr["date"].astype(str) >= REC_START]   # 方式を1つに絞った日から集計し直す（前の方式の成績を混ぜない）
        if len(rr):
            groups.append(("rec", rr))
    ev = done[done["kind"].isin(["evr3", "evr2"])]   # 残差モデルの期待値買い（3連複＋2車複を合わせて）
    if len(ev):
        groups.append(("evr", ev))
    ek = done[done["kind"].isin(["evk3", "evk2"])]   # ケリー配分の期待値買い（3連複＋2車複・2026-11-27 追加）
    if len(ek):
        groups.append(("evk", ek))
    hs = done[done["kind"].isin(["hit2", "hit3"])]   # 的中重視の別枠（見込み回収0.95以上・2026-11-24 追加）
    if len(hs):
        groups.append(("hit", hs))
    for kind, sub in groups:
        d = sub.groupby("date").agg(stake=("stake", "sum"), payout=("payout", "sum"),
                                    points=("combo", "size"), hits=("hit", "sum"),
                                    races=("race_id", "nunique")).reset_index()
        hr = sub.groupby(["date", "race_id"])["hit"].max().groupby("date").sum()
        d["race_hits"] = d["date"].map(hr).fillna(0).astype(int)
        d["roi"] = d["payout"] / d["stake"]
        d["cum"] = (d["payout"] - d["stake"]).cumsum()
        st, py = sub["stake"].sum(), sub["payout"].sum()
        paper[kind] = dict(total=dict(stake=st, payout=py, roi=py / st, points=len(sub),
                                      hits=int(sub["hit"].sum()), races=sub["race_id"].nunique(),
                                      race_hits=int(d["race_hits"].sum()), days=len(d)),
                           daily=d.to_dict("records"))
    paper.pop("yoso", None)                    # ページはおすすめが無いと3連単の記録を出すので、前の方式の成績を出さないよう外す
    paper = paper or None
    return picks, paper


def today_board(date):
    """今日の締切一覧と判定状況（買い・見送り・判定待ち）"""
    from .kdreams import VENUE_JA
    day = Path("data/live") / date
    f = day / "schedule.csv"
    if not f.exists():
        return None
    sc = pd.read_csv(f, dtype={"race_id": str})
    judged = {}
    nf = day / "notes.jsonl"
    if nf.exists():
        for line in nf.read_text(encoding="utf-8").splitlines():
            try:
                n = json.loads(line); judged[str(n["race_id"])] = n
            except Exception:
                pass
    rows = []
    for r in sc.sort_values("deadline").itertuples():
        n = judged.get(str(r.race_id))
        # 予想＝おすすめの券種が出たレースだけ（おすすめなしは見送り。画面には出さない）
        st = "wait" if n is None else ("buy" if n.get("rec") else ("mi" if n.get("mi") else "skip"))
        rows.append(dict(venue=VENUE_JA.get(r.venue, r.venue), race_no=int(r.race_no),
                         deadline=r.deadline, status=st, invest=bool((n or {}).get("n_invest")),
                         reason=(n or {}).get("reason", ""), mi=(n or {}).get("mi"),
                         notes=(n or {}).get("notes", []), lines=(n or {}).get("lines", []), names=(n or {}).get("names", {}),
                         **({"fc": n["fc"]} if (n or {}).get("fc") else {})))
    return dict(date=date, races=rows)


HIST = Path("site/history.json")


def export_history(days=30):
    """過去の予想（日付ごと・結果つき）を site/history.json に書き出す。過去予想ページ用"""
    from .live import paper_results
    pb = paper_results()
    if pb is None:
        return
    pb["race_id"] = pb["race_id"].astype(str)
    out = []
    for day in sorted(pb["date"].unique(), reverse=True)[:days]:
        races = day_races(pb, day)
        sub = pb[pb["date"] == day]
        summ = {}
        kg = list(sub[~sub["kind"].astype(str).str.endswith("_m")].groupby("kind"))
        if "rec" in sub:
            rr = sub[sub["rec"].astype(str).str.lower().isin(["true", "1"])]
            if len(rr):
                kg.append(("rec", rr))
        for kind, g in kg:
            done = g.dropna(subset=["hit"])
            summ[kind] = dict(races=int(g["race_id"].nunique()), stake=int(g["stake"].sum()),
                              settled=int(done["race_id"].nunique()),
                              race_hits=int(done.groupby("race_id")["hit"].max().sum()) if len(done) else 0,
                              payout=float(done["payout"].sum()) if len(done) else 0.0,
                              settled_stake=int(done["stake"].sum()) if len(done) else 0)
        out.append(dict(date=day, summary=summ, races=races))
    HIST.parent.mkdir(parents=True, exist_ok=True)
    HIST.write_text(json.dumps(_clean(dict(updated_at=f"{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}", days=out)),
                               ensure_ascii=False), encoding="utf-8")


def export_live(date=None):
    try:
        export_history()
    except Exception as e:
        print("過去予想の書き出し失敗:", e)
    d = load()
    picks, paper = picks_and_paper()
    if picks:
        d["picks"] = picks
    if paper:
        d["paper"] = paper
    if date:
        b = today_board(date)
        if b:
            d["board"] = b
    save(d)


def export_report(con, days, dates, market=None, backtest=None):
    import json as _j
    d = load()
    nr = con.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    months = con.execute("SELECT COUNT(DISTINCT substr(date,1,7)) FROM races").fetchone()[0]
    d["collect"] = dict(days=days, races=nr, months=months,
                        first=dates[0] if dates else None, last=dates[-1] if dates else None,
                        target_first=TARGET_FIRST)
    try:
        cfg = _j.loads(Path("config.json").read_text(encoding="utf-8"))
        d["config"] = dict(mode=cfg.get("mode"), bankroll=cfg.get("bankroll"),
                           ev_min=cfg.get("rules", {}).get("ev_min"))
    except Exception:
        pass
    try:
        m = _j.loads(Path("models/latest.json").read_text(encoding="utf-8"))
        d["model"] = dict(n_races=m.get("n_races"), period=m.get("period"),
                          trained_at=m.get("trained_at"), a=m["blend"][0], b=m["blend"][1])
        from .perspectives import P_LABEL
        beta = dict(zip(m["features"], m["beta"]))
        d["model"]["views"] = [dict(key=f, label=lab, coef=beta[f]) for f, lab in P_LABEL.items() if f in beta]
    except Exception:
        pass
    if market is not None:
        r1, r2 = market
        d["market"] = dict(
            popularity=[dict(band=str(k), n=int(v["点数"]), hit=v["的中率"], roi=v["回収率"])
                        for k, v in r1.iterrows()],
            oddsband=[dict(band=str(k), n=int(v["点数"]), hit=v["的中率"], roi=v["回収率"])
                      for k, v in r2.iterrows()])
    if backtest is not None:
        d["backtest"] = backtest
    try:
        from .insights import build
        ins = build()
        if ins:
            d["insight"] = ins
    except Exception as e:
        print("解説データ作成失敗:", e)
    picks, paper = picks_and_paper()
    if picks:
        d["picks"] = picks
    if paper:
        d["paper"] = paper
    save(d)
    try:
        export_history()
    except Exception as e:
        print("過去予想の書き出し失敗:", e)


DOC_LIMIT = 250_000      # ページのデータベースは1文書 256KiB まで（少し余裕を見る）
HIST_KEEP = ("venue", "race_no", "deadline", "rec", "rec2", "bets", "ex", "trio", "qn", "wide", "tenkai", "pool", "hit4",
             "result", "ex_result", "trio_result", "qn_result", "wide_result", "mi", "mi_bets", "mi_reason", "skip_reason")


def _size(v):
    return len(json.dumps(_clean(v), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def slim_history(h, limit=DOC_LIMIT):
    """過去予想の文書を、ページの「過去の予想」で使う分だけに絞る。
    おすすめの出たレース・表示に使う項目だけ残し、それでも上限を超えたら古い日から落とす"""
    days = []
    for d in h.get("days", []):
        races = [only_rec({k: r.get(k) for k in HIST_KEEP if k in r})
                 for r in d.get("races", []) if (r.get("rec") and (r.get("bets") or r.get(r["rec"]))) or r.get("mi_bets")]
        days.append(dict(date=d.get("date"), summary=d.get("summary"), races=races))
    out = dict(updated_at=h.get("updated_at"), days=days)
    while len(out["days"]) > 1 and _size(out) > limit:
        out["days"].pop()
    return out


def split_docs(folder="site/docs"):
    """dashboard.json → ページのデータベース（collection: site）用の文書ファイル"""
    d = load()
    Path(folder).mkdir(parents=True, exist_ok=True)
    docs = dict(summary={k: d.get(k) for k in ("updated_at", "collect", "config", "model")},
                picks=d.get("picks"), paper=d.get("paper"),
                backtest=d.get("backtest"), market=d.get("market"), insight=d.get("insight"),
                board=d.get("board"))
    for r in (docs["picks"] or {}).get("races", []) if isinstance(docs["picks"], dict) else []:
        only_rec(r)
    if HIST.exists():                            # 過去予想（直近14日・結果つき）
        try:
            h = json.loads(HIST.read_text(encoding="utf-8"))
            h["days"] = h.get("days", [])[:14]
            docs["history"] = slim_history(h)
        except Exception as e:
            print("過去予想の読み込み失敗:", e)
    rp = Path("site/rider_profile.json")           # 選手の中長期評価（collect で毎日作り直す）
    if rp.exists():
        try:
            docs["riders"] = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as e:
            print("選手の中長期評価の読み込み失敗:", e)
    for old in Path(folder).glob("*~*.json"):      # 前回の分割の残り
        old.unlink()
    out = []
    for k, v in docs.items():
        if v:
            text = json.dumps(_clean(v), ensure_ascii=False, separators=(",", ":"))
            if len(text.encode("utf-8")) <= DOC_LIMIT:
                (Path(folder) / f"{k}.json").write_text(text, encoding="utf-8")
                out.append(k)
                continue
            # 1文書の上限を超えるものは「名前~0, 名前~1 …」に文字列で分け、本体には分割数と印（at）だけを置く（ページ側でつなげて戻す）
            at = d.get("updated_at") or str(len(text))
            parts, i, step = [], 0, 70_000   # 日本語は1文字3バイト。引用符のエスケープ分も見て余裕を取る
            while i < len(text):
                parts.append(text[i:i + step]); i += step
            for j, ptxt in enumerate(parts):
                body = json.dumps({"at": at, "s": ptxt}, ensure_ascii=False, separators=(",", ":"))
                assert len(body.encode("utf-8")) <= DOC_LIMIT, f"{k}~{j} が大きすぎる"
                (Path(folder) / f"{k}~{j}.json").write_text(body, encoding="utf-8")
                out.append(f"{k}~{j}")
            (Path(folder) / f"{k}.json").write_text(json.dumps({"__chunked": True, "n": len(parts), "at": at}, ensure_ascii=False),
                                                     encoding="utf-8")
            out.append(k)
    return out
