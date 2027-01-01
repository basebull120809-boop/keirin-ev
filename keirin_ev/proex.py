"""プロの読み（試験中・2027-01-01 追加）：2車単の全組み合わせを、ラインの位置・人気・年齢・得点・脚質・バンクとオッズから学習し、
市場より来やすいと見た目だけを買う → kind="pro"（紙上の記録。収支には入れない）

学習：2024-11〜2025-06 の確定2車単オッズと結果（LightGBM・models/pro_ex.txt）。買い方は 2025年後半で決め、2026年は確認だけに使った。
買い方：30倍以下で、見込み×オッズ（期待値）1.1以上の目を各100円。
  2025年後半 673点・回収101%／2026年 1,415点（1日約4点）・的中8.1%・回収111%（95%区間 90〜133%、12か月中8か月100%以上）
  締切1分前のオッズが残る38日分で同じ選び方：96点・回収116%（件数が少なく、期待値1.0以上だと59%と不安定）
確定オッズで選んだ数字なので、判定時（締切6分前）のオッズで選んだ実績を別に数えて、続くかを確かめる。
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL = os.path.join(ROOT, "models", "pro_ex.txt")
EV_MIN, ODDS_MAX, STAKE = 1.1, 30.0, 100
TAC = {"先行": 0, "押え先": 1, "自在": 2, "追込": 3, "追上": 4, "捲り": 5}
STY = {"逃": 0, "両": 1, "追": 2}
_B = None


def _booster():
    global _B
    if _B is None:
        import lightgbm as lgb
        _B = lgb.Booster(model_file=MODEL)
    return _B


def features(ent, exo, n_riders, bank_len):
    """ent：出走表（car・line_id・line_pos・line_size・age・score・tactic・style）、exo：{"1-2": オッズ}"""
    O = pd.DataFrame([(str(c), pd.to_numeric(o, errors="coerce")) for c, o in exo.items()], columns=["combo", "odds"])
    O = O[O.odds > 0].copy()
    if O.empty:
        return O
    ab = O.combo.str.split("-", expand=True)
    O["a"], O["b"] = ab[0].astype(int), ab[1].astype(int)
    O["q"] = 1 / O.odds
    O["q"] = O.q / O.q.sum()
    O["orank"] = O.odds.rank()
    E = ent.copy()
    E["car"] = pd.to_numeric(E["car"], errors="coerce").astype(int)
    for c in ("line_id", "line_pos", "line_size", "age", "score"):
        E[c] = pd.to_numeric(E.get(c), errors="coerce")
    E = E.merge(O.groupby("a").q.sum().rename("p1"), left_on="car", right_index=True, how="left")
    E = E.merge(O.groupby("b").q.sum().rename("p2"), left_on="car", right_index=True, how="left")
    E["lp"] = E.groupby("line_id").p1.transform("sum")
    E["lrank"] = E.lp.rank(ascending=False, method="dense")
    E["srank"] = E.score.rank(ascending=False)
    E["tac"] = E.get("tactic", pd.Series(index=E.index, dtype=object)).map(TAC).fillna(9)
    E["sty"] = E.get("style", pd.Series(index=E.index, dtype=object)).map(STY).fillna(9)
    E["lpos"] = np.where(E.line_size <= 1, 0, E.line_pos)
    cols = ["lpos", "line_size", "lrank", "lp", "age", "score", "srank", "tac", "sty", "p1", "p2", "line_id"]
    A = E[["car"] + cols].rename(columns={c: "a_" + c for c in cols}).rename(columns={"car": "a"})
    B = E[["car"] + cols].rename(columns={c: "b_" + c for c in cols}).rename(columns={"car": "b"})
    X = O.merge(A, on="a").merge(B, on="b")
    X["nlines"] = E.line_id.nunique()
    X["n_riders"], X["bank_len"] = n_riders, bank_len
    X["same"] = ((X.a_line_id == X.b_line_id) & (X.a_line_size > 1)).astype(int)
    X["behind"] = ((X.same == 1) & (X.b_lpos == X.a_lpos + 1)).astype(int)
    X["lodds"] = np.log(X.odds)
    X["ds"] = X.a_score - X.b_score
    return X


def plan(ent, exo, n_riders, bank_len):
    """買い目（combo・stake・odds・p・ev）のリスト。期待値の高い順"""
    X = features(ent, exo, n_riders, bank_len)
    if X.empty:
        return []
    bst = _booster()
    X["p"] = bst.predict(X[bst.feature_name()].astype(float))
    X["ev"] = X.p * X.odds
    s = X[(X.ev >= EV_MIN) & (X.odds <= ODDS_MAX)].sort_values("ev", ascending=False)
    return [dict(combo=r.combo, stake=STAKE, odds=float(r.odds), p=round(float(r.p), 5), ev=round(float(r.ev), 3))
            for r in s.itertuples()]
