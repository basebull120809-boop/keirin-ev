"""仮想レース（1レースを10000回走らせる）

予習の1レース（site/yoshu の1件）から、次の順で1回ずつレースを作り、10000回の結果を数える。
  1. 主導権（最終バック先頭）を取るライン … 展開シナリオの確率で選ぶ
  2. 決まり方（逃げ切り・番手・別線まくり・別線差し）… その主導権ラインのときの確率で選ぶ
  3. 1着 … 決まり方に合う選手の中から、AIの1着の見込みに比例して選ぶ
       逃げ切り＝主導権ラインの先頭／番手＝主導権ラインの2番目以降／まくり＝別ラインの選手（先頭・自力型を重く）／差し＝別ラインの選手
  4. 2着・3着 … 残りの選手から、AIの2着・3着の見込みに比例して選ぶ。直前の着の選手と同じライン（すぐ後ろ）は
       ライン連動の補正（同じラインで前後 1.67倍、同じライン 1.53倍、別ライン 0.66倍。AIの学習で決めた値）をかける
結果：1着・2着・3着内の回数、多かった3連単、主導権ラインの回数（10000回）。乱数は race_id で固定（同じ予想なら同じ結果）。
"""
import numpy as np

N = 10000
OUTS = ["nige", "bante", "makuri", "sashi"]


def simulate(r, adj=None, n=N):
    R = r.get("riders") or []
    T = r.get("tenkai") or []
    if len(R) < 3:
        return None
    adj = adj or {"other": 0.664, "same_next": 1.669, "same_line": 1.533}
    cars = [x["car"] for x in R]
    ci = {c: i for i, c in enumerate(cars)}
    p1 = np.array([max(x["p"][0], 1e-4) for x in R]); p2 = np.array([max(x["p"][1], 1e-4) for x in R]); p3 = np.array([max(x["p"][2], 1e-4) for x in R])
    line = {x["car"]: (x.get("line"), x.get("pos") or 1, x.get("lsize") or 1) for x in R}
    jir = np.array([1.5 if (x.get("style") in ("逃", "両")) else 1.0 for x in R])
    rng = np.random.default_rng(int(str(r.get("race_id", "0"))[-9:]) % (2 ** 32))

    def rel(a, b):
        la, pa, sa = line[a]; lb, pb, sb = line[b]
        if la is None or sa <= 1 or la != lb:
            return adj["other"]
        return adj["same_next"] if abs(pa - pb) == 1 else adj["same_line"]

    win, sec, in3, tri, bl = np.zeros(len(cars)), np.zeros(len(cars)), np.zeros(len(cars)), {}, {}
    usable = [t for t in T if t.get("p", 0) > 0]
    tp = np.array([t["p"] for t in usable]); tp = tp / tp.sum() if len(tp) else tp
    for _ in range(n):
        # 1. 主導権ライン・2. 決まり方・3. 1着
        if len(usable):
            t = usable[rng.choice(len(usable), p=tp)]
            L = [c for c in t["line"] if c in ci]
            bl[tuple(L)] = bl.get(tuple(L), 0) + 1
            o = np.array([t["out"][k] for k in OUTS]); k = OUTS[rng.choice(4, p=o / o.sum())]
            if k == "nige":
                cand = L[:1]; w = np.array([1.0])
            elif k == "bante":
                cand = L[1:] or L[:1]; w = p1[[ci[c] for c in cand]]
            else:
                cand = [c for c in cars if c not in L] or cars
                w = p1[[ci[c] for c in cand]] * (jir[[ci[c] for c in cand]] if k == "makuri" else 1)
            a = cand[rng.choice(len(cand), p=w / w.sum())]
        else:
            a = cars[rng.choice(len(cars), p=p1 / p1.sum())]
        # 4. 2着・3着
        rest = [c for c in cars if c != a]
        w2 = np.array([p2[ci[c]] * rel(a, c) for c in rest]); b = rest[rng.choice(len(rest), p=w2 / w2.sum())]
        rest = [c for c in rest if c != b]
        w3 = np.array([p3[ci[c]] * (rel(b, c) + rel(a, c)) / 2 for c in rest]); c3 = rest[rng.choice(len(rest), p=w3 / w3.sum())]
        win[ci[a]] += 1; sec[ci[b]] += 1
        for c in (a, b, c3):
            in3[ci[c]] += 1
        key = f"{a}-{b}-{c3}"; tri[key] = tri.get(key, 0) + 1
    top = sorted(tri.items(), key=lambda x: -x[1])
    return dict(n=n, win={str(c): int(win[i]) for i, c in enumerate(cars)}, sec={str(c): int(sec[i]) for i, c in enumerate(cars)}, in3={str(c): int(in3[i]) for i, c in enumerate(cars)},
                tri=[[k, v] for k, v in top[:12]], kinds=len(tri),
                bline=[[list(k), v] for k, v in sorted(bl.items(), key=lambda x: -x[1])])
