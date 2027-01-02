"""競輪 期待値投資システム  コマンド一覧

  python main.py init                         DB作成とCSVひな型出力
  python main.py import <table> <csv>         CSV取込 (races/entries/results/odds_trifecta)
  python main.py probe                        Kドリームスで何年前まで取れるか確認
  python main.py collect <開始日> <終了日>      Kドリームスから取得し data/daily に保存
  python main.py backfill <日数> <最古日>       取得済みの最古日からさらに遡って取得
  python main.py builddb                      data/daily を SQLite に読み込む
  python main.py train                        全データで学習し models/latest.json に保存
  python main.py live [分]                     当日運用：締切前オッズで判定してIssueに通知
  python main.py reasonfill [日数]             取得済みの日に勝敗因を足す（誰が先行したかを拾う）
  python main.py tenkai [B|H]                  展開予想（どのラインが主導権を取るか）を学習 → models/tenkai.json
  python main.py start                        スタート予想（誰が S を取るか＝前受けライン）を学習 → models/start.json
  python main.py hrider                      先行（H）を取った選手と番手の成績 vs 市場 → reports/hrider.md
  python main.py upset                        波乱度（荒れ／堅い）の学習と検証 → reports/upset.md
  python main.py linecollapse                 ライン崩壊確率の検証 → reports/linecollapse.md
  python main.py market                       市場の歪みレポート（人気別・オッズ帯別回収率）
  python main.py backtest [--ev 1.2]          ウォークフォワード検証
  python main.py predict <race_id> [--bank 300000]   当日レースの推奨買い目
  python main.py demo [--bias 0.25]           合成データで全工程を試す
"""
import sys
import argparse
import numpy as np
import pandas as pd
from keirin_ev.db import connect
from keirin_ev import importer, collector
from keirin_ev.model import TrifectaModel, build_tensors, COMBOS
from keirin_ev.strategy import Rules, pick_bets
from keirin_ev.backtest import walk_forward, summarize, market_report

pd.set_option("display.width", 160)


def cmd_backtest(con, a):
    from keirin_ev.live import load_config
    _, rules = load_config()
    log, coefs = walk_forward(con, rules, bankroll0=a.bank,
                              min_train_months=a.train_months)
    print("\n■ 市場ブレンド係数の推移（a=モデル, b=市場。aが0に近ければ優位性なし）")
    print(coefs.round(3).to_string(index=False))
    print("\n■ 検証結果")
    for k, v in summarize(log, a.bank).items():
        print(f"  {k}: {v}")
    if not log.empty:
        log.to_csv(a.out, index=False, encoding="utf-8-sig")
        m = log.groupby("month").agg(投資=("stake", "sum"), 払戻=("payout", "sum"))
        m["回収率"] = (m["払戻"] / m["投資"]).round(3)
        print("\n■ 月別"); print(m.to_string())
        print(f"\n購入ログ: {a.out}")


def cmd_predict(con, a):
    D = build_tensors(con)                       # 学習: 結果がある全レース
    mdl = TrifectaModel().fit(D["T"], D["first"], D["second"], D["third"],
                              D["Q"], D["win_combo"])
    X = build_tensors(con, race_ids=[a.race_id], need_result=False)
    if not X["T"].race_ids:
        sys.exit("出走表かオッズが未登録です")
    P = mdl.predict(X["T"], X["Q"])[0]
    O = X["O"][0]
    from keirin_ev.live import load_config
    _, rules = load_config()
    bets = pick_bets(P, O, a.bank, rules)
    cars = X["T"].cars[0]
    print(f"■ {a.race_id}  （オッズは締切直前に再取得して再判定すること）")
    if not bets:
        print("  見送り：期待値の基準を満たす買い目なし")
        return
    print(f"  {'買い目':<8}{'金額':>7}{'確率':>8}{'オッズ':>8}{'期待値':>8}")
    for n, st, p, o, ev in bets:
        i, j, k = COMBOS[n]
        print(f"  {cars[i]}-{cars[j]}-{cars[k]:<4}{st:>7,}{p:>8.2%}{o:>8.1f}{ev:>8.2f}")


def cmd_report(con, a):
    from pathlib import Path
    from keirin_ev import store
    days = store.load_into_db(con)
    nr = con.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    L = [f"# 競輪 期待値システム レポート",
         f"更新: {pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}",
         "", f"- 取得済み: **{days}日分 / 結果あり {nr}レース**"]
    dates = store.collected_dates()
    if dates:
        L.append(f"- 期間: {dates[0]} 〜 {dates[-1]}")
    market = backtest = None
    if nr >= 200:
        r1, r2 = market_report(con)
        market = (r1, r2)
        L += ["", "## 人気帯別の回収率（100円均等買い）",
              "控除率25%なので、市場が正しければどこも約75%になる。偏りが歪み。", "",
              r1.to_markdown(), "", "## オッズ帯別の回収率", "", r2.to_markdown()]
    months = con.execute("SELECT COUNT(DISTINCT substr(date,1,7)) FROM races").fetchone()[0]
    if months >= a.train_months + 1:
        from keirin_ev.live import load_config
        _, rules = load_config()
        log, coefs = walk_forward(con, rules,
                                  bankroll0=a.bank, min_train_months=a.train_months)
        sm = summarize(log, a.bank)
        mm = pd.DataFrame()
        if not log.empty:
            mm = log.groupby("month").agg(stake=("stake", "sum"), payout=("payout", "sum")).reset_index()
            mm["roi"] = mm["payout"] / mm["stake"]
        lo, hi = (None, None)
        if "回収率95%区間" in sm:
            lo, hi = (float(x) for x in sm["回収率95%区間"].split(" 〜 "))
        backtest = dict(roi=sm.get("回収率"), lo=lo, hi=hi, bets=sm.get("購入点数", 0),
                        races=sm.get("購入レース数", 0), hits=sm.get("的中数", 0),
                        dd=sm.get("最大ドローダウン"), ev_min=rules.race_ev_min,
                        monthly=mm.to_dict("records"),
                        blend=coefs.round(4).to_dict("records"))
        L += ["", f"## ウォークフォワード検証（{rules.min_points}〜{rules.max_points}点・硬いレース{rules.hard_points}点・レース期待値{rules.race_ev_min}以上）", ""]
        L += [f"- {k}: **{v}**" for k, v in sm.items()]
        L += ["", "判定基準: 回収率95%区間の下限が1.0を超えるまで実弾は入れない。", "",
              "### 市場ブレンド係数（a=モデル b=市場）", "", coefs.round(3).to_markdown(index=False)]
        if not log.empty:
            m = log.groupby("month").agg(投資=("stake", "sum"), 払戻=("payout", "sum"))
            m["回収率"] = (m["払戻"] / m["投資"]).round(3)
            L += ["", "### 月別", "", m.to_markdown()]
    else:
        L += ["", f"検証には{a.train_months + 1}ヶ月分以上のデータが必要です（現在{months}ヶ月）。"]
    from keirin_ev.live import paper_results
    pb = paper_results()
    if pb is not None:
        done = pb.dropna(subset=["hit"])
        L += ["", "## 当日運用（締切前オッズで判定した買い目の実績）", ""]
        if len(done):
            st, py = done["stake"].sum(), done["payout"].sum()
            L += [f"- 判定レース {done['race_id'].nunique()} / {len(done)}点 / 的中 {int(done['hit'].sum())}",
                  f"- 投資 {int(st):,}円 → 払戻 {int(py):,}円  回収率 **{py / st:.1%}**", ""]
            d = done.groupby("date").agg(点数=("combo", "size"), 投資=("stake", "sum"),
                                         払戻=("payout", "sum"))
            d["回収率"] = (d["払戻"] / d["投資"]).round(3)
            L += [d.tail(14).to_markdown()]
        pending = pb["hit"].isna().sum()
        if pending:
            L += ["", f"結果待ち {pending}点"]
    from keirin_ev.site import export_report
    export_report(con, days, dates, market, backtest)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/latest.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def cmd_demo(con, a):
    from keirin_ev.synth import generate
    print(f"合成データ生成中（市場の偏り bias={a.bias}）…")
    for name, df in zip(["races", "entries", "results", "odds_trifecta"],
                        generate(a.races, bias=a.bias, seed=a.seed)):
        collector.store(con, {name: df})
    a.out = f"data/demo_bets_bias{a.bias}.csv"
    rep_rank, rep_odds = market_report(con)
    print("\n■ 人気帯別 回収率"); print(rep_rank.to_string())
    print("\n■ オッズ帯別 回収率"); print(rep_odds.to_string())
    cmd_backtest(con, a)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("args", nargs="*")
    p.add_argument("--db", default="data/keirin.db")
    p.add_argument("--ev", type=float, default=1.2)
    p.add_argument("--kelly", type=float, default=0.25)
    p.add_argument("--bank", type=int, default=300_000)
    p.add_argument("--train-months", type=int, default=6)
    p.add_argument("--out", default="data/backtest_bets.csv")
    p.add_argument("--folder", default="downloads")
    p.add_argument("--source", default="kdreams")
    p.add_argument("--bias", type=float, default=0.25)
    p.add_argument("--races", type=int, default=6000)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "demo":
        a.db = f"data/demo_bias{a.bias}.db"
    con = connect(a.db)

    if a.cmd == "init":
        importer.write_templates("templates")
        print("DB作成済み / templates/ にCSVひな型を出力しました")
    elif a.cmd == "import":
        print(importer.import_csv(con, a.args[0], a.args[1]), "行取込")
    elif a.cmd == "collect":                     # 指定期間を日別CSVに保存
        from keirin_ev.kdreams import KdreamsCollector
        from keirin_ev import store
        c = KdreamsCollector()
        for d in pd.date_range(a.args[0], a.args[1]):
            ds = d.strftime("%Y-%m-%d")
            if store.has_day(ds):
                print(ds, "取得済み"); continue
            print(ds, flush=True)
            print(f"  → {store.save_day(ds, c.fetch_day(ds))} 行保存", flush=True)
    elif a.cmd == "backfill":                    # 古い方へ N日ずつ遡って取得
        from keirin_ev.kdreams import KdreamsCollector
        from keirin_ev import store
        n_days, stop = int(a.args[0]), a.args[1]
        done = store.collected_dates()
        d = pd.Timestamp(done[0]) if done else pd.Timestamp.today().normalize()
        c, cnt = KdreamsCollector(), 0
        for ds in [x for x in done if not store.has_day(x)][:n_days]:   # 着順・前場所が未取得の日を取り直す
            print(ds, "（取り直し）", flush=True)
            print(f"  → {store.save_day(ds, c.fetch_day(ds))} 行保存", flush=True)
            cnt += 1
        while cnt < n_days and d > pd.Timestamp(stop):
            d -= pd.Timedelta(days=1)
            ds = d.strftime("%Y-%m-%d")
            if store.has_day(ds):
                continue
            print(ds, flush=True)
            print(f"  → {store.save_day(ds, c.fetch_day(ds))} 行保存", flush=True)
            cnt += 1
    elif a.cmd == "builddb":                     # 日別CSV → SQLite
        from keirin_ev import store
        print(store.load_into_db(con), "日分を読み込みました")
    elif a.cmd == "probe":
        from keirin_ev.kdreams import probe
        today = pd.Timestamp.today().normalize()
        probe([(today - pd.DateOffset(**k)).strftime("%Y-%m-%d") for k in
               [dict(days=1), dict(months=1), dict(years=1), dict(years=2),
                dict(years=3), dict(years=5)]])
    elif a.cmd == "probepages":                  # 独自データのタブ調査（debug/pages に保存）
        from keirin_ev.kdreams import probe_pages
        probe_pages(a.args[0] if a.args else pd.Timestamp.today().strftime("%Y-%m-%d"))
    elif a.cmd == "nkprobe":                     # netkeirin「データ分析」の作り調査（debug/netkeirin に保存）
        from keirin_ev.netkeirin import probe as nk_probe
        nk_probe(a.args[0] if a.args else None)
    elif a.cmd == "nkcollect":                   # ネット競輪のデータ分析を日別に保存（取得済みの日だけ）
        from keirin_ev import netkeirin as nkr, store
        for d in pd.date_range(a.args[0], a.args[1] if len(a.args) > 1 else a.args[0]):
            ds = d.strftime("%Y-%m-%d")
            if nkr.has_nk(ds):
                print(ds, "取得済み"); continue
            nkr.collect_day(ds)
    elif a.cmd == "nkbackfill":                  # データ分析が未取得の日を新しい順に N日分
        from keirin_ev import netkeirin as nkr, store
        todo = [d for d in sorted(store.collected_dates(), reverse=True) if not nkr.has_nk(d)]
        print(f"未取得 {len(todo)}日", flush=True)
        for ds in todo[:int(a.args[0]) if a.args else 1]:
            nkr.collect_day(ds)
    elif a.cmd == "nkasof":                      # netkeirin データ分析が時点集計かの確認
        from keirin_ev.netkeirin import check_asof
        check_asof()
    elif a.cmd == "crbackfill":                  # チャリロトの記者予想を、未取得の日から新しい順に N 日分
        from keirin_ev.chariloto import backfill as cr_backfill
        cr_backfill(int(a.args[0]) if a.args else 10)
    elif a.cmd == "compress-train":              # 圧縮モデルを全期間で学習 → models/compress_*.txt（当日運用 cmp2 用）
        from keirin_ev.compress import train_all
        train_all()
    elif a.cmd == "compress":                    # 独自指標を圧縮して市場のずれを学習・検証 → reports/compress.json
        from keirin_ev.compress import run as compress_run
        compress_run(*(a.args[:1] or []))
    elif a.cmd == "wtprobe":                     # WINTICKET「データ分析」の作り調査（debug/winticket に保存）
        from keirin_ev.winticket import probe as wt_probe
        wt_probe()
    elif a.cmd == "tenkai":                      # 展開予想（主導権ライン）だけ学習 → models/tenkai.json
        from keirin_ev import tenkai
        tenkai.train(a.args[0] if a.args else "B")
    elif a.cmd == "start":                       # スタート予想（誰が S を取るか）だけ学習 → models/start.json
        from keirin_ev import start
        start.train()
        start.train_rank()
    elif a.cmd == "start-hist":                  # スタート予想の選手のS実績だけ更新 → models/start_hist.json
        from keirin_ev import start
        start.refresh_hist()
    elif a.cmd == "reasonfill":                 # 取得済みの日に勝敗因を足す（新しい日から）
        from keirin_ev.kdreams import reason_fill
        print(reason_fill(int(a.args[0]) if a.args else 3), "日分に勝敗因を追加")
    elif a.cmd == "hrider":                      # 先行（H）を取った選手・その番手は市場より勝っているか → reports/hrider.md
        from keirin_ev.hrider import report as hrider_report
        print(hrider_report())
    elif a.cmd == "yosoufill":                   # 取得済みの日に記者予想を足す（新しい日から）
        from keirin_ev.kdreams import yosou_fill
        print(yosou_fill(int(a.args[0]) if a.args else 2), "日分に記者予想を追加")
    elif a.cmd == "train":                       # 全データで学習 → models/latest.json
        from keirin_ev import store
        store.load_into_db(con)
        D = build_tensors(con)
        n = len(D["T"].race_ids)
        if n < 100:
            sys.exit(f"学習データが少なすぎます（{n}レース）")
        m = TrifectaModel().fit(D["T"], D["first"], D["second"], D["third"], D["Q"], D["win_combo"])
        dates = D["races"]["date"]
        m.to_json("models/latest.json", n_races=n, period=f"{dates.min()}〜{dates.max()}",
                  trained_at=f"{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}")
        print(f"学習完了 {n}レース  ブレンド a={m.blend[0]:.3f} b={m.blend[1]:.3f}")
        # 市場との差を直接学ぶ残差モデル（判定ではこちらを優先して使う）。学習に使っていない期間での成績も記録する
        from keirin_ev.residual import ResidualModel
        from keirin_ev.evaluate import evaluate
        g, _, _ = evaluate(D, lambda A, B: ResidualModel(l2=0.1).fit(A["T"], A["Q"], A["win_combo"]).predict(B["T"], B["Q"]))
        g0, _, _ = evaluate(D, lambda A, B: TrifectaModel().fit(A["T"], A["first"], A["second"], A["third"], A["Q"], A["win_combo"]).predict(B["T"], B["Q"]))
        rm = ResidualModel(l2=0.1).fit(D["T"], D["Q"], D["win_combo"])
        rm.to_json("models/residual.json", n_races=n, period=f"{dates.min()}〜{dates.max()}",
                   trained_at=f"{pd.Timestamp.now(tz='Asia/Tokyo'):%Y-%m-%d %H:%M}",
                   oos=dict(cut=g["cut"], races=g["races"], gain=round(g["gain"], 5), se=round(g["se"], 5),
                            gain_old=round(g0["gain"], 5), se_old=round(g0["se"], 5)))
        print(f"残差モデル 検証期間（{g['cut']}〜 {g['races']}R）で市場より +{g['gain']:.4f}±{g['se']:.4f}／レース"
              f"（旧モデル +{g0['gain']:.4f}±{g0['se']:.4f}）")
        try:                                     # 展開予想（どのラインが主導権を取るか）
            from keirin_ev import tenkai
            tenkai.train()
            tenkai.train(target="H", path=tenkai.PATH_H)   # 誘導を切って先行する選手（H）の予想（ページの展開予想用）
        except Exception as e:
            print("展開予想の学習失敗:", e)
        try:                                     # スタート予想（誰が S を取るか＝前受けライン）
            from keirin_ev import start
            start.train()
            start.train_rank()
        except Exception as e:
            print("スタート予想の学習失敗:", e)
        try:                                     # 展開シナリオ予想（判定ではこれを最優先で使う）
            from keirin_ev.scenario import train_from
            train_from(D)
        except Exception as e:
            print("展開シナリオ予想の学習失敗:", e)
    elif a.cmd == "live":                        # 当日運用（締切前判定と通知）
        from keirin_ev.live import run
        run(max_minutes=float(a.args[0]) if a.args else 340)
    elif a.cmd == "latedrift":                   # 判定時オッズ → 締切直前オッズ → 確定配当の下落を集計（日付指定は任意）
        from keirin_ev.late import drift
        drift(a.args or None)
    elif a.cmd == "ridertraits":                 # 選手ごとのクセの記録（参考）→ site/rider_traits.json
        from keirin_ev.ridertraits import build
        build(int(a.args[0]) if a.args else 365)
    elif a.cmd == "riderprofile":                # 選手の中長期評価（攻めの姿勢・番手の仕事・内容◎着順×・振り返りメモ）→ site/rider_profile.json
        from keirin_ev.riderprofile import build as rp_build
        rp_build(int(a.args[0]) if a.args else 365)
    elif a.cmd == "riderrun":                    # 選手の走りの記録（位置ごとの成績と市場・勝敗因の分類・直近6走）→ site/rider_run.json
        from keirin_ev.riderrun import build as rr_build
        rr_build(int(a.args[0]) if a.args else 730)
    elif a.cmd == "anaba":                       # 穴の狙い目（若い先行の2車単）の記録 → site/anaba.json
        from keirin_ev.anaba import build as an_build
        an_build()
    elif a.cmd == "bank":                        # バンク（競輪場）ごとの傾向（決まり手・S/B・位置・風）→ site/bank.json
        from keirin_ev.bank import build as bank_build
        bank_build()
    elif a.cmd == "ridermkt":                    # 研究テーマ10：選手ごとの市場とのずれ → site/rider_mkt.json（研究の予想で使う）
        from keirin_ev.ridermkt import build as rm_build
        rm_build()
    elif a.cmd == "riderdna":                    # 研究C：選手の走りの型（表示用）→ site/rider_dna.json
        from keirin_ev.riderdna import build as dna_build
        dna_build()
    elif a.cmd == "riderstyle":                  # 選手の走りの性格（独りよがり・突っ張り・インネバ・離れ・前を残さない）→ site/rider_style.json
        from keirin_ev.riderstyle import build as rs_build
        rs_build()
    elif a.cmd == "simrace":                     # レースシミュレーター（誰が1・2・3着か）の重み → site/sim_model.json
        from keirin_ev.simrace import build as sim_build
        sim_build()
    elif a.cmd == "evindex":                     # EV BANK独自の物差し（押し切り力・捲り届き力・番手の仕事度）→ site/ev_index.json
        from keirin_ev.evindex import build as evi_build
        evi_build()
    elif a.cmd == "replay":                      # 答え合わせのレース再現用（着順・B・S・決まり手・短評）→ site/replay/日付.json
        from keirin_ev.replay import build as rp_build
        rp_build()
    elif a.cmd == "record":                      # サイトに出した予想の実績（展開・本命・おすすめ・的中重視・ライン3人）→ site/record.json
        from keirin_ev.record import build as rec_build
        rec_build()
    elif a.cmd == "tenkai-train":                # 展開シナリオ（主導権ライン・決着）のモデルを学習 → models/tenkai_*.txt
        from keirin_ev import tenkai
        tenkai.train()
    elif a.cmd == "combo":                       # 独自データ（連携実績・番手の仕事）の集計の確認 → site/combo.json（期間・基準値・続きやすさ）
        from keirin_ev.combo import build as cb_build
        cb_build()
    elif a.cmd == "yoshu-attach":                # 作成済みの予習に独自データを付け直す（通信なし）。引数：日付（複数可）
        from keirin_ev import yoshu
        for d in a.args:
            if (yoshu.OUT_DIR / f"{d}.json").exists():
                yoshu.reattach(d)
    elif a.cmd == "zenken":                      # 作成済みの予習にネット競輪の前検コメントを付ける（予想は変えない）。引数：日付（空なら今日）
        from keirin_ev import nkcomment
        from datetime import date as _d
        for d in (a.args or [str(_d.today())]):
            nkcomment.attach(d)
    elif a.cmd == "yoshu":                       # 予習（オッズなしの予想）を作る。引数：日付（空なら明日）・nk を取り直すなら refresh・並びの無いレースだけ取り直すなら fill
        from keirin_ev import yoshu
        d = a.args[0] if a.args else (pd.Timestamp.now(tz="Asia/Tokyo") + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        yoshu.build(d, refresh_nk="refresh" in a.args[1:], fill="fill" in a.args[1:], remain="remain" in a.args[1:])
    elif a.cmd == "yoshu-train":                 # 予習のモデルを学習し直す（作戦×型の回収率も更新）
        from keirin_ev import yoshu
        yoshu.train()
    elif a.cmd == "yoshu-past":                  # 取得済みの日から予習を作り直す（通信なし）
        from keirin_ev import yoshu
        for d in a.args:
            print(d, yoshu.build_past(d))
    elif a.cmd == "sitedocs":                    # ページ用の文書ファイルを書き出す
        from keirin_ev.site import split_docs
        print(" ".join(split_docs()))
    elif a.cmd == "report":                      # スマホで見るレポート(Markdown)
        cmd_report(con, a)
    elif a.cmd == "upset":                       # 波乱度（荒れ／堅い）の学習と検証 → reports/upset.md
        from keirin_ev.upset import report as upset_report
        upset_report(con)
    elif a.cmd == "linecollapse":                # ライン崩壊確率と選手の条件つきのクセの検証 → reports/linecollapse.md
        from keirin_ev.linecollapse import report as lc_report
        lc_report(con)
    elif a.cmd == "market":
        r1, r2 = market_report(con)
        print(r1.to_string()); print(); print(r2.to_string())
    elif a.cmd == "backtest":
        cmd_backtest(con, a)
    elif a.cmd == "predict":
        a.race_id = a.args[0]; cmd_predict(con, a)
    elif a.cmd == "demo":
        cmd_demo(con, a)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
