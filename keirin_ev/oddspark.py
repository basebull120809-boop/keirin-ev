"""オッズパーク「競輪予想」（前検日の選手コメント・記者予想）の調査

やること（保存だけ。解析は中身を見てから書く）
  1. robots.txt を取り、Disallow を守る（禁止されたパスにはアクセスしない）
  2. 予想の一覧（/keirin/yosou/ と 月別 /keirin/yosou/YYYY/MM/）から、場・日ごとの予想ページのリンクを拾う
       例: /keirin/yosou/{場}/{年}/{月日}.html   /keirin/auth-yosou/{場}/{年}/{月日}.html（会員向けかどうかを確かめる）
  3. 新しいものから数枚を保存し、コメントらしい用語がどれだけ出るか・ログインを求められるかを記録する
保存先: debug/oddspark/（HTMLは先頭40万字）。アクセス間隔は SLEEP_SEC 秒以上。
"""
import re
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse

from .sources import _get, WORDS

TOP = "https://www.oddspark.com"
WORDS2 = WORDS + ["前検", "コメント", "談話", "状態", "調子", "ログイン", "会員", "並び予想", "◎", "○", "▲"]
PAT = r'href="((?:https://www\.oddspark\.com)?/keirin/(?:auth-)?yosou/[a-z]+/\d{4}/\d{4}\.html)"'


def probe(date=None, out="debug/oddspark", log=print, per_kind=3):
    import requests
    import pandas as pd
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    st, _, txt = _get(sess, TOP + "/robots.txt")
    dis = re.findall(r"(?im)^\s*disallow:\s*(\S+)", txt) if st == 200 else []
    log(f"robots.txt: {st}  Disallow {len(dis)}件: {' '.join(dis)}")
    (out / "robots.txt").write_text(txt if st == 200 else "", encoding="utf-8")
    ok = lambda u: not any(d and urlparse(u).path.startswith(d.rstrip("*")) for d in dis)
    summary = dict(robots=st, disallow=dis, pages=[])

    def save(u):
        if not ok(u):
            log(f"   {u}: robots.txt で禁止のため取得しない"); return ""
        st, final, h = _get(sess, u)
        fn = re.sub(r"[^a-z0-9]+", "_", u.lower().split("//", 1)[-1])[:90]
        if st == 200:
            (out / f"{fn}.html").write_text(h[:400000], encoding="utf-8")
        w = {k: h.count(k) for k in WORDS2 if h.count(k)}
        log(f"   {u} → {st} {final if final != u else ''} {len(h)//1024}KB 用語 {w}")
        summary["pages"].append(dict(url=u, status=st, final=final, kb=len(h) // 1024, words=w))
        return h if st == 200 else ""

    d = pd.Timestamp(date) if date else pd.Timestamp.now(tz="Asia/Tokyo").tz_localize(None)
    idx = [TOP + "/keirin/yosou/", TOP + "/keirin/"]
    for k in (0, 1):
        m = (d - pd.DateOffset(months=k))
        idx.append(f"{TOP}/keirin/yosou/{m:%Y}/{m:%m}/")
    links = []
    for u in idx:
        h = save(u)
        links += [urljoin(TOP, l) for l in re.findall(PAT, h)]
    links = list(dict.fromkeys(links))
    key = lambda u: re.search(r"/(\d{4})/(\d{4})\.html", u).groups()
    links.sort(key=key, reverse=True)
    log(f"予想ページの候補 {len(links)}件: {' '.join(links[:10])}")
    for kind in ("/keirin/yosou/", "/keirin/auth-yosou/"):
        for u in [l for l in links if kind in l][:per_kind]:
            save(u)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
