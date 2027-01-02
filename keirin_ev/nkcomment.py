"""ネット競輪の「選手コメント」（前検日の談話）

  選手コメント : /race/player_comment/?race_id=YYYYMMDD + 場コード2桁 + R番号2桁
取得の方針は netkeirin.py と同じ（保存・間隔をあける）。
オッズパークは GitHub Actions からのアクセスが全部 403 だったので、ネット競輪から取る（2027/01 確認）。
"""
import re
import json
import html as _html

from .netkeirin import fetch, nk_race_id


def parse(html):
    """選手コメントのページ → {車番: コメント}"""
    out = {}
    i = html.find('class="Player_Comment"')
    if i < 0:
        return out
    body = html[i: html.find("</table>", i)]
    car = None
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
        m = re.search(r'class="Waku\d+"[^>]*>\s*(\d+)\s*<', tr)
        if m:
            car = int(m.group(1)); continue
        c = re.search(r'class="Comment_Cell"[^>]*>(.*?)</div>', tr, re.S)
        if c and car is not None:
            t = re.sub(r"<[^>]+>", " ", c.group(1))
            t = re.sub(r"\s+", " ", _html.unescape(t)).strip()
            if t:
                out[car] = t
            car = None
    return out


def fetch_race(rid, race_no, date, refresh=True):
    """1レース分の前検コメント {車番: コメント}。当日は出たばかりのこともあるので既定で取り直す"""
    nid = nk_race_id(rid, race_no, date)
    return parse(fetch(f"/race/player_comment/?race_id={nid}", refresh=refresh))


def attach(date, log=print):
    """作成済みの予習（site/yoshu/日付.json）に前検コメントを付ける。予想・買い目は変えない"""
    from . import yoshu, netkeirin
    netkeirin.SLEEP_SEC = 1.0
    f = yoshu.OUT_DIR / f"{date}.json"
    if not f.exists():
        log(f"{date}: 予習がまだない"); return 0
    doc = json.loads(f.read_text(encoding="utf-8"))
    got = 0
    for r in doc["races"]:
        try:
            cm = fetch_race(r["race_id"], r["race_no"], date)
        except Exception as e:
            log(f"  {r.get('venue')}{r.get('race_no')}R 前検コメントなし: {e}"); continue
        for x in r["riders"]:
            if cm.get(int(x["car"])):
                x["zenken"] = cm[int(x["car"])]; got += 1
    f.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"{date}: 前検コメント {got}人分を付けた（{len(doc['races'])}レース）")
    return got
