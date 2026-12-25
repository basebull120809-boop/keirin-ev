"""Kドリームス 収集アダプタ

URL規則（2026/11 時点で確認）
  開催一覧   : /kaisai/YYYY/MM/DD/
  結果一覧   : /{場}/raceresult/{開催ID14}/       開催ID14 = 場2桁+年月6桁+初日2桁+日目2桁+"00"
  出走表詳細 : /{場}/racedetail/{レースID16}/     レースID16 = 開催ID14の"00"をR番号4桁に
  結果       :  同 ?pageType=KS_RACE_CARD_PAGE_TYPE_SHOW_RESULT
  3連単オッズ:  同 ?pageType=odds&kakeshikiType=3rentan   (1着ごとに 2着×3着 の格子)

方針
  - 取得したHTMLはすべて data/html/ に保存し、解析は保存済みHTMLから行う
    （解析ロジックを直しても再アクセス不要。サイトへの負荷も最小）
  - アクセス間隔は SLEEP_SEC 秒以上
  - サイトの利用規約を確認のうえ、個人利用の範囲で使うこと
"""
import os
import re
import time
import hashlib
from pathlib import Path
import pandas as pd

BASE = "https://keirin.kdreams.jp"
SLEEP_SEC = float(os.environ.get("KEIRIN_SLEEP", "2.0"))
CACHE = Path(os.environ.get("KEIRIN_CACHE", "data/html"))
UA = "Mozilla/5.0 (personal research; keirin_ev)"

# バンク周長（不明な場は400扱い。必要に応じて修正）
BANK = {"matsudo": 333, "odawara": 333, "ito": 333, "nara": 333, "hofu": 333,
        "toyama": 333, "maebashi": 335, "utsunomiya": 500, "omiya": 500,
        "kochi": 500}

VENUE_JA = dict(
    hakodate="函館", aomori="青森", iwakitaira="いわき平", yahiko="弥彦", maebashi="前橋",
    toride="取手", utsunomiya="宇都宮", omiya="大宮", seibuen="西武園", keiokaku="京王閣",
    tachikawa="立川", matsudo="松戸", chiba="千葉", kawasaki="川崎", hiratsuka="平塚",
    odawara="小田原", ito="伊東", shizuoka="静岡", nagoya="名古屋", gifu="岐阜",
    ogaki="大垣", toyohashi="豊橋", toyama="富山", matsusaka="松阪", yokkaichi="四日市",
    fukui="福井", nara="奈良", mukomachi="向日町", wakayama="和歌山", kishiwada="岸和田",
    tamano="玉野", hiroshima="広島", hofu="防府", takamatsu="高松", komatsushima="小松島",
    kochi="高知", matsuyama="松山", kokura="小倉", kurume="久留米", takeo="武雄",
    sasebo="佐世保", beppu="別府", kumamoto="熊本")

JIRIKI = ("逃", "先行", "押え先", "両", "自在", "まくり", "捲")   # 自力型
_session = None


# ---------------- 取得（キャッシュ付き） ----------------
def fetch(path, refresh=False):
    import requests
    global _session
    url = path if path.startswith("http") else BASE + path
    key = hashlib.md5(url.encode()).hexdigest()
    f = CACHE / f"{key}.html"
    if f.exists() and not refresh:
        return f.read_text(encoding="utf-8")
    if _session is None:
        _session = requests.Session()
    time.sleep(SLEEP_SEC)
    for k in range(3):                         # 応答待ちで止まりやすいので、短めに切って3回まで取り直す
        try:
            r = _session.get(url, headers={"User-Agent": UA}, timeout=15)
            if r.status_code < 500:
                break
            err = RuntimeError(f"HTTP {r.status_code}: {url}")
        except (requests.Timeout, requests.ConnectionError) as e:
            err = e
        if k == 2:
            raise err
        time.sleep(3 * (k + 1))
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {url}")
    r.encoding = r.apparent_encoding or "utf-8"
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(r.text, encoding="utf-8")
    (CACHE / "index.tsv").open("a", encoding="utf-8").write(f"{key}\t{url}\n")
    return r.text


def soup(html):
    from bs4 import BeautifulSoup
    return BeautifulSoup(html, "lxml")


def _txt(el):
    return re.sub(r"\s+", " ", el.get_text(" ", strip=True)) if el else ""


def _num(s):
    s = str(s).replace(",", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


# ---------------- レース一覧 ----------------
def _kaisai_date(kid):
    """開催ID14 → その日の日付。場2+年月6+初日2+日目2+00（従来）
    2026-12-24 以降に始まった開催は 場2+年月6+初日2+01+日目-1（2日目が …0101、3日目が …0102）。
    従来の式では2日目以降も初日の日付になり、当日のレースを取りこぼして翌日のレースを当日として扱っていた"""
    start = pd.Timestamp(f"{kid[2:6]}-{kid[6:8]}-{kid[8:10]}")
    return start + pd.Timedelta(days=int(kid[10:12]) - 1 + int(kid[12:14] or 0))


def race_ids_of_day(date):
    """date 'YYYY-MM-DD' → [(場slug, レースID16)]  その日に行われたレースだけ"""
    y, m, d = date.split("-")
    html = fetch(f"/kaisai/{y}/{m}/{d}/")
    target = pd.Timestamp(date)
    kaisai = {(v, k) for v, k in re.findall(r"/([a-z]+)/(?:raceresult|racecard)/(\d{14})/", html)
              if _kaisai_date(k) == target}
    out = []
    for venue, kid in sorted(kaisai):
        rhtml = fetch(f"/{venue}/raceresult/{kid}/")
        rids = sorted(set(re.findall(rf"/{venue}/racedetail/({kid[:12]}\d{{4}})/", rhtml)))
        out += [(venue, r) for r in rids if _kaisai_date(r[:14]) == target]   # 前日分のレースへのリンクも載るので除く
    return out


# ---------------- レースページ（出走表・ライン・オッズ・結果が1ページに入っている） ----------------
def parse_entries(s, rid):
    tbl = s.find("table", class_="racecard_table")
    if tbl is None:
        raise ValueError("出走表テーブルが見つかりません")
    rows = []
    for tr in tbl.find_all("tr"):
        num = tr.find("td", class_="num")
        rider = tr.find("td", class_="rider")
        if not num or not rider:
            continue
        tds = tr.find_all("td")
        i = tds.index(rider)
        rest = [td.get_text(strip=True) for td in tds[i + 1:]]
        parts = rider.get_text("|", strip=True).split("|")
        info = parts[1].split("/") if len(parts) > 1 else [None, None, None]
        # 級班 脚質 ギヤ 得点 S B 逃 捲 差 マ 1着 2着 3着 着外 勝率 2連対率 3連対率
        if len(rest) < 17:
            continue
        g = lambda k: _num(rest[k])
        rows.append(dict(race_id=rid, car=int(num.get_text(strip=True)),
                         name=parts[0].replace(" ", ""),
                         pref=(info[0] or "").replace("\u3000", "").replace(" ", ""),
                         age=_num(info[1]) if len(info) > 1 else None,
                         term=_num(info[2]) if len(info) > 2 else None,
                         **{"class": rest[0]}, style=rest[1], gear=g(2), score=g(3),
                         s_cnt=g(4), back_cnt=g(5), nige=g(6), makuri=g(7), sashi=g(8),
                         mark=g(9), n1=g(10), n2=g(11), n3=g(12), nout=g(13),
                         win_rate=g(14), ren_rate=g(15), san_rate=g(16)))
    if not rows:
        raise ValueError("出走表の行が読めません")
    return pd.DataFrame(rows).drop_duplicates("car")


def parse_lines(s, entries):
    """並び予想: span.icon_p.space がライン区切り"""
    box = s.find("div", class_="line_position")
    lines, cur = [], []
    if box:
        for sp in box.find_all("span", class_="icon_p", recursive=False):
            if "space" in (sp.get("class") or []):
                if cur:
                    lines.append(cur); cur = []
                continue
            inner = sp.find_all("span")
            if inner and re.fullmatch(r"[1-9]", inner[0].get_text(strip=True)):
                cur.append(int(inner[0].get_text(strip=True)))
        if cur:
            lines.append(cur)
    rec = {c: (li, p, len(ln)) for li, ln in enumerate(lines) for p, c in enumerate(ln, 1)}
    nxt = len(lines)
    out = entries[["race_id", "car"]].copy()
    ids, pos, size = [], [], []
    for c in out["car"]:
        if c in rec:
            l, p, z = rec[c]
        else:                       # 並びに無い選手は単騎扱い
            l, p, z = nxt, 1, 1; nxt += 1
        ids.append(l); pos.append(p); size.append(z)
    out["line_id"], out["line_pos"], out["line_size"] = ids, pos, size
    return out


TIP_SCORE = {"◎": 3.0, "○": 2.0, "▲": 1.5, "△": 1.0, "注": 1.0, "×": 0.5}


def parse_yosou(s, rid):
    """アオケイ記者の予想（Kドリームス独自）：予想印・総評・好気合・展開予想の戦法・選手コメント"""
    cols = ["race_id", "car", "tip", "evaluation", "kiai", "tactic", "comment"]
    rec = {}
    tbl = s.find("table", class_="racecard_table")
    for tr in (tbl.find_all("tr") if tbl else []):
        num = tr.find("td", class_="num")
        if not num or not re.fullmatch(r"\d", num.get_text(strip=True)):
            continue
        c = int(num.get_text(strip=True))
        tip = _txt(tr.find("td", class_="tip"))
        ev = _num(_txt(tr.find("td", class_="evaluation")))
        kiai = tr.find("td", class_="kiai")
        rec[c] = dict(race_id=rid, car=c, tip=tip or None, evaluation=ev,
                      kiai=1.0 if kiai and (_txt(kiai) or kiai.find(["span", "img", "i"])) else 0.0)
    box = s.find("div", class_="line_position")
    if box:
        for sp in box.find_all("span", class_="icon_p", recursive=False):
            inner = sp.find_all("span")
            if inner and re.fullmatch(r"[1-9]", inner[0].get_text(strip=True)):
                c = int(inner[0].get_text(strip=True))
                tac = " ".join(x.get_text(strip=True) for x in inner[1:]).strip() or None
                rec.setdefault(c, dict(race_id=rid, car=c))["tactic"] = tac
    tt = s.find("table", class_="tipster_table")
    if tt:
        nums = tt.find("tr", class_="num"); com = tt.find("tr", class_="comment")
        if nums and com:
            cars = [int(td.get_text(strip=True)) for td in nums.find_all("td") if td.get_text(strip=True).isdigit()]
            texts = [_txt(td) for td in com.find_all("td")]
            for c, t in zip(cars, texts):
                rec.setdefault(c, dict(race_id=rid, car=c))["comment"] = t or None
    return pd.DataFrame(list(rec.values()), columns=cols)


def parse_odds(s, rid):
    box = s.find(id="JS_ODDSCONTENTS_3rentan")
    if box is None:
        return pd.DataFrame(columns=["race_id", "combo", "odds", "snapshot"])
    rows = []
    for t in box.find_all("table", class_="odds_table"):
        num = t.find("span", class_="number")
        if not num:
            continue
        first = int(num.get_text(strip=True))
        trs = t.find_all("tr")
        cols = [int(th.get_text(strip=True)) for th in trs[1].find_all("th")
                if re.fullmatch(r"[1-9]", th.get_text(strip=True))]
        for tr in trs[3:]:
            ths = tr.find_all("th")
            if not ths or not re.fullmatch(r"[1-9]", ths[0].get_text(strip=True)):
                continue
            third = int(ths[0].get_text(strip=True))      # 行=3着、列=2着
            for second, td in zip(cols, tr.find_all("td")):
                o = _num(td.get_text(strip=True))
                if o and len({first, second, third}) == 3:
                    rows.append((rid, f"{first}-{second}-{third}", o, "final"))
    return pd.DataFrame(rows, columns=["race_id", "combo", "odds", "snapshot"]).drop_duplicates("combo")


def parse_odds_exacta(s, rid):
    """2車単オッズ。表は 列=1着・行=2着"""
    box = s.find(id="JS_ODDSCONTENTS_2shatan")
    rows = []
    t = box.find("table", class_="odds_table") if box else None
    if t is not None:
        trs = t.find_all("tr")
        cols = [int(th.get_text(strip=True)) for th in trs[0].find_all("th")
                if re.fullmatch(r"[1-9]", th.get_text(strip=True))]
        for tr in trs[2:]:
            th = tr.find("th")
            if not th or not re.fullmatch(r"[1-9]", th.get_text(strip=True)):
                continue
            second = int(th.get_text(strip=True))
            for first, td in zip(cols, tr.find_all("td")):
                o = _num(td.get_text(strip=True))
                if o and first != second:
                    rows.append((rid, f"{first}-{second}", o))
    return pd.DataFrame(rows, columns=["race_id", "combo", "odds"]).drop_duplicates("combo")


def parse_odds_quinella(s, rid):
    """2車複オッズ。下三角の表で 列=小さい車番・行=大きい車番"""
    box = s.find(id="JS_ODDSCONTENTS_2shahuku")
    rows = []
    t = box.find("table", class_="odds_table") if box else None
    if t is not None:
        trs = t.find_all("tr")
        cols = [int(th.get_text(strip=True)) for th in trs[0].find_all("th")
                if re.fullmatch(r"[1-9]", th.get_text(strip=True))]
        for tr in trs[2:]:
            th = tr.find("th")
            if not th or not re.fullmatch(r"[1-9]", th.get_text(strip=True)):
                continue
            b = int(th.get_text(strip=True))
            for a, td in zip(cols, tr.find_all("td")):
                o = _num(td.get_text(strip=True))
                if o and a != b:
                    x, y = sorted((a, b))
                    rows.append((rid, f"{x}={y}", o))
    return pd.DataFrame(rows, columns=["race_id", "combo", "odds"]).drop_duplicates("combo")


def parse_odds_trio(s, rid):
    """3連複オッズ。1番小さい車番ごとの表に 2番目(rowspan)×3番目"""
    box = s.find(id="JS_ODDSCONTENTS_3renhuku")
    rows = []
    for t in (box.find_all("table", class_="odds_table") if box else []):
        trs = t.find_all("tr")
        if not trs:
            continue
        a = _num(trs[0].get_text(strip=True))
        if not a:
            continue
        b = None
        for tr in trs[2:]:
            ths = tr.find_all("th")
            td = tr.find("td")
            if not ths or td is None:
                continue
            if len(ths) == 2:
                b = int(ths[0].get_text(strip=True)); c = int(ths[1].get_text(strip=True))
            else:
                c = int(ths[0].get_text(strip=True))
            o = _num(td.get_text(strip=True))
            if o and b and len({int(a), b, c}) == 3:
                x = sorted((int(a), b, c))
                rows.append((rid, f"{x[0]}={x[1]}={x[2]}", o))
    return pd.DataFrame(rows, columns=["race_id", "combo", "odds"]).drop_duplicates("combo")


def parse_odds_wide(s, rid):
    """ワイドのオッズ。表は2車複と同じ下三角（列=小さい車番・行=大きい車番）で、セルは「下限-上限」の幅。
    odds=下限（控えめに見る）, odds_hi=上限。ワイドの箱が無いページでは空"""
    box = None
    for key in ("JS_ODDSCONTENTS_wide", "JS_ODDSCONTENTS_WIDE"):
        box = box or s.find(id=key)
    if box is None:
        box = s.find(id=re.compile(r"JS_ODDSCONTENTS_.*wide", re.I))
    rows = []
    t = box.find("table", class_="odds_table") if box else None
    if t is not None:
        trs = t.find_all("tr")
        cols = [int(th.get_text(strip=True)) for th in trs[0].find_all("th")
                if re.fullmatch(r"[1-9]", th.get_text(strip=True))]
        for tr in trs[2:]:                       # 2車複と同じく、見出しの2行を飛ばす
            th = tr.find("th")
            if not th or not re.fullmatch(r"[1-9]", th.get_text(strip=True)):
                continue
            b = int(th.get_text(strip=True))
            for a, td in zip(cols, tr.find_all("td")):
                v = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", td.get_text(" ", strip=True).replace(",", ""))]
                v = v[:2]                                    # 「下限-上限」の2つだけ見る
                if v and a != b and v[0] >= 1.0:
                    x, y = sorted((a, b))
                    rows.append((rid, f"{x}={y}", min(v), max(v)))
    return pd.DataFrame(rows, columns=["race_id", "combo", "odds", "odds_hi"]).drop_duplicates("combo")


def parse_wide_refunds(rt):
    """払戻表のワイド欄（最大3組・同着ならそれ以上）→ dict(wide_combos="1=2|1=3|2=3", wide_payouts="150|220|300")"""
    cs, ps = [], []
    for el in rt.find_all(["td", "th"]):
        if "wide" not in (el.get("class") or []):
            continue
        for dl in el.find_all("dl"):
            dt, dd = dl.find("dt"), dl.find("dd")
            if not dt or not dd:
                continue
            m = re.fullmatch(r"([1-9])\s*[=＝-]\s*([1-9])", dt.get_text(strip=True))
            pay = re.search(r"([\d,]+)円", dd.get_text())
            if m and pay:
                x, y = sorted((int(m.group(1)), int(m.group(2))))
                cs.append(f"{x}={y}"); ps.append(pay.group(1).replace(",", ""))
    return dict(wide_combos="|".join(cs), wide_payouts="|".join(ps)) if cs else {}


def parse_refunds(s):
    """払戻表から 2車単・2車複・3連複 の組と払戻（100円あたり）。同着などで複数あれば最初の1つ
    表は1行目に 見出し(th)＋複、2行目に同じ順で 単 が並ぶ（2行目には見出しが無い）"""
    rt = s.find("table", class_="refund_table")
    out = {}
    if rt is None:
        return out
    trs = rt.find_all("tr")
    heads, cells = [], {}
    for i, tr in enumerate(trs[:2]):
        head, k = None, 0
        for el in tr.find_all(["th", "td"], recursive=False):
            if el.name == "th":
                head = el.get_text("", strip=True)
                if i == 0:
                    heads.append(head)
                continue
            dls = el.find_all("dl")
            if not dls or "wide" in (el.get("class") or []):
                continue
            g = head if i == 0 else (heads[k] if k < len(heads) else "")
            k += 1
            cells[(g, "複" if i == 0 else "単")] = dls
    def first(dls, pat):
        for dl in dls:
            dt, dd = dl.find("dt"), dl.find("dd")
            if dt and dd and re.fullmatch(pat, dt.get_text(strip=True)):
                pay = re.search(r"([\d,]+)円", dd.get_text())
                return dt.get_text(strip=True), int(pay.group(1).replace(",", "")) if pay else None
        return None
    for (g, sub), dls in cells.items():
        if "車" in g and sub == "単":
            r = first(dls, r"[1-9]-[1-9]")
            if r:
                out.update(ex_combo=r[0], ex_payout=r[1])
        if "車" in g and sub == "複":
            r = first(dls, r"[1-9]=[1-9]")
            if r:
                out.update(qn_combo=r[0], qn_payout=r[1])
        if "3" in g and sub == "複":
            r = first(dls, r"[1-9]=[1-9]=[1-9]")
            if r:
                out.update(trio_combo=r[0], trio_payout=r[1])
    try:
        out.update(parse_wide_refunds(rt))
    except Exception:
        pass
    return out


def parse_result(s, rid):
    rt = s.find("table", class_="refund_table")
    if rt is None:
        return None
    for dl in rt.find_all("dl"):
        dt, dd = dl.find("dt"), dl.find("dd")
        if not dt or not dd:
            continue
        m = re.fullmatch(r"([1-9])-([1-9])-([1-9])", dt.get_text(strip=True))
        if m:
            pay = re.search(r"([\d,]+)円", dd.get_text())
            pop = re.search(r"\((\d+)\)", dd.get_text())
            return dict(race_id=rid, first=int(m.group(1)), second=int(m.group(2)),
                        third=int(m.group(3)),
                        tri_payout=int(pay.group(1).replace(",", "")) if pay else None,
                        tri_pop=int(pop.group(1)) if pop else None, **parse_refunds(s))
    return None


def parse_race_info(s):
    t = _txt(s.find("p", class_="weather")) if s.find("p", class_="weather") else ""
    w = re.search(r"風速\s*([\d.]+)", t)
    wx = re.search(r"天候\s*(\S+?)/", t)
    return dict(wind=float(w.group(1)) if w else None, weather=wx.group(1) if wx else None)


def parse_deadline(s):
    """投票締切 'HH:MM'（ミッドナイトの 24:xx も可）→ (時, 分)"""
    dl = s.find("dl", class_="time")
    if not dl:
        return None
    for dt in dl.find_all("dt"):
        if "締切" in dt.get_text():
            m = re.search(r"(\d{1,2}):(\d{2})", dt.find_next("dd").get_text())
            if m:
                return int(m.group(1)), int(m.group(2))
    return None


def parse_finish(s, rid):
    """全着順・着差・上がり・決まり手・S/B・勝敗因（「赤板逃切り」「先行捲られ」など）"""
    t = s.find("table", class_="result_table")
    rows = []
    if t is None:
        return pd.DataFrame(rows)
    for tr in t.find_all("tr"):
        num = tr.find("td", class_="num")
        if not num:
            continue
        tds = [td.get_text(strip=True) for td in tr.find_all("td")]
        i = [td for td in tr.find_all("td")].index(num)
        rank = tds[i - 1] if i >= 1 else ""
        rest = tds[i + 1:]
        rows.append(dict(race_id=rid, car=int(num.get_text(strip=True)),
                         rank=int(rank) if rank.isdigit() else None, rank_txt=rank,
                         margin=rest[1] if len(rest) > 1 else None,
                         agari=_num(rest[2]) if len(rest) > 2 else None,
                         kimarite=rest[3] if len(rest) > 3 else None,
                         sb=rest[4] if len(rest) > 4 else None,
                         reason=(rest[5] or None) if len(rest) > 5 else None))   # 空欄は None（空文字だと「取れた」扱いになり、毎回取り直してしまう）
    return pd.DataFrame(rows)


def parse_history(s, rid):
    """今場所・前場所・前々場所の 日付/種目/着順/上がり（この日より前のものだけ）"""
    t = s.find("table", class_="past_racecard_table")
    rows = []
    if t is None:
        return pd.DataFrame(rows)
    race_date = _kaisai_date(rid[:14])
    for tr in t.find_all("tr"):
        num = tr.find("td", class_="num")
        if not num:
            continue
        car = int(num.get_text(strip=True))
        cells = tr.find_all("td")
        for which, cell in zip(["今", "前", "前々"], cells[-3:]):
            tok = [x for x in cell.get_text("|", strip=True).split("|") if x]
            for k, x in enumerate(tok):
                m = re.fullmatch(r"(\d{1,2})/(\d{1,2})", x)
                if not m or k + 2 >= len(tok):
                    continue
                mo, dd = int(m.group(1)), int(m.group(2))
                y = race_date.year - (1 if mo > race_date.month else 0)
                try:
                    d = pd.Timestamp(year=y, month=mo, day=dd)
                except ValueError:
                    continue
                if d >= race_date:
                    continue
                rank = tok[k + 2]
                ag = _num(tok[k + 3]) if k + 3 < len(tok) else None
                rows.append(dict(race_id=rid, car=car, which=which, date=d.strftime("%Y-%m-%d"),
                                 event=tok[k + 1], rank=int(re.sub(r"\D", "", rank)) if re.search(r"\d", rank) else None,
                                 rank_txt=rank, agari=ag))
    return pd.DataFrame(rows)


def parse_race(html, rid, extra=False):
    s = soup(html)
    ent = parse_entries(s, rid)
    ent = ent.merge(parse_lines(s, ent), on=["race_id", "car"], how="left")
    try:
        ent = ent.merge(parse_yosou(s, rid).drop(columns="race_id"), on="car", how="left")
    except Exception:                          # 予想欄が無い・形が変わったときも出走表は使う
        pass
    out = (ent, parse_odds(s, rid), parse_result(s, rid), parse_race_info(s))
    if extra:
        return out + (parse_finish(s, rid), parse_history(s, rid))
    return out


# ---------------- 1日分 ----------------
def check(rid, ent, od, res):
    n = len(ent); exp = n * (n - 1) * (n - 2)
    msg = f"選手{n} ライン{ent['line_id'].nunique()} オッズ{len(od)}/{exp}"
    ok = len(od) == exp
    if res:
        combo = f"{res['first']}-{res['second']}-{res['third']}"
        hit = od.loc[od["combo"] == combo, "odds"]
        o = float(hit.iloc[0]) if len(hit) else None
        msg += f" 結果{combo} 払戻{res['tri_payout']}円 / 表のオッズ{o}"
        if o and res["tri_payout"]:
            ok &= abs(o * 100 - res["tri_payout"]) / res["tri_payout"] < 0.02
    else:
        msg += " 結果なし"; ok = False
    return ok, msg


class KdreamsCollector:
    name = "kdreams"

    def fetch_day(self, date, log=print):
        R, E, RES, OD, FIN, HIS, OX, OT, OQ, OW = [], [], [], [], [], [], [], [], [], []
        n_ok = 0
        ids = race_ids_of_day(date)
        for venue, rid in ids:
            try:
                html = fetch(f"/{venue}/racedetail/{rid}/")
                ent, od, res, info, fin, his = parse_race(html, rid, extra=True)
                sp = soup(html)
                OX.append(parse_odds_exacta(sp, rid)); OT.append(parse_odds_trio(sp, rid))
                OQ.append(parse_odds_quinella(sp, rid))
                try:                                   # ワイドは読めなくても他の取得は止めない
                    OW.append(parse_odds_wide(sp, rid))
                except Exception:
                    pass
            except Exception as e:                     # 1レースの失敗で止めない
                log(f"  ! {venue} {rid} 解析失敗: {e}")
                continue
            FIN.append(fin); HIS.append(his)
            ok, msg = check(rid, ent, od, res)
            n_ok += ok
            if not ok:
                log(f"  要確認 {venue} {int(rid[-4:])}R {msg}")
            R.append(dict(race_id=rid, date=date, venue=venue, race_no=int(rid[-4:]),
                          grade=ent["class"].iloc[0] if len(ent) else None,
                          n_riders=len(ent), bank_len=BANK.get(venue, 400), **info))
            E.append(ent); OD.append(od)
            if res:
                RES.append(res)
        log(f"  {len(ids)}レース中 {n_ok} レース完全一致（オッズ×100＝払戻）")
        cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
        return dict(races=pd.DataFrame(R), entries=cat(E),
                    results=pd.DataFrame(RES), odds_trifecta=cat(OD),
                    finish=cat(FIN), history=cat(HIS),
                    odds_exacta=cat(OX), odds_trio=cat(OT), odds_quinella=cat(OQ), odds_wide=cat(OW))


def probe(dates, log=print):
    """何年前まで取れるかの確認。各日付の先頭3レースを取得して検証"""
    for d in dates:
        try:
            ids = race_ids_of_day(d)
        except Exception as e:
            log(f"{d}: 開催一覧が取得できません ({e})"); continue
        log(f"{d}: {len(ids)}レース")
        for venue, rid in ids[:3]:
            try:
                ent, od, res, info = parse_race(fetch(f"/{venue}/racedetail/{rid}/"), rid)
                ok, msg = check(rid, ent, od, res)
                log(f"   {'OK ' if ok else 'NG '}{venue} {int(rid[-4:])}R {msg} 風{info['wind']}")
            except Exception as e:
                log(f"   NG {venue} {rid} 解析失敗 {e}")


def probe_pages(date, out="debug/pages", log=print):
    """Kドリームスのレースページにある「独自データ」のタブを調べる。
    1レース分のページと、そこから辿れるタブ（pageType=...）・関連ページを保存し、一覧を出す"""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    ids = race_ids_of_day(date)
    if not ids:
        log(f"{date}: レースなし"); return
    venue, rid = ids[len(ids) // 2]
    base = f"/{venue}/racedetail/{rid}/"
    html = fetch(base, refresh=True)
    (out / "racedetail.html").write_text(html, encoding="utf-8")
    links = sorted(set(re.findall(r'href="([^"#]*(?:pageType=|/' + venue + r'/)[^"#]*)"', html)))
    tabs = sorted(set(re.findall(r"pageType=([A-Za-z_0-9]+)", html)))
    log(f"{venue} {rid}  タブ: {', '.join(tabs)}")
    (out / "links.txt").write_text("\n".join(links), encoding="utf-8")
    for t in tabs[:15]:
        try:
            h = fetch(f"{base}?pageType={t}", refresh=True)
            (out / f"tab_{t}.html").write_text(h, encoding="utf-8")
            sp = soup(h)
            heads = [_txt(x)[:40] for x in sp.find_all(["h2", "h3", "h4"])][:12]
            log(f"  {t}: {len(h)//1024}KB  見出し: {' / '.join(heads)}")
        except Exception as e:
            log(f"  {t}: 失敗 {e}")


def yosou_fill(n_days=2, log=print):
    """取得済みの日のうち記者予想（tip）が無い日を新しい順に n_days 日分、取り直して entries に足す"""
    from . import store
    done = 0
    for d in sorted(store.collected_dates(), reverse=True):
        if done >= n_days:
            break
        e = store.read(d, "entries")
        if e.empty or ("tip" in e and e["tip"].notna().any()):
            continue
        rc = store.read(d, "races")
        Y = []
        for venue, rid in rc[["venue", "race_id"]].astype(str).values:
            try:
                Y.append(parse_yosou(soup(fetch(f"/{venue}/racedetail/{rid}/")), rid))
            except Exception as ex:
                log(f"  ! {rid} 予想の取得失敗: {ex}")
        if not Y:
            continue
        y = pd.concat(Y, ignore_index=True)
        y["race_id"] = y["race_id"].astype(str)
        e = e.drop(columns=[c for c in y.columns if c not in ("race_id", "car") and c in e])
        e = e.merge(y, on=["race_id", "car"], how="left")
        e.to_csv(store.day_dir(d) / "entries.csv.gz", index=False, compression="gzip")
        log(f"{d}: 記者予想 {y['tip'].notna().sum()}件 / {len(e)}選手")
        done += 1
    return done


def reason_fill(n_days=3, log=print):
    """取得済みの日のうち勝敗因（finish.reason）が無い日を新しい順に n_days 日分、取り直して finish に足す。
    誰がレースを動かしたか（先行した＝最終ホームを先頭で通過した選手）を勝敗因の文字から拾うために使う"""
    from . import store
    done = 0
    for d in sorted(store.collected_dates(), reverse=True):
        if done >= n_days:
            break
        f = store.read(d, "finish")
        if f.empty or ("reason" in f and f["reason"].notna().any()):
            continue
        rc = store.read(d, "races")
        F = []
        for venue, rid in rc[["venue", "race_id"]].astype(str).values:
            try:
                F.append(parse_finish(soup(fetch(f"/{venue}/racedetail/{rid}/")), rid)[["race_id", "car", "reason"]])
            except Exception as ex:
                log(f"  ! {rid} 勝敗因の取得失敗: {ex}")
        if not F:
            continue
        y = pd.concat(F, ignore_index=True)
        y["race_id"] = y["race_id"].astype(str)
        y["reason"] = y["reason"].where(y["reason"].astype(str).str.strip().ne(""))   # 空欄は欠損に
        f = f.drop(columns=[c for c in ("reason",) if c in f]).merge(y, on=["race_id", "car"], how="left")
        if not f["reason"].notna().any():          # 1件も取れなかった日は印を付けて飛ばす（毎回取り直さない）
            f["reason"] = "-"
        f.to_csv(store.day_dir(d) / "finish.csv.gz", index=False, compression="gzip")
        log(f"{d}: 勝敗因 {y['reason'].notna().sum()}件 / {len(f)}選手")
        done += 1
    return done
