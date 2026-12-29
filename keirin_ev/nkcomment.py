"""ネット競輪の「選手コメント」（前検日の談話）と出走表の並び予想 ── 前受け予想の材料（調査段階）

  選手コメント : /race/player_comment/?race_id=YYYYMMDD + 場コード2桁 + R番号2桁
取得の方針は netkeirin.py と同じ（保存・2秒以上の間隔）。
"""
import re
from pathlib import Path

from .netkeirin import fetch, nk_race_id


def probe(out="debug/nkcomment", log=print):
    """今日・昨日・1か月前・半年前・1年前のレースで、選手コメントのページが読めるかと、HTMLの形を保存する"""
    import pandas as pd
    from datetime import date, timedelta
    from . import store
    Path(out).mkdir(parents=True, exist_ok=True)
    days = [date.today() - timedelta(days=k) for k in (1, 2, 30, 180, 365)]
    for d in days:
        ds = str(d)
        try:
            e = store.read(ds, "entries")
            rc = store.read(ds, "races")
        except Exception as ex:
            log(f"{ds}: 出走表なし {ex}"); continue
        if e is None or e.empty:
            log(f"{ds}: 出走表なし"); continue
        rid = str(e["race_id"].astype(str).iloc[0]); rno = int(rid[-2:])
        rdate = rc[rc["race_id"].astype(str) == rid]["date"].iloc[0] if "date" in rc and (rc["race_id"].astype(str) == rid).any() else ds
        nid = nk_race_id(rid, rno, rdate)
        for kind, path in [("comment", f"/race/player_comment/?race_id={nid}"), ("entry", f"/race/entry/?race_id={nid}")]:
            try:
                html = fetch(path)
            except Exception as ex:
                log(f"{ds} {nid} {kind}: 失敗 {ex}"); continue
            (Path(out) / f"{ds}_{nid}_{kind}.html").write_text(html, encoding="utf-8")
            txt = re.sub(r"<[^>]+>", " ", html); txt = re.sub(r"\s+", " ", txt)
            i = txt.find("コメント")
            log(f"{ds} {nid} {kind}: {len(html)//1024}KB 「前検」{txt.count('前検')} 「コメント」{txt.count('コメント')} 「並び」{txt.count('並び')} 「周回」{txt.count('周回')} 「初手」{txt.count('初手')}")
            log("   …" + txt[max(0, i - 100): i + 600])
