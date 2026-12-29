"""調査：チャリロトの結果ページに、各選手の初手の位置（周回）やレース経過の記録があるか"""
import re
from pathlib import Path

from .chariloto import fetch

KW = ["周回", "初手", "打鐘", "ジャン", "赤板", "ホーム", "バック", "位置", "並び", "誘導", "S取", "前受", "レース経過", "経過", "ラップ", "上がり"]


def _txt(h):
    h = re.sub(r"<script.*?</script>|<style.*?</style>", " ", h, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", h))


def probe(out="debug/crprobe", log=print):
    Path(out).mkdir(parents=True, exist_ok=True)
    seen, queue = set(), ["/keirin/results", "/keirin/2026-12-28/43/?race_num=1", "/keirin/2026-12-28/31/?race_num=9", "/keirin/2026-11-19/22/?race_num=1"]
    n = 0
    while queue and n < 14:
        p = queue.pop(0)
        if p in seen:
            continue
        seen.add(p); n += 1
        try:
            st, h = fetch(p)
        except Exception as ex:
            log(f"{p}: 失敗 {ex}"); continue
        if st != 200:
            log(f"{p}: HTTP {st}"); continue
        name = re.sub(r"[^0-9A-Za-z]+", "_", p).strip("_")[:80]
        (Path(out) / f"{name}.html").write_text(h, encoding="utf-8")
        t = _txt(h)
        log(f"{p}: {len(h)//1024}KB " + " ".join(f"{k}{t.count(k)}" for k in KW if t.count(k)))
        for k in ["周回", "初手", "打鐘", "レース経過"]:
            i = t.find(k)
            if i >= 0:
                log(f"   [{k}] …{t[max(0, i - 150): i + 450]}")
        links = sorted(set(re.findall(r'href="(/keirin/[^"#]*(?:result|race_num|replay|movie|detail)[^"#]*)"', h)))
        log(f"   リンク {len(links)}件: " + " ".join(links[:25]))
        for l in links:
            if re.search(r"results/\d+/\d{4}-\d\d-\d\d/|race_num=|replay|detail", l) and l not in seen and len(queue) < 20:
                queue.append(l)
