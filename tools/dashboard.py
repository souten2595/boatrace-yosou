"""成績ダッシュボードのデータ（dashboard/data.json）を作る.

締切前の判断（data/review/picks/）と実際の配当から、レースごとの購入額・払戻額を出して1つの JSON にする。
配当は 公式データ（payouts、翌朝）→ 当夜の結果（data/results/、あれば）→ 当夜の答え合わせ（data/review/daily/ の一覧）の順に使う。
ページ本体は dashboard/index.html。JSON はページの中（script#data）にも埋め込む（Artifact は fetch できないため）。

  python tools/dashboard.py
"""
from __future__ import annotations

import glob
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from boatdata import review  # noqa: E402
from boatdata.analyze import JCD  # noqa: E402

OUT = ROOT / "dashboard" / "data.json"
TARGET = 1.10
START = "20261210"   # 成績はこの日から数える（12/9 以前は予想ファクター整理前なので含めない、2026-12-10 オーナー指定）


def daily_backs(d: str) -> dict:
    """当夜の答え合わせの一覧（例 '戸田11R × 0円'）から (rule, 場名, R) → 払戻額."""
    f = review.OUT / f"{d}.json"
    out = {}
    if not f.exists():
        return out
    s = json.loads(f.read_text())
    for rule in ("cur", "rel"):
        for t in s.get(rule, {}).get("list", []):
            m = re.match(r"(\D+?)(\d+)R \S ([\d,]+)円", t)
            if m:
                out[(rule, m.group(1), int(m.group(2)))] = int(m.group(3).replace(",", ""))
    return out


def day_results(d: str) -> dict:
    try:
        res = review.results(d)
    except Exception:  # noqa: BLE001
        res = {}
    if not res and hasattr(review, "load_results"):
        res = review.load_results(d)
    return res


def build() -> dict:
    days = sorted(d for d in {Path(f).name[:8] for f in glob.glob(str(ROOT / "data" / "review" / "picks" / "*.json"))} if d >= START)
    races, drops = [], []
    for d in days:
        logs = []
        for f in sorted(glob.glob(str(ROOT / "data" / "review" / "picks" / f"{d}_*.json"))):
            logs += json.loads(Path(f).read_text())
        res = day_results(d)
        backs = daily_backs(d)
        df = review.OUT / f"{d}.json"
        if df.exists():
            drops += [x for x in json.loads(df.read_text()).get("drops", []) if x.get("phase") == "pre" and x.get("kind") == "3連単"]
        for x in logs:
            for rule in ("rel", "cur"):
                p = x.get(rule)
                if not p:
                    continue
                spent = sum(s for _, _, s in p["sel"])
                r = res.get((x["jcd"], x["rno"]))
                if r:
                    _, back = review.score(p, r)
                    hit_combo = r.get("t") if p["kind"] == "3連単" else r.get("f")
                    status = "done"
                elif (rule, JCD[x["jcd"]], x["rno"]) in backs:
                    back, hit_combo, status = backs[(rule, JCD[x["jcd"]], x["rno"])], None, "done"
                else:
                    back, hit_combo, status = 0, None, "wait"
                heads = sorted({c[0] for c, _, _ in p["sel"]})
                races.append({
                    "d": d, "at": x.get("at"), "jcd": x["jcd"], "jn": JCD[x["jcd"]], "rno": x["rno"], "rule": rule,
                    "kind": p["kind"], "hit": p.get("hit"), "syn": p.get("syn"), "n": len(p["sel"]),
                    "head": heads[0] if len(heads) == 1 else "複数", "sel": p["sel"],
                    "spent": spent, "back": back, "res": hit_combo, "st": status,
                    "pk": x.get("p"), "mk": x.get("mk"),
                })
    jst = timezone(timedelta(hours=9))
    return {"updated": datetime.now(jst).strftime("%Y-%m-%d %H:%M"), "target": TARGET, "start": START,
            "races": races, "drops": [{"rec": round(x["rec"], 1), "ratio": round(x["ratio"], 3)} for x in drops]}


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(exist_ok=True)
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    OUT.write_text(js)
    # Artifact のページは自分のファイルも fetch できない（403）ので、データをページに埋め込む
    page = OUT.parent / "index.html"
    html = page.read_text(encoding="utf-8")
    html = re.sub(r'(<script id="data" type="application/json">).*?(</script>)',
                  lambda m: m.group(1) + js.replace("</", "<\\/") + m.group(2), html, count=1, flags=re.S)
    page.write_text(html, encoding="utf-8")
    done = [r for r in data["races"] if r["rule"] == "rel" and r["st"] == "done"]
    sp = sum(r["spent"] for r in done); bk = sum(r["back"] for r in done)
    print(f"{OUT}: {len(data['races'])}件, 今の条件 {len(done)}レース 回収率 {bk / sp * 100:.0f}%" if sp else f"{OUT}: 買いなし")
