"""見出しの読み取りミスで抜けた・混ざったレースがある日を、公式ファイルから取り直す（2026-12-12 うちはたさん了承）.

python -m boatdata.recollect            # 抜けのある日を探して取り直す
python -m boatdata.recollect --list     # 対象の日を表示するだけ

- 対象：races に R 番号の抜けがある (日付, 場)。丸亀・下関のレース名の空白で 2022〜2026-12-05 に 922 開催。
- 取り直した日の、取り直した場の行（races・entries・payouts）は一度消してから入れ直す
  （混ざった配当などが残らないように）。取れなかった日はそのまま残す。
- 済んだら data/review/recollect_20261212.done を置き、2回目は何もしない。
"""
from __future__ import annotations

import sys
import time
from datetime import date

import pandas as pd

from . import collect as C
from .parse import parse_b, parse_k

DONE = C.DATA / "review" / "recollect_20261212.done"
TABLES = ("races", "entries", "payouts")


def _all(table: str) -> pd.DataFrame:
    fs = sorted((C.DATA / table).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def gaps() -> pd.DataFrame:
    """R 番号に抜けがある (date, jcd)."""
    r = _all("races")[["date", "jcd", "rno"]]
    g = r.groupby(["date", "jcd"]).rno.agg(["max", "count"]).reset_index()
    g = g[g["max"] != g["count"]]
    g["date"] = pd.to_datetime(g["date"]).dt.date
    return g[["date", "jcd"]]


def _drop(pairs: set[tuple[date, int]]):
    """取り直した (日付, 場) の行を各ファイルから消す."""
    for t in TABLES:
        for f in sorted((C.DATA / t).glob("*.parquet")):
            d = pd.read_parquet(f)
            key = list(zip(pd.to_datetime(d["date"]).dt.date, d["jcd"].astype(int)))
            m = pd.Series([k in pairs for k in key], index=d.index)
            if m.any():
                print(f"{f.relative_to(C.DATA)}: {int(m.sum())} 行を入れ直す", flush=True)
                d[~m].reset_index(drop=True).to_parquet(f, compression="zstd", compression_level=19, index=False)


def run():
    if DONE.exists():
        print("取り直しは済んでいます", DONE)
        return
    g = gaps()
    want = set(zip(g["date"], g["jcd"].astype(int)))
    days = sorted(set(g["date"]))
    print(f"対象 {len(days)} 日・{len(want)} 開催", flush=True)
    if "--list" in sys.argv:
        print(g.to_string())
        return
    by: dict = {}
    got: set = set()
    for i, d in enumerate(days, 1):
        b = C._fetch_txt("B", d)
        time.sleep(C.WAIT_SEC)
        k = C._fetch_txt("K", d)
        time.sleep(C.WAIT_SEC)
        if not (b and k):
            print(f"{d} 取れず（そのまま残す）", flush=True)
            continue
        races, ents = parse_b(b, d)
        res, eres, pays = parse_k(k, d)
        jcds = {j for (dd, j) in want if dd == d}
        f = lambda xs: [x for x in xs if x["jcd"] in jcds]  # 抜けのあった場だけ入れ直す
        # 12/7 までは年のファイルに入っているので、同じファイルに戻す
        acc = by.setdefault((d.year, d.month if d >= date(2026, 12, 8) else None),
                            {t: [] for t in C.TABLES})
        acc["races"].append(pd.DataFrame(f(races)))
        acc["entries"].append(pd.DataFrame(f(ents)))
        acc.setdefault("k_races", []).append(pd.DataFrame(f(res)))
        acc.setdefault("k_entries", []).append(pd.DataFrame(f(eres)))
        acc["payouts"].append(pd.DataFrame(f(pays)))
        got |= {(d, j) for j in jcds}
        if i % 50 == 0:
            print(f"{i}/{len(days)} 日", flush=True)
    if not got:
        raise SystemExit("1日も取れませんでした")
    _drop(got)
    C._flush(by)
    left = gaps()
    print(f"取り直し {len(got)} 開催。残りの抜け {len(left)} 開催", flush=True)
    if len(left):
        print(left.head(30).to_string(), flush=True)
    DONE.parent.mkdir(parents=True, exist_ok=True)
    DONE.write_text(f"{len(got)} 開催を取り直し、残りの抜け {len(left)}\n")


if __name__ == "__main__":
    run()
