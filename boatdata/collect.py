"""公式の番組表(B)・競走成績(K)を日付範囲で取得し、年ごとの Parquet に追記する.

使い方:  python -m boatdata.collect 2024-01-01 2024-12-31
- 元の LZH / テキストは一時フォルダで展開して即削除（保存しない）
- 既に保存済みの日付は取得しない
- アクセスは 1 リクエストごとに間隔をあける
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .parse import parse_b, parse_k
from . import check, health

BASE = "https://www1.mbrace.or.jp/od2"
DATA = Path(__file__).resolve().parent.parent / "data"
WAIT_SEC = 3.0
UA = {"User-Agent": "boatrace-yosou personal research (github.com/souten2595/boatrace-yosou)"}

TABLES = ("races", "entries", "payouts", "racers")


def _fetch_txt(kind: str, d: date) -> bytes | None:
    """kind='K' or 'B'。LZH を取得して展開したテキストを返す。無い日は None."""
    name = f"{kind.lower()}{d:%y%m%d}"
    url = f"{BASE}/{kind}/{d:%Y%m}/{name}.lzh"
    req = urllib.request.Request(url, headers=UA)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                blob = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(10 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed: {url}")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"{name}.lzh"
        p.write_bytes(blob)
        subprocess.run(["lha", f"-xqw={td}", str(p)], check=True)
        txt = [f for f in Path(td).iterdir() if f.suffix.lower() == ".txt"]
        return txt[0].read_bytes() if txt else None


def _racers_from_b(raw: bytes) -> list[dict]:
    """番組表の選手行から 登番→氏名 を拾う（表示用の小さな表）."""
    out = []
    for ln in raw.splitlines():
        if len(ln) >= 24 and ln[:1].isdigit() and ln[1:2] == b" " and ln[2:6].isdigit():
            out.append({"toban": int(ln[2:6]),
                        "name": ln[6:14].decode("cp932", "replace").replace("　", "").strip()})
    return out


def _compact(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """型を小さくして容量を抑える."""
    if df.empty:
        return df
    df = df.copy()
    if "date" in df:
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[s]")
    i8 = ["jcd", "rno", "waku", "day_no", "cls", "weather", "wind_dir", "wind", "wave",
          "kimarite", "course", "finish", "age", "weight", "motor_no", "boat_no", "bet"]
    f32 = ["nat_win", "nat_2r", "loc_win", "loc_2r", "motor_2r", "boat_2r", "tenji", "st"]
    for c in i8:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int8" if c != "distance" else "Int16")
    for c in f32:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in ("toban", "distance", "payout", "pop"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int32" if c == "payout" else "Int16")
    for c in ("race_name", "branch", "accident", "st_flag", "deadline", "combo"):
        if c in df:
            df[c] = df[c].astype("category")
    return df


MONTHLY_FROM = (2026, 12)   # ここから先は月ごとのファイル（履歴の肥大を防ぐ）


def _path(table: str, year: int, month: int | None = None) -> Path:
    if month is not None and (year, month) >= MONTHLY_FROM:
        return DATA / table / f"{year}-{month:02d}.parquet"
    return DATA / table / f"{year}.parquet"


def _save(table: str, year: int, new: pd.DataFrame, keys: list[str], month: int | None = None):
    if new.empty:
        return
    p = _path(table, year, month)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = pd.read_parquet(p)
        for c in ("race_name", "branch", "accident", "st_flag", "deadline", "combo", "name"):
            if c in old:
                old[c] = old[c].astype(str)
            if c in new:
                new[c] = new[c].astype(str)
        new = pd.concat([old, new], ignore_index=True)
    new = new.drop_duplicates(subset=keys, keep="last")
    new = _compact(new, table).sort_values(keys).reset_index(drop=True)
    new.to_parquet(p, compression="zstd", compression_level=19, index=False)


def _done_dates(year: int) -> set:
    ps = [x for x in [_path("races", year)] + sorted((DATA / "races").glob(f"{year}-*.parquet")) if x.exists()]
    if not ps:
        return set()
    s = pd.concat([pd.read_parquet(x, columns=["date", "weather"]) for x in ps])
    s = s[s["weather"].notna()]  # 成績まで取れている日だけ「済み」扱い
    return set(pd.to_datetime(s["date"]).dt.date)


def collect(start: date, end: date):
    by_year: dict[int, dict[str, list]] = {}
    done: dict[int, set] = {}
    d = start
    while d <= end:
        y = d.year
        if y not in done:
            done[y] = _done_dates(y)
        if d in done[y]:
            d += timedelta(days=1)
            continue
        b = _fetch_txt("B", d)
        time.sleep(WAIT_SEC)
        k = _fetch_txt("K", d)
        time.sleep(WAIT_SEC)
        acc = by_year.setdefault((y, d.month if (y, d.month) >= MONTHLY_FROM else None), {t: [] for t in TABLES})
        if b:
            races, ents = parse_b(b, d)
            acc["races"].append(pd.DataFrame(races))
            acc["entries"].append(pd.DataFrame(ents))
            acc["racers"].append(pd.DataFrame(_racers_from_b(b)))
        if k:
            res, eres, pays = parse_k(k, d)
            acc.setdefault("k_races", []).append(pd.DataFrame(res))
            acc.setdefault("k_entries", []).append(pd.DataFrame(eres))
            acc["payouts"].append(pd.DataFrame(pays))
        print(f"{d} B={'ok' if b else '-'} K={'ok' if k else '-'}", flush=True)
        d += timedelta(days=1)
        # 月末ごとに書き出し（途中で止まっても進捗が残る）
        if d.day == 1 or d > end:
            _flush(by_year)
            by_year = {}  # noqa


def _flush(by_year):
    for (y, m), acc in by_year.items():
        def cat(name):
            xs = [x for x in acc.get(name, []) if not x.empty]
            return pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
        rk, ek = ["date", "jcd", "rno"], ["date", "jcd", "rno", "waku"]
        races, kr = cat("races"), cat("k_races")
        if not races.empty and not kr.empty:
            races = races.merge(kr, on=rk, how="outer")
        elif races.empty:
            races = kr
        ents, ke = cat("entries"), cat("k_entries")
        if not ents.empty and not ke.empty:
            ents = ents.merge(ke.drop(columns=["toban"]), on=ek, how="left")
        bad, notes = check.day(races, ents, cat("payouts"))   # 入口の検査（2026-12-12 A）
        if notes:
            health.note("過去データ", notes)
        pays = cat("payouts")
        if bad:
            def _keep(df):
                if df.empty:
                    return df
                k = list(zip(pd.to_datetime(df["date"]), df["jcd"].astype(int), df["rno"].astype(int)))
                b = {(pd.Timestamp(a), int(j), int(r)) for a, j, r in bad}
                return df[[x not in b for x in k]]
            races, ents, pays = _keep(races), _keep(ents), _keep(pays)
        _save("races", y, races, rk, m)
        _save("entries", y, ents, ek, m)
        _save("payouts", y, pays, ["date", "jcd", "rno", "bet", "combo"], m)
        racers = cat("racers")
        if not racers.empty:
            _save("racers", 0, racers.drop_duplicates("toban", keep="last"), ["toban"])


if __name__ == "__main__":
    s = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
    e = datetime.strptime(sys.argv[2], "%Y-%m-%d").date()
    collect(s, e)
