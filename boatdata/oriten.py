"""各レース場のオリジナル展示（一周・まわり足・直線タイム）を集める.

公式サイト（boatrace.jp）には無く、各場の公式サイトだけに載っている。
過去の日付のページが残っている場は、新しい日から順に過去分も集める（夜間に少しずつ）。

  尼崎(13)・下関(19)・若松(20) … 同じ仕組みのページ（day=YYYYMMDD&race=R）。尼崎は直線なし。若松は2025年ごろから
  大村(24)                     … 別の作り。展示STも載っている

使い方:
  python -m boatdata.oriten --until 06:30     # 指定時刻(JST)まで集める（新しい日から）
  python -m boatdata.oriten --limit 4         # 動作確認（各場1レースずつ表示）

- 各場への負担を抑えるため、場を順番に回して 1場あたり 12秒に1ページ程度にする
- 取得済みは data/oriten/*.parquet から判定して飛ばす。データの無いページは ok=False で印を残す
- 保存は約1時間ごとに小さなファイルを新しく作る（書き直さない）
- 数値だけを保存し、ページ本文は保存・転載しない
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
import urllib.request
from collections import deque
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

from . import live

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "oriten"
WAIT = 3.0
UA = {"User-Agent": "Mozilla/5.0 (boatrace-yosou personal research)"}

GROUP = {13: "https://www.boatrace-amagasaki.jp", 19: "https://www.boatrace-shimonoseki.jp", 20: "https://www.wmb.jp"}
START = {13: "2022-01-01", 19: "2022-01-01", 20: "2024-06-01", 24: "2022-01-01"}  # これより前は残っていない
LABELS = {"展示": "tenji", "半周": "lap", "枠": "waku", "一周": "lap", "まわり足": "mawari", "回り足": "mawari", "直線": "choku",
          "展示タイム": "tenji", "チルト": "tilt", "ST": "ex_st"}


# その日の分しか載っていない場（最終レース後にその日の全レースを記録）
TODAY = {
    15: lambda r: f"https://www.marugameboat.jp/asp/kyogi/15/pc/yoso05{r:02d}.htm",
    12: lambda r: f"https://www.boatrace-suminoe.jp/asp/kyogi/12/pc/yoso05{r:02d}.htm",
    1: lambda r: f"https://www.kiryu-kyotei.com/sp/?page=yosou-cyokuzen&race={r}",
    7: lambda r: f"https://www.gamagori-kyotei.com/asp/gamagori/kyogi/kyogihtml/tenji/tenji.htm?race={r}",
}


def today_run():
    """今日開催している「当日のみ」の場について、1〜12Rを記録する（夜の最終レース後に実行）."""
    hd = live.now().strftime("%Y%m%d")
    d = f"{hd[:4]}-{hd[4:6]}-{hd[6:]}"
    prog = ROOT / "data" / "program" / f"{hd}.parquet"
    venues = sorted(set(pd.read_parquet(prog, columns=["jcd"])["jcd"].astype(int))) if prog.exists() else []
    rows = []
    for j in [v for v in TODAY if v in venues]:
        got = 0
        for r in range(1, 13):
            rec = {"date": d, "jcd": j, "rno": r, "ok": False}
            try:
                h = get(TODAY[j](r))
                for b in parse(h):
                    w = b.pop("waku")
                    rec.update({f"{k}{w}": v for k, v in b.items()})
                rec["ok"] = any(rec.get(f"lap{w}") is not None or rec.get(f"mawari{w}") is not None for w in range(1, 7))
                if not rec["ok"] and r == 1:
                    print("no table", j, re.sub(r"\s+", " ", BeautifulSoup(h, "html.parser").get_text(" "))[:400], flush=True)
            except Exception as e:  # noqa: BLE001
                print("error", j, r, type(e).__name__, flush=True)
            got += rec["ok"]
            rows.append(rec)
            time.sleep(WAIT * 2)
        print("venue", j, "ok", got, flush=True)
    save([x for x in rows if x["ok"]])


def url(jcd: int, ymd: str, rno: int) -> str:
    if jcd in GROUP:
        return f"{GROUP[jcd]}/modules/yosou/group-cyokuzen.php?day={ymd}&race={rno}&kind=2&if=1"
    if jcd == 24:
        return f"https://omurakyotei.jp/yosou/sp/syussou/?day={ymd}&race={rno:02d}"
    raise ValueError(jcd)


def get(u: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
        return r.read().decode("utf-8", "replace")


def _num(s: str):
    s = s.strip().replace("F", "-").replace("L", "")
    if s.startswith("-."):
        s = "-0" + s[1:]
    elif s.startswith("."):
        s = "0" + s
    try:
        return float(s)
    except ValueError:
        return None


def parse(h: str) -> list[dict]:
    """オリジナル展示の表 → 艇ごとの数値."""
    s = BeautifulSoup(h, "html.parser")
    for t in s.select("table"):
        if "一周" not in t.get_text():
            continue
        rows = t.select("tr")
        heads = [r for r in rows if r.find("th") and not r.find("td")]
        if not heads:
            continue
        labels = []
        sub = [c.get_text(" ", strip=True) for c in heads[1].find_all("th")] if len(heads) > 1 else []
        sub = [x for x in sub if x != "調整"]      # 調整は体重の下の段（データも別の行）
        for c in heads[0].find_all("th", recursive=False):
            span = int(c.get("colspan") or 1)
            txt = c.get_text("", strip=True).replace(" ", "")
            if span > 1 and sub:
                labels += sub[:span]; sub = sub[span:]
            else:
                labels.append(txt)
        out = []
        for r in rows:
            tds = r.find_all("td", recursive=False)
            if len(tds) < len(labels) or not tds[0].get_text(strip=True).isdigit():
                continue
            rec = {}
            for lab, td in zip(labels, tds):
                key = LABELS.get(lab.replace(" ", ""))
                if key:
                    rec[key] = _num(td.get_text(strip=True))
                m = re.search(r"(\d{4})", td.get_text()) if "登" in lab else None
                if m:
                    rec["toban"] = int(m.group(1))
            if rec.get("waku") and 1 <= rec["waku"] <= 6 and ("lap" in rec or "mawari" in rec):
                rec["waku"] = int(rec["waku"])
                out.append(rec)
        if out:
            return out
    return []


def fetch(d: str, jcd: int, rno: int) -> dict | None:
    rec = {"date": d, "jcd": jcd, "rno": rno, "ok": False}
    try:
        boats = parse(get(url(jcd, d.replace("-", ""), rno)))
    except Exception as e:  # noqa: BLE001  通信エラーは記録せず次回やり直す
        print("error", d, jcd, rno, type(e).__name__, flush=True)
        return None
    for b in boats:
        w = b.pop("waku")
        for k, v in b.items():
            rec[f"{k}{w}"] = v
    rec["ok"] = any(rec.get(f"lap{w}") is not None or rec.get(f"mawari{w}") is not None for w in range(1, 7))
    return rec


def targets() -> dict[int, deque]:
    races = pd.concat([pd.read_parquet(f, columns=["date", "jcd", "rno"])
                       for f in sorted((ROOT / "data" / "races").glob("*.parquet"))])
    races["jcd"] = races["jcd"].astype(int)
    races["d"] = pd.to_datetime(races["date"]).dt.strftime("%Y-%m-%d")
    done = set()
    for f in OUT.glob("*.parquet"):
        x = pd.read_parquet(f, columns=["date", "jcd", "rno"])
        done |= set(zip(x["date"], x["jcd"].astype(int), x["rno"].astype(int)))
    q = {}
    for j in sorted(START):
        r = races[(races["jcd"] == j) & (races["d"] >= START[j])].sort_values(["d", "rno"], ascending=[False, True])
        q[j] = deque((d, j, int(n)) for d, n in zip(r["d"], r["rno"]) if (d, j, int(n)) not in done)
    return q


def save(rows: list[dict]):
    if not rows:
        return
    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float32")
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{live.now():%Y%m%d_%H%M%S}.parquet"
    df.to_parquet(p, compression="zstd", compression_level=19, index=False)
    subprocess.run(["git", "add", str(p)], cwd=ROOT)
    subprocess.run(["git", "commit", "-qm", f"オリジナル展示 {len(df)}レース"], cwd=ROOT)
    for _ in range(3):
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--today", action="store_true")
    a = ap.parse_args()
    if a.today:
        today_run(); return
    end = None
    if a.until:
        h, m = map(int, a.until.split(":"))
        end = live.now().replace(hour=h, minute=m, second=0)
    q = targets()
    print("残り", {j: len(v) for j, v in q.items()}, flush=True)
    rows, last, n = [], live.now(), 0
    fails = {j: 0 for j in q}
    while any(q.values()):
        for j in list(q):
            if not q[j]:
                continue
            if (end and live.now() >= end) or (a.limit and n >= a.limit):
                q = {}
                break
            d, jj, r = q[j].popleft()
            rec = fetch(d, jj, r)
            n += 1
            if rec is None:
                fails[j] += 1
                if fails[j] >= 10:      # その場のサイトが不調なら今夜はその場を止める
                    print("連続エラーで停止", j, flush=True)
                    q[j].clear()
            else:
                fails[j] = 0
                rows.append(rec)
                if a.limit:
                    print(rec, flush=True)
            time.sleep(WAIT)
        if (live.now() - last).total_seconds() > 3600:
            save(rows)
            print(f"{len(rows)} 件保存", flush=True)
            rows, last = [], live.now()
    save(rows)
    print("終了", flush=True)


if __name__ == "__main__":
    main()
