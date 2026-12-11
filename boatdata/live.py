"""直前情報とオッズを、各レースの締切前に自動で記録する.

使い方:
  python -m boatdata.live loop --until 14:00   # 指定時刻(JST)まで常駐して記録
  python -m boatdata.live once 20261208 13 12  # 1レースだけ取得して表示（動作確認用）

記録のタイミング（1レースにつき）:
  - 締切 7分前〜締切 : 直前情報（展示タイム・チルト・部品交換・スタート展示・気象）＋ 3連単/3連複オッズ
  - 締切 2分前〜締切 : 3連単・3連複オッズをもう一度（締切直前のオッズ変化を見るため）
保存先: data/live/before/<YYYY-MM>.parquet, data/live/odds/<YYYY-MM>.parquet
アクセスは 1 リクエストごとに間隔をあける（公式サイトの規約順守）。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

JST = timezone(timedelta(hours=9))
BASE = "https://www.boatrace.jp/owpc/pc/race"
ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "live"
UA = {"User-Agent": "boatrace-yosou personal research (github.com/souten2595/boatrace-yosou)"}
WAIT = 2.0
COMBOS3 = [f"{a}-{b}-{c}" for a in range(1, 7) for b in range(1, 7) for c in range(1, 7)
           if len({a, b, c}) == 3]
COMBOS3F = [f"{a}={b}={c}" for a in range(1, 7) for b in range(a + 1, 7) for c in range(b + 1, 7)]


def now() -> datetime:
    return datetime.now(JST)


def _n(s: str) -> str:
    return unicodedata.normalize("NFKC", s).strip()


def get(url: str) -> BeautifulSoup:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                html = r.read().decode("utf-8", "replace")
            time.sleep(WAIT)
            return BeautifulSoup(html, "html.parser")
        except Exception:  # noqa: BLE001
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"fetch failed: {url}")


def _f(s: str):
    s = _n(s)
    try:
        return float(s)
    except ValueError:
        return None


# ------------------------------------------------------------------ 予定表
def today_venues(hd: str) -> list[int]:
    s = get(f"{BASE}/index?hd={hd}")
    jcds = set()
    for a in s.select("a[href*='raceindex']"):
        m = re.search(r"jcd=(\d+)", a.get("href", ""))
        if m:
            jcds.add(int(m.group(1)))
    return sorted(jcds)


def deadlines(hd: str, jcd: int) -> dict[int, datetime]:
    """場の 1〜12R の締切予定時刻."""
    s = get(f"{BASE}/raceindex?jcd={jcd:02d}&hd={hd}")
    out = {}
    for tr in s.select("table tr"):
        tds = tr.select("td")
        if not tds:
            continue
        m = re.match(r"(\d{1,2})R", _n(tds[0].get_text()))
        if not m:
            continue
        for td in tds[1:]:
            t = re.fullmatch(r"(\d{1,2}):(\d{2})", _n(td.get_text()))
            if t:
                d = datetime.strptime(hd, "%Y%m%d").replace(tzinfo=JST)
                out[int(m.group(1))] = d.replace(hour=int(t.group(1)), minute=int(t.group(2)))
                break
    if len(out) < 6:  # 予備: 直前情報ページ上部の締切予定時刻の行から取る
        s = get(f"{BASE}/beforeinfo?rno=1&jcd={jcd:02d}&hd={hd}")
        rows = s.select("table")[0].select("tr")
        times = [_n(c.get_text()) for c in rows[1].select("td")][1:]
        d = datetime.strptime(hd, "%Y%m%d").replace(tzinfo=JST)
        for i, t in enumerate(times, 1):
            m = re.fullmatch(r"(\d{1,2}):(\d{2})", t)
            if m:
                out[i] = d.replace(hour=int(m.group(1)), minute=int(m.group(2)))
    return out


# ------------------------------------------------------------------ 直前情報
def parse_before(s: BeautifulSoup) -> dict:
    """展示タイム・チルト・プロペラ新・部品交換・スタート展示(進入/ST)・気象."""
    rec: dict = {}
    tables = s.select("table")
    # 選手ごとの行（1行目に 枠・写真・名前・体重・展示タイム・チルト・プロペラ・部品交換・前走）
    for tb in tables[1].select("tbody"):
        tds = tb.select("tr")[0].select("td")
        if len(tds) < 8:
            continue
        w = _n(tds[0].get_text())
        if not w.isdigit():
            continue
        w = int(w)
        rec[f"tenji{w}"] = _f(tds[4].get_text())
        rec[f"tilt{w}"] = _f(tds[5].get_text())
        rec[f"prop_new{w}"] = "新" in tds[6].get_text()
        rec[f"parts{w}"] = ",".join(_n(li.get_text()) for li in tds[7].select("li")) or ""
    # スタート展示: 上から順に 1コース,2コース,...。艇番と ST（F.01 はフライング）
    for course, tr in enumerate(tables[2].select("tbody tr"), 1):
        num = tr.select_one("[class*='boatImage1Number']")
        tm = tr.select_one("[class*='boatImage1Time']")
        if not num:
            continue
        w = int(_n(num.get_text()))
        rec[f"ex_course{w}"] = course
        t = _n(tm.get_text()) if tm else ""
        flag = "F" if t.startswith("F") else ("L" if t.startswith("L") else "")
        v = _f(t.lstrip("FL"))
        rec[f"ex_st{w}"] = (-v if (flag == "F" and v is not None) else v)
    # 気象
    txt = _n(s.get_text(" "))
    for key, pat in {"temp": r"気温\s*([\d.]+)", "wind": r"風速\s*(\d+)m",
                     "water": r"水温\s*([\d.]+)", "wave": r"波高\s*(\d+)cm"}.items():
        m = re.search(pat, txt)
        rec[key] = float(m.group(1)) if m else None
    # 風向きの矢印は is-wind<n>、場（コース）の向きの絵は is-direction<n>。
    # 2026-12-09 夕方までの記録は is-direction を wind_dir に入れていた（場ごとに一定の値）。
    # そのため course_dir が空の古い行の wind_dir は「場の向き」であり、風向きとしては使わない。
    html = str(s)  # 気象欄の一部だけを拾うと片方しか入らないので、ページ全体から探す
    m = re.search(r"is-wind(\d+)\b", html)
    rec["wind_dir"] = int(m.group(1)) if m else None
    m = re.search(r"is-direction(\d+)\b", html)
    rec["course_dir"] = int(m.group(1)) if m else None
    w = s.select_one("[class*='weather1_bodyUnitImage'][class*='is-weather']")
    m = re.search(r"is-weather(\d+)", " ".join(w.get("class", []))) if w else None
    rec["weather"] = int(m.group(1)) if m else None
    return rec


# ------------------------------------------------------------------ オッズ
def _odds_val(td) -> float | None:
    t = _n(td.get_text())
    try:
        return float(t)
    except ValueError:
        return None


def parse_odds3t(s: BeautifulSoup) -> dict[str, float | None]:
    """3連単オッズ表: 列=1着(1〜6)。2着のセルは rowspan で4行に掛かる."""
    t = s.select("table")[1]
    out: dict[str, float | None] = {}
    second = [None] * 6
    for tr in t.select("tbody tr"):
        tds = tr.select("td")
        if len(tds) == 18:
            for j in range(6):
                second[j] = int(_n(tds[3 * j].get_text()))
                third = int(_n(tds[3 * j + 1].get_text()))
                out[f"{j+1}-{second[j]}-{third}"] = _odds_val(tds[3 * j + 2])
        elif len(tds) == 12:
            for j in range(6):
                third = int(_n(tds[2 * j].get_text()))
                out[f"{j+1}-{second[j]}-{third}"] = _odds_val(tds[2 * j + 1])
    return out


def parse_odds3f(s: BeautifulSoup) -> dict[str, float | None]:
    """3連複オッズ表（odds3f）: 列=一番小さい艇番。3連単と同じく2番目の艇のセルが rowspan."""
    t = s.select("table")[1]
    out: dict[str, float | None] = {}
    second = [None] * 6
    for tr in t.select("tbody tr"):
        tds = tr.select("td")
        if len(tds) == 18:
            step, has_second = 3, True
        elif len(tds) == 12:
            step, has_second = 2, False
        else:
            continue
        for j in range(6):
            base = step * j
            if has_second:
                b = _n(tds[base].get_text())
                second[j] = int(b) if b.isdigit() else None
                base += 1
            c = _n(tds[base].get_text())
            if second[j] is None or not c.isdigit():
                continue
            a, b, c = sorted((j + 1, second[j], int(c)))
            out[f"{a}={b}={c}"] = _odds_val(tds[base + 1])
    return out


# ------------------------------------------------------------------ 保存
def _append(kind: str, rows: list[dict]):
    """保存のたびに新しいファイルを作る（既存ファイルを書き直さないので git の履歴が膨らまない）."""
    if not rows:
        return
    df = pd.DataFrame(rows)
    day = str(df["date"].iloc[0])
    p = LIVE / kind / day[:7] / f"{day}_{now():%H%M%S}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    for c in df.columns:
        if df[c].dtype == "float64":
            df[c] = df[c].astype("float16" if kind == "odds" else "float32")
    df.to_parquet(p, compression="zstd", compression_level=19, index=False)


def fetch_race(hd: str, jcd: int, rno: int, phase: str) -> tuple[dict | None, dict]:
    q = f"rno={rno}&jcd={jcd:02d}&hd={hd}"
    key = {"date": f"{hd[:4]}-{hd[4:6]}-{hd[6:]}", "jcd": jcd, "rno": rno,
           "phase": phase, "fetched": now().strftime("%H:%M:%S")}
    before = None
    if phase == "pre":
        before = {**key, **parse_before(get(f"{BASE}/beforeinfo?{q}"))}
    o3 = parse_odds3t(get(f"{BASE}/odds3t?{q}"))
    odds = {**key, **{f"t{c}": o3.get(c) for c in COMBOS3}}
    o3f = parse_odds3f(get(f"{BASE}/odds3f?{q}"))
    odds.update({f"f{c}": o3f.get(c) for c in COMBOS3F})
    return before, odds


def git_save(msg: str):
    subprocess.run(["git", "add", "data/live"], cwd=ROOT)
    if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode == 0:
        return
    subprocess.run(["git", "commit", "-qm", msg], cwd=ROOT)
    for _ in range(3):
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)



def auto_until(hours: float = 5) -> str:
    """終了時刻を自動で決める：今から約5時間後（GitHub の1回の上限内）か 23:59 の早いほう."""
    t = min(now() + timedelta(hours=hours), now().replace(hour=23, minute=59, second=0))
    return t.strftime("%H:%M")


def chain(workflow: str, **inputs):
    """次の回を自分で起動する（GitHub の定時実行は飛ばされることがあるため、リレーで回す）."""
    repo = os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        return
    args = ["gh", "api", "-X", "POST", f"repos/{repo}/actions/workflows/{workflow}/dispatches", "-f", "ref=main"]
    for k, v in inputs.items():
        args += ["-f", f"inputs[{k}]={v}"]
    r = subprocess.run(args, capture_output=True, text=True)
    print("chain", workflow, inputs, "ok" if r.returncode == 0 else r.stderr[:300], flush=True)


# 締切前（pre）の直前情報・オッズは予想係（picks）が7分前に取ったものを記録に使う（同じページの取り直しをやめた。2026-12-11 うちはたさん了承 A）。
# 記録係は締切直前（last）のオッズだけを取る。picks が止まったときに戻すなら PRE_IN_LIVE = True
PRE_IN_LIVE = False
PHASES = ((("pre", 0.5, 7.0),) if PRE_IN_LIVE else ()) + (("last", 0.2, 2.0),)


def loop(until_hhmm: str):
    if now().hour < 6:
        print("深夜の起動なので何もしない", flush=True)
        return
    if until_hhmm == "auto":
        until_hhmm = auto_until()
    hd = now().strftime("%Y%m%d")
    end = now().replace(hour=int(until_hhmm[:2]), minute=int(until_hhmm[3:]), second=0)
    sched: dict[tuple[int, int], datetime] = {}
    for jcd in today_venues(hd):
        try:
            for rno, t in deadlines(hd, jcd).items():
                sched[(jcd, rno)] = t
        except Exception as e:  # noqa: BLE001
            print("deadline error", jcd, e, flush=True)
    print(f"{len(sched)} races scheduled", flush=True)
    done: set = set()
    buf_b, buf_o = [], []
    last_save = now()
    while now() < end:
        for (jcd, rno), t in sorted(sched.items(), key=lambda x: x[1]):
            left = (t - now()).total_seconds() / 60
            for phase, lo, hi in PHASES:
                if (jcd, rno, phase) in done or not (lo <= left <= hi):
                    continue
                try:
                    b, o = fetch_race(hd, jcd, rno, phase)
                    if b:
                        buf_b.append(b)
                    buf_o.append(o)
                    print(f"{now():%H:%M:%S} {jcd:02d}#{rno:02d} {phase} ok", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"{jcd:02d}#{rno:02d} {phase} error {e}", flush=True)
                done.add((jcd, rno, phase))
                if phase == "pre":
                    done.add((jcd, rno, "pre"))
        if (now() - last_save).total_seconds() > 7200 or now() >= end:   # 2時間ごとに保存
            _append("before", buf_b)
            _append("odds", buf_o)
            buf_b, buf_o = [], []
            git_save(f"live: {hd} {now():%H:%M}")
            last_save = now()
        if all((k[0], k[1], "last") in done or sched[k] < now() for k in sched):
            break
        time.sleep(20)
    _append("before", buf_b)
    _append("odds", buf_o)
    git_save(f"live: {hd} {now():%H:%M}")
    if any((k[0], k[1], "last") not in done and sched[k] >= now() for k in sched) and until_hhmm < "23:59":
        chain("live.yml", until="auto")   # まだレースが残っているので次の回へ


if __name__ == "__main__":
    if sys.argv[1] == "once":
        hd, jcd, rno = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        b, o = fetch_race(hd, jcd, rno, "pre")
        print(b)
        s = get(f"{BASE}/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}")
        print("weather classes:", sorted(set(re.findall(r"is-(?:wind|direction)[A-Za-z]*\d*", str(s)))))
        print("weather text:", _n(s.select_one("[class*='weather1']").get_text(" "))[:200] if s.select_one("[class*='weather1']") else None)
        print({k: v for k, v in o.items() if k in ("t1-2-3", "t1-3-2", "t2-1-5", "f1=2=3", "f1=3=4", "f4=5=6")})
        print("3T filled:", sum(v is not None for k, v in o.items() if k.startswith("t")), "/ 120")
        print("3F filled:", sum(v is not None for k, v in o.items() if k.startswith("f")), "/ 20")
        print("deadlines:", deadlines(hd, jcd))
    elif sys.argv[1] == "loop":
        loop(sys.argv[sys.argv.index("--until") + 1])
