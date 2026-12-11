"""過去レースの直前情報（展示タイム・スタート展示の進入/ST・チルト・気象）を少しずつ集める.

使い方:
  python -m boatdata.backfill_before --until 03:58     # 指定時刻(JST)まで、新しい日から順に取得
  python -m boatdata.backfill_before --limit 3         # 3レースだけ取得（動作確認）

- 公式サイトへの負担を抑えるため 1ページごとに 5秒あける（1レース1ページ）
- 取得済みは data/backfill/before/*.parquet から判定して飛ばす
- 保存は約1時間ごとに新しい小さなファイルを作る（書き直さない＝履歴が膨らまない）
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd

from boatdata import live

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "backfill" / "before"
WAIT = 5.0
# どこまで古いレースを集めるか（2026-12-11 うちはたさん決定：2025年6月まで。選手ごとの各コース20走・各場5走が9割以上そろう範囲）
OLDEST = "2025-06-01"
# これより新しい日は、毎日の記録（live・picks の締切前の記録）で直前情報が残っているので集めない
NEWEST = "2026-12-07"


def targets() -> list[tuple[str, int, int]]:
    races = pd.concat([pd.read_parquet(f, columns=["date", "jcd", "rno"])
                       for f in sorted((ROOT / "data" / "races").glob("*.parquet"))])
    races["d"] = races["date"].dt.strftime("%Y-%m-%d")
    races = races[(races["d"] >= OLDEST) & (races["d"] <= NEWEST)]
    done = set()
    for f in OUT.glob("*.parquet"):
        x = pd.read_parquet(f, columns=["date", "jcd", "rno"])
        done |= set(zip(x["date"], x["jcd"].astype(int), x["rno"].astype(int)))
    races = races.sort_values(["date", "jcd", "rno"], ascending=[False, True, True])
    return [(d, int(j), int(r)) for d, j, r in zip(races["d"], races["jcd"], races["rno"])
            if (d, int(j), int(r)) not in done]


def fetch(d: str, jcd: int, rno: int) -> dict | None:
    hd = d.replace("-", "")
    rec = {"date": d, "jcd": jcd, "rno": rno, "ok": False}
    try:
        s = live.get(f"{live.BASE}/beforeinfo?rno={rno}&jcd={jcd:02d}&hd={hd}")
        rec.update(live.parse_before(s))
        rec["ok"] = any(k.startswith("ex_st") or k.startswith("tenji") for k in rec)
    except Exception as e:  # noqa: BLE001  通信エラーは記録せず次回やり直す
        print("error", d, jcd, rno, type(e).__name__, flush=True)
        return None
    return rec  # 中止レースなどデータの無いページは ok=False で印だけ残す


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
    subprocess.run(["git", "commit", "-qm", f"展示データ過去分 {len(df)}レース"], cwd=ROOT)
    for _ in range(3):
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default=None)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    live.WAIT = WAIT
    end = None
    if a.until:
        h, m = map(int, a.until.split(":"))
        end = live.now().replace(hour=h, minute=m, second=0)
    todo = targets()
    print(f"残り {len(todo)} レース", flush=True)
    rows, last, fails = [], live.now(), 0
    for i, (d, j, r) in enumerate(todo):
        if (end and live.now() >= end) or (a.limit and i >= a.limit):
            break
        rec = fetch(d, j, r)
        if rec is None:
            fails += 1
            if fails >= 10:   # 続けて失敗＝サイト側の不調。負担をかけないよう今夜は終了
                print("連続エラーのため終了", flush=True)
                break
            time.sleep(60)
            continue
        fails = 0
        rows.append(rec)
        if a.limit:
            print(rows[-1], flush=True)
        if (live.now() - last).total_seconds() > 3600:
            save(rows)
            print(f"{d} まで {len(rows)} 件保存", flush=True)
            rows, last = [], live.now()
    save(rows)
    print(f"終了。最後の日付 {rows[-1]['date'] if rows else '-'}", flush=True)


if __name__ == "__main__":
    main()
