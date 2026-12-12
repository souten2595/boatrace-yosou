"""仕組みの調子の記録（2026-12-12 うちはたさん了承「B：失敗を残す」。通知は送らない）.

data/review/health/<YYYYMMDD>.json に、検査のメモ・失敗した仕組みを追記する。
チャットのクロは新しいチャットの最初にこれと GitHub Actions の失敗を確認して報告する。

  python -m boatdata.health fail <仕組みの名前> [<日付>]   # ワークフローの失敗を記録（if: failure() の手順から）
  python -m boatdata.health show [<日付>]                  # 中身を表示
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "review" / "health"
JST = timezone(timedelta(hours=9))


def _today() -> str:
    return datetime.now(JST).strftime("%Y%m%d")


def note(kind: str, lines: list[str], hd: str | None = None) -> Path | None:
    """検査のメモを残す（空なら何もしない）."""
    if not lines:
        return None
    hd = hd or _today()
    DIR.mkdir(parents=True, exist_ok=True)
    p = DIR / f"{hd}.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    at = datetime.now(JST).strftime("%H:%M")
    d.setdefault(kind, []).extend(f"{at} {x}" for x in lines)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    for x in lines:
        print(f"[検査] {kind}: {x}", flush=True)
    return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "show"
    if cmd == "fail":
        name = sys.argv[2]
        note("失敗", [f"{name} が失敗"], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        p = DIR / f"{sys.argv[2] if len(sys.argv) > 2 else _today()}.json"
        print(p.read_text() if p.exists() else "記録なし")
