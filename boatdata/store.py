"""データの保存先（2026-12-12〜 非公開リポジトリ souten2595/boatrace-data）.

data/ フォルダは boatrace-data を取り出したもの（tools/data_checkout.sh）。
データの保存（git add・commit・push）は必ずここを通す。
data/ が別のリポジトリでないとき（移行前・チャットの手元）は、今までどおり本体のリポジトリに保存する。

  python -m boatdata.store "メッセージ" data/program data/picks   # ワークフローから
  python -m boatdata.store pull                                    # 最新を取り込む
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def separate() -> bool:
    """data/ が別のリポジトリ（boatrace-data）か."""
    return (DATA / ".git").exists()


def _repo() -> Path:
    return DATA if separate() else ROOT


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=_repo())


def _rel(p) -> str:
    """ROOT 基準・絶対パスのどちらでも、保存先のリポジトリ基準に直す."""
    p = Path(p)
    if not p.is_absolute():
        p = ROOT / p
    return str(p.resolve().relative_to(_repo().resolve()))


def pull() -> bool:
    return _git("pull", "-q", "--rebase").returncode == 0


def save(paths, msg: str, tries: int = 5) -> bool:
    """paths を保存して push する。変更が無ければ何もしない。push できなければ False."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [_rel(p) for p in paths if (Path(p) if Path(p).is_absolute() else ROOT / p).exists()]
    if not paths:
        return True
    _git("add", "--", *paths)
    if _git("diff", "--cached", "--quiet").returncode == 0:
        return True
    _git("commit", "-qm", msg)
    for i in range(tries):
        pull()
        if _git("push", "-q").returncode == 0:
            return True
        time.sleep(5 * (i + 1))
    print(f"store: push failed after {tries} tries: {msg}", flush=True)
    return False


if __name__ == "__main__":
    if sys.argv[1:] == ["pull"]:
        sys.exit(0 if pull() else 1)
    ok = save(sys.argv[2:], sys.argv[1])
    sys.exit(0 if ok else 1)
