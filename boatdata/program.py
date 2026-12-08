"""指定日の番組表(B)だけを取得して data/program/<YYYYMMDD>.parquet に保存（当日の予想用）."""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from .collect import _fetch_txt, DATA
from .parse import parse_b

d = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
raw = _fetch_txt("B", d)
if not raw:
    raise SystemExit(f"番組表がまだありません: {d}")
races, ents = parse_b(raw, d)
out = DATA / "program"
out.mkdir(parents=True, exist_ok=True)
r = pd.DataFrame(races)
e = pd.DataFrame(ents).merge(r[["jcd", "rno", "race_name", "deadline", "day_no"]], on=["jcd", "rno"])
e.to_parquet(out / f"{d:%Y%m%d}.parquet", compression="zstd", index=False)
print(len(r), "races", len(e), "entries")
