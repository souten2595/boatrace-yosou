"""直前情報の風向き（is-wind 番号）と、成績表の風向き（方角コード 1=北…16=北北西）の対応を確かめる.

  python tools/wind_map.py

- 直前情報（data/live/before と data/backfill/before）のうち course_dir が入っている行だけ使う
  （2026-12-09 夕方より前の記録は wind_dir に「場の向き」が入っていたため使えない）
- 同じレースの成績表の風向きとの差 (成績 - 直前) mod 16 の分布を出す。差がほぼ一定ならその値が対応
- 場ごとの向き（course_dir）の一覧も出す。風の「追い／向かい」は (風向き - 場の向き) mod 16 で求める予定
"""
import glob
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def load_before() -> pd.DataFrame:
    fs = glob.glob(str(ROOT / "data/live/before/**/*.parquet"), recursive=True) + \
        glob.glob(str(ROOT / "data/backfill/before/*.parquet"))
    b = pd.concat((pd.read_parquet(f) for f in fs), ignore_index=True)
    if "course_dir" not in b:
        return b.iloc[0:0]
    b = b[b["course_dir"].notna() & b["wind_dir"].notna()]
    b["date"] = pd.to_datetime(b["date"])
    return b.drop_duplicates(["date", "jcd", "rno"], keep="last")


def main():
    b = load_before()
    print("直前情報（新しい形式）:", len(b), "レース")
    if b.empty:
        return
    print("\n場の向き（course_dir）:")
    print(b.groupby("jcd")["course_dir"].agg(lambda s: s.mode().iat[0]).to_string())
    r = pd.concat(pd.read_parquet(f, columns=["date", "jcd", "rno", "wind_dir", "wind"])
                  for f in glob.glob(str(ROOT / "data/races/*.parquet")))
    m = b.merge(r, on=["date", "jcd", "rno"], suffixes=("_b", "_k"))
    m = m[(m["wind_dir_k"] > 0) & (m["wind_k"] >= 2)]  # 無風・弱風は向きがぶれるので除く
    print("\n成績表と照合できた（風2m以上）:", len(m), "レース")
    if m.empty:
        return
    d = ((m["wind_dir_k"] - m["wind_dir_b"]) % 16).astype(int)
    print("差 (成績 - 直前) mod 16 の分布:")
    print(d.value_counts().sort_index().to_string())
    print("\n場ごとの最多の差:")
    print(m.assign(d=d).groupby("jcd")["d"].agg(lambda s: f"{s.mode().iat[0]} ({(s == s.mode().iat[0]).mean():.0%}, n={len(s)})").to_string())


if __name__ == "__main__":
    main()
