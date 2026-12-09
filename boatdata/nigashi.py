"""逃し率：その選手が2〜4コースにいたとき、1コースの艇に逃げられた率（前日まで）.

差し・まくりが決まる率の裏返しではなく、「壁になれずに外にまくらせる」「1マークで抵抗できない」も含む。
件数が少ない選手はコース別の全体平均に寄せる。
"""
from __future__ import annotations

import pandas as pd

RACE = ["date", "jcd", "rno"]
M = 20
NFEATS = ["nig", "nig2", "nig3", "nig4", "nig_diff"]


def table(e: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """e: entries（date, jcd, rno, toban, course, finish）→ (toban, course, date) ごとの累積."""
    e = e[e["course"].between(1, 6)].copy()
    e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
    one = e[e["course"] == 1][RACE + ["finish"]].rename(columns={"finish": "f1"})
    x = e[e["course"].between(2, 4)].merge(one, on=RACE)
    x["nige"] = (x["f1"] == 1).astype(float)
    base = x.groupby("course")["nige"].mean().to_dict()
    d = x.groupby(["toban", "course", "date"])["nige"].agg(["size", "sum"]).reset_index().sort_values("date")
    g = d.groupby(["toban", "course"])
    d["n"], d["s"] = g["size"].cumsum(), g["sum"].cumsum()
    d[["toban", "course"]] = d[["toban", "course"]].astype("int64")
    return d[["toban", "course", "date", "n", "s"]], base


def add(x: pd.DataFrame, d: pd.DataFrame, base: dict, course_col: str = "course") -> pd.DataFrame:
    """x の各艇に、そのコースでの逃し率 nig と、レースの2〜4コースの逃し率 nig2〜4 を付ける."""
    x = x.copy()
    x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
    x["_c"] = x[course_col].astype("int64")
    x["toban"] = x["toban"].astype("int64")
    r = d.rename(columns={"course": "_c"})
    x = pd.merge_asof(x.sort_values("date"), r.sort_values("date"), on="date", by=["toban", "_c"],
                      allow_exact_matches=False)
    b = x["_c"].map(base)
    x["nig"] = ((x["s"].fillna(0) + b * M) / (x["n"].fillna(0) + M)).where(x["_c"].between(2, 4))
    x["nig_diff"] = x["nig"] - b
    for c in (2, 3, 4):
        v = x[x["_c"] == c][RACE + ["nig"]].rename(columns={"nig": f"nig{c}"})
        x = x.merge(v, on=RACE, how="left")
    return x.drop(columns=["n", "s", "_c"])
