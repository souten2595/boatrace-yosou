"""レース前に分かる情報だけで作る特徴量（展示情報なし版）.

・番組表の数値（勝率・2連率・モーター・ボート・級別・年齢・体重）
・選手のコース別成績（そのレースの前日までの累積。枠なり＝枠番のコースで参照）  … 重点①
・選手の平均ST・コース別平均ST・F回数（前日まで）                          … 重点②
・前づけ率（前日まで）、場、時間帯、レース名の種類、レース内での相対値
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import motor
from .analyze import load

PRIOR_M = 15  # 件数が少ない選手を全体平均に寄せる強さ


def _race_kind(name: str) -> int:
    name = str(name)
    for k, v in (("優勝", 5), ("準優", 4), ("ドリーム", 3), ("選抜", 2), ("特選", 2), ("予選", 1)):
        if k in name:
            return v
    return 0


def _term(date) -> pd.Series:
    """級別審査の期間（5〜10月＝前期、11〜4月＝後期）を数値で。F回数の数え始め."""
    d = pd.to_datetime(pd.Series(date))
    m, y = d.dt.month, d.dt.year
    return pd.Series(np.where(m.between(5, 10), y * 10 + 1, np.where(m >= 11, y * 10 + 2, (y - 1) * 10 + 2)),
                     index=d.index)


# 場の都道府県（地元選手の判定）
JCD_PREF = {1: "群馬", 2: "埼玉", 3: "東京", 4: "東京", 5: "東京", 6: "静岡", 7: "愛知", 8: "愛知", 9: "三重",
            10: "福井", 11: "滋賀", 12: "大阪", 13: "兵庫", 14: "徳島", 15: "香川", 16: "岡山", 17: "広島",
            18: "山口", 19: "山口", 20: "福岡", 21: "福岡", 22: "福岡", 23: "佐賀", 24: "長崎"}
SFEATS = ["s_n", "s_avg", "s_win", "s_top2", "s_last", "s_bad", "s_avg_rank", "s_avg_diff"]
FFEATS = ["f_term", "f_days", "jimoto"]
TFEATS = ["t_lvl", "tide_in_c"]  # 潮位（干満のある15場。reports/extra_factors.md）
TIDE_DIR = Path(__file__).resolve().parent.parent / "data" / "tide"
_TIDE = {}


def _tide_tables():
    if "h" not in _TIDE:
        f = TIDE_DIR / "hourly.parquet"
        if not f.exists():
            _TIDE["h"] = None
        else:
            t = pd.read_parquet(f)
            t["ts"] = (pd.to_datetime(t["date"]).astype("datetime64[s]").astype("int64") / 3600.0
                       + t["hour"].astype(float))
            _TIDE["h"] = t.sort_values(["jcd", "ts"])
            _TIDE["mu"] = t.groupby("jcd")["tide"].agg(["mean", "std"])
            sl = pd.read_csv(TIDE_DIR / "slope.csv")
            _TIDE["slope"] = dict(zip(sl["jcd"].astype(int), sl["slope"]))
    return _TIDE


def add_tide(x: pd.DataFrame) -> pd.DataFrame:
    """発走（締切＋2分）の潮位（場ごとに標準化）と、場別の1コースへの効き（傾き×潮位）.
    傾きは学習期間（〜2025-06）の1コース1着率から求めた固定値（data/tide/slope.csv）."""
    x["t_lvl"] = np.nan
    x["tide_in_c"] = np.nan
    tb = _tide_tables()
    if tb["h"] is None or "deadline" not in x:
        return x
    hm = x["deadline"].astype(str).str.extract(r"(\d+):(\d+)").astype(float)
    q = (pd.to_datetime(x["date"]).astype("datetime64[s]").astype("int64") / 3600.0
         + hm[0] + (hm[1] + 2) / 60).values
    jc = x["jcd"].astype(int).values
    lv = np.full(len(x), np.nan)
    for j in np.unique(jc):
        if j not in tb["mu"].index:
            continue
        tt = tb["h"][tb["h"]["jcd"] == j]
        m = (jc == j) & ~np.isnan(q)
        ok = m & (q >= tt["ts"].iloc[0]) & (q <= tt["ts"].iloc[-1])
        lv[ok] = (np.interp(q[ok], tt["ts"].values, tt["tide"].values.astype(float))
                  - tb["mu"].loc[j, "mean"]) / tb["mu"].loc[j, "std"]
    x["t_lvl"] = lv
    ti = pd.Series(jc).map(tb["slope"]).values * lv
    x["tide_in_c"] = np.where(x["course"].values == 1, ti, -ti / 5)
    return x


def _series(s) -> tuple:
    """節間成績（番組表の今節の着順。その日より前）→ 走数・平均着・1着率・2連対率・直近2走・F/L/S等の数."""
    s = s if isinstance(s, str) else ""
    f = [int(c) for c in s if c in "123456"]
    bad = sum(c in "FLS" for c in s)
    n = len(f) + bad
    if n == 0:
        return (0, np.nan, np.nan, np.nan, np.nan, 0)
    ff = f + [6] * bad
    last = f[-2:] if f else [6]
    return (n, float(np.mean(ff)), sum(v == 1 for v in f) / n, sum(v <= 2 for v in f) / n, float(np.mean(last)), bad)


def add_series_f(x: pd.DataFrame) -> pd.DataFrame:
    """節間成績・F持ち・地元の特徴（build の中で使う）."""
    if "series_res" in x:
        x[SFEATS[:6]] = pd.DataFrame([_series(v) for v in x["series_res"]], index=x.index)
    else:
        for c in SFEATS[:6]:
            x[c] = np.nan
    g = x.groupby(["date", "jcd", "rno"])["s_avg"]
    x["s_avg_rank"] = g.rank()
    x["s_avg_diff"] = x["s_avg"] - g.transform("mean")
    cur = _term(x["date"])
    x["f_term"] = np.where(x["a_term"] == cur, x["a_tf"], 0).astype(float)
    x["f_days"] = (x["date"] - pd.to_datetime(x["a_lastf"])).dt.days.clip(upper=400).fillna(400).astype(float)
    x["jimoto"] = (x["branch"].astype(str).str.strip() == x["jcd"].astype(int).map(JCD_PREF)).astype(float) \
        if "branch" in x else np.nan
    return x


def history_tables(e: pd.DataFrame):
    """前日までの累積を as-of 結合するための、日ごとの累積表."""
    h = e[e["course"].between(1, 6)].copy()
    h["win"] = (h["finish"] == 1).astype(float)
    h["top2"] = h["finish"].isin([1, 2]).astype(float)
    h["top3"] = h["finish"].isin([1, 2, 3]).astype(float)
    h["stv"] = h["st"].where(h["st"] > 0)
    h["st_n"] = h["stv"].notna().astype(float)
    h["isF"] = (h["st_flag"].astype(str) == "F").astype(float)
    h["inside"] = (h["course"] < h["waku"]).astype(float)
    h["term"] = _term(h["date"])

    def cum(keys):
        d = h.groupby(keys + ["date"]).agg(
            n=("win", "size"), w=("win", "sum"), t2=("top2", "sum"), t3=("top3", "sum"),
            st_s=("stv", "sum"), st_n=("st_n", "sum"), f=("isF", "sum"), ins=("inside", "sum")
        ).reset_index().sort_values("date")
        if keys == ["toban"]:
            # 今期（5〜10月／11〜4月）のF回数と、最後にFを切った日（F持ちはスタートを控える）
            d["term"] = _term(d["date"])
            d["tf"] = d.groupby(["toban", "term"])["f"].cumsum()
            d["lastf"] = d["date"].where(d["f"] > 0)
            d["lastf"] = d.groupby("toban")["lastf"].ffill()
        g = d.groupby(keys)
        for c in ("n", "w", "t2", "t3", "st_s", "st_n", "f", "ins"):
            d[c] = g[c].cumsum()
        return d

    return cum(["toban", "course"]), cum(["toban"])


def _asof(left: pd.DataFrame, right: pd.DataFrame, by: list[str], prefix: str):
    left = left.sort_values("date")
    r = right.rename(columns={c: f"{prefix}{c}" for c in right.columns if c not in by + ["date"]})
    out = pd.merge_asof(left, r.sort_values("date"), on="date", by=by, allow_exact_matches=False)
    return out


def build(rows: pd.DataFrame, races: pd.DataFrame | None, hc: pd.DataFrame, ht: pd.DataFrame,
          mt: tuple | None = None) -> pd.DataFrame:
    """rows: 番組表の選手行（date,jcd,rno,waku,toban,…）。艇ごとの特徴量を返す.
    mt: (モーターの日別累積, 過去の番組表の jcd/date/motor_2r) があればモーター本来の力を足す."""
    x = rows.copy()
    x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
    x["course"] = x["waku"].astype("int64")  # 枠なり前提
    x["toban"] = x["toban"].astype("int64")
    hc = hc.copy(); ht = ht.copy()
    for d in (hc, ht):
        d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
        d["toban"] = d["toban"].astype("int64")
    hc["course"] = hc["course"].astype("int64")
    x = _asof(x, hc, ["toban", "course"], "c_")
    x = _asof(x, ht, ["toban"], "a_")

    # コース別の全体平均（事前分布）
    base = {1: .55, 2: .14, 3: .12, 4: .10, 5: .06, 6: .02}
    base2 = {1: .72, 2: .40, 3: .32, 4: .27, 5: .18, 6: .10}
    x["c_n"] = x["c_n"].fillna(0)
    x["c_win"] = (x["c_w"].fillna(0) + x["course"].map(base) * PRIOR_M) / (x["c_n"] + PRIOR_M)
    x["c_top2"] = (x["c_t2"].fillna(0) + x["course"].map(base2) * PRIOR_M) / (x["c_n"] + PRIOR_M)
    x["c_st"] = x["c_st_s"] / x["c_st_n"]
    x["a_st"] = x["a_st_s"] / x["a_st_n"]
    x["a_win"] = x["a_w"] / x["a_n"]
    x["a_fpr"] = x["a_f"] / x["a_n"]          # フライング率
    x["maezuke"] = x["a_ins"] / x["a_n"]      # 前づけ率
    x["c_st"] = x["c_st"].fillna(x["a_st"])
    x = add_series_f(x)

    # レース内の相対値
    g = x.groupby(["date", "jcd", "rno"])
    for c in ("nat_win", "loc_win", "motor_2r", "c_win", "a_st", "c_st"):
        x[f"{c}_rank"] = g[c].rank(ascending=(c in ("a_st", "c_st")), method="average")
        x[f"{c}_diff"] = x[c] - g[c].transform("mean")
    # 1号艇の情報（イン逃げの強さ）
    one = x[x["waku"] == 1][["date", "jcd", "rno", "nat_win", "c_win", "c_st", "cls", "motor_2r"]]
    one = one.rename(columns={c: f"in_{c}" for c in ("nat_win", "c_win", "c_st", "cls", "motor_2r")})
    x = x.merge(one, on=["date", "jcd", "rno"], how="left")
    x["st_vs_in"] = x["in_c_st"] - x["c_st"]   # 正 = 自分のほうが1号艇よりSTが早い
    # 内側隣の艇とのST差（壁）
    x = x.sort_values(["date", "jcd", "rno", "waku"])
    x["st_vs_inner"] = x.groupby(["date", "jcd", "rno"])["c_st"].shift(1) - x["c_st"]
    x = add_tide(x)
    x["kind"] = x["race_name"].map(_race_kind) if "race_name" in x else 0
    if "deadline" in x:
        x["hour"] = x["deadline"].astype(str).str[:2].astype(float)
    if mt is not None:
        d, hist = mt
        cur = x[["jcd", "date", "motor_2r"]].copy()
        cur["date"] = cur["date"].astype("datetime64[s]")
        hh = hist.copy(); hh["date"] = pd.to_datetime(hh["date"]).astype("datetime64[s]")
        per = motor.periods(pd.concat([hh[~hh["date"].isin(cur["date"].unique())], cur]))
        x = motor.add(x, d, per)
    return x


FEATS = ["waku", "jcd", "cls", "age", "weight", "nat_win", "nat_2r", "loc_win", "loc_2r",
         "motor_2r", "boat_2r", "c_n", "c_win", "c_top2", "c_st", "a_st", "a_win", "a_fpr", "maezuke",
         "nat_win_rank", "nat_win_diff", "loc_win_rank", "motor_2r_rank", "motor_2r_diff",
         "c_win_rank", "c_win_diff", "a_st_rank", "c_st_rank", "c_st_diff",
         "in_nat_win", "in_c_win", "in_c_st", "in_cls", "in_motor_2r", "st_vs_in", "st_vs_inner",
         "kind", "hour"] + motor.MFEATS + SFEATS + FFEATS + TFEATS


def training_frame():
    r, e = load("races"), load("entries")
    r = r[r["weather"].notna()]
    e = e.merge(r[["date", "jcd", "rno", "race_name", "deadline"]], on=["date", "jcd", "rno"], how="inner",
                suffixes=("", "_r"))
    hc, ht = history_tables(e)
    x = build(e, r, hc, ht)
    # モーター本来の力（前日まで）
    hist = e[["jcd", "date", "motor_2r"]].copy()
    hist["date"] = pd.to_datetime(hist["date"]).astype("datetime64[s]")
    hist["jcd"] = hist["jcd"].astype("int64")
    per = motor.periods(hist)
    xx = x.copy(); xx["jcd"] = xx["jcd"].astype("int64")
    d = motor.daily(motor.residuals(xx.merge(per, on=["jcd", "date"])))
    x = motor.add(xx, d, per)
    x["y"] = (x["finish"] == 1).fillna(False).astype(int)
    return x, hc, ht, (d, hist)
