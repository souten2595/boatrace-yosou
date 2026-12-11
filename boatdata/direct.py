"""締切前の予想（直前モデル）：朝の特徴に、直前情報（進入・展示タイム・風・波）を足した勝ちモデル.

学習は過去データで行う。直前情報の代わりに、
 - 進入：本番のコース（展示の進入とほぼ同じ）
 - 展示タイム：成績表の展示タイム
 - 風・波：成績表の値（レース時）
を使う。検証（reports/direct.md）で 1着 logloss 1.186→1.166。
風向き：コースに対する向き（8方向＋無風）を使う（2026-12-11〜）。成績表の方角は場の向きで直す（COURSE_DIR、tools/wind_map.py）。
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .analyze import load
from .features import FEATS, training_frame

RACE = ["date", "jcd", "rno"]
WIND = ["wind", "wave"]
COURSE = ["act", "moved", "k_win", "k_st", "k_win_rank", "k_st_vs_inner", "n_moved"]
TENJI = ["t_dev", "t_rank"]
# コースに対する風向き（8方向＋無風の9種類。2026-12-11 うちはたさん決定、tools/eval_wind_dir.py で 1着 logloss −0.06%）
WDIR = ["wdir9"]
# その日のその場の、それまでのレースのイン逃げ率（ボートレース日和の「場状況」から。2026-12-11 うちはたさん決定、
# tools/eval_biyori.py で 1着 logloss −0.44%）。day_n＝それまでのレース数、day_in＝そのうち1コースが1着の割合
DAY = ["day_n", "day_in"]
DFEATS = FEATS + WIND + COURSE + TENJI + WDIR + DAY
# 場の向き（直前情報の course_dir、tools/wind_map.py で確認）。平和島(4)はまだ記録なし
COURSE_DIR = {1: 14, 2: 16, 3: 4, 5: 9, 6: 13, 7: 11, 8: 9, 9: 8, 10: 14, 11: 13, 12: 13, 13: 10, 14: 15,
              15: 7, 16: 13, 17: 11, 18: 7, 19: 11, 20: 10, 21: 1, 22: 2, 23: 12, 24: 3}


def _sector(rel):
    """直前情報の is-wind 番号と同じ向き（0〜15）を、2つずつまとめた8方向（0〜7）にする."""
    return np.round(np.asarray(rel, dtype=float) / 2) % 8


def wdir_hist(jcd: pd.Series, wind_dir: pd.Series, wind: pd.Series) -> np.ndarray:
    """成績表の風向き（方角）→ コースに対する向き。直前 ＝ 成績 ＋ 場の向き − 9（mod 16）。無風は8."""
    wd = pd.to_numeric(wind_dir, errors="coerce").astype(float)
    ws = pd.to_numeric(wind, errors="coerce").astype(float)
    cd = jcd.astype(int).map(COURSE_DIR).astype(float)
    out = _sector((wd + cd - 9) % 16)
    out = np.where((wd.fillna(0) <= 0) | (ws.fillna(0) <= 0), 8, out)
    return np.where(wd.isna() | cd.isna(), np.nan, out)


def wdir_live(wind_dir, wind) -> float:
    """直前情報の is-wind 番号（1〜16、17＝無風）→ 9種類."""
    try:
        wd, ws = float(wind_dir), float(wind or 0)
    except (TypeError, ValueError):
        return np.nan
    if wd != wd:
        return np.nan
    if wd >= 17 or wd <= 0 or ws <= 0:
        return 8.0
    return float(_sector(wd % 16))
BASE = {1: .55, 2: .14, 3: .12, 4: .10, 5: .06, 6: .02}
PARAMS = dict(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def add(x: pd.DataFrame, hc: pd.DataFrame) -> pd.DataFrame:
    """x に act（進入コース）, tenji, wind, wave が入っている前提で、直前の特徴を足す."""
    x = x.copy()
    x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
    x["act"] = pd.to_numeric(x["act"], errors="coerce")
    x["act"] = x["act"].where(x["act"].between(1, 6), x["waku"]).astype("int64")
    x["toban"] = x["toban"].astype("int64")
    h = hc.rename(columns={"course": "act", "n": "k_n", "w": "k_w", "st_s": "k_sts", "st_n": "k_stn"})
    h = h[["toban", "act", "date", "k_n", "k_w", "k_sts", "k_stn"]].copy()
    h["date"] = pd.to_datetime(h["date"]).astype("datetime64[s]")
    h[["toban", "act"]] = h[["toban", "act"]].astype("int64")
    x = pd.merge_asof(x.sort_values("date"), h.sort_values("date"), on="date", by=["toban", "act"],
                      allow_exact_matches=False)
    x["k_win"] = (x["k_w"].fillna(0) + x["act"].map(BASE) * 15) / (x["k_n"].fillna(0) + 15)
    x["k_st"] = (x["k_sts"] / x["k_stn"]).fillna(x["a_st"])
    x["moved"] = (x["act"] - x["waku"]).astype(float)
    g = x.groupby(RACE)
    x["k_win_rank"] = g["k_win"].rank(ascending=False)
    x["n_moved"] = g["moved"].transform(lambda s: (s != 0).sum())
    x = x.sort_values(RACE + ["act"])
    x["k_st_vs_inner"] = x.groupby(RACE)["k_st"].shift(1) - x["k_st"]
    t = pd.to_numeric(x["tenji"], errors="coerce")
    t = t.where(t.between(6.0, 7.5))
    x["t_dev"] = t - t.groupby([x["date"], x["jcd"], x["rno"]]).transform("mean")
    x["t_rank"] = t.groupby([x["date"], x["jcd"], x["rno"]]).rank()
    x = x.drop(columns=["k_n", "k_w", "k_sts", "k_stn"])
    return x.sort_values(RACE + ["waku"])


def _num(x):
    return x[DFEATS].apply(pd.to_numeric, errors="coerce").astype("float32")


def train():
    """過去データ全部で直前モデルを学習。(モデル, hc, ht, mt) を返す（当日の特徴づくりに使う）."""
    x, hc, ht, mt = frame()
    m = lgb.LGBMClassifier(**PARAMS).fit(_num(x), x["y"], categorical_feature=["jcd"] + WDIR)
    return m, hc, ht, mt


def frame():
    """直前モデルの学習データ（展示・進入・風・風向き・当日のイン逃げ率入り）。(x, hc, ht, mt)."""
    x, hc, ht, mt = training_frame()
    x["jcd"] = x["jcd"].astype(int)
    x["date"] = x["date"].astype("datetime64[s]")
    e = load("entries")[RACE + ["waku", "course"]].rename(columns={"course": "act"})
    r = load("races")[RACE + ["wind", "wave", "wind_dir"]]
    for d in (e, r):
        d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
        d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
    e["waku"] = e["waku"].astype(int)
    r["wdir9"] = wdir_hist(r["jcd"], r["wind_dir"], r["wind"])
    w1 = e[e["act"] == 1][RACE].assign(in_win=1.0)
    f1 = load("entries")[RACE + ["course", "finish"]]
    f1 = f1[(f1["course"] == 1)].assign(in_win=lambda d: (d["finish"] == 1).astype(float))[RACE + ["in_win"]]
    f1["date"] = pd.to_datetime(f1["date"]).astype("datetime64[s]"); f1[["jcd", "rno"]] = f1[["jcd", "rno"]].astype(int)
    r = r.merge(f1, on=RACE, how="left").sort_values(RACE)
    g = r.groupby(["date", "jcd"])["in_win"]
    r["day_n"] = g.cumcount()
    r["day_in"] = (g.cumsum() - r["in_win"].fillna(0)) / r["day_n"].replace(0, np.nan)
    r = r.drop(columns=["in_win"])
    del w1
    x = x.merge(e, on=RACE + ["waku"], how="left").merge(r.drop(columns=["wind_dir"]), on=RACE, how="left")
    x = add(x, hc)
    return x, hc, ht, mt


def prepare(rows: pd.DataFrame, before: dict, hc: pd.DataFrame, day: tuple | None = None) -> pd.DataFrame:
    """当日のそのレースの朝の特徴に直前情報を足した特徴（predict と2・3着の作り直し placeb で使う）."""
    x = rows.copy()
    x["act"] = [before.get(f"ex_course{int(w)}") or int(w) for w in x["waku"]]
    x["tenji"] = [before.get(f"tenji{int(w)}") for w in x["waku"]]
    x["wind"] = before.get("wind")
    x["wave"] = before.get("wave")
    x["wdir9"] = wdir_live(before.get("wind_dir"), before.get("wind"))
    x["day_n"], x["day_in"] = (day if day else (np.nan, np.nan))
    return add(x, hc)


def predict(m, rows: pd.DataFrame, before: dict, hc: pd.DataFrame, day: tuple | None = None) -> dict[int, float]:
    """rows: 当日のそのレースの朝の特徴（features.build の出力、6艇）。before: 直前情報。
    day: (その日のその場のそれまでのレース数, そのうち1コースが1着の割合)。分からなければ None."""
    x = prepare(rows, before, hc, day)
    p = m.predict_proba(_num(x))[:, 1]
    p = p / p.sum()
    return {int(w): float(v) for w, v in zip(x["waku"], p)}
