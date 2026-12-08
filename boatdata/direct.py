"""締切前の予想（直前モデル）：朝の特徴に、直前情報（進入・展示タイム・風・波）を足した勝ちモデル.

学習は過去データで行う。直前情報の代わりに、
 - 進入：本番のコース（展示の進入とほぼ同じ）
 - 展示タイム：成績表の展示タイム
 - 風・波：成績表の値（レース時）
を使う。検証（reports/direct.md）で 1着 logloss 1.186→1.166。
風向きは、直前情報ページのコードと成績表の方角コードの対応が分かり次第入れる（今は風速・波高のみ）。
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
DFEATS = FEATS + WIND + COURSE + TENJI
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
    x, hc, ht, mt = training_frame()
    x["jcd"] = x["jcd"].astype(int)
    x["date"] = x["date"].astype("datetime64[s]")
    e = load("entries")[RACE + ["waku", "course"]].rename(columns={"course": "act"})
    r = load("races")[RACE + ["wind", "wave"]]
    for d in (e, r):
        d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
        d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
    e["waku"] = e["waku"].astype(int)
    x = x.merge(e, on=RACE + ["waku"], how="left").merge(r, on=RACE, how="left")
    x = add(x, hc)
    m = lgb.LGBMClassifier(**PARAMS).fit(_num(x), x["y"], categorical_feature=["jcd"])
    return m, hc, ht, mt


def predict(m, rows: pd.DataFrame, before: dict, hc: pd.DataFrame) -> dict[int, float]:
    """rows: 当日のそのレースの朝の特徴（features.build の出力、6艇）。before: 直前情報."""
    x = rows.copy()
    x["act"] = [before.get(f"ex_course{int(w)}") or int(w) for w in x["waku"]]
    x["tenji"] = [before.get(f"tenji{int(w)}") for w in x["waku"]]
    x["wind"] = before.get("wind")
    x["wave"] = before.get("wave")
    x = add(x, hc)
    p = m.predict_proba(_num(x))[:, 1]
    p = p / p.sum()
    return {int(w): float(v) for w, v in zip(x["waku"], p)}
