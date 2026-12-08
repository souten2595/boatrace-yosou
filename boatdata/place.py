"""2・3着モデル：「1着が決まった後の2着」「1・2着が決まった後の3着」を学習する.

Harville（1着確率だけから2・3着を計算）は、
 - 1着艇のコースによって2着に来やすいコース（例：1号艇が逃げたら2着は2・3コース）を考えない
 - 選手ごとの「勝てないけど2・3着に残す」力を考えない
 - 人気薄の組み合わせを高く見積もる
という弱点があるので、条件つきのモデルで置き換える。

P(a-b-c) = P1(a) × P2(b | a) × P3(c | a, b)
"""
from __future__ import annotations

from itertools import permutations

import lightgbm as lgb
import numpy as np
import pandas as pd

RACE = ["date", "jcd", "rno"]

# 各艇の特徴（features.build の列から）
OWN = ["waku", "cls", "age", "weight", "nat_win", "nat_2r", "loc_win", "loc_2r", "motor_2r", "boat_2r",
       "c_n", "c_win", "c_top2", "c_top3", "c_2nd", "c_3rd", "c_st", "a_st", "a_win", "a_fpr", "maezuke",
       "nat_win_rank", "c_win_rank", "c_st_rank", "motor_2r_rank"]
# 1着艇（と2着艇）の特徴
WIN = ["waku", "nat_win", "c_win", "c_st", "cls"]
CTX = ["jcd", "kind", "hour"]

P2_FEATS = OWN + [f"w1_{c}" for c in WIN] + ["rel1", "adj1", "outer1", "st_vs_w1", "win_diff_w1", "p1_self", "p1_w"] + CTX
P3_FEATS = P2_FEATS + [f"w2_{c}" for c in WIN] + ["rel2", "adj2", "n_inner_left"]

PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def add_place_rates(x: pd.DataFrame) -> pd.DataFrame:
    """コース別の2着率・3着率（勝てなかったときに残す力）。少ない件数は全体平均に寄せる."""
    base3 = {1: .82, 2: .58, 3: .50, 4: .45, 5: .33, 6: .20}
    m = 15
    n = x["c_n"].fillna(0)
    x["c_top3"] = (x["c_t3"].fillna(0) + x["course"].map(base3) * m) / (n + m)
    x["c_2nd"] = x["c_top2"] - x["c_win"]
    x["c_3rd"] = x["c_top3"] - x["c_top2"]
    return x


def _pairs(x: pd.DataFrame, first: pd.DataFrame, second: pd.DataFrame | None = None) -> pd.DataFrame:
    """first: RACE + waku（1着艇）。second があれば 2着艇も。残りの艇の行を作る."""
    w = x[RACE + WIN + ["p1"]].rename(columns={c: f"w1_{c}" for c in WIN + ["p1"]})
    f = first.rename(columns={"waku": "w1_waku"}).merge(w, on=RACE + ["w1_waku"])
    d = x.merge(f, on=RACE)
    d = d[d["waku"] != d["w1_waku"]]
    d["rel1"] = d["waku"] - d["w1_waku"]
    d["adj1"] = (d["rel1"].abs() == 1).astype(float)
    d["outer1"] = (d["rel1"] > 0).astype(float)
    d["st_vs_w1"] = d["w1_c_st"] - d["c_st"]
    d["win_diff_w1"] = d["nat_win"] - d["w1_nat_win"]
    d["p1_self"] = d["p1"]
    d["p1_w"] = d["w1_p1"]
    if second is not None:
        w2 = x[RACE + WIN].rename(columns={c: f"w2_{c}" for c in WIN})
        s = second.rename(columns={"waku": "w2_waku"}).merge(w2, on=RACE + ["w2_waku"])
        d = d.merge(s, on=RACE + ["w1_waku"])
        d = d[d["waku"] != d["w2_waku"]]
        d["rel2"] = d["waku"] - d["w2_waku"]
        d["adj2"] = (d["rel2"].abs() == 1).astype(float)
        d["n_inner_left"] = (d["waku"] - 1 - (d["w1_waku"] < d["waku"]) - (d["w2_waku"] < d["waku"])).astype(float)
    return d


def train_frames(x: pd.DataFrame):
    """学習用：実際の1着・2着を条件にした行（教師あり）."""
    fin = x[x["finish"].between(1, 3)]
    first = fin[fin["finish"] == 1][RACE + ["waku"]]
    sec = fin[fin["finish"] == 2][RACE + ["waku"]]
    # 1・2・3着がそろっているレースだけ
    ok = fin.groupby(RACE)["finish"].nunique()
    ok = ok[ok == 3].reset_index()[RACE]
    first, sec = first.merge(ok, on=RACE), sec.merge(ok, on=RACE)
    d2 = _pairs(x, first)
    d2["y"] = (d2["finish"] == 2).fillna(False).astype(int)
    sec = sec.merge(first.rename(columns={"waku": "w1_waku"}), on=RACE)
    d3 = _pairs(x, first, sec)
    d3["y"] = (d3["finish"] == 3).fillna(False).astype(int)
    return d2, d3


def _num(d: pd.DataFrame, feats):
    out = d[feats].apply(pd.to_numeric, errors="coerce").astype(float)
    return out


def fit(x: pd.DataFrame):
    d2, d3 = train_frames(x)
    m2 = lgb.LGBMClassifier(**PARAMS).fit(_num(d2, P2_FEATS), d2["y"], categorical_feature=["jcd"])
    m3 = lgb.LGBMClassifier(**PARAMS).fit(_num(d3, P3_FEATS), d3["y"], categorical_feature=["jcd"])
    return m2, m3


def trifecta(x: pd.DataFrame, m2, m3, chunk: int = 2000) -> pd.DataFrame:
    """メモリ節約のため、レースを分けて計算する."""
    keys = x[RACE].drop_duplicates().reset_index(drop=True)
    outs = []
    for i in range(0, len(keys), chunk):
        k = keys.iloc[i:i + chunk]
        outs.append(_trifecta(x.merge(k, on=RACE), m2, m3))
    return pd.concat(outs, ignore_index=True)


def _trifecta(x: pd.DataFrame, m2, m3) -> pd.DataFrame:
    """x: 1レース6艇の特徴（p1 = 1着確率 を含む）。全レースの 3連単 120通りの確率を返す."""
    races = x[RACE].drop_duplicates()
    first = races.merge(pd.DataFrame({"waku": range(1, 7)}), how="cross")
    first = first.merge(x[RACE + ["waku"]], on=RACE + ["waku"])  # 出走している艇だけ
    d2 = _pairs(x, first)
    d2["q2"] = m2.predict_proba(_num(d2, P2_FEATS))[:, 1]
    d2["q2"] /= d2.groupby(RACE + ["w1_waku"])["q2"].transform("sum")
    sec = d2[RACE + ["w1_waku", "waku"]].rename(columns={"waku": "w2_waku"})
    d3 = _pairs(x, first, sec.rename(columns={"w2_waku": "waku"}))
    d3["q3"] = m3.predict_proba(_num(d3, P3_FEATS))[:, 1]
    d3["q3"] /= d3.groupby(RACE + ["w1_waku", "w2_waku"])["q3"].transform("sum")
    t = d3[RACE + ["w1_waku", "w2_waku", "waku", "q3"]].rename(columns={"waku": "w3_waku"})
    t = t.merge(d2[RACE + ["w1_waku", "waku", "q2", "w1_p1"]].rename(columns={"waku": "w2_waku"}),
                on=RACE + ["w1_waku", "w2_waku"])
    t["prob"] = t["w1_p1"] * t["q2"] * t["q3"]
    return t[RACE + ["w1_waku", "w2_waku", "w3_waku", "prob"]].rename(
        columns={"w1_waku": "a", "w2_waku": "b", "w3_waku": "c"})


def harville_all(x: pd.DataFrame, combos: pd.DataFrame) -> pd.DataFrame:
    """combos: RACE + a,b,c（例：trifecta の出力）に Harville の確率をつける."""
    p = x[RACE + ["waku", "p1"]]
    t = combos[RACE + ["a", "b", "c"]].copy()
    for k in "abc":
        t = t.merge(p.rename(columns={"waku": k, "p1": f"p{k}"}), on=RACE + [k])
    t["prob"] = t.pa * t.pb / (1 - t.pa) * t.pc / (1 - t.pa - t.pb)
    return t[RACE + ["a", "b", "c", "prob"]]


def to_dict(t: pd.DataFrame) -> dict:
    """1レース分の 3連単確率 → {"1-2-3": 0.12, ...}（小さい値は省く）."""
    return {f"{int(a)}-{int(b)}-{int(c)}": round(float(p), 5)
            for a, b, c, p in zip(t["a"], t["b"], t["c"], t["prob"]) if p >= 1e-5}


ORDER = list(permutations(range(1, 7), 3))   # 3連単 120通りの並び（picks の "tri" はこの順）


def oof_p1(x: pd.DataFrame, fit_predict) -> pd.Series:
    """学習用の p1：その年を抜いて学習した勝ちモデルで出す（自分を見ないように）."""
    out = pd.Series(np.nan, index=x.index)
    yr = x["date"].dt.year
    for y in sorted(yr.unique()):
        m = yr == y
        out[m] = fit_predict(x[~m], x[m])
    return out


def to_list(t: pd.DataFrame) -> list[int]:
    """1レース分 → ORDER 順の確率×10万（整数。JSON を小さくするため）."""
    d = {(int(a), int(b), int(c)): p for a, b, c, p in zip(t["a"], t["b"], t["c"], t["prob"])}
    s = sum(d.values()) or 1
    return [int(round(d.get(k, 0) / s * 1e5)) for k in ORDER]
