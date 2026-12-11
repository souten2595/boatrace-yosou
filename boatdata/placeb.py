"""締切前の2・3着の作り直し（案B、2026-12-12 うちはたさん決定）.

今まで：朝の2・3着モデル（展示なし、p1＝朝の1着率）の3連単に、締切前の1着率との比を
        1着に1乗・2着に0.5乗・3着に0.25乗で掛けていた（picks.tri_table）。
これから：締切前の1着率（直前モデル）を p1 にして、展示タイムの差も入れた2・3着モデルで3連単を出し直す。
検証（tools/eval_place_tenji2.py・reports/place_tenji2.md、2025-07〜 約8万レース）：3連単 logloss 3.7335 → 3.7257（−0.21%）。

学習は朝（program-today）に1回：python -m boatdata.placeb train <YYYYMMDD> → .cache/placeb_<日付>.pkl
（数MB。GitHub の actions/cache で picks-notify に渡す。無ければ picks は今までの tri_table に戻る）。
"""
from __future__ import annotations

import gc
import pickle
import sys
from contextlib import contextmanager
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import direct, place

ROOT = Path(__file__).resolve().parent.parent
TJ2 = ["t_dev", "t_rank", "w1_t_dev"]
TJ3 = TJ2 + ["w2_t_dev"]
FROM = "2023-01-01"          # 2・3着モデルの学習に使う期間の始め（メモリの都合。検証と同じ）
SPLIT = "2024-01-01"         # 学習用の p1（締切前の1着率）を自分を見ずに出すための区切り
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


@contextmanager
def _tenji():
    """place の特徴を展示入りに一時的に切り替える."""
    old = (place.WIN, place.P2_FEATS, place.P3_FEATS)
    place.WIN = list(old[0]) + ["t_dev"]
    place.P2_FEATS = list(old[1]) + TJ2
    place.P3_FEATS = list(old[2]) + TJ3
    try:
        yield
    finally:
        place.WIN, place.P2_FEATS, place.P3_FEATS = old


def path(hd: str) -> Path:
    return ROOT / ".cache" / f"placeb_{hd}.pkl"


def train(hd: str) -> Path:
    x, hc, ht, mt = direct.frame()
    del hc, ht, mt; gc.collect()
    x = place.add_place_rates(x)
    for c in set(direct.DFEATS) | set(place.OWN) | set(place.CTX):
        x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    x = x.reset_index(drop=True)
    a = (x["date"] < SPLIT).values
    x["p1"] = np.nan
    for tr, te in ((~a, a), (a, ~a)):     # 締切前の1着率：もう一方の期間で学習したモデルで出す（自分を見ない）
        m = lgb.LGBMClassifier(**WP).fit(direct._num(x.loc[tr]), x.loc[tr, "y"], categorical_feature=["jcd"] + direct.WDIR)
        p = pd.Series(m.predict_proba(direct._num(x.loc[te]))[:, 1], index=x.index[te]); del m; gc.collect()
        k = x.loc[te, ["date", "jcd", "rno"]]
        x.loc[te, "p1"] = p / p.groupby([k["date"], k["jcd"], k["rno"]]).transform("sum")
    keep = list(dict.fromkeys(place.RACE + ["finish", "p1", "t_dev", "t_rank"] + place.OWN + place.CTX))
    xs = x.loc[x["date"] >= FROM, keep].copy(); del x; gc.collect()
    xs["finish"] = pd.to_numeric(xs["finish"], errors="coerce")
    with _tenji():
        m2, m3 = place.fit(xs)
    out = path(hd); out.parent.mkdir(exist_ok=True)
    out.write_bytes(pickle.dumps(dict(m2=m2, m3=m3)))
    return out


def load(hd: str) -> dict | None:
    f = path(hd)
    if not f.exists():
        return None
    try:
        return pickle.loads(f.read_bytes())
    except Exception as e:  # noqa: BLE001
        print("placeb load failed", e, flush=True)
        return None


def tri(models: dict, x: pd.DataFrame, p: dict[int, float]) -> dict[tuple, float] | None:
    """x: direct.prepare の出力（そのレース6艇、展示入り）。p: 締切前の1着率。3連単120通りの確率（合計1）."""
    t = place.add_place_rates(x.copy())
    t["p1"] = [p.get(int(w), 0.0) for w in t["waku"]]
    t["finish"] = np.nan
    for c in set(place.OWN) | set(place.CTX) | {"t_dev", "t_rank", "p1"}:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype("float32")
    with _tenji():
        r = place._trifecta(t, models["m2"], models["m3"])
    s = r["prob"].sum() or 1
    return {(int(a), int(b), int(c)): float(v) / s for a, b, c, v in zip(r["a"], r["b"], r["c"], r["prob"])}


if __name__ == "__main__" and len(sys.argv) >= 3 and sys.argv[1] == "train":
    print("saved", train(sys.argv[2]), flush=True)
