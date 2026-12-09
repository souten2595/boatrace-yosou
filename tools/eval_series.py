"""節間成績（今節のその日より前の着順）を勝ちモデルに足すと良くなるかの確認.
学習 〜2025-06、検証 2025-07〜。1着 logloss で比べる。  python tools/eval_series.py
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import log_loss
from boatdata.features import FEATS, training_frame
from boatdata.analyze import load
t0 = time.time(); R = ["date", "jcd", "rno"]; SPLIT = "2025-07-01"
log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

def parse(s):
    s = s if isinstance(s, str) else ""
    f = [int(c) for c in s if c in "123456"]
    bad = sum(c in "FLS" for c in s)
    n = len(f) + bad
    if n == 0:
        return (0, np.nan, np.nan, np.nan, np.nan, 0)
    ff = f + [6] * bad
    last = f[-2:] if f else [6]
    return (n, np.mean(ff), sum(v == 1 for v in f) / n, sum(v <= 2 for v in f) / n, np.mean(last), bad)

S = ["s_n", "s_avg", "s_win", "s_top2", "s_last", "s_bad", "s_avg_rank", "s_avg_diff"]
x, *_ = training_frame(); log("frame", x.shape)
x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
e = load("entries")[R + ["waku", "series_res"]]
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]"); e[["jcd", "rno", "waku"]] = e[["jcd", "rno", "waku"]].astype(int)
x = x.drop(columns=[c for c in x.columns if c.startswith("series_res")]).merge(e, on=R + ["waku"], how="left")
x[S[:6]] = pd.DataFrame([parse(s) for s in x["series_res"]], index=x.index)
g = x.groupby(R)["s_avg"]
x["s_avg_rank"] = g.rank(); x["s_avg_diff"] = x["s_avg"] - g.transform("mean")
for c in set(FEATS + S):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = x["date"] >= SPLIT
def run(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    p = m.predict_proba(x.loc[te, fs])[:, 1]
    p = p / pd.Series(p, index=x.index[te]).groupby([x.loc[te, c] for c in R]).transform("sum").values
    y = x.loc[te, "y"].values
    return -np.mean(np.log(np.clip(p[y == 1], 1e-9, 1))), p
a, pa = run(FEATS); log("base", round(a, 4))
b, pb = run(FEATS + S); log("+series", round(b, 4))
z = x.loc[te, R + ["waku", "y", "s_n", "s_avg"]].assign(pa=pa, pb=pb)
z.to_parquet("/tmp/w/series_pred.parquet")
# 節間が多い（3日目以降）レースだけ
k = z.groupby(R)["s_n"].transform("min") >= 4
for nm, m_ in (("全体", slice(None)), ("全員4走以上", k)):
    zz = z[m_]; w = zz[zz.y == 1]
    log(nm, len(w), "base", round(-np.log(w.pa).mean(), 4), "+series", round(-np.log(w.pb).mean(), 4))
# 1号艇で節間不調（平均4.5着以上）のときの予想と実際
q = z[(z.waku == 1) & (z.s_n >= 4)]
q["band"] = pd.cut(q["s_avg"], [0, 2.5, 3.5, 4.5, 7])
print(q.groupby("band", observed=True).agg(n=("y", "size"), base=("pa", "mean"), series=("pb", "mean"), 実際=("y", "mean")).round(3).to_string())
