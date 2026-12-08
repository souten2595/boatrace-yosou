"""2・3着モデルの検証：Harville と比べて、実際の 3連単・3連複の結果をどれだけ当てられるか.

学習 〜2025-06、検証 2025-07〜。p1（1着確率）は勝ちモデル v0 の時系列外予測。
"""
import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS
from boatdata import place
from boatdata.analyze import load

t0 = time.time()
x = pd.read_parquet("/tmp/frame_p1.parquet" if __import__("os").path.exists("/tmp/frame_p1.parquet") else "/tmp/frame.parquet")
x["jcd"] = x["jcd"].astype(int)
x = place.add_place_rates(x)
for c in set(FEATS) | set(place.OWN):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def win_fit_pred(tr, te):
    m = lgb.LGBMClassifier(**WP).fit(tr[FEATS], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[FEATS])[:, 1]
    return p / te.assign(p=p).groupby(place.RACE)["p"].transform("sum").values


SPLIT = "2025-07-01"
import os
if os.path.exists("/tmp/frame_p1.parquet"):
    x = pd.read_parquet("/tmp/frame_p1.parquet")
else:
    x["p1"] = np.nan
    yr = x["date"].dt.year
    for y in sorted(yr[x["date"] < SPLIT].unique()):
        msk = (yr == y) & (x["date"] < SPLIT)
        x.loc[msk, "p1"] = win_fit_pred(x[(~msk) & (x["date"] < SPLIT)], x[msk])
    m_ = x["date"] >= SPLIT
    x.loc[m_, "p1"] = win_fit_pred(x[~m_], x[m_])
    x.to_parquet("/tmp/frame_p1.parquet")
keep = list(dict.fromkeys(place.RACE + ["finish", "p1"] + place.OWN + place.CTX))
x = x[keep].copy()
for c in x.columns:
    if x[c].dtype == "float64":
        x[c] = x[c].astype("float32")
import gc; gc.collect()
te_m = x["date"] >= SPLIT
tr, te = x[~te_m], x[te_m]
m2, m3 = place.fit(tr)
print("place fit", round(time.time() - t0), flush=True)
tri_new = place.trifecta(te, m2, m3)
del tr; import gc; gc.collect()
tri_har = place.harville_all(te, tri_new)
print("pred", round(time.time() - t0), flush=True)

pay = load("payouts")
pay = pay[pay["bet"].isin([6, 7])].copy()
pay["date"] = pd.to_datetime(pay["date"]).astype("datetime64[s]")
pay[["jcd", "rno"]] = pay[["jcd", "rno"]].astype(int)
pay = pay[pay["date"] >= SPLIT]
res3 = pay[pay["bet"] == 6].drop_duplicates(place.RACE)
res3[["a", "b", "c"]] = res3["combo"].astype(str).str.split("-", expand=True).astype(int)


def report(name, t):
    t = t.copy()
    t["date"] = t["date"].astype("datetime64[s]")
    s = t.groupby(place.RACE)["prob"].transform("sum")
    t["prob"] = t["prob"] / s
    hit = t.merge(res3[place.RACE + ["a", "b", "c", "payout", "pop"]], on=place.RACE + ["a", "b", "c"])
    n = len(hit)
    ll = -np.log(hit["prob"].clip(1e-6)).mean()
    # 3連複（順不同）
    t["key"] = [tuple(sorted(z)) for z in zip(t.a, t.b, t.c)]
    tf = t.groupby(place.RACE + ["key"])["prob"].sum().reset_index()
    hit["key"] = [tuple(sorted(z)) for z in zip(hit.a, hit.b, hit.c)]
    hf = tf.merge(hit[place.RACE + ["key"]], on=place.RACE + ["key"])
    llf = -np.log(hf["prob"].clip(1e-6)).mean()
    # 当たりやすい順に足して 33% の組を作ったとき、本当に何%当たるか
    t = t.sort_values(place.RACE + ["prob"], ascending=[True] * 3 + [False])
    t["cum"] = t.groupby(place.RACE)["prob"].cumsum() - t["prob"]
    sel = t[t["cum"] < 0.33]
    pts = sel.groupby(place.RACE).size().mean()
    hr = sel.merge(res3[place.RACE + ["a", "b", "c"]], on=place.RACE + ["a", "b", "c"])
    hr_rate = len(hr) / n
    # 確率の帯ごとの的中率（人気薄を高く見すぎていないか）
    t2 = t.merge(res3[place.RACE + ["a", "b", "c"]].assign(y=1), on=place.RACE + ["a", "b", "c"], how="left")
    t2["y"] = t2["y"].fillna(0)
    t2 = t2[t2.set_index(place.RACE).index.isin(hit.set_index(place.RACE).index)]
    t2["bin"] = pd.cut(t2["prob"], [0, .002, .005, .01, .02, .05, .1, .2, 1])
    cal = t2.groupby("bin", observed=True).agg(n=("y", "size"), pred=("prob", "mean"), actual=("y", "mean"))
    cal["ratio"] = cal["actual"] / cal["pred"]
    print(f"\n=== {name}  races={n}")
    print(f"3連単 logloss {ll:.4f} ／ 3連複 logloss {llf:.4f}")
    print(f"33%の組：平均{pts:.1f}点、実際の的中率 {hr_rate*100:.1f}%")
    print(cal.round(4))
    return ll, llf, hr_rate


r1 = report("Harville（今）", tri_har)
r2 = report("2・3着モデル（新）", tri_new)
imp = pd.Series(m2.booster_.feature_importance("gain"), index=place.P2_FEATS).sort_values(ascending=False)
print("\n2着モデルの重要な特徴\n", (imp / imp.sum()).head(12).round(3))
print("time", round(time.time() - t0))
