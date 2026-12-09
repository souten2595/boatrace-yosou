"""逃し率の検証：勝ちモデルに入れる前と後."""
import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS
from boatdata.analyze import load
from boatdata import nigashi

t0 = time.time()
RACE = ["date", "jcd", "rno"]
x = pd.read_parquet("/tmp/frame_motor.parquet")
x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
e = load("entries")[RACE + ["toban", "course", "finish"]]
e[["jcd", "rno"]] = e[["jcd", "rno"]].astype(int)
d, base = nigashi.table(e)
print("base", {k: round(v, 3) for k, v in base.items()})
x = nigashi.add(x, d, base)          # 朝の予想と同じく枠なり（course=waku）で付ける
F2 = FEATS + nigashi.NFEATS
for c in set(F2):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
SPLIT = "2025-07-01"
tr, te = x[x["date"] < SPLIT], x[x["date"] >= SPLIT].copy()
P = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
for name, fs in [("今", FEATS), ("＋逃し率", F2)]:
    m = lgb.LGBMClassifier(**P).fit(tr[fs], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[fs])[:, 1]
    te["p"] = p / te.assign(p=p).groupby(RACE)["p"].transform("sum").values
    w = te[te["y"] == 1]
    ll = -np.log(w["p"].clip(1e-6)).mean()
    w1 = w[w["waku"] == 1]
    print(name, "1着 logloss", round(ll, 4), " 1号艇が勝ったレース", round(-np.log(w1["p"].clip(1e-6)).mean(), 4),
          " 1号艇以外", round(-np.log(w[w.waku != 1]["p"].clip(1e-6)).mean(), 4), flush=True)
    if name != "今":
        imp = pd.Series(m.booster_.feature_importance("gain"), index=fs)
        print((imp / imp.sum())[nigashi.NFEATS].round(4))
# 2コースの逃し率で分けたとき、1号艇の1着率はどう違うか（検証期間）
one = te[te["waku"] == 1].copy()
one["q"] = pd.qcut(one["nig2"].rank(method="first"), 5, labels=["低い", "やや低", "中", "やや高", "高い"])
print(one.groupby("q", observed=True).agg(nig2=("nig2", "mean"), win=("y", "mean"), n=("y", "size")).round(3))
print("time", round(time.time() - t0))
