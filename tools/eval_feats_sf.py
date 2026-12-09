"""節間成績・F持ち・地元を勝ちモデルに足した効き目（学習 〜2025-06、検証 2025-07〜、1着 logloss）."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS, SFEATS, FFEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
for c in FEATS:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print(x.loc[te, FFEATS].describe().round(3).to_string())
old = [c for c in FEATS if c not in SFEATS + FFEATS]
out = {}
for nm, fs in (("base", old), ("+節間", old + SFEATS), ("+F・地元", old + FFEATS), ("+全部", FEATS)):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    p = m.predict_proba(x.loc[te, fs])[:, 1]
    z = x.loc[te, R + ["waku", "y", "f_term"]].assign(p=p)
    z["p"] /= z.groupby(R)["p"].transform("sum")
    w = z[z.y == 1]
    f1 = z[(z.waku == 1) & (z.f_term >= 1)]
    print(nm, "logloss", round(-np.log(w.p).mean(), 4), "| F持ち1号艇", len(f1), "予想", round(f1.p.mean(), 3), "実際", round(f1.y.mean(), 3),
          f"[{time.time()-t0:.0f}s]", flush=True)
