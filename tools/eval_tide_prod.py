"""本番の特徴（潮位入り）の確認：潮位あり／なしの1着 logloss（検証 2025-07〜）."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS, TFEATS, training_frame
R = ["date", "jcd", "rno"]; t0 = time.time()
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
for c in FEATS:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
print(x.groupby("jcd")["t_lvl"].apply(lambda s: s.notna().mean()).round(2).to_dict())
te = (x["date"] >= "2025-07-01").values
tid = x["t_lvl"].notna().values
for nm, fs in (("潮位なし", [c for c in FEATS if c not in TFEATS]), ("潮位あり(本番)", FEATS)):
    ls, lt = [], []
    for sd in (0, 1, 2):
        m = lgb.LGBMClassifier(**WP, random_state=sd).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
        z = x.loc[te, R + ["y"]].assign(p=m.predict_proba(x.loc[te, fs])[:, 1], tid=tid[te])
        z["p"] /= z.groupby(R)["p"].transform("sum"); w = z[z.y == 1]
        ls.append(-np.log(w.p).mean()); lt.append(-np.log(w[w.tid].p).mean())
    print(nm, "全場", round(np.mean(ls), 4), "干満の場", round(np.mean(lt), 4), f"[{time.time()-t0:.0f}s]", flush=True)
