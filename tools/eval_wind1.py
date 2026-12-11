"""強風時の1コースのずれの原因（2026-12-11）。本番と同じく 2022年からの全データで締切前の予想を学習して確かめる.
python tools/eval_wind1.py → reports/wind1.md"""
import sys, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct, features as F
from boatdata.analyze import load
R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
x, hc, ht, mt = F.training_frame(); x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
keep = list(dict.fromkeys(R + ["waku", "toban", "y", "tenji"] + [c for c in F.FEATS if c in x]))
x = x[[c for c in keep if c in x]].copy(); gc.collect()
e = load("entries")[R + ["waku", "course"]].rename(columns={"course": "act"})
r = load("races")[R + ["wind", "wave", "wind_dir"]]
for d in (e, r):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]"); d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
e["waku"] = e["waku"].astype(int)
r["wdir9"] = direct.wdir_hist(r["jcd"], r["wind_dir"], r["wind"])
x = x.merge(e, on=R + ["waku"], how="left").merge(r.drop(columns=["wind_dir"]), on=R, how="left")
x = direct.add(x, hc); gc.collect()
X = x[direct.DFEATS].apply(pd.to_numeric, errors="coerce").astype("float32")
te = (x.date >= "2025-07-01").values
m = lgb.LGBMClassifier(**WP).fit(X[~te], x.loc[~te, "y"], categorical_feature=["jcd"] + direct.WDIR)
z = x.loc[te, R + ["y", "act", "wind"]].assign(p=m.predict_proba(X[te])[:, 1])
z["p"] /= z.groupby(R)["p"].transform("sum")
z1 = z[z.act == 1].copy(); z1["風"] = pd.cut(z1["wind"], [-1, 2, 4, 7, 30], labels=["0〜2m", "3〜4m", "5〜7m", "8m以上"])
t = z1.groupby("風", observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean")); t["実際÷予想"] = t["実際"] / t["予想"]
ll = -np.log(z.loc[z.y == 1, "p"]).mean()
out = ["# 強風時の1コースのずれ：本番と同じ学習期間（2022-01〜2025-06）で確認（2026-12-11）", "",
       f"締切前の予想（風向き入り）1着 logloss {ll:.4f}（確認 2025-07〜）", "", "## 1コースの艇", "", t.round(3).to_markdown(), ""]
open("reports/wind1.md", "w").write("\n".join(out)); print("\n".join(out))
