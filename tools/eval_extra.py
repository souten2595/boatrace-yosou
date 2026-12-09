"""一般的な予想ファクターの効き目を1つずつ検証（学習 〜2025-06、検証 2025-07〜、1着 logloss）.
今の本番の特徴（features.FEATS）を基準に、地元を抜いた場合・各候補を足した場合を比べる."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS, training_frame
from boatdata.analyze import load
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
r = load("races"); r["date"] = pd.to_datetime(r["date"]).astype("datetime64[s]")
x = x.merge(r[R + ["day_no"]].assign(jcd=r.jcd.astype(int)), on=R, how="left")
# 1日2走目か（番組表で分かる）
x = x.sort_values(R)
x["run_today"] = x.groupby(["date", "toban"]).cumcount().astype(float)
# 前の出走からの日数・当地の出走数（前日まで）
d = x[["toban", "date", "jcd"]].drop_duplicates(["toban", "date"]).sort_values(["toban", "date"])
d["gap"] = d.groupby("toban")["date"].diff().dt.days
x = x.merge(d[["toban", "date", "gap"]], on=["toban", "date"], how="left")
x["gap"] = x["gap"].clip(upper=400).fillna(400).astype(float)
v = x[["toban", "jcd", "date"]].drop_duplicates(["toban", "jcd", "date"]).sort_values("date")
v["loc_days"] = v.groupby(["toban", "jcd"]).cumcount().astype(float)
x = x.merge(v, on=["toban", "jcd", "date"], how="left")
# 節の初日・最終日付近（日目）
x["day_no"] = pd.to_numeric(x["day_no"], errors="coerce").astype(float)
for c in FEATS:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print("地元の割合", round(x.jimoto.mean(), 3), "| 検証レース数", x.loc[te, R].drop_duplicates().shape[0], f"[{time.time()-t0:.0f}s]", flush=True)

# 地元の素の差（コース別1着率）
g = x[x.course.between(1, 6)].groupby(["course", "jimoto"])["y"].agg(["mean", "size"]).unstack()
print(g.round(3).to_string())

def run(nm, fs, seeds=(0, 1)):
    ls = []
    for s in seeds:
        m = lgb.LGBMClassifier(**WP, random_state=s).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
        p = m.predict_proba(x.loc[te, fs])[:, 1]
        z = x.loc[te, R + ["y"]].assign(p=p)
        z["p"] /= z.groupby(R)["p"].transform("sum")
        ls.append(-np.log(z[z.y == 1].p).mean())
    print(f"{nm:12s} logloss {np.mean(ls):.4f} (±{np.std(ls):.4f}) [{time.time()-t0:.0f}s]", flush=True)
    return m

base = run("本番(基準)", FEATS)
noj = run("地元なし", [c for c in FEATS if c != "jimoto"])
for c in ("day_no", "run_today", "gap", "loc_days"):
    run("+" + c, FEATS + [c])
m = run("+全部", FEATS + ["day_no", "run_today", "gap", "loc_days"])
imp = pd.Series(base.booster_.feature_importance("gain"), index=FEATS)
print("地元の重要度の順位", int((imp > imp["jimoto"]).sum()) + 1, "/", len(FEATS))
