"""モーター評価の検証：勝ちモデルに入れる前と後で、検証期間の当てやすさを比べる."""
import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score
from boatdata.features import FEATS
from boatdata import motor

t0 = time.time()
x = pd.read_parquet("/tmp/frame.parquet")
x["jcd"] = x["jcd"].astype(int)
per = motor.periods(x[["jcd", "date", "motor_2r"]])
x = x.merge(per, on=["jcd", "date"])
h = motor.residuals(x)
d = motor.daily(h)
print("daily", len(d), round(time.time() - t0), flush=True)
x = motor.add(x.drop(columns=["mper"]), d, per)
print("added", round(time.time() - t0), flush=True)
x.to_parquet("/tmp/frame_motor.parquet")
for c in FEATS + motor.MFEATS:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
SPLIT = "2025-07-01"
# モーター期の最初の1か月は学習・検証とも件数が少ないので、全体で評価
tr, te = x[x["date"] < SPLIT], x[x["date"] >= SPLIT].copy()
P = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
RACE = ["date", "jcd", "rno"]
res = {}
for name, fs in [("今（公表の2連率のみ）", FEATS),
                 ("＋モーター本来の力", FEATS + motor.MFEATS),
                 ("＋本来の力・公表2連率なし", [f for f in FEATS if not f.startswith("motor_2r") and f != "in_motor_2r"] + motor.MFEATS)]:
    m = lgb.LGBMClassifier(**P).fit(tr[fs], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[fs])[:, 1]
    te["p"] = p / te.assign(p=p).groupby(RACE)["p"].transform("sum").values
    w = te[te["y"] == 1]
    ll = -np.log(w["p"].clip(1e-6)).mean()   # 1着艇に付けた確率の対数（レース単位）
    res[name] = (ll, roc_auc_score(te["y"], te["p"]))
    print(f"{name}: 1着 logloss {ll:.4f}  AUC {res[name][1]:.4f}", flush=True)
    if "＋モーター本来の力" == name:
        imp = pd.Series(m.booster_.feature_importance("gain"), index=fs)
        print((imp / imp.sum())[motor.MFEATS + ["motor_2r", "motor_2r_rank", "motor_2r_diff"]].round(4))
# 本来の力が上位のモーターは、公表2連率が同じでも勝っているか
te["mq"] = pd.qcut(te["m_res"].rank(method="first"), 5, labels=False)
print(te.groupby("mq").agg(m_res=("m_res", "mean"), motor_2r=("motor_2r", "mean"), win=("y", "mean")).round(3))
print("time", round(time.time() - t0))
