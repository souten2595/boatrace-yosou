import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import training_frame, build, FEATS
t=time.time()
x, hc, ht, mt = training_frame()
print("frame", x.shape, round(time.time()-t), "s", flush=True)
x["jcd"]=x["jcd"].astype(int)
for c in FEATS:
    x[c]=pd.to_numeric(x[c], errors="coerce").astype(float)
tr = x[x["date"] < "2025-07-01"]; te = x[x["date"] >= "2025-07-01"]
m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
m.fit(tr[FEATS], tr["y"], categorical_feature=["jcd"])
te = te.copy(); te["p"] = m.predict_proba(te[FEATS])[:,1]
te["p"] = te["p"] / te.groupby(["date","jcd","rno"])["p"].transform("sum")
from sklearn.metrics import log_loss, roc_auc_score
print("AUC", round(roc_auc_score(te["y"], te["p"]),4), "logloss", round(log_loss(te["y"], te["p"].clip(1e-6,1-1e-6)),4))
# レース単位：外枠(4-6)が勝つ確率
rr = te.groupby(["date","jcd","rno"]).apply(lambda g: pd.Series({"p_out": g.loc[g.waku>=4,"p"].sum(), "y_out": int(((g.waku>=4)&(g.y==1)).any())}))
rr["bin"] = pd.cut(rr["p_out"], [0,.1,.15,.2,.25,.3,.4,.5,1])
print(rr.groupby("bin", observed=True).agg(n=("y_out","size"), pred=("p_out","mean"), actual=("y_out","mean")).round(3))
print("base outer win rate", round(rr.y_out.mean(),3))
imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
print((imp/imp.sum()).head(15).round(3))
m.booster_.save_model("/tmp/model_win.txt")
# 全期間で再学習して今日に適用
m2 = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
m2.fit(x[FEATS], x["y"], categorical_feature=["jcd"])
today = pd.read_parquet("data/program/20261209.parquet")
tx = build(today, None, hc, ht, mt)
tx["jcd"]=tx["jcd"].astype(int)
for c in FEATS: tx[c]=pd.to_numeric(tx[c], errors="coerce").astype(float)
tx["p"] = m2.predict_proba(tx[FEATS])[:,1]
tx["p"] = tx["p"]/tx.groupby(["jcd","rno"])["p"].transform("sum")
tx.to_parquet("/tmp/today_pred.parquet")
print("today rows", len(tx), "time", round(time.time()-t))
