"""1号艇が勝率の低い選手のとき、今の予想は1枠を過信していないか（2026-12-12 うちはたさん「3点台の選手に1枠だから過信しすぎ」）.
今の勝ちモデル（朝の予想と同じ特徴）で、1号艇の勝率×相手（2〜6号艇）の勝率の平均ごとに、1号艇の1着率の予想と実際を比べる。
学習 〜2025-06、検証 2025-07〜。予想は /tmp/z_base.parquet に保存して使い回す。 python tools/eval_in_weak.py → reports/in_weak.md"""
import sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.features import FEATS, training_frame
R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
if os.path.exists("/tmp/z_base.parquet"):
    z = pd.read_parquet("/tmp/z_base.parquet")
else:
    x, *_ = training_frame()
    for c in FEATS:
        x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    te = (pd.to_datetime(x["date"]) >= "2025-07-01").values
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, FEATS], x.loc[~te, "y"], categorical_feature=["jcd"])
    z = x.loc[te, R + ["waku", "toban", "y", "nat_win", "cls", "c_n", "c_win"]].assign(p=m.predict_proba(x.loc[te, FEATS])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    z.to_parquet("/tmp/z_base.parquet")
o = z[z.waku >= 2].groupby(R)["nat_win"].mean().rename("opp")
w = z[z.waku == 1].join(o, on=R)
w["1号艇の勝率"] = pd.cut(w["nat_win"], [0, 4, 5, 6, 7, 11], labels=["4未満", "4点台", "5点台", "6点台", "7以上"], right=False)
w["相手の勝率の平均"] = pd.cut(w["opp"], [0, 4.5, 5, 5.5, 11], labels=["4.5未満", "4.5〜5", "5〜5.5", "5.5以上"], right=False)
w["差"] = w["nat_win"] - w["opp"]
t1 = w.groupby("1号艇の勝率", observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
t2 = w.groupby(["1号艇の勝率", "相手の勝率の平均"], observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
w["勝率の差"] = pd.cut(w["差"], [-9, -1.5, -0.5, 0.5, 1.5, 9], labels=["相手より1.5以上低い", "0.5〜1.5低い", "ほぼ同じ", "0.5〜1.5高い", "1.5以上高い"])
t3 = w.groupby("勝率の差", observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out = ["# 勝率の低い1号艇を過信していないか（2026-12-12、本番は変えない）", "", "今の勝ちモデル（朝の予想）、検証 2025-07〜。", "",
       "## 1号艇の勝率ごと", "", t1.round(3).to_markdown(), "", "## 1号艇の勝率×相手の勝率の平均", "", t2.round(3).to_markdown(), "",
       "## 1号艇の勝率−相手の平均", "", t3.round(3).to_markdown(), ""]
open("reports/in_weak.md", "w").write("\n".join(out)); print("\n".join(out))
