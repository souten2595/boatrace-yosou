"""1号艇の「遅れ癖」で本番の遅れ・1着を事前に読めるか（2026-12-10 夜 オーナー質問、本番は変えない）.
遅れ癖＝直近40走のうちSTが0.22以上だった割合（F除く、20走以上）。今の勝ちモデルが織り込めているかも見る。
学習 〜2025-06、検証 2025-07〜。 python tools/eval_late.py → reports/late.md"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
e = load("entries")[["date", "jcd", "rno", "toban", "st", "st_flag", "course"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e = e.sort_values(["toban", "date", "jcd", "rno"])
e["late"] = (e["stv"] >= 0.22).astype(float).where(e["stv"].notna())
e["late_rate"] = e.groupby("toban")["late"].transform(lambda s: s.shift(1).rolling(40, min_periods=20).mean())
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
x = x.merge(e[["date", "jcd", "rno", "toban", "late_rate"]].astype({"jcd": int, "toban": "int64"}),
            on=["date", "jcd", "rno", "toban"], how="left").sort_values(R + ["waku"]).reset_index(drop=True)
g = x.groupby(R)["late_rate"]
x["in_late"] = g.transform("first"); x["inner_late"] = g.shift(1)
L = ["late_rate", "in_late", "inner_late"]
for c in FEATS + L:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    z = x.loc[te, R + ["waku", "y", "late_rate", "c_st"]].assign(p=m.predict_proba(x.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


z0, a = fit(FEATS); z1, b = fit(FEATS + L)
w = z0[z0.waku == 1].copy()
w["遅れ癖"] = pd.qcut(w["late_rate"], 4, labels=["少", "やや少", "やや多", "多"])
w["普段のST"] = pd.qcut(w["c_st"], 3, labels=["速い", "中", "遅い"])
t1 = w.groupby("遅れ癖", observed=True).agg(レース=("y", "size"), 遅れ癖の平均=("late_rate", "mean"), 予想=("p", "mean"), 実際=("y", "mean"))
t2 = w.groupby(["普段のST", "遅れ癖"], observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out = ["# 1号艇の遅れ癖の検証（2026-12-10 夜、本番には未使用）", "",
       "遅れ癖＝直近40走でSTが0.22以上だった割合。学習 〜2025-06、検証 2025-07〜。", "",
       f"- 1着 logloss：今 {a:.4f} → 遅れ癖（本人・1号艇・内側の艇）を足す {b:.4f}（{(b/a-1)*100:+.2f}%）", "",
       "## 1号艇の遅れ癖ごとの1号艇の1着率（今のモデルの予想と実際）", "", t1.round(3).to_markdown(), "",
       "## 普段のST（1コース）×遅れ癖", "", t2.round(3).to_markdown(), ""]
open("reports/late.md", "w").write("\n".join(out)); print("\n".join(out))
