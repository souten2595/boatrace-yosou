"""強風のとき、展示タイムで1着率を動かしすぎていないか（2026-12-11 うちはたさん依頼。本番は変えない）.
直前モデル（締切前の予想、風速・展示タイムの順位と差を使う）を 2024-01〜2025-06 で学習し、2025-07〜 で
風速の帯 × 展示タイムの順位ごとに、予想の1着率と実際の1着率を比べる。  python tools/eval_wind_tenji.py → reports/wind_tenji.md"""
import sys, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct, features as F
from boatdata.analyze import load
R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
x, hc, ht, mt = F.training_frame(); x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
x = x[x.date >= "2024-01-01"].reset_index(drop=True); gc.collect()
e = load("entries")[R + ["waku", "course", "tenji"]].rename(columns={"course": "act", "tenji": "tenji_e"})
r = load("races")[R + ["wind", "wave"]]
for d in (e, r):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]"); d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
e["waku"] = e["waku"].astype(int)
x = x.merge(e, on=R + ["waku"], how="left").merge(r, on=R, how="left")
if "tenji" not in x:
    x["tenji"] = x["tenji_e"]
x = direct.add(x, hc)
X = x[direct.DFEATS].apply(pd.to_numeric, errors="coerce").astype("float32")
te = (x.date >= "2025-07-01").values
m = lgb.LGBMClassifier(**WP).fit(X[~te], x.loc[~te, "y"], categorical_feature=["jcd"])
z = x.loc[te, R + ["y", "act", "wind", "t_rank"]].assign(p=m.predict_proba(X[te])[:, 1])
z["p"] /= z.groupby(R)["p"].transform("sum")
z["風"] = pd.cut(z["wind"], [-1, 2, 4, 7, 30], labels=["0〜2m", "3〜4m", "5〜7m", "8m以上"])
z["展示"] = pd.cut(z["t_rank"], [0, 1.5, 3.5, 5.5, 6], labels=["1位", "2〜3位", "4〜5位", "6位(最下位)"])
t = z.groupby(["風", "展示"], observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
t["実際÷予想"] = t["実際"] / t["予想"]
# 1コースの艇だけ（展示の影響が一番大きい）
t1 = z[z.act == 1].groupby(["風", "展示"], observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
t1["実際÷予想"] = t1["実際"] / t1["予想"]
# 展示タイムの効き目そのもの（実際の1着率で、1位と最下位の差が風でどう変わるか）
w = z.groupby(["風", "展示"], observed=True)["y"].mean().unstack()
out = ["# 強風のときの展示タイムの扱い（2026-12-11、本番には未使用）", "",
       "締切前の予想（直前モデル）を 2024-01〜2025-06 で学習、2025-07〜 で確認。風速は成績表の値、展示タイムの順位はレース内。", "",
       "## 実際の1着率（展示タイムの順位 × 風速）", "", w.round(3).to_markdown(), "",
       "## 今の締切前の予想は、風と展示を正しく見ているか（全艇）", "", "実際÷予想が1より大きい＝今の予想が低く見ている。", "",
       t.round(3).to_markdown(), "", "## 1コースの艇だけ", "", t1.round(3).to_markdown(), ""]
open("reports/wind_tenji.md", "w").write("\n".join(out)); print("\n".join(out))
