"""締切前の補正（直前モデル＋picks.tri_table の比率掛け）後の確率が正しいかの確認.

学習 〜2025-06、検証 2025-07〜。朝の確率は tools/eval_calib.py の /tmp/calib_tri.parquet を使う。
直前モデルは direct.train と同じ作り方で、学習期間だけで学習する。
  python tools/eval_direct_calib.py   # 結果は reports/calib_direct.md
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata import direct, place
from boatdata.analyze import load
from boatdata.features import training_frame

t0 = time.time(); SPLIT = "2025-07-01"; R = place.RACE
log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
DP = "/tmp/w/direct_p.parquet"
import os
if not os.path.exists(DP):
    x, hc, ht, mt = training_frame()
    x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
    e = load("entries")[R + ["waku", "course"]].rename(columns={"course": "act"})
    r = load("races")[R + ["wind", "wave"]]
    for d in (e, r):
        d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
        d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
    e["waku"] = e["waku"].astype(int)
    x = x.merge(e, on=R + ["waku"], how="left").merge(r, on=R, how="left")
    x = direct.add(x, hc)
    te = x["date"] >= SPLIT
    m = lgb.LGBMClassifier(**direct.PARAMS).fit(direct._num(x[~te]), x.loc[~te, "y"], categorical_feature=["jcd"])
    log("fit")
    z = x[te][R + ["waku", "y"]].copy()
    z["pd"] = m.predict_proba(direct._num(x[te]))[:, 1]
    z["pd"] /= z.groupby(R)["pd"].transform("sum")
    z.to_parquet(DP); log("saved")
z = pd.read_parquet(DP); z["date"] = pd.to_datetime(z["date"]).astype("datetime64[s]")
z[["jcd", "rno", "waku"]] = z[["jcd", "rno", "waku"]].astype(int)
t = pd.read_parquet("/tmp/calib_tri.parquet"); t["date"] = pd.to_datetime(t["date"]).astype("datetime64[s]")
t["prob"] /= t.groupby(R)["prob"].transform("sum")
w0 = t.groupby(R + ["a"])["prob"].sum().rename("p0").reset_index().rename(columns={"a": "waku"})
z = z.merge(w0, on=R + ["waku"])
z["r"] = z["pd"] / z["p0"]
pay = load("payouts"); pay = pay[pay["bet"] == 6].copy()
pay["date"] = pd.to_datetime(pay["date"]).astype("datetime64[s]"); pay[["jcd", "rno"]] = pay[["jcd", "rno"]].astype(int)
res = pay.drop_duplicates(R); res[["ra", "rb", "rc"]] = res["combo"].astype(str).str.split("-", expand=True).astype(int)
out = ["# 締切前の補正後の確率の確認", "", "学習 〜2025-06、検証 2025-07〜。直前モデル（進入・展示タイム・風速・波高）＋3連単への比率掛け（1着そのまま・2着√・3着4乗根）。", ""]
# 1. 直前モデルの1着率
z["bin"] = pd.cut(z["pd"], [0, .05, .1, .2, .3, .4, .5, .6, .7, 1])
c = z.groupby("bin", observed=True).agg(n=("y", "size"), 予想=("pd", "mean"), 実際=("y", "mean")); c["実際÷予想"] = c["実際"]/c["予想"]
out += ["## 1. 直前モデルの1着率", "", c.round(3).to_markdown(), ""]
# 2. 朝→直前で大きく上げた／下げた艇
z["rb"] = pd.cut(z["r"], [0, .5, .8, 1.25, 2, 3, 100])
c = z.groupby(["rb"], observed=True).agg(n=("y", "size"), 朝=("p0", "mean"), 直前=("pd", "mean"), 実際=("y", "mean"))
c["実際÷直前"] = c["実際"]/c["直前"]
out += ["## 2. 朝→直前の倍率ごと（艇単位）", "", c.round(3).to_markdown(), ""]
z["head1"] = np.where(z["waku"] == 1, "1号艇", "2〜6号艇")
c = z[z["r"] >= 2].groupby(["head1", pd.cut(z["pd"], [0, .2, .3, .5, 1])], observed=True).agg(n=("y", "size"), 朝=("p0", "mean"), 直前=("pd", "mean"), 実際=("y", "mean"))
c["実際÷直前"] = c["実際"]/c["直前"]
out += ["### 直前で2倍以上に上げた艇（直前の確率の帯）", "", c.round(3).to_markdown(), ""]
# 3. 3連単の比率掛け後
rr = z.set_index(R + ["waku"])["r"]
t = t.merge(res[R + ["ra", "rb", "rc"]], on=R)
t["y"] = ((t.a == t.ra) & (t.b == t.rb) & (t.c == t.rc)).astype(int)
for k, col in (("a", "ra_"), ("b", "rb_"), ("c", "rc_")):
    t = t.merge(rr.rename(col).reset_index().rename(columns={"waku": k}), on=R + [k], how="left")
t["q"] = t["prob"] * t["ra_"] * t["rb_"] ** .5 * t["rc_"] ** .25
t["q"] /= t.groupby(R)["q"].transform("sum")
t["head"] = np.where(t["a"] == 1, "1号艇1着", "2〜6号艇1着")
t["bin"] = pd.cut(t["q"], [0, .005, .01, .02, .05, .1, .2, 1])
c = t.groupby(["head", "bin"], observed=True).agg(n=("y", "size"), 予想=("q", "mean"), 実際=("y", "mean")); c["実際÷予想"] = c["実際"]/c["予想"]
out += ["## 3. 補正後の3連単1点ずつ", "", c.round(4).to_markdown(), ""]
# 4. 組（当たりやすい順、艇ごとの1着、10点まで）
t = t.sort_values(R + ["q"], ascending=[True]*3 + [False])
rows = []
for head in [None, 1, 2, 3, 4, 5, 6]:
    s = (t if head is None else t[t["a"] == head]).copy()
    s["rank"] = s.groupby(R).cumcount(); s["cum"] = s.groupby(R)["q"].cumsum() - s["q"]
    for th in (0.15, 0.25):
        sel = s[(s["cum"] < th) & (s["rank"] < 10)]
        g = sel.groupby(R).agg(hit=("q", "sum"), y=("y", "max"), n=("y", "size"))
        g = g[g["hit"] >= th * .95]
        if len(g) < 50: continue
        rows.append({"1着": "全体" if head is None else f"{head}号艇", "目標": f"{th:.0%}", "レース数": len(g),
                     "予想": round(g["hit"].mean(), 3), "実際": round(g["y"].mean(), 3), "実際÷予想": round(g["y"].mean()/g["hit"].mean(), 2)})
out += ["## 4. 補正後の買い目の組", "", pd.DataFrame(rows).to_markdown(index=False), ""]
open("reports/calib_direct.md", "w").write("\n".join(out)); log("done")
