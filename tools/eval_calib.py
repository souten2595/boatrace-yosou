"""予想の確率が高く出すぎていないかの確認（2026-12-09 オーナー依頼）.

学習 〜2025-06、検証 2025-07〜。朝の予想と同じ「勝ちモデル → 2・3着モデル」で3連単120通りの確率を出し、
1. 1着率：コース別に、予想の1着率と実際の1着率を比べる
2. 買い目1点ずつ：確率の帯ごと・1着艇のコース（1コース／それ以外）ごとに、予想と実際の的中率を比べる
3. 買い目の組：当たりやすい順に足して的中率15/20/25/30%の組（10点まで）を、全体で／艇ごとの1着で作り、
   予想の的中率と実際の的中率を比べる（今の買い条件の作り方と同じ）

  python tools/eval_calib.py     # 結果は reports/calib.md
"""
import gc
import os
import sys
import time

sys.path.insert(0, ".")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from boatdata import place  # noqa: E402
from boatdata.analyze import load  # noqa: E402
from boatdata.features import FEATS, training_frame  # noqa: E402

t0 = time.time()
SPLIT = "2025-07-01"
TRI = "/tmp/calib_tri.parquet"
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
log = lambda *a: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)  # noqa: E731


def win_fit_pred(tr, te):
    m = lgb.LGBMClassifier(**WP).fit(tr[FEATS], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[FEATS])[:, 1]
    return p / te.assign(p=p).groupby(place.RACE)["p"].transform("sum").values


if not os.path.exists(TRI):
    x, *_ = training_frame()
    log("frame", x.shape)
    x["jcd"] = x["jcd"].astype(int)
    x = place.add_place_rates(x)
    for c in set(FEATS) | set(place.OWN):
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    # 1着確率は時系列の外から（学習に使っていない年で予測）
    x["p1"] = np.nan
    yr = x["date"].dt.year
    for y in sorted(yr[x["date"] < SPLIT].unique()):
        msk = (yr == y) & (x["date"] < SPLIT)
        x.loc[msk, "p1"] = win_fit_pred(x[(~msk) & (x["date"] < SPLIT)], x[msk])
        log("p1", y)
    m_ = x["date"] >= SPLIT
    x.loc[m_, "p1"] = win_fit_pred(x[~m_], x[m_])
    log("p1 test")
    keep = list(dict.fromkeys(place.RACE + ["finish", "p1", "course", "waku"] + place.OWN + place.CTX))
    x = x[[c for c in keep if c in x.columns]].copy()
    for c in x.columns:
        if x[c].dtype == "float64":
            x[c] = x[c].astype("float32")
    te_m = x["date"] >= SPLIT
    tr, te = x[~te_m], x[te_m]
    m2, m3 = place.fit(tr)
    log("place fit")
    del tr; gc.collect()
    tri = place.trifecta(te, m2, m3)
    # 1着艇のコース（進入）を付ける
    if "course" not in te:
        te = te.assign(course=te["waku"])
    cmap = te[place.RACE + ["waku", "course", "p1"]].rename(columns={"waku": "a"})
    tri = tri.merge(cmap, on=place.RACE + ["a"], how="left")
    tri.to_parquet(TRI)
    log("tri saved", tri.shape)

t = pd.read_parquet(TRI)
t["date"] = pd.to_datetime(t["date"]).astype("datetime64[s]")
t["prob"] = t["prob"] / t.groupby(place.RACE)["prob"].transform("sum")
pay = load("payouts")
pay = pay[pay["bet"] == 6].copy()
pay["date"] = pd.to_datetime(pay["date"]).astype("datetime64[s]")
pay[["jcd", "rno"]] = pay[["jcd", "rno"]].astype(int)
res = pay.drop_duplicates(place.RACE)
res[["ra", "rb", "rc"]] = res["combo"].astype(str).str.split("-", expand=True).astype(int)
t = t.merge(res[place.RACE + ["ra", "rb", "rc"]], on=place.RACE)
t["y"] = ((t.a == t.ra) & (t.b == t.rb) & (t.c == t.rc)).astype(int)
nr = t.groupby(place.RACE).ngroups
out = [f"# 予想の確率の確認（{pd.Timestamp.now():%Y-%m-%d}）", "",
       f"学習 〜2025-06、検証 2025-07〜（{nr:,}レース）。朝の予想と同じ勝ちモデル＋2・3着モデル。直前情報の補正は含まない。", ""]

# 1. 1着率（艇単位）
w = t.groupby(place.RACE + ["a"]).agg(p=("prob", "sum"), y=("y", "sum"), course=("course", "first")).reset_index()
w["head"] = np.where(w["course"] == 1, "1コース", "2〜6コース")
w["bin"] = pd.cut(w["p"], [0, .05, .1, .15, .2, .3, .4, .5, .6, .7, 1])
cal1 = w.groupby(["head", "bin"], observed=True).agg(n=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
cal1["実際÷予想"] = cal1["実際"] / cal1["予想"]
out += ["## 1. 1着率（予想の帯ごと）", "", cal1.round(3).to_markdown(), ""]

# 2. 買い目1点ずつ
t["head"] = np.where(t["course"] == 1, "1コース1着", "2〜6コース1着")
t["bin"] = pd.cut(t["prob"], [0, .002, .005, .01, .02, .05, .1, .2, 1])
cal2 = t.groupby(["head", "bin"], observed=True).agg(n=("y", "size"), 予想=("prob", "mean"), 実際=("y", "mean"))
cal2["実際÷予想"] = cal2["実際"] / cal2["予想"]
out += ["## 2. 買い目1点ずつ（確率の帯ごと）", "", cal2.round(4).to_markdown(), ""]

# 3. 買い目の組（今の作り方）
t = t.sort_values(place.RACE + ["prob"], ascending=[True] * 3 + [False])
rows = []
for head in [None, 1, 2, 3, 4, 5, 6]:
    s = t if head is None else t[t["a"] == head]
    s = s.copy()
    s["rank"] = s.groupby(place.RACE).cumcount()
    s["cum"] = s.groupby(place.RACE)["prob"].cumsum() - s["prob"]
    for th in (0.15, 0.20, 0.25, 0.30):
        sel = s[(s["cum"] < th) & (s["rank"] < 10)]
        g = sel.groupby(place.RACE).agg(hit=("prob", "sum"), y=("y", "max"), n=("y", "size"))
        g = g[g["hit"] >= th * 0.95]          # 10点以内で目標に届いた組だけ
        if len(g) < 50:
            continue
        rows.append({"1着": "全体" if head is None else f"{head}号艇", "目標": f"{th:.0%}", "レース数": len(g),
                     "平均点数": round(g["n"].mean(), 1), "予想の的中率": round(g["hit"].mean(), 3),
                     "実際の的中率": round(g["y"].mean(), 3), "実際÷予想": round(g["y"].mean() / g["hit"].mean(), 2)})
    log("plans", head)
out += ["## 3. 買い目の組（当たりやすい順に足して目標に届く組、10点まで）", "", pd.DataFrame(rows).to_markdown(index=False), ""]
os.makedirs("reports", exist_ok=True)
open("reports/calib.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
log("done")
