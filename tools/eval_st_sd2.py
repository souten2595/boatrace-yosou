"""STのばらつきの追加検証（2026-12-10 夜 オーナー依頼「周りの選手への影響も」。本番は変えない）.

前回（eval_uncert_st.py）は本人・1号艇・すぐ内側の艇のばらつきだけ、1着だけを見た。今回は
- 全6艇のばらつき（1〜6号艇それぞれ）と、内側の艇すべての平均・最大を各艇に持たせる
- 1着だけでなく、2着・3着（その艇が2着か／3着か）でも効くかを見る
- 4号艇が不安定なとき、5・6号艇の1着率を今のモデルがきちんと上げているか（予想と実際）
学習 〜2025-06、検証 2025-07〜。  python tools/eval_st_sd2.py → reports/st_sd2.md
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame

t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)  # noqa: E731

e = load("entries")[["date", "jcd", "rno", "toban", "st", "st_flag"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e = e.sort_values(["toban", "date", "jcd", "rno"])
e["st_sd"] = e.groupby("toban")["stv"].transform(lambda s: s.shift(1).rolling(40, min_periods=10).std())

x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
x = x.merge(e[["date", "jcd", "rno", "toban", "st_sd"]].astype({"jcd": int, "toban": "int64"}),
            on=["date", "jcd", "rno", "toban"], how="left")
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
x["waku"] = x["waku"].astype(int)
wide = x.pivot_table(index=R, columns="waku", values="st_sd")
wide.columns = [f"sd_w{c}" for c in wide.columns]
x = x.join(wide, on=R)
SDW = list(wide.columns)
inner = np.full(len(x), np.nan); inmax = np.full(len(x), np.nan)
M = x[SDW].to_numpy(); W = x["waku"].to_numpy()
for w in range(2, 7):
    m = W == w
    inner[m] = np.nanmean(M[m, :w - 1], axis=1); inmax[m] = np.nanmax(M[m, :w - 1], axis=1)
x["sd_inner_mean"], x["sd_inner_max"] = inner, inmax
x["st_sd_rank"] = x.groupby(R)["st_sd"].rank()
SD = ["st_sd", "st_sd_rank", "sd_inner_mean", "sd_inner_max"] + SDW
for c in FEATS + SD:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
x["y2"] = (x["finish"] == 2).fillna(False).astype(int); x["y3"] = (x["finish"] == 3).fillna(False).astype(int)
te = (x["date"] >= "2025-07-01").values
log("frame", x.shape)


def fit(fs, y):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, y], categorical_feature=["jcd"])
    z = x.loc[te, R + ["waku", y] + SDW].assign(p=m.predict_proba(x.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z[y] == 1, "p"].clip(1e-6)).mean()


out = ["# STのばらつき 追加検証（全艇・1着と2・3着、2026-12-10 夜、本番には未使用）", "",
       "学習 〜2025-06、検証 2025-07〜。ばらつき＝直近40走のSTの標準偏差（10走以上、F除く）。", "",
       "## 足したときの効き目（logloss、小さいほど良い）", "", "| 着 | 今 | 全艇のばらつきを足す | 変化 |", "|:--|--:|--:|--:|"]
zs = {}
for y, nm in (("y", "1着"), ("y2", "2着"), ("y3", "3着")):
    z0, a = fit(FEATS, y); z1, b = fit(FEATS + SD, y); zs[y] = z0
    out.append(f"| {nm} | {a:.4f} | {b:.4f} | {(b/a-1)*100:+.2f}% |"); log(nm, a, b)
out.append("")
z = zs["y"]
z["帯4"] = pd.qcut(z["sd_w4"], 3, labels=["安定", "中", "不安定"])
t = z.groupby(["帯4", "waku"], observed=True).agg(予想=("p", "mean"), 実際=("y", "mean")).unstack("waku")
out += ["## 4号艇のばらつき（3等分）ごとの各艇の1着率（今のモデルの予想と実際）", "",
        "今のモデルが4号艇の不安定さを、ほかの材料（平均ST・勝率など）を通じてすでに織り込んでいるかを見る。", "",
        t.round(3).to_markdown(), ""]
open("reports/st_sd2.md", "w").write("\n".join(out))
log("done")
