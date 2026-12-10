"""2つの案の検証（2026-12-10 夜 オーナー依頼。本番は変えない）.

A. 不確かなレース：材料が少ないレース（コース出走20走未満の艇・B級・当地勝率なし）ほど、
   クロの1着率が実際より高く出すぎていないか。出すぎていれば、その分だけ期待値の基準を上げる根拠になる。
B. STのばらつき：選手の直近40走のSTの標準偏差（本人・1号艇・内側の艇）を勝ちモデルに足して、1着 logloss が良くなるか。

学習 〜2025-06、検証 2025-07〜。  python tools/eval_uncert_st.py  → reports/uncert_st.md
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
out = ["# 不確かなレースの確率の出すぎ・STのばらつきの検証（2026-12-10 夜、本番には未使用）", "",
       "学習 〜2025-06、検証 2025-07〜。1着の確率は今の勝ちモデル（朝の予想と同じ特徴量）。", ""]

# ---- STのばらつき（直近40走、10走以上。その日のレースより前の走だけ）
e = load("entries")[["date", "jcd", "rno", "toban", "st", "st_flag"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e = e.sort_values(["toban", "date", "jcd", "rno"])
e["st_sd"] = e.groupby("toban")["stv"].transform(lambda s: s.shift(1).rolling(40, min_periods=10).std())
log("st_sd")

x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
x = x.merge(e[["date", "jcd", "rno", "toban", "st_sd"]].astype({"jcd": int, "toban": "int64"}),
            on=["date", "jcd", "rno", "toban"], how="left")
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
g = x.groupby(R)["st_sd"]
x["st_sd_rank"] = g.rank()
x["in_st_sd"] = g.transform("first")                 # 1号艇のばらつき
x["inner_st_sd"] = g.shift(1)                        # 内側の艇のばらつき
SD = ["st_sd", "st_sd_rank", "in_st_sd", "inner_st_sd"]
for c in FEATS + SD:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
log("frame", x.shape)


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    p = m.predict_proba(x.loc[te, fs])[:, 1]
    z = x.loc[te].assign(p=p)
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z


z0 = fit(FEATS); log("base")
z1 = fit(FEATS + SD); log("+sd")
ll = lambda z: -np.log(z.loc[z.y == 1, "p"]).mean()  # noqa: E731
out += ["## B. STのばらつきを足した効き目", "",
        f"- 1着 logloss：今 {ll(z0):.4f} → ばらつきを足す {ll(z1):.4f}（{(ll(z1)/ll(z0)-1)*100:+.2f}%）", ""]
# 1号艇のばらつきの帯ごとの1号艇1着率（予想と実際）
w1 = z0[z0.waku == 1].copy()
w1["帯"] = pd.qcut(w1["st_sd"], 3, labels=["安定", "中", "不安定"])
t = w1.groupby("帯", observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["1号艇のSTのばらつき（3等分）ごとの1号艇の1着率（今のモデル）", "", t.round(3).to_markdown(), ""]

# ---- A. 不確かなレース
z = z0
z["few"] = (z["c_n"] < 20).astype(int)
z["bcls"] = (z["cls"] >= 3).astype(int)
z["noloc"] = (z["loc_win"].fillna(0) <= 0).astype(int)
r = z.groupby(R).agg(few=("few", "sum"), bcls=("bcls", "sum"), noloc=("noloc", "sum"))
z = z.join(r, on=R, rsuffix="_r")


def calib(z, key, lab):
    rows = []
    for k, d in z.groupby(key):
        top = d.loc[d.groupby(R)["p"].idxmax()]                          # 本命（クロの1着率が一番高い艇）
        oth = d[(d["p"] >= 0.15) & ~d.index.isin(top.index)]            # 本命以外で1着率15%以上（買いの1着になりやすい）
        hd = d[(d["p"] >= 0.15)]
        rows.append({lab: k, "レース": d.groupby(R).ngroups,
                     "本命 予想": top.p.mean(), "本命 実際": top.y.mean(), "本命 実際÷予想": top.y.mean() / top.p.mean(),
                     "本命以外15%以上 艇数": len(oth), "予想": oth.p.mean(), "実際": oth.y.mean(),
                     "実際÷予想": oth.y.mean() / oth.p.mean() if len(oth) else np.nan,
                     "1着艇がコース20走未満 実際÷予想": (hd[hd.few == 1].y.mean() / hd[hd.few == 1].p.mean()) if (hd.few == 1).sum() else np.nan})
    return pd.DataFrame(rows).round(3).to_markdown(index=False)


z["few_b"] = z["few_r"].clip(upper=3)
z["bcls_b"] = pd.cut(z["bcls_r"], [-1, 1, 3, 4, 6], labels=["0〜1", "2〜3", "4", "5〜6"])
z["noloc_b"] = z["noloc_r"].clip(upper=3)
z["score"] = z["few_r"].clip(upper=3) + (z["bcls_r"] >= 4).astype(int) + (z["noloc_r"] >= 2).astype(int)
out += ["## A. 材料が少ないレースで、クロの1着率は出すぎていないか", "",
        "実際÷予想が1より小さい＝クロが高く見すぎ（その分だけ期待値の基準を上げる根拠）。", "",
        "### コース出走20走未満の艇の数（3は3艇以上）", "", calib(z, "few_b", "艇数"), "",
        "### B級の艇の数", "", calib(z, "bcls_b", "B級"), "",
        "### 当地勝率なしの艇の数（3は3艇以上）", "", calib(z, "noloc_b", "艇数"), "",
        "### まとめの不確かさ（20走未満の艇数〔最大3〕＋B級4艇以上＋当地なし2艇以上）", "", calib(z, "score", "点"), ""]
open("reports/uncert_st.md", "w").write("\n".join(out))
log("done")
