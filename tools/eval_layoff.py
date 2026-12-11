"""長期休養明けの選手は、何走で元の成績に戻るか（2026-12-11 うちはたさん依頼。本番は変えない）.
休養＝前の出走から180日以上あいたこと。復帰後の走数ごとに、休養前の直近200走と比べる。
あわせて、今の勝ちモデル（朝の予想）が休養明けの選手を見誤っていないか（予想と実際の1着率）も見る。
python tools/eval_layoff.py → reports/layoff.md"""
import sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame
R = ["date", "jcd", "rno"]
e = load("entries")[R + ["toban", "course", "st", "st_flag", "finish"]].copy()
e["date"] = pd.to_datetime(e["date"]); e["jcd"] = e["jcd"].astype(int); e["toban"] = e["toban"].astype("int64")
e = e[e["course"].between(1, 6)].sort_values(["toban", "date", "rno"]).reset_index(drop=True)
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e["win"] = (e["finish"] == 1).astype(float); e["top2"] = (e["finish"] <= 2).astype(float)
e["outer"] = e["course"] >= 4
gap = e.groupby("toban")["date"].diff().dt.days
e["ret"] = (gap >= 180).astype(int)
e["spell"] = e.groupby("toban")["ret"].cumsum()                    # 休養ごとの区切り
e["k"] = e.groupby(["toban", "spell"]).cumcount() + 1               # 復帰後の何走目か
rows = []
for (t, sp), g in e[e["spell"] > 0].groupby(["toban", "spell"]):
    before = e[(e["toban"] == t) & (e["spell"] == sp - 1)].tail(200)
    if len(before) < 50:
        continue
    days = int(gap.loc[g.index[0]])
    b = dict(st=before["stv"].mean(), win=before["win"].mean(), top2=before["top2"].mean(),
             owin=before.loc[before["outer"], "win"].mean())
    for lo, hi, lab in ((1, 20, "1〜20走"), (21, 50, "21〜50走"), (51, 100, "51〜100走"), (101, 200, "101〜200走")):
        a = g[(g["k"] >= lo) & (g["k"] <= hi)]
        if len(a) < 10:
            continue
        rows.append(dict(toban=t, days=days, 帯=lab, n=len(a), dST=a["stv"].mean() - b["st"], dwin=a["win"].mean() - b["win"],
                         dtop2=a["top2"].mean() - b["top2"],
                         douter=(a.loc[a["outer"], "win"].mean() - b["owin"]) if a["outer"].sum() >= 5 else np.nan))
d = pd.DataFrame(rows)
order = ["1〜20走", "21〜50走", "51〜100走", "101〜200走"]
t1 = d.groupby("帯").agg(休養明け=("toban", "size"), STの差=("dST", "mean"), 一着率の差=("dwin", "mean"),
                        二連対率の差=("dtop2", "mean"), 外枠1着率の差=("douter", "mean")).reindex(order)
# ばらつき：1〜20走での1着率の差の分布（選手による差）
q = d[d["帯"] == "1〜20走"]["dwin"].describe(percentiles=[.1, .25, .5, .75, .9])
d["休養"] = pd.cut(d["days"], [179, 365, 730, 5000], labels=["半年〜1年", "1〜2年", "2年以上"])
t2 = d[d["帯"] == "1〜20走"].groupby("休養", observed=True).agg(人=("toban", "size"), STの差=("dST", "mean"), 一着率の差=("dwin", "mean"))
# 今のモデルは休養明けを見誤っていないか
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int); x["date"] = pd.to_datetime(x["date"]); x["toban"] = x["toban"].astype("int64")
for c in FEATS:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(x.loc[~te, FEATS], x.loc[~te, "y"], categorical_feature=["jcd"])
z = x.loc[te, R + ["toban", "y"]].assign(p=m.predict_proba(x.loc[te, FEATS])[:, 1])
z["p"] /= z.groupby(R)["p"].transform("sum")
z = z.merge(e[R + ["toban", "k", "spell"]], on=R + ["toban"], how="left")
z["復帰後"] = np.where(z["spell"] > 0, pd.cut(z["k"], [0, 20, 50, 100, 200, 1e9], labels=order + ["それ以降"]).astype(str), "休養なし")
z.loc[z["spell"] == 0, "復帰後"] = "休養なし"
t3 = z.groupby("復帰後").agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
t3["実際÷予想"] = t3["実際"] / t3["予想"]
out = ["# 長期休養明けの選手（2026-12-11、本番には未使用）", "",
       "休養＝前の出走から180日以上。差＝復帰後の成績 − 休養前の直近200走（休養前50走以上の人だけ）。2022〜2026年のデータ。", "",
       "## 復帰後の走数ごとの平均（ST差はプラス＝遅い）", "", t1.round(3).to_markdown(), "",
       "## 選手による差（復帰1〜20走の1着率の差のばらつき）", "", q.round(3).to_frame("1着率の差").to_markdown(), "",
       "## 休養の長さ別（復帰1〜20走）", "", t2.round(3).to_markdown(), "",
       "## 今の朝の予想は休養明けを見誤っていないか（確認 2025-07〜）", "", t3.round(3).to_markdown(), ""]
open("reports/layoff.md", "w").write("\n".join(out)); print("\n".join(out))
