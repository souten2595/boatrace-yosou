"""ボートレース日和の見方を、クロの締切前の予想に足したら効くかの検証（2026-12-11 うちはたさん依頼。本番は変えない）.

日和の見方（トップページ・条件検索の項目名から。中身は手元の公式データで作る）:
 A. まくりアラート：展示タイムが内側の艇（または全艇）より大きく速い艇（日和は0.07〜0.10秒）
 B. ガチガチ／穴レース：1号艇の逃げ率と、2コースの艇の「逃し率」（その選手が2コースのとき1コースが逃げた割合）
 C. 場状況：その日のその場の、それまでのレースのイン逃げ率（当日の水面の傾向）
チルト（日和のチルト跳アラート）は過去データに無いので、直前情報の記録がたまってから。
学習 2022-01〜2025-06、確認 2025-07〜（本番と同じ期間）。  python tools/eval_biyori.py → reports/biyori.md
"""
import sys, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct, features as F
from boatdata.analyze import load

R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
log = lambda *a: print(*a, flush=True)  # noqa: E731

# ---- B. 逃し率（その選手が2コースのとき、1コースが1着だった割合。前日まで、20走分は全国平均に寄せる）
e = load("entries")[R + ["toban", "course", "finish"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]"); e["jcd"] = e["jcd"].astype(int)
e["toban"] = e["toban"].astype("int64")
w1 = e[(e["course"] == 1)][R + ["finish"]].rename(columns={"finish": "f1"})
c2 = e[e["course"] == 2].merge(w1, on=R, how="left")
c2["nig"] = (c2["f1"] == 1).astype(float)
c2 = c2.sort_values(["toban", "date", "rno"])
g = c2.groupby("toban")["nig"]
c2["s"] = g.cumsum() - c2["nig"]; c2["n"] = g.cumcount()
base = c2["nig"].mean()
# 【2026-12-11 修正】日ごとの累計表を前日まで as-of で結び付ける（その日に2コースを走ったかどうかに左右されない、本番と同じ形）
day = c2.groupby(["toban", "date"])["nig"].agg(["sum", "count"]).reset_index().sort_values(["toban", "date"])
day["S"] = day.groupby("toban")["sum"].cumsum(); day["N"] = day.groupby("toban")["count"].cumsum()
day["nigashi"] = (day["S"] + base * 20) / (day["N"] + 20)
log("B", round(base, 3))

# ---- C. その日のその場の、それまでのレースのイン逃げ率
r = load("races")[R + ["wind", "wave", "wind_dir"]].copy()
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[s]"); r[["jcd", "rno"]] = r[["jcd", "rno"]].astype(int)
r = r.merge(w1.assign(in_win=lambda d: (d["f1"] == 1).astype(float))[R + ["in_win"]], on=R, how="left").sort_values(R)
gg = r.groupby(["date", "jcd"])["in_win"]
r["day_n"] = gg.cumcount()
r["day_in"] = (gg.cumsum() - r["in_win"].fillna(0)) / r["day_n"].replace(0, np.nan)
r["wdir9"] = direct.wdir_hist(r["jcd"], r["wind_dir"], r["wind"])
log("C")

x, hc, ht, mt = F.training_frame(); x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
keep = list(dict.fromkeys(R + ["waku", "toban", "y", "tenji"] + [c for c in F.FEATS if c in x]))
x = x[[c for c in keep if c in x]].copy(); gc.collect()
x["toban"] = x["toban"].astype("int64")
ea = load("entries")[R + ["waku", "course"]].rename(columns={"course": "act"})
ea["date"] = pd.to_datetime(ea["date"]).astype("datetime64[s]"); ea[["jcd", "rno"]] = ea[["jcd", "rno"]].astype(int)
ea["waku"] = ea["waku"].astype(int)
x = x.merge(ea, on=R + ["waku"], how="left").merge(r[R + ["wind", "wave", "wdir9", "day_n", "day_in"]], on=R, how="left")
x = direct.add(x, hc); gc.collect()

# A. まくりアラート：展示タイムが内側の艇より何秒速いか（進入コース順で、自分より内の艇の一番遅いタイムとの差・一番速いタイムとの差）
t = pd.to_numeric(x["tenji"], errors="coerce").where(lambda s: s.between(6.0, 7.5))
x["t"] = t
x = x.sort_values(R + ["act"]).reset_index(drop=True)
gi = x.groupby(R)["t"]
x["inner_min_t"] = gi.transform(lambda s: s.shift(1).cummin())             # 内側の艇の中で一番速い展示タイム
x["vs_inner"] = x["inner_min_t"] - x["t"]                                    # 正＝内側の誰よりも速い
x["vs_all"] = gi.transform(lambda s: s.drop(s.idxmin()).min() if s.notna().sum() > 1 else np.nan) - x["t"]
x["alert"] = ((x["vs_inner"] >= 0.07) & (x["act"] >= 2)).astype(float)
# B. レースの2コースの艇の逃し率を全艇に
x = pd.merge_asof(x.sort_values("date"), day[["toban", "date", "nigashi"]].sort_values("date"), on="date", by="toban",
                  allow_exact_matches=False).sort_values(R + ["act"]).reset_index(drop=True)
two = x[x["act"] == 2][R + ["nigashi"]].rename(columns={"nigashi": "c2_nigashi"})
x = x.drop(columns=["nigashi"]).merge(two, on=R, how="left")
log("frame", x.shape)
A = ["vs_inner", "vs_all", "alert"]; B = ["c2_nigashi"]; C = ["day_n", "day_in"]
cols = list(dict.fromkeys(direct.DFEATS + A + B + C))
X = x[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
out = ["# ボートレース日和の見方をクロの締切前の予想に足す検証（2026-12-11、本番には未使用）", "",
       "学習 2022-01〜2025-06、確認 2025-07〜。数字は手元の公式データで作った。", "",
       "| 予想 | 1着 logloss | 今との差 |", "|:--|--:|--:|"]
zs = {}
for nm, fs in (("今の締切前の予想", direct.DFEATS), ("＋A まくりアラート（展示が内側より速い）", direct.DFEATS + A),
               ("＋B 2コースの逃し率", direct.DFEATS + B), ("＋C 当日の場のイン逃げ率", direct.DFEATS + C),
               ("＋A・B・C ぜんぶ", direct.DFEATS + A + B + C)):
    m = lgb.LGBMClassifier(**WP).fit(X.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"] + direct.WDIR)
    z = x.loc[te, R + ["y", "act", "alert", "vs_inner", "c2_nigashi", "day_in", "day_n"]].assign(p=m.predict_proba(X.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum"); zs[nm] = z
    ll = -np.log(z.loc[z.y == 1, "p"]).mean(); log(nm, round(ll, 4))
    b0 = ll if nm.startswith("今") else b0
    out.append(f"| {nm} | {ll:.4f} | {(ll/b0-1)*100:+.2f}% |")
out.append("")
z = zs["今の締切前の予想"]
a = z[z["act"] >= 2].copy()
a["展示が内側より"] = pd.cut(a["vs_inner"], [-1, 0, 0.04, 0.07, 1], labels=["遅い", "0〜.04速い", ".04〜.07速い", ".07以上速い（アラート）"])
t1 = a.groupby(["act", "展示が内側より"], observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## A. まくりアラート（2コース以上）：今の予想はちゃんと見ているか", "", t1.round(3).to_markdown(), ""]
i = z[z["act"] == 1].copy()
i["逃し率"] = pd.qcut(i["c2_nigashi"], 3, labels=["低", "中", "高"])
t2 = i.groupby("逃し率", observed=True).agg(艇=("y", "size"), 逃し率の平均=("c2_nigashi", "mean"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## B. 2コースの艇の逃し率ごとの1コースの1着率", "", t2.round(3).to_markdown(), ""]
i2 = i[i["day_n"] >= 4].copy()
i2["当日のイン逃げ率"] = pd.cut(i2["day_in"], [-0.01, 0.34, 0.5, 0.67, 1.01], labels=["〜33%", "34〜50%", "51〜67%", "68%〜"])
t3 = i2.groupby("当日のイン逃げ率", observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## C. その日のその場で、それまで4レース以上あったときのイン逃げ率ごとの1コースの1着率", "", t3.round(3).to_markdown(), ""]
open("reports/biyori.md", "w").write("\n".join(out)); print("\n".join(out))
