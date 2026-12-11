"""【③】日和の見方だけで予想した場合と、クロの締切前の予想を同じレースで比べる（2026-12-11 うちはたさん依頼。本番は変えない）。元：日和の見方を足す検証（2026-12-11 うちはたさん依頼。本番は変えない）.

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

# ---- 日和の見方だけの予想：選手のそのコースの1着率（前日まで・20走分は場のそのコースの1着率に寄せる）
#      × まくりアラートなら1.3倍、1コースは2コースの艇の逃し率で上下。レース内で足して1にする
pc = e.copy(); pc["course"] = pd.to_numeric(pc["course"], errors="coerce").astype("float64"); pc["win"] = (pc["finish"] == 1).astype(float)
pd_ = pc.groupby(["toban", "course", "date"])["win"].agg(["sum", "count"]).reset_index().sort_values(["toban", "course", "date"])
pd_["S"] = pd_.groupby(["toban", "course"])["sum"].cumsum(); pd_["N"] = pd_.groupby(["toban", "course"])["count"].cumsum()
vr = pc[pc["date"] < "2025-07-01"].groupby(["jcd", "course"])["win"].mean().rename("vrate").reset_index()
x["course"] = pd.to_numeric(x["act"], errors="coerce").astype("float64"); x["toban"] = x["toban"].astype("int64"); pd_["toban"] = pd_["toban"].astype("int64")
x = pd.merge_asof(x.sort_values("date"), pd_[["toban", "course", "date", "S", "N"]].sort_values("date"), on="date",
                  by=["toban", "course"], allow_exact_matches=False)
x = x.merge(vr, on=["jcd", "course"], how="left").sort_values(R + ["act"]).reset_index(drop=True)
x[["S", "N"]] = x[["S", "N"]].fillna(0)
x["bscore"] = (x["S"] + 20 * x["vrate"]) / (x["N"] + 20)
x.loc[x["alert"] == 1, "bscore"] *= 1.3
x.loc[x["act"] == 1, "bscore"] *= (x["c2_nigashi"] / base).fillna(1)
x["bp"] = x["bscore"] / x.groupby(R)["bscore"].transform("sum")
log("biyori score")
fs = direct.DFEATS
X = x[fs].apply(pd.to_numeric, errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
m = lgb.LGBMClassifier(**WP).fit(X.loc[~te], x.loc[~te, "y"], categorical_feature=["jcd"] + direct.WDIR)
z = x.loc[te, R + ["y", "act", "bp", "alert"]].assign(p=m.predict_proba(X.loc[te])[:, 1])
z["p"] /= z.groupby(R)["p"].transform("sum")
z = z.dropna(subset=["bp"])
ok = z.groupby(R)["y"].transform("sum") == 1
z = z[ok]
ll = lambda c: -np.log(z.loc[z.y == 1, c].clip(1e-6)).mean()  # noqa: E731
def top(c):
    i = z.loc[z.groupby(R)[c].idxmax()]
    return i
tk, tb = top("p"), top("bp")
rk = tk.set_index(R); rb = tb.set_index(R)
same = (rk["act"] == rb["act"])
n = len(rk)
out = ["# ③ 日和の見方だけの予想 と クロの締切前の予想 の比べ（2026-12-11、本番には未使用）", "",
       "確認 2025-07〜（各 %d レース）。日和の見方＝選手のそのコースの1着率（前日まで、20走分は場の平均に寄せる）"
       "×まくりアラートで1.3倍、1コースは2コースの艇の逃し率で上下。進入は本番のコース（クロも日和も同じ条件）。日和の本当の数字ではなく、日和の項目をクロが公式データで作ったもの。" % n, "",
       "| 予想 | 1着 logloss | 本命の1着率 |", "|:--|--:|--:|",
       f"| クロ（締切前） | {ll('p'):.4f} | {rk['y'].mean():.1%} |",
       f"| 日和の見方だけ | {ll('bp'):.4f} | {rb['y'].mean():.1%} |", ""]
d = ~same
out += [f"本命が同じ：{same.mean():.1%}（そのときの1着率 {rk.loc[same,'y'].mean():.1%}）", "",
        f"本命が違う {d.sum()} レース：クロの本命が1着 {rk.loc[d,'y'].mean():.1%}／日和の本命が1着 {rb.loc[d,'y'].mean():.1%}", ""]
t = pd.DataFrame({"クロ本命": rk.loc[d, "act"], "日和本命": rb.loc[d, "act"], "クロ当": rk.loc[d, "y"], "日和当": rb.loc[d, "y"]})
t2 = t.groupby(["クロ本命", "日和本命"]).agg(レース=("クロ当", "size"), クロ=("クロ当", "mean"), 日和=("日和当", "mean"))
out += ["## 本命が違うレース（コースの組み合わせ別、多い順）", "", t2.sort_values("レース", ascending=False).head(12).round(3).to_markdown(), ""]
# 確率の正しさ：日和の見方の1着率の帯ごと
z["帯"] = pd.cut(z["bp"], [0, .05, .1, .2, .3, .45, .6, 1])
t3 = z.groupby("帯", observed=True).agg(艇=("y", "size"), 日和の見方=("bp", "mean"), クロ=("p", "mean"), 実際=("y", "mean"))
out += ["## 日和の見方の1着率の帯ごと（実際とのずれ）", "", t3.round(3).to_markdown(), ""]
open("reports/biyori_vs.md", "w").write("\n".join(out)); print("\n".join(out))
