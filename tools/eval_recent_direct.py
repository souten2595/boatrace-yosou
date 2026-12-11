"""直近成績を締切前の予想（直前モデル＝本番）に足すと良くなるか＋相手に極端に弱い選手がいるときの1号艇（2026-12-12 朝、うちはたさん「検証開始して」。本番は変えない）.
③ eval_recent_local の朝の予想で効いた直近成績（同じコースの直近10走・30走、全体の直近10走）を、本番で使う直前モデル（direct.DFEATS）に足す。
⑤ 宮島8R（相手に極端に弱い選手がいて1号艇を朝41%）から：2〜6号艇の一番弱い選手の勝率・勝率4.0未満の人数ごとに、1号艇の予想と実際を比べる。
学習 2022-01〜2025-06、検証 2025-07〜。 python tools/eval_recent_direct.py → reports/recent_direct.md"""
import sys, time, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct
from boatdata.analyze import load
from boatdata.features import training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

# --- 直近成績（前の走まで）
e = load("entries")[["date", "jcd", "rno", "toban", "course", "finish"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["jcd"] = e["jcd"].astype(int); e["toban"] = e["toban"].astype("int64")
e["course"] = pd.to_numeric(e["course"], errors="coerce")
e["fin"] = pd.to_numeric(e["finish"], errors="coerce").astype("float32")
e = e.dropna(subset=["course"]).sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
e["w"] = (e["fin"] == 1).astype("float32").where(e["fin"].notna())
e["t3"] = (e["fin"] <= 3).astype("float32").where(e["fin"].notna())
roll = lambda keys, col, n, mp: e.groupby(keys)[col].transform(lambda s: s.shift(1).rolling(n, min_periods=mp).mean()).astype("float32")  # noqa: E731
C = {"r10_win": roll(["toban", "course"], "w", 10, 5), "r10_fin": roll(["toban", "course"], "fin", 10, 5),
     "r10_t3": roll(["toban", "course"], "t3", 10, 5), "r30_win": roll(["toban", "course"], "w", 30, 10),
     "a10_fin": roll(["toban"], "fin", 10, 5)}
e = pd.concat([e[R + ["toban", "course"]], pd.DataFrame(C)], axis=1); del C; gc.collect()
PC = ["r10_win", "r10_fin", "r10_t3", "r30_win"]; PA = ["a10_fin"]
print("hist", round(time.time() - t0), flush=True)

# --- 直前モデルの学習データ（direct.train と同じ作り方）
x, hc, ht, mt = training_frame(); del ht, mt; gc.collect()
x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]"); x["toban"] = x["toban"].astype("int64")
en = load("entries")[R + ["waku", "course"]].rename(columns={"course": "act"})
r = load("races")[R + ["wind", "wave", "wind_dir"]]
for d in (en, r):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]"); d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
en["waku"] = en["waku"].astype(int)
r["wdir9"] = direct.wdir_hist(r["jcd"], r["wind_dir"], r["wind"])
f1 = load("entries")[R + ["course", "finish"]]
f1 = f1[f1["course"] == 1].assign(in_win=lambda d: (d["finish"] == 1).astype(float))[R + ["in_win"]]
f1["date"] = pd.to_datetime(f1["date"]).astype("datetime64[s]"); f1[["jcd", "rno"]] = f1[["jcd", "rno"]].astype(int)
r = r.merge(f1, on=R, how="left").sort_values(R)
g = r.groupby(["date", "jcd"])["in_win"]
r["day_n"] = g.cumcount(); r["day_in"] = (g.cumsum() - r["in_win"].fillna(0)) / r["day_n"].replace(0, np.nan)
r = r.drop(columns=["in_win", "wind_dir"])
x = x.merge(en, on=R + ["waku"], how="left").merge(r, on=R, how="left"); del en, r, f1; gc.collect()
x = direct.add(x, hc); del hc; gc.collect()
# 直近成績を付ける（コース別は展示の進入＝act で引く。本番でも締切前に分かる）
x = x.merge(e[R + ["toban"] + PA].drop_duplicates(R + ["toban"]), on=R + ["toban"], how="left")
ec = e[R + ["toban", "course"] + PC].rename(columns={"course": "act"}); ec["act"] = ec["act"].astype("int64")
x = x.merge(ec, on=R + ["toban", "act"], how="left"); del e, ec; gc.collect()
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
x[PC] = x.groupby(["toban", "act"])[PC].ffill()
x["in_r10_win"] = x.sort_values(R + ["act"]).groupby(R)["r10_win"].transform("first")
NEW = PC + PA + ["in_r10_win"]
# ⑤ 相手の弱さ
x["nw"] = pd.to_numeric(x["nat_win"], errors="coerce")
oth = x[x.waku >= 2].groupby(R)["nw"]
x = x.merge(oth.min().rename("opp_min").reset_index(), on=R, how="left").merge(
    oth.apply(lambda s: (s < 4.0).sum()).rename("opp_weak").reset_index(), on=R, how="left")
FS = list(direct.DFEATS)
for c in FS + NEW:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print("frame", x.shape, round(time.time() - t0), flush=True)


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"] + direct.WDIR)
    p = m.predict_proba(x.loc[te, fs])[:, 1]; del m; gc.collect()
    z = x.loc[te, R + ["waku", "y", "r10_win", "opp_min", "opp_weak", "nw"]].assign(p=p)
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


z0, a = fit(FS); print("base", a, flush=True)
z1, b = fit(FS + NEW); print("+recent", b, flush=True)
out = ["# 直近成績を締切前の予想に足す検証／相手に弱い選手がいるときの1号艇（2026-12-12、本番には未使用）", "",
       "学習 2022-01〜2025-06、検証 2025-07〜。直前モデル（本番と同じ特徴：展示・進入・風・風向き・当日のイン逃げ率）。", "",
       f"- 1着 logloss：今 {a:.4f} → 直近成績を足す {b:.4f}（{(b/a-1)*100:+.2f}%）", ""]
for nm, z in [("今", z0), ("直近成績を足す", z1)]:
    w = z[z.waku == 1].copy()
    w["1枠直近10走の1着"] = pd.cut(w["r10_win"] * 10, [-1, 1.5, 2.5, 4.5, 6.5, 11], labels=["0〜1回", "2回", "3〜4回", "5〜6回", "7回以上"])
    t = w.groupby("1枠直近10走の1着", observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
    out += [f"## {nm}：1号艇の1枠直近10走の1着数ごと（1号艇の1着率）", "", t.round(3).to_markdown(), ""]
w = z0[z0.waku == 1].copy()
w["相手で一番弱い選手の勝率"] = pd.cut(w["opp_min"], [0, 3.0, 3.5, 4.0, 4.5, 5.0, 10], labels=["3.0未満", "3.0〜3.5", "3.5〜4.0", "4.0〜4.5", "4.5〜5.0", "5.0以上"])
t = w.groupby("相手で一番弱い選手の勝率", observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## ⑤ 今のモデル：相手（2〜6号艇）で一番弱い選手の勝率ごとの1号艇", "", t.round(3).to_markdown(), ""]
w["勝率4.0未満の相手"] = w["opp_weak"].clip(upper=4).astype(int).astype(str).replace({"4": "4人以上"})
w["1号艇の勝率"] = pd.cut(w["nw"], [0, 4.5, 5.5, 6.5, 10], labels=["4.5未満", "4.5〜5.5", "5.5〜6.5", "6.5以上"])
t = w.groupby(["1号艇の勝率", "勝率4.0未満の相手"], observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
t["差"] = t["実際"] - t["予想"]
out += ["## ⑤ 今のモデル：1号艇の勝率×勝率4.0未満の相手の人数", "", t.round(3).to_markdown(), ""]
open("reports/recent_direct.md", "w").write("\n".join(out)); print("\n".join(out)); print("done", round(time.time() - t0))
