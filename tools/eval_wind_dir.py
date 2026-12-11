"""コースに対する風向き（8方向＋無風の9種類）を締切前の予想（直前モデル）に足す検証（2026-12-11 うちはたさん了承。本番は変えない）.
成績表の風向き（方角）を、場の向き（直前情報の course_dir）で直前情報の is-wind 番号と同じ向きに直す：
  向き ＝ (成績の方角 ＋ 場の向き − 9) mod 16（tools/wind_map.py で確認、69%一致） → 2つずつまとめて8方向、無風は別
学習 2024-01〜2025-06、確認 2025-07〜。  python tools/eval_wind_dir.py → reports/wind_dir.md"""
import sys, gc
sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct, features as F
from boatdata.analyze import load
import wind_map as W
R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
CD = W.load_before().groupby("jcd")["course_dir"].agg(lambda s: s.mode().iat[0]).astype(int).to_dict()
x, hc, ht, mt = F.training_frame(); x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
x = x[x.date >= "2024-01-01"].reset_index(drop=True); gc.collect()
e = load("entries")[R + ["waku", "course"]].rename(columns={"course": "act"})
r = load("races")[R + ["wind", "wave", "wind_dir"]]
for d in (e, r):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]"); d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
e["waku"] = e["waku"].astype(int)
r["wind_dir"] = pd.to_numeric(r["wind_dir"], errors="coerce").astype(float)
r["wind"] = pd.to_numeric(r["wind"], errors="coerce").astype(float)
rel = (r["wind_dir"] + r["jcd"].map(CD) - 9) % 16
r["wdir9"] = np.where((r["wind_dir"].fillna(0) <= 0) | (r["wind"].fillna(0) <= 0), 8, np.round(rel / 2) % 8)
r.loc[r["wind_dir"].isna(), "wdir9"] = np.nan
r.loc[r["jcd"].map(CD).isna(), "wdir9"] = np.nan
x = x.merge(e, on=R + ["waku"], how="left").merge(r.drop(columns=["wind_dir"]), on=R, how="left")
x = direct.add(x, hc)
x["wdir_strong"] = x["wdir9"] + 10 * (x["wind"] >= 5)        # 風向き×強風（18種類）
cols = list(dict.fromkeys(direct.DFEATS + ["wdir9", "wdir_strong"]))
X = x[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
te = (x.date >= "2025-07-01").values
out = ["# コースに対する風向きを締切前の予想に足す検証（2026-12-11、本番には未使用）", "",
       "学習 2024-01〜2025-06、確認 2025-07〜。風向きは8方向＋無風（平和島は場の向きが未記録のため空欄）。", "",
       "| 予想 | 1着 logloss |", "|:--|--:|"]
zs = {}
for nm, fs, cat in (("今の締切前の予想", direct.DFEATS, ["jcd"]),
                    ("＋風向き（9種類）", direct.DFEATS + ["wdir9"], ["jcd", "wdir9"]),
                    ("＋風向き×強風", direct.DFEATS + ["wdir9", "wdir_strong"], ["jcd", "wdir9", "wdir_strong"])):
    m = lgb.LGBMClassifier(**WP).fit(X.loc[~te, fs], x.loc[~te, "y"], categorical_feature=cat)
    z = x.loc[te, R + ["y", "act", "wind", "wdir9"]].assign(p=m.predict_proba(X.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum"); zs[nm] = z
    ll = -np.log(z.loc[z.y == 1, "p"]).mean(); out.append(f"| {nm} | {ll:.4f} |"); print(nm, round(ll, 4), flush=True)
out.append("")
for nm, z in zs.items():
    z1 = z[z.act == 1].copy(); z1["風"] = pd.cut(z1["wind"], [-1, 2, 4, 7, 30], labels=["0〜2m", "3〜4m", "5〜7m", "8m以上"])
    t = z1.groupby("風", observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
    t["実際÷予想"] = t["実際"] / t["予想"]
    out += [f"## 1コースの艇（{nm}）", "", t.round(3).to_markdown(), ""]
z = zs["＋風向き（9種類）"]; z1 = z[(z.act == 1) & (z.wind >= 5)]
t = z1.groupby("wdir9").agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## 風5m以上・1コースの艇：風向き（0〜7＝直前情報の番号を2つずつまとめた向き、8＝無風）ごと", "", t.round(3).to_markdown(), ""]
open("reports/wind_dir.md", "w").write("\n".join(out)); print("\n".join(out))
