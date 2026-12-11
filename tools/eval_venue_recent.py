"""最近の場ごとの1号艇1着率を勝ちモデルに足すと良くなるか（2026-12-12 うちはたさん了承、本番は変えない）.
きっかけ：戸田は1号艇を約3ポイント高く見ていた（reports/late_jcd.md）。今のモデルは場を jcd（2022年からの平均）でしか見ていない。
特徴：その場の前日までの直近365日・90日の1号艇1着率、全場の同じ期間との差。
学習 〜2025-06、検証 2025-07〜。 python tools/eval_venue_recent.py → reports/venue_recent.md"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
NAME = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑", 9: "津", 10: "三国",
        11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山", 19: "下関",
        20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}

x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
w1 = x[x["waku"] == 1].groupby(["jcd", "date"])["y"].agg(["sum", "size"]).reset_index()
NEW = []
for days in (365, 90):
    rows = []
    for j, g in w1.groupby("jcd"):
        s = g.set_index("date")[["sum", "size"]].sort_index()
        r = s.rolling(f"{days}D", closed="left").sum()     # 前日まで
        rows.append(r.assign(jcd=j).reset_index())
    v = pd.concat(rows)
    v[f"v1_{days}"] = v["sum"] / v["size"].where(v["size"] >= 100)
    al = w1.groupby("date")[["sum", "size"]].sum().sort_index().rolling(f"{days}D", closed="left").sum()
    al = (al["sum"] / al["size"]).rename(f"a1_{days}").reset_index()
    v = v.merge(al, on="date", how="left")
    v[f"v1d_{days}"] = v[f"v1_{days}"] - v[f"a1_{days}"]
    x = x.merge(v[["jcd", "date", f"v1_{days}", f"v1d_{days}"]], on=["jcd", "date"], how="left")
    NEW += [f"v1_{days}", f"v1d_{days}"]
for c in FEATS + NEW:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print("frame", x.shape, round(time.time() - t0), flush=True)


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    z = x.loc[te, R + ["waku", "y"]].assign(p=m.predict_proba(x.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


z0, a = fit(FEATS); print("base", a, flush=True)
z1, b = fit(FEATS + NEW); print("+venue", b, flush=True)
# 場ごとのずれは時期が変わっても続くか（前半 2025-07〜12 と後半 2026-01〜）
w = z0[z0.waku == 1].copy(); w["半"] = np.where(w["date"] < "2026-01-01", "前半", "後半")
h = w.groupby(["jcd", "半"]).apply(lambda d: d["y"].mean() - d["p"].mean()).unstack("半")
h.index = h.index.map(NAME)
corr = h["前半"].corr(h["後半"])
fix = w[w["半"] == "後半"].merge(h["前半"].rename("adj").rename_axis("場").reset_index().assign(jcd=lambda d: d["場"].map({v: k for k, v in NAME.items()})), on="jcd")
fix["p2"] = fix["p"] + fix["adj"]
rms_b = float(np.sqrt(fix.groupby("jcd").apply(lambda d: (d.y.mean() - d.p.mean()) ** 2).mean()))
rms_a = float(np.sqrt(fix.groupby("jcd").apply(lambda d: (d.y.mean() - d.p2.mean()) ** 2).mean()))
t = []
for nm, z in (("今", z0), ("足した", z1)):
    w = z[z.waku == 1].assign(場=lambda d: d["jcd"].map(NAME))
    g = w.groupby("場").agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
    g["差"] = g["実際"] - g["予想"]
    t.append(g.add_prefix(nm + "_"))
t = pd.concat(t, axis=1).drop(columns=["足した_レース", "足した_実際"]).sort_values("今_差")
sd = lambda c: float(np.sqrt((t[c] ** 2).mean()))  # noqa: E731
out = ["# 最近の場ごとの1号艇1着率を足す検証（2026-12-12、本番には未使用）", "",
       "特徴：その場の前日までの直近365日・90日の1号艇1着率と、全場との差。検証 2025-07〜、朝の勝ちモデル。", "",
       f"- 1着 logloss：今 {a:.4f} → 足した {b:.4f}（{(b/a-1)*100:+.2f}%）",
       f"- 1号艇の場ごとのずれ（実際−予想）の大きさ（2乗平均）：今 {sd('今_差')*100:.2f} → 足した {sd('足した_差')*100:.2f} ポイント", "",
       f"- 場ごとのずれが続くか：前半（2025-07〜12）と後半（2026-01〜）の差の相関 {corr:.2f}。前半のずれで後半の1号艇を直すと、ずれの大きさ {rms_b*100:.2f} → {rms_a*100:.2f} ポイント", "",
       "## 前半・後半の場ごとの差（実際−予想）", "", h.sort_values("前半").round(3).to_markdown(), "",
       "## 場ごとの1号艇（差＝実際−予想、マイナス＝予想が甘い）", "", t.round(3).to_markdown(), ""]
open("reports/venue_recent.md", "w").write("\n".join(out)); print("\n".join(out)); print("done", round(time.time() - t0))
