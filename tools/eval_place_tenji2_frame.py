"""展示×2・3着を本番と同じ形で確かめる：その1（データづくり）. 2026-12-12 うちはたさん「検証開始して」④.
朝の1着率 p0（勝ちモデル、学習に使わない期間で出す）と締切前の1着率 pdir（直前モデル）、2・3着モデルの特徴、展示の差を
/tmp/pt2.parquet に保存する。その2は tools/eval_place_tenji2.py。
学習 〜2025-06、検証 2025-07〜。2・3着モデルの学習はメモリの都合で 2023-01〜。"""
import sys, time, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import direct, place
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]; SPLIT = "2025-07-01"
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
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
x = place.add_place_rates(x)
for c in set(direct.DFEATS) | set(place.OWN) | set(place.CTX):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
x = x.reset_index(drop=True)
te = (x["date"] >= SPLIT).values
print("frame", x.shape, round(time.time() - t0), flush=True)


def fp(trm, tem, fs, cat):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[trm, fs], x.loc[trm, "y"], categorical_feature=cat)
    p = m.predict_proba(x.loc[tem, fs])[:, 1]; del m; gc.collect()
    p = pd.Series(p, index=x.index[tem])
    return p / p.groupby([x.loc[tem, "date"], x.loc[tem, "jcd"], x.loc[tem, "rno"]]).transform("sum")


# 朝の1着率：学習期間は2つに分けて互いに予想（自分を見ない）、検証期間は学習期間全部で予想
a = (x["date"] < "2024-01-01").values; b = (~a) & (~te)
x["p0"] = np.nan; x["pdir"] = np.nan
x.loc[a, "p0"] = fp(b, a, FEATS, ["jcd"]); x.loc[b, "p0"] = fp(a, b, FEATS, ["jcd"]); x.loc[te, "p0"] = fp(~te, te, FEATS, ["jcd"])
print("p0", round(time.time() - t0), flush=True)
cat = ["jcd"] + direct.WDIR
x.loc[a, "pdir"] = fp(b, a, direct.DFEATS, cat); x.loc[b, "pdir"] = fp(a, b, direct.DFEATS, cat); x.loc[te, "pdir"] = fp(~te, te, direct.DFEATS, cat)
print("pdir", round(time.time() - t0), flush=True)
keep = list(dict.fromkeys(R + ["finish", "y", "p0", "pdir", "t_dev", "t_rank", "act"] + place.OWN + place.CTX))
x = x.loc[x["date"] >= "2023-01-01", keep]
x["finish"] = pd.to_numeric(x["finish"], errors="coerce").astype("float32")
x.to_parquet("/tmp/pt2.parquet"); print("saved", x.shape, round(time.time() - t0))
