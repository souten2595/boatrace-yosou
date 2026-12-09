"""選手ごとの「1コースが勝ったときの自分のコースでの2・3着の入り方」を2・3着モデルに足すと良くなるかの確認.
学習 〜2025-06、検証 2025-07〜。実際の1着が1コースのレースで、2着・3着の logloss を比べる。
選手の成績は前日までの累積（直近N走ではなく全期間。窓の比較は別途）、少ない件数は全国平均に寄せる（m=10）。
"""
import sys, time, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata import place
from boatdata.features import FEATS, training_frame
from boatdata.analyze import load
t0 = time.time(); R = place.RACE; SPLIT = "2025-07-01"
log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
M = 10
e = load("entries")[R + ["toban", "course", "finish"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["c"] = pd.to_numeric(e["course"], errors="coerce").astype(float); e["f"] = pd.to_numeric(e["finish"], errors="coerce").astype(float)
e = e[e.c.between(1, 6)]
w1 = e[(e.c == 1) & (e.f == 1)][R].assign(w1=1)
e = e.merge(w1, on=R, how="left"); e = e[(e.w1 == 1) & (e.c >= 2)]
e["toban"] = e["toban"].astype("int64"); e["c"] = e["c"].astype("int64")
e["s2"] = (e.f == 2).fillna(False).astype(int); e["s3"] = (e.f == 3).fillna(False).astype(int)
nat = e.groupby("c")[["s2", "s3"]].mean()
d = e.groupby(["toban", "c", "date"])[["s2", "s3"]].agg(["sum", "size"])
d.columns = ["n2", "n", "n3", "_"]; d = d.drop(columns="_").reset_index().sort_values("date")
d[["cn", "c2", "c3"]] = d.groupby(["toban", "c"])[["n", "n2", "n3"]].cumsum()
h = d[["toban", "c", "date", "cn", "c2", "c3"]]
log("hist")
x, *_ = training_frame(); log("frame")
x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
x = place.add_place_rates(x)
x["toban"] = x["toban"].astype("int64")
cc = pd.to_numeric(x["course"], errors="coerce") if "course" in x else x["waku"]
x["c"] = cc.where(cc.between(1, 6), x["waku"]).astype("int64")
x = pd.merge_asof(x.sort_values("date"), h.sort_values("date"), on="date", by=["toban", "c"], allow_exact_matches=False)
x["k1_n"] = x["cn"].fillna(0)
x["k1_2nd"] = (x["c2"].fillna(0) + x["c"].map(nat["s2"]).fillna(0) * M) / (x["k1_n"] + M)
x["k1_3rd"] = (x["c3"].fillna(0) + x["c"].map(nat["s3"]).fillna(0) * M) / (x["k1_n"] + M)
x.loc[x.c == 1, ["k1_2nd", "k1_3rd"]] = np.nan
NEW = ["k1_n", "k1_2nd", "k1_3rd"]
for c in set(FEATS) | set(place.OWN) | set(NEW):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
te = x["date"] >= SPLIT
m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(x.loc[~te, FEATS], x.loc[~te, "y"], categorical_feature=["jcd"])
x["p1"] = m.predict_proba(x[FEATS])[:, 1]; x["p1"] /= x.groupby(R)["p1"].transform("sum")
keep = list(dict.fromkeys(R + ["finish", "p1", "c"] + place.OWN + place.CTX + NEW))
x = x[keep]; gc.collect(); log("p1")
tr, ts = x[~te.values], x[te.values]
d2, d3 = place.train_frames(tr); t2, t3 = place.train_frames(ts)
P = place.PARAMS
res = {}
for nm, add in (("base", []), ("+本人の残し方", NEW)):
    f2, f3 = place.P2_FEATS + add, place.P3_FEATS + add
    m2 = lgb.LGBMClassifier(**P).fit(place._num(d2, f2), d2["y"], categorical_feature=["jcd"])
    m3 = lgb.LGBMClassifier(**P).fit(place._num(d3, f3), d3["y"], categorical_feature=["jcd"])
    for k, tt, mm, ff in (("2着", t2, m2, f2), ("3着", t3, m3, f3)):
        q = mm.predict_proba(place._num(tt, ff))[:, 1]
        tt = tt.assign(q=q); key = R + ["w1_waku"] + (["w2_waku"] if k == "3着" else [])
        tt["q"] /= tt.groupby(key)["q"].transform("sum")
        hit = tt[tt.y == 1]
        for sub, msk in (("全体", slice(None)), ("1コース1着", hit.w1_waku == 1)):
            res[(nm, k, sub)] = round(-np.log(hit.loc[msk, "q"].clip(1e-6)).mean(), 4)
    log(nm)
for k, v in res.items(): print(k, v)
