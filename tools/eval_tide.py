"""潮位（気象庁の推算潮位）の効き目の検証。潮の干満がある15場が対象.
特徴：締切時刻の潮位（場ごとの標準化）、1時間の変化（上げ潮＋／下げ潮−）、その日の干満差（大潮ほど大）."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
T = pd.read_parquet("data/tide/hourly.parquet")
T["date"] = pd.to_datetime(T["date"]).astype("datetime64[s]")
T["ts"] = T["date"] + pd.to_timedelta(T["hour"].astype(int), "h")
T = T.sort_values(["jcd", "ts"])
rng = T.groupby(["jcd", "date"])["tide"].agg(lambda s: s.max() - s.min()).rename("t_range").reset_index()
mu = T.groupby("jcd")["tide"].agg(["mean", "std"])

def tide_at(df):
    """締切の2分後（だいたいの発走）の潮位を毎時値から直線補間."""
    out = []
    for j, d in df.groupby("jcd"):
        if j not in mu.index:
            out.append(d.assign(t_lvl=np.nan, t_rate=np.nan)); continue
        tt = T[T.jcd == j]
        s = tt["ts"].values.astype("datetime64[s]").astype("int64") / 3600.0
        q = d["start"].values.astype("datetime64[s]").astype("int64") / 3600.0
        lv = np.interp(q, s, tt["tide"].values)
        lv2 = np.interp(q + 0.5, s, tt["tide"].values); lv1 = np.interp(q - 0.5, s, tt["tide"].values)
        out.append(d.assign(t_lvl=(lv - mu.loc[j, "mean"]) / mu.loc[j, "std"], t_rate=lv2 - lv1))
    return pd.concat(out)

x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
rc = x[R + ["deadline"]].drop_duplicates(R).copy()
hm = rc["deadline"].astype(str).str.extract(r"(\d+):(\d+)").astype(float)
rc["start"] = rc["date"] + pd.to_timedelta(hm[0] * 60 + hm[1] + 2, "m")
rc = rc[hm[0].notna().values]
rc = tide_at(rc).merge(rng, on=["jcd", "date"], how="left")
rc["t_range"] = rc["t_range"] / rc["jcd"].map(T.groupby(["jcd", "date"])["tide"].agg(lambda s: s.max() - s.min()).groupby("jcd").mean())
x = x.merge(rc[R + ["t_lvl", "t_rate", "t_range"]], on=R, how="left")
TF = ["t_lvl", "t_rate", "t_range"]
for c in FEATS + TF:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
tidal = x["jcd"].isin(mu.index).values
te = (x["date"] >= "2025-07-01").values
print("潮位あり", round(x.t_lvl.notna()[tidal].mean(), 3), f"[{time.time()-t0:.0f}s]", flush=True)

# 素の傾向：1コース1着率（潮位の高さ3等分×場）
one = x[tidal & (x.course == 1)].copy()
one["lvl3"] = one.groupby("jcd")["t_lvl"].transform(lambda s: pd.qcut(s, 3, labels=["干", "中", "満"]))
one["dir"] = np.where(one.t_rate > 0, "上げ", "下げ")
one["rg3"] = one.groupby("jcd")["t_range"].transform(lambda s: pd.qcut(s, 3, labels=["小潮", "中潮", "大潮"]))
print("1コース1着率（潮位）"); print(one.pivot_table(index="jcd", columns="lvl3", values="y", aggfunc="mean", observed=True).round(3).to_string())
print(one.groupby("lvl3", observed=True)["y"].agg(["mean", "size"]).round(3).to_string())
print(one.groupby("dir")["y"].agg(["mean", "size"]).round(3).to_string())
print(one.groupby("rg3", observed=True)["y"].agg(["mean", "size"]).round(3).to_string())
# 場ごとの効き（満−干、検定）
from math import sqrt
for j, d in one.groupby("jcd"):
    a, b = d[d.lvl3 == "満"].y, d[d.lvl3 == "干"].y
    se = sqrt(a.var() / len(a) + b.var() / len(b))
    print(j, "満-干", round(a.mean() - b.mean(), 3), "z", round((a.mean() - b.mean()) / se, 1))

def run(nm, fs, mask=None, seeds=(0, 1)):
    ls, lt = [], []
    for s in seeds:
        m = lgb.LGBMClassifier(**WP, random_state=s).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
        p = m.predict_proba(x.loc[te, fs])[:, 1]
        z = x.loc[te, R + ["y"]].assign(p=p, tid=tidal[te])
        z["p"] /= z.groupby(R)["p"].transform("sum")
        w = z[z.y == 1]
        ls.append(-np.log(w.p).mean()); lt.append(-np.log(w[w.tid].p).mean())
    print(f"{nm:10s} 全場 {np.mean(ls):.4f} | 干満のある場 {np.mean(lt):.4f} (±{np.std(lt):.4f}) [{time.time()-t0:.0f}s]", flush=True)

run("本番", FEATS)
run("+潮位", FEATS + TF)
run("+潮位の高さ", FEATS + ["t_lvl"])
