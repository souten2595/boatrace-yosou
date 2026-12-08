"""③④ 直前に分かる情報（風・波・実際の進入・展示タイム）とクロ案 b/e の効き目を、勝ちモデルで比べる.

過去データの風・波は成績表の値（レース時）で、締切前の直前情報の代わりとして使う。
進入は本番のコース（展示の進入とほぼ同じ）を代わりに使う。
"""
import sys, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata.features import FEATS
from boatdata.analyze import load

t0 = time.time()
RACE = ["date", "jcd", "rno"]
x = pd.read_parquet("/tmp/frame_motor.parquet")
x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
e = load("entries")[RACE + ["waku", "course"]].rename(columns={"course": "act"})
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e[["jcd", "rno", "waku"]] = e[["jcd", "rno", "waku"]].astype(int)
x = x.merge(e, on=RACE + ["waku"], how="left")
r = load("races")[RACE + ["wind", "wind_dir", "wave"]]
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[s]")
r[["jcd", "rno"]] = r[["jcd", "rno"]].astype(int)
x = x.merge(r, on=RACE, how="left")

# 風：方角は場ごとに意味が違うので sin/cos にして場（カテゴリ）と組み合わせて木に学ばせる
ang = (x["wind_dir"].astype(float) - 1) * np.pi / 8
calm = x["wind_dir"].astype(float) <= 0
x["w_sin"] = np.where(calm, 0, np.sin(ang) * x["wind"].astype(float))
x["w_cos"] = np.where(calm, 0, np.cos(ang) * x["wind"].astype(float))
x["wind"] = x["wind"].astype(float); x["wave"] = x["wave"].astype(float)
WIND = ["wind", "wave", "w_sin", "w_cos"]

# a. 進入：実際のコースと、そのコースでの選手の成績
hc = pd.read_parquet("/tmp/hc.parquet")
hc["date"] = pd.to_datetime(hc["date"]).astype("datetime64[s]")
hc[["toban", "course"]] = hc[["toban", "course"]].astype("int64")
x["act"] = x["act"].where(x["act"].between(1, 6), x["waku"]).astype("int64")
x["toban"] = x["toban"].astype("int64")
y = pd.merge_asof(x.sort_values("date"), hc.rename(columns={"course": "act", "n": "k_n", "w": "k_w", "t2": "k_t2",
                  "st_s": "k_sts", "st_n": "k_stn"})[["toban", "act", "date", "k_n", "k_w", "k_t2", "k_sts", "k_stn"]].sort_values("date"),
                  on="date", by=["toban", "act"], allow_exact_matches=False)
x = y
base = {1: .55, 2: .14, 3: .12, 4: .10, 5: .06, 6: .02}
x["k_win"] = (x["k_w"].fillna(0) + x["act"].map(base) * 15) / (x["k_n"].fillna(0) + 15)
x["k_st"] = (x["k_sts"] / x["k_stn"]).fillna(x["a_st"])
x["moved"] = (x["act"] - x["waku"]).astype(float)
g = x.groupby(RACE)
x["k_win_rank"] = g["k_win"].rank(ascending=False)
x = x.sort_values(RACE + ["act"])
x["k_st_vs_inner"] = x.groupby(RACE)["k_st"].shift(1) - x["k_st"]
x["n_moved"] = x.groupby(RACE)["moved"].transform(lambda s: (s != 0).sum())
COURSE = ["act", "moved", "k_win", "k_st", "k_win_rank", "k_st_vs_inner", "n_moved"]

# 展示タイム：レース内の差・順位・選手のいつもの差を引いた値
t = x["tenji"].where(x["tenji"].between(6.0, 7.5))
x["t_dev"] = t - t.groupby([x["date"], x["jcd"], x["rno"]]).transform("mean")
x["t_rank"] = t.groupby([x["date"], x["jcd"], x["rno"]]).rank()
TENJI = ["t_dev", "t_rank"]

for c in set(FEATS + WIND + COURSE + TENJI):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
SPLIT = "2025-07-01"
tr, te = x[x["date"] < SPLIT], x[x["date"] >= SPLIT].copy()
P = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
B = ["st_vs_in", "st_vs_inner"]
E = ["kind", "hour"]
print("ready", round(time.time() - t0), flush=True)


def run(name, fs, sub=None):
    m = lgb.LGBMClassifier(**P).fit(tr[fs], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[fs])[:, 1]
    te["p"] = p / te.assign(p=p).groupby(RACE)["p"].transform("sum").values
    w = te[te["y"] == 1]
    out = {"全体": -np.log(w["p"].clip(1e-6)).mean()}
    w2 = w.merge(te.drop_duplicates(RACE)[RACE + ["wind"]].rename(columns={"wind": "wd"}), on=RACE)
    out["風5m以上"] = -np.log(w2.loc[w2.wd >= 5, "p"].clip(1e-6)).mean()
    mv = te.groupby(RACE)["n_moved"].first().reset_index()
    w3 = w.merge(mv.rename(columns={"n_moved": "nm"}), on=RACE)
    out["進入変化あり"] = -np.log(w3.loc[w3.nm > 0, "p"].clip(1e-6)).mean()
    print(name, {k: round(v, 4) for k, v in out.items()}, flush=True)
    te[f"p_{name}"] = te["p"]
    return m


run("基本", FEATS)
run("b壁なし", [f for f in FEATS if f not in B])
run("e時間帯・グレードなし", [f for f in FEATS if f not in E])
run("＋風", FEATS + WIND)
run("＋a進入", FEATS + COURSE)
run("＋展示タイム", FEATS + TENJI)
m = run("＋全部", FEATS + WIND + COURSE + TENJI)
imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATS + WIND + COURSE + TENJI)
print((imp / imp.sum()).sort_values(ascending=False).head(15).round(3))
te[RACE + ["waku", "y", "p_基本", "p_＋全部"]].to_parquet("/tmp/direct_pred.parquet")
# 風の向き×強さで、イン逃げがどう変わるか（場ごと：追い・向かいは方角の意味が場で違う）
print("time", round(time.time() - t0))
