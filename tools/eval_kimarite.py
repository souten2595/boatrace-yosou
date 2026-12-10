"""決まり手シナリオ型の2・3着モデルと、今の2・3着モデルを比べる（2026-12-10 オーナー依頼）.

学習 〜2025-06、検証 2025-07〜。1着確率 p1 は両方とも同じ勝ちモデル（時系列の外から）。
比べるもの：3連単 logloss、1着が当たったときの2・3着の当てやすさ、目標15〜30%の組の実際の的中率、
配当から計算した回収率（組を1点100円ずつ買ったとき）。場別・1着のコース別にも出す。

  python tools/eval_kimarite.py      # 結果は reports/kimarite.md
"""
import gc
import os
import sys
import time

sys.path.insert(0, ".")
import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from boatdata import kimarite as K  # noqa: E402
from boatdata import place  # noqa: E402
from boatdata.analyze import JCD, load  # noqa: E402
from boatdata.features import FEATS, training_frame  # noqa: E402

t0 = time.time()
SPLIT = "2025-07-01"
FR = "/tmp/k_frame.parquet"
TC, TN = "/tmp/k_tri_cur.parquet", "/tmp/k_tri_new.parquet"
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
log = lambda *a: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)  # noqa: E731
RACE = place.RACE


def win_fit_pred(tr, te):
    m = lgb.LGBMClassifier(**WP).fit(tr[FEATS], tr["y"], categorical_feature=["jcd"])
    p = m.predict_proba(te[FEATS])[:, 1]
    return p / te.assign(p=p).groupby(RACE)["p"].transform("sum").values


# ---------------------------------------------------------------- A. 特徴と p1
if not os.path.exists(FR):
    x, *_ = training_frame()
    log("frame", x.shape)
    x["jcd"] = x["jcd"].astype(int)
    x = place.add_place_rates(x)
    for c in set(FEATS) | set(place.OWN):
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    x["p1"] = np.nan
    yr = x["date"].dt.year
    for y in sorted(yr[x["date"] < SPLIT].unique()):
        msk = (yr == y) & (x["date"] < SPLIT)
        x.loc[msk, "p1"] = win_fit_pred(x[(~msk) & (x["date"] < SPLIT)], x[msk])
        log("p1", y)
    m_ = x["date"] >= SPLIT
    x.loc[m_, "p1"] = win_fit_pred(x[~m_], x[m_])
    keep = set(RACE + ["finish", "p1", "toban", "waku", "course"] + place.OWN + place.CTX + FEATS)
    x = x[[c for c in x.columns if c in keep]].copy()
    for c in x.columns:
        if x[c].dtype == "float64":
            x[c] = x[c].astype("float32")
    x.to_parquet(FR)
    log("frame saved")
x = pd.read_parquet(FR)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
x[["jcd", "rno", "waku", "toban"]] = x[["jcd", "rno", "waku", "toban"]].astype(int)
log("loaded", x.shape)

# ---------------------------------------------------------------- B. 直近N走・同じ枠の直近10走・決まり手
r, e = load("races"), load("entries")
r = r[r["weather"].notna()].copy()
for d in (r, e):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
    d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
e["toban"] = e["toban"].astype(int)
h = K.history(e, r)
sc = K.Scenario(h)
rs = K.recent_stats(h, K.N_RECENT)
wl = K.waku_last(h, K.N_WAKU)
del e; gc.collect()
log("history")
x = K.own_rows(x, rs)
x = x.merge(wl, on=["toban", "waku", "date"], how="left")
x = x.merge(r[RACE + ["kimarite", "wind_dir", "wind", "wave"]], on=RACE, how="left")
for c in ("wind_dir", "wind", "wave", "kimarite"):
    x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
x = K.neighbors(x).reset_index(drop=True)
x["fold"] = np.where(x["date"] < SPLIT, x["date"].dt.year, 0)
tabs = K.base_tables_oof(x, r, SPLIT)
x = x.merge(tabs[0], on=["fold", "jcd", "wind_dir", "waku"], how="left")
te_m = x["date"] >= SPLIT
for c in x.columns:
    if x[c].dtype == "float64":
        x[c] = x[c].astype("float32")
tr, te = x[~te_m].copy(), x[te_m].copy()
del x; gc.collect()
log("features", tr.shape, te.shape)

# ---------------------------------------------------------------- C. 今の2・3着モデル
if not os.path.exists(TC):  # 今のモデルは分け方を直した後の結果を使う
    m2, m3 = place.fit(tr)
    tri_cur = place.trifecta(te, m2, m3)
    tri_cur.to_parquet(TC)
    del m2, m3; gc.collect()
    log("current done")

# ---------------------------------------------------------------- D. 決まり手シナリオ型
if not os.path.exists(TN):
    mk = K.fit_pk(tr)
    log("pk fit")
    pk = K.pk_table(te, mk)
    pk.to_parquet("/tmp/k_pk.parquet")
    raw = []
    pr = mk.predict_proba(K.num(te, K.PK_FEATS))
    for k in K.KIMS:
        raw.append(te[RACE + ["waku"]].assign(kim=k, pk=pr[:, k - 1]))
    pd.concat(raw).to_parquet("/tmp/k_pk_raw.parquet")
    imp = pd.Series(mk.booster_.feature_importance("gain"), index=K.PK_FEATS).sort_values(ascending=False)
    (imp / imp.sum()).head(20).to_csv("/tmp/k_pk_imp.csv")
    m2k, m3k = K.fit_place(tr, sc, tabs)
    log("place fit")
    import pickle
    pickle.dump((mk, m2k, m3k), open("/tmp/k_models.pkl", "wb"))
    # 決まり手が分かっていたら（上限）：実際の1着・決まり手を固定したときの2・3着の当てやすさ
    w = te[(te["finish"] == 1) & te["kimarite"].notna()][RACE + ["waku", "kimarite"]]
    w = w.rename(columns={"waku": "w1_waku", "kimarite": "kim"}).astype({"kim": int})
    w = w[[k in K.ALLOWED[a] for a, k in zip(w["w1_waku"], w["kim"])]]
    d2 = K._pairs(te, w, sc, tabs)
    d2["q2"] = m2k.predict_proba(K.num(d2, K.P2K))[:, 1]
    d2["q2"] /= d2.groupby(RACE)["q2"].transform("sum")
    s2 = d2[d2["finish"] == 2][RACE + ["waku", "q2"]].rename(columns={"waku": "w2_waku"})
    d3 = K._pairs(te, w, sc, tabs, s2[RACE + ["w2_waku"]].merge(w, on=RACE))
    d3["q3"] = m3k.predict_proba(K.num(d3, K.P3K))[:, 1]
    d3["q3"] /= d3.groupby(RACE)["q3"].transform("sum")
    o = s2.merge(d3[d3["finish"] == 3][RACE + ["q3"]], on=RACE)
    o.to_parquet("/tmp/k_oracle.parquet")
    del d2, d3
    imp = pd.Series(m2k.booster_.feature_importance("gain"), index=K.P2K).sort_values(ascending=False)
    (imp / imp.sum()).head(20).to_csv("/tmp/k_p2_imp.csv")
    tri_new = K.trifecta(te, pk, m2k, m3k, sc, tabs, log=log)
    tri_new.to_parquet(TN)
    log("new done")

# 決まり手の当てやすさ（勝った艇が分かっているとき）
pk = pd.read_parquet("/tmp/k_pk_raw.parquet")
wk = te[(te["finish"] == 1) & te["kimarite"].notna()][RACE + ["waku", "kimarite", "k_nwins"]]
wk = wk.merge(pk.rename(columns={"kim": "kimarite"}), on=RACE + ["waku", "kimarite"], how="left")
kim_ll = -np.log(wk["pk"].fillna(1e-4).clip(1e-4)).mean()
bk = te[(te["finish"] == 1) & te["kimarite"].notna()].copy()
bk["pb"] = [getattr(rw, f"bk{int(rw.kimarite)}") for rw in bk.itertuples()]
base_ll = -np.log(bk["pb"].astype(float).fillna(1e-4).clip(1e-4)).mean()

orc = pd.read_parquet("/tmp/k_oracle.parquet")
orc_ll = -np.log((orc["q2"] * orc["q3"]).clip(1e-6)).mean()
orc_keys = orc[RACE]

# ---------------------------------------------------------------- E. 比べる
pay = load("payouts")
pay = pay[pay["bet"] == 6].copy()
pay["date"] = pd.to_datetime(pay["date"]).astype("datetime64[s]")
pay[["jcd", "rno"]] = pay[["jcd", "rno"]].astype(int)
res = pay[pay["date"] >= SPLIT].drop_duplicates(RACE).copy()
res[["ra", "rb", "rc"]] = res["combo"].astype(str).str.split("-", expand=True).astype(int)
res = res[RACE + ["ra", "rb", "rc", "payout"]]
# データ不足の目安：1着候補が、そのコースで直近N走のうち勝った回数
nw = te[RACE + ["waku", "k_nwins", "k_n"]].rename(columns={"waku": "a"})


def prep(path):
    t = pd.read_parquet(path)
    t["date"] = pd.to_datetime(t["date"]).astype("datetime64[s]")
    t[["jcd", "rno", "a", "b", "c"]] = t[["jcd", "rno", "a", "b", "c"]].astype(int)
    t["prob"] = t["prob"] / t.groupby(RACE)["prob"].transform("sum")
    t = t.merge(res, on=RACE)
    t["y"] = ((t.a == t.ra) & (t.b == t.rb) & (t.c == t.rc)).astype(np.int8)
    return t


def sets(t, th, head=None, maxn=10):
    s = t if head is None else t[t["a"] == head]
    s = s.sort_values(RACE + ["prob"], ascending=[True] * 3 + [False])
    rank = s.groupby(RACE).cumcount()
    cum = s.groupby(RACE)["prob"].cumsum() - s["prob"]
    sel = s[(cum < th) & (rank < maxn)]
    g = sel.groupby(RACE).agg(hit=("prob", "sum"), y=("y", "max"), n=("y", "size"),
                              pay=("payout", "first"), ra=("ra", "first"), a=("a", "first"))
    return g[g["hit"] >= th * 0.95].reset_index()


def summarize(t, name):
    hit = t[t["y"] == 1]
    out = {"モデル": name, "レース数": len(hit),
           "3連単logloss": -np.log(hit["prob"].clip(1e-6)).mean()}
    # 1着が当たったときの2・3着（1着を固定した条件つき）
    pa = t.groupby(RACE + ["a"])["prob"].transform("sum")
    hc = t[(t["a"] == t["ra"])]
    hc = hc.assign(q=hc["prob"] / pa[hc.index])
    out["2・3着logloss"] = -np.log(hc[hc["y"] == 1]["q"].clip(1e-6)).mean()
    for th in (0.15, 0.20, 0.25, 0.30):
        g = sets(t, th)
        ret = (g["pay"] * g["y"]).sum() / (g["n"] * 100).sum()
        out[f"{th:.0%} 点数"] = g["n"].mean()
        out[f"{th:.0%} 予想"] = g["hit"].mean()
        out[f"{th:.0%} 実際"] = g["y"].mean()
        out[f"{th:.0%} 回収率"] = ret
    return out


tc, tn = prep(TC), prep(TN)
log("prep")
L = [f"# 決まり手シナリオ型の2・3着モデルの検証（{pd.Timestamp.now():%Y-%m-%d}）", "",
     f"学習 〜2025-06、検証 2025-07〜。1着確率は両方とも同じ勝ちモデル。選手の成績は直近{K.N_RECENT}走、同じ枠は直近{K.N_WAKU}走。",
     "風向き・風速・波高は成績表の値（本番では直前情報の値になる）。回収率は組を1点100円ずつ買ったとき（オッズで選んでいない）。", ""]
L += [f"決まり手の当てやすさ（勝った艇が分かっているとき、logloss 小さいほど良い）：場×風向き×枠の割合だけ {base_ll:.4f} → モデル {kim_ll:.4f}", ""]
S = pd.DataFrame([summarize(tc, "今の2・3着モデル"), summarize(tn, "決まり手シナリオ型")])
_o = []
for t in (tc, tn):
    pa = t.groupby(RACE + ["a"])["prob"].transform("sum")
    hc = t[(t["a"] == t["ra"]) & (t["y"] == 1)]
    hc = hc.assign(q=hc["prob"] / pa[hc.index]).merge(orc_keys, on=RACE)
    _o.append(-np.log(hc["q"].clip(1e-6)).mean())
L += [f"上限の確認（実際の決まり手が前もって分かっていたら、{len(orc):,}レース）：2・3着 logloss 今 {_o[0]:.4f}／決まり手型（予測で混ぜる） {_o[1]:.4f}／決まり手型（本当の決まり手） {orc_ll:.4f}", ""]
L += ["## 1. 全体", "", S.round(4).T.to_markdown(), ""]

# 1着のコース（実際に勝った枠）ごと
rows = []
for a in range(1, 7):
    for name, t in (("今", tc), ("決まり手", tn)):
        s = t[t["ra"] == a]
        hit = s[s["y"] == 1]
        pa = s.groupby(RACE + ["a"])["prob"].transform("sum")
        hc = s[(s["a"] == s["ra"]) & (s["y"] == 1)]
        rows.append({"1着": f"{a}号艇", "モデル": name, "レース数": len(hit),
                     "3連単logloss": -np.log(hit["prob"].clip(1e-6)).mean(),
                     "2・3着logloss": -np.log((hc["prob"] / pa[hc.index]).clip(1e-6)).mean()})
L += ["## 2. 実際に勝った艇ごと（その艇が勝ったレースで、2・3着の当てやすさ）", "",
      pd.DataFrame(rows).round(4).to_markdown(index=False), ""]

# 組の1着ごと（艇ごとの1着の組。今の買い方と同じ作り方）
rows = []
for a in range(1, 7):
    for th in (0.15, 0.25):
        for name, t in (("今", tc), ("決まり手", tn)):
            g = sets(t, th, head=a)
            if len(g) < 50:
                continue
            rows.append({"1着": f"{a}号艇", "目標": f"{th:.0%}", "モデル": name, "レース数": len(g),
                         "点数": g["n"].mean(), "予想": g["hit"].mean(), "実際": g["y"].mean(),
                         "回収率": (g["pay"] * g["y"]).sum() / (g["n"] * 100).sum()})
L += ["## 3. 艇ごとの1着の組（10点まで・目標に届いた組）", "", pd.DataFrame(rows).round(3).to_markdown(index=False), ""]

# 場ごと（全体の組 20%）
rows = []
for j in sorted(tc["jcd"].unique()):
    row = {"場": JCD[j]}
    for name, t in (("今", tc), ("決まり手", tn)):
        s = t[t["jcd"] == j]
        hit = s[s["y"] == 1]
        g = sets(s, 0.20)
        row[f"{name} logloss"] = -np.log(hit["prob"].clip(1e-6)).mean()
        row[f"{name} 20%実際"] = g["y"].mean()
        row[f"{name} 回収率"] = (g["pay"] * g["y"]).sum() / (g["n"] * 100).sum()
    row["レース数"] = len(hit)
    rows.append(row)
L += ["## 4. 場ごと（3連単 logloss、全体の組 目標20%の実際の的中率・回収率）", "",
      pd.DataFrame(rows).round(3).to_markdown(index=False), ""]

# データ不足：1着候補がそのコースで直近N走に何回勝っているか
rows = []
for name, t in (("今", tc), ("決まり手", tn)):
    tt = t[t["y"] == 1].merge(nw, on=RACE + ["a"], how="left")
    for lo_, hi_ in ((0, 0), (1, 2), (3, 5), (6, 10), (11, 999)):
        s = tt[tt["k_nwins"].between(lo_, hi_)]
        rows.append({"モデル": name, "勝った艇のそのコースの勝ち数（直近）": f"{lo_}〜{hi_}", "レース数": len(s),
                     "3連単logloss": -np.log(s["prob"].clip(1e-6)).mean()})
L += ["## 5. データ不足の目安（勝った艇が、そのコースで直近の出走で何回勝っていたか）", "",
      pd.DataFrame(rows).round(4).to_markdown(index=False), ""]
for f, title in (("/tmp/k_pk_imp.csv", "決まり手モデルで効いている材料"), ("/tmp/k_p2_imp.csv", "2着モデル（決まり手型）で効いている材料")):
    if os.path.exists(f):
        L += [f"## {title}", "", pd.read_csv(f, index_col=0).round(3).to_markdown(), ""]
open("reports/kimarite.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
log("done")
