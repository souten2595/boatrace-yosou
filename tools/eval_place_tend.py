"""選手ごとの着順の傾向（2着型・3着型）を今の2・3着モデルに足したら差が出るか（2026-12-10 オーナー質問）.

足すもの（すべて直近200走、そのレースの日より前）：
 - そのコースでの1着・2着・3着の割合、走数（k_win, k_2nd, k_3rd, k_n）
 - 同じ枠の直近10走（平均着・3着内の数）
 - 「1着がコース a の艇だったとき、自分（今のコース）が2着／3着だった割合」（a ごと。2・3着の行では実際の1着艇の枠で選ぶ）
学習 〜2025-06、検証 2025-07〜。p1 は tools/eval_kimarite.py の /tmp/k_frame.parquet を使う.
"""
import gc
import sys
import time

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from boatdata import kimarite as K  # noqa: E402
from boatdata import place  # noqa: E402
from boatdata.analyze import load  # noqa: E402

t0 = time.time()
log = lambda *a: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)  # noqa: E731
SPLIT = "2025-07-01"
RACE = place.RACE

x = pd.read_parquet("/tmp/k_frame.parquet")
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
x[["jcd", "rno", "waku", "toban"]] = x[["jcd", "rno", "waku", "toban"]].astype(int)
r, e = load("races"), load("entries")
r = r[r["weather"].notna()].copy()
for d in (r, e):
    d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
    d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
e["toban"] = e["toban"].astype(int)
h = K.history(e, r)
del e; gc.collect()
rs = K.recent_stats(h)
sc = K.Scenario(h.assign(kimarite=1))   # 選手がコース a で勝ったときの2・3着のコース（決まり手は分けない）
wl = K.waku_last(h)

# 1着艇のコースごとの、自分の2着・3着（自分のコースごと）
wc = h[h["finish"] == 1].drop_duplicates(RACE)[RACE + ["course"]].rename(columns={"course": "wcrs"})
hh = h.merge(wc, on=RACE, how="left")
assert len(hh) == len(h)
fin = hh["finish"].astype(float)
cols, names = [], []
for c in range(1, 7):
    for a in range(1, 7):
        if a == c:
            continue
        m = ((hh["course"] == c) & (hh["wcrs"] == a)).to_numpy(float)
        cols += [m, m * (fin == 2), m * (fin == 3)]
        names += [f"q{c}{a}_n", f"q{c}{a}_2", f"q{c}{a}_3"]
v = np.nan_to_num(np.column_stack(cols)).astype("float32")
s, *_ = K._window_sums(hh["toban"].to_numpy(), hh["date"].to_numpy(), v, K.N_RECENT)
qs = pd.DataFrame(s.astype("float32"), columns=names)
qs["toban"], qs["date"] = hh["toban"].to_numpy(), hh["date"].to_numpy()
qs = qs.drop_duplicates(["toban", "date"])
del v, s, hh; gc.collect()
log("windows")

x = K.own_rows(x, rs).merge(wl, on=["toban", "waku", "date"], how="left")
x = x.merge(qs, on=["toban", "date"], how="left")
w = x["waku"].to_numpy()
for a in range(1, 7):
    for k in ("n", "2", "3"):
        arr = np.full(len(x), np.nan, dtype="float32")
        for c in range(1, 7):
            if c != a:
                m = w == c
                arr[m] = x.loc[m, f"q{c}{a}_{k}"].to_numpy()
        x[f"qa{a}_{k}"] = arr
x = x.drop(columns=names)
for c in x.columns:
    if x[c].dtype == "float64":
        x[c] = x[c].astype("float32")
log("features", x.shape)

ADD = ["k_win", "k_2nd", "k_3rd", "k_n", "wl_n", "wl_avg", "wl_t3", "qa_n", "qa_2", "qa_3",
       "ws_n", "ws_2", "ws_3", "ws_2s", "ws_3s"]
# 全国の「1着がコース a のとき、コース b が2着／3着」の割合（学習期間）。少ない回数を寄せる先
_f = x[(x["date"] < SPLIT) & x["finish"].between(1, 3)].pivot_table(index=RACE, columns="finish", values="waku", aggfunc="first").dropna()
_f.columns = ["a", "b", "c"]
B2 = (_f.groupby(["a", "b"]).size() / _f.groupby("a").size()).to_dict()
B3 = (_f.groupby(["a", "c"]).size() / _f.groupby("a").size()).to_dict()
_orig = place._pairs


def _pairs2(xx, first, second=None):
    d = _orig(xx, first, second)
    a = d["w1_waku"].to_numpy()
    for k in ("n", "2", "3"):
        arr = np.full(len(d), np.nan, dtype="float32")
        for i in range(1, 7):
            m = a == i
            arr[m] = d.loc[m, f"qa{i}_{k}"].to_numpy()
        d[f"qa_{k}"] = arr
    d["qa_2"] = d["qa_2"] / d["qa_n"].where(d["qa_n"] > 0)
    d["qa_3"] = d["qa_3"] / d["qa_n"].where(d["qa_n"] > 0)
    # 1着艇本人が、そのコースで勝ったときの2・3着のコース（画像の「1着時の他コース傾向」）
    wv = xx[RACE + ["waku", "toban", "gi0", "lo"]].rename(columns={"waku": "w1_waku", "toban": "wt", "gi0": "wg", "lo": "wl"})
    d = d.merge(wv, on=RACE + ["w1_waku"], how="left")
    tb, a, lo, hi, b = (d[c].to_numpy().astype(np.int64) for c in ("wt", "w1_waku", "wl", "wg", "waku"))
    one = np.ones(len(d), np.int64)
    d["ws_n"] = sc.count(tb, a, one, lo, hi)
    n = d["ws_n"].where(d["ws_n"] > 0)
    c2 = sc.count(tb, a, one, lo, hi, b, 2)
    c3 = sc.count(tb, a, one, lo, hi, b, 3)
    d["ws_2"], d["ws_3"] = c2 / n, c3 / n
    b2 = np.array([B2.get((i, j), 0) for i, j in zip(a, b)])
    b3 = np.array([B3.get((i, j), 0) for i, j in zip(a, b)])
    d["ws_2s"] = (c2 + b2 * 10) / (d["ws_n"] + 10)     # 回数が少ないほど全国の割合に寄せた版
    d["ws_3s"] = (c3 + b3 * 10) / (d["ws_n"] + 10)
    return d.drop(columns=["wt", "wg", "wl"])


te_m = x["date"] >= SPLIT
tr, te = x[~te_m], x[te_m]
pay = load("payouts")
pay = pay[pay["bet"] == 6].copy()
pay["date"] = pd.to_datetime(pay["date"]).astype("datetime64[s]")
pay[["jcd", "rno"]] = pay[["jcd", "rno"]].astype(int)
res = pay[pay["date"] >= SPLIT].drop_duplicates(RACE).copy()
res[["ra", "rb", "rc"]] = res["combo"].astype(str).str.split("-", expand=True).astype(int)
res = res[RACE + ["ra", "rb", "rc", "payout"]]


def evaluate(t, name):
    t = t.copy()
    t["date"] = pd.to_datetime(t["date"]).astype("datetime64[s]")
    t["prob"] /= t.groupby(RACE)["prob"].transform("sum")
    t = t.merge(res, on=RACE)
    t["y"] = ((t.a == t.ra) & (t.b == t.rb) & (t.c == t.rc)).astype(np.int8)
    hit = t[t["y"] == 1]
    pa = t.groupby(RACE + ["a"])["prob"].transform("sum")
    hc = t[(t["a"] == t["ra"]) & (t["y"] == 1)]
    out = {"モデル": name, "3連単logloss": -np.log(hit["prob"].clip(1e-6)).mean(),
           "2・3着logloss": -np.log((hc["prob"] / pa[hc.index]).clip(1e-6)).mean()}
    for a in (1, 0):
        s = hc[hc["ra"] == 1] if a == 1 else hc[hc["ra"] != 1]
        out["2・3着(1号艇1着)" if a else "2・3着(他の1着)"] = -np.log((s["prob"] / pa[s.index]).clip(1e-6)).mean()
    s = t.sort_values(RACE + ["prob"], ascending=[True] * 3 + [False])
    rank = s.groupby(RACE).cumcount()
    cum = s.groupby(RACE)["prob"].cumsum() - s["prob"]
    for th in (0.15, 0.25):
        sel = s[(cum < th) & (rank < 10)]
        g = sel.groupby(RACE).agg(hit=("prob", "sum"), y=("y", "max"), n=("y", "size"), pay=("payout", "first"))
        g = g[g["hit"] >= th * 0.95]
        out[f"{th:.0%} 実際"] = g["y"].mean()
        out[f"{th:.0%} 回収率"] = (g["pay"] * g["y"]).sum() / (g["n"] * 100).sum()
    return out


rows = []
for name, add in (("今", []), ("＋選手の着順傾向", ADD)):
    place.P2_FEATS = place.P2_FEATS[:] if not add else place.P2_FEATS + add
    place.P3_FEATS = place.P3_FEATS[:] if not add else place.P3_FEATS + add
    if add:
        place._pairs = _pairs2
    m2, m3 = place.fit(tr)
    t = place.trifecta(te, m2, m3)
    rows.append(evaluate(t, name))
    if add:
        imp = pd.Series(m2.booster_.feature_importance("gain"), index=place.P2_FEATS)
        print((imp / imp.sum()).loc[add].round(4))
    log(name)
R = pd.DataFrame(rows).set_index("モデル").T.round(4)
print(R.to_markdown())
open("reports/place_tend.md", "w").write(
    "# 選手ごとの着順の傾向を2・3着モデルに足した検証（2026-12-10）\n\n"
    "学習 〜2025-06、検証 2025-07〜（約8万レース）。直近200走のコース別の1・2・3着の割合、同じ枠の直近10走、"
    "「1着がコース a のとき自分が2着／3着だった割合」を足した。回収率は組を1点100円ずつ（オッズで選んでいない）。\n\n"
    + R.to_markdown() + "\n")
