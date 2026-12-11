"""(元 eval_st_gap) スタートの「周りとの差」を予想に足すと良くなるか（2026-12-11 うちはたさん指定、本番は変えない）.
本人のSTそのものではなく、同じレースの他艇とのST差を見る：
  gap_fast＝自分のST−他の5艇で一番早いST（プラス＝遅れ）
  gap_in  ＝自分のST−内側の隣の艇のST（マイナス＝内より早い＝まくりの形）
  gap_out ＝自分のST−外側の隣の艇のST（プラス＝外に先に出られる）
選手ごとに前の走までの直近40走（全コース）と、そのコースの直近30走で平均・大きく遅れた率を作る（as-of）。
学習 〜2025-06、検証 2025-07〜。 python tools/eval_st_gap.py → reports/st_gap.md"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
e = load("entries")[["date", "jcd", "rno", "toban", "st", "st_flag", "course"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["jcd"] = e["jcd"].astype(int); e["toban"] = e["toban"].astype("int64")
e["course"] = pd.to_numeric(e["course"], errors="coerce")
e["stv"] = pd.to_numeric(e["st"], errors="coerce").where(lambda s: s > 0)
e.loc[e["st_flag"].astype(str) == "F", "stv"] = np.nan
# 他艇との差（実際に走ったレースの中で）
e = e.sort_values(R + ["course"])
first = e.groupby(R)["stv"].transform("min")
# 自分を除いた最小：自分が最小なら2番目
def excl_min(s):
    v = s.values; out = np.full(len(v), np.nan)
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return pd.Series(out, index=s.index)
    srt = np.sort(v[ok]); m1, m2 = srt[0], srt[1]
    out[ok] = np.where(v[ok] == m1, m2, m1)
    return pd.Series(out, index=s.index)
e["omin"] = e.groupby(R, group_keys=False)["stv"].apply(excl_min)
e["gap_fast"] = e["stv"] - e["omin"]
key = R + ["course"]
nb = e[key + ["stv"]].dropna(subset=["course"])
inn = nb.assign(course=nb["course"] + 1).rename(columns={"stv": "st_inner"})
out = nb.assign(course=nb["course"] - 1).rename(columns={"stv": "st_outer"})
e = e.merge(inn, on=key, how="left").merge(out, on=key, how="left")
e["gap_in"] = e["stv"] - e["st_inner"]
e["gap_out"] = e["stv"] - e["st_outer"]
e["late10"] = (e["gap_fast"] >= 0.10).astype(float).where(e["gap_fast"].notna())
e["beat07"] = (e["gap_in"] <= -0.07).astype(float).where(e["gap_in"].notna())
e["late_f"] = (e["gap_fast"] >= 0.06).astype(float).where(e["gap_fast"].notna())
e["beat_in"] = (e["gap_in"] <= -0.05).astype(float).where(e["gap_in"].notna())
e = e.sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
P = {}
for c in ["late10", "beat07"]:
    P[f"{c}_40"] = e.groupby("toban")[c].transform(lambda s: s.shift(1).rolling(40, min_periods=15).mean())
for c in ["late_f", "late10", "beat07"]:
    P[f"{c}_c30"] = e.groupby(["toban", "course"])[c].transform(lambda s: s.shift(1).rolling(30, min_periods=10).mean())
e = pd.concat([e[["date", "jcd", "rno", "toban", "course"]], pd.DataFrame(P)], axis=1)
# 予想に使うのは「前のレースまで」の値なので、各選手の直近の値をレース当日に当てる（コース別は枠＝予定コースで引く）
G40 = [c for c in P if c.endswith("_40")]; GC = [c for c in P if c.endswith("_c30")]
print("gaps built", round(time.time() - t0), flush=True)

x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]"); x["toban"] = x["toban"].astype("int64")
x = x.merge(e[R + ["toban"] + G40], on=R + ["toban"], how="left")
# コース別：その選手の、枠番と同じコースでの直前までの値（as-of）
ec = e[["toban", "course", "date", "jcd", "rno"] + GC].dropna(subset=["course"]).copy()
ec["course"] = ec["course"].astype(int)
x = x.merge(ec.rename(columns={"course": "waku"}), on=R + ["toban", "waku"], how="left")
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
# 当日そのコースに入らなかった選手は値が無いので、直前の値で埋める
x[GC] = x.groupby(["toban", "waku"])[GC].ffill()
del e, ec, P
import gc as _gc; _gc.collect()
g = x.groupby(R)
x["in_late10"] = g["late10_c30"].transform("first"); x["max_beat07"] = g["beat07_c30"].transform("max")
RACE = ["in_late10", "max_beat07"]
NEW = G40 + GC + RACE
for c in FEATS + NEW:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print("frame", x.shape, round(time.time() - t0), flush=True)



def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    _gc.collect()
    z = x.loc[te, R + ["waku", "y", "late_f_c30"]].assign(p=m.predict_proba(x.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


NAME = {1:"桐生",2:"戸田",3:"江戸川",4:"平和島",5:"多摩川",6:"浜名湖",7:"蒲郡",8:"常滑",9:"津",10:"三国",11:"びわこ",12:"住之江",13:"尼崎",14:"鳴門",15:"丸亀",16:"児島",17:"宮島",18:"徳山",19:"下関",20:"若松",21:"芦屋",22:"福岡",23:"唐津",24:"大村"}
z0, a = fit(FEATS); print("base", a, flush=True)
BIY = ["late10_40", "beat07_40", "late10_c30", "beat07_c30", "in_late10", "max_beat07"]
z1, b = fit(FEATS + BIY); print("+biyori", b, flush=True)
w = z0[z0.waku == 1].copy()
w["遅れ"] = np.where(w["late_f_c30"] >= 0.40, "多(40%以上)", "その他")
w["場"] = w["jcd"].map(NAME)
t = w.groupby(["場", "遅れ"]).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean")).unstack("遅れ")
t[("差", "多(40%以上)")] = t[("実際", "多(40%以上)")] - t[("予想", "多(40%以上)")]
t = t.sort_values(("差", "多(40%以上)"))
t.columns = [f"{i}_{j}" for i, j in t.columns]
tot = w[w["遅れ"] == "多(40%以上)"]
out_ = ["# 1号艇の遅れやすさ×場、日和と同じ区切り（2026-12-12 未明、本番には未使用）", "",
        "遅れやすさ＝1コースの直近30走で、他艇で一番早い艇より.06以上遅れた率。検証 2025-07〜、今の朝の勝ちモデル。", "",
        f"- 日和と同じ区切り（出遅＝一番早い艇より.10以上遅れ、抜出＝内の隣より.07以上早い）を足す：1着 logloss {a:.4f} → {b:.4f}（{(b/a-1)*100:+.2f}%）", "",
        f"- 遅れやすい1号艇（40%以上）全体：{len(tot)}レース 予想 {tot.p.mean():.3f} 実際 {tot.y.mean():.3f}", "",
        "## 場ごと（差＝実際−予想、遅れやすい1号艇。マイナス＝予想が甘い）", "", t.round(3).to_markdown(), ""]
open("reports/late_jcd.md", "w").write("\n".join(out_)); print("\n".join(out_)); print("done", round(time.time() - t0))
