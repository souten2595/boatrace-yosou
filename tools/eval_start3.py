"""スタートの3テーマを予想に足したときの効き目（2026-12-11 オーナー指定「予想に組み込む。クロが分析して」。本番は変えない）.

② 勝負駆け：今節の得点率と、節の中での順位（準優に乗れるか）。予選最終日かどうか。
③ 風とスタート：選手ごとに、風5m以上のときのSTの変わり方（普段との差。走数が少ないほど0に寄せる）。
   直前情報の風速が入る締切前の予想（直前モデル）を想定し、比べる基準にも風速・波高を入れる。
④ トップスタートを勝ちにつなげる力：選手×コースの直近60走で、トップスタート率・トップスタート時の1着率・ST順位の平均。
いずれもそのレースより前の走だけで作る。学習 〜2025-06、検証 2025-07〜。
  python tools/eval_start3.py  → reports/start3.md
"""
import sys, time
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame

t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
log = lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)  # noqa: E731
PTS = {"1": 10, "2": 8, "3": 6, "4": 4, "5": 2, "6": 1}

r = load("races")[R + ["day_no", "race_name", "wind", "wave"]].copy()
r["date"] = pd.to_datetime(r["date"]).astype("datetime64[s]"); r["jcd"] = r["jcd"].astype(int)
e = load("entries")[R + ["toban", "course", "st", "st_flag", "finish", "series_res"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]"); e["jcd"] = e["jcd"].astype(int)
e["toban"] = e["toban"].astype("int64")
e = e.merge(r, on=R, how="inner")
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e["fl"] = e["st_flag"].astype(str).isin(["F", "L"])

# ---- ② 勝負駆け：得点率（今節のその日より前）・節内の順位・予選最終日
def score(s):
    s = s if isinstance(s, str) else ""
    p = [PTS[c] for c in s if c in PTS] + [0 for c in s if c in "FLSK"]
    return (np.mean(p) if p else np.nan, len(p))


sc = pd.DataFrame([score(v) for v in e["series_res"]], columns=["sr", "sr_n"], index=e.index)
e[["sr", "sr_n"]] = sc
day = r.groupby(["jcd", "date"]).agg(yosen=("race_name", lambda s: s.astype(str).str.contains("予選").any()),
                                      jun=("race_name", lambda s: s.astype(str).str.contains("準優").any())).reset_index()
day = day.sort_values(["jcd", "date"])
day["next_jun"] = day.groupby("jcd")["jun"].shift(-1).fillna(False) & \
    ((day.groupby("jcd")["date"].shift(-1) - day["date"]).dt.days == 1)
day["last_yosen"] = (day["yosen"] & day["next_jun"]).astype(float)
e = e.merge(day[["jcd", "date", "last_yosen"]], on=["jcd", "date"], how="left")
# 節内の順位：その日のその場の全選手で得点率の順位（1が上位）。1日2走の選手は1回だけ数える
dd = e.drop_duplicates(["jcd", "date", "toban"])[["jcd", "date", "toban", "sr"]]
dd["sr_rank"] = dd.groupby(["jcd", "date"])["sr"].rank(ascending=False, method="min")
e = e.merge(dd[["jcd", "date", "toban", "sr_rank"]], on=["jcd", "date", "toban"], how="left")
e["border"] = (e["sr_rank"] - 18).where(e["last_yosen"] == 1)   # 準優18人のボーダーからの距離（予選最終日だけ）
e["kake"] = (e["border"].abs() <= 8).astype(float).where(e["last_yosen"] == 1, 0)  # 勝負駆けの圏内
log("②")

# ---- ③ 風とスタート：選手ごとの「風5m以上のときのSTの変わり方」（前日までの累積）
e = e.sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
strong = e["wind"] >= 5
g = e.groupby("toban")
for nm, m in (("s", strong), ("c", ~strong)):
    v = e["stv"].where(m)
    e[f"w{nm}_sum"] = v.fillna(0).groupby(e["toban"]).cumsum() - v.fillna(0)
    e[f"w{nm}_n"] = v.notna().astype(int).groupby(e["toban"]).cumsum() - v.notna().astype(int)
ms = e["ws_sum"] / e["ws_n"].replace(0, np.nan); mc = e["wc_sum"] / e["wc_n"].replace(0, np.nan)
e["wind_st_sens"] = ((ms - mc) * e["ws_n"] / (e["ws_n"] + 15)).fillna(0)   # 15走分0に寄せる
e["wind_st_adj"] = e["wind_st_sens"] * (e["wind"] >= 5)
log("③")

# ---- ④ トップスタート：選手×コースの直近60走
e["st_rank"] = e.assign(s=e["stv"].fillna(1)).groupby(R)["s"].rank(method="min")
e["top"] = (e["st_rank"] == 1).astype(float)
e["topwin"] = ((e["st_rank"] == 1) & (e["finish"] == 1)).astype(float)
e = e.sort_values(["toban", "course", "date", "rno"]).reset_index(drop=True)
gc = e.groupby(["toban", "course"])
roll = lambda c: gc[c].transform(lambda s: s.shift(1).rolling(60, min_periods=1).sum())  # noqa: E731
n60 = gc["top"].transform(lambda s: s.shift(1).rolling(60, min_periods=1).count())
e["c_top_rate"] = roll("top") / n60
tops = roll("top"); tw = roll("topwin")
cm = e.groupby("course").apply(lambda d: d["topwin"].sum() / max(d["top"].sum(), 1)).to_dict()
e["c_top_win"] = (tw + e["course"].map(cm) * 5) / (tops + 5)               # 5回分コース平均に寄せる
e["c_strank60"] = gc["st_rank"].transform(lambda s: s.shift(1).rolling(60, min_periods=5).mean())
e.loc[n60.fillna(0) < 5, ["c_top_rate", "c_top_win"]] = np.nan
log("④")

F2 = ["sr", "sr_n", "sr_rank", "border", "kake", "last_yosen"]
F3 = ["wind_st_sens", "wind_st_adj"]
F4 = ["c_top_rate", "c_top_win", "c_strank60"]
WX = ["wind", "wave"]
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]"); x["toban"] = x["toban"].astype("int64")
x = x.merge(e[R + ["toban"] + F2 + F3 + F4 + WX + ["stv"]], on=R + ["toban"], how="left")
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
for c in FEATS + F2 + F3 + F4 + WX:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
log("frame", x.shape)


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    z = x.loc[te].assign(p=m.predict_proba(x.loc[te, fs])[:, 1])
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


base = FEATS + WX
res = {}
for nm, fs in (("基準（今の特徴＋風速・波高）", base), ("②勝負駆け", base + F2), ("③風とスタート", base + F3),
               ("④トップスタート", base + F4), ("②③④ぜんぶ", base + F2 + F3 + F4)):
    res[nm] = fit(fs); log(nm, round(res[nm][1], 4))
b0 = res["基準（今の特徴＋風速・波高）"][1]
out = ["# スタートの3テーマ（勝負駆け・風とスタート・トップスタート）の検証（2026-12-11、本番には未使用）", "",
       "学習 〜2025-06、検証 2025-07〜。1着 logloss（小さいほど良い）。基準は今の勝ちモデルの特徴に、直前情報で分かる風速・波高を足したもの。", "",
       "| 案 | 1着 logloss | 基準との差 |", "|:--|--:|--:|"]
out += [f"| {k} | {v[1]:.4f} | {(v[1]/b0-1)*100:+.2f}% |" for k, v in res.items()]
out.append("")
z0 = res["基準（今の特徴＋風速・波高）"][0]

# ② 勝負駆けの実態：予選最終日、ボーダー付近の選手のST（普段のSTとの差）と1着率（予想と実際）
k = z0[z0["last_yosen"] == 1].copy()
k["帯"] = pd.cut(k["border"], [-60, -9, -3, 2, 8, 60], labels=["当確圏(9位以上上)", "やや上(4〜8位上)", "ボーダー(±2)", "やや下(3〜8位下)", "圏外(9位以上下)"])
k["st_diff"] = k["stv"] - k["a_st"]
t2 = k.groupby("帯", observed=True).agg(艇=("y", "size"), 普段とのST差=("st_diff", "mean"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## ② 予選最終日の得点順位ごと（準優18人のボーダーからの距離）", "",
        "ST差＝その日の本番ST−普段の平均ST（マイナス＝普段より踏み込んだ）。予想は基準モデル。", "", t2.round(3).to_markdown(), ""]

# ③ 風の強さと、風に弱い（STが遅れる）選手
z0["風"] = np.where(z0["wind"] >= 5, "5m以上", "5m未満")
z0["風でST"] = pd.cut(z0["wind_st_sens"], [-1, -0.01, 0.01, 1], labels=["速くなる", "変わらない", "遅れる"])
t3 = z0.groupby(["風", "風でST"], observed=True).agg(艇=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
out += ["## ③ 風5m以上で、普段からSTが遅れる／速くなる選手の1着率（予想と実際）", "", t3.round(3).to_markdown(), ""]

# ④ トップスタートを勝ちにつなげる力
z0["力"] = pd.qcut(z0["c_top_win"], 3, labels=["低", "中", "高"])
t4 = z0.groupby(["waku", "力"], observed=True).agg(艇=("y", "size"), トップ率=("c_top_rate", "mean"), トップ時1着=("c_top_win", "mean"),
                                                   予想=("p", "mean"), 実際=("y", "mean"))
out += ["## ④ トップスタート時の1着率（選手×コース）の高低ごとの1着率（予想と実際）", "", t4.round(3).to_markdown(), ""]
open("reports/start3.md", "w").write("\n".join(out))
log("done")
