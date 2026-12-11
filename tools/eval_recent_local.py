"""直近成績と当地成績をもっと重く見ると1着の当たり方が良くなるか（2026-12-12 うちはたさん「直近成績と場成績はもう少し重視してもいいかも」）.
今の勝ちモデルのコース別成績（c_win など）は2022年からの累積で、最近の調子や当地×コースは入っていない。
足すもの（すべて前の走まで）：
  r10_*  ：その枠番と同じコースの直近10走（1着率・平均着・3着内率）
  r30_*  ：そのコースの直近30走の1着率
  a10_*  ：全コースの直近10走の平均着
  lc_*   ：当地×そのコースの累積（走数・1着率を15走分コース全体の平均に寄せたもの）
  l20_*  ：当地の直近20走の平均着
さらに「1号艇が負けそうなレース」（1号艇の1枠直近10走の1着が2回以下）で、今のモデルと足したモデルの1着率が実際と合うかを見る。
学習 〜2025-06、検証 2025-07〜。 python tools/eval_recent_local.py → reports/recent_local.md"""
import sys, time, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata.analyze import load
from boatdata.features import FEATS, training_frame
t0 = time.time(); R = ["date", "jcd", "rno"]
WP = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
e = load("entries")[["date", "jcd", "rno", "toban", "course", "finish"]].copy()
e["date"] = pd.to_datetime(e["date"]).astype("datetime64[s]")
e["jcd"] = e["jcd"].astype(int); e["toban"] = e["toban"].astype("int64")
e["course"] = pd.to_numeric(e["course"], errors="coerce")
e["fin"] = pd.to_numeric(e["finish"], errors="coerce").astype("float32")
e = e.dropna(subset=["course"]).sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
e["w"] = (e["fin"] == 1).astype("float32").where(e["fin"].notna())
e["t3"] = (e["fin"] <= 3).astype("float32").where(e["fin"].notna())
roll = lambda keys, col, n, mp: e.groupby(keys)[col].transform(lambda s: s.shift(1).rolling(n, min_periods=mp).mean()).astype("float32")  # noqa: E731
C = {}
C["r10_win"] = roll(["toban", "course"], "w", 10, 5)
C["r10_fin"] = roll(["toban", "course"], "fin", 10, 5)
C["r10_t3"] = roll(["toban", "course"], "t3", 10, 5)
C["r30_win"] = roll(["toban", "course"], "w", 30, 10)
C["a10_fin"] = roll(["toban"], "fin", 10, 5)
C["l20_fin"] = roll(["toban", "jcd"], "fin", 20, 5)
g = e.groupby(["toban", "jcd", "course"])["w"]
n = g.cumcount().astype("float32"); s = (g.cumsum() - e["w"].fillna(0)).astype("float32")
cm = e.groupby("course")["w"].transform("mean").astype("float32")
C["lc_n"] = n; C["lc_win"] = (s + 15 * cm) / (n + 15)
e = pd.concat([e, pd.DataFrame(C)], axis=1)
print("hist", round(time.time() - t0), flush=True)
PC = ["r10_win", "r10_fin", "r10_t3", "r30_win", "lc_n", "lc_win"]   # コースごと（枠番で引く）
PA = ["a10_fin", "l20_fin"]                                          # コースによらない
x, *_ = training_frame(); x["jcd"] = x["jcd"].astype(int)
x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]"); x["toban"] = x["toban"].astype("int64")
x = x.merge(e[R + ["toban"] + PA], on=R + ["toban"], how="left")
ec = e[R + ["toban", "course"] + PC].rename(columns={"course": "waku"}); ec["waku"] = ec["waku"].astype(int)
x = x.merge(ec, on=R + ["toban", "waku"], how="left")
del e, ec, C; gc.collect()
x = x.sort_values(R + ["waku"]).reset_index(drop=True)
x[PC] = x.groupby(["toban", "waku"])[PC].ffill()   # その日にそのコースへ入らなかった選手は直前の値
NEW = PC + PA
x["in_r10_win"] = x.groupby(R)["r10_win"].transform("first")
x["in_lc_win"] = x.groupby(R)["lc_win"].transform("first")
NEW += ["in_r10_win", "in_lc_win"]
for c in FEATS + NEW:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te = (x["date"] >= "2025-07-01").values
print("frame", x.shape, round(time.time() - t0), flush=True)


def fit(fs):
    m = lgb.LGBMClassifier(**WP).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
    p = m.predict_proba(x.loc[te, fs])[:, 1]; del m; gc.collect()
    z = x.loc[te, R + ["waku", "y", "r10_win", "lc_n", "lc_win", "jcd"]].assign(p=p)
    z["p"] /= z.groupby(R)["p"].transform("sum")
    return z, -np.log(z.loc[z.y == 1, "p"]).mean()


z0, a = fit(FEATS); print("base", a, flush=True)
z1, b = fit(FEATS + ["r10_win", "r10_fin", "r10_t3", "r30_win", "a10_fin", "in_r10_win"]); print("+recent", b, flush=True)
z2, c = fit(FEATS + NEW); print("+recent+local", c, flush=True)
out = ["# 直近成績・当地成績を足す検証（2026-12-12、本番には未使用）", "",
       "学習 〜2025-06、検証 2025-07〜。", "",
       f"- 1着 logloss：今 {a:.4f} → 直近成績を足す {b:.4f}（{(b/a-1)*100:+.2f}%）→ 当地×コースも足す {c:.4f}（{(c/a-1)*100:+.2f}%）", ""]
for nm, z in [("今のモデル", z0), ("直近＋当地", z2)]:
    w = z[z.waku == 1].copy()
    w["1枠直近10走の1着"] = pd.cut(w["r10_win"] * 10, [-1, 1.5, 2.5, 4.5, 6.5, 11], labels=["0〜1回", "2回", "3〜4回", "5〜6回", "7回以上"])
    w["予想の帯"] = pd.cut(w["p"], [0, .4, .5, .6, 1], labels=["40%未満", "40〜50%", "50〜60%", "60%以上"])
    t = w.groupby(["1枠直近10走の1着", "予想の帯"], observed=True).agg(レース=("y", "size"), 予想=("p", "mean"), 実際=("y", "mean"))
    out += [f"## {nm}：1号艇の1枠直近10走の1着数×予想の帯（1号艇の1着率）", "", t.round(3).to_markdown(), ""]
open("reports/recent_local.md", "w").write("\n".join(out)); print("\n".join(out)); print("done", round(time.time() - t0))
