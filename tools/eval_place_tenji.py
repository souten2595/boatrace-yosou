"""1着が分かったとき、2着・3着の当て方に展示タイムの差が効くか（2026-12-12 うちはたさん「展示で抜けた外枠＝まくり→外の艇が2・3着」を活かしたい）.
今の仕組みは、朝の2・3着モデル（展示なし）に「展示で上がった1着率の比」を弱く掛けるだけ（picks.tri_table）で、
1着の艇の展示の抜け具合や、その外の隣の艇かどうかは見ていない。
比べ方：1着艇が決まったレースで、残り5艇から2着を当てるモデル（LightGBM、レースごとに正規化）を
 A 基本（コース・1着艇のコース・級別/勝率/2連率/当地/モーター/場）
 B ＝A＋展示（各艇の展示タイムのレース内の差・順位、1着艇の展示の抜け具合、1着艇の外の隣か×抜け具合）
で作って logloss を比べる。3着は1・2着が分かったときの同じ比べ。学習 2023-01〜2025-06・検証 2025-07〜。
python tools/eval_place_tenji.py → reports/place_tenji.md"""
import glob, time
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401

t0 = time.time()
K = ["date", "jcd", "rno"]
cols = ["date", "jcd", "rno", "waku", "toban", "cls", "nat_win", "nat_2r", "loc_win", "motor_2r", "tenji", "course", "finish"]
e = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob("data/entries/*.parquet"))])
e["date"] = pd.to_datetime(e["date"]); e = e[(e.date >= "2023-01-01") & (e.date < "2026-12-11")]
e["fin"] = pd.to_numeric(e["finish"], errors="coerce")
e["course"] = pd.to_numeric(e["course"], errors="coerce")
e["tj"] = pd.to_numeric(e["tenji"], errors="coerce").where(lambda s: (s > 6) & (s < 7.5))
for c in ["cls", "nat_win", "nat_2r", "loc_win", "motor_2r"]:
    e[c] = pd.to_numeric(e[c], errors="coerce")
e = e.dropna(subset=["course"])
g = e.groupby(K)
ok = g["fin"].transform(lambda s: s.notna().sum() == 6) & g["tj"].transform(lambda s: s.notna().sum() == 6)
e = e[ok].copy(); g = e.groupby(K)
e["tj_d"] = e["tj"] - g["tj"].transform("median")             # レース内の真ん中との差（マイナス＝速い）
e["tj_rank"] = g["tj"].rank(method="min")
srt = g["tj"].transform(lambda s: np.sort(s.values)[1])
e["tj_lead"] = np.where(e["tj_rank"] == 1, e["tj"] - srt, e["tj"] - g["tj"].transform("min"))  # 1位なら2位との差（マイナス）、他は1位との差
print("entries", len(e), round(time.time() - t0), flush=True)


def frame(pos):
    """pos=2：1着が分かった上で2着を当てる行。pos=3：1・2着が分かった上で3着を当てる行."""
    w1 = e[e.fin == 1][K + ["course", "tj_d", "tj_lead", "nat_win", "cls"]].rename(
        columns={"course": "w1c", "tj_d": "w1_tjd", "tj_lead": "w1_lead", "nat_win": "w1_win", "cls": "w1_cls"})
    d = e.merge(w1, on=K)
    d = d[d.fin != 1]
    if pos == 3:
        w2 = e[e.fin == 2][K + ["course", "tj_d"]].rename(columns={"course": "w2c", "tj_d": "w2_tjd"})
        d = d.merge(w2, on=K); d = d[d.fin != 2]
    d["y"] = (d.fin == pos).astype(int)
    d["rel1"] = d["course"] - d["w1c"]
    d["outer_nb"] = (d["rel1"] == 1).astype(int)
    d["outer_x_lead"] = d["outer_nb"] * d["w1_lead"]
    d["dash_win"] = (d["w1c"] >= 4).astype(int) * d["w1_lead"]
    if pos == 3:
        d["rel2"] = d["course"] - d["w2c"]
    return d


BASE = ["course", "w1c", "rel1", "cls", "nat_win", "nat_2r", "loc_win", "motor_2r", "w1_win", "w1_cls", "jcd"]
TJ = ["tj_d", "tj_rank", "tj_lead", "w1_tjd", "w1_lead", "outer_nb", "outer_x_lead", "dash_win"]
P = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
         subsample_freq=1, colsample_bytree=0.8, verbose=-1)


def run(pos):
    d = frame(pos)
    b = BASE + (["w2c", "rel2"] if pos == 3 else [])
    t = TJ + (["w2_tjd"] if pos == 3 else [])
    te = (d.date >= "2025-07-01").values
    out = {}
    for nm, fs in [("A 基本", b), ("B 基本＋展示", b + t)]:
        m = lgb.LGBMClassifier(**P).fit(d.loc[~te, fs].astype(float), d.loc[~te, "y"])
        z = d.loc[te, K + ["course", "w1c", "w1_lead", "y"]].copy()
        z["p"] = m.predict_proba(d.loc[te, fs].astype(float))[:, 1]
        z["p"] /= z.groupby(K)["p"].transform("sum")
        out[nm] = (z, -np.log(z.loc[z.y == 1, "p"]).mean())
        print(pos, nm, round(out[nm][1], 4), round(time.time() - t0), flush=True)
    return out


o2 = run(2); o3 = run(3)
lines = ["# 2・3着の当て方に展示タイムの差が効くか（2026-12-12、本番には未使用）", "",
         "1着（3着は1・2着）が分かったレースで、残りの艇から当てるモデルを比べた。学習 2023-01〜2025-06・検証 2025-07〜。", ""]
for pos, o in [(2, o2), (3, o3)]:
    a, b = o["A 基本"][1], o["B 基本＋展示"][1]
    lines.append(f"- {pos}着 logloss：基本 {a:.4f} → 基本＋展示 {b:.4f}（{(b/a-1)*100:+.2f}%）")
lines.append("")
# 1着艇が5コースで展示が.07以上抜けていたレース：6コースの2着の予想と実際
for nm in ["A 基本", "B 基本＋展示"]:
    z = o2[nm][0]
    s = z[(z.w1c >= 4)]
    s = s.assign(抜け=np.where(s.w1_lead <= -0.07, ".07以上抜け", "それ以外"))
    t = s.groupby(["w1c", "抜け", "course"]).agg(予想=("p", "mean"), 実際=("y", "mean"), 艇=("y", "size")).round(3)
    lines += [f"## {nm}：1着が4〜6コースのときの2着（コース別）", "", t.to_markdown(), ""]
open("reports/place_tenji.md", "w").write("\n".join(lines)); print("\n".join(lines[:8])); print("done", round(time.time() - t0))
