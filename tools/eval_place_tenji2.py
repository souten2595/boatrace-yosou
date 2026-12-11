"""展示×2・3着を本番と同じ形で確かめる：その2（比べる）. データは tools/eval_place_tenji2_frame.py の /tmp/pt2.parquet.
 A 今の本番：朝の2・3着モデル（展示なし、p1＝朝の1着率）で3連単を出し、picks.tri_table と同じく
   締切前の1着率との比（pdir/p0）を 1着に1乗・2着に0.5乗・3着に0.25乗で掛けて正規化
 C 2・3着モデルの p1 を締切前の1着率にする（展示の特徴は足さない）
 B ＝C＋展示の特徴（各艇の展示タイムのレース内の差・順位、1着艇・2着艇の展示の差）
3連単 logloss と、5コースが展示で抜けて勝ったときの2着の当たり方を比べる。学習 2023-01〜2025-06、検証 2025-07〜。
python tools/eval_place_tenji2.py → reports/place_tenji2.md"""
import sys, time, gc
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb  # noqa: E401
from boatdata import place
t0 = time.time(); R = ["date", "jcd", "rno"]; SPLIT = "2025-07-01"
x = pd.read_parquet("/tmp/pt2.parquet")
x["date"] = pd.to_datetime(x["date"])
for c in ["t_dev", "t_rank"]:
    x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
te_m = (x["date"] >= SPLIT).values
P2, P3, W = list(place.P2_FEATS), list(place.P3_FEATS), list(place.WIN)
TJ2 = ["t_dev", "t_rank", "w1_t_dev"]; TJ3 = TJ2 + ["w2_t_dev"]


def setv(tenji):
    place.WIN = W + (["t_dev"] if tenji else [])
    place.P2_FEATS = P2 + (TJ2 if tenji else [])
    place.P3_FEATS = P3 + (TJ3 if tenji else [])


def run(p1col, tenji):
    setv(tenji)
    xx = x.assign(p1=x[p1col])
    tr, te = xx[~te_m], xx[te_m]
    m2, m3 = place.fit(tr); gc.collect()
    t = place.trifecta(te, m2, m3); del m2, m3; gc.collect()
    return t


def score(t, name):
    s = t.groupby(R)["prob"].transform("sum"); t = t.assign(prob=t["prob"] / s)
    hit = t.merge(act, on=R + ["a", "b", "c"])
    ll = -np.log(hit["prob"].clip(1e-6)).mean()
    print(name, ll, len(hit), round(time.time() - t0), flush=True)
    return t, ll


te = x[te_m]
fin = te[te["finish"].between(1, 3)].pivot_table(index=R, columns="finish", values="waku", aggfunc="first").dropna()
act = fin.reset_index().rename(columns={1.0: "a", 2.0: "b", 3.0: "c"})[R + ["a", "b", "c"]]
for k in "abc":
    act[k] = act[k].astype(int)
# A 今の本番
tA = run("p0", False)
r = te[R + ["waku", "p0", "pdir"]].assign(rat=lambda d: d["pdir"] / d["p0"])[R + ["waku", "rat"]]
for k, ex in (("a", 1.0), ("b", 0.5), ("c", 0.25)):
    tA = tA.merge(r.rename(columns={"waku": k, "rat": f"r{k}"}), on=R + [k])
    tA["prob"] *= tA[f"r{k}"] ** ex
tA, la = score(tA[R + ["a", "b", "c", "prob"]], "A")
tC, lc = score(run("pdir", False), "C")
tB, lb = score(run("pdir", True), "B")
# 2着の当たり方：1着艇が4〜6コースで、展示タイムが他艇より .07 以上抜けていたとき（t_dev で近似：レース平均との差 −.06 以下）
tj = te[R + ["waku", "t_dev"]]
rows = []
for nm, t in (("A 今", tA), ("B 展示入り", tB)):
    q = t.groupby(R + ["a", "b"])["prob"].sum().reset_index()
    q["q2"] = q["prob"] / q.groupby(R + ["a"])["prob"].transform("sum")
    q = q.merge(act[R + ["a"]].assign(win=1), on=R + ["a"]).merge(act[R + ["b"]].rename(columns={"b": "b_act"}), on=R)
    q = q.merge(tj.rename(columns={"waku": "a", "t_dev": "a_tdev"}), on=R + ["a"])
    q = q[(q["a"] >= 4)]
    q["抜け"] = np.where(q["a_tdev"] <= -0.06, "展示で抜けた", "それ以外")
    q["y"] = (q["b"] == q["b_act"]).astype(float)
    g = q.groupby(["a", "抜け", "b"]).agg(予想=("q2", "mean"), 実際=("y", "mean"), レース=("y", "size"))
    g.columns = [f"{nm}_{c}" for c in g.columns]
    rows.append(g)
tab = pd.concat(rows, axis=1).drop(columns=["B 展示入り_実際", "B 展示入り_レース"])
tab = tab.reset_index()
tab = tab[tab["抜け"] == "展示で抜けた"].drop(columns="抜け").rename(columns={"a": "1着の枠", "b": "2着の枠", "A 今_実際": "実際", "A 今_レース": "レース", "A 今_予想": "今の予想", "B 展示入り_予想": "展示入りの予想"})
out = ["# 展示×2・3着を本番と同じ形で確かめる（2026-12-12、本番には未使用）", "",
       "学習 2023-01〜2025-06、検証 2025-07〜。1着率は p0＝朝の勝ちモデル、pdir＝締切前の直前モデル（どちらも自分を見ない期間で出した値）。", "",
       f"- 3連単 logloss：A 今の本番（朝の2・3着モデル＋締切前の比を掛ける）{la:.4f}",
       f"- C 2・3着モデルに締切前の1着率を入れる {lc:.4f}（{(lc/la-1)*100:+.2f}%）",
       f"- B ＝C＋展示タイムの差 {lb:.4f}（{(lb/la-1)*100:+.2f}%）", "",
       "## 1着が4〜6号艇で、その艇の展示タイムがレース平均より .06 以上速かったときの2着", "",
       tab.round(3).to_markdown(index=False), ""]
open("reports/place_tenji2.md", "w").write("\n".join(out)); print("\n".join(out)); print("done", round(time.time() - t0))
