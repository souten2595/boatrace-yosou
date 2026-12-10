"""クロの見立てと市場（オッズ）のズレの大きさごとの成績（クロ案c、2026-12-10 オーナー依頼。本番には入れない）.

記録したオッズ（締切7分前 pre）・朝の予想の3連単確率（data/picks の tri）・確定配当（payouts または data/results）が
そろう日を全部使う。ズレ＝クロの確率 ÷ 市場の確率（オッズの逆数を合計1に直したもの）。
 1. 3連単1点ずつ：ズレの帯ごとに、点数・クロの的中率・市場の的中率・実際の的中率・1点100円の回収率
 2. 1着：艇ごとのクロの1着率 ÷ 市場の1着率の帯ごとに、実際の1着率
朝の予想（直前情報なし）の確率で比べる。回収率は確定配当（7分前のオッズではない）。

  python tools/eval_gap.py     # 結果は reports/gap.md
"""
import glob
import json
import sys
from itertools import permutations
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from boatdata import place  # noqa: E402
from boatdata.analyze import load  # noqa: E402

ROOT = Path(".")
odds = pd.concat([pd.read_parquet(f) for f in glob.glob("data/live/odds/*/*.parquet")], ignore_index=True)
odds = odds[odds["phase"] == "pre"].sort_values("fetched").drop_duplicates(["date", "jcd", "rno"], keep="last")
odds["hd"] = pd.to_datetime(odds["date"]).dt.strftime("%Y%m%d")

pay = load("payouts")
pay = pay[pay["bet"] == 6].copy()
pay["hd"] = pd.to_datetime(pay["date"]).dt.strftime("%Y%m%d")
res = {(r.hd, int(r.jcd), int(r.rno)): (str(r.combo), float(r.payout)) for r in pay.drop_duplicates(["hd", "jcd", "rno"]).itertuples()}
for f in glob.glob("data/results/*/*.parquet"):        # 当夜に保存した結果（公式データが届く前の日）
    d = pd.read_parquet(f)
    hd = Path(f).stem
    for _, x in d.iterrows():
        c, p = x.get("t"), x.get("tp")          # 3連単の組と倍率（review.score と同じ）
        p = p * 100 if p == p and p else None
        if c and p and (hd, int(x["jcd"]), int(x["rno"])) not in res:
            res[(hd, int(x["jcd"]), int(x["rno"]))] = (str(c), float(p))

rows, heads = [], []
for f in sorted(glob.glob("data/picks/*.json")):
    js = json.loads(Path(f).read_text())
    hd = js["date"]
    for r in js.get("all", []):
        key = (hd, int(r["jcd"]), int(r["rno"]))
        if key not in res or not r.get("tri"):
            continue
        o = odds[(odds["hd"] == hd) & (odds["jcd"] == key[1]) & (odds["rno"] == key[2])]
        if o.empty:
            continue
        o = o.iloc[0]
        win, payout = res[key]
        tri = dict(zip(place.ORDER, (v / 1e5 for v in r["tri"])))
        od = {k: o.get(f"t{k[0]}-{k[1]}-{k[2]}") for k in place.ORDER}
        od = {k: float(v) for k, v in od.items() if v is not None and v == v and v > 0}
        if len(od) < 60:
            continue
        inv = {k: 1 / v for k, v in od.items()}
        s = sum(inv.values())
        for k, v in od.items():
            q = inv[k] / s
            rows.append({"hd": hd, "jcd": key[1], "rno": key[2], "a": k[0], "p": tri.get(k, 0), "q": q, "odds": v,
                         "y": int("-".join(map(str, k)) == win), "pay": payout})
        mh = {a: sum(inv[k] for k in od if k[0] == a) / s for a in range(1, 7)}
        ph = {a: sum(tri.get(k, 0) for k in place.ORDER if k[0] == a) for a in range(1, 7)}
        wa = int(win.split("-")[0])
        for a in range(1, 7):
            heads.append({"a": a, "p": ph[a], "q": mh[a], "y": int(a == wa)})

t = pd.DataFrame(rows)
h = pd.DataFrame(heads)
nr = t.groupby(["hd", "jcd", "rno"]).ngroups
days = sorted(t["hd"].unique())
BINS = [0, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0, 99]
t["gap"] = t["p"] / t["q"]
t["帯"] = pd.cut(t["gap"], BINS, right=False)
t["back"] = np.where(t["y"] == 1, t["pay"], 0)
g = t.groupby("帯", observed=True).agg(点数=("y", "size"), 当たり=("y", "sum"), クロ=("p", "mean"), 市場=("q", "mean"),
                                         実際=("y", "mean"), 払戻=("back", "sum"))
g["回収率"] = g["払戻"] / (g["点数"] * 100)
g = g.drop(columns="払戻")


def by_ev(lo):
    s = t[(t["p"] * t["odds"] >= lo) & (t["odds"] <= 200)]
    gg = s.groupby("帯", observed=True).agg(点数=("y", "size"), 当たり=("y", "sum"), 払戻=("back", "sum"))
    gg["回収率"] = gg["払戻"] / (gg["点数"] * 100)
    return gg.drop(columns="払戻")


h["帯"] = pd.cut(h["p"] / h["q"], [0, 0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.5, 99], right=False)
hg = h.groupby("帯", observed=True).agg(艇数=("y", "size"), クロ=("p", "mean"), 市場=("q", "mean"), 実際=("y", "mean"))
L = [f"# クロと市場のズレの大きさごとの成績（{pd.Timestamp.now():%Y-%m-%d}、本番には未使用）", "",
     f"対象：{', '.join(days)}（{nr}レース）。クロ＝朝の予想の確率（直前情報なし）、市場＝締切7分前のオッズから。回収率は確定配当で1点100円ずつ。",
     "ズレ＝クロの確率÷市場の確率（1より大きい＝クロのほうが高く見ている）。",
     f"**まだ判断できる量ではない**（{len(days)}日分。本番に入れるかは少なくとも2〜3週間分たまってから判断する、オーナー指定）。", "",
     "## 1. 3連単1点ずつ", "", g.round(4).to_markdown(), "",
     "## 2. 期待値（クロの確率×7分前オッズ）1.2以上・200倍以下の組だけ", "", by_ev(1.2).round(3).to_markdown(), "",
     "## 3. 1着（艇ごと）", "", hg.round(3).to_markdown(), ""]
Path("reports/gap.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
