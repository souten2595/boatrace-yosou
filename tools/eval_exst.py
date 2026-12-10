"""展示STと本番STの関係（途中経過。2026-12-11 うちはたさん依頼。本番は変えない）.
展示データ（夜間収集 data/backfill/before ＋ 当日記録 data/live/before）と本番のST（entries・data/results）をつなぐ。
普段のST＝その選手の直近40走の平均（F除く、その日より前）。  python tools/eval_exst.py → reports/exst.md"""
import sys, glob
sys.path.insert(0, ".")
import numpy as np, pandas as pd  # noqa: E401
from boatdata.analyze import load
R = ["date", "jcd", "rno"]
fs = sorted(glob.glob("data/backfill/before/*.parquet")) + sorted(glob.glob("data/live/before/*/*.parquet"))
b = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
b["date"] = pd.to_datetime(b["date"]); b["jcd"] = b["jcd"].astype(int); b["rno"] = b["rno"].astype(int)
b = b.drop_duplicates(R, keep="last")
ex = pd.concat([b[R].assign(waku=w, ex_st=pd.to_numeric(b[f"ex_st{w}"], errors="coerce"),
                            ex_course=pd.to_numeric(b[f"ex_course{w}"], errors="coerce")) for w in range(1, 7)])
e = load("entries")[R + ["waku", "toban", "course", "st", "st_flag"]].copy()
e["date"] = pd.to_datetime(e["date"]); e["jcd"] = e["jcd"].astype(int)
for f in sorted(glob.glob("data/results/*/*.parquet")):
    r = pd.read_parquet(f); r["date"] = pd.to_datetime(r["date"]); hd = r["date"].iloc[0].strftime("%Y%m%d")
    if (e["date"] == r["date"].iloc[0]).any():
        continue
    pg = pd.read_parquet(f"data/program/{hd}.parquet")[R + ["waku", "toban"]]
    pg["date"] = pd.to_datetime(pg["date"]); pg["jcd"] = pg["jcd"].astype(int)
    rr = pd.concat([r[R].assign(waku=w, course=r[f"course{w}"], st=r[f"st{w}"], st_flag="") for w in range(1, 7)])
    e = pd.concat([e, rr.merge(pg, on=R + ["waku"], how="left")], ignore_index=True)
e["stv"] = e["st"].where((e["st"] > 0) & (e["st_flag"].astype(str) != "F"))
e = e.sort_values(["toban", "date", "rno"])
e["usual"] = e.groupby("toban")["stv"].transform(lambda s: s.shift(1).rolling(40, min_periods=10).mean())
d = ex.merge(e, on=R + ["waku"], how="inner").dropna(subset=["ex_st", "stv", "usual"])
d = d[(d["ex_st"] > 0)]
out = ["# 展示STと本番STの関係（途中経過、2026-12-11、本番には未使用）", "",
       f"対象：{d['date'].min():%m/%d}〜{d['date'].max():%m/%d}の{d.groupby(R).ngroups}レース・{len(d)}艇（展示Fと本番Fは除く）。**まだ判断できる量ではない**。", ""]
mae = lambda p: (d["stv"] - p).abs().mean()  # noqa: E731
best = min(((w, mae(w * d["ex_st"] + (1 - w) * d["usual"])) for w in np.arange(0, 1.01, 0.1)), key=lambda t: t[1])
out += ["## 本番STをどれだけ当てられるか（本番とのずれの平均、秒）", "",
        f"- 普段のSTだけ：{mae(d['usual']):.4f}", f"- 展示STだけ：{mae(d['ex_st']):.4f}",
        f"- 一番よい混ぜ方：展示{best[0]:.1f}＋普段{1-best[0]:.1f} → {best[1]:.4f}",
        f"- 展示と本番の相関 {d[['ex_st','stv']].corr().iloc[0,1]:.2f}、普段と本番の相関 {d[['usual','stv']].corr().iloc[0,1]:.2f}",
        f"- 平均：展示 {d['ex_st'].mean():.3f}・本番 {d['stv'].mean():.3f}・普段 {d['usual'].mean():.3f}", ""]
d["展示−普段"] = pd.cut(d["ex_st"] - d["usual"], [-1, -0.06, -0.02, 0.02, 0.06, 1],
                      labels=["かなり速い(−.06以下)", "速い", "普段どおり(±.02)", "遅い", "かなり遅い(＋.06以上)"])
t = d.groupby("展示−普段", observed=True).agg(艇=("stv", "size"), 本番マイナス普段=("stv", lambda s: (s - d.loc[s.index, "usual"]).mean()),
                                         本番が普段より05以上遅い率=("stv", lambda s: ((s - d.loc[s.index, "usual"]) >= 0.05).mean()))
out += ["## 展示が普段より速い／遅いとき、本番はどうなったか", "", t.round(3).to_markdown(), ""]
# 1号艇の遅れ（本番で2コースより.05以上遅い）を展示の差で読めるか
p = d.pivot_table(index=R, columns="course", values=["stv", "ex_st", "usual"])
q = pd.DataFrame({"ex_gap": p[("ex_st", 1)] - p[("ex_st", 2)], "us_gap": p[("usual", 1)] - p[("usual", 2)],
                  "late": (p[("stv", 1)] - p[("stv", 2)]) >= 0.05}).dropna()
q["展示の差(1−2コース)"] = pd.cut(q["ex_gap"], [-1, -0.03, 0.03, 0.08, 1], labels=["1が速い", "ほぼ同じ", "1がやや遅い", "1が.08以上遅い"])
t2 = q.groupby("展示の差(1−2コース)", observed=True).agg(レース=("late", "size"), 本番で1が遅れた率=("late", "mean"))
out += ["## 展示で1コースが2コースより遅いとき、本番でも遅れたか（本番で.05以上遅れ）", "", t2.round(3).to_markdown(),
        "", f"全体の遅れ率 {q['late'].mean():.3f}（{len(q)}レース）", ""]
n = d.groupby("toban").size()
out += [f"## 選手ごとのクセを見るには", "", f"1人あたりの件数：中央値{int(n.median())}件、最大{int(n.max())}件。選手ごとに見るには1人20〜30件以上ほしいので、まだ足りない。", ""]
open("reports/exst.md", "w").write("\n".join(out)); print("\n".join(out))
