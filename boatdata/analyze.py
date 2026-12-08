"""収集データの基礎分析（場別傾向・1マークの形・選手のクセ・単純ルールの回収率）.

使い方: python -m boatdata.analyze  → reports/basic.md を出力
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "reports"

JCD = {1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖", 7: "蒲郡", 8: "常滑",
       9: "津", 10: "三国", 11: "びわこ", 12: "住之江", 13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島",
       17: "宮島", 18: "徳山", 19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村"}
KIM = {1: "逃げ", 2: "差し", 3: "まくり", 4: "まくり差し", 5: "抜き", 6: "恵まれ"}


def load(table: str) -> pd.DataFrame:
    fs = sorted((DATA / table).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def base():
    r, e, p = load("races"), load("entries"), load("payouts")
    r = r[r["weather"].notna()]  # 成績がある（中止でない）レース
    e = e.merge(r[["date", "jcd", "rno", "kimarite", "wind", "wind_dir", "wave"]], on=["date", "jcd", "rno"])
    return r, e, p


def pct(x):
    return f"{x*100:.1f}%"


def venue_course(e: pd.DataFrame) -> pd.DataFrame:
    """場×進入コース別の1着率."""
    v = e[e["course"].between(1, 6)].copy()
    v["win"] = v["finish"] == 1
    t = v.pivot_table(index="jcd", columns="course", values="win", aggfunc="mean")
    t.index = t.index.map(JCD)
    return t.sort_values(1, ascending=False)


def venue_kimarite(r: pd.DataFrame) -> pd.DataFrame:
    t = r.groupby("jcd")["kimarite"].value_counts(normalize=True).unstack().fillna(0)
    t = t.rename(columns=KIM)
    t.index = t.index.map(JCD)
    return t


def wind_effect(e: pd.DataFrame) -> pd.DataFrame:
    """場ごとに、風速帯×風向き別の 1コース1着率（各場で風向きの意味は一定）."""
    v = e[e["course"] == 1].copy()
    v["win"] = v["finish"] == 1
    v["wband"] = pd.cut(v["wind"].astype(float), [-1, 2, 4, 6, 99], labels=["0-2m", "3-4m", "5-6m", "7m+"])
    t = v.groupby(["jcd", "wband"], observed=True)["win"].agg(["mean", "size"])
    return t


def st_kimarite(e: pd.DataFrame) -> pd.DataFrame:
    """1コースと2・3コースのST差 → 1コースが負ける形（差され/まくられ）."""
    s = e[e["course"].between(1, 4)].pivot_table(index=["date", "jcd", "rno"], columns="course", values="st")
    w = e[e["finish"] == 1][["date", "jcd", "rno", "course"]].set_index(["date", "jcd", "rno"])["course"]
    k = e.drop_duplicates(["date", "jcd", "rno"]).set_index(["date", "jcd", "rno"])["kimarite"]
    d = s.join(w.rename("win_course")).join(k)
    d["gap2"] = (d[1] - d[2]).round(2)      # 正 = 1コースが2コースより遅い
    d["gap_out"] = (d[1] - d[[3, 4]].min(axis=1)).round(2)
    d["band"] = pd.cut(d["gap_out"], [-1, -0.05, 0, 0.05, 0.1, 1],
                       labels=["1コースが0.05以上早い", "〜同等", "外が0.01-0.05早い", "外が0.06-0.10早い", "外が0.11以上早い"])
    t = d.groupby("band", observed=True).agg(
        n=("win_course", "size"),
        nige=("win_course", lambda x: (x == 1).mean()),
        makuri=("kimarite", lambda x: x.isin([3, 4]).mean()))
    return t


def racer_habits(e: pd.DataFrame, min_n: int = 60) -> pd.DataFrame:
    """選手のクセ: 前づけ率（枠より内のコースに入った割合）, 平均ST, F回数, 1コース逃げ率, 4カドからの攻め方."""
    g = e[e["course"].notna()].copy()
    g["inside"] = g["course"] < g["waku"]
    agg = g.groupby("toban").agg(
        n=("waku", "size"), maezuke=("inside", "mean"), st=("st", lambda x: x[x > 0].mean()),
        f=("st_flag", lambda x: (x == "F").sum()))
    c1 = g[g["course"] == 1].groupby("toban")["finish"].apply(lambda x: (x == 1).mean()).rename("nige")
    c4 = g[(g["course"] == 4) & (g["finish"] == 1)].groupby("toban")["kimarite"].agg(
        makuri=lambda x: (x == 3).mean(), makurizashi=lambda x: (x == 4).mean(), n4win="size")
    out = agg.join(c1).join(c4)
    return out[out["n"] >= min_n]


def simple_rules_roi(e: pd.DataFrame, p: pd.DataFrame) -> pd.DataFrame:
    """オッズを使わない単純ルールの回収率（場別）: 1コース頭の3連単を全通り/1-2-流し など.

    払戻は的中した組の分だけ分かれば計算できる（買った点数×100円 に対する払戻合計）。
    進入は本番コース=結果からしか分からないので、ここでは枠番ベースで計算する（事前に分かる情報のみ）。
    """
    t3 = p[p["bet"] == 6][["date", "jcd", "rno", "combo", "payout"]]
    t3 = t3.drop_duplicates(["date", "jcd", "rno"])
    races = e[["date", "jcd", "rno"]].drop_duplicates()
    t3 = races.merge(t3, how="left")
    f = t3["combo"].astype(str).replace({"nan": "0-0-0"}).fillna("0-0-0").str.split("-", expand=True).astype(int)
    rules = {
        "1-全-全（20点）": (lambda a, b, c: a == 1, 20),
        "1-2-全（4点）": (lambda a, b, c: (a == 1) & (b == 2), 4),
        "1-23-234（6点）": (lambda a, b, c: (a == 1) & b.isin([2, 3]) & c.isin([2, 3, 4]), 6),
    }
    rows = []
    for name, (fn, pts) in rules.items():
        hit = fn(f[0], f[1], f[2])
        ret = np.where(hit, t3["payout"].fillna(0), 0)
        df = pd.DataFrame({"jcd": t3["jcd"], "ret": ret})
        g = df.groupby("jcd")["ret"].agg(["sum", "size"])
        g["roi"] = g["sum"] / (g["size"] * pts * 100)
        g["rule"] = name
        rows.append(g)
    out = pd.concat(rows).reset_index()
    out["jcd"] = out["jcd"].map(JCD)
    return out.pivot_table(index="jcd", columns="rule", values="roi")


def main():
    OUT.mkdir(exist_ok=True)
    r, e, p = base()
    lines = [f"# 基礎分析レポート\n\n対象: {r['date'].min():%Y-%m-%d}〜{r['date'].max():%Y-%m-%d} / "
             f"{len(r):,} レース\n"]
    lines += ["## 場×コース別 1着率\n", venue_course(e).map(pct).to_markdown(), "\n"]
    lines += ["## 場別 決まり手の割合\n", venue_kimarite(r).map(pct).to_markdown(), "\n"]
    lines += ["## スタート差と1コースの負け方\n", st_kimarite(e).to_markdown(floatfmt=".3f"), "\n"]
    roi = simple_rules_roi(e, p)
    lines += ["## オッズを使わない単純ルールの回収率（場別・枠番ベース）\n", roi.map(pct).to_markdown(), "\n"]
    rh = racer_habits(e)
    lines += ["## 前づけ率が高い選手 TOP15\n",
              rh.sort_values("maezuke", ascending=False).head(15).to_markdown(floatfmt=".3f"), "\n"]
    (OUT / "basic.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
