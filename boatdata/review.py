"""毎朝の答え合わせ（前日分）.

1. 締切前の判断の成績：今の条件・緩和した条件それぞれで「買い」だったレースを、実際の配当で集計
2. オッズの下がり幅：締切7分前（pre）・締切直前（last）に記録したオッズと、確定配当を比べる（的中した組で）
結果は data/review/daily/<日付>.json に保存し、Discord に短くまとめて送る。これまでの累計も出す。

  python -m boatdata.review            # 前日分
  python -m boatdata.review 20261209   # 日付指定
"""
from __future__ import annotations

import glob
import json
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

from . import live
from .analyze import JCD, load
from .notify import send

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "review" / "daily"
BUCKETS = [(0, 10, "〜10倍"), (10, 30, "10〜30倍"), (30, 100, "30〜100倍"), (100, 1e9, "100倍〜")]


def results(d: str) -> dict:
    """(jcd, rno) → {"t": 3連単の組, "tp": 配当/100, "f": 3連複の組（小さい順）, "fp": 配当/100}."""
    p = load("payouts")
    p = p[pd.to_datetime(p["date"]).dt.strftime("%Y%m%d") == d]
    out = {}
    for _, x in p[p["bet"].isin([6, 7])].iterrows():
        k = (int(x["jcd"]), int(x["rno"]))
        o = out.setdefault(k, {})
        c = str(x["combo"])
        if int(x["bet"]) == 6:
            o.setdefault("t", c); o.setdefault("tp", x["payout"] / 100)
        else:
            c = "=".join(sorted(c.replace("=", "-").split("-")))
            o.setdefault("f", c); o.setdefault("fp", x["payout"] / 100)
    return out


def score(plan: dict | None, res: dict | None) -> tuple[int, int]:
    """(購入額, 払戻額)."""
    if not plan or not res:
        return 0, 0
    spent, back = 0, 0
    for c, _, stake in plan["sel"]:
        spent += stake
        if plan["kind"] == "3連単" and c == res.get("t"):
            back += int(stake * res["tp"])
        if plan["kind"] == "3連複" and "=".join(sorted(c.split("="))) == res.get("f"):
            back += int(stake * res["fp"])
    return spent, back


def drops(d: str, res: dict) -> list[dict]:
    rows = []
    fs = glob.glob(str(ROOT / "data" / "live" / "odds" / f"{d[:4]}-{d[4:6]}" / f"{d[:4]}-{d[4:6]}-{d[6:]}_*.parquet"))
    if not fs:
        return rows
    o = pd.concat([pd.read_parquet(f) for f in fs])
    for (j, r, ph), g in o.groupby(["jcd", "rno", "phase"]):
        x = res.get((int(j), int(r)))
        if not x:
            continue
        g = g.iloc[-1]
        for key, fin, kind in ((f"t{x.get('t')}", x.get("tp"), "3連単"), (f"f{x.get('f')}", x.get("fp"), "3連複")):
            v = g.get(key)
            if v is not None and v == v and fin:
                rows.append({"jcd": int(j), "rno": int(r), "phase": ph, "kind": kind,
                             "rec": float(v), "final": float(fin), "ratio": float(fin) / float(v)})
    return rows


def run(d: str):
    res = results(d)
    if not res:
        print("配当データがまだありません", d)
        return
    logs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "review" / "picks" / f"{d}_*.json"))):
        logs += json.loads(Path(f).read_text())
    summ = {"date": d}
    for rule in ("cur", "rel"):
        sp = bk = n = hit = 0
        races = []
        for x in logs:
            s, b = score(x.get(rule), res.get((x["jcd"], x["rno"])))
            if s:
                n += 1; sp += s; bk += b; hit += b > 0
                races.append(f"{JCD[x['jcd']]}{x['rno']}R {'◎' if b else '×'} {b:,}円")
        summ[rule] = {"races": n, "hit": hit, "spent": sp, "back": bk, "list": races}
    dr = drops(d, res)
    summ["drops"] = dr
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{d}.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1))
    send(message(d, summ))


def message(d: str, s: dict) -> str:
    L = [f"📊 **{d[4:6]}/{d[6:]}の答え合わせ**（締切前の判断を実際の配当で）"]
    for rule, name in (("cur", "今の条件（33%・合成4倍）"), ("rel", "緩和した条件（25%〜・的中率×合成1.22）")):
        x = s[rule]
        roi = f"{x['back'] / x['spent'] * 100:.0f}%" if x["spent"] else "-"
        L.append(f"・{name}：{x['races']}レース、的中{x['hit']}、回収率 **{roi}**（{x['spent']:,}円→{x['back']:,}円）")
    # これまでの累計
    tot = {"cur": [0, 0, 0], "rel": [0, 0, 0]}
    alldr = []
    for f in sorted(OUT.glob("*.json")):
        y = json.loads(f.read_text())
        for rule in tot:
            tot[rule][0] += y[rule]["races"]; tot[rule][1] += y[rule]["spent"]; tot[rule][2] += y[rule]["back"]
        alldr += y.get("drops", [])
    L.append("")
    L.append("**これまでの累計**")
    for rule, name in (("cur", "今の条件"), ("rel", "緩和")):
        n, sp, bk = tot[rule]
        L.append(f"・{name}：{n}レース、回収率 {bk / sp * 100:.0f}%" if sp else f"・{name}：まだ買いなし")
    if alldr:
        df = pd.DataFrame(alldr)
        df = df[df["phase"] == "pre"]
        if len(df):
            L.append("")
            L.append("**締切7分前→確定のオッズの変化**（的中した組、累計。1.00より小さいほど下がった）")
            for lo, hi, name in BUCKETS:
                g = df[(df["rec"] >= lo) & (df["rec"] < hi)]
                if len(g):
                    L.append(f"・{name}：だいたい {g["ratio"].median():.2f}倍（{len(g)}件）")
    return "\n".join(L)


if __name__ == "__main__":
    day = sys.argv[1] if len(sys.argv) > 1 else (live.now() - timedelta(days=1)).strftime("%Y%m%d")
    run(day)
