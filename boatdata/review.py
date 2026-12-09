"""毎朝の答え合わせ（前日分）.

1. 締切前の判断の成績：今の条件（rel）・旧条件（cur、参考）それぞれで「買い」だったレースを、実際の配当で集計
2. オッズの下がり幅：締切7分前（pre）・締切直前（last）に記録したオッズと、確定配当を比べる（的中した組で）
結果は data/review/daily/<日付>.json に保存し、Discord に短くまとめて送る。これまでの累計も出す。

  python -m boatdata.review            # 前日分（夜に送っていれば Discord へは送らず、公式データで記録だけ更新）
  python -m boatdata.review 20261209   # 日付指定
  python -m boatdata.review tonight    # 当日の夜：買ったレースの結果ページから確定配当を取って送る
  python -m boatdata.review results 20261209   # その日の全レースの結果を data/results/ に保存（当夜の振り返り用）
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
SINCE = "20261210"   # 累計はこの日から（12/9 以前は予想ファクター整理前、2026-12-10 オーナー指定）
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


def results_web(d: str, keys) -> dict:
    """買ったレースだけ公式の結果ページから確定配当を取る（1ページずつ間隔をあける）."""
    import re
    out = {}
    for j, r in sorted(set(keys)):
        try:
            soup = live.get(f"{live.BASE}/raceresult?rno={r}&jcd={j:02d}&hd={d}")
        except Exception as e:  # noqa: BLE001
            print("result fetch failed", j, r, e); continue
        o = {}
        for tr in soup.select("tr"):
            t = live._n(tr.get_text(" "))
            m = re.match(r"(3連単|3連複)\s*(\d)\s*[-=]\s*(\d)\s*[-=]\s*(\d)\s*¥([\d,]+)", t)
            if not m or m.group(1) in o:
                continue
            a = [m.group(2), m.group(3), m.group(4)]
            pay = int(m.group(5).replace(",", "")) / 100
            if m.group(1) == "3連単":
                o["3連単"] = 1; o["t"] = "-".join(a); o["tp"] = pay
            else:
                o["3連複"] = 1; o["f"] = "=".join(sorted(a)); o["fp"] = pay
        o.pop("3連単", None); o.pop("3連複", None)
        if o:
            out[(j, r)] = o
    return out


RES_DIR = ROOT / "data" / "results"


def parse_result(soup) -> dict:
    """結果ページ1枚 → 着順・進入・ST・決まり手・3連単/3連複の配当（ページの文章は保存しない）."""
    import re
    sp = lambda t: re.sub(r"\s+", " ", live._n(t))  # noqa: E731
    o: dict = {}
    course = 0
    for tr in soup.select("tr"):
        t = sp(tr.get_text(" "))
        m = re.match(r"^(\S+) ([1-6]) (\d{4}) ", t)          # 着 枠 登番 …
        if m:
            f = m.group(1)
            o[f"fin{m.group(2)}"] = int(f) if f.isdigit() else None
            o[f"acc{m.group(2)}"] = None if f.isdigit() else f   # F・L・欠・転・落・沈・妨・エ・不 など
            continue
        m = re.match(r"^([1-6]) ([FL]?) ?(\.\d{2})", t)       # スタート情報：上から1コース
        if m and course < 6:
            course += 1
            w = m.group(2)
            o[f"course{m.group(1)}"] = course
            o[f"st{m.group(1)}"] = float(m.group(3)) * (-1 if w == "F" else 1)
            if w == "L":
                o[f"st{m.group(1)}"] = None
            continue
        m = re.match(r"^(3連単|3連複) (\d) ?[-=] ?(\d) ?[-=] ?(\d) ¥([\d,]+)", t)
        if m and m.group(1) not in o:
            a = [m.group(2), m.group(3), m.group(4)]
            pay = int(m.group(5).replace(",", "")) / 100   # 100円あたり（results・results_web と同じ）
            if m.group(1) == "3連単":
                o["3連単"] = 1; o["t"] = "-".join(a); o["tp"] = pay
            else:
                o["3連複"] = 1; o["f"] = "=".join(sorted(a)); o["fp"] = pay
    o.pop("3連単", None); o.pop("3連複", None)
    for tb in soup.select("table"):
        th = tb.find("th")
        if th and "決まり手" in th.get_text():
            td = tb.find("td")
            if td:
                o["kimarite"] = sp(td.get_text()) or None
    return o


def save_results_day(hd: str) -> int:
    """その日の全レースの結果を data/results/<年-月>/<日付>.parquet に1回だけ保存する（振り返りを当夜からできるように）."""
    p = RES_DIR / f"{hd[:4]}-{hd[4:6]}" / f"{hd}.parquet"
    if p.exists():
        return 0
    js = json.loads((ROOT / "data" / "picks" / f"{hd}.json").read_text())
    keys = sorted({(r["jcd"], r["rno"]) for r in js.get("all", []) + js.get("races", [])})
    rows = []
    for j, r in keys:
        try:
            o = parse_result(live.get(f"{live.BASE}/raceresult?rno={r}&jcd={j:02d}&hd={hd}"))
        except Exception as e:  # noqa: BLE001
            print("result fetch failed", j, r, e, flush=True); continue
        if o.get("t") or any(k.startswith("fin") for k in o):
            rows.append({"date": f"{hd[:4]}-{hd[4:6]}-{hd[6:]}", "jcd": j, "rno": r, **o})
    if rows:
        p.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(p, compression="zstd", index=False)
    print(f"results saved {len(rows)}/{len(keys)}", flush=True)
    return len(rows)


def load_results(hd: str) -> dict:
    """保存した当夜の結果（無ければ空）。(jcd, rno) → dict."""
    p = RES_DIR / f"{hd[:4]}-{hd[4:6]}" / f"{hd}.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    return {(int(x["jcd"]), int(x["rno"])): {k: (None if pd.isna(v) else v) for k, v in x.items()} for _, x in df.iterrows()}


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


def run(d: str, web: bool = False):
    logs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "review" / "picks" / f"{d}_*.json"))):
        logs += json.loads(Path(f).read_text())
    sent_tonight = (OUT / f"{d}.json").exists() and json.loads((OUT / f"{d}.json").read_text()).get("web")
    if web:
        keys = [(x["jcd"], x["rno"]) for x in logs if (x.get("cur") or x.get("rel"))]
        res = results_web(d, keys)
    else:
        res = results(d)
    if not res:
        print("配当データがまだありません", d)
        return
    summ = {"date": d, "web": web}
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
    if web or not sent_tonight:
        send(message(d, summ))


def message(d: str, s: dict) -> str:
    L = [f"📊 **{d[4:6]}/{d[6:]}の答え合わせ**（締切前の判断を実際の配当で）"]
    for rule, name in (("rel", "今の条件（的中率15%〜・期待値1.2・10点まで）"), ("cur", "旧条件（33%・合成4倍）・参考")):
        x = s[rule]
        roi = f"{x['back'] / x['spent'] * 100:.0f}%" if x["spent"] else "-"
        L.append(f"・{name}：{x['races']}レース、的中{x['hit']}、回収率 **{roi}**（{x['spent']:,}円→{x['back']:,}円）")
        if x.get("list"):
            L += ["　" + y for y in x["list"]]
    # これまでの累計
    tot = {"cur": [0, 0, 0], "rel": [0, 0, 0]}
    alldr = []
    for f in sorted(OUT.glob("*.json")):
        if f.stem < SINCE:
            continue
        y = json.loads(f.read_text())
        for rule in tot:
            tot[rule][0] += y[rule]["races"]; tot[rule][1] += y[rule]["spent"]; tot[rule][2] += y[rule]["back"]
        alldr += y.get("drops", [])
    L.append("")
    L.append(f"**これまでの累計**（{int(SINCE[4:6])}/{int(SINCE[6:])}から）")
    for rule, name in (("rel", "今の条件"), ("cur", "旧条件")):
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
    if len(sys.argv) > 1 and sys.argv[1] == "tonight":
        run(live.now().strftime("%Y%m%d"), web=True)
    elif len(sys.argv) > 1 and sys.argv[1] == "results":   # 全レースの結果を保存（当夜の振り返り用）
        save_results_day(sys.argv[2] if len(sys.argv) > 2 else live.now().strftime("%Y%m%d"))
    else:
        day = sys.argv[1] if len(sys.argv) > 1 else (live.now() - timedelta(days=1)).strftime("%Y%m%d")
        run(day)
