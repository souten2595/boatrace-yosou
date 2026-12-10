"""ある日を「今の買い条件だったらどうなったか」で振り返る（記録した直前情報・締切7分前のオッズを使う）.

  python tools/sim_day.py 20261209            # 結果は公式の成績データ（翌朝以降）
  python tools/sim_day.py 20261209 --web      # 結果を公式の結果ページから取る（当日の夜）

締切前の予想と同じ手順（直前モデル→3連単120通りの確率→買い条件）を、記録データでやり直す。
記録が無いレース（直前情報・オッズを取り損ねたレース）は対象外。
"""
import glob
import json
import sys
from itertools import permutations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from boatdata import picks, review  # noqa: E402
from boatdata.picks import JCD  # noqa: E402


def main(hd: str, web: bool):
    day = f"{hd[:4]}-{hd[4:6]}-{hd[6:]}"
    js = json.loads((ROOT / "data" / "picks" / f"{hd}.json").read_text())
    races = {(r["jcd"], r["rno"]): dict(r, target=None) for r in js.get("all", [])}
    races.update({(r["jcd"], r["rno"]): r for r in js["races"]})
    rd = lambda k: pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / f"data/live/{k}/{day[:7]}/{day}_*.parquet")))  # noqa: E731
    b = rd("before"); b = b[b["phase"] == "pre"].drop_duplicates(["jcd", "rno"], keep="last")
    o = rd("odds"); o = o[o["phase"] == "pre"].drop_duplicates(["jcd", "rno"], keep="last")
    bmap = {(int(x["jcd"]), int(x["rno"])): {k: (None if pd.isna(v) else v) for k, v in x.items()} for _, x in b.iterrows()}
    try:
        picks.setup_direct(hd)
    except Exception as e:  # noqa: BLE001
        print("direct model setup failed:", e)
    buys = []
    for _, row in o.iterrows():
        key = (int(row["jcd"]), int(row["rno"]))
        r, before = races.get(key), bmap.get(key)
        if not r or not before:
            continue
        p0 = {int(k): v for k, v in r["p"].items()}
        p, _ = picks.adjust(p0, before)
        pd_ = picks.direct_p(*key, before)
        if pd_:
            s = sum(pd_.get(w, 0.0) for w in p0) or 1
            p = {w: pd_.get(w, 0.0) / s for w in p0}
        tt = picks.tri_table(r, p0, p)
        tgt = r.get("target")
        cands = []
        for a, bb, c in permutations(range(1, 7), 3):
            if tgt and tgt not in (a, bb):
                continue
            od = row.get(f"t{a}-{bb}-{c}")
            if od and od == od:
                pr = tt.get((a, bb, c), 0.0)
                cands.append(("3連単", f"{a}-{bb}-{c}", pr, float(od), pr * float(od) * picks.drop(pr, float(od))))
        od = {k: float(v) for k, v in row.items() if str(k).startswith('t') and v == v and v}
        picks.plan_message(cands, p, skips=picks.head_skips(p, picks.market_head(od), picks.course_n(*key)))
        x = picks.LAST.get("rel")
        if x:
            buys.append((key, r, x))
    res = review.results_web(hd, [k for k, _, _ in buys]) if web else review.results(hd)
    spent = back = hit = 0
    print(f"記録のあるレース {len(o)}、買い {len(buys)}")
    for key, r, x in sorted(buys, key=lambda z: z[1]["deadline"]):
        st = [s for _, _, s in x["sel"]]
        rr = res.get(key, {})
        win = next((s * rr["tp"] for c, _, s in x["sel"] if c == rr.get("t")), 0) if rr else 0
        spent += sum(st); back += int(win); hit += win > 0
        mark = "◎" if win else ("×" if rr else "？")
        print(f"{r['deadline']} {JCD[key[0]]}{key[1]}R {mark} 的中率{x['hit']:.0%} 期待値{x.get('ev', 0):.2f} "
              f"結果{rr.get('t', '?')} 払戻{int(win):,}円 / {sum(st):,}円  買い目 {' '.join(c for c, _, _ in x['sel'])}")
    print(f"\n合計：{len(buys)}レース・的中{hit}・掛け金{spent:,}円・払戻{back:,}円・回収率{back / max(spent, 1):.0%}")


if __name__ == "__main__":
    main(sys.argv[1], "--web" in sys.argv)
