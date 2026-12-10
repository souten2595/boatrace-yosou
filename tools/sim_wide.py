"""点数を広げる（11点以上）ときだけ予算を上げる案の試算（2026-12-10 オーナー案「広げる時だけ3,000円まで」）.

  python tools/sim_wide.py 20261209 20261210
今の本番（予算2,000円。11点以上は配分の均等が崩れる）と、11点以上のときだけ予算を上げる案を、
その日の記録（朝の予想・締切前の判断・7分前オッズ）と結果で比べる。本番は変えない。
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from boatdata import picks, review  # noqa: E402
import sim_nonfav  # noqa: E402

ORIG = picks._stakes
BASE = picks.BUDGET


def stakes_for(wide_budget):
    def f(sel):
        b = wide_budget if len(sel) > picks.OFFICIAL_MAX_N else BASE
        inv = [1 / o for _, _, _, o, _ in sel]
        tot = sum(inv)
        st = [max(100, int(round(b * x / tot / 100)) * 100) for x in inv]
        while sum(st) > b and max(st) > 100:
            i = st.index(max(st)); st[i] -= 100
        return st
    return f


def run(days, wide_budget):
    picks._stakes = stakes_for(wide_budget); picks.BUDGET = max(BASE, wide_budget)
    tot = dict(n=0, h=0, sp=0, bk=0, wide=0, wh=0)
    rows = []
    for hd in days:
        res = review.results(hd) or review.load_results(hd)
        for r in sim_nonfav.load(hd):
            if r["key"] not in res:
                continue
            cands = [("3連単", c, pr, od, pr * od * 0.90) for c, pr, od, _ in r["cands"]]
            picks.plan_message(cands, r["p"], skips=picks.head_skips(r["p"], r["mk"], r["cn"]))
            x = picks.LAST.get("rel")
            if not x:
                continue
            rr = res[r["key"]]
            st = [s for _, _, s in x["sel"]]
            w = next((s * rr["tp"] for (c, _, s) in x["sel"] if c == rr["t"]), 0)
            tot["n"] += 1; tot["sp"] += sum(st); tot["bk"] += w; tot["h"] += w > 0
            if len(st) > picks.OFFICIAL_MAX_N:
                tot["wide"] += 1; tot["wh"] += w > 0
                rows.append((r["key"], len(st), sum(st), int(w)))
    picks._stakes = ORIG; picks.BUDGET = BASE
    return tot, rows


days = sys.argv[1:]
for nm, b in (("今の本番（予算2,000円）", 2000), ("11点以上は2,500円まで", 2500), ("11点以上は3,000円まで", 3000)):
    t, rows = run(days, b)
    print(f"■ {nm}: {t['n']}レース 的中{t['h']} 掛け金{t['sp']:,} 払戻{int(t['bk']):,} 回収率{t['bk']/max(t['sp'],1):.0%}"
          f"（うち11点以上 {t['wide']}レース 的中{t['wh']}）")
    for k, n, sp, w in rows:
        print(f"    {k} {n}点 {sp:,}円 払戻{w:,}")
