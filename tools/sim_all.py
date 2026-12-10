"""その日の記録で、これまでの試算（本番・案A・オッズの使い方・1号艇以外・20倍以上・20点まで）をまとめて出す.

  python tools/sim_all.py 20261210
結果は公式データ、無ければ当夜に保存した data/results を使う。
"""
import sys, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from boatdata import picks, review  # noqa: E402
import sim_nonfav  # noqa: E402

hd = sys.argv[1]
res = review.results(hd) or review.load_results(hd)
races = [r for r in sim_nonfav.load(hd) if r["key"] in res]
print(f"記録と結果がそろうレース {len(races)}")
FLAT = lambda pr, o: 0.90  # noqa: E731
A = lambda pr, o: 0.90 * max(pr * o, 0.3) ** -0.20  # noqa: E731


def pay(sel, st, rr):
    return next((s * rr["tp"] for c, s in zip(sel, st) if c == rr["t"]), 0)


def official(name, ratio, dropfn):
    picks.MKT_RATIO_MAX = ratio
    old = picks.drop; picks.drop = dropfn
    n = h = sp = bk = 0
    for r in races:
        cands = [("3連単", c, pr, od, pr * od * dropfn(pr, od)) for c, pr, od, _ in r["cands"]]
        picks.plan_message(cands, r["p"], skips=picks.head_skips(r["p"], r["mk"], r["cn"]))
        x = picks.LAST.get("rel")
        if not x:
            continue
        rr = res[r["key"]]; sel = [c for c, _, _ in x["sel"]]; st = [s for _, _, s in x["sel"]]
        w = pay(sel, st, rr); n += 1; sp += sum(st); bk += w; h += w > 0
    picks.drop = old; picks.MKT_RATIO_MAX = 1.8
    print(f"  {name}: {n}レース 的中{h} 掛け金{sp:,} 払戻{int(bk):,} 回収率{bk / max(sp, 1):.0%}")


def simple(mo, tg, evmin, mx, dropfn, heads=None):
    n = h = sp = bk = 0; wins = []
    for r in races:
        best = None
        for hd_ in (heads or [None]):
            pool = sorted([x for x in r["cands"] if x[2] >= mo and x[1] >= 0.005 and (hd_ is None or x[0][0] == str(hd_))], key=lambda x: -x[1])
            sel, hit = [], 0.0
            for x in pool:
                if hit >= tg or len(sel) >= mx:
                    break
                sel.append(x); hit += x[1]
            if not sel or hit < tg * 0.95:
                continue
            st = picks._stakes([("3連単", c, pr, o, 0) for c, pr, o, _ in sel])
            if sum(st) > picks._budget(len(st)):
                continue
            ev = sum(x[1] * s * x[2] * dropfn(x[1], x[2]) for x, s in zip(sel, st)) / sum(st)
            if ev >= evmin and (best is None or ev > best[0]):
                best = (ev, [x[0] for x in sel], st)
        if not best:
            continue
        w = pay(best[1], best[2], res[r["key"]]); n += 1; sp += sum(best[2]); bk += w; h += w > 0
        if w: wins.append(w)
    top = max(wins) if wins else 0
    return n, h, sp, bk, (bk - top) / max(sp, 1)


print("■ 本番のやり方と案A・オッズの使い方")
official("今の本番（市場比1.8・一律0.90）", 1.8, FLAT)
official("案A（組ごとの下落見込み）", 1.8, A)
official("市場比の除外なし", 99, FLAT)
official("オッズは期待値だけ（市場比なし・一律0.90）", 99, FLAT)

print("■ 1号艇以外の1着だけ（12/9で一番良かった：的中10%目安・期待値1.2・10点）")
for nm, f in (("一律", FLAT), ("案A", A)):
    n, h, sp, bk, rx = simple(0.01 and 0, 0.10, 1.2, 10, f, heads=[2, 3, 4, 5, 6])
    print(f"  {nm}: {n}レース 的中{h} 回収率{bk / max(sp, 1):.0%}")

print("■ 20倍以上の組だけ・的中20%・10点")
for evmin in (0, 1.0, 1.2):
    n, h, sp, bk, rx = simple(20, 0.20, evmin, 10, FLAT)
    print(f"  期待値{evmin}以上: {n}レース 的中{h} 回収率{bk / max(sp, 1):.0%}")

print("■ 12/9で良かった範囲（的中10〜15%目安・期待値1.0〜1.2・20点まで、案A込み）")
for tg, evmin in itertools.product((0.10, 0.15), (1.0, 1.1, 1.2)):
    n, h, sp, bk, rx = simple(0, tg, evmin, 20, A)
    print(f"  的中{tg:.0%}・期待値{evmin}: {n}レース 的中{h} 回収率{bk / max(sp, 1):.0%}（一番大きい当たりを除くと{rx:.0%}）")
