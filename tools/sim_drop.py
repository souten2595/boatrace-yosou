"""オッズ下落の見込み方・人気の組の除外を変えたら、買い目と成績がどう変わるか（記録データで試算）.

  python tools/sim_drop.py 20261209
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from boatdata import picks, review  # noqa: E402
from boatdata.picks import JCD  # noqa: E402
import sim_nonfav  # noqa: E402

_plan = picks.plan


def run(races, res, name, drop_fn, min_odds=0.0, syn_min=0.0, show=False):
    picks.DROP = 1.0                      # 下落は組ごとにオッズ側へ入れる
    def plan(*a, **k):
        x = _plan(*a, **k)
        return x if x and x["syn"] >= syn_min else None
    picks.plan = plan
    spent = back = n = hit = 0; pops = []; lines = []
    for r in races:
        rr = res.get(r["key"])
        cands = []
        for c, pr, od, _ in r["cands"]:
            if od < min_odds:
                continue
            oa = od * drop_fn(pr * od)
            cands.append(("3連単", c, pr, oa, pr * oa))
        picks.plan_message(cands, r["p"], skips=picks.head_skips(r["p"], r["mk"], r["cn"]))
        x = picks.LAST.get("rel")
        if not x or not rr:
            continue
        sel = x["sel"]; st = [s for _, _, s in sel]
        odm = {c: od for c, _, od, _ in r["cands"]}
        win = next((s * rr["tp"] for c, _, s in sel if c == rr.get("t")), 0)
        spent += sum(st); back += win; n += 1; hit += win > 0
        pops += [odm[c] for c, _, _ in sel]
        lines.append(f"{JCD[r['key'][0]]}{r['key'][1]}R {'◎' if win else '×'} 結果{rr['t']}({rr['tp']*100:,.0f}円) 払戻{int(win):,}/{sum(st):,} "
                     f"買い目 {' '.join(c for c, _, _ in sel)}")
    picks.plan = _plan
    pops.sort()
    med = pops[len(pops) // 2] if pops else 0
    print(f"{name}: {n}レース 的中{hit} 掛け金{spent:,} 払戻{int(back):,} 回収率{back / max(spent, 1):.0%} 買い目のオッズ中央値{med:.1f}倍")
    if show:
        print("  " + "\n  ".join(lines))


if __name__ == "__main__":
    hd = sys.argv[1]
    races = sim_nonfav.load(hd)
    res = review.results(hd)
    V = [("今（一律0.90）", lambda e: 0.90, {}),
         ("組ごと 0.82×期待値^-0.38", lambda e: 0.82 * max(e, 0.3) ** -0.38, {}),
         ("組ごと 0.90×期待値^-0.20", lambda e: 0.90 * max(e, 0.3) ** -0.20, {}),
         ("今＋7分前10倍未満の組を除く", lambda e: 0.90, dict(min_odds=10)),
         ("今＋7分前15倍未満の組を除く", lambda e: 0.90, dict(min_odds=15)),
         ("今＋合成オッズ1.5倍以上", lambda e: 0.90, dict(syn_min=1.5 / 0.9)),
         ("今＋合成オッズ2倍以上", lambda e: 0.90, dict(syn_min=2 / 0.9)),
         ("組ごと0.82×^-0.38＋10倍未満除く", lambda e: 0.82 * max(e, 0.3) ** -0.38, dict(min_odds=10)),
         ]
    for name, f, kw in V:
        run(races, res, name, f, show="-v" in sys.argv, **kw)
