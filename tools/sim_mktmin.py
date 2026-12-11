"""1着にする艇のクロの1着率が、市場の見立ての何倍以上なら買うか（下限）の試算（2026-12-11 うちはたさん「①は試算してから」。尼崎7Rの案）.
  python tools/sim_mktmin.py 20261209 20261210
今の本番（下限なし）と、下限 1.1／1.2／1.3／1.5 倍を、その日の記録（朝の予想・直前情報・7分前オッズ）と結果で比べる。本番は変えない。"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from boatdata import picks, review  # noqa: E402
import sim_nonfav  # noqa: E402

ORIG = picks.head_skips


def skips_with(th):
    def f(p, mk, cn):
        out = ORIG(p, mk, cn)
        if th and mk:
            for h, v in p.items():
                if h not in out and mk.get(h, 0) > 0 and v / mk[h] < th:
                    out[h] = f"{h}号艇はクロと市場の見立てが近い"
        return out
    return f


days = sys.argv[1:]
data = {hd: (review.results(hd) or review.load_results(hd), list(sim_nonfav.load(hd))) for hd in days}
for th in (None, 1.1, 1.2, 1.3, 1.5):
    picks.head_skips = skips_with(th)
    tot = dict(n=0, h=0, sp=0, bk=0); per = {}
    for hd, (res, rs) in data.items():
        d = dict(n=0, h=0, sp=0, bk=0)
        for r in rs:
            if r["key"] not in res:
                continue
            cands = [("3連単", c, pr, od, pr * od * 0.90) for c, pr, od, _ in r["cands"]]
            picks.plan_message(cands, r["p"], skips=picks.head_skips(r["p"], r["mk"], r["cn"]))
            x = picks.LAST.get("rel")
            if not x:
                continue
            rr = res[r["key"]]
            st = sum(s for _, _, s in x["sel"])
            w = next((s * rr["tp"] for (c, _, s) in x["sel"] if c == rr["t"]), 0)
            for t in (d, tot):
                t["n"] += 1; t["sp"] += st; t["bk"] += w; t["h"] += w > 0
        per[hd] = d
    nm = "今の本番（下限なし）" if th is None else f"市場の{th}倍以上だけ買う"
    print(f"■ {nm}: {tot['n']}レース 的中{tot['h']} 回収率{tot['bk']/max(tot['sp'],1):.0%}  "
          + " / ".join(f"{hd[4:6]}/{hd[6:]} {v['n']}R的中{v['h']} {v['bk']/max(v['sp'],1):.0%}" for hd, v in per.items()), flush=True)
picks.head_skips = ORIG
