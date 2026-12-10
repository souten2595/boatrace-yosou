"""オッズの使い方（市場比の除外・組ごとの下落見込み）を外したときの比較. python tools/sim_oddsuse.py 20261209"""
import sys; sys.path.insert(0,"tools"); sys.path.insert(0,".")
import sim_nonfav
from boatdata import picks, review
races=sim_nonfav.load(sys.argv[1]); res=review.results(sys.argv[1])
def run(name, ratio, dropfn):
    picks.MKT_RATIO_MAX=ratio
    n=h=sp=bk=0
    for r in races:
        cands=[("3連単",c,pr,od,pr*od*dropfn(pr,od)) for c,pr,od,_ in r["cands"]]
        old=picks.drop; picks.drop=dropfn
        picks.plan_message(cands,r["p"],skips=picks.head_skips(r["p"],r["mk"],r["cn"]))
        picks.drop=old
        x=picks.LAST.get("rel"); rr=res.get(r["key"])
        if not x or not rr: continue
        st=[s for _,_,s in x["sel"]]; w=next((s*rr["tp"] for c,_,s in x["sel"] if c==rr["t"]),0)
        n+=1; sp+=sum(st); bk+=w; h+=w>0
    print(f"{name}: {n}レース 的中{h} 回収率{bk/max(sp,1):.0%}")
A=picks.drop; flat=lambda pr,o:0.9
run("今（市場比1.8で除外＋案A）",1.8,A)
run("市場比の除外なし＋案A",99,A)
run("市場比1.8＋一律0.90",1.8,flat)
run("どちらもなし（オッズは期待値だけ）",99,flat)
