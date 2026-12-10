"""20倍以上の組だけで的中20%・10点まで を作ったときの試算（2026-12-10 オーナー案）."""
import sys; sys.path.insert(0,"tools"); sys.path.insert(0,".")
import sim_nonfav
from boatdata import picks, review
from boatdata.picks import JCD
for hd in [sys.argv[1],"20261210"]:
    races=sim_nonfav.load(hd)
    try: res=review.results(hd)
    except Exception: res={}
    for name,dfn in [("一律0.90",lambda pr,o:0.9),("案A",picks.drop)]:
      for evmin in (0.0,1.0,1.2):
        n=h=sp=bk=0; ls=[]
        for r in races:
            best=None
            pool=sorted([x for x in r["cands"] if x[2]>=20],key=lambda x:-x[1])
            sel,hit=[],0.0
            for x in pool:
                if hit>=0.20 or len(sel)>=10: break
                sel.append(x); hit+=x[1]
            if hit<0.20: continue
            st=picks._stakes([("3連単",c,pr,o,0) for c,pr,o,_ in sel])
            ev=sum(x[1]*s*x[2]*dfn(x[1],x[2]) for x,s in zip(sel,st))/sum(st)
            if ev<evmin: continue
            rr=res.get(r["key"]); n+=1; sp+=sum(st)
            if rr:
                w=next((s*rr["tp"] for x,s in zip(sel,st) if x[0]==rr["t"]),0); bk+=w; h+=w>0
            ls.append(f"{JCD[r['key'][0]]}{r['key'][1]}R {len(sel)}点 的中{hit:.0%} 期待値{ev:.2f}")
        print(hd,name,f"期待値{evmin}以上",f"{n}レース 的中{h} 掛け金{sp:,} 払戻{int(bk):,} 回収率{bk/max(sp,1):.0%}" if res else f"{n}レース（結果まだ）")
