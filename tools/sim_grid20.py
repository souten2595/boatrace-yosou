"""20点までで条件（最低オッズ・的中率の目安・期待値の基準・点数）を総当たりする試算. python tools/sim_grid20.py 20261209"""
import sys, itertools; sys.path.insert(0,"tools"); sys.path.insert(0,".")
import sim_nonfav, pandas as pd
from boatdata import picks, review
races=sim_nonfav.load(sys.argv[1]); res=review.results(sys.argv[1])
rows=[]
for mo,tg,evmin,mx in itertools.product((0,5,10,15,20,30,50),(0.10,0.15,0.20,0.25,0.30,0.40),(0,1.0,1.1,1.2,1.3,1.5),(5,10,20)):
    n=h=sp=bk=0; wins=[]
    for r in races:
        pool=sorted([x for x in r["cands"] if x[2]>=mo and x[1]>=0.005],key=lambda x:-x[1])
        sel,hit=[],0.0
        for x in pool:
            if hit>=tg or len(sel)>=mx: break
            sel.append(x); hit+=x[1]
        if not sel or hit<tg*0.95: continue
        st=picks._stakes([("3連単",c,pr,o,0) for c,pr,o,_ in sel])
        ev=sum(x[1]*s*x[2]*picks.drop(x[1],x[2]) for x,s in zip(sel,st))/sum(st)
        if ev<evmin: continue
        rr=res[r["key"]]; n+=1; sp+=sum(st)
        w=next((s*rr["tp"] for x,s in zip(sel,st) if x[0]==rr["t"]),0); bk+=w; h+=w>0
        if w: wins.append(w)
    top=max(wins) if wins else 0
    rows.append(dict(mo=mo,tg=tg,ev=evmin,mx=mx,n=n,h=h,sp=sp,roi=bk/max(sp,1),roi_x=(bk-top)/max(sp,1)))
df=pd.DataFrame(rows); df.to_csv("/tmp/grid20.csv",index=False)
print("条件数",len(df),"110%以上",(df.roi>=1.1).sum(),"一番大きい当たりを除いても110%以上",(df.roi_x>=1.1).sum())
d=df[df.n>=8]
print(d.sort_values("roi",ascending=False).head(10).to_string())
print("--- 最大の当たりを除いた回収率順")
print(d.sort_values("roi_x",ascending=False).head(10).to_string())
