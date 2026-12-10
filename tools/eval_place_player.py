"""選手ごとの残し方（本人）と他の艇への影響を2・3着モデルに足して効くかの検証（2026-12-10、reports/place_player.md）.
1コース（1号艇）が勝ったときの各コースの2・3着を、選手ごとに直近N走で数え、全国平均との差を件数で割り引いて特徴にする。
使い方: python tools/eval_place_player.py "$(cat specs.json)" out.json   specs = [[名前, {N, m, gate, rookie}, 列], ...]
"""
import sys, os
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from boatdata.analyze import load
R=["date","jcd","rno"]
def base_events():
    e=load("entries")[R+["toban","course","finish","age"]].copy()
    e["date"]=pd.to_datetime(e["date"]).astype("datetime64[s]")
    e["c"]=pd.to_numeric(e["course"],errors="coerce"); e["f"]=pd.to_numeric(e["finish"],errors="coerce")
    e=e[e.c.between(1,6)].copy(); e["c"]=e.c.astype(int)
    g=e[e.f.between(1,3)].pivot_table(index=R,columns="f",values="c",aggfunc="first")
    g.columns=["W","r2","r3"]; g=g.dropna().reset_index()
    e=e.merge(g,on=R,how="inner")
    e=e.sort_values(["toban","date","jcd","rno"]).reset_index(drop=True)
    return e
def counts(e, N):
    w1=(e.W==1).values
    cols={}
    for ck in range(1,7):
        b=(e.c.values==ck)&w1
        cols[f"n{ck}"]=b
        for j in range(2,7):
            cols[f"a{ck}{j}"]=b&(e.r2.values==j)
            cols[f"b{ck}{j}"]=b&(e.r3.values==j)
    M=pd.DataFrame({k:v.astype(np.int32) for k,v in cols.items()})
    C=M.groupby(e.toban.values).cumsum()
    if N:
        S=C.groupby(e.toban.values).shift(N).fillna(0).astype(np.int32)
        C=C-S
    C["toban"]=e.toban.values.astype("int64"); C["date"]=e.date.values
    return C
def nat(e, before):
    d=e[(e.date<before)&(e.W==1)].drop_duplicates(R)
    n=len(d); return {j:((d.r2==j).sum()/n,(d.r3==j).sum()/n) for j in range(2,7)}
import sys, time, gc, json
sys.path.insert(0, ".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata import place
t0=time.time(); R=place.RACE; SPLIT="2025-07-01"
log=lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
def make_pf(path):
    """勝ちモデルの1着確率つきの学習フレームを作って保存（初回だけ、約1分半）."""
    from boatdata.features import FEATS, training_frame
    x, *_ = training_frame()
    x["jcd"] = x["jcd"].astype(int); x["date"] = x["date"].astype("datetime64[s]")
    x = place.add_place_rates(x)
    for c in set(FEATS) | set(place.OWN): x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    x = x.sort_values(R + ["waku"]).reset_index(drop=True)
    te = x["date"] >= SPLIT
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(x.loc[~te, FEATS], x.loc[~te, "y"], categorical_feature=["jcd"])
    x["p1"] = m.predict_proba(x[FEATS])[:, 1]; x["p1"] /= x.groupby(R)["p1"].transform("sum")
    os.makedirs(".cache", exist_ok=True)
    x[list(dict.fromkeys(R + ["toban", "finish", "p1"] + place.OWN + place.CTX))].to_parquet(path)
if not os.path.exists(".cache/place_pf.parquet"): make_pf(".cache/place_pf.parquet")
x=pd.read_parquet(".cache/place_pf.parquet"); x["toban"]=x.toban.astype("int64"); x["date"]=x.date.astype("datetime64[s]")
e=base_events(); NAT=nat(e, pd.Timestamp(SPLIT)); log("events", NAT)
CK={}
def cnt(N):
    if N not in CK:
        C=counts(e,N)
        # 同じ日の最後の行だけ残す（前日までを見る）
        C=C.groupby(["toban","date"]).tail(1)
        y=pd.merge_asof(x[R+["toban","waku"]].sort_values("date"), C.sort_values("date"), on="date", by="toban", allow_exact_matches=False)
        CK[N]=y.set_index(R+["waku"]).sort_index()
    return CK[N]
def feats(spec):
    """spec: N, m, gate(z), rookie(N for age<=26 or None)"""
    y=cnt(spec["N"]).copy()
    if spec.get("rookie"):
        yr=cnt(spec["rookie"]); young=(yr["age"]<=26).values if "age" in yr else (x.set_index(R+["waku"]).sort_index()["age"]<=26).values
        cc=[c for c in y.columns if c[0] in "nab"]; y.loc[young,cc]=yr.loc[young,cc].values
    ck=y.index.get_level_values("waku").values
    out={}
    for j in range(2,7):
        for t,(col,p) in (("2",("a",NAT[j][0])),("3",("b",NAT[j][1]))):
            n=np.zeros(len(y)); a=np.zeros(len(y))
            for c in range(1,7):
                mk=ck==c
                n[mk]=y[f"n{c}"].values[mk]; a[mk]=y[f"{col}{c}{j}"].values[mk]
            n=np.nan_to_num(n); a=np.nan_to_num(a)
            d=(a-n*p)/(n+spec["m"])
            if spec.get("gate"):
                z=(a-n*p)/np.sqrt(np.maximum(n*p*(1-p),1e-9)); d=np.where(np.abs(z)>=spec["gate"],d,0.0)
            out[f"D{t}_{j}"]=d
    D=pd.DataFrame(out,index=y.index)
    S=D.groupby(level=R).transform("sum")
    W=D.xs(1,level="waku")  # 1号艇（=1コースの勝者候補）の寄与
    res=[]
    for j in range(2,7):
        s=pd.DataFrame(index=D.xs(j,level="waku").index)
        dj=D.xs(j,level="waku")
        for t in "23":
            s[f"own{t}"]=dj[f"D{t}_{j}"]
            s[f"infw{t}"]=W[f"D{t}_{j}"].reindex(s.index)
            s[f"info{t}"]=S.xs(j,level="waku")[f"D{t}_{j}"]-dj[f"D{t}_{j}"]-s[f"infw{t}"].fillna(0)
        s["own_n"]=y.xs(j,level="waku")[f"n{j}"]
        s["waku"]=j; res.append(s.reset_index())
    return pd.concat(res,ignore_index=True)
NEWALL=["own2","own3","own_n","infw2","infw3","info2","info3"]
te=x["date"]>=SPLIT
tr,ts=x[~te.values],x[te.values]
d2,d3=place.train_frames(tr); t2,t3=place.train_frames(ts); log("frames",len(d2),len(t2))
P=place.PARAMS
def attach(d,F,cols):
    d=d.drop(columns=[c for c in NEWALL if c in d.columns]).merge(F[R+["waku"]+cols],on=R+["waku"],how="left")
    d.loc[d.w1_waku!=1,cols]=np.nan
    return d
def run(name,spec,cols):
    if cols:
        F=feats(spec)
        a2,a3,b2,b3=(attach(d,F,cols) for d in (d2,d3,t2,t3))
    else: a2,a3,b2,b3=d2,d3,t2,t3
    out={}
    for k,a,b,base in (("2着",a2,b2,place.P2_FEATS),("3着",a3,b3,place.P3_FEATS)):
        f=base+cols
        mm=lgb.LGBMClassifier(**P).fit(place._num(a,f),a["y"],categorical_feature=["jcd"])
        q=mm.predict_proba(place._num(b,f))[:,1]
        b=b.assign(q=q); key=R+["w1_waku"]+(["w2_waku"] if k=="3着" else [])
        b["q"]/=b.groupby(key)["q"].transform("sum")
        hit=b[b.y==1]
        out[k+"全体"]=round(-np.log(hit.q.clip(1e-6)).mean(),5)
        out[k+"1枠1着"]=round(-np.log(hit.loc[hit.w1_waku==1,"q"].clip(1e-6)).mean(),5)
        if k=="2着":
            imp=dict(zip(f,mm.booster_.feature_importance("gain"))); out["gain"]={c:round(imp[c]/sum(imp.values()),4) for c in cols}
    log(name,out); return out
specs=json.loads(sys.argv[1])
res={}
for name,spec,cols in specs: res[name]=run(name,spec,cols)
json.dump(res,open(sys.argv[2],"w"),ensure_ascii=False,indent=1)
