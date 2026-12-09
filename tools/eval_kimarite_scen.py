"""決まり手シナリオ型の2・3着の検証（2026-12-10、reports/kimarite_scen.md）.
P(a-b-c) = Σ_k P1(a)·P(k|a)·P2(b|a,k)·P3(c|a,b,k)。先に python tools/eval_place_player.py "[]" /dev/null で .cache/place_pf.parquet を作っておく。
"""
import sys, time
sys.path.insert(0,".")
import numpy as np, pandas as pd, lightgbm as lgb
from boatdata import place
from boatdata.analyze import load
t0=time.time(); R=place.RACE; SPLIT="2025-07-01"; N=200; M=10
log=lambda *a: print(*a, f"[{time.time()-t0:.0f}s]", flush=True)
KN=["逃げ","差し","まくり","まくり差し","抜き恵まれ"]
x=pd.read_parquet(".cache/place_pf.parquet"); x["toban"]=x.toban.astype("int64"); x["date"]=x.date.astype("datetime64[s]")
r=load("races")[R+["kimarite","wind","wave","wind_dir"]].copy(); r["date"]=pd.to_datetime(r.date).astype("datetime64[s]")
r["jcd"]=r.jcd.astype(int); r["rno"]=r.rno.astype(int)
r["kim"]=pd.to_numeric(r.kimarite,errors="coerce").map({1:0,2:1,3:2,4:3,5:4,6:4})
x["rno"]=x.rno.astype(int)
x=x.merge(r[R+["kim","wind","wave","wind_dir"]],on=R,how="left")
for c in ["wind","wave","wind_dir"]: x[c]=pd.to_numeric(x[c],errors="coerce").astype(float)
# 選手ごとの決まり手の履歴（直近N走、コース別）
e=load("entries")[R+["toban","course","finish"]].copy(); e["date"]=pd.to_datetime(e.date).astype("datetime64[s]")
e["jcd"]=e.jcd.astype(int); e["rno"]=e.rno.astype(int)
e["c"]=pd.to_numeric(e.course,errors="coerce"); e["f"]=pd.to_numeric(e.finish,errors="coerce")
e=e[e.c.between(1,6)].merge(r[R+["kim"]],on=R,how="left"); e["toban"]=e.toban.astype("int64")
e["kim"]=e.kim.astype(float).fillna(-1).values; e["f"]=e.f.astype(float).fillna(0); e["c"]=e.c.astype(float)
e=e.sort_values(["toban","date","jcd","rno"]).reset_index(drop=True)
cols={}
for c in range(1,7):
    b=(e.c.values==c); cols[f"hn{c}"]=b
    for k in range(5): cols[f"hw{c}{k}"]=b&(e.f.values==1)&(e.kim.values==k)
Mx=pd.DataFrame({k:v.astype(np.int32) for k,v in cols.items()})
C=Mx.groupby(e.toban.values).cumsum(); C=C-C.groupby(e.toban.values).shift(N).fillna(0).astype(np.int32)
C["toban"]=e.toban.values; C["date"]=e.date.values; C=C.groupby(["toban","date"]).tail(1)
y=pd.merge_asof(x[R+["toban","waku"]].sort_values("date"),C.sort_values("date"),on="date",by="toban",allow_exact_matches=False)
y=y.set_index(R+["waku"]).reindex(pd.MultiIndex.from_frame(x[R+["waku"]]))
w=x[(x.finish==1)&(x.date<SPLIT)]
prior={c:np.bincount(w.loc[w.waku==c,"kim"].dropna().astype(int),minlength=5)/max(1,w.loc[w.waku==c,"kim"].notna().sum()) for c in range(1,7)}
ck=x.waku.values
hn=np.zeros(len(x)); 
for c in range(1,7): hn[ck==c]=y[f"hn{c}"].values[ck==c]
x["kh_n"]=np.nan_to_num(hn)
hw_tot=np.zeros(len(x))
for k in range(5):
    a=np.zeros(len(x)); p=np.zeros(len(x))
    for c in range(1,7):
        mk=ck==c; a[mk]=y[f"hw{c}{k}"].values[mk]; p[mk]=prior[c][k]
    a=np.nan_to_num(a); hw_tot+=a
    x[f"kh_w{k}"]=a/(x.kh_n+M)              # そのコースでこの決まり手で勝った率
x["kh_win"]=hw_tot/(x.kh_n+M)
for k in range(5):  # 勝ったときの決まり手の割合（割り引き）
    x[f"kh_s{k}"]=(x[f"kh_w{k}"]*(x.kh_n+M)+M*np.array([prior[c][k] for c in ck]))/(hw_tot+M)
KH=[f"kh_w{k}" for k in range(5)]+[f"kh_s{k}" for k in range(5)]+["kh_n","kh_win"]
# レース内の相手（1号艇・内隣）
for nm,src in (("in1",x[x.waku==1]),):
    s=src[R+["c_st","nat_win","c_win"]].rename(columns={"c_st":f"{nm}_st","nat_win":f"{nm}_win","c_win":f"{nm}_cwin"})
    x=x.merge(s,on=R,how="left")
inn=x[R+["waku","c_st","nat_win"]].copy(); inn["waku"]+=1
x=x.merge(inn.rename(columns={"c_st":"inner_st","nat_win":"inner_win"}),on=R+["waku"],how="left")
x["st_vs_in1"]=x.in1_st-x.c_st; x["st_vs_inner2"]=x.inner_st-x.c_st
x["race_st_rank"]=x.groupby(R)["c_st"].rank()
KF=place.OWN+["p1","wind","wave","wind_dir","in1_st","in1_win","in1_cwin","inner_st","inner_win","st_vs_in1","st_vs_inner2","race_st_rank"]+KH+place.CTX
log("feat")
te=(x.date>=SPLIT).values
win=x[x.finish==1].dropna(subset=["kim"])
wtr,wts=win[win.date<SPLIT],win[win.date>=SPLIT]
mk=lgb.LGBMClassifier(objective="multiclass",n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=200,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
mk.fit(place._num(wtr,KF),wtr.kim.astype(int),categorical_feature=["jcd"])
pk=mk.predict_proba(place._num(wts,KF))
yk=wts.kim.astype(int).values
pri=np.array([prior[c] for c in wts.waku])
log("決まり手 logloss: コース別の平均",round(-np.log(np.clip(pri[np.arange(len(yk)),yk],1e-6,1)).mean(),4),"モデル",round(-np.log(np.clip(pk[np.arange(len(yk)),yk],1e-6,1)).mean(),4))
for c in range(1,7):
    m_=wts.waku.values==c
    log(" ",c,"号艇1着",m_.sum(),"平均",round(-np.log(np.clip(pri[m_][np.arange(m_.sum()),yk[m_]],1e-6,1)).mean(),4),"モデル",round(-np.log(np.clip(pk[m_][np.arange(m_.sum()),yk[m_]],1e-6,1)).mean(),4))
imp=pd.Series(mk.booster_.feature_importance("gain"),KF).sort_values(ascending=False); log("決まり手の重要特徴",(imp/imp.sum()).head(12).round(3).to_dict())
# 2・3着モデル
keep=list(dict.fromkeys(R+["finish","p1","kim"]+place.OWN+place.CTX))
tr,ts=x.loc[~te,keep],x.loc[te,keep]
d2,d3=place.train_frames(tr.dropna(subset=["kim"])); t2,t3=place.train_frames(ts.dropna(subset=["kim"]))
P=place.PARAMS
def fit(d,f): return lgb.LGBMClassifier(**P).fit(place._num(d,f),d["y"],categorical_feature=["jcd"])
b2,b3=fit(d2,place.P2_FEATS),fit(d3,place.P3_FEATS)
F2,F3=place.P2_FEATS+["kim"],place.P3_FEATS+["kim"]
k2,k3=fit(d2,F2),fit(d3,F3); log("fit")
def q(m,d,f,key):
    v=m.predict_proba(place._num(d,f))[:,1]; d=d.assign(q=v); d["q"]/=d.groupby(key)["q"].transform("sum"); return d
K2=R+["w1_waku"]; K3=R+["w1_waku","w2_waku"]
# 基準
a2=q(b2,t2,place.P2_FEATS,K2); a3=q(b3,t3,place.P3_FEATS,K3)
h2=a2[a2.y==1][R+["w1_waku","waku","q","p1_w"]].rename(columns={"waku":"w2_waku","q":"q2"})
h3=a3[a3.y==1][R+["w1_waku","w2_waku","waku","q"]].rename(columns={"q":"q3"})
base=h2.merge(h3,on=R+["w1_waku","w2_waku"])
base["ll"]=-np.log((base.p1_w*base.q2*base.q3).clip(1e-9))
# シナリオ型
pkd=pd.DataFrame(pk,columns=[f"pk{k}" for k in range(5)]); pkd[R]=wts[R].values
mix=None
for k in range(5):
    s2=q(k2,t2.assign(kim=k),F2,K2); s3=q(k3,t3.assign(kim=k),F3,K3)
    g2=s2[s2.y==1][R+["waku","q"]].rename(columns={"waku":"w2_waku","q":"q2"})
    g3=s3[s3.y==1][R+["w2_waku","q"]].rename(columns={"q":"q3"})
    g=g2.merge(g3,on=R+["w2_waku"])[R+["q2","q3"]].rename(columns={"q2":f"q2_{k}","q3":f"q3_{k}"})
    mix=g if mix is None else mix.merge(g,on=R)
for c in ["date"]: pkd[c]=pd.to_datetime(pkd[c]).astype("datetime64[s]")
for c in ["jcd","rno"]: pkd[c]=pkd[c].astype(int)
z=base.merge(mix,on=R).merge(pkd,on=R).merge(ts.drop_duplicates(R)[R+["kim"]],on=R)
z["sc"]=sum(z[f"pk{k}"]*z[f"q2_{k}"]*z[f"q3_{k}"] for k in range(5))
z["ll_s"]=-np.log((z.p1_w*z.sc).clip(1e-9))
z["orc"]=[row[f"q2_{int(k)}"]*row[f"q3_{int(k)}"] for k,(_,row) in zip(z.kim,z.iterrows())]
z["ll_o"]=-np.log((z.p1_w*z.orc).clip(1e-9))
z["ll_2b"]=-np.log(z.q2.clip(1e-9)); z["ll_2s"]=-np.log(sum(z[f"pk{k}"]*z[f"q2_{k}"] for k in range(5)).clip(1e-9))
log("3連単 logloss（検証）: 今",round(z.ll.mean(),4),"シナリオ型",round(z.ll_s.mean(),4),"決まり手が分かっていたら",round(z.ll_o.mean(),4),"件数",len(z))
log("2着だけ: 今",round(z.ll_2b.mean(),4),"シナリオ型",round(z.ll_2s.mean(),4))
for c in range(1,7):
    s=z[z.w1_waku==c]; log(" ",c,"号艇1着",len(s),"今",round(s.ll.mean(),4),"シナリオ",round(s.ll_s.mean(),4),"分かっていたら",round(s.ll_o.mean(),4))

