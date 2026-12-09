import sys; sys.path.insert(0,'.')
exec(open('tools/eval_tide.py').read().split('# 素の傾向')[0])
one = x[tidal & (x.course == 1)].copy()
one["lvl3"] = one.groupby("jcd")["t_lvl"].transform(lambda s: pd.qcut(s, 3, labels=["干", "中", "満"]))
one["half"]=np.where(one.date>="2024-07-01","後","前")
p=one.pivot_table(index="jcd",columns=["half","lvl3"],values="y",aggfunc="mean",observed=True)
r=pd.DataFrame({"前半 満-干":p[("前","満")]-p[("前","干")],"後半 満-干":p[("後","満")]-p[("後","干")]})

# 学習期間だけで場ごとの傾き（1コース1着 ~ 潮位）を出し、特徴にする
tr=x[(~te)&tidal&(x.course==1)]
sl=tr.groupby("jcd").apply(lambda d: np.polyfit(d.t_lvl,d.y,1)[0])
print("傾き(学習)",sl.round(3).to_dict())
x["tide_in"]=(x["jcd"].map(sl)*x["t_lvl"]).astype("float32")
x["tide_in_c"]=np.where(x.course==1,x["tide_in"],-x["tide_in"]/5).astype("float32")

# 予想との差：本番モデルの予想に対して満潮・干潮で実際がずれるか（検証期間）
WP2=dict(WP); m=lgb.LGBMClassifier(**WP2).fit(x.loc[~te,FEATS],x.loc[~te,"y"],categorical_feature=["jcd"])
z=x.loc[te,R+["y","course","t_lvl"]].assign(p=m.predict_proba(x.loc[te,FEATS])[:,1]); z["p"]/=z.groupby(R)["p"].transform("sum")
z=z[z.jcd.isin(mu.index)&(z.course==1)]
z["lvl3"]=z.groupby("jcd")["t_lvl"].transform(lambda s: pd.qcut(s,3,labels=["干","中","満"]))
q=z.groupby(["jcd","lvl3"],observed=True).apply(lambda d: d.y.mean()-d.p.mean()).unstack()
q["前半の満-干"]=r["前半 満-干"]
print("検証期間 1コース 実際−予想"); print(q.round(3).to_string())

def run(nm, fs, seeds=(0,1,2)):
    ls, lt = [], []
    for sd in seeds:
        m = lgb.LGBMClassifier(**WP, random_state=sd).fit(x.loc[~te, fs], x.loc[~te, "y"], categorical_feature=["jcd"])
        z = x.loc[te, R + ["y"]].assign(p=m.predict_proba(x.loc[te, fs])[:, 1], tid=tidal[te])
        z["p"] /= z.groupby(R)["p"].transform("sum"); w = z[z.y == 1]
        ls.append(-np.log(w.p).mean()); lt.append(-np.log(w[w.tid].p).mean())
    print(nm, "全場", round(np.mean(ls),4), "干満の場", round(np.mean(lt),4), "±", round(np.std(lt),4), flush=True)
run("本番", FEATS); run("+潮位の高さ", FEATS+["t_lvl"]); run("+場別の潮位補正", FEATS+["t_lvl","tide_in_c"])
