import pandas as pd, json, numpy as np
p=pd.read_parquet('data/program/20261211.parquet')
print(p.columns.tolist()[:15], len(p))
E=pd.concat([pd.read_parquet(f'data/entries/{y}.parquet',columns=['date','jcd','rno','toban','course','finish']) for y in ['2023','2024','2025','2026','2026-12']])
E=E[E.date<'2026-12-11'].dropna(subset=['course'])
E['course']=E.course.astype(int)
E['fin']=pd.to_numeric(E.finish,errors='coerce')
# winner course per race
w=E[E.fin==1][['date','jcd','rno','course']].rename(columns={'course':'wc'})
E=E.merge(w,on=['date','jcd','rno'],how='left')
# course->fin per race wide
wide=E.pivot_table(index=['date','jcd','rno'],columns='course',values='fin',aggfunc='first')
E=E.sort_values('date')
out={}
tob=p[['jcd','rno','waku','toban']] if 'waku' in p else None
print(p.head(2).T)
wide.columns=[f'c{c}' for c in wide.columns]
wide=wide.reset_index()
E2=E.merge(wide,on=['date','jcd','rno'],how='left')
need=set(zip(p.toban,p.waku))
E2=E2[E2.toban.isin(set(p.toban))]
res={}
cache={}
for (t,j) in need:
    g=E2[(E2.toban==t)&(E2.course==j)].sort_values('date').tail(200)
    d={}
    for X in range(1,7):
        if X==j: continue
        h=g[g.wc==X]
        if not len(h): continue
        a2=[];a3=[]
        for c in range(1,7):
            if c==X: a2.append(-1);a3.append(-1);continue
            col=h[f'c{c}'].astype(float)
            a2.append(int(round((col==2).mean()*100)));a3.append(int(round((col==3).mean()*100)))
        d[X]=[len(h),a2,a3]
    cache[(t,j)]=[len(g),d]
for r in p.itertuples():
    res[f'{r.jcd}_{r.rno}_{r.waku}']=cache[(r.toban,r.waku)]
s=json.dumps(res,separators=(',',':'))
open('/tmp/wx.json','w').write(s);print(len(s))
# check 峰竜太
mine=p[p.toban==4320];print(mine[['jcd','rno','waku']])
for r in mine.itertuples(): print(res[f'{r.jcd}_{r.rno}_{r.waku}'])
