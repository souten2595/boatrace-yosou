"""振り返り用カード：python tools/card.py <日付YYYYMMDD> <jcd> <rno>
番組表・直前情報・判断の記録・結果・過去データ（そのコースの直近200走）を1レース分まとめて出す."""
import sys, json, glob
import numpy as np
import pandas as pd

hd, jcd, rno = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = pd.Timestamp(f"{hd[:4]}-{hd[4:6]}-{hd[6:]}")
CLS = {1: "A1", 2: "A2", 3: "B1", 4: "B2"}
KIM = {1: "逃げ", 2: "差し", 3: "まくり", 4: "まくり差し", 5: "抜き", 6: "恵まれ"}
def f2(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return v
    return ("F" if v < 0 else "") + f"{abs(v):.2f}"

pg = pd.read_parquet(f"data/program/{hd}.parquet")
pg = pg[(pg.jcd == jcd) & (pg.rno == rno)].sort_values("waku")
names = pd.read_parquet("data/racers/0.parquet").set_index("toban")["name"]

e = pd.concat([pd.read_parquet(f, columns=["date", "jcd", "rno", "waku", "toban", "finish", "course", "st"])
               for f in sorted(glob.glob("data/entries/*.parquet"))])
e["date"] = pd.to_datetime(e["date"])
e = e[e.date < D]
r = pd.concat([pd.read_parquet(f, columns=["date", "jcd", "rno", "kimarite"]) for f in sorted(glob.glob("data/races/*.parquet"))])
r["date"] = pd.to_datetime(r["date"])
e = e.merge(r, on=["date", "jcd", "rno"], how="left")
e["fin"] = pd.to_numeric(e["finish"], errors="coerce")
e["st"] = pd.to_numeric(e["st"], errors="coerce")
e["strank"] = e.groupby(["date", "jcd", "rno"])["st"].rank(method="min")

rec = None
for f in sorted(glob.glob(f"data/review/picks/{hd}_*.json")):
    for d in json.load(open(f)):
        if d.get("jcd") == jcd and d.get("rno") == rno:
            rec = d
b = pd.concat([pd.read_parquet(f) for f in glob.glob(f"data/live/before/{hd[:4]}-{hd[4:6]}/{hd[:4]}-{hd[4:6]}-{hd[6:]}*.parquet")])
b = b[(b.jcd == jcd) & (b.rno == rno)]
pre = b[b.phase == "pre"].tail(1)
res = pd.read_parquet(f"data/results/{hd[:4]}-{hd[4:6]}/{hd}.parquet")
res = res[(res.jcd == jcd) & (res.rno == rno)]

print(f"## {hd} jcd{jcd} {rno}R  {pg.race_name.iloc[0]} {pg.day_no.iloc[0]}日目 締切{pg.deadline.iloc[0]}")
if len(pre):
    p0 = pre.iloc[0]
    print(f"水面：風{p0.wind}m（向きの番号{p0.wind_dir}）波{p0.wave}cm 気温{p0.temp} 水温{p0.water}")
if rec:
    print("買い:", rec.get("rel"), " skip:", rec.get("skip"))
if len(res):
    x = res.iloc[0]
    print(f"結果：{x.t}（{x.tp}円）{x.kimarite}")
# 場の1コース1着率（2025〜）
ej = e[(e.jcd == jcd) & (e.date >= "2025-01-01") & (e.course == 1)]
print(f"場の1コース1着率（2025〜）：{(ej.fin == 1).mean():.1%}")
print()
for _, s in pg.iterrows():
    w, tb = int(s.waku), int(s.toban)
    h = e[e.toban == tb].sort_values("date")
    c = h[h.course == w].tail(200)
    l40 = h.tail(40)
    wins = {KIM.get(int(k), k): int(v) for k, v in c[c.fin == 1].kimarite.value_counts().items()}
    p = (rec or {}).get("p", {}).get(str(w)); mk = (rec or {}).get("mk", {}).get(str(w))
    line = [f"{w}号艇 {names.get(tb, tb)}（{CLS.get(int(s.cls), s.cls)}・{s.age}歳・勝率{s.nat_win:.2f}・当地{s.loc_win:.2f}）"]
    line.append(f"  {w}コース直近{len(c)}走：1着{(c.fin == 1).mean():.0%} 2連対{(c.fin <= 2).mean():.0%} 3連対{(c.fin <= 3).mean():.0%}"
                f"／平均ST{c.st.mean():.3f} ST順位{c.strank.mean():.2f}位 トップ率{(c.strank == 1).mean():.0%}／勝ち方{wins}")
    line.append(f"  遅れ癖（直近40走でST.22以上）{(l40.st >= 0.22).mean():.0%}／モーター2連{s.motor_2r:.0f}%／今節「{s.series_res}」")
    if len(pre):
        p0 = pre.iloc[0]
        line.append(f"  展示タイム{f2(p0[f'tenji{w}'])}・展示ST{f2(p0[f'ex_st{w}'])}（進入{int(p0[f'ex_course{w}'])}）・チルト{p0[f'tilt{w}']}")
    if p is not None:
        line.append(f"  1着の見立て クロ{p:.0%}・市場{mk:.0%}")
    if len(res):
        x = res.iloc[0]
        line.append(f"  結果 {x.get(f'fin{w}'):.0f}着・進入{x.get(f'course{w}'):.0f}・ST{f2(x.get(f'st{w}'))}")
    print("\n".join(line))
