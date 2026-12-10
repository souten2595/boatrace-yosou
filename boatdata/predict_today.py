"""朝の予想：過去データでモデルを学習し、当日の全レースの勝率を出して data/picks/<日付>.json を作る.

- races: 外枠(4〜6号艇)が勝ちそうなレース TOP8（狙いの艇つき）
- all  : 全レース（締切前に買い方の条件を満たしたものだけ通知）
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from .analyze import JCD
from . import kimarite, place
from .analyze import load
from .features import FEATS, build, training_frame

ROOT = Path(__file__).resolve().parent.parent


def main(hd: str):
    x, hc, ht, mt = training_frame()
    x["jcd"] = x["jcd"].astype(int)
    for c in FEATS:
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(x[FEATS], x["y"], categorical_feature=["jcd"])

    # 2・3着モデル（1着が決まった後の2着、1・2着が決まった後の3着）
    wp = dict(n_estimators=400, learning_rate=0.06, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)

    def fp(tr, te):
        mm = lgb.LGBMClassifier(**wp).fit(tr[FEATS], tr["y"], categorical_feature=["jcd"])
        p = mm.predict_proba(te[FEATS])[:, 1]
        return p / te.assign(p=p).groupby(["date", "jcd", "rno"])["p"].transform("sum").values

    x = place.add_place_rates(x)
    x["p1"] = place.oof_p1(x, fp)
    keep = list(dict.fromkeys(place.RACE + ["finish", "p1"] + place.OWN + place.CTX))
    xs = x[keep].copy()
    del x
    for c in place.OWN + place.CTX:
        xs[c] = pd.to_numeric(xs[c], errors="coerce").astype("float32")
    m2, m3 = place.fit(xs)
    del xs
    today = pd.read_parquet(ROOT / "data" / "program" / f"{hd}.parquet")
    t = build(today, None, hc, ht, mt)
    t["jcd"] = t["jcd"].astype(int)
    for c in FEATS:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
    t["p"] = m.predict_proba(t[FEATS])[:, 1]
    t["p"] = t["p"] / t.groupby(["jcd", "rno"])["p"].transform("sum")
    t = place.add_place_rates(t)
    t["p1"] = t["p"]
    tri = place.trifecta(t, m2, m3)
    tri_by = {(int(j), int(r)): place.to_list(g) for (_, j, r), g in tri.groupby(place.RACE)}
    names = pd.read_parquet(ROOT / "data" / "racers" / "0.parquet").set_index("toban")["name"]
    # 決まり手の見立て（見解の展開の説明にだけ使う。予想・買い目には使わない。2026-12-10 オーナー決定）
    try:
        er, rr = load("entries"), load("races")
        rr = rr[rr["weather"].notna()].copy()
        for d in (er, rr):
            d["date"] = pd.to_datetime(d["date"]).astype("datetime64[s]")
            d[["jcd", "rno"]] = d[["jcd", "rno"]].astype(int)
        er["toban"] = er["toban"].astype(int)
        tdy = today[["jcd", "rno", "waku", "toban"]].astype(int)
        kim_by, kim_tab = kimarite.view_data(er, rr, tdy)
        del er, rr
    except Exception as e:  # noqa: BLE001
        print("kimarite view failed", e, flush=True)
        kim_by, kim_tab = {}, {}

    def rec(g, target=None):
        return {"jcd": int(g.jcd.iloc[0]), "rno": int(g.rno.iloc[0]), "deadline": str(g.deadline.iloc[0]),
                "race_name": str(g.race_name.iloc[0]), "target": target,
                "p": {str(int(w)): round(float(p), 4) for w, p in zip(g.waku, g.p)},
                "names": {str(int(w)): str(names.get(int(tb), "")) for w, tb in zip(g.waku, g.toban)},
                "st": {str(int(w)): (round(float(v), 3) if pd.notna(v) else None) for w, v in zip(g.waku, g.c_st)},
                "tri": tri_by.get((int(g.jcd.iloc[0]), int(g.rno.iloc[0]))),
                "kim": kim_by.get((int(g.jcd.iloc[0]), int(g.rno.iloc[0])))}

    allr, outer = [], []
    for _, g in t.sort_values("waku").groupby(["jcd", "rno"]):
        allr.append(rec(g))
        o = g[g.waku >= 4].sort_values("p", ascending=False)
        outer.append((o.p.sum(), rec(g, int(o.waku.iloc[0]))))
    top = [r for _, r in sorted(outer, key=lambda z: -z[0])[:8]]
    out = ROOT / "data" / "picks" / f"{hd}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"date": hd, "note": "展示なしモデルv0＋2・3着モデル。races=外枠TOP8、all=全レース。tri=3連単120通りの確率×10万（place.ORDER順）",
                               "races": top, "all": allr, "kim_tab": kim_tab}, ensure_ascii=False, separators=(",", ":")))
    msg = "🌅 今日の外枠（4〜6号艇）狙い TOP8\n" + "\n".join(
        f"・{JCD[r['jcd']]}{r['rno']}R {r['deadline']}　{r['target']}号艇 {r['names'][str(r['target'])]}"
        f"（1着率{r['p'][str(r['target'])]*100:.0f}%）" for r in top) + \
        "\n※締切7分前に最終予想を送ります。全レースから条件を満たしたものも随時お知らせします"
    print(msg)
    return msg


SEND_TOP8 = False   # 朝のTOP8のDiscord通知（2026-12-11 うちはたさん「試しだったので今日から無し」。予想ファイルは今までどおり作る）

if __name__ == "__main__":
    msg = main(sys.argv[1])
    if SEND_TOP8:
        from .notify import send
        send(msg)
