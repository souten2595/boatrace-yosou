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
from .features import FEATS, build, training_frame

ROOT = Path(__file__).resolve().parent.parent


def main(hd: str):
    x, hc, ht = training_frame()
    x["jcd"] = x["jcd"].astype(int)
    for c in FEATS:
        x[c] = pd.to_numeric(x[c], errors="coerce").astype(float)
    m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    m.fit(x[FEATS], x["y"], categorical_feature=["jcd"])
    today = pd.read_parquet(ROOT / "data" / "program" / f"{hd}.parquet")
    t = build(today, None, hc, ht)
    t["jcd"] = t["jcd"].astype(int)
    for c in FEATS:
        t[c] = pd.to_numeric(t[c], errors="coerce").astype(float)
    t["p"] = m.predict_proba(t[FEATS])[:, 1]
    t["p"] = t["p"] / t.groupby(["jcd", "rno"])["p"].transform("sum")
    names = pd.read_parquet(ROOT / "data" / "racers" / "0.parquet").set_index("toban")["name"]

    def rec(g, target=None):
        return {"jcd": int(g.jcd.iloc[0]), "rno": int(g.rno.iloc[0]), "deadline": str(g.deadline.iloc[0]),
                "race_name": str(g.race_name.iloc[0]), "target": target,
                "p": {str(int(w)): round(float(p), 4) for w, p in zip(g.waku, g.p)},
                "names": {str(int(w)): str(names.get(int(tb), "")) for w, tb in zip(g.waku, g.toban)},
                "st": {str(int(w)): (round(float(v), 3) if pd.notna(v) else None) for w, v in zip(g.waku, g.c_st)}}

    allr, outer = [], []
    for _, g in t.sort_values("waku").groupby(["jcd", "rno"]):
        allr.append(rec(g))
        o = g[g.waku >= 4].sort_values("p", ascending=False)
        outer.append((o.p.sum(), rec(g, int(o.waku.iloc[0]))))
    top = [r for _, r in sorted(outer, key=lambda z: -z[0])[:8]]
    out = ROOT / "data" / "picks" / f"{hd}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"date": hd, "note": "展示なしモデルv0。races=外枠TOP8、all=全レース",
                               "races": top, "all": allr}, ensure_ascii=False, indent=1))
    msg = "🌅 今日の外枠（4〜6号艇）狙い TOP8\n" + "\n".join(
        f"・{JCD[r['jcd']]}{r['rno']}R {r['deadline']}　{r['target']}号艇 {r['names'][str(r['target'])]}"
        f"（1着率{r['p'][str(r['target'])]*100:.0f}%）" for r in top) + \
        "\n※締切7分前に最終予想を送ります。全レースから条件を満たしたものも随時お知らせします"
    print(msg)
    return msg


if __name__ == "__main__":
    from .notify import send
    send(main(sys.argv[1]))
