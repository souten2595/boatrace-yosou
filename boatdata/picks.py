"""指定レースの最終予想を、締切5分前ごろに Discord へ送る.

data/picks/<YYYYMMDD>.json の各レースについて:
 1. 直前情報（展示タイム・スタート展示）と 3連単/2連単オッズを取得
 2. 事前モデルの勝率を展示で少し補正
 3. 狙いの艇（target）を1着にした3連単と、狙いの艇を含む3連複の期待値を計算
    期待値 = 的中確率 × オッズ × 0.9（締切直前の下落を見込んで1割引く）
 4. 期待値 1.1 以上（目標の回収率110%）の買い目があれば最終予想、無ければ「見送り」を通知

使い方: python -m boatdata.picks loop --until 15:00
       python -m boatdata.picks test 20261208 13 12   （送らずに表示だけ）
"""
from __future__ import annotations

import json
import sys
import time
from itertools import permutations
from pathlib import Path

from . import live
from .analyze import JCD
from .notify import send

ROOT = Path(__file__).resolve().parent.parent
EV_MIN = 1.10      # 目標回収率 110%
DROP = 0.90        # 締切直前のオッズ下落の見込み
P_MIN = 0.01       # 的中確率 1% 未満の大穴は買わない
MAX_3T = 5
MAX_3F = 3


def adjust(p: dict[int, float], before: dict) -> tuple[dict[int, float], list[str]]:
    """展示タイムとスタート展示で事前の勝率を少し補正する（暫定ルール。今後データで検証）."""
    notes = []
    q = dict(p)
    tenji = {w: before.get(f"tenji{w}") for w in range(1, 7)}
    valid = {w: t for w, t in tenji.items() if t}
    if len(valid) >= 4:
        order = sorted(valid, key=valid.get)
        for rank, w in enumerate(order, 1):
            q[w] *= {1: 1.15, 2: 1.07, 3: 1.0, 4: 1.0, 5: 0.95, 6: 0.9}.get(rank, 1.0)
    st = {w: before.get(f"ex_st{w}") for w in range(1, 7)}
    if st.get(1) is not None:
        for w in range(2, 7):
            if st.get(w) is None:
                continue
            d = abs(st[1]) - abs(st[w])  # 正 = 1号艇より早い
            if d >= 0.05:
                q[w] *= 1.1
            elif d <= -0.08:
                q[w] *= 0.92
    for w in range(1, 7):
        c = before.get(f"ex_course{w}")
        if c and c != w:
            notes.append(f"⚠ 展示で進入が変化：{w}号艇が{c}コース")
    s = sum(q.values())
    return {w: v / s for w, v in q.items()}, notes


def harville3(p: dict[int, float], a: int, b: int, c: int) -> float:
    return p[a] * p[b] / (1 - p[a]) * p[c] / (1 - p[a] - p[b])


def trio(p: dict[int, float], a: int, b: int, c: int) -> float:
    return sum(harville3(p, x, y, z) for x, y, z in permutations((a, b, c)))


def decide(race: dict, hd: str) -> str:
    jcd, rno, tgt = race["jcd"], race["rno"], race["target"]
    before, odds = live.fetch_race(hd, jcd, rno, "pre")
    p0 = {int(k): v for k, v in race["p"].items()}
    p, notes = adjust(p0, before)
    nm = {int(k): v for k, v in race["names"].items()}

    cands = []
    for b, c in permutations([w for w in range(1, 7) if w != tgt], 2):
        o = odds.get(f"t{tgt}-{b}-{c}")
        if not o:
            continue
        pr = harville3(p, tgt, b, c)
        cands.append(("3連単", f"{tgt}-{b}-{c}", pr, o, pr * o * DROP))
    others = [w for w in range(1, 7) if w != tgt]
    for i, b in enumerate(others):
        for c in others[i + 1:]:
            a, b2, c2 = sorted((tgt, b, c))
            o = odds.get(f"f{a}={b2}={c2}")
            if not o:
                continue
            pr = trio(p, a, b2, c2)
            cands.append(("3連複", f"{a}={b2}={c2}", pr, o, pr * o * DROP))

    good3 = sorted([x for x in cands if x[0] == "3連単" and x[4] >= EV_MIN and x[2] >= P_MIN],
                   key=lambda x: -x[4])[:MAX_3T]
    goodf = sorted([x for x in cands if x[0] == "3連複" and x[4] >= EV_MIN and x[2] >= P_MIN],
                   key=lambda x: -x[4])[:MAX_3F]

    # 市場が見ている「狙いの艇の1着率」（3連単オッズから逆算）
    inv = {k: 1 / v for k, v in odds.items() if k.startswith("t") and v}
    tot = sum(inv.values())
    mkt = sum(v for k, v in inv.items() if k.startswith(f"t{tgt}-")) / tot if tot else None

    head = (f"🚤 {JCD[jcd]}{rno}R（{race['deadline']}締切）{race.get('race_name','')}\n"
            f"狙い：{tgt}号艇 {nm.get(tgt,'')}\n"
            f"クロの1着率 {p0[tgt]*100:.0f}%→展示補正後 {p[tgt]*100:.0f}%"
            + (f"／オッズから見た1着率 {mkt*100:.0f}%" if mkt else ""))
    tj = [f"{w}:{before.get(f'tenji{w}')}" for w in range(1, 7)]
    ex = [f"{w}号艇{before.get(f'ex_course{w}')}C {before.get(f'ex_st{w}')}" for w in range(1, 7)]
    body = "展示タイム " + " ".join(tj) + "\nスタート展示 " + "／".join(ex)
    if notes:
        body += "\n" + "\n".join(notes)

    if not good3 and not goodf:
        best = max((x for x in cands), key=lambda x: x[4], default=None)
        msg = (f"{head}\n{body}\n\n🙅 **見送り**：オッズが下がりすぎ（人気しすぎ）で、買うと損になる判断です。"
               f"\n期待値1.1以上の買い目がありません"
               + (f"（最高でも {best[0]} {best[1]} の期待値 {best[4]:.2f}）" if best else ""))
        return msg
    lines = [f"{k} {c}　{o:.1f}倍　的中率{pr*100:.1f}%　期待値{ev:.2f}" for k, c, pr, o, ev in good3 + goodf]
    msg = (f"{head}\n{body}\n\n✅ **最終予想**（期待値1.1以上だけ）\n" + "\n".join(lines) +
           "\n※期待値＝的中率×オッズ×0.9（直前の下落を見込み）。各100円均等の想定")
    return msg


def loop(until_hhmm: str):
    hd = live.now().strftime("%Y%m%d")
    f = ROOT / "data" / "picks" / f"{hd}.json"
    if not f.exists():
        print("no picks today"); return
    races = json.loads(f.read_text())["races"]
    end = live.now().replace(hour=int(until_hhmm[:2]), minute=int(until_hhmm[3:]), second=0)
    done = set()
    while live.now() < end and len(done) < len(races):
        for r in races:
            key = (r["jcd"], r["rno"])
            if key in done:
                continue
            h, m = map(int, r["deadline"].split(":"))
            t = live.now().replace(hour=h, minute=m, second=0)
            left = (t - live.now()).total_seconds() / 60
            if left < 2.5:      # 間に合わないレースは飛ばす
                print("skip (too late)", key, flush=True)
                done.add(key)
                continue
            if left <= 5.5:
                try:
                    msg = decide(r, hd)
                except Exception as e:  # noqa: BLE001
                    msg = f"⚠ {JCD[r['jcd']]}{r['rno']}R：データ取得に失敗したため予想を出せませんでした（{e}）"
                send(msg)
                print(msg, flush=True)
                done.add(key)
        time.sleep(20)


if __name__ == "__main__":
    if sys.argv[1] == "test":
        hd, jcd, rno = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        race = {"jcd": jcd, "rno": rno, "deadline": "--:--", "target": 4,
                "p": {str(w): v for w, v in zip(range(1, 7), [.4, .15, .12, .18, .1, .05])},
                "names": {str(w): f"選手{w}" for w in range(1, 7)}}
        print(decide(race, hd))
    else:
        loop(sys.argv[sys.argv.index("--until") + 1])
