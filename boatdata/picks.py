"""指定レースの最終予想を、締切7分前ごろに Discord へ送る（オーナーが確認して買う時間を確保）.

data/picks/<YYYYMMDD>.json の各レースについて:
 1. 直前情報（展示タイム・スタート展示）と 3連単/3連複オッズを取得
 2. 事前モデルの勝率を展示で少し補正
 3. 買い方（オーナーの方針）:
    - 1レース 2,000円。当たりやすい順に買い目を足して「3回に1回（約33%）」当たる組を作る
    - その組の合成オッズ（締切直前の下落 1割引き込み）が 4倍以上なら「買い」、届かなければ「見送り」
    - 配分は合成オッズの考え方（オッズに反比例、100円単位）
    - 期待値の高い大穴があれば、予算を超えても追加をすすめる
    候補は 狙いの艇が1着か2着の3連単、狙いの艇を含む3連複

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
DROP = 0.90        # 締切直前のオッズ下落の見込み
P_MIN = 0.01       # 的中確率 1% 未満の大穴は買わない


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
    for a, b, c in permutations(range(1, 7), 3):
        if tgt and tgt not in (a, b):  # 狙いの艇が1着か2着（狙いが無いレースは全部）
            continue
        o = odds.get(f"t{a}-{b}-{c}")
        if not o:
            continue
        pr = harville3(p, a, b, c)
        cands.append(("3連単", f"{a}-{b}-{c}", pr, o, pr * o * DROP))
    trios = ([tuple(sorted((tgt, b, c))) for i, b in enumerate([w for w in range(1, 7) if w != tgt])
              for c in [w for w in range(1, 7) if w != tgt][i + 1:]] if tgt else
             [(a, b, c) for a in range(1, 7) for b in range(a + 1, 7) for c in range(b + 1, 7)])
    for a, b2, c2 in trios:
        o = odds.get(f"f{a}={b2}={c2}")
        if not o:
            continue
        pr = trio(p, a, b2, c2)
        cands.append(("3連複", f"{a}={b2}={c2}", pr, o, pr * o * DROP))

    msg_plan = plan_message(cands, p, force=race.get('force', False))
    # 市場が見ている「狙いの艇の1着率」（3連単オッズから逆算）
    inv = {k: 1 / v for k, v in odds.items() if k.startswith("t") and v}
    tot = sum(inv.values())
    if tgt:
        mkt = sum(v for k, v in inv.items() if k.startswith(f"t{tgt}-")) / tot if tot else None
        head = (f"🚤 {JCD[jcd]}{rno}R（{race['deadline']}締切）{race.get('race_name','')}\n"
                f"狙い：{tgt}号艇 {nm.get(tgt,'')}\n"
                f"クロの1着率 {p0[tgt]*100:.0f}%→展示補正後 {p[tgt]*100:.0f}%"
                + (f"／オッズから見た1着率 {mkt*100:.0f}%" if mkt else ""))
    else:
        top = sorted(p, key=p.get, reverse=True)[:3]
        head = (f"🔎 {JCD[jcd]}{rno}R（{race['deadline']}締切）{race.get('race_name','')}　※全レース検索で条件クリア\n"
                "クロの1着率 " + "／".join(f"{w}号艇{nm.get(w,'')} {p[w]*100:.0f}%" for w in top))
    view = make_view(p0, p, before, tgt, nm, notes, msg_plan)
    if race.get("only_buy") and "✅" not in msg_plan:
        return ""      # 全レース検索は条件を満たしたときだけ通知
    return f"{head}\n\n📝 **クロの見解**\n{view}\n\n{msg_plan}"


def make_view(p0, p, before, tgt, nm, notes, plan_text) -> str:
    """展示・風・確率から、文章の最終見解を作る."""
    out = []
    fav = max(p, key=p.get)
    out.append(f"本命は{fav}号艇{nm.get(fav, '')}（1着率{p[fav]*100:.0f}%）。")
    if tgt and tgt != fav:
        d = (p[tgt] - p0[tgt]) * 100
        trend = "展示で評価を上げた" if d >= 1 else ("展示で評価を下げた" if d <= -1 else "展示後も評価は変わらず")
        out.append(f"狙いの{tgt}号艇{nm.get(tgt, '')}は1着率{p[tgt]*100:.0f}%で、{trend}。")
    tj = {w: before.get(f"tenji{w}") for w in range(1, 7) if before.get(f"tenji{w}")}
    if tj:
        best = min(tj, key=tj.get)
        out.append(f"展示タイムは{best}号艇{nm.get(best, '')}が一番（{tj[best]:.2f}）。")
    st = {w: before.get(f"ex_st{w}") for w in range(1, 7) if before.get(f"ex_st{w}") is not None}
    if st:
        fast = min(st, key=lambda w: abs(st[w]))
        txt = f"スタート展示は{fast}号艇が最速（{abs(st[fast]):.2f}）"
        if 1 in st and fast != 1 and abs(st[1]) - abs(st[fast]) >= 0.05:
            txt += f"で、1号艇より{abs(st[1]) - abs(st[fast]):.2f}秒早い。外から攻める形が作れそう"
        elif 1 in st and fast == 1:
            txt += "で、1号艇がしっかり踏み込めている。イン有利"
        out.append(txt + "。")
        flying = [w for w, v in st.items() if v < 0]
        if flying:
            out.append("展示でフライング：" + "・".join(f"{w}号艇" for w in flying) + "（本番では控える可能性）。")
    for n in notes:
        out.append(n.replace("⚠ ", "") + "。")
    wind = before.get("wind")
    if wind is not None:
        if wind >= 5:
            out.append(f"風{wind:.0f}mと強く、ターンが流れて荒れやすい。")
        elif wind <= 2:
            out.append(f"風{wind:.0f}mで水面は穏やか。実力どおりの決着になりやすい。")
        else:
            out.append(f"風{wind:.0f}mで、影響は小さめ。")
    if "✅" in plan_text:
        out.append("オッズとの釣り合いも取れていて、条件どおり買いの判断。")
    elif "🙅" in plan_text:
        out.append("ただし人気が集まりすぎていて、条件に届かないので見送り。")
    return "".join(out)


# ---------------------------------------------------------------- 買い方（オーナーの方針）
BUDGET = 2000        # 1レースの予算
HIT_TARGET = 0.33    # 3回に1回は当てる
SYN_MIN = 4.0        # 合成オッズ 4倍以上なら買い
MAX_TICKETS = 20
LONG_ODDS = 100      # 大穴の目安
LONG_EV = 2.0        # 大穴として追加をすすめる期待値


def _stakes(sel):
    """合成オッズの考え方：どれが当たっても払戻がほぼ同じになるよう、オッズに反比例で配分（100円単位）."""
    inv = [1 / o for _, _, _, o, _ in sel]
    tot = sum(inv)
    st = [max(100, int(round(BUDGET * x / tot / 100)) * 100) for x in inv]
    while sum(st) > BUDGET and max(st) > 100:
        i = st.index(max(st)); st[i] -= 100
    return st


def plan(cands, kind):
    pool = sorted([x for x in cands if x[0] == kind], key=lambda x: -x[2])  # 当たりやすい順
    sel, hit = [], 0.0
    for x in pool:
        if hit >= HIT_TARGET or len(sel) >= MAX_TICKETS:
            break
        sel.append(x); hit += x[2]
    if not sel:
        return None
    syn = 1 / sum(1 / x[3] for x in sel)          # 今のオッズでの合成オッズ
    syn_d = syn * DROP                              # 締切直前の下落を見込んだ合成オッズ
    return {"kind": kind, "sel": sel, "hit": hit, "syn": syn, "syn_d": syn_d}


def plan_message(cands, p, force=False):
    plans = [x for x in (plan(cands, "3連単"), plan(cands, "3連複")) if x]
    ok = [x for x in plans if x["hit"] >= HIT_TARGET * 0.9 and x["syn_d"] >= SYN_MIN]
    if force and not ok:
        ok = plans
    lines = []
    if ok:
        best = max(ok, key=lambda x: x["syn_d"] * x["hit"])
        st = _stakes(best["sel"])
        lines.append(f"✅ **買い**：{best['kind']} {len(best['sel'])}点・計{sum(st):,}円")
        lines.append(f"的中率 約{best['hit']*100:.0f}%／合成オッズ {best['syn']:.1f}倍（直前の下落込み {best['syn_d']:.1f}倍）")
        pays = [int(s * o) for (_, _, _, o, _), s in zip(best["sel"], st)]
        lines.append(f"当たったときの払戻：最低 約{min(pays):,}円〜最高 約{max(pays):,}円（100円単位なので均等にはなりません）")
        for ((k, c, pr, o, ev), s), pay in sorted(zip(zip(best["sel"], st), pays), key=lambda z: -z[0][1]):
            lines.append(f"・{c}　{o:.1f}倍　{s:,}円")
    else:
        lines.append("🙅 **見送り**：オッズが下がりすぎで、買うと損になる判断です")
        for x in plans:
            lines.append(f"（{x['kind']}：的中率{x['hit']*100:.0f}%にすると合成オッズ{x['syn_d']:.1f}倍で、4倍に届かず）")
    chosen = {c for x in ok for _, c, _, _, _ in x["sel"]} if ok else set()
    longs = sorted([x for x in cands if x[3] >= LONG_ODDS and x[4] >= LONG_EV and x[2] >= 0.004
                    and x[1] not in chosen], key=lambda x: -x[4])[:3]
    if longs:
        lines.append("\n💥 **大穴の期待あり**：予算2,000円を超えても、追加で買う価値ありと判断")
        for k, c, pr, o, ev in longs:
            lines.append(f"・{k} {c}　{o:.1f}倍　100円（的中率{pr*100:.1f}%／期待値{ev:.1f}）")
    lines.append("※的中率はクロの予想確率から計算。合成オッズ4倍以上・3回に1回の的中を目安に判断")
    return "\n".join(lines)


def loop(until_hhmm: str):
    hd = live.now().strftime("%Y%m%d")
    f = ROOT / "data" / "picks" / f"{hd}.json"
    if not f.exists():
        print("no picks today"); return
    js = json.loads(f.read_text())
    races = js["races"]
    seen = {(r["jcd"], r["rno"]) for r in races}
    races += [dict(r, only_buy=True, target=None) for r in js.get("all", []) if (r["jcd"], r["rno"]) not in seen]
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
            if left < 4.5:      # 間に合わないレースは飛ばす（買う時間が必要）
                print("skip (too late)", key, flush=True)
                done.add(key)
                continue
            if left <= 7.5:     # 締切7分前ごろに通知
                try:
                    msg = decide(r, hd)
                except Exception as e:  # noqa: BLE001
                    msg = f"⚠ {JCD[r['jcd']]}{r['rno']}R：データ取得に失敗したため予想を出せませんでした（{e}）"
                if msg:
                    send(msg)
                print(msg or f"{key} 条件を満たさず（通知なし）", flush=True)
                done.add(key)
        time.sleep(20)


if __name__ == "__main__":
    if sys.argv[1] == "demo":
        hd, jcd, rno = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        race = {"jcd": jcd, "rno": rno, "deadline": "16:12", "target": 4, "race_name": "ドリーム戦", "force": True,
                "p": {str(w): v for w, v in zip(range(1, 7), [.40, .13, .14, .22, .07, .04])},
                "names": {"1": "守屋美穂", "2": "鎌倉涼", "3": "西橋奈未", "4": "三浦永理", "5": "大山千広", "6": "武井莉里佳"}}
        msg = "🧪【見本】条件を満たしたと仮定した通知のサンプルです（12/8 尼崎12Rのデータ）\n\n" + decide(race, hd)
        send(msg); print(msg)
    elif sys.argv[1] == "test":
        hd, jcd, rno = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        tgt = None if len(sys.argv) > 5 and sys.argv[5] == "all" else 4
        race = {"jcd": jcd, "rno": rno, "deadline": "--:--", "target": tgt,
                "p": {str(w): v for w, v in zip(range(1, 7), [.4, .15, .12, .18, .1, .05])},
                "names": {str(w): f"選手{w}" for w in range(1, 7)}}
        print(decide(race, hd))
    else:
        loop(sys.argv[sys.argv.index("--until") + 1])
