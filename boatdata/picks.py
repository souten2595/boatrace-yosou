"""指定レースの最終予想を、締切7分前ごろに Discord へ送る（オーナーが確認して買う時間を確保）.

data/picks/<YYYYMMDD>.json の各レースについて:
 1. 直前情報（展示タイム・スタート展示）と 3連単/3連複オッズを取得
 2. 事前モデルの勝率を展示で少し補正
 3. 買い方（オーナーの方針）:
    - 1レース 2,000円。当たりやすい順に買い目を足して「3回に1回（約33%）」当たる組を作る
    - その組の合成オッズ（締切直前の下落 1割引き込み）が 4倍以上なら「買い」、届かなければ「見送り」
    - 配分は合成オッズの考え方（オッズに反比例、100円単位）
    - 期待値の高い大穴があれば、予算を超えても追加をすすめる
    候補は 狙いの艇が1着か2着の3連単（2026-12-09 夜からオーナー指定で3連単のみ。3連複はオッズ変動が激しいためやめた）

使い方: python -m boatdata.picks loop --until 15:00
       python -m boatdata.picks test 20261208 13 12   （送らずに表示だけ）
"""
from __future__ import annotations

import json
import re
from datetime import timedelta
import sys
import time
from itertools import permutations
from pathlib import Path

from . import live
from .analyze import JCD
from .notify import send

ROOT = Path(__file__).resolve().parent.parent
DROP = 0.90        # 締切直前のオッズ下落の見込み（基準）
DROP_EXP = 0.0     # 組ごとの下落見込み（案A：0.20）は2〜3週間分たまるまで止める（2026-12-10 オーナー決定）。0.0＝一律0.90


def drop(pr, o):
    """組ごとの下落見込み（クロと市場の見立てが食い違う組ほど、締切までにオッズが下がる）."""
    return DROP * max(pr * o, 0.3) ** -DROP_EXP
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
    if EX_ST_USE and st.get(1) is not None:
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
        c = int(c) if c else c
        if c and c != w:
            notes.append(f"⚠ 展示で進入が変化：{w}号艇が{c}コース")
    s = sum(q.values())
    return {w: v / s for w, v in q.items()}, notes


def harville3(p: dict[int, float], a: int, b: int, c: int) -> float:
    return p[a] * p[b] / (1 - p[a]) * p[c] / (1 - p[a] - p[b])


def tri_table(race: dict, p0: dict[int, float], p: dict[int, float]) -> dict[tuple, float]:
    """3連単120通りの確率。朝の2・3着モデル（race["tri"]）があればそれを使い、
    展示での補正（p/p0 の比）を 1着は強く、2・3着は弱めに掛けて正規化する。無ければ Harville."""
    order = list(permutations(range(1, 7), 3))
    if race.get("tri"):
        r = {w: (p[w] / p0[w] if p0.get(w) else 1.0) for w in p}
        t = {k: v / 1e5 * r.get(k[0], 0) * r.get(k[1], 0) ** 0.5 * r.get(k[2], 0) ** 0.25 for k, v in zip(order, race["tri"])}
    else:
        t = {k: harville3(p, *k) for k in permutations(p, 3)}
    s = sum(t.values()) or 1
    return {k: v / s for k, v in t.items()}


TOP8_ONLY_BUY = True   # TOP8のレースも買いのときだけ通知（2026-12-11 うちはたさん決定）
USE_DAY = True      # その日のその場のイン逃げ率を締切前の予想に使う（結果ページを当日のうちに取る）
LAYOFF_DAYS = 180   # 長期休養：前の出走からこの日数以上あいた（tools/eval_layoff.py）
LAYOFF_SHOW = 100   # 復帰からこの走数までは見解に書く（平均で戻るのに100走ほど）
LATE_ST = 0.22      # 遅れ癖：このST以上を「遅れ」と数える
LATE_WARN = 0.25    # 遅れ癖の割合がこれ以上なら見解に書く（上位約3割。1号艇の1着率：遅れ癖約6%で66%、約35%で41%。tools/eval_late.py）
USE_PLACEB = True   # 締切前に2・3着を作り直す（案B、boatdata/placeb.py。2026-12-12 うちはたさん決定）
PLACEB: dict = {}   # 朝に学習した2・3着モデル（展示入り）
CTX = {}   # 直前モデル（loop の最初に学習）: model, hc, rows


def setup_direct(hd: str):
    """過去データで直前モデル（進入・展示タイム・風・波）を学習し、当日の朝の特徴を用意する.

    学習に2分ほどかかるので、結果を .cache/direct_<日付>.pkl に残し、同じ作業場所での2回目からはそれを使う
    （.cache は git に入れない。過去データ・コードが変わったら作り直す）。"""
    import hashlib
    import pickle
    src = sorted(ROOT.glob("data/*/*.parquet")) + sorted(ROOT.glob("boatdata/*.py"))
    sig = hashlib.md5("".join(f"{f}{f.stat().st_size}{f.stat().st_mtime_ns}" for f in src
                               if "live" not in f.parts and "review" not in f.parts).encode()).hexdigest()[:10]
    cache = ROOT / ".cache" / f"direct_{hd}_{sig}.pkl"
    if cache.exists():
        CTX.update(pickle.loads(cache.read_bytes()))
        return
    _setup_direct(hd)
    cache.parent.mkdir(exist_ok=True)
    for old in cache.parent.glob(f"direct_{hd}_*.pkl"):
        old.unlink()
    cache.write_bytes(pickle.dumps(dict(CTX)))


def _setup_direct(hd: str):
    import pandas as pd
    from . import direct
    from .features import build
    m, hc, ht, mt = direct.train()
    today = pd.read_parquet(ROOT / "data" / "program" / f"{hd}.parquet")
    rows = build(today, None, hc, ht, mt)
    rows["jcd"] = rows["jcd"].astype(int)
    from .analyze import load
    e = load("entries")
    e = e[e["course"].between(1, 6)][["toban", "jcd", "course", "finish"]].copy()
    e["win"] = (e["finish"] == 1).astype(float)
    e[["toban", "jcd", "course"]] = e[["toban", "jcd", "course"]].astype(int)
    loc = e.groupby(["toban", "jcd", "course"])["win"].agg(["size", "sum"])
    base = e.groupby(["jcd", "course"])["win"].mean()
    from . import nigashi
    nd, nb = nigashi.table(load("entries")[["date", "jcd", "rno", "toban", "course", "finish"]])
    rows = nigashi.add(rows, nd, nb, course_col="waku")
    rows["jcd"] = rows["jcd"].astype(int)
    # 遅れ癖＝直近40走でSTが0.22以上だった割合（F除く、20走以上）。予想の数字には使わず、見解の1行だけ（2026-12-11 オーナー決定）
    s = load("entries")[["date", "rno", "toban", "st", "st_flag"]].copy()
    s = s[(pd.to_datetime(s["date"]) < pd.to_datetime(hd)) & (s["st"] > 0) & (s["st_flag"].astype(str) != "F")]
    s = s.sort_values(["date", "rno"]).groupby("toban").tail(40)
    lr = s.assign(late=(s["st"] >= LATE_ST).astype(float)).groupby("toban")["late"].agg(["mean", "size"])
    lr = lr[lr["size"] >= 20]["mean"]
    rows["late_rate"] = rows["toban"].astype(int).map(lr.set_axis(lr.index.astype(int)))
    # 長期休養明け（前の出走から LAYOFF_DAYS 日以上あいた後、復帰して何走目か）。見解の1行だけ（2026-12-11 うちはたさん決定）
    h = load("entries")[["date", "rno", "toban"]].copy()
    h["date"] = pd.to_datetime(h["date"]); h = h[h["date"] < pd.to_datetime(hd)].sort_values(["toban", "date", "rno"])
    h["gap"] = h.groupby("toban")["date"].diff().dt.days
    last = h[h["gap"] >= LAYOFF_DAYS].groupby("toban").tail(1)[["toban", "date", "gap"]]
    cnt = h.merge(last[["toban", "date"]].rename(columns={"date": "d0"}), on="toban")
    k = cnt[cnt["date"] >= cnt["d0"]].groupby("toban").size()
    info_l = last.set_index("toban").assign(k=k)
    tb = rows["toban"].astype(int)
    rows["layoff_k"] = tb.map(info_l["k"].set_axis(info_l.index.astype(int)))
    rows["layoff_days"] = tb.map(info_l["gap"].set_axis(info_l.index.astype(int)))
    CTX.update(model=m, hc=hc, rows=rows, loc=loc, base=base)


DAYRES: dict = {}   # (日付, 場, R) → その日の結果で1コースが1着なら1.0・そうでなければ0.0（取れたものだけ）


def day_trend(hd: str, jcd: int, rno: int, fetch: bool = True):
    """その日のその場の、rno より前のレースのイン逃げ率（ボートレース日和の「場状況」）。
    まだ取っていない前のレースの結果は公式の結果ページから1枚ずつ取る（1レース1回だけ、取れなければ次の機会に）."""
    from . import review
    for r in range(1, rno):
        k = (hd, jcd, r)
        if k in DAYRES:
            continue
        o = review.RESCACHE.get(k)       # 前の回・夜の保存と同じメモを使う（2026-12-11 B）
        if o is None and not fetch:
            continue
        try:
            o = o if o is not None else review.get_result(hd, jcd, r, need_pay=False)   # 1レース1回だけ取り、メモを使い回す（2026-12-11 B）
        except Exception as e:  # noqa: BLE001
            print("day_trend fetch failed", k, e, flush=True)
            continue
        w = next((b for b in range(1, 7) if o.get(f"course{b}") == 1), None)
        if w is None or not any(o.get(f"fin{b}") for b in range(1, 7)):
            continue      # まだ結果が出ていない・中止
        DAYRES[k] = 1.0 if o.get(f"fin{w}") == 1 else 0.0
    v = [DAYRES[(hd, jcd, r)] for r in range(1, rno) if (hd, jcd, r) in DAYRES]
    return (float(len(v)), (sum(v) / len(v)) if v else float("nan"))


def direct_p(jcd: int, rno: int, before: dict, hd: str | None = None):
    if not CTX or not before:
        return None
    from . import direct
    r = CTX["rows"]
    g = r[(r["jcd"] == jcd) & (r["rno"] == rno)]
    if len(g) < 5:
        return None
    day = None
    if hd and USE_DAY:
        try:
            day = day_trend(hd, jcd, rno)
        except Exception as e:  # noqa: BLE001
            print("day_trend failed", e, flush=True)
    return direct.predict(CTX["model"], g, before, CTX["hc"], day=day)


PERM = list(permutations(range(1, 7), 3))   # 記録の3連単の並び（tri・odds）


def decide(race: dict, hd: str) -> str:
    jcd, rno, tgt = race["jcd"], race["rno"], race["target"]
    before, odds = live.fetch_race(hd, jcd, rno, "pre")
    LIVE_B.append(before); LIVE_O.append(odds)   # 記録係（live）の締切前の記録はこれを使う（2026-12-11 A、取り直さない）
    p0 = {int(k): v for k, v in race["p"].items()}
    p, notes = adjust(p0, before)
    try:
        pd_ = direct_p(jcd, rno, before, hd)
    except Exception as e:  # noqa: BLE001
        print("direct model failed", e, flush=True)
        pd_ = None
    if pd_:
        p = {w: pd_.get(w, 0.0) for w in p0}
        s = sum(p.values()) or 1
        p = {w: v / s for w, v in p.items()}
    nm = {int(k): v for k, v in race["names"].items()}

    tt = None
    if PLACEB and pd_ and CTX:      # 締切前の1着率で2・3着を出し直す（案B、2026-12-12）
        try:
            from . import direct, placeb
            g = CTX["rows"][(CTX["rows"]["jcd"] == jcd) & (CTX["rows"]["rno"] == rno)]
            tt = placeb.tri(PLACEB, direct.prepare(g, before, CTX["hc"]), p)
        except Exception as e:  # noqa: BLE001
            print("placeb failed, fallback to tri_table", e, flush=True)
            tt = None
    src = "B"
    if not tt or len(tt) < 60:
        tt = tri_table(race, p0, p); src = "A"
    cands = []
    for a, b, c in permutations(range(1, 7), 3):
        if tgt and tgt not in (a, b):  # 狙いの艇が1着か2着（狙いが無いレースは全部）
            continue
        o = odds.get(f"t{a}-{b}-{c}")
        if not o:
            continue
        pr = tt.get((a, b, c), 0.0)
        cands.append(("3連単", f"{a}-{b}-{c}", pr, o, pr * o * drop(pr, o)))
    trios = [] if "3連複" not in KINDS else ([tuple(sorted((tgt, b, c))) for i, b in enumerate([w for w in range(1, 7) if w != tgt])
              for c in [w for w in range(1, 7) if w != tgt][i + 1:]] if tgt else
             [(a, b, c) for a in range(1, 7) for b in range(a + 1, 7) for c in range(b + 1, 7)])
    for a, b2, c2 in trios:
        o = odds.get(f"f{a}={b2}={c2}")
        if not o:
            continue
        pr = sum(tt.get(k, 0.0) for k in permutations((a, b2, c2)))
        cands.append(("3連複", f"{a}={b2}={c2}", pr, o, pr * o * drop(pr, o)))

    mk = market_head(odds)
    skips = head_skips(p, mk, course_n(jcd, rno))
    info = race_info(jcd, rno)
    msg_plan = plan_message(cands, p, force=race.get('force', False), skips=skips, mk=mk, tt=tt, info=info, nm=nm)
    if LAST:   # 夜のレポートで「クロと市場の1着の見立て」を比べるため
        LAST.update(p={w: round(v, 3) for w, v in p.items()}, mk={w: round(v, 3) for w, v in mk.items()},
                    skip={w: str(v) for w, v in skips.items()},
                    # 試算を本番と同じ数字でやり直せるように（2026-12-12 うちはたさん了承）。並びは PERM（1-2-3, 1-2-4 … 6-5-4）
                    p0={w: round(v, 3) for w, v in p0.items()}, tri_src=src,
                    tri=[round(tt.get(k, 0.0), 5) for k in PERM],
                    odds=[(round(float(odds[f"t{a}-{b}-{c}"]), 1) if odds.get(f"t{a}-{b}-{c}") else None) for a, b, c in PERM])
    try:
        view = detail_view(p0, p, before, tgt, nm, notes, msg_plan, race.get("st", {}), info, tt, jcd, race.get("kim")) if info else None
    except Exception as e:  # noqa: BLE001
        print("detail_view failed", e, flush=True)
        view = None
    if not view:
        view = make_view(p0, p, before, tgt, nm, notes, msg_plan, race.get("st", {}))
    tag = "🔎 全レース検索でヒット\n" if not tgt else ""
    head = f"{tag}🚤 {JCD[jcd]}{rno}R（{race['deadline']}締切）{race.get('race_name','')}"
    if tgt:
        head += f"\n狙い：{tgt}号艇 {nm.get(tgt,'')}\nクロの1着率 {p0[tgt]*100:.0f}%→直前情報で {p[tgt]*100:.0f}%"
    msg = f"{head}\n\n{msg_plan}\n\n📝 **クロの見解**\n{view}"   # 買い目を先に（2026-12-12 うちはたさん指定）
    if race.get("only_buy") and "✅" not in msg_plan:
        return ""      # 全レース検索は条件を満たしたときだけ通知
    return msg


CLS = {1: "A1", 2: "A2", 3: "B1", 4: "B2"}


def race_info(jcd: int, rno: int) -> dict:
    """朝の特徴（選手の地力・コース別成績・平均ST・モーター）を艇番ごとに."""
    if not CTX:
        return {}
    r = CTX["rows"]
    g = r[(r["jcd"] == jcd) & (r["rno"] == rno)]
    out = {}
    for _, x in g.iterrows():
        out[int(x["waku"])] = {k: (None if x.get(k) is None or x.get(k) != x.get(k) else x.get(k)) for k in (
            "cls", "nat_win", "loc_win", "c_win", "c_top2", "c_st", "a_st", "motor_no", "motor_2r",
            "m_res", "m_res30", "m_tres30", "m_res_rank", "toban", "nig", "s_avg", "s_n", "c_n", "late_rate",
                    "layoff_k", "layoff_days")}
    return out


def _lv(v, good, bad):
    return "良い" if v is not None and v >= good else ("悪い" if v is not None and v <= bad else "平均的")


KIM_TAB: dict = {}   # 決まり手ごとの2・3着の枠の割合（朝の picks の kim_tab）。loop で読み込む


SLUMP = {"A1": 5.5, "A2": 4.8}   # 級別のわりに今の勝率が低いとき「不調」と書く（2026-12-12）
SLOW_GAP = 0.08                  # 展示STが外の隣より .08 以上遅いとき展開に書く（2026-12-12）


def _kim_short(kim, w, name):
    """決まり手の見立てを短く（2026-12-12 うちはたさん指摘「長い」）：上位2つの決まり手と、1つ目のときの2着."""
    from .kimarite import KNAME, VIEW_MIN_WINS
    d = (kim or {}).get(str(w))
    if not d:
        return ""
    pk = sorted(((int(k), v) for k, v in d["pk"].items()), key=lambda z: -z[1])
    s = f"{w}号艇{name}が勝つなら" + "・".join(f"{KNAME[k]}{v*100:.0f}%" for k, v in pk[:2])
    if d["n"] < VIEW_MIN_WINS:
        s += "（本人の勝ちが少なく場の傾向）"
    t = KIM_TAB.get(f"{w}-{pk[0][0]}") if pk else None
    if t:
        b2 = sorted(((int(b), x) for b, x in t["b2"].items()), key=lambda z: -z[1])[:2]
        s += f"。{KNAME[pk[0][0]]}なら2着は" + "・".join(f"{b}号艇{x*100:.0f}%" for b, x in b2)
    return s + "。"


def detail_view(p0, p, before, tgt, nm, notes, plan_text, avg_st, info, tt=None, jcd=None, kim=None):
    """詳しい見解：結論／展開／1着率／展示／地力／モーター／他の艇／水面／不安要素（2026-12-12 うちはたさん指定の順）."""
    L = []
    ex = {w: before.get(f"ex_st{w}") for w in range(1, 7)}
    course = {w: int(before.get(f"ex_course{w}") or w) for w in range(1, 7)}  # 記録によっては 3.0 のような小数で入る
    tj = {w: before.get(f"tenji{w}") for w in range(1, 7) if before.get(f"tenji{w}")}
    fav = max(p, key=p.get)
    buy = "✅" in plan_text
    heads = sorted({int(m) for m in re.findall(r"^・(\d)-\d-\d　", plan_text, re.M)})
    w = tgt or (heads[0] if len(heads) == 1 else fav)   # 買うときは買う組の1着の艇を中心に（2026-12-12）
    n = lambda k: f"{k}号艇{nm.get(k, '')}"  # noqa: E731
    # 本命は決めない（2026-12-12 うちはたさん決定）。1着率の高い順に並べる
    top = sorted(p, key=p.get, reverse=True)[:3]
    head = "・1着率（直前情報込み・カッコは朝）：" + "・".join(f"{n(k)} {p[k]*100:.0f}%（{p0.get(k, 0)*100:.0f}%）" for k in top) + "。"
    if tgt and tgt not in top:
        head += f"狙いの{n(tgt)}は{p[tgt]*100:.0f}%（朝{p0.get(tgt, 0)*100:.0f}%）。"
    L.append(head)

    # 展示（スタートと足）
    a = info.get(w, {})
    avg = a.get("c_st") or a.get("a_st") or (avg_st or {}).get(str(w))
    parts = []
    if ex.get(w) is not None:
        e = abs(ex[w])
        t = f"スタート展示は{'F' if ex[w] < 0 else ''}.{int(round(e*100)):02d}"
        if avg:
            if e <= avg - 0.04:
                t += f"。{course[w]}コースの本番平均.{int(round(avg*100)):02d}より踏み込めている"
            elif e >= avg + 0.04:
                t += f"。本番平均.{int(round(avg*100)):02d}より遅く、展示は様子見の可能性"
            else:
                t += f"で、本番平均.{int(round(avg*100)):02d}とほぼ同じ。いつもどおり"
        parts.append(t)
    if tj and w in tj:
        order = sorted(tj, key=tj.get)
        rank = order.index(w) + 1
        if rank == 1 and len(order) > 1:
            parts.append(f"展示タイムは{tj[w]:.2f}で1番、2番手に{tj[order[1]] - tj[w]:.2f}秒差")
        else:
            parts.append(f"展示タイムは{tj[w]:.2f}で{rank}番手（1番は{order[0]}号艇の{tj[order[0]]:.2f}）")
    if parts:
        L.append(f"・展示：{n(w)}の" + "。".join(parts) + "。")

    # 選手の地力
    if a:
        cls = CLS.get(int(a["cls"])) if a.get("cls") else None
        t = f"・地力：{n(w)}は" + (f"{cls}・" if cls else "") + (f"全国勝率{a['nat_win']:.2f}" if a.get("nat_win") else "")
        if a.get("c_win") is not None:
            t += f"、{course[w]}コースの1着率{a['c_win']*100:.0f}%・2連対率{(a.get('c_top2') or 0)*100:.0f}%"
        if cls and a.get("nat_win") and a["nat_win"] < SLUMP.get(cls, 0):   # 級別は前期の成績（2026-12-12 うちはたさん指摘：鰐部 A1・3.72）
            t += f"。級別は前期の{cls}だが、今の勝率は{a['nat_win']:.2f}で不調"
        nat = {k: v.get("nat_win") or 0 for k, v in info.items()}
        if nat:
            top = max(nat, key=nat.get)
            if top != w:
                t += f"。メンバー最上位は{n(top)}（勝率{nat[top]:.2f}）"
            else:
                t += "で、メンバーで一番の実力"
        L.append(t + "。")

    # モーター（選手の腕を差し引いた本来の力）
    if a.get("motor_no"):
        t = (f"・モーター：{n(w)}の{int(a['motor_no'])}号機は、公表の2連率{a.get('motor_2r') or 0:.0f}%。"
             f"選手の腕を差し引いた本来の力は{_lv(a.get('m_res'), 0.04, -0.04)}、直近30日は{_lv(a.get('m_res30'), 0.04, -0.04)}")
        best = max(info, key=lambda k: info[k].get("m_res") or -9)
        if best != w and (info[best].get("m_res") or 0) >= 0.04:
            t += f"。本来の力が一番強いのは{n(best)}の{int(info[best]['motor_no'])}号機"
        L.append(t + "。")

    # 他の艇の気配
    others = []
    for k in range(1, 7):
        if k == w or ex.get(k) is None:
            continue
        av = (info.get(k) or {}).get("c_st") or (info.get(k) or {}).get("a_st")
        e = abs(ex[k])
        if av and e <= av - 0.05:
            others.append(f"{n(k)}は展示{'F' if ex[k] < 0 else ''}.{int(round(e*100)):02d}で平均.{int(round(av*100)):02d}より踏み込めている")
        elif av and e >= av + 0.06:
            others.append(f"{n(k)}は展示{'F' if ex[k] < 0 else ''}.{int(round(e*100)):02d}と遅め")
    if tj:
        best_t = min(tj, key=tj.get)
        if best_t != w:
            others.append(f"展示タイム1番は{n(best_t)}（{tj[best_t]:.2f}）で足は上位")
    if others:
        L.append("・他の艇：" + "。".join(others[:3]) + "。")

    # 水面
    wind, wave = before.get("wind"), before.get("wave")
    if wind is not None:
        t = f"・水面：風{wind:.0f}m" + (f"・波{wave:.0f}cm" if wave is not None else "")
        if wind >= 5:
            t += "。ターンが流れやすく、2・3着は荒れる可能性あり"
        elif wind <= 2:
            t += "で穏やか。実力どおりの決着になりやすい"
        else:
            t += "で影響は小さめ"
        L.append(t + "。")

    # 不安要素（オーナー指定 2026-12-09：見解に入れる）
    risk = []
    jc = jcd
    tb = a.get("toban")
    if jc and tb and "loc" in CTX:
        try:
            nn, ww = CTX["loc"].loc[(int(tb), int(jc), int(course[w]))]
            bs = CTX["base"].loc[(int(jc), int(course[w]))]
            if nn >= 3 and ww / nn < (a.get("c_win") or 0) - 0.1:
                risk.append(f"{n(w)}は当地の{course[w]}コースで{int(nn)}走{int(ww)}勝（{ww/nn*100:.0f}%）と、普段より勝てていない")
            if course[w] == 1 and bs < 0.52:
                risk.append(f"この場は1コースが勝ちにくい水面（1コース1着率{bs*100:.0f}%）")
        except KeyError:
            pass
    if ex.get(w) is not None and ex[w] < 0:
        risk.append(f"{n(w)}は展示でフライング。本番は慎重になってスタートが遅れるかも")
    # 遅れ癖（2026-12-11 オーナー決定：予想の数字は変えず、見解に1行）
    lw = a.get("late_rate")
    if lw is not None and lw >= LATE_WARN:
        tail = "。1コースで遅れると外の艇に攻められやすい" if course[w] == 1 else ""
        risk.insert(0, f"{n(w)}は遅れ癖あり（直近40走でSTが.{int(LATE_ST*100)}以上が{lw*100:.0f}%）{tail}")
    lk, ld = a.get("layoff_k"), a.get("layoff_days")
    if lk is not None and lk == lk and lk + 1 <= LAYOFF_SHOW:
        risk.insert(0, f"{n(w)}は長期休養明け（{int(ld)}日空いて復帰{int(lk)+1}走目）。休養明けは選手による差が大きく、予想がぶれやすい")
    if avg and avg >= 0.16:
        quick = [k for k in range(1, 7) if k != w and ((info.get(k) or {}).get("c_st") or 1) <= avg - 0.02]
        if quick:
            risk.append(f"{n(w)}は普段の本番STが.{int(round(avg*100)):02d}と遅め。{('・'.join(str(k) for k in quick[:2]))}号艇のほうがスタートは早い")
    if tj and w in tj and sorted(tj, key=tj.get).index(w) >= 3:
        risk.append(f"{n(w)}の展示タイムは下位で、足に不安")
    if (a.get("m_res") or 0) <= -0.04 or (a.get("m_res30") or 0) <= -0.05:
        risk.append(f"{n(w)}のモーターは本来の力か直近の調子が下位")
    hot = [k for k in range(1, 7) if k != w and ((info.get(k) or {}).get("m_res30") or 0) >= 0.06]
    for k in hot[:2]:
        extra = "。展示タイムも1番" if tj and min(tj, key=tj.get) == k else ""
        risk.append(f"{n(k)}のモーターは直近30日の調子がかなり良い{extra}")
    if course[w] == 1:
        for k in range(2, 4):
            nv = (info.get(k) or {}).get("nig")
            if nv is not None and course.get(k) == k and nv <= 0.50:
                risk.append(f"{k}コースの{n(k)}は逃し率{nv*100:.0f}%と低く、インを残しにくい相手")
    if p.get(w, 0) < 0.5:
        risk.append(f"{n(w)}の1着率は{p[w]*100:.0f}%で、勝ち切るのは簡単ではない" if w != fav else f"1着率トップの{n(w)}でも{p[w]*100:.0f}%の混戦")
    if wind is not None and wind >= 5:
        risk.append("風が強く、ターンが流れてインが残しにくい")
    if risk:
        L.append("・⚠ 不安要素：" + "。".join(risk[:5]) + "。")
    if course[w] != 1:   # 1コースの艇の遅れ癖は、狙いの艇には攻めるチャンス（2026-12-11 オーナー：尼崎8R）
        k1 = next((k for k in range(1, 7) if course.get(k) == 1), None)
        l1 = (info.get(k1) or {}).get("late_rate") if k1 else None
        if l1 is not None and l1 >= LATE_WARN:
            L.append(f"・スタート：1コースの{n(k1)}は遅れ癖あり（直近40走でSTが.{int(LATE_ST*100)}以上が{l1*100:.0f}%）。遅れれば{n(w)}が攻めるチャンス。")

    # 展開（従来の文章を流用）
    base = make_view(p0, p, before, tgt, nm, notes, plan_text, avg_st)
    i = base.find("展開")
    if i >= 0:
        j = min([k for k in (base.find("風", i), base.find("オッズとの", i), base.find("ただし", i)) if k > 0] or [len(base)])
        t = base[i:j]
        # 展示で大きく遅れた艇（2026-12-12 うちはたさん指摘：2号艇の展示.25を無視して「横一線」と書いていた）
        slow = []
        byc = {c: k for k, c in course.items()}
        for c in range(1, 6):
            kc, ko = byc.get(c), byc.get(c + 1)
            if kc is None or ko is None or ex.get(kc) is None or ex.get(ko) is None:
                continue
            if abs(ex[kc]) - abs(ex[ko]) >= SLOW_GAP:
                slow.append(f"{c}コースの{n(kc)}は展示.{int(round(abs(ex[kc])*100)):02d}と外の{ko}号艇より遅く、"
                            + ("本番も遅れれば外から攻められやすい" if c == 1 else f"本番も遅れれば壁にならず、{c+1}コースの{ko}号艇が攻めやすい形"))
        if slow:
            t = t.replace("スタートはほぼ横一線で", "普段の本番STではほぼ互角で").replace("スタートはほぼ横一線。", "普段の本番STではほぼ互角。")
            t += "。".join(slow[:2]) + "。"
        if tt:
            sc = {}
            for (x, y, z), v in tt.items():
                if x == w:
                    sc[y] = sc.get(y, 0) + v
                    sc[z] = sc.get(z, 0) + v
            cand = [k for k in sorted(sc, key=sc.get, reverse=True)][:2]
            if cand:
                t += f"{n(w)}が勝つときの2・3着の候補は{'と'.join(n(k) for k in cand)}。"
        L.append("・" + t)
    if kim:
        try:
            kt = _kim_short(kim, w, nm.get(w, ""))
            if kt:
                L.append("・決まり手の見立て：" + kt)
        except Exception as e:  # noqa: BLE001
            print("kimarite view failed", e, flush=True)
    # 結論：なぜ買うか／見送るか（2026-12-12 うちはたさん指摘：理由が無く、⚠とつながっていなかった）
    mk = (LAST.get("mk") or {}) if isinstance(LAST, dict) else {}
    evm = re.search(r"期待値[：:]?\s*([0-9.]+)", plan_text)
    ev = float(evm.group(1)) if evm else None
    if buy:
        t = f"{n(w)}の1着から買い。クロの1着率{p.get(w, 0)*100:.0f}%"
        if mk.get(w):
            t += f"に対して市場は{mk[w]*100:.0f}%" + ("で、クロのほうが高く見ている" if p.get(w, 0) > mk[w] * 1.05 else "")
        if ev is not None:
            t += f"。オッズを掛けた期待値は{ev:.2f}で、基準{RELAX_EV_MIN}を上回る"
        if risk:
            t += "。下の⚠の不安要素も込みで計算した確率なので、それを見込んでも割に合うという判断"
        L.append("・結論：" + t + "。")
    else:
        t = "どの組もオッズに比べて当たる確率が足りず、見送り"
        if ev is not None:
            t += f"（いちばん良い組でも期待値{ev:.2f}、基準{RELAX_EV_MIN}）"
        if mk.get(fav):
            t += f"。1着率トップの{n(fav)}はクロ{p[fav]*100:.0f}%・市場{mk[fav]*100:.0f}%"
        L.append("・結論：" + t + "。")
    # 並び順：結論→展開（決まり手の見立て）→1着率→展示→…（2026-12-12 うちはたさん指定）
    first = [x for x in L if x.startswith("・結論")] + [x for x in L if x.startswith(("・展開", "・決まり手の見立て"))]
    return _blocks(first + [x for x in L if x not in first])


def _blocks(lines: list[str]) -> str:
    """見解を見出しごとに区切り、文ごとに改行する（2026-12-12 うちはたさん指定「行で区切って見やすく」）."""
    out = []
    for x in lines:
        t = x.lstrip("・").strip()
        if t.startswith("展開は、"):
            lab, body = "展開", t[len("展開は、"):]
        elif "：" in t[:20]:
            lab, body = t.split("：", 1)
        else:
            lab, body = "", t
        sents = [z + "。" for z in body.split("。") if z.strip()]
        if lab.startswith("1着率"):
            sents = [z for z in body.rstrip("。").split("・") if z.strip()]
        out.append((f"**{lab}**\n" if lab else "") + "\n".join(sents))
    return "\n\n".join(out)


# 展示STは本番STの予想には当てにしにくい（2026-12-09 オーナー指定）。展示と本番の関係が選手ごとに分かるまで（夜間収集の完了まで）軽く扱う
EX_ST_USE = False    # 勝率の補正に展示STを使うか
EX_ST_W = 0.2        # 本番STの推定で展示STに置く重み（残りは普段の本番平均ST）


def _race_st(ex, avg):
    """展示STと普段の本番平均STから、本番STを推定（展示は踏み込み気味・控えめが出るので平均に寄せる）."""
    if ex is None and avg is None:
        return None
    if ex is None:
        return avg
    ex = abs(ex)
    return round(EX_ST_W * ex + (1 - EX_ST_W) * avg, 2) if avg else ex


def make_view(p0, p, before, tgt, nm, notes, plan_text, avg_st):
    """文章の最終見解：本命と狙い／展示と本番のつながり／予想されるレース展開／水面／判断."""
    out = []
    avg = {int(k): v for k, v in (avg_st or {}).items() if v}
    ex = {w: before.get(f"ex_st{w}") for w in range(1, 7)}
    course = {w: int(before.get(f"ex_course{w}") or w) for w in range(1, 7)}  # 記録によっては 3.0 のような小数で入る
    rst = {w: _race_st(ex[w], avg.get(w)) for w in range(1, 7)}
    fav = max(p, key=p.get)
    out.append("1着率の高い順：" + "・".join(f"{k}号艇{nm.get(k, '')}（{p[k]*100:.0f}%）" for k in sorted(p, key=p.get, reverse=True)[:3]) + "。")

    # 展示と本番のつながり（狙いの艇、狙いが無ければ本命）
    w = tgt or fav
    if ex.get(w) is not None:
        e = abs(ex[w])
        line = f"{w}号艇{nm.get(w, '')}は展示ST{e:.2f}"
        if ex[w] < 0:
            line += "（フライング）"
        if avg.get(w):
            a = avg[w]
            if e <= a - 0.04:
                line += f"。{course[w]}コースの本番平均{a:.2f}より踏み込めていて、本番も{rst[w]:.2f}前後の好スタートが見込める"
            elif e >= a + 0.04:
                line += f"。本番平均{a:.2f}より遅く、展示は様子見。本番は{rst[w]:.2f}前後まで上げてくる想定"
            else:
                line += f"で、本番平均{a:.2f}とほぼ同じ。いつもどおりのスタートが期待できる"
        tj = {k: before.get(f"tenji{k}") for k in range(1, 7) if before.get(f"tenji{k}")}
        if tj and w in tj:
            rank = sorted(tj, key=tj.get).index(w) + 1
            line += f"。展示タイムは{rank}番手（{tj[w]:.2f}）" + ("で足も上位" if rank <= 2 else ("で足は見劣り" if rank >= 5 else ""))
        out.append(line + "。")

    # 予想されるレース展開
    valid = {k: v for k, v in rst.items() if v is not None}
    k1 = next((k for k in range(1, 7) if course[k] == 1), 1)
    fc = course.get(fav, fav)
    if fc != 1 and fav in valid and k1 in valid:
        # 本命が1コース以外のときは、本命の勝ち方を本線にする（2026-12-11 オーナー指摘：尼崎8Rで本命2号艇なのに「1号艇の逃げが本線」と出た）
        d = round(valid[fav] - valid[k1], 2)
        lead = (f"スタートで{k1}号艇より先に出て" if d <= -0.03 else
                f"スタートでは{k1}号艇が先手だが" if d >= 0.03 else "スタートはほぼ横一線で")
        how = ("まくり・差し" if d <= -0.03 else "差し") if fc == 2 else "まくり・まくり差し"
        out.append(f"展開は、{lead}、{fc}コースの{fav}号艇{nm.get(fav, '')}の{how}が本線。{k1}号艇の逃げが対抗。")
    elif 1 in valid and len(valid) >= 4:
        inner = [k for k in valid if course[k] in (2, 3, 4)]
        fastest = min(inner, key=valid.get) if inner else None
        gap = round(valid[1] - valid[fastest], 2) if fastest else 0
        if fastest and gap >= 0.04:
            c = course[fastest]
            follow = min([k for k in valid if course[k] == c + 1], default=None)
            txt = f"展開は、{c}コースの{fastest}号艇がスタートで先手を取り、1マークは攻める形"
            if c >= 3:
                txt += f"。まくりなら外の{follow}号艇が続き、まくり差しなら1号艇が残る" if follow else "。まくり差しなら1号艇が残る"
            else:
                txt += "。差しが届けば2コース頭、届かなければ1号艇の逃げ"
            out.append(txt + "。")
        elif gap <= -0.03 or not fastest:
            out.append("展開は、1号艇がスタートで先手を取って先マイ。逃げが本線で、2着は差し・まくり差しの争い。")
        else:
            out.append(f"展開は、スタートはほぼ横一線。1号艇の逃げが本線で、{fastest}号艇のまくり差しが対抗。")
    for n in notes:
        out.append(n.replace("⚠ ", "") + "で、展開が変わる可能性あり。")

    wind = before.get("wind")
    if wind is not None:
        if wind >= 5:
            out.append(f"風{wind:.0f}mと強く、ターンが流れて荒れやすい。")
        elif wind <= 2:
            out.append(f"風{wind:.0f}mで水面は穏やか、実力どおりの決着になりやすい。")
        else:
            out.append(f"風{wind:.0f}mで影響は小さめ。")
    out.append("オッズとの釣り合いも取れていて、買いの判断。" if "✅" in plan_text
               else "ただし人気が集まりすぎていて、買うと損になるので見送り。")
    return "".join(out)


# ---------------------------------------------------------------- 買い方（オーナーの方針）
BUDGET = 2000        # 1レースの予算
HIT_TARGET = 0.33    # 3回に1回は当てる
SYN_MIN = 4.0        # 合成オッズ 4倍以上なら買い
MAX_TICKETS = 20
LONG_ODDS = 100      # 大穴の目安
LONG_EV = 2.0        # 大穴として追加をすすめる期待値


WIDE_BUDGET = 3000   # 11点以上に広げるときだけの予算（2026-12-10 夜 オーナー決定「広げる時だけ3,000円まで」）


def _budget(n: int) -> int:
    return WIDE_BUDGET if n > OFFICIAL_MAX_N else BUDGET


def _stakes(sel):
    """合成オッズの考え方：どれが当たっても払戻がほぼ同じになるよう、オッズに反比例で配分（100円単位）.
    予算は10点までは BUDGET、11点以上は WIDE_BUDGET."""
    b = _budget(len(sel))
    inv = [1 / o for _, _, _, o, _ in sel]
    tot = sum(inv)
    st = [max(100, int(round(b * x / tot / 100)) * 100) for x in inv]
    while sum(st) > b and max(st) > 100:
        i = st.index(max(st)); st[i] -= 100
    return st


KINDS = ("3連単",)          # 買い目に使う券種（2026-12-09 夜から3連単のみ。オーナー指定）
SHOW_LONGS = False           # 大穴の追加提案（2026-12-09 夜からいったん止める。オーナー指定）
RELAX_HIT_MIN = 0.15         # 正式な条件（2026-12-10 から、オーナー指定）：的中率15%以上
RELAX_EV_MIN = 1.2           # 正式な条件：期待値（予想の確率×100円単位に丸めた配分×下落見込みのオッズ）1.2以上
OFFICIAL_MAX_N = 10          # 正式な条件：10点まで
OTHER_HEAD_EV_MIN = 1.2      # 本命は決めず、どの艇の1着も同じ基準（2026-12-12 うちはたさん決定。2026-12-10〜12-11 は本命以外1.5）
ORDERS = ("prob",)           # 買い目の足し方：prob＝当たりやすい順、ev＝1点ごとの期待値順
WIDE_MAX_N = 20              # 高配当のときは広げてよい（2026-12-10 オーナー了承。期待値が上がるときだけ選ばれる）
MKT_RATIO_MAX = 1.8          # クロの1着率が市場の見立ての1.8倍以上の艇は1着で買わない（2026-12-10 オーナー了承）
MIN_COURSE_N = 20            # そのコースの出走がこれ未満の艇は1着で買わない（データ不足ルール、2026-12-10）


def market_head(odds: dict) -> dict[int, float]:
    """3連単オッズから市場の1着率（1着ごとの 1/オッズ の合計を正規化）."""
    m = {h: 0.0 for h in range(1, 7)}
    for k, o in odds.items():
        if k.startswith("t") and o and o == o and o > 0:
            m[int(k[1])] += 1 / o
    s = sum(m.values()) or 1
    return {h: v / s for h, v in m.items()}


def head_skips(p: dict[int, float], mk: dict[int, float] | None, cn: dict[int, float] | None) -> dict[int, str]:
    """1着で買わない艇と理由（データ不足／市場との食い違い）."""
    out = {}
    for h, v in p.items():
        n = (cn or {}).get(h)
        if n is not None and n == n and n < MIN_COURSE_N:
            out[h] = f"データ不足：{h}号艇は{h}コースの出走が{int(n)}走しかないため、1着の組は買いません"
        elif mk and mk.get(h, 0) > 0 and v / mk[h] >= MKT_RATIO_MAX and v >= 0.05:
            out[h] = f"{h}号艇の1着はクロ{v*100:.0f}%・市場{mk[h]*100:.0f}%で食い違いが大きく、1着の組は買いません"
    return out


def course_n(jcd: int, rno: int) -> dict[int, float]:
    """艇番ごとの、その枠のコースでの出走数（前日まで）."""
    if not CTX:
        return {}
    r = CTX["rows"]
    g = r[(r["jcd"] == jcd) & (r["rno"] == rno)]
    return {int(w): float(n) for w, n in zip(g["waku"], g["c_n"])}


def plan(cands, kind, target=None, max_n=None, head=None, order="prob"):
    """当たりやすい順に買い目を足して、的中率 target に届く組を作る.
    head を指定すると、その艇の1着の組だけで作る（1号艇以外の1着も候補に出すため）."""
    target = target or HIT_TARGET
    max_n = max_n or MAX_TICKETS
    pool = [x for x in cands if x[0] == kind and (head is None or x[1][0] == str(head))]
    if order == "ev":   # 1点ごとの期待値が高い順（売れすぎの組を避ける。極端な大穴は P_MIN で除く）
        pool = sorted([x for x in pool if x[2] >= P_MIN], key=lambda x: -x[4])
    else:
        pool = sorted(pool, key=lambda x: -x[2])  # 当たりやすい順
    sel, hit = [], 0.0
    for x in pool:
        if hit >= target or len(sel) >= max_n:
            break
        sel.append(x); hit += x[2]
    if not sel:
        return None
    syn = 1 / sum(1 / x[3] for x in sel)          # 今のオッズでの合成オッズ（100円単位に丸める前）
    syn_d = syn * DROP                              # 締切直前の下落を見込んだ合成オッズ
    st = _stakes(sel)                               # 100円単位に丸めた実際の配分での期待値
    ev = sum(x[2] * s * x[3] * drop(x[2], x[3]) for x, s in zip(sel, st)) / sum(st)  # 組ごとの下落見込み
    return {"kind": kind, "sel": sel, "hit": hit, "syn": syn, "syn_d": syn_d, "ev": ev}


LAST = {}   # 直近の判断（答え合わせ用に記録する）


def _rec(x):
    if not x:
        return None
    st = _stakes(x["sel"])
    return {"kind": x["kind"], "hit": round(x["hit"], 4), "syn": round(x["syn"], 2), "ev": round(x.get("ev", 0), 3),
            "sel": [[c, round(o, 1), s] for (_, c, _, o, _), s in zip(x["sel"], st)]}


def reason_lines(best, p, mk=None, tt=None, info=None, nm=None) -> list[str]:
    """買い目の根拠（2026-12-10 オーナー指定）：1着の見立て／2・3着の理由／点数／期待値."""
    mk, info, nm = mk or {}, info or {}, nm or {}
    sel = best["sel"]
    heads = sorted({int(x[1][0]) for x in sel})
    fav = max(p, key=p.get) if p else None
    who = lambda w: f"{w}号艇{(' ' + nm[w]) if nm.get(w) else ''}"  # noqa: E731
    pc = lambda w: f"クロ{p.get(w, 0)*100:.0f}%" + (f"・市場{mk[w]*100:.0f}%" if mk.get(w) else "")  # noqa: E731
    out = ["🎯 **買い目の根拠**"]
    h1 = "・".join(f"{who(h)}（{pc(h)}）" for h in heads)
    if fav in heads:
        extra = ""
        if mk.get(fav) and p[fav] > mk[fav] * 1.1:
            extra = "。市場の見立てより高く、オッズに妙味があります"
        out.append(f"・1着：{h1}{extra}")
    else:
        out.append(f"・1着：{h1}。1着率は{who(fav)}（{pc(fav)}）のほうが高いですが、オッズを掛けた期待値はこちらが上です")
    if tt and len(heads) == 1:
        h = heads[0]
        ph = sum(v for k, v in tt.items() if k[0] == h) or 1
        for pos, lab in ((1, "2着"), (2, "3着")):
            cnt = {}
            for x in sel:
                w = int(x[1].split("-")[pos])
                cnt[w] = cnt.get(w, 0) + 1
            cands = sorted(cnt, key=lambda w: -sum(v for k, v in tt.items() if k[0] == h and k[pos] == w))[:3]
            parts = []
            for w in cands:
                q = sum(v for k, v in tt.items() if k[0] == h and k[pos] == w) / ph
                parts.append(f"{w}号艇（{q*100:.0f}%）")
            line = f"・{lab}：" + "、".join(parts) + f"　※{h}号艇が勝ったときに{lab}になる確率"
            w0 = cands[0] if cands else None
            i = info.get(w0, {}) if w0 else {}
            notes = []
            if i.get("c_top2") is not None:
                notes.append(f"{w0}号艇は{w0}コース2連対率{i['c_top2']*100:.0f}%")
            if i.get("s_avg") is not None and (i.get("s_n") or 0) >= 2:
                notes.append(f"節間平均{i['s_avg']:.1f}着")
            if notes and pos == 1:
                line += "。" + "・".join(notes)
            out.append(line)
    n = len(sel)
    if n > OFFICIAL_MAX_N:
        out.append(f"・点数：高配当が見込めるため{n}点まで広げ、的中率{best['hit']*100:.0f}%にしました")
    else:
        out.append(f"・点数：{n}点で的中率{best['hit']*100:.0f}%。これ以上足すと当たる確率に比べてオッズが低く、期待値が下がるので絞りました")
    base = RELAX_EV_MIN if fav in heads else OTHER_HEAD_EV_MIN
    out.append(f"・期待値：{best['ev']:.2f}（基準{base}）")
    return out


def plan_message(cands, p, force=False, skips=None, mk=None, tt=None, info=None, nm=None):
    skips = skips or {}
    cands = [x for x in cands if int(x[1][0]) not in skips]
    plans = [x for x in (plan(cands, k) for k in KINDS) if x]
    ok = [x for x in plans if x["hit"] >= HIT_TARGET * 0.9 and x["syn_d"] >= SYN_MIN]
    # 正式な条件（2026-12-10 から、オーナー指定）：的中率15%以上・期待値1.2以上（100円単位に丸めた後）・10点まで。
    # 全体で当たりやすい順の組に加えて、艇ごとの1着の組も作る（1号艇以外の1着も候補に出すため）
    rel, tried = [], []
    fav = max(p, key=p.get) if p else None
    for kind in KINDS:
        for head in (None, 1, 2, 3, 4, 5, 6):
            for th, mx in [(t, OFFICIAL_MAX_N) for t in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)] + \
                          [(t, WIDE_MAX_N) for t in (0.40, 0.45, 0.50, 0.60)]:
              for order in ORDERS:
                x = plan(cands, kind, th, max_n=mx, head=head, order=order)
                if not x or x["hit"] < th * 0.95 or sum(_stakes(x["sel"])) > _budget(len(x["sel"])):
                    continue
                tried.append(x)
                # 見解の本命と違う艇の1着だけの組は、期待値の基準を上げる（2026-12-10 オーナー決定）
                evmin = RELAX_EV_MIN if fav is None or fav in {int(c[1][0]) for c in x["sel"]} else OTHER_HEAD_EV_MIN
                if x["hit"] >= RELAX_HIT_MIN and x["ev"] >= evmin:
                    rel.append(x)
    LAST.clear()
    LAST.update(cur=_rec(max(ok, key=lambda x: x["syn_d"] * x["hit"]) if ok else None),
                rel=_rec(max(rel, key=lambda x: x["ev"]) if rel else None))
    ok = list(rel)          # 旧条件（cur）は比べるために記録だけ続ける
    plans = sorted(tried, key=lambda x: -x["ev"])[:1] or plans
    if force and not ok:
        ok = plans
    lines = []
    if ok:
        best = max(ok, key=lambda x: x["ev"])
        st = _stakes(best["sel"])
        pays = [int(s * o) for (_, _, _, o, _), s in zip(best["sel"], st)]
        lines.append(f"✅ **買い**：{best['kind']} {len(best['sel'])}点・計{sum(st):,}円")
        lines.append(f"的中率 約{best['hit']*100:.0f}%／合成オッズ {best['syn']:.1f}倍")
        lines.append(f"当たったときの払戻：約{min(pays):,}円〜{max(pays):,}円")
        try:
            reasons = reason_lines(best, p, mk, tt, info, nm)
        except Exception as e:  # noqa: BLE001
            print("reason_lines failed", e, flush=True)
            reasons = []
        for (k, c, pr, o, ev), s in sorted(zip(best["sel"], st), key=lambda z: [int(x) for x in z[0][1].replace("=", "-").split("-")]):
            lines.append(f"・{c}　{o:.1f}倍　{s:,}円")
        if reasons:
            lines.append("")
            lines.extend(reasons)
    else:
        lines.append("🙅 **見送り**：オッズが低すぎて、買うと損になる判断です")
        for v in skips.values():
            lines.append(f"⚠ {v}")
        for x in plans:
            lines.append(f"（{x['kind']}：いちばん良い組でも的中率{x['hit']*100:.0f}%・期待値{x.get('ev', x['hit'] * x['syn_d']):.2f}で、"
                         f"基準（的中率{RELAX_HIT_MIN*100:.0f}%以上・期待値{RELAX_EV_MIN}以上）に届かず）")
    if not SHOW_LONGS:      # 大穴の追加提案は 2026-12-09 夜からいったん止めている（オーナー指定）
        return "\n".join(lines)
    chosen = {c for x in ok for _, c, _, _, _ in x["sel"]} if ok else set()
    longs = sorted([x for x in cands if x[3] >= LONG_ODDS and x[4] >= LONG_EV and x[2] >= 0.004
                    and x[1] not in chosen], key=lambda x: -x[4])[:3]
    if longs:
        lines.append("\n💥 **大穴の期待あり**：予算を超えても追加で買う価値あり")
        for k, c, pr, o, ev in longs:
            lines.append(f"・{k} {c}　{o:.1f}倍　100円")
    return "\n".join(lines)


LOG, SAVED = [], [time.time()]
LIVE_B, LIVE_O = [], []   # 締切前に取った直前情報・オッズ（data/live に記録として残す。2026-12-11 A）


def save_live(hd: str):
    """取った直前情報・オッズを data/live に小さなファイルで残す（記録係 live は締切前の分を取らなくなったため）."""
    import pandas as pd
    for kind, buf in (("before", LIVE_B), ("odds", LIVE_O)):
        rows = [x for x in buf if x]
        buf.clear()
        if not rows:
            continue
        df = pd.DataFrame(rows)
        day = str(df["date"].iloc[0])
        f = live.LIVE / kind / day[:7] / f"{day}_{live.now():%H%M%S}_p.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        for c in df.columns:
            if df[c].dtype == "float64":
                df[c] = df[c].astype("float16" if kind == "odds" else "float32")
        df.to_parquet(f, compression="zstd", compression_level=19, index=False)
PENDING = []          # [作る時刻, 判断の記録]：買ったレースの振り返り待ち
REVIEW_AFTER = 30     # 締切から何分後に振り返りを作るか（2026-12-10 オーナー指定「30分後とか」）
REVIEW_GIVEUP = 90    # 結果が出ないまま締切からこの分数を過ぎたらあきらめる


def flush_reviews(hd: str, wait: bool = False):
    """時刻を過ぎた振り返りを、結果ページから着順・配当を取って data/review/races/ に保存（wait=True なら残りを待って全部）."""
    from . import review
    while PENDING:
        for item in list(PENDING):
            due, x = item
            if live.now() < due:
                continue
            try:
                r = review.get_result(hd, x["jcd"], x["rno"])
            except Exception as e:  # noqa: BLE001
                print("race review fetch failed", x["jcd"], x["rno"], e, flush=True)
                r = {}
            late = live.now() > due + timedelta(minutes=REVIEW_GIVEUP - REVIEW_AFTER)
            if r.get("t") or late:
                try:   # Discord には送らない（2026-12-10 オーナー指定「振り返りはクロの中だけ、Discord は予想だけ」）
                    f = ROOT / "data" / "review" / "races" / f"{hd[:4]}-{hd[4:6]}" / f"{hd}_{x['jcd']:02d}_{x['rno']:02d}.md"
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(review.race_review(x, r) + "\n")
                except Exception as e:  # noqa: BLE001
                    print("race review failed", e, flush=True)
                PENDING.remove(item)
            else:
                item[0] = live.now() + timedelta(minutes=5)   # 結果がまだなら5分後にもう一度
        if not wait or not PENDING:
            return
        time.sleep(60)


def save_log(hd: str):
    """判断の記録を小さなファイルで保存（答え合わせで使う。書き直さない）."""
    import subprocess
    SAVED[0] = time.time()
    from . import review
    try:
        save_live(hd)
        cp = review.cache_save(hd)
    except Exception as e:  # noqa: BLE001
        print("save live/cache failed", e, flush=True)
        cp = None
    subprocess.run(["git", "add", str(live.LIVE)], cwd=ROOT)
    if cp:
        subprocess.run(["git", "add", str(cp)], cwd=ROOT)
    if not LOG:
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0:
            subprocess.run(["git", "commit", "-qm", f"締切前の記録 {hd}"], cwd=ROOT)
            for _ in range(3):
                subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
                if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
                    break
                time.sleep(5)
        return
    d = ROOT / "data" / "review" / "picks"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{hd}_{live.now():%H%M%S}.json"
    p.write_text(json.dumps(LOG, ensure_ascii=False, separators=(",", ":")))
    LOG.clear()
    subprocess.run(["git", "add", str(p)], cwd=ROOT)
    subprocess.run(["git", "add", str(ROOT / "data" / "review" / "races")], cwd=ROOT)
    subprocess.run(["git", "commit", "-qm", f"判断の記録 {p.name}"], cwd=ROOT)
    for _ in range(3):
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)


def loop(until_hhmm: str):
    import subprocess
    if live.now().hour < 6:
        print("深夜の起動なので何もしない", flush=True)
        return
    if until_hhmm == "auto":
        until_hhmm = live.auto_until(4.5)   # 学習と答え合わせの待ち時間も1回の上限（5時間40分）に収める
    hd = live.now().strftime("%Y%m%d")
    f = ROOT / "data" / "picks" / f"{hd}.json"
    for _ in range(45):      # 朝の予想（program-today）が遅れているときは最大90分待つ
        if f.exists() or live.now().hour >= 12:
            break
        print("朝の予想を待っています", flush=True)
        time.sleep(120)
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
    if not f.exists():
        print("no picks today"); return
    js = json.loads(f.read_text())
    KIM_TAB.update(js.get("kim_tab") or {})
    from . import review as _rv
    _rv.cache_load(hd)              # 前の回が取った結果ページのメモ（2026-12-11 B）
    try:
        setup_direct(hd)
        print("direct model ready", flush=True)
    except Exception as e:  # noqa: BLE001
        print("direct model setup failed, fallback to rules:", e, flush=True)
    if USE_PLACEB:      # 2・3着の作り直し（案B）。朝に学習したモデルが無ければ今までの tri_table（2026-12-12 うちはたさん決定）
        from . import placeb
        PLACEB.clear(); PLACEB.update(placeb.load(hd) or {})
        print("placeb", "ready" if PLACEB else "missing → tri_table", flush=True)
    # TOP8の見送りも必ず送る仕組みはやめた（2026-12-11 うちはたさん決定）。全レースとも買いのときだけ送る
    races = [dict(r, only_buy=True) for r in js["races"]] if TOP8_ONLY_BUY else js["races"]
    seen = {(r["jcd"], r["rno"]) for r in races}
    races += [dict(r, only_buy=True, target=None) for r in js.get("all", []) if (r["jcd"], r["rno"]) not in seen]
    end = live.now().replace(hour=int(until_hhmm[:2]), minute=int(until_hhmm[3:]), second=0)

    def _left(r):
        h, m = map(int, r["deadline"].split(":"))
        return (live.now().replace(hour=h, minute=m, second=0) - live.now()).total_seconds() / 60
    if not [r for r in races if _left(r) >= 4.5 and live.now() < end]:
        # 予備の起動（前の回がすでに全レースを済ませた後）なら何もしない。答え合わせの二重送信も防ぐ
        print("この時間帯に残っているレースなし（予備の起動）", flush=True)
        if not (ROOT / "data" / "review" / "tonight" / f"{hd}.done").exists():
            tonight_review(hd, races)      # 前の回が答え合わせを送らずに終わっていたときだけ
        return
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
                if left >= 0.5:   # 記録だけは残す（記録係 live は締切前の分を取らないため）
                    try:
                        b, o = live.fetch_race(hd, r["jcd"], r["rno"], "pre")
                        LIVE_B.append(b); LIVE_O.append(o)
                    except Exception as e:  # noqa: BLE001
                        print("pre record failed", key, e, flush=True)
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
                if LAST:
                    LOG.append({"date": hd, "jcd": r["jcd"], "rno": r["rno"], "target": r.get("target"),
                                "at": live.now().strftime("%H:%M:%S"), "notified": bool(msg), **LAST})
                    if LOG[-1].get("rel") and bool(msg):   # 買ったレースはレース後に振り返りを送る
                        PENDING.append([t + timedelta(minutes=REVIEW_AFTER), dict(LOG[-1])])
                    LAST.clear()
                if (time.time() - SAVED[0]) > 3600:
                    save_log(hd)
                done.add(key)
        flush_reviews(hd)
        time.sleep(20)
    flush_reviews(hd, wait=True)
    save_log(hd)
    if len(done) >= len(races):
        tonight_review(hd, races)          # その日の全レースを済ませた回が答え合わせを送る
    else:
        live.chain("picks.yml", mode="loop", until="auto")   # 残りは次の回へリレー


def tonight_review(hd: str, races: list):
    """夜の回：最後のレースの確定を待って、その日の答え合わせを Discord へ."""
    import subprocess
    from . import review
    last = max(races, key=lambda r: r["deadline"])["deadline"]
    h, m = map(int, last.split(":"))
    t = live.now().replace(hour=h, minute=m, second=0) + timedelta(minutes=20)
    while live.now() < t:
        time.sleep(60)
    review.run(hd, web=True)
    try:
        review.save_results_day(hd)        # 全レースの結果も保存（チャットでの振り返りをその夜からできるように）
    except Exception as e:  # noqa: BLE001
        print("save_results_day failed", e, flush=True)
    mark = ROOT / "data" / "review" / "tonight" / f"{hd}.done"   # 二重送信を防ぐ印
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text("sent\n")
    subprocess.run(["git", "add", "data/review", "data/results"], cwd=ROOT)
    subprocess.run(["git", "commit", "-qm", f"当日の答え合わせ {hd}"], cwd=ROOT)
    for _ in range(3):
        subprocess.run(["git", "pull", "-q", "--rebase"], cwd=ROOT)
        if subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)


if __name__ == "__main__":
    if sys.argv[1] == "demo":
        hd, jcd, rno = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        race = {"jcd": jcd, "rno": rno, "deadline": "16:12", "target": 4, "race_name": "ドリーム戦", "force": True,
                "p": {str(w): v for w, v in zip(range(1, 7), [.40, .13, .14, .22, .07, .04])},
                "names": {"1": "守屋美穂", "2": "鎌倉涼", "3": "西橋奈未", "4": "三浦永理", "5": "大山千広", "6": "武井莉里佳"},
                "st": {"1": 0.13, "2": 0.15, "3": 0.15, "4": 0.15, "5": 0.16, "6": 0.17}}
        msg = "🧪【見本】12/8 尼崎12Rのデータで、条件を満たしたと仮定したサンプル（平均STは仮の値）\n\n" + decide(race, hd)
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
