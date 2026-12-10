"""1号艇以外を1着にする組だけを買ったらどうなるか（記録した直前情報・7分前オッズで試算）.

  python tools/sim_nonfav.py 20261209
条件（的中率の目標・期待値の基準・点数）を総当たりして回収率を出す。1日分なので合わせ込みに注意。
"""
import glob, json, sys
from itertools import permutations, product
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from boatdata import picks, review  # noqa: E402


def load(hd):
    day = f"{hd[:4]}-{hd[4:6]}-{hd[6:]}"
    js = json.loads((ROOT / "data" / "picks" / f"{hd}.json").read_text())
    races = {(r["jcd"], r["rno"]): r for r in js.get("all", []) + js["races"]}
    rd = lambda k: pd.concat(pd.read_parquet(f) for f in glob.glob(str(ROOT / f"data/live/{k}/{day[:7]}/{day}_*.parquet")))  # noqa
    b = rd("before"); b = b[b["phase"] == "pre"].drop_duplicates(["jcd", "rno"], keep="last")
    o = rd("odds"); o = o[o["phase"] == "pre"].drop_duplicates(["jcd", "rno"], keep="last")
    bmap = {(int(x["jcd"]), int(x["rno"])): {k: (None if pd.isna(v) else v) for k, v in x.items()} for _, x in b.iterrows()}
    picks.setup_direct(hd)
    out = []
    for _, row in o.iterrows():
        key = (int(row["jcd"]), int(row["rno"]))
        r, before = races.get(key), bmap.get(key)
        if not r or not before:
            continue
        p0 = {int(k): v for k, v in r["p"].items()}
        p, _ = picks.adjust(p0, before)
        pd_ = picks.direct_p(*key, before)
        if pd_:
            s = sum(pd_.get(w, 0.0) for w in p0) or 1
            p = {w: pd_.get(w, 0.0) / s for w in p0}
        tt = picks.tri_table(r, p0, p)
        od = {k: float(v) for k, v in row.items() if str(k).startswith("t") and "-" in str(k) and v == v and v}
        mk = picks.market_head(od)
        cn = picks.course_n(*key)
        cands = []
        for a, bb, c in permutations(range(1, 7), 3):
            o_ = od.get(f"t{a}-{bb}-{c}")
            if o_:
                pr = tt.get((a, bb, c), 0.0)
                cands.append((f"{a}-{bb}-{c}", pr, o_, pr * o_ * picks.DROP))
        out.append(dict(key=key, p=p, mk=mk, cn=cn, cands=cands))
    return out


def evaluate(races, res, hit_t, ev_min, max_n, ratio_max, pmin, one_head):
    spent = back = n = hits = 0
    for r in races:
        rr = res.get(r["key"])
        if not rr:
            continue
        best = None
        for h in range(2, 7):
            if r["cn"].get(h, 99) < picks.MIN_COURSE_N:
                continue
            if ratio_max and r["mk"].get(h) and r["p"].get(h, 0) / r["mk"][h] >= ratio_max:
                continue
            pool = sorted([x for x in r["cands"] if x[0][0] == str(h) and x[1] >= pmin], key=lambda x: -x[1])
            sel, hit = [], 0.0
            for x in pool:
                if hit >= hit_t or len(sel) >= max_n:
                    break
                sel.append(x); hit += x[1]
            if not sel or hit < hit_t * 0.95:
                continue
            st = picks._stakes([("3連単", c, pr, o, e) for c, pr, o, e in sel])
            if sum(st) > picks._budget(len(st)):
                continue
            ev = sum(x[1] * s * x[2] for x, s in zip(sel, st)) * picks.DROP / sum(st)
            if ev >= ev_min and (best is None or ev > best[0]):
                best = (ev, sel, st)
        if not best:
            continue
        _, sel, st = best
        win = next((s * rr["tp"] for x, s in zip(sel, st) if x[0] == rr.get("t")), 0)
        spent += sum(st); back += win; n += 1; hits += win > 0
    return n, hits, spent, back


if __name__ == "__main__":
    hd = sys.argv[1]
    races = load(hd)
    res = review.results(hd)
    rows = []
    for hit_t, ev_min, max_n, ratio_max, pmin in product((0.05, 0.10, 0.15, 0.20, 0.30), (1.0, 1.2, 1.5, 2.0),
                                                          (3, 5, 10, 20), (None, 1.8), (0.0, 0.01)):
        n, h, s, b = evaluate(races, res, hit_t, ev_min, max_n, ratio_max, pmin, True)
        rows.append(dict(hit_t=hit_t, ev_min=ev_min, max_n=max_n, ratio=ratio_max, pmin=pmin, races=n, hits=h,
                         spent=s, back=b, roi=b / s if s else 0))
    df = pd.DataFrame(rows)
    print("対象レース", len(races), "結果あり", sum(1 for r in races if r["key"] in res))
    print("回収率の分布：中央値", round(df.roi.median(), 2), "110%以上の条件", (df.roi >= 1.1).sum(), "/", len(df))
    print(df[df.races >= 5].sort_values("roi", ascending=False).head(15).to_string())
    print("--- 今の基準に近い条件（的中15%・期待値1.2・10点・市場比1.8・1%以上）")
    print(df[(df.hit_t == 0.15) & (df.ev_min == 1.2) & (df.max_n == 10) & (df.ratio == 1.8) & (df.pmin == 0.01)].to_string())
    df.to_csv(f"/tmp/nonfav_{hd}.csv", index=False)
