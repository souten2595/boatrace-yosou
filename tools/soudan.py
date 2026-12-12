"""相談ページ（Cloudflare Pages の試作）のデータを作る.

  python tools/soudan.py [YYYYMMDD]     # 省略時は data/picks の最新日

site/ に index.html（tools/soudan_page.html の写し）と、
site/d/<日付>/index.json（場とレースの一覧）、site/d/<日付>/<場>-<R>.json（1レース分）を書く。
site/ は git に入れない（公式データから計算した数字を含むため。デプロイは .github/workflows/pages-deploy.yml）。

中身（2026-12-11 うちはたさん指定の形）：
  - 出走表の右は「その選手の今回のコース（＝枠なり）の1着率と走数」
  - 選手データ：コース別成績・ST・勝ち方・当地・同じ枠の直近10走・今節
  - その選手がそのコースで勝ったときの2・3着（直近そのコース200走、全国2025〜と比べる）
  - X コースが勝ったとき、各コースの2・3着（その選手がそのコースにいたレース。全国比べつき）
  - 最後にクロの予想（朝の1着率・3連単120通り・決まり手の見立て）
  - 2着・3着・着外パターン（ページ上で艇ごとに 1着/2着/3着/外 を選んで絞る）
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timedelta
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from boatdata.analyze import JCD  # noqa: E402

SITE = ROOT / "site"
ORDER = list(permutations(range(1, 7), 3))
CLS = {1: "A1", 2: "A2", 3: "B1", 4: "B2"}
KIM = {1: "逃げ", 2: "差し", 3: "まくり", 4: "まくり差し", 5: "抜き", 6: "恵まれ"}
WIN_N = 200       # 選手×コースの直近の走数
NAT_FROM = "20250101"


def ymd(s) -> pd.Series:
    return pd.to_datetime(s).dt.strftime("%Y%m%d")


def load_entries(before: str) -> pd.DataFrame:
    fs = sorted((ROOT / "data" / "entries").glob("*.parquet"))
    keep = [f for f in fs if f.stem[:4] >= "2023"]
    cols = ["date", "jcd", "rno", "waku", "toban", "course", "finish", "st"]
    E = pd.concat([pd.read_parquet(f, columns=cols) for f in keep], ignore_index=True)
    E["date"] = ymd(E["date"])
    E = E[E.date < before]
    E["fin"] = pd.to_numeric(E["finish"], errors="coerce")
    E = E.dropna(subset=["course"])
    E["course"] = E["course"].astype(int)
    E["jcd"] = E["jcd"].astype(int)
    E["rno"] = E["rno"].astype(int)
    E["waku"] = E["waku"].astype(int)
    E["toban"] = E["toban"].astype(int)
    return E.drop(columns=["finish"])


def load_kim(before: str) -> pd.DataFrame:
    fs = sorted((ROOT / "data" / "races").glob("*.parquet"))
    R = pd.concat([pd.read_parquet(f, columns=["date", "jcd", "rno", "kimarite"]) for f in fs if f.stem[:4] >= "2023"])
    R["date"] = ymd(R["date"])
    R["jcd"] = R["jcd"].astype(int)
    R["rno"] = R["rno"].astype(int)
    return R[R.date < before]


def pct(a, b):
    return None if not b else round(100 * a / b, 1)


def main():
    pk = sorted((ROOT / "data" / "picks").glob("*.json"))
    hd = sys.argv[1] if len(sys.argv) > 1 else pk[-1].stem
    js = json.loads((ROOT / "data" / "picks" / f"{hd}.json").read_text())
    prog = pd.read_parquet(ROOT / "data" / "program" / f"{hd}.parquet")
    prog["jcd"] = prog["jcd"].astype(int)
    prog["rno"] = prog["rno"].astype(int)
    names = pd.read_parquet(sorted((ROOT / "data" / "racers").glob("*.parquet"))[-1]).set_index("toban")["name"].to_dict()

    E = load_entries(hd)
    K = load_kim(hd)
    # レースごとの「コース→着」と1着のコース
    wide = E.pivot_table(index=["date", "jcd", "rno"], columns="course", values="fin", aggfunc="first")
    wide.columns = [f"c{c}" for c in wide.columns]
    wide = wide.reset_index()
    wc = E[E.fin == 1][["date", "jcd", "rno", "course"]].drop_duplicates(["date", "jcd", "rno"]).rename(columns={"course": "wc"})
    wide = wide.merge(wc, on=["date", "jcd", "rno"], how="left").merge(K, on=["date", "jcd", "rno"], how="left")
    for c in range(1, 7):
        if f"c{c}" not in wide:
            wide[f"c{c}"] = np.nan

    # 全国（2025〜）：1着のコース X のとき、各コースの2着・3着の割合
    N = wide[(wide.date >= NAT_FROM) & wide.wc.notna()]
    nat = {}
    for X in range(1, 7):
        h = N[N.wc == X]
        n = len(h)
        nat[X] = {"n": n, "s": {c: pct((h[f"c{c}"] == 2).sum(), n) for c in range(1, 7) if c != X},
                  "t": {c: pct((h[f"c{c}"] == 3).sum(), n) for c in range(1, 7) if c != X}}
    # 全国のコース別1着率（出走表の比べ用）
    nat_c = {c: pct((E[(E.course == c) & (E.date >= NAT_FROM)].fin == 1).sum(), (E[(E.course == c) & (E.date >= NAT_FROM)]).shape[0]) for c in range(1, 7)}

    tobans = set(prog.toban.astype(int))
    Et = E[E.toban.isin(tobans)].merge(wide, on=["date", "jcd", "rno"], how="left").sort_values("date")
    by_t = {t: g for t, g in Et.groupby("toban")}
    three_years = (datetime.strptime(hd, "%Y%m%d") - timedelta(days=365 * 3)).strftime("%Y%m%d")

    def player(t: int, w: int, jcd: int) -> dict:
        g = by_t.get(t)
        d = {"toban": t, "name": names.get(t, str(t))}
        if g is None or not len(g):
            d["none"] = True
            return d
        # コース別（直近 WIN_N 走ずつ）
        cs = {}
        for c in range(1, 7):
            h = g[g.course == c].tail(WIN_N)
            n = len(h)
            if not n:
                continue
            cs[c] = {"n": n, "w": pct((h.fin == 1).sum(), n), "r2": pct((h.fin <= 2).sum(), n), "r3": pct((h.fin <= 3).sum(), n),
                     "st": None if h.st.isna().all() else round(float(h.st.mean()), 3)}
        d["cs"] = cs
        me = g[g.course == w].tail(WIN_N)
        wins = me[me.fin == 1]
        d["kim"] = {KIM[int(k)]: int(v) for k, v in wins.kimarite.dropna().astype(int).value_counts().items() if int(k) in KIM}
        # そのコースで勝ったときの2・3着（コース別）
        nw = len(wins)
        d["win"] = {"n": nw, "s": {c: pct((wins[f"c{c}"] == 2).sum(), nw) for c in range(1, 7) if c != w},
                    "t": {c: pct((wins[f"c{c}"] == 3).sum(), nw) for c in range(1, 7) if c != w}}
        # X コースが勝ったとき（本人はコース w）の各コースの2・3着
        wx = {}
        for X in range(1, 7):
            if X == w:
                continue
            h = me[me.wc == X]
            n = len(h)
            if not n:
                continue
            wx[X] = {"n": n, "s": {c: pct((h[f"c{c}"] == 2).sum(), n) for c in range(1, 7) if c != X},
                     "t": {c: pct((h[f"c{c}"] == 3).sum(), n) for c in range(1, 7) if c != X},
                     "out": pct((h[f"c{w}"] >= 4).sum(), n)}
        d["wx"] = wx
        # 当地（直近3年）・同じ枠の直近10走・全体の直近10走
        loc = g[(g.jcd == jcd) & (g.date >= three_years)]
        d["loc"] = {"n": len(loc), "w": pct((loc.fin == 1).sum(), len(loc)), "r2": pct((loc.fin <= 2).sum(), len(loc))}
        lw = g[g.waku == w].tail(10)
        d["last_w"] = [None if pd.isna(x) else int(x) for x in lw.fin]
        d["last"] = [None if pd.isna(x) else int(x) for x in g.tail(10).fin]
        return d

    races = []
    out = SITE / "d" / hd
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    allp = {(int(r["jcd"]), int(r["rno"])): r for r in js["all"]}
    for (jcd, rno), pr in prog.groupby(["jcd", "rno"]):
        pr = pr.sort_values("waku")
        kp = allp.get((jcd, rno), {})
        tri = kp.get("tri")
        tri = [round(x / 1e5, 6) for x in tri] if tri else None
        boats = []
        for _, b in pr.iterrows():
            w = int(b.waku)
            p = player(int(b.toban), w, jcd)
            p.update({"w": w, "cls": CLS.get(int(b.cls), "") if pd.notna(b.cls) else "", "age": int(b.age) if pd.notna(b.age) else None,
                      "branch": b.branch, "nat_win": float(round(b.nat_win, 2)) if pd.notna(b.nat_win) else None,
                      "loc_win": float(round(b.loc_win, 2)) if pd.notna(b.loc_win) else None,
                      "motor": int(b.motor_no) if pd.notna(b.motor_no) else None,
                      "motor_2r": float(round(b.motor_2r, 1)) if pd.notna(b.motor_2r) else None,
                      "series": [c for c in str(b.series_res or "") if c.strip()]})
            boats.append(p)
        rec = {"date": hd, "jcd": jcd, "venue": JCD.get(jcd, str(jcd)), "rno": rno,
               "deadline": str(pr.deadline.iloc[0] or ""), "race_name": str(pr.race_name.iloc[0] or ""),
               "day_no": int(pr.day_no.iloc[0]) if pd.notna(pr.day_no.iloc[0]) else None,
               "boats": boats, "nat": nat, "nat_c": nat_c,
               "kuro": {"p": kp.get("p"), "tri": tri, "kim": kp.get("kim"), "st": kp.get("st")}}
        (out / f"{jcd}-{rno}.json").write_text(json.dumps(rec, ensure_ascii=False, separators=(",", ":")))
        races.append({"jcd": jcd, "venue": JCD.get(jcd, str(jcd)), "rno": rno, "deadline": rec["deadline"], "race_name": rec["race_name"]})
    (out / "index.json").write_text(json.dumps({"date": hd, "races": races, "made": datetime.now().strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False))
    (SITE / "d" / "latest.json").write_text(json.dumps({"date": hd}))
    shutil.copy(ROOT / "tools" / "soudan_page.html", SITE / "index.html")
    (SITE / "robots.txt").write_text("User-agent: *\nDisallow: /\n")
    (SITE / "_headers").write_text("/*\n  X-Robots-Tag: noindex, nofollow\n  Cache-Control: no-cache\n")
    tot = sum(f.stat().st_size for f in out.glob("*.json"))
    print(f"site: {hd} {len(races)}レース {tot/1e6:.1f}MB")


if __name__ == "__main__":
    main()
