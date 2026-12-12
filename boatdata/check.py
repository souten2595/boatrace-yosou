"""取り込んだデータの検査（2026-12-12 うちはたさん了承「A：入口での検査」）.

読み取りが静かに壊れたデータが、学習や予想まで流れないようにする。
おかしいレースは外して、ほかのレースは続ける。何を外したかは health.note で
data/review/health/<日付>.json に残す（Discord には送らない。クロがチャットで確認する）。

  program(e)            当日の番組表（1行＝1艇）
  day(races, ents, pays) 公式の番組表＋成績を1日分取り込んだもの
"""
from __future__ import annotations

import pandas as pd

RACE = ["jcd", "rno"]


def _bad_entries(e: pd.DataFrame, keys: list[str]) -> dict[tuple, str]:
    """1レース6艇・同じ枠なし・枠1〜6・登番あり を確かめ、(キー)→理由 を返す."""
    bad: dict[tuple, str] = {}
    if e.empty:
        return bad
    g = e.groupby(keys)
    n = g.size()
    for k, c in n[n != 6].items():
        bad[k if isinstance(k, tuple) else (k,)] = f"艇が{c}艇"
    dup = e[e.duplicated(keys + ["waku"], keep=False)]
    for k, _ in dup.groupby(keys):
        bad.setdefault(k if isinstance(k, tuple) else (k,), "同じ枠が2つ")
    odd = e[~e["waku"].isin(range(1, 7)) | e["toban"].isna()]
    for k, _ in odd.groupby(keys):
        bad.setdefault(k if isinstance(k, tuple) else (k,), "枠か登番がおかしい")
    return bad


def _missing_rno(r: pd.DataFrame, keys: list[str]) -> list[str]:
    """場ごとに 1R から最後の R まで抜けがないか."""
    out = []
    for k, x in r.groupby(keys):
        s = set(int(v) for v in x["rno"])
        miss = [i for i in range(1, max(s) + 1) if i not in s]
        if miss:
            k = k if isinstance(k, tuple) else (k,)
            head = (f"{k[0]:%m/%d} " if len(k) > 1 else "") + f"{k[-1]}場"
            out.append(f"{head} {miss}R が無い")
    return out


def program(e: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """当日の番組表を検査し、(おかしいレースを外した表, メモ) を返す."""
    bad = _bad_entries(e, RACE)
    notes = [f"{j}場{r}R：{why}（予想しない）" for (j, r), why in sorted(bad.items())]
    notes += _missing_rno(e.drop_duplicates(RACE), ["jcd"])
    if bad:
        drop = pd.DataFrame(list(bad.keys()), columns=RACE)
        e = e.merge(drop.assign(_x=1), on=RACE, how="left")
        e = e[e["_x"].isna()].drop(columns="_x")
    return e, notes


def day(races: pd.DataFrame, ents: pd.DataFrame, pays: pd.DataFrame) -> tuple[set, list[str]]:
    """公式の番組表・成績1日分を検査し、(入れないレースのキー集合, メモ) を返す.

    キーは (date, jcd, rno)。外すのは「入れると前後のレースを汚す」もの（艇数・枠の重複・3連単の食い違い）。
    """
    keys = ["date", "jcd", "rno"]
    bad = _bad_entries(ents, keys)
    notes = [f"{d:%m/%d} {j}場{r}R：{why}（取り込まない）" for (d, j, r), why in sorted(bad.items())]
    if not races.empty:
        notes += [f"{x}" for x in _missing_rno(races, ["date", "jcd"])]
    # 3連単の配当と着順が合うか（成績があるレースだけ）
    if not pays.empty and "finish" in ents and "bet" in pays:
        top = ents[ents["finish"].isin([1, 2, 3])].pivot_table(index=keys, columns="finish", values="waku", aggfunc="first")
        if not top.empty and {1, 2, 3} <= set(top.columns):
            top = top.dropna()
            combo = (top[1].astype(int).astype(str) + "-" + top[2].astype(int).astype(str) + "-"
                     + top[3].astype(int).astype(str)).rename("c").reset_index()
            t3 = pays[pays["bet"] == 6].assign(combo=lambda x: x["combo"].astype(str))
            m = combo.merge(t3[keys + ["combo"]], on=keys, how="inner")
            ok = m.assign(hit=m["c"] == m["combo"]).groupby(keys)["hit"].any()
            for k in ok[~ok].index:
                bad.setdefault(k, "3連単の配当と着順が合わない")
                notes.append(f"{k[0]:%m/%d} {k[1]}場{k[2]}R：3連単の配当と着順が合わない（取り込まない）")
    return set(bad.keys()), notes


def live_before(b: dict | None) -> list[str]:
    """直前情報1レース分の値の範囲（展示タイム 6.0〜7.6・展示ST −0.5〜1.0）. 外れはメモだけ."""
    if not b:
        return []
    out = []
    for i in range(1, 7):
        t, s = b.get(f"tenji{i}"), b.get(f"ex_st{i}")
        if t is not None and t == t and not (6.0 <= t <= 7.6):
            out.append(f"{b.get('jcd')}場{b.get('rno')}R {i}号艇 展示タイム {t}")
        if s is not None and s == s and not (-0.5 <= s <= 1.0):
            out.append(f"{b.get('jcd')}場{b.get('rno')}R {i}号艇 展示ST {s}")
    return out


def odds(o: dict | None) -> list[str]:
    """3連単オッズの逆数の合計（控除率25%なら約1.33）が 1.25〜1.45 から外れたらメモ."""
    if not o:
        return []
    v = [o[k] for k in o if isinstance(k, str) and k.startswith("t") and "-" in k and o[k] and o[k] == o[k]]
    if len(v) < 100:
        return []
    s = sum(1 / x for x in v if x > 0)
    return [] if 1.25 <= s <= 1.45 else [f"{o.get('jcd')}場{o.get('rno')}R 3連単オッズの合計がおかしい（{s:.2f}）"]
