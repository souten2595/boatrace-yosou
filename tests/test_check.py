"""入口の検査のテスト（2026-12-12 D）."""
from datetime import date

import pandas as pd

from boatdata import check


def _prog(rnos):
    return pd.DataFrame([{"jcd": 19, "rno": r, "waku": w, "toban": 4000 + w} for r in rnos for w in range(1, 7)])


def test_program_ok():
    e, notes = check.program(_prog(range(1, 13)))
    assert len(e) == 72 and notes == []


def test_program_broken_like_20261212():
    """12/12 朝の壊れた番組表と同じ形：5R・7Rが4R・6Rに混ざる."""
    e = pd.concat([_prog([1, 2, 3, 4, 4, 6, 6, 8, 9, 10, 11, 12])])
    e2, notes = check.program(e)
    assert set(e2.rno) == {1, 2, 3, 8, 9, 10, 11, 12}
    assert any("4R" in n for n in notes) and any("[5, 7]R が無い" in n for n in notes)


def test_day_payout_mismatch():
    d = pd.Timestamp(date(2026, 1, 1))
    ents = pd.DataFrame([{"date": d, "jcd": 1, "rno": 1, "waku": w, "toban": w, "finish": w} for w in range(1, 7)])
    races = pd.DataFrame([{"date": d, "jcd": 1, "rno": 1}])
    ok = pd.DataFrame([{"date": d, "jcd": 1, "rno": 1, "bet": 6, "combo": "1-2-3"}])
    ng = ok.assign(combo="2-1-3")
    assert check.day(races, ents, ok)[0] == set()
    assert check.day(races, ents, ng)[0] == {(d, 1, 1)}


def test_odds_sum():
    o = {"jcd": 1, "rno": 1, **{f"t{i}": 120 * 0.75 for i in range(120)}}
    o = {k.replace("t", "t1-", 1) if k.startswith("t") else k: v for k, v in o.items()}
    assert check.odds(o) == []
    o2 = {k: (v / 3 if k.startswith("t") else v) for k, v in o.items()}
    assert check.odds(o2) != []
