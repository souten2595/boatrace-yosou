"""公式ファイルの読み取りのテスト（2026-12-12 D）。見本は tests/fixtures の公式ファイル（cp932）."""
import re
from datetime import date
from pathlib import Path

import pandas as pd

from boatdata import check, parse

FX = Path(__file__).parent / "fixtures"
B = (FX / "b_sample.cp932").read_bytes()
K = (FX / "k_sample.cp932").read_bytes()
D = date(2026, 12, 12)


def _rename(raw: bytes, rno: int, name: str) -> bytes:
    """rno のレース名（一般）を空白入りの名前に置き換える（下関 12/12 の「シーモ　戦」と同じ形）."""
    z = "０１２３４５６７８９"
    out = []
    for ln in raw.decode("cp932").splitlines(keepends=True):
        if re.match(rf"^\s*[{rno}{z[rno]}]\s*[RＲ]\s", ln) and "一般" in ln and ("締切" in ln or "風" in ln):
            ln = ln.replace("一般　　　　", name, 1)
        out.append(ln)
    return "".join(out).encode("cp932")


def test_b_sample():
    races, ents = parse.parse_b(B, D)
    r, e = pd.DataFrame(races), pd.DataFrame(ents)
    assert sorted(r.rno) == list(range(1, 8))
    assert (e.groupby("rno").size() == 6).all()
    assert not e.duplicated(["jcd", "rno", "waku"]).any()


def test_k_sample():
    res, ents, pays = parse.parse_k(K, D)
    e = pd.DataFrame(ents)
    assert len(res) == 10 and (e.groupby("rno").size() == 6).all()
    assert check.day(pd.DataFrame(res).assign(date=pd.Timestamp(D)), e.assign(date=pd.Timestamp(D)),
                     pd.DataFrame(pays).assign(date=pd.Timestamp(D)))[0] == set()


def test_space_in_race_name():
    """レース名に空白があっても全レースを読む（12/12 朝に予想が止まった原因）."""
    b = _rename(_rename(B, 5, "シーモ　戦　"), 7, "ふく～る　戦")
    k = _rename(_rename(K, 5, "シーモ　戦　"), 7, "ふく～る　戦")
    r, e = (pd.DataFrame(x) for x in parse.parse_b(b, D))
    assert sorted(r.rno) == list(range(1, 8))
    assert set(r.race_name) >= {"シーモ 戦", "ふく~る 戦"}
    assert not e.duplicated(["jcd", "rno", "waku"]).any()
    kr, ke, _ = (pd.DataFrame(x) for x in parse.parse_k(k, D))
    assert sorted(kr.rno) == list(range(1, 11)) and not ke.duplicated(["jcd", "rno", "waku"]).any()


def test_unreadable_header_is_dropped():
    """見出しが読めないレースは、前のレースに混ぜずに外す."""
    s = B.decode("cp932").replace("　５Ｒ  一般　　　　          Ｈ１８００ｍ", "　５Ｒ  一般　　　　          距離不明")
    r, e = (pd.DataFrame(x) for x in parse.parse_b(s.encode("cp932"), D))
    assert 5 not in set(r.rno) and (e.groupby("rno").size() == 6).all()
