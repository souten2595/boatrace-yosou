"""公式ダウンロードデータ（番組表 B / 競走成績 K）のパーサー.

ファイルは Shift_JIS(cp932) の固定長テキスト。選手行はバイト位置で切り出し、
見出し行は NFKC 正規化した文字列を正規表現で読む。
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

ENC = "cp932"

# 決まり手・天候・風向は小さな整数コードで保存して容量を抑える
KIMARITE = {"逃げ": 1, "差し": 2, "まくり": 3, "まくり差し": 4, "抜き": 5, "恵まれ": 6}
WEATHER = {"晴": 1, "曇り": 2, "雨": 3, "雪": 4, "霧": 5, "台風": 6}
WIND_DIR = {
    "無風": 0, "北": 1, "北北東": 2, "北東": 3, "東北東": 4, "東": 5, "東南東": 6,
    "南東": 7, "南南東": 8, "南": 9, "南南西": 10, "西南西": 12, "南西": 11,
    "西": 13, "西北西": 14, "北西": 15, "北北西": 16,
}
CLASS = {"A1": 1, "A2": 2, "B1": 3, "B2": 4}


def _n(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def _f(b: bytes) -> float | None:
    s = b.decode(ENC, "replace").strip()
    try:
        return float(s)
    except ValueError:
        return None


def _i(b: bytes) -> int | None:
    s = b.decode(ENC, "replace").strip()
    return int(s) if s.isdigit() else None


def _split_venues(raw: bytes, kind: str):
    """'24KBGN' 〜 '24KEND' で場ごとに分割し (場コード, 行のリスト) を返す."""
    lines = raw.split(b"\r\n") if b"\r\n" in raw else raw.split(b"\n")
    cur, buf = None, []
    for ln in lines:
        m = re.match(rb"^(\d{2})" + kind.encode() + rb"BGN", ln)
        if m:
            cur, buf = int(m.group(1)), []
            continue
        if cur is not None and re.match(rb"^\d{2}" + kind.encode() + rb"END", ln):
            yield cur, buf
            cur = None
            continue
        if cur is not None:
            buf.append(ln)
    if cur is not None:  # END が無い場合も拾う
        yield cur, buf


# ---------------------------------------------------------------- 番組表 B
RE_B_RACE = re.compile(r"^\s*(\d{1,2})R\s+(.+?)\s+(進入固定)?\s*H(\d+)m\s+電話投票締切予定(\d{1,2}):(\d{2})")  # レース名に空白があっても読む（2026-12-12 下関5R・7R）
RE_DAY = re.compile(r"第\s*(\d+)日")


def parse_b(raw: bytes, d: date):
    """番組表 → (races, entries) の辞書リスト."""
    races, entries = [], []
    for jcd, lines in _split_venues(raw, "B"):
        day_no = None
        rno = None
        for ln in lines:
            t = _n(ln.decode(ENC, "replace"))
            if day_no is None:
                m = RE_DAY.search(t)
                if m:
                    day_no = int(m.group(1))
            m = RE_B_RACE.match(t)
            if m is None and re.match(r"^\s*\d{1,2}R\s", t) and "締切" in t:
                rno = None  # 見出しが読めないレースは出走表を前のレースに混ぜない
                print("B header not parsed:", jcd, t.strip()[:60], flush=True)
                continue
            if m:
                rno = int(m.group(1))
                races.append({
                    "date": d, "jcd": jcd, "rno": rno, "day_no": day_no,
                    "race_name": m.group(2), "fixed_course": m.group(3) is not None,
                    "distance": int(m.group(4)),
                    "deadline": f"{int(m.group(5)):02d}:{m.group(6)}",
                })
                continue
            if rno is None or len(ln) < 64 or not ln[:1].isdigit() or not ln[2:6].isdigit():
                continue
            entries.append({
                "date": d, "jcd": jcd, "rno": rno,
                "waku": int(ln[0:1]), "toban": int(ln[2:6]),
                "age": _i(ln[14:16]), "branch": _n(ln[16:20].decode(ENC, "replace")).strip(),
                "weight": _i(ln[20:22]),
                "cls": CLASS.get(ln[22:24].decode(ENC, "replace").strip()),
                "nat_win": _f(ln[25:29]), "nat_2r": _f(ln[30:35]),
                "loc_win": _f(ln[36:40]), "loc_2r": _f(ln[41:46]),
                "motor_no": _i(ln[47:49]), "motor_2r": _f(ln[50:55]),
                "boat_no": _i(ln[56:58]), "boat_2r": _f(ln[59:64]),
                "series_res": _n(ln[65:77].decode(ENC, "replace")).rstrip(),
            })
    return races, entries


# ---------------------------------------------------------------- 競走成績 K
RE_K_RACE = re.compile(
    r"^\s*(\d{1,2})R\s+(.+?)\s+(進入固定)?\s*H(\d+)m\s+(\S+)\s+風\s+(\S+)\s+(\d+)m\s+波\s+(\d+)cm"
)
RE_K_HEAD = re.compile(r"着\s*艇\s*登番.*レースタイム\s*(\S*)")
RE_PAY = re.compile(r"^\s*(単勝|複勝|2連単|2連複|拡連複|3連単|3連複)?\s+([\d-]+)\s+(\d+)(?:\s+人気\s+(\d+))?")
BET = {"単勝": 1, "複勝": 2, "2連単": 3, "2連複": 4, "拡連複": 5, "3連単": 6, "3連複": 7}


def _finish(code: str):
    """着順。'01'→1。F/L/K/S などの事故は None と事故コード."""
    code = code.strip()
    if code.isdigit():
        return int(code), ""
    return None, code


def _st(b: bytes):
    """ST。'F.01' はフライング(-0.01 として保存), 'L' は出遅れ."""
    s = b.decode(ENC, "replace").strip()
    if not s:
        return None, ""
    flag = ""
    if s[0] in "FL":
        flag, s = s[0], s[1:]
    try:
        v = float(s)
    except ValueError:
        return None, flag or s
    return (-v if flag == "F" else v), flag


def parse_k(raw: bytes, d: date):
    """競走成績 → (results, entry_results, payouts) の辞書リスト."""
    results, ents, pays = [], [], []
    for jcd, lines in _split_venues(raw, "K"):
        rno = None
        bet = None
        for ln in lines:
            t = _n(ln.decode(ENC, "replace"))
            m = RE_K_RACE.match(t)
            if m is None and re.match(r"^\s*\d{1,2}R\s", t) and "風" in t and "波" in t:
                rno = None  # 見出しが読めないレースは結果・配当を前のレースに混ぜない
                print("K header not parsed:", jcd, t.strip()[:60], flush=True)
                continue
            if m:
                rno = int(m.group(1))
                wd = m.group(6)
                results.append({
                    "date": d, "jcd": jcd, "rno": rno,
                    "weather": WEATHER.get(m.group(5)),
                    "wind_dir": WIND_DIR.get(wd, -1), "wind": int(m.group(7)),
                    "wave": int(m.group(8)), "kimarite": None,
                })
                bet = None
                continue
            if rno is None:
                continue
            m = RE_K_HEAD.search(t)
            if m:
                results[-1]["kimarite"] = KIMARITE.get(m.group(1))
                continue
            # 選手行: 2-3 バイト目が着順, 6 バイト目が艇番
            if len(ln) >= 47 and ln[6:7].isdigit() and ln[8:12].isdigit():
                fin, acc = _finish(ln[2:4].decode(ENC, "replace"))
                st, st_flag = _st(ln[49:55])
                ents.append({
                    "date": d, "jcd": jcd, "rno": rno, "waku": int(ln[6:7]),
                    "toban": int(ln[8:12]), "finish": fin, "accident": acc,
                    "tenji": _f(ln[38:43]), "course": _i(ln[45:47]),
                    "st": st, "st_flag": st_flag,
                })
                continue
            m = RE_PAY.match(t)
            if m and (m.group(1) or bet):
                if m.group(1):
                    bet = BET[m.group(1)]
                if "-" in m.group(2) or bet in (1, 2):
                    pays.append({
                        "date": d, "jcd": jcd, "rno": rno, "bet": bet,
                        "combo": m.group(2), "payout": int(m.group(3)),
                        "pop": int(m.group(4)) if m.group(4) else None,
                    })
                    # 複勝は1行に2組並ぶ
                    rest = t[m.end():].split()
                    if bet == 2 and len(rest) >= 2 and rest[0].isdigit():
                        pays.append({"date": d, "jcd": jcd, "rno": rno, "bet": 2,
                                     "combo": rest[0], "payout": int(rest[1]), "pop": None})
            elif not t.strip():
                bet = None
    return results, ents, pays
