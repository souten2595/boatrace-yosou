"""モーター評価：乗った選手の実力を差し引いた「モーター本来の力」.

・入れ替え検出：場の全モーターの2連率が 0 に戻る日（前日の中央値が25%超）＝新しいモーターの期
・本来の力（着順）：2着内に入ったか − その選手のそのコースでの2連率（前日まで）。モーターごとに平均
・本来の力（展示タイム）：レース内の平均との差 − その選手のいつもの差（体重やクセ）。モーターごとに平均
・直近：過去30日だけの平均（節間の調子）
・季節：温水パイプの時期（当面 11〜4月）と同じ時期だけの平均。夏に強い／冬に強いの見分け
件数が少ないうちは 0（平均的なモーター）に寄せる。すべて前日までの情報だけを使う。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

K = 20          # 寄せる強さ（件数）
K_T = 10
RECENT = "30D"
HEATER_MONTHS = {11, 12, 1, 2, 3, 4}   # 温水パイプ装着の目安（場ごとの実日付が分かれば data/heater_pipe.csv で置き換える）
MFEATS = ["m_n", "m_res", "m_res30", "m_res_season", "m_tres", "m_tres30", "m_res_rank", "m_tres_rank"]


def periods(frame: pd.DataFrame) -> pd.DataFrame:
    """frame: jcd, date, motor_2r（番組表の行）→ (jcd, date, mper) モーターの期番号."""
    d = frame.groupby(["jcd", "date"])["motor_2r"].agg(
        z=lambda s: (s.fillna(0) == 0).mean(), med="median").reset_index().sort_values(["jcd", "date"])
    d["prev"] = d.groupby("jcd")["med"].shift(1)
    d["new"] = ((d["z"] >= 0.9) & (d["prev"] > 25)).astype(int)
    d["mper"] = d.groupby("jcd")["new"].cumsum()
    return d[["jcd", "date", "mper"]]


def residuals(x: pd.DataFrame) -> pd.DataFrame:
    """成績のある行に、着順と展示タイムの残差（選手の実力を差し引いたもの）をつける."""
    h = x[x["finish"].between(1, 6)].copy()
    h["res"] = h["finish"].isin([1, 2]).astype(float) - h["c_top2"]
    t = h["tenji"].where(h["tenji"].between(6.0, 7.5))
    h["tdev"] = t - t.groupby([h["date"], h["jcd"], h["rno"]]).transform("mean")
    # 選手のいつもの展示タイム差（前日まで）
    r = h[h["tdev"].notna()].groupby(["toban", "date"])["tdev"].agg(["sum", "size"]).reset_index()
    r = r.sort_values("date")
    g = r.groupby("toban")
    r["cs"], r["cn"] = g["sum"].cumsum() - r["sum"], g["size"].cumsum() - r["size"]
    h = h.merge(r[["toban", "date", "cs", "cn"]], on=["toban", "date"], how="left")
    h["tres"] = h["tdev"] - (h["cs"] / (h["cn"] + 5)).fillna(0)
    h["heat"] = h["date"].dt.month.isin(HEATER_MONTHS).astype(int)
    return h[["jcd", "mper", "motor_no", "date", "heat", "res", "tres"]]


def daily(h: pd.DataFrame) -> pd.DataFrame:
    """モーター×日ごとの累積（全期間・直近30日・季節別）."""
    keys = ["jcd", "mper", "motor_no"]
    d = h.groupby(keys + ["date", "heat"]).agg(
        n=("res", "size"), s=("res", "sum"),
        tn=("tres", "count"), ts=("tres", "sum")).reset_index().sort_values("date")
    g = d.groupby(keys)
    for c in ("n", "s", "tn", "ts"):
        d[f"c{c}"] = g[c].cumsum()
    gs = d.groupby(keys + ["heat"])
    d["hn"], d["hs"] = gs["n"].cumsum(), gs["s"].cumsum()
    return _attach_recent(d, keys)


def _attach_recent(d: pd.DataFrame, keys) -> pd.DataFrame:
    d = d.sort_values(keys + ["date"]).reset_index(drop=True)
    parts = []
    for _, gg in d.groupby(keys, sort=False):
        r = gg.set_index("date")[["n", "s", "tn", "ts"]].rolling(RECENT).sum()
        r.index = gg.index
        parts.append(r)
    r = pd.concat(parts).rename(columns=lambda c: f"r{c}")
    return d.join(r)


def add(x: pd.DataFrame, d: pd.DataFrame, per: pd.DataFrame) -> pd.DataFrame:
    """x: 予想する行（jcd, date, motor_no, rno）。前日までのモーター成績を結合して特徴量にする."""
    x = x.copy()
    x["date"] = pd.to_datetime(x["date"]).astype("datetime64[s]")
    x = x.merge(per, on=["jcd", "date"], how="left")
    x["heat"] = x["date"].dt.month.isin(HEATER_MONTHS).astype(int)
    keys = ["jcd", "mper", "motor_no"]
    for c in keys:
        x[c] = x[c].astype("int64")
    dd = d.copy()
    for c in keys:
        dd[c] = dd[c].astype("int64")
    dd["date"] = dd["date"].astype("datetime64[s]")
    # 全期間・直近・展示（季節は heat ごと）
    last = dd.groupby(keys + ["date"]).agg(cn=("cn", "max"), cs=("cs", "max"), ctn=("ctn", "max"),
                                           cts=("cts", "max"), rn=("rn", "max"), rs=("rs", "max"),
                                           rtn=("rtn", "max"), rts=("rts", "max")).reset_index()
    x = x.sort_values("date")
    x = pd.merge_asof(x, last.sort_values("date"), on="date", by=keys, allow_exact_matches=False)
    hs = dd[keys + ["date", "heat", "hn", "hs"]].sort_values("date")
    x = pd.merge_asof(x.sort_values("date"), hs, on="date", by=keys + ["heat"], allow_exact_matches=False)
    # 直近30日は「前日までの30日」なので、最後の記録日が30日以上前なら 0
    x["m_n"] = x["cn"].fillna(0)
    x["m_res"] = x["cs"].fillna(0) / (x["m_n"] + K)
    x["m_res_season"] = x["hs"].fillna(0) / (x["hn"].fillna(0) + K)
    x["m_tres"] = x["cts"].fillna(0) / (x["ctn"].fillna(0) + K_T)
    x["m_res30"] = x["rs"].fillna(0) / (x["rn"].fillna(0) + K)
    x["m_tres30"] = x["rts"].fillna(0) / (x["rtn"].fillna(0) + K_T)
    g = x.groupby(["date", "jcd", "rno"])
    x["m_res_rank"] = g["m_res"].rank(ascending=False)
    x["m_tres_rank"] = g["m_tres"].rank(ascending=True)
    return x.drop(columns=["cn", "cs", "ctn", "cts", "rn", "rs", "rtn", "rts", "hn", "hs", "heat"])
