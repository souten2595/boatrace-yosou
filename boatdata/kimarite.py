"""決まり手シナリオ型の2・3着モデル（検証用。本番の予想にはまだ使わない）.

P(a-b-c) = P1(a) × Σ_k P(k | a が勝つ) × P(b | a, k) × P(c | a, b, k)

 - P1(a)：今の勝ちモデル（1着確率）をそのまま使う
 - P(k | a)：a がどの決まり手（逃げ・差し・まくり・まくり差し・抜き・恵まれ）で勝つか
 - P(b | a, k)・P(c | a, b, k)：その決まり手で勝ったときの2着・3着
材料：選手の直近の出走（N走）で数えたコース別の決まり手・ST順位・トップスタート時の1着率、
同じ枠の直近10走、その選手が同じコースから同じ決まり手で勝ったときの2・3着のコース、
節間成績、風向き（9種類）・風速・波高、モーター。
データが少ないときは平均で置き換えず、件数そのものを持たせ、評価で「データ不足」を別に数える.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

RACE = ["date", "jcd", "rno"]
KIMS = [1, 2, 3, 4, 5, 6]
# 枠ごとに考える決まり手（2025年までの実績で2.5%以上。残りはまとめて割り戻す）
ALLOWED = {1: [1, 5], 2: [1, 2, 3, 5], 3: [2, 3, 4, 5], 4: [2, 3, 4, 5], 5: [2, 3, 4, 5], 6: [2, 3, 4, 5]}
N_RECENT = 200      # 直近の出走回数の窓
N_WAKU = 10         # 同じ枠の直近10走

PARAMS = dict(n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)


# ---------------------------------------------------------------- 直近N走の集計
def _window_sums(gkey: np.ndarray, day: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    """並べ済みの行（gkey ごとに時系列）について、その日より前の直近 n 行の合計を各行に返す."""
    m = len(gkey)
    newg = np.r_[True, gkey[1:] != gkey[:-1]]
    gstart = np.maximum.accumulate(np.where(newg, np.arange(m), 0))
    newd = newg | np.r_[True, day[1:] != day[:-1]]
    dstart = np.maximum.accumulate(np.where(newd, np.arange(m), 0))
    p0 = dstart - gstart                      # その日の最初の行の、グループ内の位置
    lo = dstart - np.minimum(p0, n)
    c = np.vstack([np.zeros((1, vals.shape[1])), np.cumsum(vals, axis=0)])
    return c[dstart] - c[lo], dstart, lo


def history(e: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """entries 全行（時系列）に、決まり手・ST順位・トップスタートを付けて並べる."""
    h = e[RACE + ["waku", "toban", "course", "st", "st_flag", "finish"]].merge(
        r[RACE + ["kimarite"]], on=RACE, how="left")
    h["date"] = pd.to_datetime(h["date"]).astype("datetime64[s]")
    ok = h["st"].gt(0) & h["st_flag"].astype(str).str.strip().eq("") & h["course"].between(1, 6)
    h["stv"] = h["st"].where(ok)
    h["strank"] = h.groupby(RACE)["stv"].rank(method="min")
    h = h.sort_values(["toban", "date", "jcd", "rno"]).reset_index(drop=True)
    return h


def recent_stats(h: pd.DataFrame, n: int = N_RECENT) -> pd.DataFrame:
    """選手×日：その日より前の直近 n 走のコース別成績（コース 1〜6 ごとの列）."""
    cols, names = [], []
    fin = h["finish"].astype(float)
    for c in range(1, 7):
        ic = (h["course"] == c).to_numpy(float)
        cols += [ic, ic * (fin == 1), ic * (fin == 2), ic * (fin == 3),
                 ic * h["strank"].fillna(0), ic * h["strank"].notna(), ic * (h["strank"] == 1),
                 ic * ((h["strank"] == 1) & (fin == 1))]
        names += [f"r{c}_n", f"r{c}_w", f"r{c}_2", f"r{c}_3", f"r{c}_srs", f"r{c}_srn", f"r{c}_top", f"r{c}_topw"]
        for k in KIMS:
            cols.append(ic * ((fin == 1) & (h["kimarite"] == k)))
            names.append(f"r{c}_k{k}")
    v = np.column_stack([np.nan_to_num(np.asarray(x, float)) for x in cols])
    s, dstart, lo = _window_sums(h["toban"].to_numpy(), h["date"].to_numpy(), v, n)
    out = pd.DataFrame(s.astype("float32"), columns=names)
    out["toban"], out["date"] = h["toban"].to_numpy(), h["date"].to_numpy()
    out["gi0"], out["lo"] = dstart, lo        # 窓（全体の行番号）…シナリオの数え上げに使う
    return out.drop_duplicates(["toban", "date"])


def waku_last(h: pd.DataFrame, n: int = N_WAKU) -> pd.DataFrame:
    """選手×枠×日：同じ枠の直近 n 走（平均着・1着・3着内の数）."""
    g = h.sort_values(["toban", "waku", "date", "jcd", "rno"]).reset_index(drop=True)
    fin = g["finish"].astype(float)
    okf = fin.between(1, 6)
    v = np.column_stack([okf, fin.where(okf, 0), fin == 1, fin <= 3]).astype(float)
    key = g["toban"].to_numpy() * 10 + g["waku"].to_numpy()
    s, *_ = _window_sums(key, g["date"].to_numpy(), v, n)
    out = pd.DataFrame({"toban": g["toban"], "waku": g["waku"], "date": g["date"],
                        "wl_n": s[:, 0], "wl_avg": s[:, 1] / np.where(s[:, 0] > 0, s[:, 0], np.nan),
                        "wl_w": s[:, 2], "wl_t3": s[:, 3]})
    return out.drop_duplicates(["toban", "waku", "date"])


def own_rows(x: pd.DataFrame, rs: pd.DataFrame) -> pd.DataFrame:
    """各艇の行に、自分の枠（=コース）の直近N走の成績を付ける."""
    x = x.merge(rs, on=["toban", "date"], how="left")
    w = x["waku"].astype(int).to_numpy()
    def pick(name):
        arr = np.column_stack([x[f"r{c}_{name}"].to_numpy(float) for c in range(1, 7)])
        return arr[np.arange(len(x)), w - 1]
    n = pick("n")
    x["k_n"] = n
    wins = pick("w")
    x["k_win"] = wins / np.where(n > 0, n, np.nan)
    x["k_2nd"] = pick("2") / np.where(n > 0, n, np.nan)
    x["k_3rd"] = pick("3") / np.where(n > 0, n, np.nan)
    srn = pick("srn")
    x["k_strank"] = pick("srs") / np.where(srn > 0, srn, np.nan)
    top = pick("top")
    x["k_top"] = top / np.where(srn > 0, srn, np.nan)
    x["k_topwin"] = pick("topw") / np.where(top > 0, top, np.nan)
    x["k_nwins"] = wins
    for k in KIMS:
        x[f"k_kw{k}"] = pick(f"k{k}")
        x[f"k_kr{k}"] = x[f"k_kw{k}"] / np.where(wins > 0, wins, np.nan)   # 勝ったときの決まり手の内訳
    x["k_tot"] = sum(x[f"r{c}_n"] for c in range(1, 7))
    return x.drop(columns=[c for c in rs.columns if c.startswith("r") and "_" in c])


OWNK = ["k_n", "k_win", "k_2nd", "k_3rd", "k_strank", "k_top", "k_topwin", "k_nwins", "k_tot",
        "wl_n", "wl_avg", "wl_w", "wl_t3"] + [f"k_kr{k}" for k in KIMS] + [f"k_kw{k}" for k in KIMS]


# ---------------------------------------------------------------- 勝ったときの2・3着（選手ごと）
class Scenario:
    """選手がコース a から決まり手 k で勝ったレースの、2・3着のコースを直近N走の窓で数える."""

    def __init__(self, h: pd.DataFrame):
        h = h.reset_index(drop=True)
        gi = np.arange(len(h))
        rk = h[RACE + ["course", "finish"]].copy()
        c2 = rk[rk["finish"] == 2].drop_duplicates(RACE)[RACE + ["course"]].rename(columns={"course": "c2"})
        c3 = rk[rk["finish"] == 3].drop_duplicates(RACE)[RACE + ["course"]].rename(columns={"course": "c3"})
        w = h.assign(gi=gi)[(h["finish"] == 1) & h["course"].between(1, 6) & h["kimarite"].notna()]
        w = w.merge(c2, on=RACE, how="left").merge(c3, on=RACE, how="left")
        w = w.dropna(subset=["c2", "c3"])
        base = (w["toban"].astype(np.int64) * 7 + w["course"].astype(np.int64)) * 7 + w["kimarite"].astype(np.int64)
        self.A = np.sort((base * 7).to_numpy() * 10**8 + w["gi"].to_numpy())
        self.A2 = np.sort(((base * 7 + w["c2"].astype(np.int64)).to_numpy()) * 10**8 + w["gi"].to_numpy())
        self.A3 = np.sort(((base * 7 + w["c3"].astype(np.int64)).to_numpy()) * 10**8 + w["gi"].to_numpy())

    @staticmethod
    def _cnt(arr, key, lo, hi):
        k = key.astype(np.int64) * 10**8
        return np.searchsorted(arr, k + hi) - np.searchsorted(arr, k + lo)

    def count(self, toban, a, k, lo, hi, b=None, which=2):
        base = (np.asarray(toban, np.int64) * 7 + np.asarray(a, np.int64)) * 7 + np.asarray(k, np.int64)
        if b is None:
            return self._cnt(self.A, base * 7, lo, hi)
        arr = self.A2 if which == 2 else self.A3
        return self._cnt(arr, base * 7 + np.asarray(b, np.int64), lo, hi)


# ---------------------------------------------------------------- 場の傾向（学習期間から）
def base_tables(tr: pd.DataFrame, races_tr: pd.DataFrame):
    """学習期間の実際の結果から、場×風向き×枠の決まり手の割合、枠×決まり手→2・3着の枠の割合."""
    fin = tr[tr["finish"].between(1, 3)][RACE + ["waku", "finish"]]
    p = fin.pivot_table(index=RACE, columns="finish", values="waku", aggfunc="first").dropna()
    p.columns = ["a", "b", "c"]
    p = p.reset_index().merge(races_tr[RACE + ["kimarite", "wind_dir"]], on=RACE).dropna(subset=["kimarite"])
    p[["a", "b", "c", "kimarite"]] = p[["a", "b", "c", "kimarite"]].astype(int)
    # 決まり手の割合：場×風向き×枠（少ないときは場×枠に寄せる＝場の傾向の材料。選手の材料ではない）
    kv = p.groupby(["jcd", "a", "kimarite"]).size().unstack(fill_value=0)
    kv = kv.div(kv.sum(1), axis=0)
    kw = p.groupby(["jcd", "wind_dir", "a", "kimarite"]).size().unstack(fill_value=0)
    nw = kw.sum(1)
    kvw = kv.reindex(kw.index.droplevel("wind_dir")).to_numpy()
    kw = pd.DataFrame((kw.to_numpy() + kvw * 30) / (nw.to_numpy()[:, None] + 30), index=kw.index, columns=kw.columns)
    kw.columns = [f"bk{k}" for k in kw.columns]
    kw = kw.reset_index().rename(columns={"a": "waku"})
    # 2着の枠：全国と場別
    b2 = p.groupby(["a", "kimarite", "b"]).size() / p.groupby(["a", "kimarite"]).size()
    b2 = b2.rename("bb2").reset_index()
    b2v = (p.groupby(["jcd", "a", "kimarite", "b"]).size() / p.groupby(["jcd", "a", "kimarite"]).size()).rename("bb2v").reset_index()
    b3 = p.groupby(["a", "kimarite", "b", "c"]).size() / p.groupby(["a", "kimarite", "b"]).size()
    b3 = b3.rename("bb3").reset_index()
    return kw, b2, b2v, b3


def base_tables_oof(x: pd.DataFrame, races: pd.DataFrame, split: str):
    """学習の行には自分の年を抜いた表を、検証の行（fold=0）には学習期間全部の表を使う（答えの混入を防ぐ）."""
    tr = x[x["date"] < split]
    rtr = races[races["date"] < split]
    years = sorted(tr["date"].dt.year.unique())
    parts = [[] for _ in range(4)]
    for fold in [0] + years:
        m = tr["date"].dt.year != fold
        mr = rtr["date"].dt.year != fold
        for i, t in enumerate(base_tables(tr[m], rtr[mr])):
            parts[i].append(t.assign(fold=fold))
    return tuple(pd.concat(p, ignore_index=True) for p in parts)


# ---------------------------------------------------------------- モデル
PK_FEATS = ["waku", "jcd", "wind_dir", "wind", "wave", "p1", "nat_win", "c_win", "c_st", "c_st_rank",
            "st_vs_in", "st_vs_inner", "in_c_win", "in_c_st", "motor_2r", "m_res", "m_res30",
            "s_avg", "s_win", "s_last", "f_term", "nb_in_st", "nb_out_st", "nb_in_strank", "nb_out_strank",
            ] + OWNK + [f"bk{k}" for k in KIMS]
WIN_P = ["waku", "nat_win", "c_win", "c_st", "k_strank", "k_top", "k_nwins"]
SC = ["sc_n", "sc_b", "sc_rate"]
P2K = ["kim", "jcd", "wind_dir", "wind", "wave", "waku", "p1", "nat_win", "c_win", "c_top2", "c_2nd", "c_3rd",
       "c_st", "k_n", "k_2nd", "k_3rd", "k_strank", "k_top", "wl_n", "wl_avg", "wl_t3",
       "s_avg", "s_last", "motor_2r", "m_res", "m_res30", "nat_win_rank",
       "rel1", "adj1", "bb2", "bb2v"] + [f"w1_{c}" for c in WIN_P] + SC
P3K = P2K + ["rel2", "adj2", "bb3", "w2_waku", "w2_nat_win", "w2_c_win", "sc3_n", "sc3_c", "sc3_rate"]


def neighbors(x: pd.DataFrame) -> pd.DataFrame:
    """内側・外側の隣の艇の普段のST（壁・まくりの通りやすさ）."""
    x = x.sort_values(RACE + ["waku"])
    g = x.groupby(RACE)
    x["nb_in_st"] = g["c_st"].shift(1)
    x["nb_out_st"] = g["c_st"].shift(-1)
    x["nb_in_strank"] = g["k_strank"].shift(1)
    x["nb_out_strank"] = g["k_strank"].shift(-1)
    return x


def num(d, feats):
    return d[feats].apply(pd.to_numeric, errors="coerce").astype("float32")


def fit_pk(tr: pd.DataFrame):
    w = tr[(tr["finish"] == 1) & tr["kimarite"].notna()]
    y = w["kimarite"].astype(int) - 1
    return lgb.LGBMClassifier(objective="multiclass", **PARAMS).fit(
        num(w, PK_FEATS), y, categorical_feature=["jcd", "wind_dir"])


def pk_table(x: pd.DataFrame, mk) -> pd.DataFrame:
    """各艇が勝ったときの決まり手の確率（枠ごとの候補だけに割り戻す）→ 縦長 RACE, waku, kim, pk."""
    pr = mk.predict_proba(num(x, PK_FEATS))
    out = []
    for k in KIMS:
        out.append(x[RACE + ["waku"]].assign(kim=k, pk=pr[:, k - 1]))
    t = pd.concat(out, ignore_index=True)
    t["pk_raw"] = t["pk"]
    t = t[[k in ALLOWED[w] for w, k in zip(t["waku"], t["kim"])]]
    t["pk"] /= t.groupby(RACE + ["waku"])["pk"].transform("sum")
    return t


def _pairs(x, first, sc, tabs, second=None):
    """first: RACE + w1_waku + kim（+ w2_waku）。残りの艇の行を作る."""
    _, b2, b2v, b3 = tabs
    wcols = x[RACE + WIN_P + ["toban", "gi0", "lo"]].rename(
        columns={c: f"w1_{c}" for c in WIN_P + ["toban", "gi0", "lo"]})
    f = first.merge(wcols, on=RACE + ["w1_waku"])
    d = x.merge(f, on=RACE)
    d = d[d["waku"] != d["w1_waku"]]
    d["rel1"] = d["waku"] - d["w1_waku"]
    d["adj1"] = (d["rel1"].abs() == 1).astype(float)
    d = d.merge(b2.rename(columns={"a": "w1_waku", "kimarite": "kim", "b": "waku"}), on=["fold", "w1_waku", "kim", "waku"], how="left")
    d = d.merge(b2v.rename(columns={"a": "w1_waku", "kimarite": "kim", "b": "waku"}),
                on=["fold", "jcd", "w1_waku", "kim", "waku"], how="left")
    hi, lo = d["w1_gi0"].to_numpy(), d["w1_lo"].to_numpy()
    tb, a, k = d["w1_toban"].to_numpy(), d["w1_waku"].to_numpy(), d["kim"].to_numpy()
    d["sc_n"] = sc.count(tb, a, k, lo, hi)
    d["sc_b"] = sc.count(tb, a, k, lo, hi, d["waku"].to_numpy(), 2)
    d["sc_rate"] = d["sc_b"] / d["sc_n"].where(d["sc_n"] > 0)
    if second is not None:
        s2 = x[RACE + ["waku", "nat_win", "c_win"]].rename(
            columns={"waku": "w2_waku", "nat_win": "w2_nat_win", "c_win": "w2_c_win"})
        d = d.merge(second.merge(s2, on=RACE + ["w2_waku"]), on=RACE + ["w1_waku", "kim"])
        d = d[d["waku"] != d["w2_waku"]]
        d["rel2"] = d["waku"] - d["w2_waku"]
        d["adj2"] = (d["rel2"].abs() == 1).astype(float)
        d = d.merge(b3.rename(columns={"a": "w1_waku", "kimarite": "kim", "b": "w2_waku", "c": "waku"}),
                    on=["fold", "w1_waku", "kim", "w2_waku", "waku"], how="left")
        d["sc3_n"] = d["sc_n"]
        d["sc3_c"] = sc.count(d["w1_toban"].to_numpy(), d["w1_waku"].to_numpy(), d["kim"].to_numpy(),
                     d["w1_lo"].to_numpy(), d["w1_gi0"].to_numpy(), d["waku"].to_numpy(), 3)
        d["sc3_rate"] = d["sc3_c"] / d["sc3_n"].where(d["sc3_n"] > 0)
    return d


def fit_place(tr, sc, tabs):
    fin = tr[tr["finish"].between(1, 3) & tr["kimarite"].notna()]
    ok = fin.groupby(RACE)["finish"].nunique()
    ok = ok[ok == 3].reset_index()[RACE]
    first = fin[fin["finish"] == 1][RACE + ["waku", "kimarite"]].merge(ok, on=RACE)
    first = first.rename(columns={"waku": "w1_waku", "kimarite": "kim"})
    first["kim"] = first["kim"].astype(int)
    sec = fin[fin["finish"] == 2][RACE + ["waku"]].merge(ok, on=RACE).rename(columns={"waku": "w2_waku"})
    d2 = _pairs(tr, first, sc, tabs)
    d2["y"] = (d2["finish"] == 2).fillna(False).astype(int)
    m2 = lgb.LGBMClassifier(**PARAMS).fit(num(d2, P2K), d2["y"], categorical_feature=["jcd", "wind_dir", "kim"])
    del d2
    s = sec.merge(first, on=RACE)
    d3 = _pairs(tr, first, sc, tabs, s[RACE + ["w1_waku", "kim", "w2_waku"]])
    d3["y"] = (d3["finish"] == 3).fillna(False).astype(int)
    m3 = lgb.LGBMClassifier(**PARAMS).fit(num(d3, P3K), d3["y"], categorical_feature=["jcd", "wind_dir", "kim"])
    return m2, m3


def trifecta(x, pk, m2, m3, sc, tabs, chunk=1500, log=print):
    """3連単120通りの確率（決まり手で混ぜる）。kim_mix に決まり手ごとの内訳は持たない."""
    keys = x[RACE].drop_duplicates().reset_index(drop=True)
    outs = []
    for i in range(0, len(keys), chunk):
        k = keys.iloc[i:i + chunk]
        xx = x.merge(k, on=RACE)
        pp = pk.merge(k, on=RACE).rename(columns={"waku": "w1_waku"})
        first = pp[RACE + ["w1_waku", "kim"]]
        d2 = _pairs(xx, first, sc, tabs)
        d2["q2"] = m2.predict_proba(num(d2, P2K))[:, 1]
        d2["q2"] /= d2.groupby(RACE + ["w1_waku", "kim"])["q2"].transform("sum")
        sec = d2[RACE + ["w1_waku", "kim", "waku"]].rename(columns={"waku": "w2_waku"})
        d3 = _pairs(xx, first, sc, tabs, sec)
        d3["q3"] = m3.predict_proba(num(d3, P3K))[:, 1]
        d3["q3"] /= d3.groupby(RACE + ["w1_waku", "kim", "w2_waku"])["q3"].transform("sum")
        t = d3[RACE + ["w1_waku", "kim", "w2_waku", "waku", "q3"]].rename(columns={"waku": "w3_waku"})
        t = t.merge(d2[RACE + ["w1_waku", "kim", "waku", "q2"]].rename(columns={"waku": "w2_waku"}),
                    on=RACE + ["w1_waku", "kim", "w2_waku"])
        t = t.merge(pp[RACE + ["w1_waku", "kim", "pk"]], on=RACE + ["w1_waku", "kim"])
        p1 = xx[RACE + ["waku", "p1"]].rename(columns={"waku": "w1_waku", "p1": "pa"})
        t = t.merge(p1, on=RACE + ["w1_waku"])
        t["prob"] = t["pa"] * t["pk"] * t["q2"] * t["q3"]
        o = t.groupby(RACE + ["w1_waku", "w2_waku", "w3_waku"], as_index=False)["prob"].sum()
        outs.append(o.rename(columns={"w1_waku": "a", "w2_waku": "b", "w3_waku": "c"}))
        log("chunk", i)
    return pd.concat(outs, ignore_index=True)


# ---------------------------------------------------------------- 通知の見解（展開の説明）用
# 2026-12-10 オーナー決定：決まり手型は予想・買い目には入れず、見解の展開の説明にだけ使う
KNAME = {1: "逃げ", 2: "差し", 3: "まくり", 4: "まくり差し", 5: "抜き", 6: "恵まれ"}
VIEW_M = 10        # 本人の勝ち方を場の傾向と混ぜるときの強さ（勝ち10回分）
VIEW_MIN_WINS = 3  # 本人のそのコースでの勝ちがこれ未満ならデータ不足と書く


def view_data(e: pd.DataFrame, r: pd.DataFrame, today: pd.DataFrame, n: int = N_RECENT) -> tuple[dict, dict]:
    """朝の予想で使う：レースごと・艇ごとの決まり手の見立てと、決まり手ごとの2・3着の枠の割合.

    today: 当日の番組表（jcd, rno, waku, toban）。返り値 ({(jcd, rno): {waku: {...}}}, {"a-k": {"b2": {...}, "c3": {...}}})
    """
    h = history(e, r)
    last = h.groupby("toban").tail(n)
    w = last[(last["finish"] == 1) & last["course"].between(1, 6) & last["kimarite"].notna()]
    own = w.groupby(["toban", "course", "kimarite"]).size()
    # 場×枠の決まり手の割合（全期間）
    fin = h[h["finish"].between(1, 3)].pivot_table(index=RACE, columns="finish", values="waku", aggfunc="first").dropna()
    fin.columns = ["a", "b", "c"]
    fin = fin.reset_index().merge(r[RACE + ["kimarite"]], on=RACE).dropna(subset=["kimarite"])
    fin[["a", "b", "c", "kimarite"]] = fin[["a", "b", "c", "kimarite"]].astype(int)
    vk = fin.groupby(["jcd", "a", "kimarite"]).size()
    nk = fin.groupby(["a", "kimarite"]).size()
    tab = {}
    for (a, k), g in fin.groupby(["a", "kimarite"]):
        if len(g) < 100:
            continue
        tab[f"{a}-{k}"] = {"n": int(len(g)),
                           "b2": {str(b): round(float(v), 3) for b, v in g["b"].value_counts(normalize=True).items()},
                           "c3": {str(c): round(float(v), 3) for c, v in g["c"].value_counts(normalize=True).items()}}
    out = {}
    for (j, rn), g in today.groupby(["jcd", "rno"]):
        d = {}
        for _, x in g.iterrows():
            a, tb = int(x["waku"]), int(x["toban"])
            try:
                v = vk.loc[(int(j), a)]
            except KeyError:
                v = pd.Series(dtype=float)
            if v.sum() < 100:
                v = nk.loc[a]
            base = (v / v.sum()).to_dict()
            try:
                o = own.loc[(tb, a)].to_dict()
            except KeyError:
                o = {}
            on = sum(o.values())
            pk = {k: (o.get(k, 0) + base.get(k, 0) * VIEW_M) / (on + VIEW_M) for k in KIMS}
            pk = {str(k): round(float(p), 3) for k, p in pk.items() if p >= 0.03}
            d[str(a)] = {"pk": pk, "own": {str(int(k)): int(c) for k, c in o.items()}, "n": int(on)}
        out[(int(j), int(rn))] = d
    return out, tab


def view_text(kim: dict, tab: dict, w: int, name: str) -> str:
    """1艇分：「〇号艇〇〇が勝つなら まくり51%…（本人の4コースの勝ち5回：まくり3…）。まくりなら2着は…」."""
    d = (kim or {}).get(str(w))
    if not d:
        return ""
    pk = sorted(((int(k), v) for k, v in d["pk"].items()), key=lambda z: -z[1])
    s = f"{w}号艇{name}が勝つなら" + "・".join(f"{KNAME[k]}{v*100:.0f}%" for k, v in pk[:3])
    if d["n"] >= VIEW_MIN_WINS:
        own = sorted(((int(k), c) for k, c in d["own"].items()), key=lambda z: -z[1])
        s += f"（本人の{w}コースの勝ち{d['n']}回：" + "・".join(f"{KNAME[k]}{c}" for k, c in own) + "）"
    else:
        s += f"（本人の{w}コースの勝ちは{d['n']}回でデータ不足、場の傾向）"
    parts = []
    for k, v in pk[:2]:
        t = tab.get(f"{w}-{k}")
        if not t or v < 0.15:
            continue
        b2 = sorted(((int(b), x) for b, x in t["b2"].items()), key=lambda z: -z[1])[:2]
        parts.append(f"{KNAME[k]}なら2着は" + "・".join(f"{b}号艇{x*100:.0f}%" for b, x in b2))
    if parts:
        s += "。" + "、".join(parts)
    return s + "。"
