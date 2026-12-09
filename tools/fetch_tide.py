"""気象庁の潮位表（推算潮位・毎時）を、潮の干満がある場の近くの地点について取得する（GitHub Actions で毎月1回。本番の予想の潮位に使う）.

出力: data/tide/stations.csv（地点一覧）, data/tide/hourly.parquet（jcd, stn, date, hour, tide[cm]）
"""
import re, time, io
import numpy as np, pandas as pd, requests

UA = {"User-Agent": "Mozilla/5.0 (boatrace-yosou research)"}
# 潮の干満がある場（海水・汽水）のおおよその位置
VENUES = {3: (35.683, 139.861), 4: (35.585, 139.745), 6: (34.698, 137.581), 7: (34.820, 137.222),
          8: (34.886, 136.828), 9: (34.706, 136.528), 14: (34.199, 134.611), 15: (34.298, 133.807),
          16: (34.457, 133.814), 17: (34.290, 132.291), 18: (34.040, 131.766), 19: (33.955, 130.935),
          20: (33.902, 130.795), 22: (33.595, 130.392), 24: (32.916, 129.941)}


def dms(s):
    m = re.findall(r"(\d+)", s)
    return int(m[0]) + int(m[1]) / 60 if len(m) >= 2 else np.nan


def stations():
    h = requests.get("https://www.data.jma.go.jp/kaiyou/db/tide/suisan/station.php", headers=UA, timeout=60)
    h.encoding = "utf-8"
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", h.text, re.S | re.I)
    out = []
    for r in rows:
        td = [re.sub(r"<.*?>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S | re.I)]
        if len(td) >= 5 and re.fullmatch(r"[A-Z0-9]{2}", td[1]):
            out.append(dict(stn=td[1], name=td[2], lat=dms(td[3]), lon=dms(td[4])))
    if not out:
        print(h.status_code, len(h.text), h.text[:3000])
    return pd.DataFrame(out)


def parse(txt, stn):
    rec = []
    for ln in txt.splitlines():
        if len(ln) < 80:
            continue
        try:
            v = [int(ln[i * 3:i * 3 + 3]) for i in range(24)]
            y, m, d = int(ln[72:74]), int(ln[74:76]), int(ln[76:78])
        except ValueError:
            continue
        for hr, t in enumerate(v):
            rec.append((f"20{y:02d}-{m:02d}-{d:02d}", hr, t))
    df = pd.DataFrame(rec, columns=["date", "hour", "tide"])
    df["stn"] = stn
    return df


def main():
    import os; os.makedirs("data/tide", exist_ok=True)
    st = stations()
    st.to_csv("data/tide/stations.csv", index=False)
    print(len(st), "stations")
    pick = {}
    for j, (la, lo) in VENUES.items():
        d = (st.lat - la) ** 2 + ((st.lon - lo) * np.cos(np.radians(la))) ** 2
        i = d.idxmin()
        pick[j] = st.loc[i, "stn"]
        print(j, st.loc[i, "name"], st.loc[i, "stn"], round(float(np.sqrt(d[i]) * 111), 1), "km")
    parts = []
    for stn in sorted(set(pick.values())):
        for y in range(2022, pd.Timestamp.now().year + 2):  # 翌年分は公開されていれば取る
            u = f"https://www.data.jma.go.jp/kaiyou/data/db/tide/suisan/txt/{y}/{stn}.txt"
            r = requests.get(u, headers=UA, timeout=60)
            print(u, r.status_code, flush=True)
            if r.ok:
                parts.append(parse(r.text, stn))
            time.sleep(2)
    t = pd.concat(parts)
    out = pd.concat([t[t.stn == s].assign(jcd=j) for j, s in pick.items()])
    out["date"] = pd.to_datetime(out["date"])
    out[["jcd", "hour", "tide"]] = out[["jcd", "hour", "tide"]].astype("int16")
    out.to_parquet("data/tide/hourly.parquet", compression="zstd", index=False)
    print(out.groupby("jcd").tide.describe())


if __name__ == "__main__":
    main()
