"""ページ構造の確認用（ログに構造の要約だけ出す）."""
import time, urllib.request
from bs4 import BeautifulSoup
UA = {"User-Agent": "boatrace-yosou personal research"}
B = "https://www.boatrace.jp/owpc/pc/race"
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
        return r.read().decode("utf-8", "replace")
for name, url in [("index", f"{B}/index?hd=20261208"),
                  ("beforeinfo", f"{B}/beforeinfo?rno=12&jcd=13&hd=20261208"),
                  ("odds3t", f"{B}/odds3t?rno=12&jcd=13&hd=20261208"),
                  ("odds2tf", f"{B}/odds2tf?rno=12&jcd=13&hd=20261208")]:
    s = BeautifulSoup(get(url), "html.parser")
    print(f"===== {name}")
    for i, t in enumerate(s.select("table")):
        cls = " ".join(t.parent.get("class", [])) + " | " + " ".join(t.get("class", []))
        rows = t.select("tr")
        print(f"--- table#{i} parent/cls=[{cls}] rows={len(rows)}")
        for r in rows[:4]:
            cells = [c.get_text(" ", strip=True)[:25] for c in r.select("th,td")]
            print("   ", len(cells), cells[:14])
        # 1行目の td の class と HTML を少しだけ
        td = t.select_one("tbody td")
        if td is not None:
            print("    td.class=", td.get("class"), " html=", str(td)[:160].replace("\n", " "))
    if name == "index":
        for a in s.select("a[href*='racelist']")[:6]:
            print("    link", a.get("href"))
        for el in s.select("[class*='is-']")[:0]:
            pass
    time.sleep(2)
