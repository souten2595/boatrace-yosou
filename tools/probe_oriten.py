"""各場のオリジナル展示ページの構造確認（少数アクセス・間隔あり）."""
import re, sys, time, urllib.request
from bs4 import BeautifulSoup

UA = {"User-Agent": "Mozilla/5.0 (boatrace-yosou personal research)"}


def get(u):
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
            b = r.read()
            for enc in ("utf-8", "cp932", "euc-jp"):
                try:
                    return r.status, b.decode(enc)
                except UnicodeDecodeError:
                    pass
            return r.status, b.decode("utf-8", "replace")
    except Exception as e:  # noqa
        return str(e), ""


def show(name, u, links=False):
    st, h = get(u)
    s = BeautifulSoup(h, "html.parser")
    txt = re.sub(r"\s+", " ", s.get_text(" "))
    print(f"\n===== {name} {st} len={len(h)} {u}")
    for kw in ("一周", "周回", "まわり足", "回り足", "直線", "半周"):
        i = txt.find(kw)
        if i >= 0:
            print(f"  [{kw}] …{txt[max(0, i-80):i+260]}…")
            break
    else:
        print("  (no keywords) head:", txt[:300])
    if links:
        for a in s.select("a[href]"):
            hr = a["href"]
            if re.search(r"yoso|yosou|cyokuzen|chokuzen|tenji|直前", hr + a.get_text(), re.I):
                print("   link", a.get_text(strip=True)[:20], hr)
    time.sleep(3)


def dump(name, u):
    st, h = get(u)
    s = BeautifulSoup(h, "html.parser")
    print(f"\n===== {name} {st}")
    for i, t in enumerate(s.select("table")):
        txt = t.get_text(" ", strip=True)
        if not re.search("一周|周回", txt):
            continue
        print(f"--- table#{i} class={t.get('class')} parent={t.parent.get('class')}")
        for r in t.select("tr")[:5]:
            cells = r.find_all(["th", "td"], recursive=False)
            print("   ", len(cells), [ (c.name, c.get("colspan"), c.get("rowspan"), c.get_text(" ", strip=True)[:14]) for c in cells])
    time.sleep(3)


for n, u in [("尼崎", "https://www.boatrace-amagasaki.jp/modules/yosou/group-cyokuzen.php?day=20261202&race=1&kind=2&if=1"),
             ("下関", "https://www.boatrace-shimonoseki.jp/modules/yosou/group-cyokuzen.php?day=20261205&race=1&kind=2&if=1"),
             ("若松", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20261205&race=1&kind=2&if=1"),
             ("大村", "https://omurakyotei.jp/yosou/sp/syussou/?day=20261207&race=01")]:
    dump(n, u)
