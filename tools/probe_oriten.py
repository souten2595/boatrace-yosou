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


T = [
    ("尼崎 最近", "https://www.boatrace-amagasaki.jp/modules/yosou/group-cyokuzen.php?day=20261202&race=1&kind=2&if=1"),
    ("尼崎 2023", "https://www.boatrace-amagasaki.jp/modules/yosou/group-cyokuzen.php?day=20230106&race=1&kind=2&if=1"),
    ("下関 最近", "https://www.boatrace-shimonoseki.jp/modules/yosou/group-cyokuzen.php?day=20261205&race=1&kind=2&if=1"),
    ("下関 2023", "https://www.boatrace-shimonoseki.jp/modules/yosou/group-cyokuzen.php?day=20230101&race=1&kind=2&if=1"),
    ("若松 最近", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20261205&race=1&kind=2&if=1"),
    ("若松 2023", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20230101&race=1&kind=2&if=1"),
    ("大村 最近", "https://omurakyotei.jp/yosou/sp/syussou/?day=20261207&race=01"),
    ("大村 2023", "https://omurakyotei.jp/yosou/sp/syussou/?day=20230101&race=01"),
    ("桐生 day", "https://www.kiryu-kyotei.com/sp/?page=yosou-cyokuzen&race=1&day=20261202"),
]
for n, u in T:
    show(n, u)
for n, u in [("住之江 top", "https://www.boatrace-suminoe.jp/"), ("蒲郡 top", "https://www.gamagori-kyotei.com/"),
             ("丸亀 top", "https://www.marugameboat.jp/"), ("桐生 top", "https://www.kiryu-kyotei.com/")]:
    show(n, u, links=True)
for n, u in [("丸亀 0502", "https://www.marugameboat.jp/asp/kyogi/15/pc/yoso0502.htm"),
             ("住之江 0501", "https://www.boatrace-suminoe.jp/asp/kyogi/12/sp/yoso0501.htm")]:
    show(n, u, links=True)
# robots.txt
for d in ("www.boatrace-amagasaki.jp", "www.wmb.jp", "omurakyotei.jp", "www.boatrace-suminoe.jp",
          "www.gamagori-kyotei.com", "www.marugameboat.jp", "www.kiryu-kyotei.com", "www.boatrace-shimonoseki.jp"):
    st, h = get(f"https://{d}/robots.txt")
    print(f"\n--- robots {d} {st}\n{h[:400]}")
    time.sleep(1)
