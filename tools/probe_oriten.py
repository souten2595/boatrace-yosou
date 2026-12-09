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
    ("尼崎 2022", "https://www.boatrace-amagasaki.jp/modules/yosou/group-cyokuzen.php?day=20220105&race=1&kind=2&if=1"),
    ("下関 2022", "https://www.boatrace-shimonoseki.jp/modules/yosou/group-cyokuzen.php?day=20220104&race=1&kind=2&if=1"),
    ("大村 2022", "https://omurakyotei.jp/yosou/sp/syussou/?day=20220104&race=01"),
    ("若松 2025", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20250101&race=1&kind=2&if=1"),
    ("若松 2024", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20240105&race=1&kind=2&if=1"),
    ("若松 2023b", "https://www.wmb.jp/modules/yosou/group-cyokuzen.php?day=20230105&race=1&kind=2&if=1"),
    ("桐生 最近", "https://www.kiryu-kyotei.com/modules/yosou/group-cyokuzen.php?day=20261202&race=1&kind=2&if=1"),
    ("桐生 2023", "https://www.kiryu-kyotei.com/modules/yosou/group-cyokuzen.php?day=20230102&race=1&kind=2&if=1"),
]
for n, u in T:
    show(n, u)
st, h = get("https://www.kiryu-kyotei.com/modules/yosou/?mode=cyokuzen")
print("\n===== 桐生 cyokuzen", st, len(h)); print(re.findall(r"[\w./?=&-]*cyokuzen[\w./?=&%-]*", h)[:20]); time.sleep(3)
for n, u in [("住之江 sp0501", "https://www.boatrace-suminoe.jp/asp/kyogi/12/sp/yoso0501.htm"),
             ("丸亀 pc0502", "https://www.marugameboat.jp/asp/kyogi/15/pc/yoso0502.htm"),
             ("蒲郡 top", "https://www.gamagori-kyotei.com/")]:
    st, h = get(u)
    print(f"\n===== {n} {st} {len(h)}")
    print(sorted(set(re.findall(r"""(?:href|src|action|url)\s*[=:]\s*["']([^"']+)["']""", h)))[:80])
    print([m for m in re.findall(r"[\w./?=&-]*(?:yoso|cyoku|tenji|kyogi)[\w./?=&%-]*", h)][:40])
    time.sleep(3)
