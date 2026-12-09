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


def links(name, u):
    st, h = get(u)
    s = BeautifulSoup(h, "html.parser")
    print(f"\n===== {name} {st} len={len(h)}")
    print(" text:", re.sub(r"\s+", " ", s.get_text(" "))[:600])
    for a in s.select("a[href]"):
        t = a.get_text(strip=True)
        if re.search("直前|展示|オリ|cyoku|tenji|yoso", t + a["href"], re.I):
            print("  link", t[:20], a["href"])
    for sc in s.select("script[src]"):
        print("  script", sc["src"])
    print("  urls", sorted(set(re.findall(r"[\w/.-]*(?:ajax|json|api|cyokuzen|chokuzen|tenji|ori)[\w/.?=&%-]*", h)))[:30])
    time.sleep(3)


st, h = get("https://www.gamagori-kyotei.com/asp/gamagori/kyogi/kyogihtml/index.htm")
print("===== 蒲郡 dirs", sorted(set(re.findall(r"kyogihtml/([\w]+)/([a-z_]+)(\d{10})?", h)))[:80])
time.sleep(3)
st, h = get("https://www.kiryu-kyotei.com/sp/page/yosou/js/yosou.js?ver=2.0.5")
print("===== 桐生 js", st, len(h))
for m in re.finditer(r".{0,80}(?:url|ajax|\.php|cyokuzen).{0,120}", h):
    print("  ", m.group(0).strip()[:220])
time.sleep(3)
