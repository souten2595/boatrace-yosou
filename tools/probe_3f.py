import urllib.request
from bs4 import BeautifulSoup
u="https://www.boatrace.jp/owpc/pc/race/odds3f?rno=12&jcd=13&hd=20261208"
s=BeautifulSoup(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"boatrace-yosou"}),timeout=30).read().decode(),"html.parser")
for i,t in enumerate(s.select("table")):
    rows=t.select("tr"); print("table",i,len(rows))
    for r in rows[:12]:
        cells=r.select("th,td")
        print("  ",len(cells),[ (c.get_text(" ",strip=True)[:8], c.get("rowspan"), " ".join(c.get("class",[]))[:22]) for c in cells][:12])
