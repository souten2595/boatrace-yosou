"""Discord への通知（Webhook URL は環境変数 DISCORD_WEBHOOK_URL から読む）."""
from __future__ import annotations

import json
import os
import sys
import urllib.request


def send(text: str) -> None:
    url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not url:
        raise SystemExit("DISCORD_WEBHOOK_URL が設定されていません（GitHub の Secrets を確認）")
    body = json.dumps({"content": text[:1990], "username": "クロ"}).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "boatrace-yosou"})
    urllib.request.urlopen(req, timeout=30).read()


if __name__ == "__main__":
    send(" ".join(sys.argv[1:]) or "テスト通知です 🚤")
