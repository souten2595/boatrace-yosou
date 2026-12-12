#!/bin/sh
# ワークフローが失敗したときに data/review/health/<日付>.json へ記録する（2026-12-12 B。通知は送らない）
set +e
git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git rebase --abort 2>/dev/null
git stash -u -q 2>/dev/null
git pull -q --rebase
python3 -m boatdata.health fail "$1"
git add data/review/health && git commit -qm "失敗の記録 $1"
sh tools/push_retry.sh
exit 0
