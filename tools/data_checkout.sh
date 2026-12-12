#!/bin/sh
# data/ に非公開リポジトリ souten2595/boatrace-data を取り出す（2026-12-12〜）。
# ワークフローから:  env DATA_TOKEN=${{ secrets.DATA_TOKEN }}  sh tools/data_checkout.sh
# トークンは前後の空白を取り除いて使う（Secret に空白が入っていても動くように）。
set -e
cd "$(dirname "$0")/.."
T=$(printf %s "$DATA_TOKEN" | tr -d '[:space:]')
[ -n "$T" ] || { echo "DATA_TOKEN がありません"; exit 1; }
echo "::add-mask::$T"
if [ -d data/.git ]; then git -C data pull -q --rebase; exit 0; fi
if [ -e data ] && [ -n "$(ls -A data 2>/dev/null)" ]; then echo "data/ が空ではないので取り出せません"; exit 1; fi
rm -rf data
ok=0
for i in 1 2 3; do
  if git clone -q --depth 1 "https://x-access-token:${T}@github.com/souten2595/boatrace-data.git" data; then ok=1; break; fi
  sleep $((i * 10))
done
[ $ok = 1 ] || { echo "データの取り出しに失敗"; exit 1; }
git -C data config user.name "github-actions[bot]"
git -C data config user.email "41898282+github-actions[bot]@users.noreply.github.com"
echo "data: $(git -C data log -1 --format='%h %cd' --date=iso) $(du -sh data | cut -f1)"
