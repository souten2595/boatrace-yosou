#!/bin/sh
# 新しいチャットの準備を1回で（2026-12-10 オーナーと合意した待ち時間対策）
#   sh tools/setup_chat.sh
# 1. 必要なパッケージを入れる（数十秒）
# 2. 直前モデルの学習を後ろで始める（約2分20秒。終わると .cache/direct_<日付>_*.pkl ができ、以後の予想・試算がすぐ動く）
#    進み具合は .cache/setup.log
cd "$(dirname "$0")/.." || exit 1
# 0. データ（2026-12-12〜 非公開リポジトリ boatrace-data）を data/ に取り出す。
#    事前にチャットで add_repo souten2595/boatrace-data をしておく（git の通り道が開く）
if [ ! -d data/.git ] && [ -z "$(ls -A data 2>/dev/null)" ]; then
  rm -rf data && git clone -q --depth 50 https://github.com/souten2595/boatrace-data data && echo "データ取り出しOK"
fi
pip install -q --break-system-packages -r requirements.txt 2>&1 | grep -v "^WARNING" || true
mkdir -p .cache
HD=$(ls data/program/*.parquet | sed 's#.*/##; s#\.parquet##' | sort | tail -1)
nohup python3 -c "from boatdata import picks; picks.setup_direct('$HD'); print('done $HD')" > .cache/setup.log 2>&1 &
echo "パッケージOK。直前モデル（$HD）の学習を後ろで開始（.cache/setup.log）"
