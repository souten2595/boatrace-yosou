#!/bin/sh
# git push を3回まで やり直す（2026-12-12 C。ほかの仕組みが同時に保存して push が弾かれることがある）
for i in 1 2 3; do
  git pull -q --rebase && git push -q && exit 0
  echo "push やり直し $i"; sleep 7
done
echo "push に3回失敗"; exit 1
