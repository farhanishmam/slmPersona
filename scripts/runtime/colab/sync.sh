#!/bin/bash
# Every 15 minutes: archive finished runs, and copy the campaign to Drive when Drive is mounted.
ROOT=/content/campaign
DRIVE=/content/drive/MyDrive/twin2k-slm-colab-a100
mkdir -p $ROOT/archive $ROOT/logs
while true; do
  for p in $ROOT/runs/*/progress.json; do
    [ -f "$p" ] || continue
    rid=$(basename "$(dirname "$p")")
    if grep -q '"complete": true' "$p" && [ -d "$ROOT/results/$rid/scoring_v6" ] && [ ! -f "$ROOT/archive/$rid.tar.gz" ]; then
      tar -C $ROOT -czf "$ROOT/archive/$rid.tar.gz.tmp" "runs/$rid" "results/$rid" && mv "$ROOT/archive/$rid.tar.gz.tmp" "$ROOT/archive/$rid.tar.gz"
      echo "$(date -u +%FT%TZ) archived $rid" >> $ROOT/logs/sync.log
    fi
  done
  if [ -d /content/drive/MyDrive ]; then
    mkdir -p $DRIVE
    if command -v rsync >/dev/null; then
      rsync -a --exclude 'data/raw/' $ROOT/ $DRIVE/
    else
      cp -a -u $ROOT/. $DRIVE/
    fi && echo "$(date -u +%FT%TZ) drive sync ok" >> $ROOT/logs/sync.log
  fi
  sleep 900
done
