#!/bin/bash
# Republish the RL progress GIF whenever the trainer saves a new
# rl_last.pt (every eval, ~25 iters). Change-only, 60 s poll.
cd /root/makotalk-sticks3-pio/tools/rl_env || exit 1
LAST=""
while true; do
  M=$(stat -c %Y rl_last.pt 2>/dev/null || echo 0)
  if [ "$M" != "$LAST" ]; then
    LAST="$M"
    python3 rl_anim.py --publish >> rl_publish.log 2>&1
  fi
  sleep 60
done
