#!/usr/bin/env bash
# Liveness probe. Exits non-zero if the server is not answering, so a monitor
# (or the systemd unit's Restart=on-failure via a wrapper) can act.
#
# Checks /health AND a real one-token generation, because a wedged GPU can leave
# the HTTP layer answering while every forward pass hangs -- which is exactly
# what the one GPU Hang we saw looked like from outside.
set -u
HOST="${HOST:-127.0.0.1:8000}"
curl -fsS -m 5 "http://$HOST/health" >/dev/null || { echo "health endpoint down"; exit 1; }
OUT=$(curl -fsS -m "${GEN_TIMEOUT:-60}" "http://$HOST/v1/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling","prompt":"ping","max_tokens":1,"temperature":0.0}') \
  || { echo "generation did not complete"; exit 1; }
echo "$OUT" | grep -q '"text"' || { echo "malformed response: $OUT"; exit 1; }
echo "ok"
