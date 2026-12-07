#!/bin/bash
# Try the browser helper page on THIS machine: a small test coordinator (its own port, nothing else touched) and Firefox. Usage: tests/webdoor_firefox.sh [PORT] [SECONDS]
# With a display (DISPLAY set) Firefox opens a window you can look at; without one it runs headless and prints the numbers the coordinator saw. Needs: cmake --build build --target test_webdoor
cd "$(dirname "$0")/.." || exit 1; PORT=${1:-17390}; SECS=${2:-300}; T=$(ls build/test_webdoor /tmp/hb/test_webdoor 2>/dev/null | head -1); [ -n "$T" ] || { echo "build test_webdoor first"; exit 1; }
"$T" serve "$PORT" "$SECS" > /tmp/webdoor_firefox.log 2>&1 & SRV=$!; sleep 1; URL="http://127.0.0.1:$PORT/helper?auto=1"; echo "page: $URL   (coordinator log: /tmp/webdoor_firefox.log, runs $SECS s)"
P=$(mktemp -d); if [ -n "$DISPLAY" ]; then firefox --no-remote --profile "$P" "$URL" & else timeout "$SECS" firefox --headless --profile "$P" "$URL" >/dev/null 2>&1 & fi
wait $SRV; tail -2 /tmp/webdoor_firefox.log
