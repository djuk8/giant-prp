#!/bin/bash
# status_now.sh - the status of the window that runs now, whatever its number, and what the queue says
W=$(for d in ~/giant_w[0-9]*; do [ -s "$d/ledger.csv" ] && echo "${d##*giant_w} $d"; done | sort -n | tail -n 1 | cut -d' ' -f2)
LN=$(sed -n 's/^list //p' "$W/FROM.txt" 2>/dev/null | head -n 1); DP=$(sed -n 's/^depth //p' "$W/FROM.txt" 2>/dev/null | head -n 1)
echo "=== the running window: $W${LN:+, from the list $LN}, sieved to ${DP:-1000000000000}"
sed "s|giant_w2|$(basename "$W")|g" ~/status.sh | bash
echo "=== the queue is $(pgrep -f "/queue\.sh" > /dev/null && echo running || echo "NOT RUNNING") (lists: $(grep -v "^#" ~/queue.txt 2>/dev/null | tr '\n' ' '))"
cat ~/queue_state.txt 2>/dev/null; tail -n 3 ~/queue.log 2>/dev/null | cut -c1-220
for L in $(grep -v "^#" ~/queue.txt 2>/dev/null); do U=$(grep -lx "list $L" ~/giant_w[0-9]*/FROM.txt 2>/dev/null | head -n 1)
    if [ -n "$U" ]; then echo "list $L: used by $(basename "$(dirname "$U")")"; elif grep -q "after B" ~/giant_v06/${L}_sieve.txt 2>/dev/null; then echo "list $L: finished, waits for its turn"
    elif pgrep -f "sieve_giant .*--out $L\$" > /dev/null; then echo "list $L: being sieved for $(ps -o etime= -p "$(pgrep -f "sieve_giant .*--out $L\$" | head -n 1)" | tr -d ' ')"; else echo "list $L: not started"; fi; done
