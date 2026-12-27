#!/bin/bash
# cpu_claim.sh - the processor side of a claim, one list after the other: the second sieve on the lists of the window
# that runs now, then on the lists that wait in the queue. Started by the block; notes: ~/resieve2.log.
Q=$HOME/q_new; S=${S:-$HOME/giant_v06}
W=$(for d in "$HOME"/giant_w[0-9]*; do [ -s "$d/ledger.csv" ] && echo "${d##*giant_w} $d"; done | sort -n | tail -n 1 | cut -d' ' -f2)
[ -s "$W/M.hex" ] || { echo "cpu_claim.sh: no running window found"; exit 1; }
bash "$Q/resieve_any.sh" "$(basename "$W" | sed 's/^giant_//')" "$W/M.hex" "$W"
for L in $(grep -v "^#" "$HOME/queue.txt" 2> /dev/null); do
    [ -s "$S/$L.M.hex" ] && ! cmp -s "$S/$L.M.hex" "$W/M.hex" && bash "$Q/resieve_any.sh" "$L" "$S/$L.M.hex"
done
echo "$(date -u '+%d %b %H:%M UTC')  cpu_claim.sh: all lists done"
