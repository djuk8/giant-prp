#!/bin/bash
# swap_w1.sh - move window 1 to the new kernel, card by card, each card at the moment it starts a new batch (so nothing
# that is in flight is thrown away: the old worker is stopped seconds after it claimed its next batch, the new one takes
# the same candidates). Residues do not depend on the kernel, the ledger goes on as one.
# usage (detached):  cd ~/giant_v07 && setsid nohup bash swap_w1.sh > swap_w1.log 2>&1 < /dev/null &
#   Kernel and batch come from choice.txt, written by the quick script when everything passed (override: bash swap_w1.sh 128 ntt).
#   Kernels: cufft, fused, ntt (the integer kernel of v1.0). With ntt, choice.txt may also name the block size of the
#   transform kernels (CT) and the way a product ends (TAIL: 0 three kernels, 1 or 2 one kernel; see README_v14.md).
#   NOW=1 swaps at once and gives up the batches in flight. CARDS="1 2" limits it to those cards.
set -u
cd "$(dirname "$0")" || exit 2
W=${W:-$HOME/giant_w1}; KERN=""; BATCH=""; CT=""; TAIL=""
[ -s choice.txt ] && . ./choice.txt
B=${1:-$BATCH}; KERN=${2:-$KERN}
[ -n "$B" ] && [ -n "$KERN" ] || { echo "SWAP: no choice.txt (the quick script did not end in PASS) and no batch and kernel given; not swapping"; exit 2; }
[ -x ./giant_prp ] && [ -s ./window.py ] || { echo "SWAP: giant_prp or window.py missing here"; exit 2; }
X="--check 5000"; [ "$KERN" = fused ] && X="--check 5000 --fused"; [ "$KERN" = ntt ] && X="--check 5000 --ntt${CT:+ --cthreads $CT}${TAIL:+ --tail $TAIL}"
echo "SWAP: window $W to kernel $KERN${TAIL:+ with --tail $TAIL}, batch $B"
one() {
    local D=$1 C="$W/claim_$1.txt" T0 T1
    if pgrep -f "window.py work --dir $W .*--bin $PWD/giant_prp --device $D " > /dev/null; then echo "card $D: already on the new kernel"; return; fi
    if [ "${NOW:-0}" != 1 ] && pgrep -f "window.py work --dir $W .*--device $D " > /dev/null; then
        T0=$(stat -c %Y "$C" 2>/dev/null || echo 0)
        while pgrep -f "window.py work --dir $W .*--device $D " > /dev/null; do T1=$(stat -c %Y "$C" 2>/dev/null || echo 0); [ "$T1" != "$T0" ] && break; sleep 15; done
    fi
    pkill -f "window.py work --dir $W .*--device $D "; sleep 2; pkill -f "giant_prp --base $W/M.hex .*--device $D "; sleep 6
    [ -e "$W/STOP" ] && { echo "card $D: STOP file in the window, not restarted"; return; }
    PYTHONUNBUFFERED=1 setsid nohup python3 window.py work --dir "$W" --bin "$PWD/giant_prp" --device "$D" --batch "$B" --extra "$X" > "w1_c$D.log" 2>&1 < /dev/null &
    echo "card $D: on the $KERN kernel with batch $B since $(date -u +%H:%M:%S) UTC"
}
for D in ${CARDS:-0 1 2 3 4 5 6 7}; do one "$D" & done
wait; echo "SWAP: done"; python3 window.py status --dir "$W"
