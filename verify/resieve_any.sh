#!/bin/bash
# resieve_any.sh - the second sieve (resieve.py) on every finished survivor list of one centre, the shallowest first.
#  resieve_any.sh NAME CENTRE.hex [WINDOW_DIR]
# One folder for all lists of that centre (~/resieve_NAME; a list of another width gets its own): no piece is done
# twice. A list whose report says EXACT already is not run again. Notes go to standard output.
S=${S:-$HOME/giant_v06}; NAME=$1; C=$2; W=$3; O=${O:-$HOME/resieve_$NAME}; PROCS=${PROCS:-128}; RS=${RS:-$HOME/q_new/resieve.py}; ex=0; no=0
say() { echo "$(date -u '+%d %b %H:%M UTC')  $*"; }
note() { grep -o "$1=[0-9]*" "$2" | head -n 1 | cut -d= -f2; }
[ -n "$NAME" ] && [ -s "$C" ] || { say "resieve_any.sh: no centre file ($C)"; exit 1; }
lists() { for f in "$S"/*.info; do L=${f%.info}; [ -s "$L.surv" ] && grep -q "after B:" "$f" && cmp -s "$L.M.hex" "$C" || continue
    echo "$(note " B" "$f") $(note " X" "$f") $L"; done | sort -n; }
XW=$(lists | awk '{ if ($2 + 0 > m) m = $2 + 0 } END { if (m) print m }')
[ -n "$XW" ] || { say "no finished list with the centre of $NAME in $S"; exit 1; }
while read -r B X L; do n=$(basename "$L"); out=$O; [ "$X" = "$XW" ] || out=$O.X$X; here=""
    [ -n "$W" ] && cmp -s "$L.surv" "$W/surv.txt" && here=". The window $(basename "$W") runs on this list"
    if grep -q "RESIEVE: EXACT" "$out/report_$n.txt" 2> /dev/null; then say "LIST $n (sieved to $B): done before, EXACT$here"; ex=$((ex + 1)); continue; fi
    say "LIST $n, sieved to $B by the first sieve$here"
    rm -f "$out/report.txt"  # the report of the list before: a run that is stopped must not leave it under this list's name
    nice -n 19 python3 "$RS" run --base "$L.M.hex" --surv "$L.surv" --info "$L.info" --out "$out" --procs "$PROCS" < /dev/null; rc=$?
    if grep -q "^the list $L.surv:" "$out/report.txt" 2> /dev/null; then cp "$out/report.txt" "$out/report_$n.txt"; else say "LIST $n: the run did not end (exit code $rc), no report. Paste the block again to go on; the finished pieces are kept"; fi
    if grep -q "RESIEVE: EXACT" "$out/report_$n.txt" 2> /dev/null; then ex=$((ex + 1)); else no=$((no + 1)); fi
done < <(lists)
say "the second sieve is done with $NAME: $ex list(s) EXACT, $no not"
