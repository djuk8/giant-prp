#!/bin/bash
# referee_watch.sh - starts referee.py for every probable prime that shows up in ANY window (~/giant_wN/prp_<j>.txt),
# once each: five bases, GMP. A window that was given up is left alone. (The first watch knew windows 2 and 3 only.)
while true; do
    for W in "$HOME"/giant_w[0-9]*; do [ -e "$W/GIVEN_UP.txt" ] && continue; for f in "$W"/prp_*.txt; do [ -s "$f" ] || continue
        j=${f##*/prp_}; j=${j%.txt}; [ -e "$W/referee_$j.txt" ] && continue; pgrep -f "referee.py --dir $W --j $j\$" > /dev/null && continue
        echo "$(date -u '+%d %b %H:%M:%S') UTC  probable prime at offset $j in $W: the referee starts (five bases, GMP, hours)"
        setsid nohup python3 "$HOME/referee.py" --dir "$W" --j "$j" >> "$HOME/referee.log" 2>&1 < /dev/null &
    done; done
    sleep ${NAP:-60}
done
