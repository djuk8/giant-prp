#!/bin/bash
# queue.sh - keeps the cards busy from one window to the next (26 Dec 2026; next_window.sh knew one step only).
# Once a minute, for the running window (the ~/giant_wN with the highest number that has a ledger):
#  1. it notes the command of every card's worker;
#  2. when the window is done (RESULT.txt) or given up (GIVEN_UP.txt), it opens the next window from the first list named
#  in ~/queue.txt that is finished and not used yet, and puts every card on it with the program, batch and options the
#  card ran last (no worker ever seen: the choice.txt of ~/giant_v14). The new window is ~/giant_w<next number>;
#  3. when ONE end of the window is known, it writes the chance that the gap still passes the target to
#  ~/queue_state.txt (chance_now.py) and gives the window up when that chance is below LINE on two looks in a row
#  AND a fresh list is ready. Not with QGIVEUP=0, and not while ~/QUEUE_HOLD exists;
#  4. when a deeper list of the window's own centre is finished in ~/giant_v06 (the same M, a greater B), it puts it into
#  the window (take_over.py: every check must hold, the old list is kept); the workers read it at their next batch.
#  The deepest list is tried first; a list that was refused is not tried again;
#  5. a card whose worker is gone for three looks is started again on the window, at most three times a window. Not when
#  the window has a STOP file or the card a STOP_<card> file. A FAILED_<card>.txt is kept under a name with the time.
#  A card that stays off loses its claim, so that the other cards test its candidates.
# By hand: touch ~/giant_wN/GIVEN_UP.txt gives window N up; touch ~/QUEUE_HOLD stops the giving up; touch ~/QUEUE_STOP
# ends this script (the cards go on). A given-up window keeps its ledger; its tests in flight are stopped.
SV=${QSV:-$HOME/giant_v06}; T=${QTARGET:-16045848}; CARDS=${QCARDS:-0 1 2 3 4 5 6 7}; NAP=${QNAP:-60}; LINE=${QLINE:-0.33}; GIVEUP=${QGIVEUP:-1}; Q=${QFILE:-$HOME/queue.txt}
say() { echo "$(date -u '+%d %b %H:%M:%S') UTC  $*"; }
now() { date -u '+%d %b %H:%M UTC'; }
cur() { for d in "$HOME"/giant_w[0-9]*; do [ -s "$d/ledger.csv" ] && echo "${d##*giant_w} $d"; done | sort -n | tail -n 1 | cut -d' ' -f2; }
ready() { grep -q "after B" "$SV/${1}_sieve.txt" 2>/dev/null && [ -s "$SV/$1.surv" ] && [ -s "$SV/$1.M.hex" ]; }
used() { cat "$HOME"/giant_w[0-9]*/FROM.txt 2>/dev/null | grep -qx "list $1"; }
fresh() { for L in $(grep -v "^#" "$Q" 2>/dev/null); do ready "$L" && ! used "$L" && { echo "$L"; return; }; done; }
depth() { D0=$(sed -n 's/^depth //p' "$1/FROM.txt" 2>/dev/null | head -n 1); echo "${D0:-1000000000000}"; }
deeper() { for f in "$SV"/*.info; do n=$(basename "${f%.info}"); ready "$n" || continue; cmp -s "$SV/$n.M.hex" "$1/M.hex" || continue
        b=$(grep -o " B=[0-9]*" "$f" | head -n 1 | cut -d= -f2); [ -n "$b" ] && [ "$b" -gt "$2" ] && echo "$b $n"; done | sort -rn | cut -d' ' -f2; }
opt() { echo "$1" | awk -v o="$2" '{for (i = 1; i < NF; i++) if ($i == o) {print $(i + 1); exit}}'; }
alive() { pgrep -af "window.py work --dir $1 .*--device $2 " | grep " python3 window.py work " | head -n 1; }
declare -A CMD GONE AGAIN; LOW=0; TOLD=""; IDLE=0; SEEN=""; ANN=""; TRIED=""; ANY=""
any_cmd() {  # ANY = a command to copy for a card that has none of its own: another card's, else the choice of the newest kit
    ANY=""; for D2 in $CARDS; do [ -n "${CMD[$D2]:-}" ] && { ANY=${CMD[$D2]}; return 0; }; done
    for K in "$HOME/giant_v14" "$HOME/giant_v13"; do
        if [ -s "$K/choice.txt" ] && [ -x "$K/giant_prp" ]; then ANY=$( . "$K/choice.txt"; echo "0 python3 window.py work --dir none --bin $K/giant_prp --device 0 --batch $BATCH --extra --check 5000 --ntt${CT:+ --cthreads $CT}${TAIL:+ --tail $TAIL}" ); say "no worker was seen: the choice of $K is taken"; return 0; fi
    done; return 1; }
start_card() {  # window, its number, card
    C=${CMD[$3]:-$ANY}; [ -n "$(opt "$C" --bin)" ] || C=$ANY; BIN=$(opt "$C" --bin); BB=$(opt "$C" --batch); X=${C#*--extra }
    [ -x "$BIN" ] && [ -n "$BB" ] || { say "card $3: no program to start"; return 1; }
    ( cd "$(dirname "$BIN")" && PYTHONUNBUFFERED=1 exec setsid nohup python3 window.py work --dir "$1" --bin "$BIN" --device "$3" --batch "$BB" --extra "$X" >> "w${2}_c$3.log" 2>&1 < /dev/null ) &
    say "card $3: on window $2 with $BIN, batch $BB, options: $X"; }
say "the queue starts. Running window: $(cur). Lists in the queue: $(grep -v "^#" "$Q" 2>/dev/null | tr '\n' ' '). Give-up line: $LINE$([ "$GIVEUP" = 1 ] || echo " (giving up is switched off)")"
while [ ! -e "$HOME/QUEUE_STOP" ]; do
    W=$(cur); [ -n "$W" ] || { sleep "$NAP"; continue; }
    N=${W##*giant_w}; OVER=""; [ -s "$W/RESULT.txt" ] && OVER="done"; [ -z "$OVER" ] && [ -e "$W/GIVEN_UP.txt" ] && OVER="given up"
    for D in $CARDS; do L=$(alive "$W" "$D"); if [ -n "$L" ]; then CMD[$D]=$L; GONE[$D]=0; else GONE[$D]=$(( ${GONE[$D]:-0} + 1 )); fi; done
    if [ -z "$OVER" ]; then
        if [ ! -e "$W/STOP" ]; then for D in $CARDS; do  # a card without a worker
            [ "${GONE[$D]}" -ge 3 ] && [ ! -e "$W/STOP_$D" ] || continue; K2="$W:$D"
            [ "$D" = 0 ] && pgrep -f "quick_v[0-9]*\.sh" > /dev/null && continue  # a test run holds card 0
            if [ "${AGAIN[$K2]:-0}" -ge 3 ]; then [ "${AGAIN[$K2]}" = 3 ] && { rm -f "$W/claim_$D.txt"; AGAIN[$K2]=4
                    say "card $D has no worker on $W and was started again three times already: IT STAYS OFF. Its claim is dropped, the other cards take its candidates. Look at the FAILED files in $W and at log_$D.txt"; }; continue; fi
            AGAIN[$K2]=$(( ${AGAIN[$K2]:-0} + 1 )); GONE[$D]=0; [ -e "$W/FAILED_$D.txt" ] && mv "$W/FAILED_$D.txt" "$W/FAILED_${D}_$(date -u '+%d%H%M%S').txt"
            say "card $D has no worker on $W for three looks: it is started again (time ${AGAIN[$K2]} of 3)"; any_cmd && start_card "$W" "$N" "$D"
        done; fi
        DEPTH=$(depth "$W")
        for DL in $(deeper "$W" "$DEPTH"); do case " $TRIED " in *" $W:$DL "*) continue;; esac  # a deeper list of this window
            R=$(timeout 600 python3 "$HOME/take_over.py" "$W" "$SV/$DL" 2>&1 | tail -n 1); say "$W: the deeper list $DL: $R"
            case "$R" in taken*) DEPTH=$(depth "$W"); break;; *) TRIED="$TRIED $W:$DL";; esac; done
        ST=$(timeout 120 python3 "$HOME/chance_now.py" "$W" "$DEPTH" 2>/dev/null); set -- $ST; F=$(fresh)
        case "$1" in
            one) PC=$(awk -v c="$5" 'BEGIN {printf "%.1f", 100 * c}')
                echo "$(now)  $W: the $2 end is known (M$3). The other side needs $4 more composite: chance of the target $PC% (give-up line $(awk -v l="$LINE" 'BEGIN {printf "%.0f", 100 * l}')%). Fresh list ready: ${F:-none}" > "$HOME/queue_state.txt"
                [ "$SEEN" = "$W $2 $3" ] || { say "$W: the $2 end is known (M$3). The other side needs $4 more composite: chance of the target $PC%"; SEEN="$W $2 $3"; }
                if awk -v c="$5" -v l="$LINE" 'BEGIN {exit !(c < l)}'; then LOW=$((LOW + 1)); else LOW=0; fi
                if [ "$LOW" -ge 2 ]; then
                    if [ "$GIVEUP" != 1 ] || [ -e "$HOME/QUEUE_HOLD" ]; then [ "$TOLD" = "hold $W" ] || { say "$W: chance $PC% is below the line, but giving up is switched off: the window goes on"; TOLD="hold $W"; }
                    elif [ -z "$F" ]; then [ "$TOLD" = "nolist $W" ] || { say "$W: chance $PC% is below the line, but no fresh list is ready: the window goes on"; TOLD="nolist $W"; }
                    else echo "given up $(now) by queue.sh: the $2 end is at M$3, the other side needs $4 more composite, chance of the target $PC%, below the line $LINE; next list $F" > "$W/GIVEN_UP.txt"
                        say "$W IS GIVEN UP: the $2 end is at M$3, chance of the target $PC% (line $LINE)"; OVER="given up"; fi
                fi;;
            both) LOW=0; echo "$(now)  $W: a probable prime on each side, the window ends by itself. Fresh list ready: ${F:-none}" > "$HOME/queue_state.txt";;
            none) LOW=0; echo "$(now)  $W: no end is known yet. Fresh list ready: ${F:-none}" > "$HOME/queue_state.txt";;
            *) LOW=0;;
        esac
    fi
    if [ -n "$OVER" ]; then
        if [ "$OVER" = "done" ] && [ "$ANN" != "$W" ]; then ANN=$W; say "$W is done:"; cat "$W/RESULT.txt"
            grep -q "RECORD CANDIDATE" "$W/RESULT.txt" && say "RECORD CANDIDATE in $W. Its two ends are in $W/prp_*.txt; they need the referee before any claim. The next window is opened all the same."; fi
        F=$(fresh)
        if [ -z "$F" ]; then
            if [ "$OVER" = "done" ]; then M="$W is done and NO finished list is in the queue ($Q): THE CARDS ARE IDLE. They start by themselves when a list is finished."
            else M="$W is given up, but no finished list is in the queue: the cards stay on it until one is"; fi
            [ $((IDLE % 10)) = 0 ] && say "$M"; echo "$(now)  $M" > "$HOME/queue_state.txt"; IDLE=$((IDLE + 1)); sleep "$NAP"; continue
        fi
        IDLE=0; LOW=0; TOLD=""
        pkill -f "window.py work --dir $W "; sleep 2; pkill -f "giant_prp --base $W/M.hex "; sleep "${QGRACE:-8}"
        any_cmd || { say "no worker was seen and no kit with a choice.txt: NOTHING STARTED, THE CARDS ARE IDLE"; sleep "$NAP"; continue; }
        NN=$((N + 1)); NW=$HOME/giant_w$NN
        python3 "$(dirname "$(opt "$ANY" --bin)")/window.py" init --dir "$NW" --surv "$SV/$F.surv" --base "$SV/$F.M.hex" --target "$T" || { say "the window $NW could not be made from the list $F: NOTHING STARTED, THE CARDS ARE IDLE"; sleep "$NAP"; continue; }
        printf 'list %s\ndepth %s\nmade %s after %s (%s)\n' "$F" "$(grep -o " B=[0-9]*" "$SV/$F.info" 2>/dev/null | head -n 1 | cut -d= -f2)" "$(now)" "$W" "$OVER" > "$NW/FROM.txt"
        say "the window $NW is made from the list $F"
        for D in $CARDS; do
            if [ "$D" = 0 ]; then for i in $(seq 240); do pgrep -f "quick_v[0-9]*\.sh" > /dev/null || break; [ "$i" = 1 ] && say "a test run holds card 0: card 0 waits for it"; sleep 10; done; fi
            start_card "$NW" "$NN" "$D"; GONE[$D]=0
        done
        echo "$(now)  $NW has just been opened from the list $F" > "$HOME/queue_state.txt"
    fi
    sleep "$NAP"
done
say "QUEUE_STOP is there: the queue ends (the cards go on with their window)"
