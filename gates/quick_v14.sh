#!/bin/bash
# quick_v14.sh - giant_prp v1.4 on card 0 of box 7: the end of a product (last pass, Garner, carry) in ONE kernel.
# Three ways of ending a product are in the program, and this run measures all three on the card:
#   --tail 0   three kernels, as v1.3 (the reference; same words)
#   --tail 1   one kernel, blocks of 512 threads, one block on a multiprocessor (16 groups of 32 threads busy)
#   --tail 2   one kernel, blocks of 1024 threads in two teams, one block on a multiprocessor (32 groups busy)
# Order: build (nothing is touched if it fails; the assembler reports what each kernel takes), card 0 is freed, self-tests
# at full size (carry, every product, each one-kernel end against the three kernels word for word), the profile (bursts)
# of the three ways, STEADY runs in production mode (v1.3 as it runs now, then the ways of v1.4; the figure that decides
# is the seconds for a complete test), information on how much a multiprocessor gets done with fewer blocks on it,
# gates E and E2 for each one-kernel end, gate F (8 complete tests against the ledger of window 1) for the chosen one
# if it is faster, choice.txt for swap_w1.sh.
# Card 0 is given back at the end: with v1.4 only if every gate passed AND a complete test is at least 2% shorter than
# with v1.3 in this same run; otherwise with the kernel, kit and batch it had. Cards 1 to 7 are not touched.
# usage:  cd ~/giant_v14 && setsid nohup bash quick_v14.sh > quick_v14.log 2>&1 < /dev/null &     then: tail -f quick_v14.log
set -u
cd "$(dirname "$0")" || exit 2
WREF=${WREF:-$HOME/giant_w1}; WRUN=${WRUN:-$HOME/giant_w2}; D=${D:-0}; KS=${KS:-32 48 64 80}; PROF=${PROF:-60}; CT=512
OLDLOG=${OLDLOG:-$HOME/giant_v07/quick_v07.log}; CAP=${CAP:-128}; REFB=${REFB:-48}; V13=${V13:-$HOME/giant_v13/giant_prp}
SSTEPS=${SSTEPS:-120000}; ESTOP=${ESTOP:-20000}; E2STOP=${E2STOP:-2000}; SV=${SV:-$HOME/giant_v06}
REF13=""; REFE=""; SBEST=""; SEB=""; SKB=""; TB=""; ST=""; SE=""; TAILS=""; S0=""; E0=""; LASTOUT=""
name() { case "$1" in 0) echo "three kernels";; 1) echo "one kernel of 512 threads";; 2) echo "one kernel of 1024 threads";; esac; }
giveback() {   # card D gets back the kernel, kit and batch it had when this script started
    if [ -n "$OLDCMD" ] && [ -x "$OLDKIT/giant_prp" ] && [ -s "$OLDKIT/swap_w1.sh" ]; then echo "card $D goes back to window 2 on what it had (kernel $OLDK, batch $OLDB, kit $OLDKIT)"; ( cd "$OLDKIT" && W="$WRUN" CARDS="$D" NOW=1 bash swap_w1.sh "$OLDB" "$OLDK" | grep -v "^phase\|^next\|^---" )
    else echo "card $D is idle: it had no worker when this started, or its kit is gone"; fi
}
step() { echo; echo "=== $1  ($(date -u +%H:%M:%S) UTC)"; }
smi() { nvidia-smi --query-gpu=power.draw,clocks.sm --format=csv,noheader -i "$D" 2>/dev/null | tr -d '\n'; }
reg() { awk -v k="$1" '/Function properties for/ {f = $NF} /Used [0-9]+ registers/ {if (index(f, k)) {for (i = 1; i <= NF; i++) if ($i == "Used") {print $(i + 1); exit}}}' build_v14.log; }
regline() { echo "registers a thread, as built here: n_fwd $(reg 5n_fwd), n_mid $(reg 5n_mid), n_inv $(reg 5n_inv), n_crt $(reg 5n_crt), n_prop $(reg 6n_prop), n_tail $(reg 6n_tailP), n_tail2 $(reg 7n_tail2)"
    echo "    (a multiprocessor has 65,536 registers: two blocks of 512 threads on it, or one block of 1024, need 64 or fewer a thread)"
    awk '/Function properties for/ {f = $NF} /bytes stack frame/ {if ($1 + 0 > 0 && f ~ /[0-9]n_/) print "    a kernel with a stack frame: " f ", " $1 " bytes"}' build_v14.log; }
# steady BIN BATCH LABEL [EXTRA]: a run of SSTEPS steps in production mode on the first BATCH right-hand candidates of window 1;
# prints the speed over the last third of the steps (from the program's own progress lines, the same way for every
# version), the seconds of the whole run and what the card drew meanwhile; leaves the figures in the variables ST and SE
steady() {
    local BIN=$1 K=$2 LAB=$3 EXTRA=${4:-} OFFS T0 T1 OUT ERR A B SAMPLES BITS
    OFFS=$(tr -s ' \n' '\n\n' < "$WREF/surv.txt" | awk -v k="$K" '$1 > 0 && n < k {printf "%s%s", n ? "," : "", $1; n++}')
    K=$(echo "$OFFS" | tr ',' '\n' | grep -c .); ST=""
    ERR=$(mktemp); SAMPLES=$(mktemp); T0=$(date +%s)
    ( while sleep 20; do echo "$(smi)"; done ) > "$SAMPLES" 2>/dev/null & local SP=$!
    OUT=$("$BIN" --ntt --cthreads "$CT" --base "$WREF/M.hex" --offs "$OFFS" --device "$D" --stop "$SSTEPS" --check $((SSTEPS / 3)) $EXTRA 2> "$ERR"); local RC=$?
    kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; T1=$(date +%s)
    A=$(awk -v s=$((2 * (SSTEPS / 3))) '$1 == "step" && $2 == s {print $5}' "$ERR" | tail -n 1); B=$(awk -v s=$((3 * (SSTEPS / 3))) '$1 == "step" && $2 == s {print $5}' "$ERR" | tail -n 1)
    SE=""; BITS=$(echo "$OUT" | awk '/^GIANT/ {for (i = 1; i <= NF; i++) if ($i ~ /^bits=/) {print substr($i, 6); exit}}')
    if [ "$RC" = 0 ] && [ -n "$A" ] && [ -n "$B" ]; then ST=$(awk -v a="$A" -v b="$B" -v k="$K" 'BEGIN {printf "%.4f", (3 * b - 2 * a) / k}')
        # seconds for one complete test in a batch of this size: all its steps at the steady speed, plus its share of what this run spent outside the stepping
        [ -n "$BITS" ] && SE=$(awk -v st="$ST" -v bits="$BITS" -v wall=$((T1 - T0)) -v b="$B" -v n="$SSTEPS" -v k="$K" 'BEGIN {o = wall - n * b / 1000; if (o < 0) o = 0; printf "%.2f", st * (bits - 1) / 1000 + o / k}'); fi
    echo "$LAB, batch $K: ${ST:-no figure} ms per candidate-step over the last $((SSTEPS / 3)) of $SSTEPS steps; the whole run with its set-up and its end took $((T1 - T0)) s (exit $RC); that makes ${SE:-no figure} s for a complete test"
    echo "$OUT" | grep "^SUSTAIN" | sed 's/^/    the program'"'"'s own clock: /'
    [ -s "$SAMPLES" ] && echo "    power and clock of card $D every 20 s: $(paste -sd'|' "$SAMPLES" | sed 's/|/ | /g')"
    [ "$RC" = 0 ] || tail -n 3 "$ERR"
    rm -f "$ERR" "$SAMPLES"
}
[ -s "$WREF/ledger.csv" ] && [ -s "$WREF/M.hex" ] || { echo "QUICK V14: the reference window $WREF is not there"; exit 2; }
pgrep -f "quick_v0[0-9]*\.sh|quick_v1[0123]\.sh|first_v07\.sh" > /dev/null && { echo "QUICK V14: an older test run is still going on card $D. Start this again when it has printed its last line."; exit 2; }
step "build"
if ! nvcc -O3 -arch=sm_120 -Xptxas -v -o giant_prp giant_prp.cu -lcufft -lgmp > build_v14.log 2>&1; then
    echo "the build with the assembler's report did not go through; it said:"; grep -v "^ptxas info\|^ *[0-9]* bytes" build_v14.log | tail -n 6
    nvcc -O3 -arch=sm_120 -o giant_prp giant_prp.cu -lcufft -lgmp || { echo "QUICK V14: nvcc failed (nothing was touched, card $D still runs its worker)"; exit 2; }
fi
chmod +x giant_prp_ntt giant_prp_fused
regline; RT2=$(reg 7n_tail2)
if [ -n "$RT2" ] && [ "$RT2" -gt 64 ]; then
    echo "n_tail2 came out with $RT2 registers a thread: built once more with the registers of every kernel held at 64"
    if nvcc -O3 -arch=sm_120 -maxrregcount=64 -Xptxas -v -o giant_prp_r64 giant_prp.cu -lcufft -lgmp > build_r64.log 2>&1; then mv giant_prp_r64 giant_prp; cp build_r64.log build_v14.log; regline; else echo "that build failed; the first one stays"; fi
fi
step "card $D is freed"
python3 window.py status --dir "$WRUN" 2>/dev/null | head -n 2
OLDCMD=$(pgrep -af "window.py work --dir $WRUN .*--device $D " | head -n 1)            # what the card runs now, to give it back
OLDBIN=$(echo "$OLDCMD" | awk '{for (i = 1; i < NF; i++) if ($i == "--bin") {print $(i + 1); exit}}'); OLDB=$(echo "$OLDCMD" | awk '{for (i = 1; i < NF; i++) if ($i == "--batch") {print $(i + 1); exit}}')
OLDK=cufft; case "$OLDCMD" in *--ntt*) OLDK=ntt;; *--fused*) OLDK=fused;; esac; OLDKIT=$(dirname "${OLDBIN:-/nonexistent/x}")
if [ -n "$OLDCMD" ]; then echo "card $D was on kernel $OLDK, batch $OLDB, kit $OLDKIT"; else echo "card $D had no worker"; fi
pkill -f "gate_(stop|same)\.py"; pkill -f "window.py work --dir $WRUN .*--device $D "; sleep 2; pkill -f "giant_prp .*--device $D "; sleep 6
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader -i "$D"
J=$(tr -s ' \n' '\n\n' < "$WREF/surv.txt" | awk '$1 > 0 {print $1; exit}')
B8="--ntt --base $WREF/M.hex --offs $J --batch 8 --device $D"
step "self-tests at full size, on the card: the carry on both rings, every coefficient of every kind of product (both against GMP; a line for each kind that fails)"
./giant_prp $B8 --selftest-carry | tail -n 2; S1=${PIPESTATUS[0]}
./giant_prp $B8 --selftest-ntt | grep "FAIL\|^SELFTEST"; S2=${PIPESTATUS[0]}
./giant_prp $B8 --cthreads 256 --selftest-ntt | tail -n 1 | sed 's/$/  [transform kernels with 256 threads a block]/'; S3=${PIPESTATUS[0]}; [ "$S3" = 0 ] || S2=$S3
T1=9; T2=9; F1=9; EA1=9; EB1=9; EA2=9; EB2=9; EC=9; FASTER=0
if [ "$S1$S2" = 00 ]; then
    step "self-tests of the one-kernel end: every word and every flag against the three kernels (16 kinds: products on both rings with scale 1, 2 and per candidate, huge carries, carries that cannot be placed; a line for each kind that fails)"
    ./giant_prp $B8 --tail 1 --selftest-tail 2> tail1_err.txt | grep "FAIL\|^SELFTEST"; T1=${PIPESTATUS[0]}; [ "$T1" = 0 ] || tail -n 3 tail1_err.txt
    ./giant_prp $B8 --tail 2 --selftest-tail 2> tail2_err.txt | grep "FAIL\|^SELFTEST"; T2=${PIPESTATUS[0]}; [ "$T2" = 0 ] || tail -n 3 tail2_err.txt
    [ "$T1" = 0 ] && TAILS="1"; [ "$T2" = 0 ] && TAILS="$TAILS 2"
    echo "one-kernel ends that passed: ${TAILS:-none}"
fi
if [ "$S1$S2" = 00 ] && [ -n "$TAILS" ]; then
    step "the profile: bursts of $((PROF - 5)) steps on a rested card, for the cost of each kernel (a batch runs slower than this: see the steady runs below)"
    : > speed_v14.txt
    for T in 0 $TAILS; do for K in $KS; do
        OUT=$(./giant_prp --ntt --cthreads "$CT" --tail "$T" --base "$WREF/M.hex" --offs "$J" --batch "$K" --device "$D" --profile "$PROF" --check 0 2>&1)
        echo "$(echo "$OUT" | awk '/ms per candidate-step/ {print $(NF - 3); exit}') $T $K" >> speed_v14.txt
        [ "$K" = "$REFB" ] && { echo "--- --tail $T ($(name "$T")), batch $K"; echo "$OUT" | grep -v "^GIANT\|^  step\|^note"; LASTOUT=$OUT; }
    done; done
    echo "$LASTOUT" | awk -v k="$REFB" '/one last pass/ {a = $(NF - 3)} /one Garner/ {b = $(NF - 3)} /one carry/ {c = $(NF - 3)} /one end of a product in one kernel/ {d = $(NF - 3)} /one the same with 1024 threads/ {e = $(NF - 3)}
        END {if (a != "") printf "--- the end of a product alone at batch %s, us a candidate (bursts): three kernels %.2f (last pass %.2f, Garner %.2f, carry %.2f); one kernel of 512 threads %s; one kernel of 1024 threads %s\n", k, a + b + c, a, b, c, d == "" ? "not run" : d, e == "" ? "not run" : e}'
    echo "--- profile table: ms per candidate-step in a burst, by batch"
    printf "%-30s" "batch"; for K in $KS; do printf "%9s" "$K"; done; echo
    for T in 0 $TAILS; do printf "%-30s" "$(name "$T")"; for K in $KS; do printf "%9s" "$(awk -v t="$T" -v k="$K" '$2 == t && $3 == k {print $1}' speed_v14.txt)"; done; echo; done
    step "steady runs in production mode, $SSTEPS steps each: the speed a batch gets"
    SU="--sustain $((SSTEPS / 3))"
    if [ -x "$V13" ]; then steady "$V13" "$REFB" "v1.3 as it runs now" "$SU"; REF13=$ST; REFE=$SE; else echo "v1.3 is not at $V13: the reference is v1.4 with --tail 0"; fi
    steady ./giant_prp "$REFB" "v1.4, three kernels (--tail 0)" "--tail 0 $SU"; S0=$ST; E0=$SE; [ -n "$REFE" ] || { REF13=$S0; REFE=$E0; }
    for T in $TAILS; do
        KB=$(awk -v t="$T" '$2 == t && $1 + 0 > 0' speed_v14.txt | sort -g | head -n 1 | awk '{print $3}')
        for K in $REFB ${KB:-$REFB}; do
            [ "$K" = "$REFB" ] || [ "$K" -le "$CAP" ] || continue
            [ "$K" = "$REFB" ] && [ "${DONEREF:-}" = "$T" ] && continue                      # the best batch of the profile is the reference batch: one run
            steady ./giant_prp "$K" "v1.4, $(name "$T") (--tail $T)" "--tail $T $SU"; [ "$K" = "$REFB" ] && DONEREF=$T
            if [ -n "$SE" ] && { [ -z "$SEB" ] || awk -v a="$SE" -v b="$SEB" 'BEGIN {exit !(a < b)}'; }; then SBEST=$ST; SEB=$SE; SKB=$K; TB=$T; fi
        done
    done
    echo "v1.4: best with --tail ${TB:-none} at batch ${SKB:-none}, ${SBEST:-no figure} ms per candidate-step steady, ${SEB:-no figure} s for a complete test (v1.3 in this run: ${REF13:-not measured} and ${REFE:-not measured} s; v1.4 with three kernels: ${S0:-not measured} and ${E0:-not measured} s)"
    step "information: how much a multiprocessor gets done with fewer blocks on it (the three transform kernels of v1.3 at batch $REFB, bursts; a block is made to take shared memory it does not use, so that fewer fit)"
    occ() { ./giant_prp --ntt --tail 0 --cthreads "$1" --smpad "$2" --base "$WREF/M.hex" --offs "$J" --batch "$REFB" --device "$D" --profile "$PROF" --check 0 2>&1 |
        awk -v lab="$3" '/ms per candidate-step/ {tot = $(NF - 3)} /one first pass, modulo 2\^h \+ 1/ {f = $(NF - 3)} /one middle, square/ {m = $(NF - 3)} /one last pass/ {l = $(NF - 3)}
             END {if (tot == "") print lab " no figure"; else printf "%-64s first pass %5.2f, middle %5.2f, last pass %5.2f us a candidate; a whole step %.4f ms\n", lab, f, m, l, tot}'; }
    occ 512 0 "blocks of 512 threads, 2 on a multiprocessor (32 groups busy):"
    occ 512 20000 "blocks of 512 threads, 1 on a multiprocessor (16 groups):"
    occ 256 0 "blocks of 256 threads, 3 on a multiprocessor (24 groups):"
    occ 256 2000 "blocks of 256 threads, 2 on a multiprocessor (16 groups):"
    occ 256 20000 "blocks of 256 threads, 1 on a multiprocessor (8 groups):"
    step "what the compiled one-kernel ends are made of (instruction kinds; the whole listing is in sass_v14.txt)"
    if command -v cuobjdump > /dev/null 2>&1 && cuobjdump -sass giant_prp > sass_v14.txt 2> /dev/null && [ -s sass_v14.txt ]; then
        awk '/Function : / {f = $0; sub(/.*Function : /, "", f); next}
             match($0, /\/\*[0-9a-f]+\*\/[ \t]+(@!?P[0-9T]+[ \t]+)?[A-Z][A-Z0-9_.]*/) {m = substr($0, RSTART, RLENGTH); sub(/.*[ \t]/, "", m); if (f ~ /n_tail/) c[f " " m]++}
             END {for (k in c) print c[k], k}' sass_v14.txt | sort -k2,2 -k1,1nr | awk '{n[$2]++; t[$2] += $1; if (n[$2] <= 16) {line[$2] = line[$2] " " $3 " " $1 ","}} END {for (f in line) print substr(f, 1, 40) " (" t[f] " instructions):" line[f]}'
    else echo "cuobjdump is not here or gave nothing: left out"; fi
    REFS=$(grep "^PASS candidate" "$OLDLOG" 2>/dev/null | head -8 | awk '{print $5}' | paste -sd, -)
    OFF2=$(tr -s ' \n' '\n\n' < "$WREF/surv.txt" | awk '$1 > 0 && np < 2 {p[np++] = $1} $1 < 0 {q[nq++] = $1} END {if (np == 2 && nq >= 2) printf "%s,%s,%s,%s", p[1], p[0], q[nq - 1], q[nq - 2]}')
    for T in $TAILS; do
        step "gate E with --tail $T (full size, first $ESTOP steps, 8 candidates of window 1)"
        if [ "$(echo "$REFS" | tr ',' '\n' | grep -c .)" = 8 ]; then echo "references: the GMP residues of $OLDLOG"; python3 gate_stop.py --bin ./giant_prp_ntt --device "$D" --dir "$WREF" --count 8 --stop "$ESTOP" --refs "$REFS" --extra "--cthreads $CT --tail $T" | tail -n 10; EA=${PIPESTATUS[0]}
        else echo "references: GMP now (about 6 minutes)"; python3 gate_stop.py --bin ./giant_prp_ntt --device "$D" --dir "$WREF" --count 8 --stop "$ESTOP" --procs 8 --extra "--cthreads $CT --tail $T" | tail -n 10; EA=${PIPESTATUS[0]}; fi
        EB=9
        if [ "$EA" = 0 ]; then
            step "gate E2 with --tail $T: offsets of both signs in falling order (${OFF2:-none found}), first $E2STOP steps, against GMP now"
            if [ -n "$OFF2" ]; then python3 gate_stop.py --bin ./giant_prp_ntt --device "$D" --dir "$WREF" --offs "$OFF2" --stop "$E2STOP" --procs 4 --extra "--cthreads $CT --tail $T" | tail -n 6; EB=${PIPESTATUS[0]}; else echo "window 1 has no two survivors on each side"; fi
        fi
        [ "$T" = 1 ] && { EA1=$EA; EB1=$EB; }; [ "$T" = 2 ] && { EA2=$EA; EB2=$EB; }
    done
    [ "$TB" = 1 ] && EC="$EA1$EB1"; [ "$TB" = 2 ] && EC="$EA2$EB2"
    # faster = a complete test (steps at the steady speed plus its share of set-up and end) takes at least 2% less than with v1.3
    { [ -n "$REFE" ] && [ -n "$SEB" ] && awk -v a="$SEB" -v b="$REFE" 'BEGIN {exit !(a < 0.98 * b)}'; } && FASTER=1
    if [ "$EC" = 00 ] && [ "$FASTER" = 1 ]; then
        step "gate F with --tail $TB: 8 complete tests against the ledger of window 1 (a progress line every 100,000 steps of 2,090,048)"
        python3 gate_same.py --dir "$WREF" --bin ./giant_prp --device "$D" --count 8 --extra "--check 100000 --ntt --cthreads $CT --tail $TB"; F1=$?
    elif [ "$EC" = 00 ]; then echo; echo "gate F is left out: the best way is not 2% faster than v1.3 here, so nothing would be moved to it"; fi
else echo "a self-test failed: no speed run, no gates"; fi
step "the sieves on the processor cores (information only)"
for f in w3_deep w2_e13 w3_e13; do [ -s "$SV/${f}_sieve.txt" ] && echo "$f: $(tail -n 1 "$SV/${f}_sieve.txt" | cut -c1-200)"; done
pgrep -af "^\./sieve_giant" | cut -c1-170 | head -n 3
echo "cpu: $(nproc) cores, $(uptime | sed 's/.*load/load/')"
step "done"
echo "codes: carry self-test $S1, product self-test $S2, one-kernel self-tests $T1 and $T2, gate E $EA1 and $EA2, gate E2 $EB1 and $EB2 (512 and 1024 threads), gate F $F1 (0 = passed, 9 = not run)"
if [ "$F1" = 0 ] && [ "$FASTER" = 1 ]; then
    CB=${SKB:-$REFB}; [ "$CB" -gt "$CAP" ] && CB=$CAP
    echo "KERN=ntt BATCH=$CB MS=$SBEST CT=$CT TAIL=$TB" > choice.txt
    echo "card $D goes back to window 2 on v1.4 with --tail $TB, batch $CB"
    W="$WRUN" CARDS="$D" NOW=1 bash swap_w1.sh "$CB" ntt | grep -v "^phase\|^next\|^---"
    echo "QUICK V14: PASS  the end of a product in $(name "$TB") (--tail $TB), batch $CB, $SBEST ms per candidate-step in a steady run, $SEB s for a complete test (v1.3 in this run: ${REF13:-not measured} and ${REFE:-not measured} s)"
elif [ "$EC" = 00 ] && [ "$FASTER" = 0 ]; then
    rm -f choice.txt
    echo "v1.4 is right (self-tests and gates E and E2 passed) but a complete test is not 2% shorter than with v1.3 on this card: ${SEB:-no figure} s against ${REFE:-no figure} s. Nothing changes."
    giveback
    echo "QUICK V14: RIGHT BUT NOT FASTER  (${SEB:-no figure} s for a complete test with --tail ${TB:-none}, v1.3 in this run: ${REFE:-no figure} s)"
else
    rm -f choice.txt
    giveback
    echo "QUICK V14: FAIL"
fi
