( cd ~/giant_v06 || exit; T=${T:-16045850}; K=n$((T / 1000000)); C=cover_w_$T.txt; G=cover_w_$T.log; TH=${TH:-96}
S="./sieve_giant --P ${P:-1450000} --nd ${ND:-8} --classes $C"
[ -s $C ] && grep -q "primes off the zero class at the end" $G || { echo "the cover search for the target $T has not ended, or its cover is not here: nothing started"; exit; }
if pgrep -f "sieve_giant .*--classes $C " > /dev/null; then echo "the sieves of this cover run already:"; pgrep -af "^\./sieve_giant .*--classes $C " | sed 's/.*--t \([0-9]*\) --B \([^ ]*\) --out \(.*\)/  \3 (window t = \1, to \2)/'; exit; fi
[ -s ${K}_t0.surv ] && [ -s ${K}_t1.surv ] && { echo "both lists of this cover are here already: ${K}_t0 and ${K}_t1"; exit; }
# the second sieve still works on the 1e13 list of window 2, which nothing needs any more: stop it (48 cores back)
pkill -f "resieve_w2.sh"; pkill -f "resieve.py run" && echo "the second sieve on window 2's list to 1e13 is stopped (window 2 is over; its list in use was checked to 1e12)"
# recount: the sieve reads the cover file and must find the number of survivors that the cover search printed
WANT=$(grep "^sweep\|^start" $G | tail -n 1 | sed 's/.*live in +-T: *\([0-9]*\).*/\1/')
nice -n 19 $S --X $T --threads ${TC:-32} --B ${BC:-1e7} --out ${K}_chk > ${K}_chk_sieve.txt 2>&1
GOT=$(grep -o "survivors after P: [0-9]*" ${K}_chk_sieve.txt | grep -o "[0-9]*$")
echo "recount of $C: the sieve finds $GOT numbers without a factor up to P within +-$T, the cover search printed $WANT"
[ -n "$GOT" ] && [ "$GOT" = "$WANT" ] || { echo "RECOUNT DIFFERENT: nothing started. Paste this output."; tail -n 3 ${K}_chk_sieve.txt | cut -c1-200; exit; }
setsid nohup nice -n 19 bash -c "for t in 0 1; do [ -s ${K}_t\$t.surv ] || $S --X ${X:-32000000} --threads $TH --t \$t --B ${B:-1e12} --out ${K}_t\$t > ${K}_t\${t}_sieve.txt 2>&1; done" > /dev/null 2>&1 < /dev/null &
sleep 5; echo "RECOUNT EQUAL. Started: two windows of the new cover, one after the other, to ${B:-1e12} on $TH threads: ${K}_t0, then ${K}_t1"
pgrep -af "^\./sieve_giant .*--classes $C " | cut -c1-150; echo "a list is finished when this prints two lines: cat ~/giant_v06/${K}_t0_sieve.txt" )
