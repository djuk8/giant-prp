( W=~/giant_w2; cd $W || exit
python3 ~/giant_v11/window.py status --dir $W | head -n 2
[ -s RESULT.txt ] && { echo "=== THE WINDOW IS DONE ==="; cat RESULT.txt; }
ls prp_*.txt > /dev/null 2>&1 && echo "=== PROBABLE PRIME FOUND at offset(s): $(ls prp_*.txt | sed 's/prp_//; s/\.txt//' | tr '\n' ' ') ==="
ls FAILED_*.txt > /dev/null 2>&1 && echo "=== A CARD STOPPED WITH AN ERROR: $(ls FAILED_*.txt | tr '\n' ' ') ==="
awk -F, -v now=$(date +%s) 'NR > 1 {n++; if ($6 > now - 3600) h++; if ($2 == "PRP") p++} END {printf "tests in the ledger: %d, of them in the last hour: %d (that pace is %d a day), probable primes: %d\n", n, h, 24 * h, p}' ledger.csv
echo "record needs: right end minus left end above $(cat target.txt 2>/dev/null || echo "(no target file)"); alarms of the check in all logs so far: $(cat log_*.txt 2>/dev/null | grep -c "GEC ALARM\|END CHECK")"
for D in 0 1 2 3 4 5 6 7; do
  K=$(pgrep -af "window.py work --dir $W .*--device $D " | grep -o "giant_v[0-9]*" | head -n 1)
  echo "card $D ${K:-NO WORKER}:$(tail -n 1 log_$D.txt 2>/dev/null)"
done )
