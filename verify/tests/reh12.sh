#!/bin/bash
# reh12.sh - rehearsal of audit_gap.py on finished test windows made by hand (gen_done.py), with the real second sieve
export LD_LIBRARY_PATH=/usr/local/lib/python3.13/dist-packages/gmpy2.libs HOME=/tmp/h12
C=/home/claude/work/claim; POOL=/tmp/qpool; AU="python3 ${AUDIT:-$C/audit_gap.py}"; RS=$C/resieve.py
t() { echo; echo "=== $*"; }
last() { tail -n 1; }
rm -rf $HOME; mkdir -p $HOME/giant_v06 $HOME/q_new; cp $RS $HOME/q_new/resieve.py
for e in M.hex surv info; do cp $POOL/asym2.$e $HOME/giant_v06/w2_deep.$e; cp $POOL/asym2_e7.$e $HOME/giant_v06/w2_e13.$e; done
python3 $C/gen_done.py $HOME 2 asym2 --bases 2,3,5,7
python3 $RS run --base $HOME/giant_v06/w2_deep.M.hex --surv $HOME/giant_v06/w2_deep.surv --info $HOME/giant_v06/w2_deep.info --out $HOME/resieve_w2 --procs 2 | tail -n 1; cp $HOME/resieve_w2/report.txt $HOME/resieve_w2/report_w2_deep.txt; cp $HOME/resieve_w2/factors.txt $HOME/fac_e6.txt
E=$(sed -n 's/.*from M\([+-][0-9]*\) to M\([+-][0-9]*\).*/\1 \2/p' $HOME/giant_w2/RESULT.txt)
t "1. plain: the list to 1e6, the factor file to 1e6, four bases"; $AU --dir $HOME/giant_w2 --procs 2 --out $HOME/audit_w2.txt; echo "   exit code $?; report file lines: $(wc -l < $HOME/audit_w2.txt)"
python3 $C/brute.py $HOME/giant_w2/M.hex $E 2003 1000000
t "1b. the factor file is deeper (1e7) than the window's list (1e6)"; python3 $RS run --base $HOME/giant_v06/w2_e13.M.hex --surv $HOME/giant_v06/w2_e13.surv --info $HOME/giant_v06/w2_e13.info --out $HOME/resieve_w2 --procs 2 | tail -n 1; cp $HOME/resieve_w2/report.txt $HOME/resieve_w2/report_w2_e13.txt
$AU --dir $HOME/giant_w2 --procs 2 | grep "factor file:\|THE COUNT\|AUDIT"; python3 $C/brute.py $HOME/giant_w2/M.hex $E 2003 10000000
t "2. a window that changed to the deeper list on the way (80 tests on the shallow list first), five bases"; python3 $C/gen_done.py $HOME 3 asym2_e7 --switch asym2 80
$AU --dir $HOME/giant_w3 --procs 2 | grep "ledger:\|the ends\|survivors of\|test lines beyond\|THE COUNT\|window's list\|OPEN\|AUDIT"; python3 $C/brute.py $HOME/giant_w3/M.hex $E 2003 10000000
t "3. the deeper list, but only the factor file to 1e6 (first a bare file without and with --P, then with its pieces file)"; $AU --dir $HOME/giant_w3 --fac $HOME/fac_e6.txt --procs 2 2>&1 | grep "not usable\|AUDIT:\|Error\|error" | cut -c1-260
$AU --dir $HOME/giant_w3 --fac $HOME/fac_e6.txt --P 2003 --procs 2 2>&1 | grep "no factor on file\|THE COUNT\|OPEN: no report\|AUDIT:\|Error" | cut -c1-260
t "3b. the deposit's way: the right factor file alone, with --P"; cp $HOME/resieve_w2/factors.txt $HOME/fac_e7.txt; $AU --dir $HOME/giant_w3 --fac $HOME/fac_e7.txt --P 2003 --procs 2 2>&1 | grep "the factor file\|THE COUNT\|AUDIT:" | cut -c1-200
t "3c. a factor file of another centre, named by hand"; mkdir -p $HOME/other; python3 $RS run --base $POOL/sym2.M.hex --surv $POOL/sym2.surv --info $POOL/sym2.info --out $HOME/other --procs 2 | tail -n 1; $AU --dir $HOME/giant_w3 --fac $HOME/other/factors.txt --procs 2 2>&1 | tail -n 1 | cut -c1-200
mkdir -p $HOME/shallow; cp $HOME/fac_e6.txt $HOME/shallow/factors.txt; cp $HOME/resieve_w2/chunks.txt $HOME/shallow/; $AU --dir $HOME/giant_w3 --fac $HOME/shallow/factors.txt --procs 2 2>&1 | grep "no factor on file\|THE COUNT\|AUDIT" | cut -c1-260
G=$HOME/giant_w3; fresh() { rm -rf $HOME/x; cp -r $G $HOME/x; }; IN=$(awk -F, '$1 + 0 > 3000 && $1 + 0 < 9000 && $2 == "composite" { print $1; exit }' $G/ledger.csv); echo "   (the offset used for the faults: $IN)"
t "4. one survivor between the ends has no test line"; fresh; grep -v "^$IN," $G/ledger.csv > $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | last | cut -c1-200
t "5. a line between the ends says PRP"; fresh; sed -i "s/^$IN,composite,/$IN,PRP,/" $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | grep "OPEN\|AUDIT" | cut -c1-230
t "6. a second line of one offset: the same, then another residue"; fresh; grep "^$IN," $G/ledger.csv >> $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | grep "more than once\|AUDIT"; grep "^$IN," $G/ledger.csv | sed 's/,composite,[0-9a-f]*,/,composite,123abc,/' >> $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | grep "more than once\|AUDIT" | cut -c1-200
t "7. one line of the factor file is wrong"; mkdir -p $HOME/badfac; cp $HOME/resieve_w2/chunks.txt $HOME/badfac/; awk 'NR == 500 { $2 = $2 + 2 } { print }' $HOME/resieve_w2/factors.txt > $HOME/badfac/factors.txt; $AU --dir $G --fac $HOME/badfac/factors.txt --procs 2 | grep "factor file:\|AUDIT" | cut -c1-200
t "8. the file of an end holds another number; a referee file says FAILED; four bases only"; fresh; P1=$(ls $HOME/x/prp_*.txt | head -n 1); echo "12345" > $P1; R1=$(ls $HOME/x/referee_*.txt | tail -n 1); sed -i 's/base 3: strong test passed/base 3: strong test FAILED/' $R1; $AU --dir $HOME/x --procs 2 | grep "end M\|OPEN\|AUDIT" | cut -c1-230
t "9. GMP references in the window: three right, then one changed"; fresh; python3 - <<'EOP'
import os, gmpy2
H = os.environ["HOME"]; M = gmpy2.mpz(open(H + "/x/M.hex").read().strip(), 16); L = [l.split(",") for l in open(H + "/x/ledger.csv").read().split("\n")[1:] if l][10:13]
for x in L:
    j = int(x[0]); r = gmpy2.powmod(2, M + j - 1, M + j); open(f"{H}/x/ref_{j}.txt", "w").write(f"{int(r & ((1 << 64) - 1)):x} {'PRP' if r == 1 else 'composite'} 5s\n")
EOP
$AU --dir $HOME/x --procs 2 | grep "repeated with GMP\|AUDIT"; F=$(ls $HOME/x/ref_*.txt | head -n 1); echo "abc composite 5s" > $F; $AU --dir $HOME/x --procs 2 | grep "repeated with GMP\|AUDIT" | cut -c1-200
t "10. a line cut short at the end of the ledger; a line with an alarm that was repaired; a rounding error of 0.3"; fresh; printf '%s' "99999,compo" >> $HOME/x/ledger.csv; sed -i "s/^$IN,composite,\([0-9a-f]*\),0\/1,/$IN,composite,\1,1\/5,/" $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | grep "ledger:\|alarm\|AUDIT" | cut -c1-230
sed -i "s/^\($IN,composite,[0-9a-f]*,1\/5\),0.0000,/\1,0.3000,/" $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | last | cut -c1-200
t "11. a window that is not done (the right end's line is gone)"; fresh; RE=${E#* }; grep -v "^${RE#+}," $G/ledger.csv | awk -F, -v r=${RE#+} '$1 + 0 <= r + 0 || NR == 1' > $HOME/x/ledger.csv; $AU --dir $HOME/x --procs 2 | tail -n 2 | cut -c1-200; echo "   exit code $?"
t "12. no folder of the second sieve for this centre"; mv $HOME/resieve_w2 $HOME/hidden_w2; $AU --dir $G --procs 2 | tail -n 3 | cut -c1-200; mv $HOME/hidden_w2 $HOME/resieve_w2
t "13. the good window once more, whole report"; $AU --dir $G --procs 2 --out $HOME/audit_w3.txt | cut -c1-260
