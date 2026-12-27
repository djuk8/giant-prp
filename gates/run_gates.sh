#!/bin/bash
# all twin gates of v1.4; one line per gate in gates.log
cd "$(dirname "$0")"; : > gates.log
g() { local name=$1; shift; local t0=$(date +%s); "$@" > "g_$name.log" 2>&1; local rc=$?; echo "$name: exit $rc, $(( $(date +%s) - t0 )) s, $(grep -h "^GATE\|^SELFTEST\|^LINT" "g_$name.log" | tail -n 1)" >> gates.log; }
md5sum giant_prp.cu >> gates.log
g lint python3 lint_barriers.py ntt_kernels.inc
for sz in n3000 n_100k n_400k n_full; do
    for b in giant_prp_cpu_ntt giant_prp_cpu_ntt256; do g "self_${sz}_$b" ./$b --dec $sz.txt --batch 3 --selftest-ntt; g "tail1_${sz}_$b" ./$b --tail 1 --dec $sz.txt --batch 3 --selftest-tail; done
    g "carry_$sz" ./giant_prp_cpu_ntt --dec $sz.txt --batch 3 --selftest-carry; g "tail2_$sz" ./giant_prp_cpu_ntt --tail 2 --dec $sz.txt --batch 5 --selftest-tail
    for o in 1 2; do for t in 1 2; do g "order${o}_tail${t}_$sz" ./giant_prp_cpu_o$o --ntt --tail $t --dec $sz.txt --batch 3 --selftest-tail; done; g "order${o}_self_$sz" ./giant_prp_cpu_o$o --ntt --dec $sz.txt --batch 3 --selftest-ntt; done
done
g E_t1_full_window python3 gate_stop.py --bin ./giant_prp_cpu_ntt --dir wfull --count 4 --stop 300
g E_t2_full_window python3 gate_stop.py --bin ./giant_prp_cpu_ntt2 --dir wfull --count 4 --stop 300
g E_t0_full_window python3 gate_stop.py --bin ./giant_prp_cpu_ntt3 --dir wfull --count 3 --stop 200
g E_t2_full python3 gate_stop.py --bin ./giant_prp_cpu_ntt2 --bits 2090050 --count 2 --stop 300
g E_t2_full_falling python3 gate_stop.py --bin ./giant_prp_cpu_ntt2 --dir wfull --offs 2147000001,13,1,-15,-3000001 --stop 200
g E_t1_full_falling python3 gate_stop.py --bin ./giant_prp_cpu_ntt --dir wfull --offs 2147000001,13,1,-15,-3000001 --stop 200
g E_t1_256_full_window python3 gate_stop.py --bin ./giant_prp_cpu_ntt256 --dir wfull --count 3 --stop 200
g A_ntt python3 gate_giant.py --bin ./giant_prp_cpu_ntt --sizes 1000,5200,10000
g A2_ntt python3 gate_batch.py --bin ./giant_prp_cpu_ntt
g C_ntt python3 gate_gec.py --bin ./giant_prp_cpu_ntt
g D_ntt python3 gate_window.py --bin ./giant_prp_cpu_ntt --sieve ./sieve_giant
g E_ntt_99k python3 gate_stop.py --bin ./giant_prp_cpu_ntt --bits 99000 --count 3 --stop 2000
g E_ntt_330k python3 gate_stop.py --bin ./giant_prp_cpu_ntt --bits 330000 --count 2 --stop 500
g E_ntt_small_falling python3 gate_stop.py --bin ./giant_prp_cpu_ntt --dir wsmall --offs 77,13,1,-15,-3001,-2000000001 --stop 100000
g A_ntt256 python3 gate_giant.py --bin ./giant_prp_cpu_ntt256 --sizes 1000,10000
g A_ntt3 python3 gate_giant.py --bin ./giant_prp_cpu_ntt3 --sizes 1000,10000
g A_fused python3 gate_giant.py --bin ./giant_prp_cpu_fused --big --sizes 5200
g A_cufft python3 gate_giant.py --bin ./giant_prp_cpu --sizes 1000,10000
g C_cufft python3 gate_gec.py --bin ./giant_prp_cpu
echo "ALL GATES DONE" >> gates.log
