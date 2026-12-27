#!/bin/bash
# giant_safe.sh - every half hour one small archive, ~/giant_safe.tgz, of what cannot be made again without the cards
# (the ledgers) and of what defines the windows and a result: centres, lists in use, probable primes, referee and
# reference results, the covers, the notes of the sieves and of the queue, the choices of the kernels, the reports and
# factors of the second sieve, the scripts in the home folder and the sources of the kernel in ~/giant_v14 (files below
# 2 MB). (26 Dec: the queue's files, the notes of every window and the sources were added.) With one argument, a file name, it writes that archive once and ends.
cd "$HOME" || exit
pack() { ls -d giant_w[0-9]*/ledger.csv giant_w[0-9]*/M.hex giant_w[0-9]*/surv.txt giant_w[0-9]*/target.txt giant_w[0-9]*/RESULT.txt giant_w[0-9]*/FROM.txt giant_w[0-9]*/GIVEN_UP.txt \
        giant_w[0-9]*/prp_*.txt giant_w[0-9]*/ref*_*.txt giant_w[0-9]*/FAILED_*.txt giant_v06/cover_*.txt giant_v06/cover_*.log giant_v06/*.info giant_v06/*_sieve.txt giant_v06/greedy_*.txt giant_v06/*.c \
        giant_v*/choice.txt giant_v*/quick_v*.log resieve_w2*/report*.txt resieve_w2*/factors.txt resieve_w2*/chunks.txt \
        resieve.log referee.log ref_sample.log next_window.log queue.log queue.txt queue_state.txt order_w2.log 2> /dev/null > "$1.list"
    find . giant_v14 -maxdepth 1 -type f \( -name "*.sh" -o -name "*.py" -o -name "*.cu" -o -name "*.inc" -o -name "*.md" \) -size -2048k 2> /dev/null | sed 's|^\./||' >> "$1.list"
    tar czf "$1.tmp" -T "$1.list" 2> /dev/null; rm -f "$1.list"
    [ -s "$1.tmp" ] && mv "$1.tmp" "$1"; }
if [ -n "$1" ]; then pack "$1"; exit; fi
while true; do pack giant_safe.tgz; sleep ${NAP:-1800}; done
