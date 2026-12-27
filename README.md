# giant-prp

Probable-prime tests on graphics cards for numbers of any form up to two million bits, many numbers at once on a card,
together with everything a prime gap search around a built centre needs: the cover search, two sieves, the driver, the
queue and the checks.

[The result this code was written for goes here on the day it is published: the gap, its two ends, the DOI.]

## What is here

| Folder | Content |
| --- | --- |
| `engine/` | `giant_prp.cu`, the test program (version 1.4): Fermat test to base 2 with a Gerbicz-Li check, exact integer transforms modulo three primes below 2^30, 48 numbers side by side. One source for the card (nvcc) and for a CPU twin (g++) that runs the same kernels as loops. `gen_kernels.py` writes the transform kernels. |
| `gates/` | The gates every version had to pass before it touched a card: residues against GMP at several sizes, batches, the error check, whole small windows, and the fault runner in `gates/faults/` (84 planted faults, 82 caught, the other two cannot matter). |
| `search/` | `greedy.c` and `greedy_w.c` (the cover search: one residue class for every prime), `sieve_giant.c` (the first sieve), `window.py` (the driver of one window), `queue.sh` with `chance_now.py` and `take_over.py` (window after window, the odds while it runs, deeper lists taken on the way), `triage/` (when to give a window up). |
| `verify/` | `resieve.py` (a second sieve written from scratch, with a prime factor on file for every number it removes), `referee.py` (GMP strong tests on the ends, five bases), `ref_sample.py` (whole tests repeated with GMP), `audit_gap.py` (the audit of a finished window: every number between the ends accounted for), and their tests. |
| `blocks/` | The paste blocks exactly as they ran on the machine. |
| `notes/` | The working notes of the kernel, with every correction under the name of the one who made it. |
| `record/` | Empty until the result is published. |

## Build

    nvcc -O3 -arch=sm_120 -o giant_prp engine/giant_prp.cu -lcufft -lgmp
    g++ -O2 -std=c++17 -DCPU_TEST -x c++ engine/giant_prp.cu -x none -lgmp -o giant_prp_cpu
    gcc -O3 -march=native -pthread -o sieve_giant search/sieve_giant.c -lgmp -lm

Needs CUDA, GMP, Python 3 with gmpy2. `-arch=sm_120` is for the RTX 50 series.

## First test

    echo "$(python3 -c 'print(10**900 + 7)')" > n.txt
    ./giant_prp_cpu --dec n.txt --ntt --selftest-ntt     # every product against GMP
    ./giant_prp_cpu --dec n.txt --ntt                    # one whole test: verdict and 64-bit residue

The residue is the low 64 bits of 2^(N-1) mod N.

## Limits

- Numbers up to 2,097,146 bits. All numbers of a batch must have the same size.
- NVIDIA cards only. The fastest path needs 256 x 256 words, that is numbers near two million bits.
- Base 2 only. A probable-prime test, not a proof.
- Written for one search on one machine in a few days. It is not a library.

## Credits

The reduction follows McLaughlin's form of Montgomery multiplication as used by Gallot and Woltman. The error check is
Gerbicz's, in the form of Li and Gallot. GMP and gmpy2 are the reference for every gate. Yves Gallot's annie, a program
for probable-prime tests of any number on any card, served as the independent check of the ends.

## How it was made

Joint work of Mario Vojvoda and Claude, an AI model made by Anthropic, in conversation, from 23 December 2026 on. Mario
set the goal and the limits, ran every program and took every decision. Claude wrote the programs and their tests and
kept the notes, and never had access to the machine. Three rules held: no program on a card before it agreed with GMP
on the CPU twin, every number in a note from a log of the machine, every error written down by name.

## Licence

Apache-2.0, see `LICENSE`. Copyright 2026 Mario Vojvoda.
