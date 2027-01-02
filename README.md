# giant-prp
Between 27 December 2026 and 1 January 2027 this code found three prime gaps between probable primes of 629,168
digits. Each was the longest prime gap known by length on the day it was found.

| Gap | Found | From | To | Merit |
| --- | --- | --- | --- | --- |
| 20,507,508 | 1 January 2027 | M - 10,632,066 | M + 9,875,442 | 14.16 |
| 19,951,584 | 30 December 2026 | M - 9,581,646 | M + 10,369,938 | 13.77 |
| 17,689,278 | 27 December 2026 | M - 9,305,206 | M + 8,384,072 | 12.21 |

Each gap has its own centre M. The longest gap listed before this search was 16,045,848 (A. Höglund, 2024). Paper and
data for all three gaps: https://doi.org/10.5281/zenodo.25719157


giant-prp is a set of programs for hunting very long gaps between primes at numbers of about two million bits
(629,000 digits) on graphics cards. Its core is a probable-prime test for numbers of any form that runs many numbers
at once on one card. Around it sits everything a search of this kind needs: a search for the best centre, two sieves,
a driver that runs a window on several cards, a queue that goes from window to window, and the checks that make a
result believable.

It was written in a few days for one search on one machine with eight RTX 5090 cards. It is published as it ran,
with its tests, its working notes and its mistakes.

## The idea in short

A prime gap search at this size has four steps, and each of them has its own folder here.

1. **Build a centre.** Take every prime p up to a bound P (we used 1,450,000, that is 110,630 primes) and give it one
   residue class. The centre M is the number that all these classes define together, by the Chinese remainder theorem.
   Around such an M every prime p removes one number in p, so most numbers near M are known to be composite before any
   work is done. The usual choice puts every prime on class 0, which makes M a multiple of a primorial. Here a search
   (`search/greedy.c`, `search/greedy_w.c`) moves the primes one at a time to the class that helps a long gap most.
2. **Sieve.** `search/sieve_giant.c` builds M and removes, in a stretch of 32,000,000 on each side, every number with a
   prime factor up to 10^12 or 10^13. About one number in a hundred is left. These are the candidates.
3. **Test.** The cards test the candidates nearest to the centre first, on both sides. A candidate that fails the test
   is composite. The first one that passes on each side is an end of the gap. `search/window.py` drives one window,
   `search/queue.sh` keeps the cards busy from one window to the next.
4. **Check.** A second sieve written from scratch, tests repeated with GMP, strong tests on the two ends, and an audit
   that accounts for every single number between the ends (`verify/`).

## The test program

`engine/giant_prp.cu` runs the Fermat test to base 2: it computes 2^(N-1) mod N and reports whether the result is 1,
together with the low 64 bits of the result (the residue), which lets two programs be compared on a composite number.

- **Any number.** N needs no special form. The reduction is Montgomery's in McLaughlin's form, with products modulo
  2^h - 1 and 2^h + 1.
- **Exact arithmetic.** Products are number-theoretic transforms of 65,536 points modulo three primes below 2^30, put
  together by the Chinese remainder theorem. There is no rounding and so no rounding error.
- **Many at once.** A batch of 48 numbers runs side by side on a card. In a gap window every candidate is M + j with a
  small j, so the candidates share the tables of the modulus and each adds only a small correction.
- **It checks itself.** A Gerbicz-Li check runs inside every test. A wrong squaring raises an alarm and the test goes
  back to its last checkpoint.
- **One source, two builds.** nvcc builds it for the card. g++ builds a CPU twin that runs the very same kernels as
  loops, slowly, on any machine. Every version had to agree with GMP on the twin before it was allowed on a card.

On an RTX 5090 held at 550 W, a number of 2,090,050 bits takes 23.4 seconds in a batch of 48, about 150 tests an hour
on a card. GMP needs about 9.3 hours for the same test on one CPU core.

## What is in each folder

| Folder | Content |
| --- | --- |
| `engine/` | `giant_prp.cu` (version 1.4), `gen_kernels.py` which writes the transform kernels, the two pieces they are built from, `make_v14.py`, and `lint_barriers.py`, a check that no kernel forgets a barrier between its threads. |
| `gates/` | The gates: residues against GMP at several sizes (`gate_giant.py`), batches (`gate_batch.py`), the error check with planted faults (`gate_gec.py`), stopped and repeated runs, whole small windows (`gate_window.py`), the script that ran on the card before a new version took over (`quick_v14.sh`), and the fault runner in `gates/faults/`: 84 faults planted in the kernels, 82 caught, the other two cannot change a result. |
| `search/` | The cover search in two versions (`greedy.c` with a simple weight, `greedy_w.c` with weights worked out from the goal itself), the first sieve (`sieve_giant.c`), the driver (`window.py`), the queue (`queue.sh`) with the odds of a running window (`chance_now.py`) and the take-over of a deeper list (`take_over.py`), status scripts, the price of a record in tests (`price_window.py`) and `triage/`, the calculation of when a window should be given up. |
| `verify/` | `resieve.py`, a second sieve in plain Python that shares no code with the first and writes a prime factor for every number it removes. `referee.py`, GMP's strong test on the ends to the bases 2, 3, 5, 7 and 11. `ref_sample.py` and `ref_check.py`, whole tests repeated with GMP. `audit_gap.py`, the audit of a finished window. `giant_safe.sh`, the backup. `tests/` holds the tests of these tools. |
| `blocks/` | The blocks of shell text exactly as they were pasted into the machine. Each one writes its files, checks their checksums and only then starts anything. |
| `notes/` | The working notes of the test program from version 0.5 to 1.4: every measurement, every wrong estimate and every correction, under the name of the one who made it. |
| `record/` | The data of results found with this code. |

## Build

    nvcc -O3 -arch=sm_120 -o giant_prp engine/giant_prp.cu -lcufft -lgmp
    g++ -O2 -std=c++17 -DCPU_TEST -x c++ engine/giant_prp.cu -x none -lgmp -o giant_prp_cpu
    gcc -O3 -march=native -pthread -o sieve_giant search/sieve_giant.c -lgmp -lm
    gcc -O3 -o greedy search/greedy.c -lm

It needs CUDA with cuFFT, GMP, and Python 3 with gmpy2. `-arch=sm_120` is for the RTX 50 series; use the value of
your card. The CPU twin needs no card at all.

## Try it without a card

One test, compared with GMP:

    python3 -c 'print(10**900 + 7)' > n.txt
    ./giant_prp_cpu --dec n.txt --ntt --selftest-ntt
    ./giant_prp_cpu --dec n.txt --ntt

The first line of output checks every kind of product against GMP. The second run prints
`verdict=composite res64=496de12680637444`, which is what GMP gives for this number.

A whole small search, from the cover to a finished gap, in a few minutes on a CPU:

    ./greedy 2003 8 20000 2 2 cover.txt
    ./sieve_giant --P 2003 --classes cover.txt --X 60000 --B 1e6 --threads 2 --out w
    python3 search/window.py init --dir W --surv w.surv --base w.M.hex --target 20000
    python3 search/window.py work --dir W --bin ./giant_prp_cpu --device 0 --batch 8 --extra "--check 1000 --ntt"
    python3 search/window.py status --dir W

This builds a centre of 846 digits from the primes up to 2003, sieves 60,000 numbers on each side, and tests the
survivors from the centre outwards until both ends are found. It ends with a file `W/RESULT.txt` that names the gap.
On a card, `--bin ./giant_prp` takes the place of the twin and one worker is started for every card.

## How a result is checked

A result of this code is two probable primes and the claim that no number between them is prime. For every number
between them one of three things must be on file:

1. a prime factor up to P, which follows from the centre itself,
2. a larger prime factor, written down by the second sieve and confirmed by plain division,
3. a failed Fermat test with its residue. A failed Fermat test proves that a number is composite.

`verify/audit_gap.py` goes through all of them and prints the count. The two ends are tested again with GMP to five
bases. They are probable primes, not proven primes: a proof for a general number of this size is out of reach today.

## Limits

- Numbers up to 2,097,146 bits. All numbers of one batch must have the same size.
- NVIDIA cards only. The fastest path is made for numbers near two million bits; smaller sizes work but are not tuned.
- Base 2 only.
- It is the code of one search, not a library. Paths and names in the scripts are those of the machine it ran on.

## Credits

The reduction follows McLaughlin's form of Montgomery multiplication as used by Gallot and Woltman. The error check
is Gerbicz's, in the form of Li and Gallot. GMP and gmpy2 are the reference behind every gate. Yves Gallot's annie, a
program for probable-prime tests of any number on any card, served as an independent check.

## Licence

Apache-2.0, see `LICENSE`. Copyright 2026 Mario Vojvoda.
