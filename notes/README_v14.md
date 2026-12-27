# giant_prp v1.4: the end of a product in one kernel

2026-12-25. Kit for box 7 (8 x RTX 5090). Same numbers, same residues, same checks as v1.3. One thing is new: the last
part of every product (last pass of the transform, Garner, carry) no longer goes through the card's memory twice.

## Why

Every card of this box runs at its power limit: 550.0 W drawn of 550 W allowed, clocks at 2212 to 2430 MHz of 3105
(measured 2026-12-24, 20:38). So the speed is the limit divided by the energy of a step. The power probe of v1.3 gave the
price list under that limit, in picoseconds of card time:

| operation | ps |
|---|---|
| addition, xor | 0.033 |
| low half of a product | 0.036 |
| high half, or the full 64-bit product | 0.10 |
| Montgomery product of this kernel (mmul) | 0.186 |
| butterfly inside a transform, in registers | 0.29 |
| butterfly in the strip (with its trips to shared memory) | 0.365 |
| a byte through the cache (arrays of 50 MB) | 0.25 |
| a byte through the card's memory (arrays of 400 MB) | 0.67 |

A word of 32 bits that is read and written costs 2.0 ps, as much as 5.5 butterflies. A step of v1.3 moves 24.6 MB a
candidate between its kernels, which by this list is half of its time. The largest single part is the end of a product:

| kernel of v1.3 | reads | writes |
|---|---|---|
| n_inv (last pass) | 786,432 bytes | 786,432 bytes |
| n_crt (Garner) | 786,432 | 786,432 |
| n_prop (carry) | 786,432 | 262,144 |
| together | | 4,194,304 bytes a candidate, three times a step |

## What v1.4 does

One kernel takes the residues of all three primes for 32 columns (256 rows each) into shared memory, does the last pass of
the three transforms there, turns the residues into coefficients in place, carries, and writes only the final 32-bit
words. A block is 3 x 8192 words of data and 384 words of twiddles: 99,840 bytes. The card gives a block up to 101,376
bytes when it is asked (default 49,152), and a multiprocessor has 102,400, so one such block runs on a multiprocessor at
a time.

The carry of a word needs the four coefficients before it. So the first four lanes of a block hold the four columns before
the 28 it writes. For the block that starts at column 0 these are the last four columns, read one row up (row 0 reads the
last row): that is the order of the words on the ring, and the sign of the ring's seam is applied there as before. A
block needs nothing from its neighbours. A candidate is 10 blocks (ceil(256 / 28)); the tenth is moved back so that it
ends at column 255, and it writes only the four columns it owns.

Traffic of the end of a product: 983,040 bytes read and 262,144 written (the kernel of 1024 threads reads 909,312: its
tenth block works on 8 of its 32 lanes). That is 1.2 MB where v1.3 moves 4.2 MB.

Two kernels do this, and the card decides between them:

- `--tail 1`: `n_tail`, blocks of 512 threads, any size of number, one prime after the other. One block on a
  multiprocessor means 16 groups of 32 threads are busy there, where the kernels of v1.3 keep 32 busy (two blocks).
- `--tail 2`: `n_tail2`, blocks of 1024 threads in two teams of 512, written for 256 x 256 words (the size of the
  window). A transform back of 256 points is two phases of 16 points in registers, so three primes are six pieces of
  work, done in three steps: phase I of primes 0 and 1; phase II of prime 0 and phase I of prime 2; phase II of primes 1
  and 2. So 32 groups stay busy. Phase I takes its sixteen words straight from the card's memory into registers.
- `--tail 0`: the three kernels of v1.3, unchanged. Same words. It is the reference in every measurement.

The arithmetic of both new kernels is that of n_inv, n_crt and n_prop, operation for operation.

## What is not known before the card says it

How much a multiprocessor gets done with one block of 512 threads on it instead of two. The one profile point there is
(v1.2, 256 threads a block against 512: 0.0150 against 0.0128 ms) says that fewer busy groups cost time. That is why
`n_tail2` exists, and why quick_v14.sh measures both and also the three old kernels with fewer blocks on a
multiprocessor (`--smpad`, see below).

My estimate: the traffic saved is 3 MB a product, 9 MB of 24.6 MB a step. By the price list that is about 15% of a step
for `--tail 2`, less the 25% more work in the last pass (10 blocks of 32 columns for 256 columns). For `--tail 1` I have
no estimate; it depends on the answer above. Estimates so far: v1.2 wrong (said 0.009 to 0.010, measured 0.0128), v1.3
held (said 5%, measured 6.4% at the same batch). This one is filed here to be checked the same way.

## How it was tested (CPU twin and the real assembler; no card here)

Source `giant_prp.cu`, md5 `472798535764065a3494a0e9b687e8e3`.

- `--selftest-tail` (new): the one kernel against the three kernels on the same residues, every word and every flag.
  Residues of real products on both rings (x x and x v, one candidate all words -2^31), with scale 1, scale 2 and a scale
  per candidate; residues that are plain random numbers (coefficients near P / 2); and a product built so that carries
  cannot be placed, at the end of a block, the end of a row and the seam of the ring: both ways must raise the same
  flags for the same candidate. PASS at 1024, 4096, 16,384 and 65,536 words for `--tail 1` (512 and 256 threads), and
  at 65,536 words for `--tail 2`.
- Thread order: the twin runs the threads of a block one after the other. It was also built to run them from the last to
  the first and in a scrambled order; a thread that reads, between two barriers, what another thread writes there gives
  different words in different orders. All self-tests give the same words in all three orders.
- Barriers: the twin cannot see a missing barrier, so `lint_barriers.py` reads the kernel text and checks that every
  block of thread work is followed by one (19 blocks; the last block of a kernel only writes to the card's memory).
- Gates against GMP at full size (2,090,050 bits, runs stopped after 200 to 300 steps): `--tail 1` 4/4 (a window, one
  table of N) and 5/5 (offsets of both signs in falling order); `--tail 2` 4/4, 5/5 and 2/2 (unrelated numbers, a table
  each); `--tail 0` 3/3; `--tail 1` with 256 threads 3/3.
- Gates at smaller sizes with `--tail 1` (complete tests against GMP unless said): A 19/19, A2 10/10 (54 residues),
  C 13/13 (the Gerbicz check with injected errors), D 2/2 (windows), E (stopped runs) 3/3 at 99,000 bits and 2/2 at
  330,000 bits, 6/6 complete tests with falling offsets of both signs; A with 256 threads 16/16; A with `--tail 0`
  16/16. The older kernels, to see that nothing else moved: fused A 9/9, cuFFT A 16/16 and C 13/13.
- Deliberate faults, one at a time: 84 (the 51 of v1.3 and 33 in the new kernels and their host side), 82 caught. Of the
  33 new ones, 18 are caught by `--selftest-tail` at 1024 words, 12 by the same test of the 1024-thread kernel at
  65,536 words, 3 (host side) by complete runs. Not caught, the same two as in v1.3: Garner's sign threshold at P / 4,
  and the sum of table and number not reduced; neither can change a result (README_v13.md).
- Uninitialised memory: the twin fills the shared memory of every block with junk that differs from block to block
  before the block starts, as a card hands it over. A word read without having been written would give wrong words.
- Address and undefined-behaviour checks (the twin built with -fsanitize=address,undefined): the self-tests at full size
  for both new kernels, the product and carry self-tests and complete small tests run without a report.
- Real compile for the 5090 (clang CUDA front end, then ptxas for sm_120): no kernel of the integer path has a stack
  frame; registers a thread: n_fwd 56, n_mid 64, n_inv 56, n_crt 18, n_prop 30, n_tail 64, n_tail2 48. A block of 1024
  threads needs 64 or fewer (a multiprocessor has 65,536). nvcc on the box may give other numbers: quick_v14.sh prints
  them, and builds once more with the registers held at 64 if n_tail2 comes out above.
- A trial launch at set-up: a block that the card cannot hold is refused there, with a line that names the option to use
  instead (exit 8), and not inside a graph.

## Corrections of this build, by name (Claude)

- Three of my first 33 faults changed nothing and so could not be caught: the sign of a word whose upper half is shifted
  out anyway, a twiddle that is 1 whether it is read from the table or not, and the rows of the carry handed to other
  threads (every row still done once). They were replaced by faults that do change words.
- One real fault was not caught at first: the first product carried with the seam sign of the other ring. The fault
  runner's complete runs were on small numbers whose products do not wrap around the ring, so the seam never mattered.
  A batch at the size limit was added (three numbers of 32,750 bits in 1024 words; its residues after 600 steps equal
  GMP's). It catches this fault. The gates at 99,000 bits and above had this covered; the fault runner had not.
- A rehearsal of quick_v14.sh stopped one of my own gates that ran at the same time (the script frees the card by
  stopping gate programs). That gate was run again: 4/4.

## How to run it on box 7

`quick_v14.sh` on card 0 (about 25 minutes; cards 1 to 7 are not touched):

1. build; what each kernel takes of a multiprocessor
2. card 0 is freed
3. self-tests at full size on the card, the new one for `--tail 1` and `--tail 2`
4. profile (bursts) for `--tail 0`, 1, 2 at batch 32, 48, 64, 80
5. steady runs of 120,000 steps in production mode: v1.3 as it runs now, v1.4 with `--tail 0`, then each new way at batch
   48 and at its best batch of the profile; the figure that decides is the seconds for a complete test
6. information: the three transform kernels of v1.3 with 2 and 1 blocks of 512 threads, and 3, 2 and 1 blocks of 256
   threads, on a multiprocessor
7. gates E and E2 for each new way; gate F (8 complete tests against the ledger of window 1) for the chosen one, if it
   is faster

Endings:

- `QUICK V14: PASS`: every gate passed and a complete test is at least 2% shorter than with v1.3 in this same run. Card 0
  is back in window 2 on v1.4. `choice.txt` holds the way and the batch for `swap_w1.sh`.
- `QUICK V14: RIGHT BUT NOT FASTER`: self-tests and gates E and E2 passed, no gain of 2% (gate F is then left out). Card 0
  is back on what it had. Nothing changes.
- `QUICK V14: FAIL`: a self-test or a gate failed. Card 0 is back on what it had.

All three endings were rehearsed from this kit on a test box with stand-ins for the card's tools, also with the
1024-thread kernel refused by the card and with a build in which it comes out with too many registers.

Moving cards 1 to 7 is a separate step and your decision.

## Options (new in v1.4)

- `--tail 0|1|2`: how a product ends (above). Default 1. `--tail 2` at a size other than 65,536 words runs `--tail 1`
  and says so.
- `--selftest-tail`: the self-test above, for the way that `--tail` names.
- `--smpad BYTES`: the three transform kernels are launched with BYTES of shared memory they do not use, so that fewer
  blocks fit a multiprocessor. For measuring only.
- The result line names the way: `kern=ntt` (three kernels), `kern=ntt_t1`, `kern=ntt_t2`.

## Files

giant_prp.cu, giant_prp_ntt, giant_prp_fused, window.py, swap_w1.sh, gate_stop.py, gate_same.py, quick_v14.sh,
README_v14.md. The generator of the kernel text (gen_kernels.py; no butterfly is typed by hand), the barrier check and
the fault runner are in the project (claude/giant/v14).

## Open after this

- The carry inside the one kernel reads 15 words of shared memory for a word it writes; splitting each coefficient once
  (in the Garner phase) makes that 12.
- The middle of the third product reads the spectrum of m that a kernel before it wrote (1.57 MB a candidate); two arrays
  in one block would save that. It has the same question of how many blocks fit a multiprocessor.
- Joining the end of a product to the first pass of the next saves only 0.5 MB a product (the words between them are
  32 bits a coefficient, not 96): not worth a kernel.
