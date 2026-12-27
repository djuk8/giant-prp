# Giant-gap project: speed and price recap, 2026-12-24 (box 7, 8 x RTX 5090)

Numbers of 629,168 digits (2,090,050 bits, 2,090,049 steps a test), window 2, cover of 12 sweeps, target gap 16,045,848.
Every figure names its source. Joint work of Mario and Claude.

## 1. Speed per kernel (ms per candidate-step)

| kernel | what changed | profile, batch 64 | production | source |
|---|---|---|---|---|
| v0.5 | zero-padded products on cuFFT, transforms of 2^18 words | 0.176 | 0.174 to 0.179 (batch 64), 0.193 to 0.199 (batch 8) | worker logs 11:21 and 11:47 |
| v0.8 cuFFT | wraparound products, transforms of 2^17 words | 0.0786 | | quick_v07.log 12:37 UTC |
| v0.8 fused | the same with our own two-pass transform | 0.0751 | 0.083 to 0.084 (batch 16), 0.095 (batch 8) | quick_v07.log; worker logs 15:02 |
| v0.9 fused | carry rounded once, propagation in integers (arrays in local memory) | 0.0781 | not used | quick_v09.log 13:28 UTC |
| v0.9.1 cuFFT | propagation written out on registers | 0.0576 | | quick_v091.log 13:40 UTC |
| v0.9.1 fused | the same | 0.0546 | to be read from the worker logs | quick_v091.log 13:40 UTC |
| v1.0 ntt | the integer kernel: 32-bit words, every product exact modulo three primes below 2^30 | 0.0515 | 0.0557 (batch 8, gate F) | quick_v10.log 16:01 UTC |
| v1.1 ntt | the same, column passes laid out for the card's memory, 512 threads a block | 0.0150 | to be read from the worker logs | quick_v11.log 18:16 UTC |

v0.9.1 fused against v0.5: 3.2 times. v1.1 against v0.9.1: 3.6 times; against v0.5: 11.7 times.
Batch 64 is the best size for v0.9.1 (128: 0.0562) and for v1.1 (8: 0.0245, 32: 0.0157, 128: 0.0170, 256: 0.0177).
v1.1 with 256 threads a block in the column passes: 0.0161 at batch 64.
(The morning's plan was a transform modulo 2^61 - 1, estimated at 0.020. It was not built: three 30-bit primes need a
third of the multiplications' cost on this card and no extension field.)

## 2. What bounds a step (measured on card 0, 2026-12-24)

- Arithmetic rates (rate_probe): double-precision FMA 767.6 G/s, single-precision FMA 53,794.7 G/s (ratio 70.1),
  multiplication modulo 2^61 - 1 1,782.3 G/s (2.32 times the double-precision rate).
- Every pass of the fused transform costs its count of double-precision operations at that rate: a rows pass is
  2.10 M operations per candidate, predicted 2.73 us, measured 2.63 to 2.66. cuFFT is at the same ceiling.
- v0.9.1 fused, per candidate-step: transforms and pointwise 47.4 us (87%), the three carries 7.2 us (13%).
  One pass alone: columns with twist 3.71, columns even/odd 3.11, rows 2.63, columns back 3.16, pointwise square 0.51,
  rounding 1.69, carry propagation 1.15 us (v0.9: 8.88; v0.8, one kernel: about 9.4).
- Rounding error: at most 0.0037 (the stop is at 0.25). Gerbicz check: no alarm in any run.

## 2b. What the integer kernel showed (card 0, batch 64, us per candidate for one kernel)

| kernel | v1.0 (16:01 UTC) | v1.1 (18:16 UTC) | work in it |
|---|---|---|---|
| first pass, modulo 2^h + 1 | 6.56 | 0.99 | gather, 8 transform stages, twist |
| first pass, modulo 2^h - 1 | 4.74 | 0.96 | the same |
| middle, square | 1.58 | 1.57 | 16 stages and the product |
| middle, times a constant | 1.63 | 1.60 | |
| middle, x^2 + m N | 2.50 | 2.51 | 24 stages and the products |
| last pass | 7.94 (with Garner) | 0.99 | twist, 8 stages |
| Garner | in the last pass | 0.33 | three residues to a 96-bit coefficient |
| carry | 0.39 | 0.39 | |
| a whole step | 51.5 | 15.0 | |

- v1.0 was right on the card (all 524,288 coefficients of each of the ten kinds of product equal to GMP's; gate E 8/8;
  gate F: 8 complete tests equal to the ledger of the v0.5 kernel, residue for residue) but no faster than v0.9.1.
- Why: the card runs threads in groups of 32. In v1.0's column passes the 32 threads of a group sat on 32 different
  rows. Counting the words each kernel reached that way (655,360; 458,752; 786,432) gives about 10 ps a word in all
  three. A neighbouring word costs 0.25 ps (middle "times a constant" minus "square": 0.05 us for 196,608 words).
  The fused double kernel has the same pattern; slow double precision hid it.
- v1.1 changes only that layout: a block is one prime, 32 neighbouring columns and all rows, the lane of a thread is
  its column. Result: the estimate made from these unit costs was 15 us, the card says 15.0.
- Memory: up to batch 64 the arrays handed from one kernel to the next stay in the card's cache; beyond it they do not
  (Garner: 0.33 us at batch 64, 1.02 at 128; a whole step 15.0, 17.0, 17.7 us at 64, 128, 256).
- In the compiled butterfly loops about 12 of 35 instructions are arithmetic; the rest is index work and trips to
  shared memory. That is the next target (sixteen points at a time in registers).

## 3. Price of a record, from the real survivor list of window 2 (price_window.py, run on box 7 at 15:02)

Window: 389,242 right and 389,846 left survivors after the sieve to 1e10; a survivor is prime with chance 2.8308e-5
(1 in 35,325). The program's sums agree with a simulation on test windows to within 0.5% for both test orders.

- Record chance per window, no giving up: 60.2% by this program as well (the cover search printed 60.2%).
- Right side first (what runs now): 113,834 tests per record; 63,754 tests per window; the left side is tried in 80.5% of
  windows; a record in 56.0% of windows; 1.79 windows per record. Without giving a window up early: 117,335.
- Both sides together by distance: 111,845 tests per record (1.7% fewer). Not worth changing the driver for.
- The sieve to 1e12 removes one candidate in six: tests times 0.8333.

| kernel | one test | tests a day, box | box-days per record, sieve 1e10 | sieve 1e12 | box-days per window, sieve 1e12 |
|---|---|---|---|---|---|
| v0.5, 0.176 | 6.1 min | 1,879 | 60.6 | 50.5 | 28.3 |
| v0.9.1 fused, 0.0546 | 1.9 min | 6,057 | 18.8 | 15.7 | 8.8 |
| v1.1 ntt, 0.0150 | 31 s | 22,047 | 5.2 | 4.3 | 2.4 |

These are means. A window gives a record 56% of the time, so the number of windows needed is 1, 2, 3 with chances
56%, 25%, 11%.

## 4. Cover and sieve (measured)

- Cover search at P = 1.45 M: 35.5% plain, 44.6% after 1 sweep, 55.7% after 2, 60.2% after 8 to 12 sweeps (converged,
  39,756 of 110,630 primes off the zero class). Survivors after P in +-T: 370,787 by the cover search and by sieve_giant.
- Window 1 (cover of 2 sweeps): closed at 512 tests, no PRP; kept as the reference window of the kernel gates.
- Window 2 (cover of 12 sweeps): 1,263,649 survivors after P in +-32 M, 779,088 after 1e10 (ratio 0.6165, predicted
  0.6161). Deep sieve to 1e12 of window 1: 642,018 of 770,864 (ratio 0.5136, predicted 0.5134). The deep sieve of
  window 2 started 11:46 and needs 6 to 8 hours on 40 cores.

## 5. Gates passed on the card (card 0)

- v0.8 cuFFT: carry self-test, gates A 19/19, A2 10/10 (54 residues), C 13/13, D 2/2, E 8/8 (full size against GMP).
- v0.8 fused: transform self-test, E 8/8, F 8/8 (complete tests equal to v0.5's ledger, Gerbicz 0/6).
- v0.9.1 fused: carry self-test with the bit-for-bit comparison of the two propagation kernels, transform self-test,
  E 8/8; F was running at 15:02.

## 6. Corrections of the day, by name (Claude)

- 03:40: withdrew "double precision is what limits us" on the strength of a web figure for PRPLL. The probe of 13:37
  reinstates it: the card runs double precision at 1/70 of single precision and the transforms sit at that ceiling.
- 13:44: "the carry is slow because each thread rounds five coefficients in double precision". Wrong: v0.9 showed rounding
  1.7 us and the integer propagation 8.9 us; the cause was work arrays in local memory (loop lengths known only at run
  time). v0.9.1 fixed it: 1.15 us.
- The runner first_v07.sh was announced as "about an hour"; part A alone took 55 minutes and printed nothing while a
  gate ran. Replaced by quick_v07.sh. The deep sieve was announced as "an hour or two"; it needs 6 to 8 hours.
- The six speed lines of quick_v07.sh (0.093 to 0.098) came from 2,000-step runs and include the start-up of a run
  (about 0.02 ms per candidate-step at that length); the profile and the worker logs are the steady figures.

- 17:02: the estimate "0.01 to 0.02" for v1.0 was wrong by a factor of three (measured 0.0515). Scattered memory access
  in the column passes had not been costed. The profile priced it, v1.1 removed it, and the estimate made from the
  measured unit costs (15 us) held.

## 7. Next

1. All eight cards to v1.1 (batch 64, 512 threads) when its gate F has passed on card 0. Mario's decision.
2. Deep-sieve list into window 2 when the sieve is done.
3. v1.2: sixteen points at a time in registers in all three transform kernels (four stages for one trip to shared
   memory). Estimate about 9 us a step.
4. Later: the residues-to-coefficient step inside the carry, set-up of a batch on several host threads, a faster deep
   sieve (remainder trees).
