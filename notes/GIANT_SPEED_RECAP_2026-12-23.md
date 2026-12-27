# Giant-gap project - box speed and price, final figures of 2026-12-23 (with the corrections of the day)

Archive note. Box 7 = eight RTX 5090. All timings on card 0 with the hunt's feeders stopped (idle card) unless said.
Details and sources: claude/LENGTH_RECORD_PRICE_NOTE_v0.md sections 7 to 11, plan: claude/GIANT_GAP_ACTION_PLAN_v1.md.

## 1. Measured speed of giant_prp

| version | what | transform length | ms per step, per candidate |
|---|---|---|---|
| v0.3 | one candidate | 2^18 | 0.411 |
| v0.3 | one candidate | 2^19 | 0.598 |
| v0.3 | one candidate | 2^20 | 0.72 (profile), 0.705 (real run, 1.88 M digits) |
| v0.4.1 | batch 1 | 2^18 | 0.442 |
| v0.4.1 | batch 4 / 8 / 16 / 32 | 2^18 | 0.210 / 0.200 / 0.187 / 0.179 |
| v0.4.1 | batch 64 | 2^18 | 0.176 (profile), 0.1759 (real run) |
| v0.4.1 | batch 1 / 8 / 16 / 32 | 2^19 | 0.663 / 0.404 / 0.382 / 0.371 |
| **v0.5** | **batch 64, Gerbicz check on** | **2^18** | **0.1778** (real run, first 10,000 steps) |

Full-length known answers:
- 1098133# - 1 (476,311 digits, proven prime): PRP on v0.4.1 in 645.3 s (0.408 ms/step, one candidate, rounding error 0.0009).
- Same number on v0.5 with an error injected at step 700,000: alarm at step 889,736, rollback, PRP, gec=1/6, 834.0 s.
- 4328927# + 1 (1.88 M digits): v0.3 stopped at step 3,198,000 of 6,241,378 (carry fault, fixed in v0.4.1). The rerun on v0.5 is OPEN.

## 2. What that means at the design point (P = 1.45 M, 629,164 digits, 2,090,034 steps per test)

| | value |
|---|---|
| one test | 371.6 s = 6.19 minutes of one card (at 0.1778 ms, batch 64) |
| one card | 9.69 tests per hour |
| the box (8 cards) | 77.5 tests per hour = 1,860 tests per day |
| one batch of 64 on one card | about 6.6 hours |

## 3. Price of the record (gap above 16,045,848)

| case | tests | box-days |
|---|---|---|
| P = 1.45 M, plain 19# design, sieve to 1e10 | 199,348 | 107 |
| same, sieve to 1e12 | 166,123 | 89 |
| P = 1.63 M with 18-bit digits (NOT BUILT), sieve to 1e10 / 1e12 | 166,697 / 138,900 | 101 / 84 |
| one window (both ends found) | 35,000 to 50,000 | 19 to 27 |

- Record chance per window, plain design: 35.5% at P = 1.45 M, 47.7% at P = 1.63 M (claude/giant/gapdist.c).
- With the first cover search (every prime picks its class, one sweep, claude/giant/greedy.c): 35.5% -> 44.6% at P = 1.45 M.
  The table above is NOT yet repriced with the cover. One program for the chance; the survivor counts of a cover were
  recounted by sieve_giant.c at small scale only.
- All prices are means of a geometric clock: the record can come on the first window or the eighth.

## 4. Corrections made on 2026-12-23, by name

1. **End primes left out (C, the morning's table).** The price counted only the tests inside the window. A gap needs its two
   end primes, about 134,000 tests each at 2.39 M digits. Old design point (P = 5.5 M): 9,100 tests and 95 box-days ->
   about 270,000 tests and 2,240 box-days. "Go high, not deep" withdrawn. New design point: the top of the 2^18 transform.
2. **Step times at 2^18 and 2^19 guessed (C).** 0.17 and 0.35 ms -> measured 0.411 and 0.598 with one candidate. The 105
   box-days quoted from the guess became 248 unbatched, and came back to 107 only with the batch (0.178 ms).
3. **Selection by survivor count (C).** Estimated 1.3 to 1.5x -> measured 1%: at this height the count is the same for
   every k up to binomial noise (306,276 +- 268 over 200 windows, claude/giant/selsim.c).
4. **Record chance per window (C).** "About one in four" said in chat -> 35.5% computed.
5. **Batch gain (C).** Estimated 1.5 to 2x, later 2 to 3x -> measured 2.3x (0.411 -> 0.176).
6. **Carry design fault in v0.3 and v0.4.0 (C).** The last carry round dropped a carry it could not place; about once per
   1e13 digit-rounds, so about twice per test at 1.88 M digits. Seen as "CARRY NOT SETTLED (1)" at step 3,198,000. v0.4.1
   adds the last carry without splitting; nothing is dropped. Lesson: short gates cannot see it, the full-length known prime
   stays in the gate chain for every kernel change.
7. **Shared-card timings.** Readings of 1.8 to 1.9 ms in the afternoon were taken with the hunt's drivers back on card 0.
   Always stop the three c0 feeders and check the utilization first.
8. **A diagnostic line of mine lost its own output twice (C).** `timeout ... | tail` in an interactive shell kills the tail
   too. Write to a file, read it afterwards.
9. **Class file of the cover search (C, caught before delivery).** A small prime moved to class 0 was left out of the file
   and the sieve would have used class 1 for it. The first nd primes are now always written.

## 5. Still open or unmeasured

- The 1.88 M-digit known prime on v0.5 (last kernel gate).
- The cover search at full size with two sweeps, the sieve at full size and its timing, the first batch of window 1.
- 18-bit digits (P = 1.63 M); the sieve to 1e12; megamath on a 5090.
- The survivor prime rate at 629,000 digits is the model's (tested to 0.2% at 611 digits only).
