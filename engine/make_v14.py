#!/usr/bin/env python3
# make_v14.py - builds giant_prp.cu v1.4 from the v0.9.1 source and the two pieces of the integer kernel.
# Every replacement must match exactly once, or the script stops.
import sys
src = open("giant_prp_v091.cu").read(); dev = open("ntt_kernels.inc").read(); host = open("ntt_host.inc").read()
def rep(old, new, count=1):
    global src
    n = src.count(old)
    if n != count: sys.exit(f"patch: expected {count} match(es), found {n}: {old[:90]!r}")
    src = src.replace(old, new)

HEAD = '''// giant_prp.cu - GPU base-2 Fermat PRP test for general moduli, several candidates per card (v1.4, 2026-12-25)
//
// v1.4: THE END OF A PRODUCT IN ONE KERNEL. Every card of the box this was written on (8 RTX 5090) runs at its power limit:
//       550 W drawn of 550 W allowed, clocks at 2.2 to 2.5 GHz of 3.1, and the time of a step times the clock is one number
//       on all cards. So the speed is the limit divided by the energy of a step, and a probe (probe_power.cu) gave the
//       price list under that limit, in picoseconds of card time: an addition 0.033, the low half of a product 0.036,
//       the high half or the full product 0.10, the Montgomery product of this kernel 0.19, a butterfly inside a
//       transform 0.37, and A WORD READ FROM THE CARD'S MEMORY AND WRITTEN BACK 2.0, as much as 5.5 butterflies.
//       A step of v1.3 moves 24.6 MB a candidate between its kernels: 6.2 of its 12.1 microseconds. The largest single
//       part was the end of each product, three kernels (last pass, Garner, carry) that hand 4.2 MB a candidate from one
//       to the next. One kernel now does the three in one block and writes only the final words: 1.2 MB (see n_tail).
//       --tail 1: n_tail, blocks of 512 threads, any size; --tail 2: n_tail2, blocks of 1024 threads in two teams, for
//       256 x 256 words; --tail 0: the three kernels of v1.3 (same words). --selftest-tail compares the one kernel that
//       --tail names with the three, every word and every flag. --smpad is for measuring (see below).
// v1.3: LESS TO MOVE, LESS TO WAIT FOR. Three things, all from measurements of v1.2 on RTX 5090s:
//       (1) The table of N for the product m N. At batch 64 that product's middle cost 1.94 us a candidate against 1.29
//           at batch 32: its data no longer stayed in the card's cache. A table per candidate is 3 L words each, read
//           from the card's memory again in every step. But the candidates of a window are N = N[0] + d with small d,
//           and the spectrum of a number that is only its lowest word is that word at every point: so the table is now
//           the spectrum of N[0] alone, 3 L words for the whole batch, plus one number per candidate and prime
//           (see n_mid). Numbers that are not within 2^31 of the first keep their own tables, as before.
//       (2) N'' = -1/N mod Q for a batch from ONE inversion (Montgomery's trick: Q = 2^h + 1 is the same modulus for all):
//           prefix products, the inverse of the last, and back down; 3 (K - 1) products where there were K - 1 inversions
//           of 2-million-bit numbers. Every N'' is checked (N N'' = -1 mod Q) before it is used.
//       (3) The way out of Montgomery form at the end of a run is one more product on the card (x times 1), not an
//           inversion of rho modulo every N on the host. The Gerbicz-Li check does not reach that last product, so it is
//           done twice (x * 1 and 1 * x) and compared, and the verdict is taken a second way from the value before it.
//       (2) and (3) took about 0.65 s a candidate with the card idle, a minute for a batch of 64.
//       --sustain S: with --stop, the speed over the LAST S steps is printed too (a card that has just rested runs
//       faster for some seconds than it does in a batch; v1.1 in production was 11% slower than its profile said).
//       Same arithmetic, same residues.
// v1.2: SIXTEEN POINTS AT A TIME IN REGISTERS. v1.1 ran at 0.0150 ms per candidate-step on an RTX 5090 (batch 64), 85% of
//       it in the three transform kernels, and of the about 35 instructions of a butterfly only 12 were arithmetic: the
//       rest was index work and one trip to shared memory for every stage. Now a block of every transform kernel is 32
//       transforms side by side with the lane of a thread as its transform (the middle pass too: 32 rows, in shared
//       memory at 32 pos + ((row + pos) & 31), free of bank conflicts for the loads by rows and for the butterflies
//       by lanes), and a thread takes 16 points into registers and does four stages on them: for 65,536 words two
//       trips per pass, not eight. The last stage of a transform (twiddle 1) costs no multiplication. Operands of
//       the middle pass other than the first go through an own launch (mode 6) first. Same arithmetic, same results.
// v1.1: THE COLUMN PASSES OF --ntt LAID OUT FOR THE CARD'S MEMORY. v1.0 was right on the card (every coefficient equal to
//       GMP's) but no faster than v0.9.1: 0.0515 ms per candidate-step. Its profile on an RTX 5090: the middle pass, 16
//       transform stages and the product, 1.6 us per candidate; the first and the last pass, 8 stages each, 6.6 and 7.9 us.
//       The card runs threads in groups of 32, and those two passes put the 32 threads of a group on 32 different rows:
//       about 10 ps for every word reached that way, against 0.25 ps for neighbouring words. Now a block of a column pass
//       is one prime, 32 neighbouring columns and all rows, the lane of a thread is its column, and every load and store
//       of a group is 32 neighbouring words (see n_fwd). The twist table is laid out like the data; the residues go
//       back in place and a small kernel (n_crt) turns them into coefficients. Same arithmetic, same results as v1.0.
//       --cthreads 256|512: threads a block in the column passes (default 512: three blocks of 33 KB shared memory fill a
//       multiprocessor's 1536 threads).
// v1.0: --ntt: THE INTEGER KERNEL. No floating point on the card at all. The measurements of v0.8 and v0.9.1 on an RTX 5090
//       say why: the card does double precision at 1/70 of its 32-bit rate, and every transform pass of the double kernels
//       sits exactly at that ceiling. Here a number is L words of 32 bits (not 2 L words of 16), and every product of a
//       step is taken exactly, modulo three primes p < 2^30 with 2^18 | p - 1 (1073479681, 1068236801, 1062469633).
//       A coefficient of a product is at most 2 * L * 2^62 * 2 = 2^81 in size and P = p0 p1 p2 = 2^89.98, so the three
//       residues give the coefficient itself (Garner's formulas): nothing is rounded, there is no error to watch.
//       The reduction is the one of v0.7 (two products modulo 2^h + 1, one sum of products modulo 2^h - 1) with the same h.
//       One transform of L = m x m words per prime is done in two passes of log2(m) radix-2 stages on 1024 points in the
//       shared memory of a block, as in --fused, with butterflies on 32-bit integers in Montgomery form (values kept below
//       2p or 4p, no division, three multiplications a butterfly). A step is 17 kernel launches of five kinds:
//           n_fwd   the L words -> residues, with the first pass of the transform (down the columns)
//           n_mid   the second pass (along the rows), the pointwise product and the first pass back, in one kernel
//           n_inv   the last pass back
//           n_crt   the three residues -> the signed 96-bit coefficient
//           n_prop  the carry on the ring, 32-bit words out (three rounds on registers, as k_prop4)
//       A product modulo 2^h + 1 is the transform at the odd powers of a 2L-th root of unity psi, one modulo 2^h - 1 at the
//       even powers: the same kernels with another exponent in the twist. The words are int32 and exactly balanced; a
//       last carry that cannot be placed (chance about 2^-79 a word) raises a flag and stops the run.
//       --selftest-ntt: every coefficient of every kind of product against GMP (the largest possible words included);
//       --selftest-carry: the carry kernel against GMP on both rings. The CPU twin does the very same integer operations,
//       so card and twin must agree bit for bit. Any number up to 2,097,146 bits is taken (the transform is rounded up to
//       the next of 1024, 4096, 16384, 65536 words). The Gerbicz-Li check, the batch, the graphs, the ladder and the
//       output line are unchanged; kern=ntt.
'''
rep('''// giant_prp.cu - GPU base-2 Fermat PRP test for general moduli, several candidates per card (v0.9.1, 2026-12-24)
//
''', HEAD)
rep('[--stop K] [--fused] [--selftest-fft] [--out res.txt]', '[--stop K] [--fused] [--selftest-fft] [--ntt] [--selftest-ntt] [--out res.txt]')
rep('kern=<cufft|fused> verdict=', 'kern=<cufft|fused|ntt> verdict=')
rep('// ---------------------------------------------------------------- host side\n', dev + '// ---------------------------------------------------------------- host side\n')

# members
rep('''    int *dmaxerr, *dflag; cufftHandle planF, planB, planZ; cudaStream_t strm; int nograph = 0;
''', '''    int ntt = 0, cth = 512; unsigned *Z1, *Z2, *Z3, *zNpp, *zN, *dC96, *dtg, *dtgi, *dttn, *dttc, *dtin, *dtic, *dtmf, *dtmi; NttP np;   // --ntt: three work arrays of residues, the spectra of N'' and N, the 96-bit coefficients; tables: psi^(a m) and inverse, the twists (two rings, forward and back), the m-th roots (forward, back)
    int *dmaxerr, *dflag; cufftHandle planF, planB, planZ; cudaStream_t strm; int nograph = 0;
''')
# to_digits for 16- and 32-bit words
rep('''        std::vector<uint16_t> u(L, 0); size_t cnt = 0; mpz_export(u.data(), &cnt, -1, 2, 0, 0, lo);      // W = 16 only
''', '''        std::vector<uint32_t> u(L, 0); size_t cnt = 0;
        if (W == 32) mpz_export(u.data(), &cnt, -1, 4, 0, 0, lo); else { std::vector<uint16_t> u16(L, 0); mpz_export(u16.data(), &cnt, -1, 2, 0, 0, lo); for (size_t i = 0; i < L; i++) u[i] = u16[i]; }
''')
rep('''        out[0] += wrap * ov; return true;
    }
''', '''        if (W != 32) { out[0] += wrap * ov; return true; }
        long long cy = wrap * ov;                                 // 32-bit words are stored as int32: what comes back into word 0 is carried on
        for (int pass = 0; pass < 2 && cy; pass++) { for (size_t i = 0; i < L && cy; i++) { long long d = out[i] + cy; cy = 0; if (d >= hf) { d -= B; cy = 1; } else if (d < -hf) { d += B; cy = -1; } out[i] = d; } cy *= wrap; }
        return cy == 0;
    }
    double *at(double *base, int c) const { return ntt ? (double *)((int *)base + (size_t)c * L) : base + (size_t)c * L; }   // start of candidate c in a digit array (--ntt: int32 words)
''')
rep('''        std::vector<double> h(L, 0.0); for (size_t i = 0; i < d.size(); i++) h[i] = (double)d[i];
''', '''        if (ntt) { std::vector<int> hi(L, 0); for (size_t i = 0; i < d.size(); i++) hi[i] = (int)d[i]; CK(cudaMemcpy(dst, hi.data(), L * 4, cudaMemcpyHostToDevice)); return; }
        std::vector<double> h(L, 0.0); for (size_t i = 0; i < d.size(); i++) h[i] = (double)d[i];
''')
rep('''    void init(std::vector<std::string> &Ns, int W_, int dev, int npass_) {
''', host + '''    void init(std::vector<std::string> &Ns, int W_, int dev, int npass_) {
''')
rep('''        L = 16; while ((size_t)W * L < maxbits + 6) L <<= 1;                  // h = W L >= bits + 6: N <= 2^h / 64, the bound of the header
''', '''        if (ntt) { L = 1024; flg = 5; while ((size_t)W * L < maxbits + 6 && flg < 8) { L <<= 2; flg++; }        // L = m x m words of 32 bits, m = 32 .. 256
            if ((size_t)W * L < maxbits + 6) { fprintf(stderr, "--ntt takes numbers up to %zu bits; this one has %zu\\n", (size_t)W * L - 6, maxbits); exit(2); } fm = 1u << flg; }
        else { L = 16; while ((size_t)W * L < maxbits + 6) L <<= 1; }         // h = W L >= bits + 6: N <= 2^h / 64, the bound of the header
''')
rep('''        CK(cudaMalloc(&F1, totc * 16)); CK(cudaMalloc(&F2, totc * 16));''', '''        if (!ntt) { CK(cudaMalloc(&F1, totc * 16)); CK(cudaMalloc(&F2, totc * 16));''')
rep('''CK(cudaMalloc(&gN, toth * 16)); CK(cudaMalloc(&dw, Lh * 16));
        CK(cudaMalloc(&dX, tot * 8));''', '''CK(cudaMalloc(&gN, toth * 16)); CK(cudaMalloc(&dw, Lh * 16));
            CK(cudaMalloc(&dX, tot * 8)); }
       ''')
rep('''        if (!fused) {
            CF(cufftPlanMany(&planF,''', '''        if (ntt) ntt_setup();
        else if (!fused) {
            CF(cufftPlanMany(&planF,''')
rep('''        { std::vector<cufftDoubleComplex> hw(Lh); for''', '''        if (!ntt) { std::vector<cufftDoubleComplex> hw(Lh); for''')
rep('''exit(2); } upload_digits(d, dtmp + (size_t)c * L); }
        if (fused) ffwd(2, dtmp, gN); else fwd_c(dtmp, fN);''', '''exit(2); } upload_digits(d, at(dtmp, c)); }
        if (ntt) { nfwd(dtmp, zN, 0); nmid(zN, nullptr, nullptr, nullptr, 5); } else if (fused) ffwd(2, dtmp, gN); else fwd_c(dtmp, fN);''')
rep('''exit(2); } upload_digits(d, dtmp + (size_t)c * L); }
        fwd_n(dtmp, gNpp);''', '''exit(2); } upload_digits(d, at(dtmp, c)); }
        if (ntt) { nfwd(dtmp, zNpp, 1); nmid(zNpp, nullptr, nullptr, nullptr, 5); } else fwd_n(dtmp, gNpp);''')
# the step
rep('''    void sqr_body(double scale, const double *sc) {
        double sn = 1.0 / (double)Lh;
''', '''    void sqr_body(double scale, const double *sc) {
        if (ntt) { nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0); nquot(); ncyc(dx, nullptr, (int)scale, (const int *)sc, dx); return; }
        double sn = 1.0 / (double)Lh;
''')
rep('''    void mul_mont(double *a, double *b, double *out) {
        double sn = 1.0 / (double)Lh;
''', '''    void mul_mont(double *a, double *b, double *out) {
        if (ntt) { nfwd(a, Z1, 1); nfwd(b, Z2, 1); nmid(Z1, Z2, nullptr, nullptr, 1); nquot(); ncyc(a, b, 1, nullptr, out); return; }
        double sn = 1.0 / (double)Lh;
''')
rep('''CK(cudaMemcpy(dst, src, tot * 8, cudaMemcpyDeviceToDevice)); }''', '''CK(cudaMemcpy(dst, src, tot * (ntt ? 4 : 8), cudaMemcpyDeviceToDevice)); }''')
rep('''        if (mode == 2) { CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(dscm, hsc.data(), 8 * (size_t)K, cudaMemcpyHostToDevice)); }
''', '''        if (mode == 2) { CK(cudaStreamSynchronize(strm));
            if (ntt) { std::vector<int> hi(K); for (int c = 0; c < K; c++) hi[c] = (int)hsc[c]; CK(cudaMemcpy(dscm, hi.data(), 4 * (size_t)K, cudaMemcpyHostToDevice)); }
            else CK(cudaMemcpy(dscm, hsc.data(), 8 * (size_t)K, cudaMemcpyHostToDevice)); }
''')
# profile
PROF = '''    void profile_ntt(int reps) {
        const int NP = 6; const char *names[NP] = {"x^2 mod Q (first, middle, last, Garner)", "carry u", "u N'' mod Q (first, middle, last, Garner)", "carry m", "x^2 + m N mod 2^h-1 (2 first, 2 mid, last, G)", "carry x"};
        cudaEvent_t ev[NP + 1]; for (int i = 0; i <= NP; i++) CK(cudaEventCreate(&ev[i]));
        double acc[NP] = {0};
        for (int r = 0; r < reps; r++) {
            CK(cudaEventRecord(ev[0], strm));
            nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0); ninv(Z1, 1);            CK(cudaEventRecord(ev[1], strm));
            nprop(-1, 1, nullptr, du);                                                       CK(cudaEventRecord(ev[2], strm));
            nfwd(du, Z1, 1); nmid(Z1, nullptr, nullptr, zNpp, 2); ninv(Z1, 1);               CK(cudaEventRecord(ev[3], strm));
            nprop(-1, 1, nullptr, dm);                                                       CK(cudaEventRecord(ev[4], strm));
            nfwd(dm, Z3, 0); nfwd(dx, Z1, 0); nmid(Z1, nullptr, Z3, zN, 3); ninv(Z1, 0);     CK(cudaEventRecord(ev[5], strm));
            nprop(1, 1, nullptr, dx);                                                        CK(cudaEventRecord(ev[6], strm));
            CK(cudaEventSynchronize(ev[6]));
            for (int i = 0; i < NP; i++) { float ms; CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); if (r >= 5) acc[i] += ms; }
        }
        double tot_ = 0; for (int i = 0; i < NP; i++) tot_ += acc[i];
        printf("profile over %d steps (ntt, L = %zu words, batch %d): total %.3f ms/step = %.4f ms per candidate-step\\n", reps - 5, L, K, tot_ / (reps - 5), tot_ / (reps - 5) / K);
        for (int i = 0; i < NP; i++) printf("  %-40s %8.1f us  %5.1f%%\\n", names[i], 1000.0 * acc[i] / (reps - 5), 100.0 * acc[i] / tot_);
        const char *pn[9] = {"first pass, modulo 2^h + 1", "first pass, modulo 2^h - 1", "middle, square", "middle, times a constant", "middle, x^2 + m N", "rows forward only", "last pass", "Garner", "carry"};
        for (int k = 0; k < 9; k++) {
            CK(cudaEventRecord(ev[0], strm));
            for (int r = 0; r < reps; r++) {
                if (k == 0) nfwd(du, Z2, 1); else if (k == 1) nfwd(du, Z2, 0); else if (k == 2) nmid1(Z2, nullptr, nullptr, nullptr, 0); else if (k == 3) nmid1(Z2, nullptr, nullptr, zNpp, 2);
                else if (k == 4) nmid1(Z2, nullptr, Z3, zN, 3); else if (k == 5) nmid1(Z3, nullptr, nullptr, nullptr, 6); else if (k == 6) ninv1(Z2, 1); else if (k == 7) ncrt(Z2); else nprop(-1, 1, nullptr, dtmp);
            }
            CK(cudaEventRecord(ev[1], strm)); CK(cudaEventSynchronize(ev[1])); float ms; CK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
            printf("  one %-30s %8.1f us per batch  %7.2f us per candidate\\n", pn[k], 1000.0 * ms / reps, 1000.0 * ms / reps / K);
        }
        CK(cudaMemset(dflag, 0, 4 * (size_t)K));
    }
'''
rep('''    void profile(int reps) {
        const int NP = 6;''', PROF + '''    void profile(int reps) {
        if (ntt) { profile_ntt(reps); return; }
        const int NP = 6;''')
rep('''to_digits(x, d, 0); upload_digits(d, dx + (size_t)c * L); }''', '''to_digits(x, d, 0); upload_digits(d, at(dx, c)); }''')
# digits back to numbers
rep('''    // device array -> canonical values mod N, one per candidate
    void canon(const double *dev, mpz_t *vals) {
        CK(cudaStreamSynchronize(strm)); std::vector<double> h(tot); CK(cudaMemcpy(h.data(), dev, tot * 8, cudaMemcpyDeviceToHost));
        mpz_t tmp; mpz_init(tmp); for (int c = 0; c < K; c++)''', '''    void ints_to_mpz(const int *h, mpz_t out, mpz_t tmp) {                  // the same for the int32 words of --ntt
        std::vector<uint32_t> pos(L, 0), neg(L, 0);
        for (size_t i = 0; i < L; i++) { if (h[i] >= 0) pos[i] = (uint32_t)h[i]; else neg[i] = (uint32_t)(-(long long)h[i]); }
        mpz_import(out, L, -1, 4, 0, 0, pos.data()); mpz_import(tmp, L, -1, 4, 0, 0, neg.data()); mpz_sub(out, out, tmp);
    }
    // device array -> canonical values mod N, one per candidate
    void canon(const double *dev, mpz_t *vals) {
        CK(cudaStreamSynchronize(strm)); mpz_t tmp; mpz_init(tmp);
        if (ntt) { std::vector<int> hi(tot); CK(cudaMemcpy(hi.data(), dev, tot * 4, cudaMemcpyDeviceToHost));
            for (int c = 0; c < K; c++) { ints_to_mpz(hi.data() + (size_t)c * L, vals[c], tmp); mpz_mod(vals[c], vals[c], N[c]); } mpz_clear(tmp); return; }
        std::vector<double> h(tot); CK(cudaMemcpy(h.data(), dev, tot * 8, cudaMemcpyDeviceToHost));
        for (int c = 0; c < K; c++)''')
rep('''{ CK(cudaStreamSynchronize(strm)); double v; CK(cudaMemcpy(&v, dx + 3, 8, cudaMemcpyDeviceToHost)); v += 1.0;
                CK(cudaMemcpy(dx + 3, &v, 8, cudaMemcpyHostToDevice)); inject_done = 1;''', '''{ CK(cudaStreamSynchronize(strm));
                if (ntt) { int v; CK(cudaMemcpy(&v, (int *)dx + 3, 4, cudaMemcpyDeviceToHost)); v += 1; CK(cudaMemcpy((int *)dx + 3, &v, 4, cudaMemcpyHostToDevice)); }
                else { double v; CK(cudaMemcpy(&v, dx + 3, 8, cudaMemcpyDeviceToHost)); v += 1.0; CK(cudaMemcpy(dx + 3, &v, 8, cudaMemcpyHostToDevice)); }
                inject_done = 1;''')
rep('''to_digits(cst, d, 0); upload_digits(d, dC + (size_t)c * L); }''', '''to_digits(cst, d, 0); upload_digits(d, at(dC, c)); }''')
rep('''        std::vector<double> h(tot); CK(cudaMemcpy(h.data(), dx, tot * 8, cudaMemcpyDeviceToHost));
        std::vector<int> me(K);''', '''        std::vector<double> h(ntt ? 0 : tot); std::vector<int> hi(ntt ? tot : 0);
        if (ntt) CK(cudaMemcpy(hi.data(), dx, tot * 4, cudaMemcpyDeviceToHost)); else CK(cudaMemcpy(h.data(), dx, tot * 8, cudaMemcpyDeviceToHost));
        std::vector<int> me(K);''')
rep('''            digits_to_mpz(h.data() + (size_t)c * L, x, tmp2); mpz_mul(x, x, Rinv);''', '''            if (ntt) ints_to_mpz(hi.data() + (size_t)c * L, x, tmp2); else digits_to_mpz(h.data() + (size_t)c * L, x, tmp2);
            mpz_mul(x, x, Rinv);''')
rep('''if (un[c]) { fprintf(stderr, "CARRY TOO LARGE (%d) by step %ld (candidate %d): stop, rerun with --passes %d\\n", un[c], steps, c, npass + 1); exit(5); }''',
    '''if (un[c]) { if (ntt) fprintf(stderr, "CARRY NOT PLACED (%d words) by step %ld (candidate %d): stop; test this candidate with --fused\\n", un[c], steps, c);
                else fprintf(stderr, "CARRY TOO LARGE (%d) by step %ld (candidate %d): stop, rerun with --passes %d\\n", un[c], steps, c, npass + 1);
                exit(5); }''')
# main
rep('''selftest = 0, fused = 0, selffft = 0; long gecL''', '''selftest = 0, fused = 0, selffft = 0, ntt = 0, selfntt = 0; long gecL''')
rep('''        else if (a == "--fused") fused = 1;
''', '''        else if (a == "--fused") fused = 1;
        else if (a == "--ntt") ntt = 1;
        else if (a == "--selftest-ntt") selfntt = 1;
''')
rep('''    if (Ns.empty() || W != 16) { fprintf(stderr, "need --dec, --expr or --base with --offs; W = 16 only\\n"); return 2; }
''', '''    if (Ns.empty() || W != 16 || (ntt && fused)) { fprintf(stderr, "need --dec, --expr or --base with --offs; W = 16 only; --ntt and --fused exclude each other\\n"); return 2; }
    if (ntt) W = 32;
''')
rep('''g.fused = fused; g.init(Ns, W, dev, npass); g.nograph = nograph;''', '''g.fused = fused; g.ntt = ntt; g.init(Ns, W, dev, npass); g.nograph = nograph;''')
rep('''    if (selftest) return g.selftest_carry() ? 3 : 0;
''', '''    if (selfntt) { if (!ntt) { fprintf(stderr, "--selftest-ntt wants --ntt\\n"); return 2; } return g.selftest_ntt() ? 3 : 0; }
    if (selftest) return (ntt ? g.selftest_carry_ntt() : g.selftest_carry()) ? 3 : 0;
''')
rep('''g.fused ? "fused" : "cufft", prp[c] == 2''', '''g.ntt ? "ntt" : g.fused ? "fused" : "cufft", prp[c] == 2''')
# v1.1: a launch with a chosen number of threads a block (the column passes), and the twin's thread loop follows blockDim
rep("""#define LAUNCHB(k, nb, args) k<<<nb, 256, 0, strm>>>args
""", """#define LAUNCHB(k, nb, args) k<<<nb, 256, 0, strm>>>args
#define LAUNCHC(k, nb, nt, args) k<<<nb, nt, 0, strm>>>args
""")
rep("""#define LAUNCHB(k, nb, args) do { for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } } while (0)
""", """#define LAUNCHB(k, nb, args) do { for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } } while (0)
#define LAUNCHC(k, nb, nt, args) do { blockDim.x = (unsigned)(nt); for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } blockDim.x = 256; } while (0)
""")
rep("""#define TFOR for (unsigned t = 0; t < 256; t++)
""", """#define TFOR for (unsigned t = 0; t < blockDim.x; t++)
""")
rep("""selftest = 0, fused = 0, selffft = 0, ntt = 0, selfntt = 0; long gecL""", """selftest = 0, fused = 0, selffft = 0, ntt = 0, selfntt = 0, cth = 512; long gecL""")
rep("""        else if (a == "--selftest-ntt") selfntt = 1;
""", """        else if (a == "--selftest-ntt") selfntt = 1;
        else if (a == "--cthreads" && i + 1 < argc) cth = atoi(argv[++i]);
""")
rep("""    if (ntt) W = 32;
""", """    if (ntt) W = 32;
    if (cth != 256 && cth != 512) { fprintf(stderr, "--cthreads is 256 or 512\\n"); return 2; }
""")
rep("""g.fused = fused; g.ntt = ntt; g.init(Ns, W, dev, npass); g.nograph = nograph;""", """g.fused = fused; g.ntt = ntt; g.cth = cth; g.init(Ns, W, dev, npass); g.nograph = nograph;""")
rep("""[--ntt] [--selftest-ntt] [--out res.txt]""", """[--ntt] [--selftest-ntt] [--cthreads 256|512] [--out res.txt]""")

# ---------------------------------------------------------------- v1.3
rep("""    int ntt = 0, cth = 512; unsigned *Z1,""", """    unsigned *dNoff = nullptr; int shN = 0; unsigned long long nrl[3] = {0, 0, 0}; long sustain = 0; double sus_ms = 0; std::chrono::steady_clock::time_point tsus;   // v1.3: one table of N for the batch (the offsets, the flag, R / L mod p); --sustain
    int ntt = 0, cth = 512; unsigned *Z1,""")
# (1) the table of N: one for the batch
rep("""        if (ntt) { nfwd(dtmp, zN, 0); nmid(zN, nullptr, nullptr, nullptr, 5); } else if (fused) ffwd(2, dtmp, gN); else fwd_c(dtmp, fN);""",
    """        if (ntt) ntt_table_of_N(N); else if (fused) ffwd(2, dtmp, gN); else fwd_c(dtmp, fN);""")
# (2) N'' for the batch from one inversion
rep("""        for (int c = 0; c < K; c++) {
            if (c && mpz_cmp(N[c], N[0]) == 0) { mpz_set(Npp[c], Npp[0]); mpz_set(rho[c], rho[0]); }""",
    """        // v1.3: N'' = -1/N mod Q for the whole batch from ONE inversion (Montgomery's trick: Q is the same modulus for all).
        // x mod Q by folding: 2^h = -1 mod Q, so x = lo - hi. Every N'' is checked (N N'' = -1 mod Q); if the product of
        // the batch has no inverse, or a check fails, each candidate is done on its own as before (and the one that shares
        // a factor with Q is named).
        int binv = 0;
        if (K > 1) {
            mpz_t *pre = new mpz_t[K], inv, hi, chk; mpz_init(inv); mpz_init(hi); mpz_init(chk);
            auto modQ = [&](mpz_ptr x) { mpz_tdiv_q_2exp(hi, x, hbits); mpz_tdiv_r_2exp(x, x, hbits); mpz_sub(x, x, hi); if (mpz_sgn(x) < 0) mpz_add(x, x, Q); };
            mpz_init_set(pre[0], N[0]); for (int c = 1; c < K; c++) { mpz_init(pre[c]); mpz_mul(pre[c], pre[c - 1], N[c]); modQ(pre[c]); }
            if (mpz_invert(inv, pre[K - 1], Q)) {
                for (int c = K - 1; c >= 1; c--) { mpz_mul(Npp[c], inv, pre[c - 1]); modQ(Npp[c]); mpz_mul(inv, inv, N[c]); modQ(inv); }
                mpz_set(Npp[0], inv); binv = 1;
                for (int c = 0; c < K; c++) { mpz_sub(Npp[c], Q, Npp[c]);                                               // 1/N -> -1/N, in [1, Q)
                    mpz_mul(chk, Npp[c], N[c]); modQ(chk); mpz_add_ui(chk, chk, 1); if (mpz_cmp(chk, Q) != 0) binv = 0; }
                if (!binv) fprintf(stderr, "note: the inversion of the batch did not check; every N'' is computed on its own\\n");
            }
            for (int c = 0; c < K; c++) mpz_clear(pre[c]); delete[] pre; mpz_clear(inv); mpz_clear(hi); mpz_clear(chk);
        }
        for (int c = 0; c < K; c++) {
            if (c && mpz_cmp(N[c], N[0]) == 0) { mpz_set(Npp[c], Npp[0]); mpz_set(rho[c], rho[0]); }""")
rep("""                if (!mpz_invert(Npp[c], N[c], Q)) {""", """                if (!binv) { if (!mpz_invert(Npp[c], N[c], Q)) {""")
rep("""                mpz_neg(Npp[c], Npp[c]); mpz_mod(Npp[c], Npp[c], Q);  """, """                mpz_neg(Npp[c], Npp[c]); mpz_mod(Npp[c], Npp[c], Q); }""")
# (3) out of Montgomery form on the card
rep("""        guards(main_steps, worst);
        std::vector<double> h(ntt ? 0 : tot); std::vector<int> hi(ntt ? tot : 0);""",
    """        guards(main_steps, worst);
        if (sustain > 0 && sustain <= (long)total_steps && tsus != std::chrono::steady_clock::time_point()) sus_ms = 1000.0 * std::chrono::duration<double>(std::chrono::steady_clock::now() - tsus).count() / (double)sustain;
        // v1.3: out of Montgomery form on the card: x times 1 is x / rho (every product divides by rho). Before, rho was
        // inverted modulo every N on the host, a third of a second a candidate with the card idle. The Gerbicz-Li check
        // does not reach this last product, so it is done twice, as x * 1 and as 1 * x into two arrays, and the two must
        // agree for every candidate; and "is the result 1" is decided a second way further down, from the value before
        // the product (in Montgomery form 1 is rho).
        canon(dx, va);
        { std::vector<long long> one(1, 1); for (int c = 0; c < K; c++) upload_digits(one, at(dtmp, c)); }
        for (int tries = 0; ; tries++) {
            mul_mont(dx, dtmp, dfa); mul_mont(dtmp, dx, dfb); guards(main_steps, worst); canon(dfa, vb); canon(dfb, Lo);
            int bad = 0; for (int c = 0; c < K; c++) if (mpz_cmp(vb[c], Lo[c])) bad = 1;
            if (!bad) break;
            if (tries == 2) { fprintf(stderr, "END CHECK: the last product gave two different results three times: stop\\n"); exit(6); }
            fprintf(stderr, "  END CHECK ALARM: the last product gave two different results, it is repeated\\n");
        }
        dcopy(dx, dfa);
        std::vector<double> h(ntt ? 0 : tot); std::vector<int> hi(ntt ? tot : 0);""")
rep("""    double *dx, *du, *dm, *dA, *dtmp, *dscm;""", """    double *dx, *du, *dm, *dA, *dtmp, *dfa, *dfb, *dscm;""")
rep("""{ double **g[5] = {&dx, &du, &dm, &dA, &dtmp}; for (int i = 0; i < 5; i++)""", """{ double **g[7] = {&dx, &du, &dm, &dA, &dtmp, &dfa, &dfb}; for (int i = 0; i < 7; i++)""")
rep("""        mpz_t x, Rinv, tmp2; mpz_init(x); mpz_init(Rinv); mpz_init(tmp2);""", """        mpz_t x, tmp2; mpz_init(x); mpz_init(tmp2);""")
rep("""            if (!(c && mpz_cmp(N[c], N[c - 1]) == 0)) mpz_invert(Rinv, rho[c], N[c]);
""", "")
rep("""            mpz_mul(x, x, Rinv); mpz_mod(x, x, N[c]);       // out of Montgomery form, canonical""", """            mpz_mod(x, x, N[c]);                             // canonical
            if ((mpz_cmp_ui(x, 1) == 0) != (mpz_cmp(va[c], rho[c]) == 0)) { fprintf(stderr, "END CHECK: candidate %d is 1 by one way and not by the other: stop\\n", c); exit(6); }""")
# the profile uses the same table as a run
rep("""nfwd(dm, Z3, 0); nfwd(dx, Z1, 0); nmid(Z1, nullptr, Z3, zN, 3); ninv(Z1, 0);""", """nfwd(dm, Z3, 0); nfwd(dx, Z1, 0); nmid(Z1, nullptr, Z3, zN, 3, shN ? dNoff : nullptr); ninv(Z1, 0);""")
rep("""else if (k == 4) nmid1(Z2, nullptr, Z3, zN, 3);""", """else if (k == 4) nmid1(Z2, nullptr, Z3, zN, 3, shN ? dNoff : nullptr);""")
# candidates are handed on in hex (the decimal round trip of a 629,000-digit number was 0.06 s a candidate)
rep("""char *sN = mpz_get_str(nullptr, 10, Nn); Ns.push_back(sN); free(sN); p0 = p1 + 1; }""", """char *sN = mpz_get_str(nullptr, 16, Nn); Ns.push_back(sN); free(sN); p0 = p1 + 1; }""", 2)
rep("""char *sN = mpz_get_str(nullptr, 10, t); Ns.push_back(sN); free(sN); }""", """char *sN = mpz_get_str(nullptr, 16, t); Ns.push_back(sN); free(sN); }""")
rep("""mpz_init_set_str(N[c], Ns[c].c_str(), 10);""", """mpz_init_set_str(N[c], Ns[c].c_str(), 16);""")
# --sustain S: the speed over the last S steps of a run (the mark is set in the ladder)
rep("""            if (!main) continue;
            main_steps++;""", """            if (!main) continue;
            if (sustain > 0 && main_steps == (long)total_steps - sustain) { CK(cudaStreamSynchronize(strm)); tsus = std::chrono::steady_clock::now(); }
            main_steps++;""")
rep("""cth = 512; long gecL = 1000, gecSpan = 500, inject = -1, stop = 0;""", """cth = 512; long gecL = 1000, gecSpan = 500, inject = -1, stop = 0, sustain = 0;""")
rep("""        else if (a == "--cthreads" && i + 1 < argc) cth = atoi(argv[++i]);
""", """        else if (a == "--cthreads" && i + 1 < argc) cth = atoi(argv[++i]);
        else if (a == "--sustain" && i + 1 < argc) sustain = atol(argv[++i]);
""")
rep("""g.cth = cth; g.init(Ns, W, dev, npass); g.nograph = nograph;""", """g.cth = cth; g.sustain = sustain; g.init(Ns, W, dev, npass); g.nograph = nograph;""")
rep("""    if (outfn) { FILE *f = fopen(outfn, "w");""", """    if (g.sus_ms > 0) printf("SUSTAIN last %ld steps: %.3f ms/step = %.4f ms per candidate-step (whole run: %.4f)\\n", sustain, g.sus_ms, g.sus_ms / g.K, 1000.0 * sec / steps / g.K);
    if (outfn) { FILE *f = fopen(outfn, "w");""")
rep("""[--cthreads 256|512] [--out res.txt]""", """[--cthreads 256|512] [--sustain S] [--out res.txt]""")


# ---------------------------------------------------------------- v1.4
# the twin runs the threads of a block one after the other; -DTORDER=1 runs them from the last to the first and -DTORDER=2 in
# a scrambled order. A thread that reads, between two barriers, what another thread writes there gives different results
# in different orders, so equal results in all three orders are the twin's check against such races.
rep("""#define TFOR for (unsigned t = 0; t < blockDim.x; t++)
""", """#ifndef TORDER
#define TFOR for (unsigned t = 0; t < blockDim.x; t++)
#elif TORDER == 1
#define TFOR for (unsigned t_ = 0, t = blockDim.x - 1; t_ < blockDim.x; t_++, t--)
#else
#define TFOR for (unsigned t_ = 0, t = 77 % blockDim.x; t_ < blockDim.x; t_++, t = (t + 389) % blockDim.x)
#endif
""")

rep('''#define LAUNCHC(k, nb, nt, args) k<<<nb, nt, 0, strm>>>args
''', '''#define LAUNCHC(k, nb, nt, args) k<<<nb, nt, 0, strm>>>args
#define LAUNCHD(k, nb, nt, bytes, args) k<<<nb, nt, bytes, strm>>>args
#define SHDYN extern __shared__ unsigned sdyn_[]; unsigned *const s = sdyn_, *const sw = sdyn_ + 24576;
''')
rep('''#define LAUNCHC(k, nb, nt, args) do { blockDim.x = (unsigned)(nt); for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } blockDim.x = 256; } while (0)
''', '''#define LAUNCHC(k, nb, nt, args) do { blockDim.x = (unsigned)(nt); for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } blockDim.x = 256; } while (0)
#define LAUNCHD(k, nb, nt, bytes, args) LAUNCHC(k, nb, nt, args)
// the twin fills the shared memory of a block with junk that differs from block to block before the block starts, as a card
// hands it over: a word that a kernel reads without having written it then gives wrong results here too
#define SHDYN static unsigned sdyn_[3 * 8192 + 384]; for (unsigned q_ = 0; q_ < 3 * 8192 + 384; q_++) sdyn_[q_] = 0xDEADBEEFu + 2654435761u * (q_ + 977u * blockIdx.x); unsigned *const s = sdyn_, *const sw = sdyn_ + 24576;
''')
rep('''    unsigned *dNoff = nullptr; int shN = 0;''', '''    int tail = 1, smpad = 0;                      // v1.4: the end of a product in one kernel: 1 = n_tail, 2 = n_tail2 (1024 threads, L = 65536 words only); 0 = the three kernels of v1.3. smpad: see --smpad
    unsigned *dNoff = nullptr; int shN = 0;''')
# the profile: the end of a product is one phase now (one kernel, or the three)
rep('''nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0); ninv(Z1, 1);            CK(cudaEventRecord(ev[1], strm));
            nprop(-1, 1, nullptr, du);                                                       CK(cudaEventRecord(ev[2], strm));
            nfwd(du, Z1, 1); nmid(Z1, nullptr, nullptr, zNpp, 2); ninv(Z1, 1);               CK(cudaEventRecord(ev[3], strm));
            nprop(-1, 1, nullptr, dm);                                                       CK(cudaEventRecord(ev[4], strm));''',
    '''nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0);                         CK(cudaEventRecord(ev[1], strm));
            ntail(Z1, 1, -1, 1, nullptr, du);                                                CK(cudaEventRecord(ev[2], strm));
            nfwd(du, Z1, 1); nmid(Z1, nullptr, nullptr, zNpp, 2);                            CK(cudaEventRecord(ev[3], strm));
            ntail(Z1, 1, -1, 1, nullptr, dm);                                                CK(cudaEventRecord(ev[4], strm));''')
rep('''nmid(Z1, nullptr, Z3, zN, 3, shN ? dNoff : nullptr); ninv(Z1, 0);     CK(cudaEventRecord(ev[5], strm));
            nprop(1, 1, nullptr, dx);                                                        CK(cudaEventRecord(ev[6], strm));''',
    '''nmid(Z1, nullptr, Z3, zN, 3, shN ? dNoff : nullptr);     CK(cudaEventRecord(ev[5], strm));
            ntail(Z1, 0, 1, 1, nullptr, dx);                                                 CK(cudaEventRecord(ev[6], strm));''')
rep('''const char *names[NP] = {"x^2 mod Q (first, middle, last, Garner)", "carry u", "u N'' mod Q (first, middle, last, Garner)", "carry m", "x^2 + m N mod 2^h-1 (2 first, 2 mid, last, G)", "carry x"};''',
    '''const char *names[NP] = {"x^2 mod Q: first pass, middle", "its end (last pass, Garner, carry)", "u N'' mod Q: first pass, middle", "its end", "x^2 + m N mod 2^h-1: 2 first, 2 middle", "its end"};''')
rep('''const char *pn[9] = {"first pass, modulo 2^h + 1", "first pass, modulo 2^h - 1", "middle, square", "middle, times a constant", "middle, x^2 + m N", "rows forward only", "last pass", "Garner", "carry"};
        for (int k = 0; k < 9; k++) {''',
    '''const char *pn[11] = {"first pass, modulo 2^h + 1", "first pass, modulo 2^h - 1", "middle, square", "middle, times a constant", "middle, x^2 + m N", "rows forward only", "last pass", "Garner", "carry", "end of a product in one kernel", "the same with 1024 threads"};
        for (int k = 0; k < (tail2() ? 11 : tail ? 10 : 9); k++) {                 // the one-kernel ends only when --tail asked for one (its trial launch at set-up has then vouched for it)''')
rep('''else if (k == 6) ninv1(Z2, 1); else if (k == 7) ncrt(Z2); else nprop(-1, 1, nullptr, dtmp);''',
    '''else if (k == 6) ninv1(Z2, 1); else if (k == 7) ncrt(Z2); else if (k == 8) nprop(-1, 1, nullptr, dtmp); else { const int keep = tail; tail = k == 9 ? 1 : 2; ntail(Z2, 1, -1, 1, nullptr, dtmp); tail = keep; }''')
rep('''printf("profile over %d steps (ntt, L = %zu words, batch %d): total''', '''printf("profile over %d steps (ntt%s, L = %zu words, batch %d): total''')
rep('''ms per candidate-step\\n", reps - 5, L, K, tot_ / (reps - 5), tot_ / (reps - 5) / K);
        for (int i = 0; i < NP; i++) printf("  %-40s %8.1f us  %5.1f%%\\n", names[i]''', '''ms per candidate-step\\n", reps - 5, tail2() ? ", the end in one kernel of 1024 threads" : tail ? ", the end in one kernel" : ", the end in three kernels", L, K, tot_ / (reps - 5), tot_ / (reps - 5) / K);
        for (int i = 0; i < NP; i++) printf("  %-40s %8.1f us  %5.1f%%\\n", names[i]''')
# options
rep('''cth = 512; long gecL = 1000, gecSpan = 500, inject = -1, stop = 0, sustain = 0;''', '''cth = 512, tail = 1, selftail = 0, smpad = 0; long gecL = 1000, gecSpan = 500, inject = -1, stop = 0, sustain = 0;''')
rep('''        else if (a == "--sustain" && i + 1 < argc) sustain = atol(argv[++i]);
''', '''        else if (a == "--sustain" && i + 1 < argc) sustain = atol(argv[++i]);
        else if (a == "--tail" && i + 1 < argc) tail = atoi(argv[++i]);
        else if (a == "--smpad" && i + 1 < argc) smpad = atoi(argv[++i]);
        else if (a == "--selftest-tail") selftail = 1;
''')
rep('''g.cth = cth; g.sustain = sustain; g.init(Ns, W, dev, npass); g.nograph = nograph;''', '''g.cth = cth; g.tail = tail; g.smpad = smpad; g.sustain = sustain; g.init(Ns, W, dev, npass); g.nograph = nograph;''')
rep('''    if (selfntt) { if (!ntt) {''', '''    if (selftail) { if (!ntt) { fprintf(stderr, "--selftest-tail wants --ntt\\n"); return 2; } return g.selftest_tail() ? 3 : 0; }
    if (selfntt) { if (!ntt) {''')
rep('''[--cthreads 256|512] [--sustain S] [--out res.txt]''', '''[--cthreads 256|512] [--tail 0|1|2] [--smpad BYTES] [--selftest-tail] [--sustain S] [--out res.txt]''')
rep('''g.ntt ? "ntt" : g.fused ? "fused" : "cufft", prp[c] == 2''', '''g.ntt ? (g.tail2() ? "ntt_t2" : g.tail ? "ntt_t1" : "ntt") : g.fused ? "fused" : "cufft", prp[c] == 2''')

rep('''    if (cth != 256 && cth != 512) { fprintf(stderr, "--cthreads is 256 or 512\\n"); return 2; }
''', '''    if (cth != 256 && cth != 512) { fprintf(stderr, "--cthreads is 256 or 512\\n"); return 2; }
    if (tail < 0 || tail > 2) { fprintf(stderr, "--tail is 0 (three kernels), 1 (one kernel) or 2 (one kernel of 1024 threads)\\n"); return 2; }
    if (smpad < 0 || smpad > 68000) { fprintf(stderr, "--smpad is 0 to 68000 bytes\\n"); return 2; }
''')
rep('''//   --batch K: with ONE number given, run K copies of it (timing and --profile)
''', '''//   --batch K: with ONE number given, run K copies of it (timing and --profile)
//   --tail 0|1|2 (with --ntt): the end of a product in three kernels, in one kernel of 512 threads (default), or in one
//       kernel of 1024 threads (L = 65536 words; other sizes run 1);  --selftest-tail: that one kernel against the three
//   --smpad BYTES (with --ntt): the three transform kernels are launched with BYTES of shared memory they do not use, so
//       that fewer blocks fit a multiprocessor (for measuring what a multiprocessor gets done with fewer blocks on it)
''')
rep('''kern=<cufft|fused|ntt> verdict=''', '''kern=<cufft|fused|ntt|ntt_t1|ntt_t2> verdict=''')
open("giant_prp.cu", "w").write(src)
print("giant_prp.cu written:", len(src), "bytes,", src.count("\n"), "lines")
