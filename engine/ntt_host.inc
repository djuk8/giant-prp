    // ---- the integer kernel (--ntt): launches, tables, self-tests
    size_t nbc() const { return (size_t)K * 3 * (fm / 32); }              // blocks of a transform kernel: one prime, 32 columns or 32 rows
    size_t nbc1() const { return (size_t)3 * (fm / 32); }                 // the same for candidate 0 alone
    void nfwd(const double *x, unsigned *z, int neg, size_t nb = 0) { LAUNCHD(n_fwd, nb ? nb : nbc(), cth, smpad, (z, (const int *)x, neg, np, dtg, neg ? dttn : dttc, dtmf, flg)); }
    void nmid1(unsigned *A, const unsigned *B, const unsigned *M, const unsigned *Cc, int mode, const unsigned *Co = nullptr, size_t nb = 0) { LAUNCHD(n_mid, nb ? nb : nbc(), cth, smpad, (A, B, M, Cc, Co, mode, np, dtmf, dtmi, flg)); }
    // the middle of a product; the operands B and M are first put through the second pass forward, in place (mode 6).
    // Co: Cc is one table for the whole batch and Co the number of each candidate that goes on top of it (see n_mid).
    void nmid(unsigned *A, unsigned *B, unsigned *M, const unsigned *Cc, int mode, const unsigned *Co = nullptr) {
        if (mode == 1 || mode == 4) nmid1(B, nullptr, nullptr, nullptr, 6);
        if (mode == 3 || mode == 4) nmid1(M, nullptr, nullptr, nullptr, 6);
        nmid1(A, B, M, Cc, mode, Co); }
    // The table of N for the product m N. shN: every candidate is N[0] + d with |d| < 2^31 (a window: N = M + j). Then the
    // table is the spectrum of N[0] alone and dNoff[3 c + i] = d_c R / L mod p_i (R = 2^32: the Montgomery form of d / L).
    unsigned noff(long long d, int i) const { const long long p = (long long)np.p[i]; return (unsigned)((unsigned long long)(((d % p) + p) % p) * nrl[i] % (unsigned long long)p); }   // d R / L mod p_i, d of either sign
    void ntt_table_of_N(mpz_t *Nv) {
        mpz_t d; mpz_init(d); shN = 1; std::vector<unsigned> off(3 * (size_t)K, 0);
        for (int c = 0; c < K && shN; c++) { mpz_sub(d, Nv[c], Nv[0]); if (mpz_cmpabs_ui(d, 2147483647UL) > 0) { shN = 0; break; }
            for (int i = 0; i < 3; i++) off[3 * (size_t)c + i] = noff((long long)mpz_get_si(d), i); }
        mpz_clear(d);
        if (!shN) { nfwd(dtmp, zN, 0); nmid(zN, nullptr, nullptr, nullptr, 5); return; }              // unrelated numbers: a table per candidate, as before v1.3
        CK(cudaMemcpy(dNoff, off.data(), 3 * (size_t)K * 4, cudaMemcpyHostToDevice));
        nfwd(dtmp, zN, 0, nbc1()); nmid1(zN, nullptr, nullptr, nullptr, 5, nullptr, nbc1()); }
    void ninv1(unsigned *z, int neg) { LAUNCHD(n_inv, nbc(), cth, smpad, (z, neg, np, dtgi, neg ? dtin : dtic, dtmi, flg)); }                 // the last pass back, in place
    void ncrt(const unsigned *z) { LAUNCH(n_crt, blocks(tot), (z, dC96, lgL, tot, np)); }                                             // residues -> 96-bit coefficients
    void ninv(unsigned *z, int neg) { ninv1(z, neg); ncrt(z); }
    void nprop(long long sigma, int mul, const int *sc, double *out) { LAUNCH(n_prop, blocks(tot), (dC96, lgL, tot, sigma, sc, mul, dflag, (int *)out)); }
    // The end of a product: the residues that n_mid left -> the L words of the result, carried. tail = 1 (v1.4): one kernel,
    // ceil(m / 28) blocks a candidate with 98 KB of shared memory each; tail = 0: the three kernels of v1.3 (same words).
    size_t nbt() const { return (size_t)K * ((fm + 27) / 28); }
    bool tail2() const { return tail == 2 && fm == 256; }                                       // the kernel of 1024 threads is written for 256 x 256 words
    void ntail(unsigned *z, int neg, long long sigma, int mul, const int *sc, double *out) {
        if (!tail) { ninv(z, neg); nprop(sigma, mul, sc, out); return; }
        if (tail2()) LAUNCHD(n_tail2, nbt(), 1024, TAIL_WORDS * 4, (z, (int *)out, neg, sigma, sc, mul, dflag, np, dtgi, neg ? dtin : dtic, dtmi));
        else LAUNCHD(n_tail, nbt(), cth, TAIL_WORDS * 4, (z, (int *)out, neg, sigma, sc, mul, dflag, np, dtgi, neg ? dtin : dtic, dtmi, flg)); }
    // u = (the product modulo Q whose residues are in Z1, after n_mid), m = u * N'' mod Q
    void nquot() { ntail(Z1, 1, -1, 1, nullptr, du); nfwd(du, Z1, 1); nmid(Z1, nullptr, nullptr, zNpp, 2); ntail(Z1, 1, -1, 1, nullptr, dm); }
    // out = mul [* sc[c]] * (a b + m N mod 2^h - 1), m in dm (b = nullptr: a^2)
    void ncyc(const double *a, const double *b, int mul, const int *sc, double *out) {
        nfwd(dm, Z3, 0); nfwd(a, Z1, 0); if (b) nfwd(b, Z2, 0);
        nmid(Z1, b ? Z2 : nullptr, Z3, zN, b ? 4 : 3, shN ? dNoff : nullptr); ntail(Z1, 0, 1, mul, sc, out); }
    static unsigned long long pw(unsigned long long b, unsigned long long e, unsigned long long p) { unsigned long long r = 1; b %= p; for (; e; e >>= 1) { if (e & 1) r = r * b % p; b = b * b % p; } return r; }
    void ntt_setup() {
        const unsigned PR[3] = {1073479681u, 1068236801u, 1062469633u}, m = fm; const size_t L2 = 2 * L;
        std::vector<unsigned> tw(L2), tf(3 * 128, 0), ti(3 * 128, 0), tg(3 * (size_t)m), tgi(3 * (size_t)m), ttn(3 * L), ttc(3 * L), tin(3 * L), tic(3 * L), r(m);
        for (unsigned i = 0; i < m; i++) { unsigned v = 0; for (int j = 0; j < flg; j++) if (i >> j & 1) v |= 1u << (flg - 1 - j); r[i] = v; }
        for (int i = 0; i < 3; i++) { const unsigned long long p = PR[i], R = (1ULL << 32) % p;
            mpz_t z; mpz_init_set_ui(z, PR[i]); int isp = mpz_probab_prime_p(z, 30); mpz_clear(z);
            unsigned long long psi = 0; for (unsigned long long x = 2; x < 200 && !psi; x++) { unsigned long long y = pw(x, (p - 1) / L2, p); if (pw(y, L, p) == p - 1) psi = y; }   // order exactly 2 L
            if (!isp || p >= (1u << 30) || 3 * p < (1ULL << 31) || (p - 1) % L2 || !psi) { fprintf(stderr, "ntt: the prime %u does not serve\n", PR[i]); exit(2); }
            unsigned inv = 1; for (int k = 0; k < 5; k++) inv *= 2u - PR[i] * inv;                                   // 1 / p mod 2^32 (Newton, the bits double)
            np.p[i] = PR[i]; np.ni[i] = 0u - inv; np.cs[i] = (unsigned)(R * R % p * pw(L % p, p - 2, p) % p); nrl[i] = R * pw(L % p, p - 2, p) % p;
            unsigned long long v = R; for (size_t e = 0; e < L2; e++) { tw[e] = (unsigned)v; v = v * psi % p; }             // psi^e, e < 2 L (host only)
            for (unsigned a = 0; a < m; a++) { tg[i * (size_t)m + a] = tw[(size_t)a * m]; tgi[i * (size_t)m + a] = tw[(L2 - (size_t)a * m) & (L2 - 1)];     // psi^(a m) and its inverse
                for (unsigned b = 0; b < m; b++) { const size_t q = i * L + (size_t)a * m + b, en = (size_t)b * (2 * r[a] + 1), ec = (size_t)b * (2 * r[a]);     // the twist of the two-pass split, laid out like the data
                    ttn[q] = tw[en]; ttc[q] = tw[ec]; tin[q] = tw[(L2 - en) & (L2 - 1)]; tic[q] = tw[(L2 - ec) & (L2 - 1)]; } }
            const unsigned long long wm = pw(psi, 2 * (unsigned long long)m, p), wi = pw(wm, p - 2, p); unsigned long long a = R, b = R;   // the m-th root of the passes, and its inverse
            for (unsigned k = 0; k < m / 2; k++) { tf[i * 128 + k] = (unsigned)a; ti[i * 128 + k] = (unsigned)b; a = a * wm % p; b = b * wi % p; } }
        const unsigned long long p0 = PR[0], p1 = PR[1], p2 = PR[2];
        np.c01 = (unsigned)(pw(p0, p1 - 2, p1) * ((1ULL << 32) % p1) % p1); np.c02 = (unsigned)(pw(p0, p2 - 2, p2) * ((1ULL << 32) % p2) % p2); np.c12 = (unsigned)(pw(p1, p2 - 2, p2) * ((1ULL << 32) % p2) % p2);
        np.pp = p0 * p1; mpz_t P, T; mpz_init_set_ui(P, PR[0]); mpz_mul_ui(P, P, PR[1]); mpz_mul_ui(P, P, PR[2]); mpz_init(T);
        np.Plo = mpz_get_ui(P); mpz_tdiv_q_2exp(T, P, 64); np.Phi = (unsigned)mpz_get_ui(T);
        mpz_add_ui(T, P, 1); mpz_tdiv_q_2exp(T, T, 1); np.Hlo = mpz_get_ui(T); mpz_tdiv_q_2exp(T, T, 64); np.Hhi = (unsigned)mpz_get_ui(T); mpz_clear(P); mpz_clear(T);
        { unsigned **d[8] = {&dtmf, &dtmi, &dtg, &dtgi, &dttn, &dttc, &dtin, &dtic}; std::vector<unsigned> *s[8] = {&tf, &ti, &tg, &tgi, &ttn, &ttc, &tin, &tic};
          for (int i = 0; i < 8; i++) { CK(cudaMalloc(d[i], s[i]->size() * 4)); CK(cudaMemcpy(*d[i], s[i]->data(), s[i]->size() * 4, cudaMemcpyHostToDevice)); } }
        { unsigned **g[5] = {&Z1, &Z2, &Z3, &zNpp, &zN}; for (int i = 0; i < 5; i++) { CK(cudaMalloc(g[i], 3 * tot * 4)); CK(cudaMemset(*g[i], 0, 3 * tot * 4)); } }
        CK(cudaMalloc(&dC96, 3 * tot * 4)); CK(cudaMemset(dC96, 0, 3 * tot * 4));
        CK(cudaMalloc(&dNoff, 3 * (size_t)K * 4)); CK(cudaMemset(dNoff, 0, 3 * (size_t)K * 4));
        if (tail == 2 && !tail2()) fprintf(stderr, "note: the kernel of --tail 2 is written for L = 65536 words; this size (%zu words) runs --tail 1\n", L);
#ifndef CPU_TEST
        CK(cudaFuncSetAttribute(n_tail, cudaFuncAttributeMaxDynamicSharedMemorySize, TAIL_WORDS * 4));       // a block of n_tail asks for 99,840 bytes of shared memory (the default limit is 48 KB)
        CK(cudaFuncSetAttribute(n_tail2, cudaFuncAttributeMaxDynamicSharedMemorySize, TAIL_WORDS * 4));
        if (smpad) { CK(cudaFuncSetAttribute(n_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, smpad)); CK(cudaFuncSetAttribute(n_mid, cudaFuncAttributeMaxDynamicSharedMemorySize, smpad)); CK(cudaFuncSetAttribute(n_inv, cudaFuncAttributeMaxDynamicSharedMemorySize, smpad)); }
        if (tail) {                                                       // a trial launch on the empty arrays: a block the card cannot hold (threads x registers, shared memory) is refused here, with a line that says so, and not inside a graph
            ntail(Z1, 0, 1, 1, nullptr, dtmp); const cudaError_t e1 = cudaGetLastError(), e2 = cudaStreamSynchronize(strm);
            if (e1 != cudaSuccess || e2 != cudaSuccess) { fprintf(stderr, "ntt: this card does not take the kernel of --tail %d as it was built (%s). Run with --tail %d.\n", tail, cudaGetErrorString(e1 != cudaSuccess ? e1 : e2), tail2() ? 1 : 0); exit(8); }
        }
#endif
    }
    // --selftest-tail: the end of a product in one kernel (n_tail) against the three kernels it replaces (n_inv, n_crt,
    // n_prop): the same residues into both, every word and every flag compared. Residues of real products (x x and x v;
    // candidate 0 = all words -2^31, the largest coefficients there can be) on both rings, with scale 1, scale 2 and a
    // scale per candidate; then residues that are plain random numbers below p, whose coefficients are as large as P / 2
    // far above anything a product gives; and last a product built so that carries CANNOT be placed: the words 2^30, 2^30,
    // 2^30 - 1, 2^30, 2^30 - 1, ... times the number 2^32 + 1 give the coefficient 2^31 followed by six of 2^31 - 1, a
    // carry that has to run through more words at the very edge than the three rounds reach. Such runs are put where a
    // block of n_tail ends, where a row ends and at the seam of the ring, in candidate 1 only: both ways must raise the
    // same number of flags, for that candidate and no other.
    int selftest_tail() {
        int bad = 0; uint64_t st = 0x13198A2E03707344ULL; std::vector<int> h[2]; double *dev[2] = {dx, du}; std::vector<int> scv(K); std::vector<unsigned> hz(3 * tot);
        for (int q = 0; q < 2; q++) { h[q].resize(tot); for (int c = 0; c < K; c++) for (size_t i = 0; i < L; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; h[q][(size_t)c * L + i] = c == 0 ? (int)0x80000000u : (int)(unsigned)(st >> 21); }
            CK(cudaMemcpy(dev[q], h[q].data(), tot * 4, cudaMemcpyHostToDevice)); }
        for (int c = 0; c < K; c++) scv[c] = (c % 3 == 1) ? 2 : 1; CK(cudaMemcpy(dscm, scv.data(), 4 * (size_t)K, cudaMemcpyHostToDevice));
        std::vector<int> oa(tot), ob(tot), fa(K), fb(K); const int keep = tail ? tail : 1;                    // the way that --tail names (1 when it names none)
        std::vector<int> gx(tot, 0), gy(tot, 0);                                    // the product whose carries cannot be placed
        for (int c = 0; c < K; c++) gy[(size_t)c * L] = gy[(size_t)c * L + 1] = 1;
        if (K > 1) { const size_t at[6] = {28, fm, 5 * (size_t)fm + 56, L - 1, 1, 3 * (size_t)fm + 3};       // the fourth word of each run sits here
            for (int q = 0; q < 6; q++) { const size_t i0 = (at[q] + L - 4) % L; gx[L + (i0 + L - 1) % L] = 1 << 30;
                for (int u = 0; u <= 6; u++) gx[L + (i0 + u) % L] = (u & 1) ? (1 << 30) - 1 : 1 << 30; } }
        for (int neg = 1; neg >= 0; neg--) for (int kind = 0; kind < 4; kind++) for (int var = 0; var < 3; var++) {
            if (kind >= 2 && var) continue;
            if (kind == 3) { CK(cudaMemcpy(dm, gx.data(), tot * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dtmp, gy.data(), tot * 4, cudaMemcpyHostToDevice));
                nfwd(dm, Z1, neg); nfwd(dtmp, Z2, neg); nmid(Z1, Z2, nullptr, nullptr, 1); CK(cudaStreamSynchronize(strm)); }
            else if (kind < 2) { nfwd(dx, Z1, neg); if (kind == 1) nfwd(du, Z2, neg); nmid(Z1, kind == 1 ? Z2 : nullptr, nullptr, nullptr, kind); CK(cudaStreamSynchronize(strm)); }
            else { for (size_t i = 0; i < 3 * tot; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; hz[i] = (unsigned)((st >> 11) % np.p[(i / L) % 3]); } CK(cudaMemcpy(Z1, hz.data(), 3 * tot * 4, cudaMemcpyHostToDevice)); }
            CK(cudaMemcpy(Z3, Z1, 3 * tot * 4, cudaMemcpyDeviceToDevice));                               // the three kernels work in place, the one kernel only reads
            const long long sg = neg ? -1 : 1; const int mul = var == 1 ? 2 : 1; const int *sc = var == 2 ? (const int *)dscm : nullptr;
            CK(cudaMemset(dflag, 0, 4 * (size_t)K)); tail = 0; ntail(Z1, neg, sg, mul, sc, dA); CK(cudaStreamSynchronize(strm));
            CK(cudaMemcpy(oa.data(), dA, tot * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(fa.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
            size_t diff = 0; long nf = 0, nf1 = K > 1 ? fa[1] : 0; int fdiff = 0; for (int c = 0; c < K; c++) nf += fa[c];
            CK(cudaMemset(dflag, 0, 4 * (size_t)K)); tail = keep; ntail(Z3, neg, sg, mul, sc, dfa); CK(cudaStreamSynchronize(strm));
            CK(cudaMemcpy(ob.data(), dfa, tot * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(fb.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < tot; i++) diff += oa[i] != ob[i];
            for (int c = 0; c < K; c++) fdiff += fa[c] != fb[c];
            const int wrong = diff || fdiff || (kind < 2 && nf) || (kind == 3 && K > 1 && (nf1 == 0 || nf != nf1)); if (wrong) bad++;
            printf("selftest tail: modulo 2^h %s 1, %-34s %-22s %s  (%zu of %zu words differ; flags %s, %ld raised)\n", neg ? "+" : "-", kind == 0 ? "the residues of x x," : kind == 1 ? "the residues of x v," : kind == 2 ? "random residues (huge carries)," : "carries that cannot be placed,",
                   var == 0 ? "scale 1" : var == 1 ? "scale 2" : "a scale per candidate", wrong ? "FAIL" : "PASS", diff, tot, fdiff ? "DIFFER" : "equal", nf);
        }
        tail = keep; CK(cudaMemset(dflag, 0, 4 * (size_t)K));
        printf("SELFTEST TAIL: %s (m = %u, L = %zu words of 32 bits, batch %d: the one kernel of %d threads, %zu blocks, against the three kernels)\n", bad ? "FAIL" : "PASS", fm, L, K, tail2() ? 1024 : cth, nbt()); return bad;
    }
    struct I128 { unsigned long long lo; long long hi; };
    static I128 add128(I128 a, I128 b) { I128 r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo ? 1 : 0); return r; }
    static I128 sub128(I128 a, I128 b) { I128 r; r.lo = a.lo - b.lo; r.hi = a.hi - b.hi - (a.lo < b.lo ? 1 : 0); return r; }
    // the 2 L sums out[k] = sum of a[i] b[k - i] of two rows of L signed words, exactly, through ONE product of GMP:
    // 128 bits a coefficient, and 2^126 added to every coefficient so that all are positive and none borrows from the next
    void kron(const int *a, const int *b, std::vector<I128> &out) {
        mpz_t A, B, T; mpz_init(A); mpz_init(B); mpz_init(T); std::vector<unsigned long long> pz(2 * L), ng(2 * L);
        for (int w = 0; w < 2; w++) { const int *v = w ? b : a; std::fill(pz.begin(), pz.end(), 0ULL); std::fill(ng.begin(), ng.end(), 0ULL);
            for (size_t j = 0; j < L; j++) { if (v[j] >= 0) pz[2 * j] = (unsigned long long)v[j]; else ng[2 * j] = (unsigned long long)(-(long long)v[j]); }
            mpz_import(w ? B : A, 2 * L, -1, 8, 0, 0, pz.data()); mpz_import(T, 2 * L, -1, 8, 0, 0, ng.data()); mpz_sub(w ? B : A, w ? B : A, T); }
        mpz_mul(T, A, B);
        std::vector<unsigned long long> of(4 * L, 0ULL), wd(4 * L + 2, 0ULL); for (size_t k = 0; k < 2 * L; k++) of[2 * k + 1] = 1ULL << 62;
        mpz_import(A, 4 * L, -1, 8, 0, 0, of.data()); mpz_add(T, T, A); size_t cnt = 0; mpz_export(wd.data(), &cnt, -1, 8, 0, 0, T);
        if (mpz_sgn(T) <= 0 || cnt > 4 * L) { fprintf(stderr, "kron: unexpected size\n"); exit(2); }
        out.resize(2 * L); for (size_t k = 0; k < 2 * L; k++) { out[k].lo = wd[2 * k]; out[k].hi = (long long)(wd[2 * k + 1] - (1ULL << 62)); }
        mpz_clear(A); mpz_clear(B); mpz_clear(T);
    }
    // --selftest-ntt: every coefficient of every kind of product the kernel makes, against GMP. Candidate 0 = all words
    // -2^31 (the largest coefficients there can be), the others random 32-bit words. For both rings (modulo 2^h + 1 and
    // 2^h - 1): x x, x v, x y with y as a constant spectrum, x x + w y, x v + w y, and (v1.3) the last two with ONE table
    // for the whole batch: x x + w (y0 + d) and x v + w (y0 + d), y0 = the y of candidate 0, d = a number per candidate
    // (the largest, the smallest, zero; then one for each prime whose number on top of the table is within p / 1024 of p, so
    // that the sum of table and number goes as high as it can; then random ones).
    int selftest_ntt() {
        int bad = 0; uint64_t st = 0x243F6A8885A308D3ULL; std::vector<int> h[4]; double *dev[4] = {dx, du, dm, dtmp};      // x, v, w, y
        for (int q = 0; q < 4; q++) { h[q].resize(tot); for (int c = 0; c < K; c++) for (size_t i = 0; i < L; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; h[q][(size_t)c * L + i] = c == 0 ? (int)0x80000000u : (int)(unsigned)(st >> 21); }
            CK(cudaMemcpy(dev[q], h[q].data(), tot * 4, cudaMemcpyHostToDevice)); }
        const char *names[7] = {"x x", "x v", "x y (y a constant spectrum)", "x x + w y", "x v + w y", "x x + w (y0 + d), one table", "x v + w (y0 + d), one table"}; std::vector<unsigned> o(3 * tot); double big = 0;
        std::vector<std::vector<I128>> ref[5]; for (int q = 0; q < 5; q++) ref[q].resize(K);
        std::vector<long long> dsel(K); std::vector<unsigned> off(3 * (size_t)K);
        for (int c = 0; c < K; c++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; dsel[c] = c == 0 ? 2147483647LL : c == 1 ? -2147483647LL : c == 2 ? 0 : (long long)(int)(unsigned)(st >> 23);
            if (dsel[c] == -2147483648LL) dsel[c] = 5;
            if (c >= 3 && c <= 5) { long long d = 1000003LL * (c - 2); while (noff(d, c - 3) < np.p[c - 3] - np.p[c - 3] / 1024) d++; dsel[c] = d; }
            for (int i = 0; i < 3; i++) off[3 * (size_t)c + i] = noff(dsel[c], i); }
        CK(cudaMemcpy(dNoff, off.data(), 3 * (size_t)K * 4, cudaMemcpyHostToDevice));
        for (int c = 0; c < K; c++) { const size_t f = (size_t)c * L; kron(h[0].data() + f, h[0].data() + f, ref[0][c]); kron(h[0].data() + f, h[1].data() + f, ref[1][c]); kron(h[0].data() + f, h[3].data() + f, ref[2][c]); kron(h[2].data() + f, h[3].data() + f, ref[3][c]); kron(h[2].data() + f, h[3].data(), ref[4][c]); }
        for (int neg = 1; neg >= 0; neg--) {
            nfwd(dtmp, zNpp, neg); nmid(zNpp, nullptr, nullptr, nullptr, 5);
            CK(cudaMemset(zN, 0, 3 * tot * 4)); nfwd(dtmp, zN, neg, nbc1()); nmid1(zN, nullptr, nullptr, nullptr, 5, nullptr, nbc1());       // the one table: candidate 0 only, the rest of the array stays zero
            for (int tst = 0; tst < 7; tst++) { const int mode = tst < 5 ? tst : tst - 2, one = tst >= 5;
                nfwd(dx, Z1, neg); if (mode == 1 || mode == 4) nfwd(du, Z2, neg); if (mode >= 3) nfwd(dm, Z3, neg);
                nmid(Z1, (mode == 1 || mode == 4) ? Z2 : nullptr, mode >= 3 ? Z3 : nullptr, one ? zN : mode >= 2 ? zNpp : nullptr, mode, one ? dNoff : nullptr); ninv(Z1, neg);
                CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(o.data(), dC96, 3 * tot * 4, cudaMemcpyDeviceToHost)); size_t diff = 0;
                for (int c = 0; c < K; c++) for (size_t k = 0; k < L; k++) {
                    const std::vector<I128> &r1 = mode == 0 || mode == 3 ? ref[0][c] : mode == 1 || mode == 4 ? ref[1][c] : ref[2][c];
                    I128 w = neg ? sub128(r1[k], r1[k + L]) : add128(r1[k], r1[k + L]);
                    if (mode >= 3) { const std::vector<I128> &r2 = one ? ref[4][c] : ref[3][c]; w = add128(w, neg ? sub128(r2[k], r2[k + L]) : add128(r2[k], r2[k + L])); }
                    if (one) { const long long e = dsel[c] * (long long)h[2][(size_t)c * L + k]; I128 ee; ee.lo = (unsigned long long)e; ee.hi = e < 0 ? -1 : 0; w = add128(w, ee); }   // d_c times word k of w
                    const unsigned *q = o.data() + 3 * ((size_t)c * L + k); I128 g; g.lo = ((unsigned long long)q[1] << 32) | q[0]; g.hi = (long long)(int)q[2];
                    if (g.lo != w.lo || g.hi != w.hi) diff++;
                    double mag = fabs((double)w.hi * 18446744073709551616.0 + (double)w.lo); if (mag > big) big = mag; }
                if (diff) bad++;
                printf("selftest ntt: modulo 2^h %s 1, %-28s %s  (%zu of %zu coefficients differ from GMP)\n", neg ? "+" : "-", names[tst], diff ? "FAIL" : "PASS", diff, tot);
            }
        }
        printf("SELFTEST NTT: %s (m = %u, L = %zu words of 32 bits, batch %d; largest coefficient 2^%.2f, P / 2 = 2^88.98)\n", bad ? "FAIL" : "PASS", fm, L, K, log2(big)); return bad;
    }
    // signed 96-bit coefficients (three words each) -> the number sum of C[j] 2^(32 j), linear time
    void c96_to_mpz(const unsigned *h, mpz_t out, mpz_t tmp) {
        std::vector<uint32_t> a(L), b(L), cp(L, 0), cn(L, 0);
        for (size_t i = 0; i < L; i++) { a[i] = h[3 * i]; b[i] = h[3 * i + 1]; int t = (int)h[3 * i + 2]; if (t >= 0) cp[i] = (uint32_t)t; else cn[i] = (uint32_t)(-(long long)t); }
        mpz_import(out, L, -1, 4, 0, 0, cp.data()); mpz_import(tmp, L, -1, 4, 0, 0, cn.data()); mpz_sub(out, out, tmp); mpz_mul_2exp(out, out, 32);
        mpz_import(tmp, L, -1, 4, 0, 0, b.data()); mpz_add(out, out, tmp); mpz_mul_2exp(out, out, 32); mpz_import(tmp, L, -1, 4, 0, 0, a.data()); mpz_add(out, out, tmp);
    }
    // --selftest-carry with --ntt: the carry kernel alone against GMP, random coefficients below 2^81, both rings, scale 1,
    // scale 2 and a scale per candidate. Then the guard: a carry that runs through words at the very edge cannot be stored
    // in int32 words, and the flag of that candidate must come up.
    int selftest_carry_ntt() {
        int bad = 0; mpz_t want, got, mod, tmp; mpz_init(want); mpz_init(got); mpz_init(mod); mpz_init(tmp); uint64_t st = 0x9E3779B97F4A7C15ULL;
        std::vector<unsigned> h(3 * tot); std::vector<int> o(tot), un(K), scv(K); for (int c = 0; c < K; c++) scv[c] = 1 + (c & 1);
        for (int sg = 1; sg >= -1; sg -= 2) for (int var = 0; var < 3; var++) {
            for (size_t i = 0; i < tot; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; uint64_t lo = st; st ^= st << 13; st ^= st >> 7; st ^= st << 17; int hi = (int)(st >> 46) - (1 << 17);
                h[3 * i] = (unsigned)lo; h[3 * i + 1] = (unsigned)(lo >> 32); h[3 * i + 2] = (unsigned)hi; }
            CK(cudaMemcpy(dC96, h.data(), 3 * tot * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(dflag, 0, 4 * (size_t)K)); CK(cudaMemcpy(dscm, scv.data(), 4 * (size_t)K, cudaMemcpyHostToDevice));
            nprop((long long)sg, var == 1 ? 2 : 1, var == 2 ? (const int *)dscm : nullptr, dtmp); CK(cudaStreamSynchronize(strm));
            CK(cudaMemcpy(o.data(), dtmp, tot * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(un.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
            mpz_ui_pow_ui(mod, 2, hbits); if (sg > 0) mpz_sub_ui(mod, mod, 1); else mpz_add_ui(mod, mod, 1);
            for (int c = 0; c < K; c++) { const int f = var == 0 ? 1 : var == 1 ? 2 : scv[c];
                c96_to_mpz(h.data() + 3 * (size_t)c * L, want, tmp); mpz_mul_ui(want, want, (unsigned long)f); ints_to_mpz(o.data() + (size_t)c * L, got, tmp); mpz_sub(want, want, got);
                int exact = mpz_divisible_p(want, mod) != 0, ok = exact && un[c] == 0; if (!ok) bad++;
                if (!ok || c < 2) printf("selftest carry: seam %+d %s candidate %d %s  exact=%d flag=%d\n", sg, var == 0 ? "scale 1" : var == 1 ? "scale 2" : "scale per candidate", c, ok ? "PASS" : "FAIL", exact, un[c]); }
        }
        // the number of rounds: a carry through THREE words at the edge is still placed, exactly and with the flag down
        // (pattern 0: words 0 .. 3 of the ring modulo 2^h - 1; pattern 1: words L-2 .. 1 across the seam of the ring modulo 2^h + 1)
        for (int pat = 0; pat < 2; pat++) {
            auto put = [&](size_t i, long long v) { h[3 * i] = (unsigned)(unsigned long long)v; h[3 * i + 1] = (unsigned)((unsigned long long)v >> 32); h[3 * i + 2] = v < 0 ? 0xFFFFFFFFu : 0u; };
            for (size_t i = 0; i < L; i++) put(i, 0);
            if (pat == 0) { put(0, 1LL << 32); put(1, 2147483647LL); put(2, 2147483647LL); put(3, 2147483647LL); }
            else { put(L - 2, 1LL << 32); put(L - 1, 2147483647LL); put(0, -2147483648LL); put(1, -2147483648LL); }
            const int sg = pat == 0 ? 1 : -1;
            CK(cudaMemcpy(dC96, h.data(), 3 * tot * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(dflag, 0, 4 * (size_t)K));
            nprop((long long)sg, 1, nullptr, dtmp); CK(cudaStreamSynchronize(strm));
            CK(cudaMemcpy(o.data(), dtmp, tot * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(un.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
            mpz_ui_pow_ui(mod, 2, hbits); if (sg > 0) mpz_sub_ui(mod, mod, 1); else mpz_add_ui(mod, mod, 1);
            c96_to_mpz(h.data(), want, tmp); ints_to_mpz(o.data(), got, tmp); mpz_sub(want, want, got);
            int exact = mpz_divisible_p(want, mod) != 0, ok = exact && un[0] == 0; if (!ok) bad++;
            printf("selftest carry: a carry through three words at the edge%s: %s  exact=%d flag=%d\n", pat ? ", across the seam" : "", ok ? "PASS" : "FAIL", exact, un[0]);
        }
        for (size_t i = 0; i < 3 * tot; i++) h[i] = 0;
        for (size_t i = 0; i < L; i++) { h[3 * i] = i == 0 ? 0x80000000u : 0x7FFFFFFFu; h[3 * i + 1] = 0; h[3 * i + 2] = 0; }                // candidate 0: one carry through ALL words at the edge
        CK(cudaMemcpy(dC96, h.data(), 3 * tot * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(dflag, 0, 4 * (size_t)K));
        nprop(1, 1, nullptr, dtmp); CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(un.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
        int teeth = un[0] > 0; for (int c = 1; c < K; c++) if (un[c]) teeth = 0; if (!teeth) bad++;
        printf("selftest carry: the guard (a carry through words at the edge must raise the flag of candidate 0 only): %s  flag=%d\n", teeth ? "PASS" : "FAIL", un[0]);
        printf("SELFTEST CARRY: %s (ntt, L = %zu words of 32 bits, batch %d, both seams, scale 1, 2 and per candidate)\n", bad ? "FAIL" : "PASS", L, K);
        CK(cudaMemset(dflag, 0, 4 * (size_t)K)); mpz_clear(want); mpz_clear(got); mpz_clear(mod); mpz_clear(tmp); return bad;
    }
