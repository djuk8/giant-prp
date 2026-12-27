// ---- the integer kernel (--ntt, v1.4). Residues sit in [candidate][prime][L] as unsigned, lazily reduced. All tables are
// in Montgomery form (x * 2^32 mod p), so mmul(value, table entry) is the plain product. p < 2^30, so sums below 4p fit.
// Written so that nothing depends on what the compiler unrolls: no local arrays, and the parameter structure is never
// indexed with a run-time index (the three primes are read into registers once: P3, N3 select among them).
struct NttP { unsigned p[3], ni[3], cs[3], c01, c02, c12, Phi, Hhi; unsigned long long pp, Plo, Hlo; };   // the primes, -1/p mod 2^32, 2^64 / L mod p; Garner: 1/p0 mod p1, 1/p0 mod p2, 1/p1 mod p2 (Montgomery form), p0 p1; P = p0 p1 p2 and H = (P + 1) / 2 in 96 bits
__device__ static inline unsigned mmul(unsigned a, unsigned b, unsigned p, unsigned ni) {                    // a b / 2^32 mod p, in [0, 2p) whenever a b < 2^32 p
    unsigned long long t = (unsigned long long)a * b; unsigned m = (unsigned)t * ni; return (unsigned)((t + (unsigned long long)m * p) >> 32); }
__device__ static inline unsigned red2(unsigned v, unsigned q) { unsigned w = v - q; return w < v ? w : v; } // [0, 2q) -> [0, q): v - q wraps around above v when v < q
#define NTT_PRIMES const unsigned p0 = np.p[0], p1 = np.p[1], p2 = np.p[2], n0 = np.ni[0], n1 = np.ni[1], n2 = np.ni[2];
#define P3(r) ((r) == 0 ? p0 : (r) == 1 ? p1 : p2)
#define N3(r) ((r) == 0 ? n0 : (r) == 1 ? n1 : n2)
// A BLOCK OF EVERY TRANSFORM KERNEL IS 32 TRANSFORMS OF m POINTS SIDE BY SIDE (v1.2): one prime; in the column passes 32
// neighbouring columns, in the middle pass 32 rows. The lane of a thread (t & 31) is its transform, so the 32 threads of a
// group (warp) do the same butterflies on 32 transforms and touch 32 neighbouring words of shared memory.
// v1.1 did one stage per trip to shared memory, and its profile on an RTX 5090 said that two thirds of a butterfly was
// bookkeeping: of about 35 instructions, 3 multiplications and 9 additions are the arithmetic. Now a thread takes SIXTEEN
// points of its transform into registers and does four stages on them (32 butterflies) before it stores them: one trip for
// four stages. m = 256 is two such phases; for the smaller sizes (tests only) the stages left over are done in pairs
// as before. The last stage of a transform has the twiddle 1 and needs no multiplication.
// Butterflies. Forward (decimation in frequency): values in [0, 2p). Back (decimation in time): values in [0, 4p).
#define BFF(a, b, w) { const unsigned u_ = a, v_ = b; a = red2(u_ + v_, dp); b = mmul(u_ + dp - v_, w, p, ni); }
#define BFF1(a, b) { const unsigned u_ = a, v_ = b; a = red2(u_ + v_, dp); b = red2(u_ + dp - v_, dp); }
#define BFI(a, b, w) { const unsigned u_ = red2(a, dp), t_ = mmul(b, w, p, ni); a = u_ + t_; b = u_ + dp - t_; }
#define BFI1(a, b) { const unsigned u_ = red2(a, dp), t_ = red2(b, dp); a = u_ + t_; b = u_ + dp - t_; }
// Sixteen points x0 .. x15 at the positions b0 + k d of a transform: the four stages with the spans 8d, 4d, 2d, d.
// The twiddle of the pair (k, k + 8 >> s) in stage s is T[(e + k' M16) << s], k' = k mod (8 >> s), M16 = m / 16,
// e = (position of x0 within its span d) * m / (16 d). one: d = 1, the last stage has the twiddle 1.
#define LOAD16(SI, b0, d, l) unsigned x0 = s[SI((b0), l)], x1 = s[SI((b0) + (d), l)], x2 = s[SI((b0) + 2 * (d), l)], x3 = s[SI((b0) + 3 * (d), l)], x4 = s[SI((b0) + 4 * (d), l)], x5 = s[SI((b0) + 5 * (d), l)], x6 = s[SI((b0) + 6 * (d), l)], x7 = s[SI((b0) + 7 * (d), l)], x8 = s[SI((b0) + 8 * (d), l)], x9 = s[SI((b0) + 9 * (d), l)], x10 = s[SI((b0) + 10 * (d), l)], x11 = s[SI((b0) + 11 * (d), l)], x12 = s[SI((b0) + 12 * (d), l)], x13 = s[SI((b0) + 13 * (d), l)], x14 = s[SI((b0) + 14 * (d), l)], x15 = s[SI((b0) + 15 * (d), l)];
#define STORE16(SI, b0, d, l) s[SI((b0), l)] = x0; s[SI((b0) + (d), l)] = x1; s[SI((b0) + 2 * (d), l)] = x2; s[SI((b0) + 3 * (d), l)] = x3; s[SI((b0) + 4 * (d), l)] = x4; s[SI((b0) + 5 * (d), l)] = x5; s[SI((b0) + 6 * (d), l)] = x6; s[SI((b0) + 7 * (d), l)] = x7; s[SI((b0) + 8 * (d), l)] = x8; s[SI((b0) + 9 * (d), l)] = x9; s[SI((b0) + 10 * (d), l)] = x10; s[SI((b0) + 11 * (d), l)] = x11; s[SI((b0) + 12 * (d), l)] = x12; s[SI((b0) + 13 * (d), l)] = x13; s[SI((b0) + 14 * (d), l)] = x14; s[SI((b0) + 15 * (d), l)] = x15;
#define R16F(T, e, M16, one) { \
    { const unsigned a_ = T[(e)], b_ = T[(e + M16)], c_ = T[(e + 2 * M16)], d_ = T[(e + 3 * M16)], e_ = T[(e + 4 * M16)], f_ = T[(e + 5 * M16)], g_ = T[(e + 6 * M16)], h_ = T[(e + 7 * M16)]; BFF(x0, x8, a_) BFF(x1, x9, b_) BFF(x2, x10, c_) BFF(x3, x11, d_) BFF(x4, x12, e_) BFF(x5, x13, f_) BFF(x6, x14, g_) BFF(x7, x15, h_) } \
    { const unsigned a_ = T[2 * (e)], b_ = T[2 * (e + M16)], c_ = T[2 * (e + 2 * M16)], d_ = T[2 * (e + 3 * M16)]; BFF(x0, x4, a_) BFF(x1, x5, b_) BFF(x2, x6, c_) BFF(x3, x7, d_) BFF(x8, x12, a_) BFF(x9, x13, b_) BFF(x10, x14, c_) BFF(x11, x15, d_) } \
    { const unsigned a_ = T[4 * (e)], b_ = T[4 * (e + M16)]; BFF(x0, x2, a_) BFF(x1, x3, b_) BFF(x4, x6, a_) BFF(x5, x7, b_) BFF(x8, x10, a_) BFF(x9, x11, b_) BFF(x12, x14, a_) BFF(x13, x15, b_) } \
    if (one) { BFF1(x0, x1) BFF1(x2, x3) BFF1(x4, x5) BFF1(x6, x7) BFF1(x8, x9) BFF1(x10, x11) BFF1(x12, x13) BFF1(x14, x15) } else { const unsigned a_ = T[8 * (e)]; BFF(x0, x1, a_) BFF(x2, x3, a_) BFF(x4, x5, a_) BFF(x6, x7, a_) BFF(x8, x9, a_) BFF(x10, x11, a_) BFF(x12, x13, a_) BFF(x14, x15, a_) } }
#define R16I(T, e, M16, one) { \
    if (one) { BFI1(x0, x1) BFI1(x2, x3) BFI1(x4, x5) BFI1(x6, x7) BFI1(x8, x9) BFI1(x10, x11) BFI1(x12, x13) BFI1(x14, x15) } else { const unsigned a_ = T[8 * (e)]; BFI(x0, x1, a_) BFI(x2, x3, a_) BFI(x4, x5, a_) BFI(x6, x7, a_) BFI(x8, x9, a_) BFI(x10, x11, a_) BFI(x12, x13, a_) BFI(x14, x15, a_) } \
    { const unsigned a_ = T[4 * (e)], b_ = T[4 * (e + M16)]; BFI(x0, x2, a_) BFI(x1, x3, b_) BFI(x4, x6, a_) BFI(x5, x7, b_) BFI(x8, x10, a_) BFI(x9, x11, b_) BFI(x12, x14, a_) BFI(x13, x15, b_) } \
    { const unsigned a_ = T[2 * (e)], b_ = T[2 * (e + M16)], c_ = T[2 * (e + 2 * M16)], d_ = T[2 * (e + 3 * M16)]; BFI(x0, x4, a_) BFI(x1, x5, b_) BFI(x2, x6, c_) BFI(x3, x7, d_) BFI(x8, x12, a_) BFI(x9, x13, b_) BFI(x10, x14, c_) BFI(x11, x15, d_) } \
    { const unsigned a_ = T[(e)], b_ = T[(e + M16)], c_ = T[(e + 2 * M16)], d_ = T[(e + 3 * M16)], e_ = T[(e + 4 * M16)], f_ = T[(e + 5 * M16)], g_ = T[(e + 6 * M16)], h_ = T[(e + 7 * M16)]; BFI(x0, x8, a_) BFI(x1, x9, b_) BFI(x2, x10, c_) BFI(x3, x11, d_) BFI(x4, x12, e_) BFI(x5, x13, f_) BFI(x6, x14, g_) BFI(x7, x15, h_) } }
// All stages of the 32 transforms of a block, in shared memory s with the m/2 twiddles in sw. SI(pos, l): where point pos of
// transform l sits. Group gi of a phase: the points b0 + k d with b0 = (gi >> ld << ld + 4) + (gi & d - 1); a warp takes GW
// groups. Forward: the phases from the large spans down, then the lg mod 4 stages left over; back: the mirror image.
#define STRIP_FWD(SI) \
    for (int ph = 0; ph < lg / 4; ph++) { const int ld = lg - 4 * (ph + 1); const unsigned d = 1u << ld; \
        TFOR { const unsigned l = t & 31, w = t >> 5; \
            for (unsigned i = 0; i < GW; i++) { const unsigned gi = w * GW + i; if (gi < NG) { const unsigned j = gi & (d - 1), b0 = ((gi >> ld) << (ld + 4)) + j, e = j << (4 * ph); \
                LOAD16(SI, b0, d, l) R16F(sw, e, M16, ld == 0) STORE16(SI, b0, d, l) } } } TSYNC } \
    for (int st = 4 * (lg / 4); st < lg; st++) { const int ls = lg - 1 - st; const unsigned sp = 1u << ls; \
        TFOR { const unsigned l = t & 31, w = t >> 5; \
            for (unsigned i = 0; i < RP; i++) { const unsigned rp = w * RP + i, lo = ((rp >> ls) << (ls + 1)) + (rp & (sp - 1)), hi = lo + sp, wv = sw[(rp & (sp - 1)) << (lg - 1 - ls)]; \
                unsigned u = s[SI(lo, l)], v = s[SI(hi, l)]; BFF(u, v, wv) s[SI(lo, l)] = u; s[SI(hi, l)] = v; } } TSYNC }
#define STRIP_INV(SI) \
    for (int st = 0; st < lg % 4; st++) { const int ls = st; const unsigned sp = 1u << ls; \
        TFOR { const unsigned l = t & 31, w = t >> 5; \
            for (unsigned i = 0; i < RP; i++) { const unsigned rp = w * RP + i, lo = ((rp >> ls) << (ls + 1)) + (rp & (sp - 1)), hi = lo + sp, wv = sw[(rp & (sp - 1)) << (lg - 1 - ls)]; \
                unsigned u = s[SI(lo, l)], v = s[SI(hi, l)]; BFI(u, v, wv) s[SI(lo, l)] = u; s[SI(hi, l)] = v; } } TSYNC } \
    for (int ph = lg / 4 - 1; ph >= 0; ph--) { const int ld = lg - 4 * (ph + 1); const unsigned d = 1u << ld; \
        TFOR { const unsigned l = t & 31, w = t >> 5; \
            for (unsigned i = 0; i < GW; i++) { const unsigned gi = w * GW + i; if (gi < NG) { const unsigned j = gi & (d - 1), b0 = ((gi >> ld) << (ld + 4)) + j, e = j << (4 * ph); \
                LOAD16(SI, b0, d, l) R16I(sw, e, M16, ld == 0) STORE16(SI, b0, d, l) } } } TSYNC }
// Geometry of a block: 256 or 512 threads (--cthreads), NW warps; a warp takes RW of the m loads of 32 words, RP of the
// m / 2 pairs of a left-over stage and GW of the NG = m / 16 groups of a phase.
#define STRIP_HEAD SHARED unsigned s[8192]; SHARED unsigned sw[128]; TDECL NTT_PRIMES \
    const unsigned m = 1u << lg, nb = m >> 5, lw = blockDim.x == 512 ? 4 : 3, NW = 1u << lw, RW = m >> lw, RP = m >> (lw + 1), NG = m >> 4, GW = NG > NW ? NG >> lw : 1, M16 = m >> 4, \
        g = blockIdx.x % nb, pi = (blockIdx.x / nb) % 3, p = P3(pi), ni = N3(pi), dp = 2 * p; \
    const size_t L = (size_t)m * m, c = blockIdx.x / (3 * nb);
#define SCOL(pos, l) (32 * (pos) + (l))
#define SROW(pos, l) (32 * (pos) + (((l) + (pos)) & 31))
// First pass of a transform, down the columns: a block is 32 neighbouring columns b0 .. b0 + 31 and all m rows, word (row a,
// column b0 + l) in s[32 a + l]; every load and store of a warp is 32 neighbouring words (v1.1: the measured price of the
// other way was 10 ps a word against 0.25). Gather the words (word a m + b sits at row a, column b), reduce them modulo
// the prime, [times psi^(a m) = tg[a] for a product modulo 2^h + 1], transform, multiply row position a of column b by
// tt[a m + b] = psi^(b (2 rev(a) + neg)) (the twist of the two-pass split; rev(a) is the output index that sits at row a).
// neg = 1: the transform at the odd powers of psi (a product modulo 2^h + 1); neg = 0: at the even powers (modulo 2^h - 1).
__global__ void n_fwd(unsigned *z, const int *x, int neg, NttP np, const unsigned *tg, const unsigned *tt, const unsigned *tm, int lg) {
    STRIP_HEAD
    const size_t off = (c * 3 + pi) * L + 32 * g; const int *xc = x + c * L + 32 * g; unsigned *zc = z + off; const unsigned *tgp = tg + m * pi, *ttp = tt + pi * L + 32 * g, *tmp = tm + 128 * pi;
    TFOR { const unsigned l = t & 31, w = t >> 5; if (t < m / 2) sw[t] = tmp[t];
        for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; const int xv = xc[(size_t)a * m + l]; const unsigned v = xv >= 0 ? (unsigned)xv : (unsigned)xv + 3 * p;   // a word in [-2^31, 2^31) -> [0, 3p)
            s[SCOL(a, l)] = neg ? mmul(v, tgp[a], p, ni) : red2(v, dp); } } TSYNC
    STRIP_FWD(SCOL)
    TFOR { const unsigned l = t & 31, w = t >> 5;
        for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; const size_t q = (size_t)a * m + l; zc[q] = mmul(s[SCOL(a, l)], ttp[q], p, ni); } } TSYNC
}
// The middle of a product, along the rows: a block is 32 whole rows of one prime. The rows are read and written 32
// neighbouring words at a time, and transformed with the lane as the row; point pos of row l sits in
// s[32 pos + ((l + pos) & 31)], which keeps both ways of access free of bank conflicts (32 different banks a warp).
// Second pass forward, the pointwise product, first pass back. mode 0: A^2;  1: A B;  2: A Cc;  3: A^2 + M Cc;
// 4: A B + M Cc;  5: A cs, stored (a constant spectrum for later use; cs = 2^64 / L mod p carries the 1 / L of the way
// back);  6: A, stored. B and M must have been through mode 6, Cc through mode 5 (the host function nmid sees to it).
// Co (v1.3, modes 3 and 4): the candidates of a batch are N = B0 + d with one base B0 and small d, and the spectrum of a
// number that is only its lowest word is that word at every point. So Cc may be ONE table, the spectrum of B0 (3 L words
// for the whole batch, where a table per candidate is 3 L words each and has to come from the card's memory again in
// every step), and Co[3 c + prime] = d_c / L in Montgomery form is added to it. Co = nullptr: a table per candidate.
__global__ void n_mid(unsigned *A, const unsigned *B, const unsigned *M, const unsigned *Cc, const unsigned *Co, int mode, NttP np, const unsigned *tmf, const unsigned *tmi, int lg) {
    STRIP_HEAD
    const unsigned cs = pi == 0 ? np.cs[0] : pi == 1 ? np.cs[1] : np.cs[2], cm = (m >> 5) - 1; const int lc = lg - 5; const size_t off = (c * 3 + pi) * L + (size_t)32 * g * m;
    unsigned *Ab = A + off; const unsigned *Bb = B ? B + off : B, *Mb = M ? M + off : M, *Cb = Cc ? Cc + (Co ? (size_t)pi * L + (size_t)32 * g * m : off) : Cc, *tf = tmf + 128 * pi, *ti = tmi + 128 * pi;
    const unsigned co = Co ? Co[c * 3 + pi] : 0;                                                      // in [0, p); Cb[q] is in [0, 2p), the sum reduced to [0, 2p) again
    TFOR { const unsigned l = t & 31, w = t >> 5; if (t < m / 2) sw[t] = tf[t];
        for (unsigned i = 0; i < RW; i++) { const unsigned ci = w * RW + i, row = ci >> lc, pos = ((ci & cm) << 5) + l; s[SROW(pos, row)] = Ab[(size_t)row * m + pos]; } } TSYNC
    STRIP_FWD(SROW)
    TFOR { const unsigned l = t & 31, w = t >> 5; if (t < m / 2) sw[t] = ti[t];
        for (unsigned i = 0; i < RW; i++) { const unsigned ci = w * RW + i, row = ci >> lc, pos = ((ci & cm) << 5) + l, a = s[SROW(pos, row)]; const size_t q = (size_t)row * m + pos; unsigned r;
            if (mode == 0) r = mmul(mmul(a, a, p, ni), cs, p, ni);
            else if (mode == 1) r = mmul(mmul(a, Bb[q], p, ni), cs, p, ni);
            else if (mode == 2) r = mmul(a, Cb[q], p, ni);
            else if (mode == 3) r = mmul(mmul(a, a, p, ni), cs, p, ni) + mmul(Mb[q], red2(Cb[q] + co, dp), p, ni);
            else if (mode == 4) r = mmul(mmul(a, Bb[q], p, ni), cs, p, ni) + mmul(Mb[q], red2(Cb[q] + co, dp), p, ni);
            else if (mode == 5) r = mmul(a, cs, p, ni);
            else r = a;
            if (mode >= 5) Ab[q] = r; else s[SROW(pos, row)] = r; } } TSYNC
    if (mode < 5) {
        STRIP_INV(SROW)
        TFOR { const unsigned l = t & 31, w = t >> 5;
            for (unsigned i = 0; i < RW; i++) { const unsigned ci = w * RW + i, row = ci >> lc, pos = ((ci & cm) << 5) + l; Ab[(size_t)row * m + pos] = s[SROW(pos, row)]; } } TSYNC }
}
// Last pass of a product, down the columns, in place: undo the twist (tt = the inverse table), transform back,
// [times psi^(-a m) = tg[a]], reduce to [0, p). Layout and threads as in n_fwd.
__global__ void n_inv(unsigned *z, int neg, NttP np, const unsigned *tg, const unsigned *tt, const unsigned *tm, int lg) {
    STRIP_HEAD
    const size_t off = (c * 3 + pi) * L + 32 * g; unsigned *zc = z + off; const unsigned *tgp = tg + m * pi, *ttp = tt + pi * L + 32 * g, *tmp = tm + 128 * pi;
    TFOR { const unsigned l = t & 31, w = t >> 5; if (t < m / 2) sw[t] = tmp[t];
        for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; const size_t q = (size_t)a * m + l; s[SCOL(a, l)] = mmul(zc[q], ttp[q], p, ni); } } TSYNC
    STRIP_INV(SCOL)
    TFOR { const unsigned l = t & 31, w = t >> 5;
        for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; unsigned v = s[SCOL(a, l)]; v = neg ? mmul(v, tgp[a], p, ni) : red2(v, dp); zc[(size_t)a * m + l] = red2(v, p); } } TSYNC
}
// The three residues of a coefficient -> the coefficient itself (Garner): v1 = (r1 - r0) / p0 mod p1,
// v2 = ((r2 - r0) / p0 - v1) / p1 mod p2, coefficient = r0 + p0 v1 + p0 p1 v2, minus P when it is above P / 2.
// Stored as a signed 96-bit number in three words. One thread a coefficient, neighbouring words in and out.
__global__ void n_crt(const unsigned *z, unsigned *C, int lgL, size_t tot, NttP np) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t L = (size_t)1 << lgL, j = i & (L - 1); const unsigned *zc = z + (i >> lgL) * 3 * L; NTT_PRIMES
    const unsigned r0 = zc[j], r1 = zc[L + j], r2 = zc[2 * L + j];
    const unsigned v1 = red2(mmul(r1 + 2 * p1 - r0, np.c01, p1, n1), p1);
    const unsigned t2 = mmul(r2 + 2 * p2 - r0, np.c02, p2, n2), v2 = red2(mmul(t2 + 2 * p2 - v1, np.c12, p2, n2), p2);
    const unsigned long long lo = (unsigned long long)p0 * v1 + r0, A_ = (np.pp & 0xFFFFFFFFull) * v2, B_ = (np.pp >> 32) * v2 + (A_ >> 32), l2 = (B_ << 32) | (A_ & 0xFFFFFFFFull);
    unsigned long long sum = l2 + lo; unsigned hi = (unsigned)(B_ >> 32) + (sum < l2 ? 1u : 0u);
    if (hi > np.Hhi || (hi == np.Hhi && sum >= np.Hlo)) { hi = hi - np.Phi - (sum < np.Plo ? 1u : 0u); sum -= np.Plo; }
    unsigned *o = C + 3 * i; o[0] = (unsigned)sum; o[1] = (unsigned)(sum >> 32); o[2] = hi; (void)n0;
}
// The carry on a ring of L words of 32 bits. k_prop4 again, on registers: slots 0 .. 4 are the coefficients pos-4 .. pos
// (signed 96-bit, [doubled: the doubling of a set exponent bit]); each is split into a balanced 32-bit word and a carry,
// three rounds of propagation, the last carry is added. A carry that leaves word L - 1 enters word 0 with the sign sigma.
// Sizes for |coefficient| <= 2^82: carry 2^50 after the split, 2^18 + 1 after round 1, at most 1 after rounds 2 and 3, and
// nonzero after round 3 with chance 2^-47 a word. The words are stored as int32, so the last sum must fit: if it does not
// (the carry met a word at the very edge, chance about 2^-79 a word) the flag of the candidate is raised and the run stops.
#define LOAD96(idx, d, cy) { const unsigned *q_ = C + 3 * (idx); unsigned long long l_ = ((unsigned long long)q_[1] << 32) | q_[0]; long long h_ = (long long)(int)q_[2]; \
    if (sh) { h_ = (long long)(((unsigned long long)h_ << 1) | (l_ >> 63)); l_ <<= 1; } d = (long long)(int)(unsigned)l_; cy = (long long)(((unsigned long long)h_ << 32) | (l_ >> 32)) + (d < 0 ? 1 : 0); }
#define SPLIT32(x, lo, cy) { lo = (long long)(int)(x); cy = ((x) - lo) >> 32; }
__global__ void n_prop(const unsigned *C, int lgL, size_t tot, long long sigma, const int *sc, int mul, int *flag, int *out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t L = (size_t)1 << lgL, base = i & ~(L - 1), pos = i & (L - 1); const int sh = (mul == 2 || (sc && sc[i >> lgL] == 2)) ? 1 : 0;
    const long long neg = sigma < 0 ? -1 : 0, m0 = pos == 3 ? neg : 0, m1 = pos == 2 ? neg : 0, m2 = pos == 1 ? neg : 0, m3 = pos == 0 ? neg : 0;
    long long d0, d1, d2, d3, d4, c0, c1, c2, c3, c4, y;
    LOAD96(base + ((pos + L - 4) & (L - 1)), d0, c0) LOAD96(base + ((pos + L - 3) & (L - 1)), d1, c1) LOAD96(base + ((pos + L - 2) & (L - 1)), d2, c2) LOAD96(base + ((pos + L - 1) & (L - 1)), d3, c3) LOAD96(i, d4, c4)
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2)  y = d1 + NEGIF(c0, m0); SPLIT32(y, d1, c1)   // round 1: slots 4, 3, 2, 1
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2)                                              // round 2: slots 4, 3, 2
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)                                                                                         // round 3: slots 4, 3
    const long long o = d4 + NEGIF(c3, m3); if (o > 2147483647LL || o < -2147483648LL) atomicAdd(&flag[i >> lgL], 1);
    (void)d0; (void)c4; out[i] = (int)o;
}


// ---- v1.4: THE END OF A PRODUCT IN ONE KERNEL. Measured on RTX 5090s at their power limit: a word that goes out to
// the card's memory and comes back costs as much as 5.5 butterflies, and n_inv, n_crt and n_prop hand 4.2 MB a candidate
// from one to the next (residues written back and read again, coefficients written and read again). Here a block takes the
// residues of all THREE primes for 32 columns into shared memory (with the twiddles 99,840 bytes; this card gives a block
// up to 101,376 when it is asked for and a multiprocessor has 102,400, so that is one block a multiprocessor), does the
// last pass of the three transforms, turns the residues into coefficients in place (Garner), carries, and only the final
// 32-bit words leave the block: 1.2 MB a candidate.
// The carry of a word needs the four coefficients before it. So the first four lanes of a block hold the four columns
// BEFORE the 28 it writes (for the block that starts at column 0: the last four columns, read one row up, and for row 0
// the last row: that is the order of the words on the ring). A block needs nothing from its neighbours, and a candidate is
// ceil(m / 28) blocks; the last one is moved back so that it ends at column m - 1 and writes only the columns it owns.
// The arithmetic is that of n_inv, n_crt and n_prop, word for word and flag for flag (--selftest-tail compares them).
// Two kernels: n_tail (any size, 256 or 512 threads, one prime after the other: 16 groups of threads busy on a
// multiprocessor where the three kernels keep 32 busy) and n_tail2 (m = 256 only, 1024 threads in two teams, so that two
// primes are in work at any time and 32 groups are busy; it also reads its sixteen points straight into registers).
#define TAIL_WORDS (3 * 8192 + 384)
#define STL(pos, l) (8192 * pi + 32 * (pos) + (l))
#define LOAD96S(row, lane, d, cy) { const unsigned i_ = 32 * (row) + (lane); unsigned long long l_ = ((unsigned long long)s[8192 + i_] << 32) | s[i_]; long long h_ = (long long)(int)s[16384 + i_]; \
    if (sh) { h_ = (long long)(((unsigned long long)h_ << 1) | (l_ >> 63)); l_ <<= 1; } d = (long long)(int)(unsigned)l_; cy = (long long)(((unsigned long long)h_ << 32) | (l_ >> 32)) + (d < 0 ? 1 : 0); }
// Garner in place, as n_crt: the three residues of coefficient j (one in each third of s) become its three words.
#define GARNER_S(j) { const unsigned j_ = (j), r0 = s[j_], r1 = s[8192 + j_], r2 = s[16384 + j_]; \
    const unsigned v1 = red2(mmul(r1 + 2 * p1 - r0, np.c01, p1, n1), p1); \
    const unsigned t2 = mmul(r2 + 2 * p2 - r0, np.c02, p2, n2), v2 = red2(mmul(t2 + 2 * p2 - v1, np.c12, p2, n2), p2); \
    const unsigned long long lo = (unsigned long long)p0 * v1 + r0, A_ = (np.pp & 0xFFFFFFFFull) * v2, B_ = (np.pp >> 32) * v2 + (A_ >> 32), l2 = (B_ << 32) | (A_ & 0xFFFFFFFFull); \
    unsigned long long sum = l2 + lo; unsigned hi = (unsigned)(B_ >> 32) + (sum < l2 ? 1u : 0u); \
    if (hi > np.Hhi || (hi == np.Hhi && sum >= np.Hlo)) { hi = hi - np.Phi - (sum < np.Plo ? 1u : 0u); sum -= np.Plo; } \
    s[j_] = (unsigned)sum; s[8192 + j_] = (unsigned)(sum >> 32); s[16384 + j_] = hi; }
// The carry, as n_prop: the word of (row a, lane l = column cl) from its coefficient and the four before it on the ring.
#define CARRY_S(a, l) { const unsigned a_ = (a), au = (a_ + m - 1) & (m - 1); const size_t pos = (size_t)a_ * m + cl; \
    const long long m0 = pos == 3 ? sneg : 0, m1 = pos == 2 ? sneg : 0, m2 = pos == 1 ? sneg : 0, m3 = pos == 0 ? sneg : 0; \
    long long d0, d1, d2, d3, d4, c0, c1, c2, c3, c4, y; \
    LOAD96S(o == 0 && l < 8 ? au : a_, l - 4, d0, c0) LOAD96S(o == 0 && l < 7 ? au : a_, l - 3, d1, c1) LOAD96S(o == 0 && l < 6 ? au : a_, l - 2, d2, c2) LOAD96S(o == 0 && l < 5 ? au : a_, l - 1, d3, c3) LOAD96S(a_, l, d4, c4) \
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2)  y = d1 + NEGIF(c0, m0); SPLIT32(y, d1, c1) \
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2) \
    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3) \
    const long long ov = d4 + NEGIF(c3, m3); if (ov > 2147483647LL || ov < -2147483648LL) atomicAdd(&flag[c], 1); \
    (void)d0; (void)c4; out[c * L + pos] = (int)ov; }
__global__ void n_tail(const unsigned *z, int *out, int neg, long long sigma, const int *sc, int mul, int *flag, NttP np, const unsigned *tg, const unsigned *tt, const unsigned *tm, int lg) {
    SHDYN TDECL NTT_PRIMES
    const unsigned m = 1u << lg, lw = blockDim.x == 512 ? 4 : 3, NW = 1u << lw, RW = m >> lw, RP = m >> (lw + 1), NG = m >> 4, GW = NG > NW ? NG >> lw : 1, M16 = m >> 4,
        nbk = (m + 27) / 28, kb = blockIdx.x % nbk, o = 28 * kb < m - 28 ? 28 * kb : m - 28;                   // lane 4 is column o; the block owns the columns from 28 kb on
    const size_t L = (size_t)m * m, c = blockIdx.x / nbk;
    for (int pi = 0; pi < 3; pi++) {                                                                          // the last pass of the three transforms, as n_inv
        const unsigned p = P3(pi), ni = N3(pi), dp = 2 * p; const unsigned *zc = z + (c * 3 + pi) * L, *tgp = tg + m * pi, *ttp = tt + pi * L, *tmp = tm + 128 * pi;
        TFOR { const unsigned l = t & 31, w = t >> 5, cl = (o + m - 4 + l) & (m - 1); if (t < m / 2) sw[t] = tmp[t];
            for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; const size_t q = (size_t)a * m + cl; s[STL(a, l)] = mmul(zc[q], ttp[q], p, ni); } } TSYNC
        STRIP_INV(STL)
        TFOR { const unsigned l = t & 31, w = t >> 5;
            for (unsigned i = 0; i < RW; i++) { const unsigned a = w * RW + i; unsigned v = s[STL(a, l)]; v = neg ? mmul(v, tgp[a], p, ni) : red2(v, dp); s[STL(a, l)] = red2(v, p); } } TSYNC
    }
    TFOR { const unsigned l = t & 31, w = t >> 5; for (unsigned i = 0; i < RW; i++) GARNER_S(32 * (w * RW + i) + l) } TSYNC
    const int sh = (mul == 2 || (sc && sc[c] == 2)) ? 1 : 0; const long long sneg = sigma < 0 ? -1 : 0; (void)n0;
    TFOR { const unsigned l = t & 31, w = t >> 5, cl = o + l - 4;
        if (l >= 4 && cl >= 28 * kb) for (unsigned i = 0; i < RW; i++) CARRY_S(w * RW + i, l) }
}
// The same for m = 256 with 1024 threads: two teams of 512 (t >> 9), each thread sixteen points of a column at a time as
// everywhere. A transform back of 256 points is two phases (I: the stages with the spans 1, 2, 4, 8 on rows 16 w .. 16 w
// + 15; II: the spans 16 .. 128 on rows w + 16 k), so the three primes are six pieces of work for a team, done in three
// steps: I of prime 0 and I of prime 1;  II of prime 0 and I of prime 2;  II of prime 1 and II of prime 2. Phase I takes its
// sixteen words straight from the card's memory into registers (sixteen loads under way at once, and one trip through
// shared memory less), phase II ends with the reduction in registers. Then Garner and the carry with all 1024 threads.
// Ten blocks a candidate; the tenth owns only the last four columns, and of its 32 lanes only eight are worked on.
#define LOADZ16 unsigned x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15; \
    { const unsigned a0_ = zc[q0 + 0 * 256], b0_ = ttp[q0 + 0 * 256], a1_ = zc[q0 + 1 * 256], b1_ = ttp[q0 + 1 * 256], a2_ = zc[q0 + 2 * 256], b2_ = ttp[q0 + 2 * 256], a3_ = zc[q0 + 3 * 256], b3_ = ttp[q0 + 3 * 256], a4_ = zc[q0 + 4 * 256], b4_ = ttp[q0 + 4 * 256], a5_ = zc[q0 + 5 * 256], b5_ = ttp[q0 + 5 * 256], a6_ = zc[q0 + 6 * 256], b6_ = ttp[q0 + 6 * 256], a7_ = zc[q0 + 7 * 256], b7_ = ttp[q0 + 7 * 256]; x0 = mmul(a0_, b0_, p, ni); x1 = mmul(a1_, b1_, p, ni); x2 = mmul(a2_, b2_, p, ni); x3 = mmul(a3_, b3_, p, ni); x4 = mmul(a4_, b4_, p, ni); x5 = mmul(a5_, b5_, p, ni); x6 = mmul(a6_, b6_, p, ni); x7 = mmul(a7_, b7_, p, ni); } \
    { const unsigned a8_ = zc[q0 + 8 * 256], b8_ = ttp[q0 + 8 * 256], a9_ = zc[q0 + 9 * 256], b9_ = ttp[q0 + 9 * 256], a10_ = zc[q0 + 10 * 256], b10_ = ttp[q0 + 10 * 256], a11_ = zc[q0 + 11 * 256], b11_ = ttp[q0 + 11 * 256], a12_ = zc[q0 + 12 * 256], b12_ = ttp[q0 + 12 * 256], a13_ = zc[q0 + 13 * 256], b13_ = ttp[q0 + 13 * 256], a14_ = zc[q0 + 14 * 256], b14_ = ttp[q0 + 14 * 256], a15_ = zc[q0 + 15 * 256], b15_ = ttp[q0 + 15 * 256]; x8 = mmul(a8_, b8_, p, ni); x9 = mmul(a9_, b9_, p, ni); x10 = mmul(a10_, b10_, p, ni); x11 = mmul(a11_, b11_, p, ni); x12 = mmul(a12_, b12_, p, ni); x13 = mmul(a13_, b13_, p, ni); x14 = mmul(a14_, b14_, p, ni); x15 = mmul(a15_, b15_, p, ni); }
#define POST16 if (neg) { const unsigned g0_ = tgp[w + 0], g1_ = tgp[w + 16], g2_ = tgp[w + 32], g3_ = tgp[w + 48], g4_ = tgp[w + 64], g5_ = tgp[w + 80], g6_ = tgp[w + 96], g7_ = tgp[w + 112], g8_ = tgp[w + 128], g9_ = tgp[w + 144], g10_ = tgp[w + 160], g11_ = tgp[w + 176], g12_ = tgp[w + 192], g13_ = tgp[w + 208], g14_ = tgp[w + 224], g15_ = tgp[w + 240]; x0 = mmul(x0, g0_, p, ni); x1 = mmul(x1, g1_, p, ni); x2 = mmul(x2, g2_, p, ni); x3 = mmul(x3, g3_, p, ni); x4 = mmul(x4, g4_, p, ni); x5 = mmul(x5, g5_, p, ni); x6 = mmul(x6, g6_, p, ni); x7 = mmul(x7, g7_, p, ni); x8 = mmul(x8, g8_, p, ni); x9 = mmul(x9, g9_, p, ni); x10 = mmul(x10, g10_, p, ni); x11 = mmul(x11, g11_, p, ni); x12 = mmul(x12, g12_, p, ni); x13 = mmul(x13, g13_, p, ni); x14 = mmul(x14, g14_, p, ni); x15 = mmul(x15, g15_, p, ni); } \
    else { x0 = red2(x0, dp); x1 = red2(x1, dp); x2 = red2(x2, dp); x3 = red2(x3, dp); x4 = red2(x4, dp); x5 = red2(x5, dp); x6 = red2(x6, dp); x7 = red2(x7, dp); x8 = red2(x8, dp); x9 = red2(x9, dp); x10 = red2(x10, dp); x11 = red2(x11, dp); x12 = red2(x12, dp); x13 = red2(x13, dp); x14 = red2(x14, dp); x15 = red2(x15, dp); } \
    x0 = red2(x0, p); x1 = red2(x1, p); x2 = red2(x2, p); x3 = red2(x3, p); x4 = red2(x4, p); x5 = red2(x5, p); x6 = red2(x6, p); x7 = red2(x7, p); x8 = red2(x8, p); x9 = red2(x9, p); x10 = red2(x10, p); x11 = red2(x11, p); x12 = red2(x12, p); x13 = red2(x13, p); x14 = red2(x14, p); x15 = red2(x15, p);
__global__ void n_tail2(const unsigned *z, int *out, int neg, long long sigma, const int *sc, int mul, int *flag, NttP np, const unsigned *tg, const unsigned *tt, const unsigned *tm) {
    SHDYN TDECL NTT_PRIMES
    const unsigned m = 256, M16 = 16, nbk = 10, kb = blockIdx.x % nbk, o = 28 * kb < m - 28 ? 28 * kb : m - 28,
        lmin = 28 * kb - o;                                                                                 // the last block was moved back: the lanes below lmin are columns it neither writes nor needs, and are left alone
    const size_t L = 65536, c = blockIdx.x / nbk;
    TFOR { if (t < 384) sw[t] = tm[t]; } TSYNC                                                               // the twiddles of the three primes
    for (int stp = 0; stp < 3; stp++) {
        TFOR { const unsigned hh = t >> 9, l = t & 31, w = (t >> 5) & 15, cl = (o + m - 4 + l) & (m - 1);
            const int pi = stp == 0 ? (int)hh : stp == 1 ? (hh ? 2 : 0) : (hh ? 2 : 1), second = stp == 0 ? 0 : stp == 1 ? (hh ? 0 : 1) : 1;
            const unsigned p = P3(pi), ni = N3(pi), dp = 2 * p; const unsigned *T = sw + 128 * pi;
            if (l < lmin) { }
            else if (!second) { const unsigned *zc = z + (c * 3 + pi) * L + cl, *ttp = tt + pi * L + cl; const size_t q0 = (size_t)(16 * w) * 256;
                LOADZ16 R16I(T, 0, M16, 1) STORE16(STL, 16 * w, 1, l) }
            else { const unsigned *tgp = tg + m * pi;
                LOAD16(STL, w, 16, l) R16I(T, w, M16, 0) POST16 STORE16(STL, w, 16, l) } } TSYNC
    }
    TFOR { const unsigned l = t & 31, w = t >> 5; if (l >= lmin) for (unsigned i = 0; i < 8; i++) GARNER_S(32 * (8 * w + i) + l) } TSYNC
    const int sh = (mul == 2 || (sc && sc[c] == 2)) ? 1 : 0; const long long sneg = sigma < 0 ? -1 : 0; (void)n0;
    TFOR { const unsigned l = t & 31, w = t >> 5, cl = o + l - 4;
        if (l >= 4 && cl >= 28 * kb) for (unsigned i = 0; i < 8; i++) CARRY_S(8 * w + i, l) }
}
