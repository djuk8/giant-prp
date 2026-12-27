#!/usr/bin/env python3
# gen_kernels.py - writes ntt_kernels.inc for giant_prp v1.4 (v1.2: sixteen points at a time in registers; v1.3: the constant
# spectrum of the middle pass may be ONE table for the whole batch plus a number per candidate; v1.4: n_tail, the end of a
# product in one kernel).
# The 16-point macros are generated, so that no butterfly is typed by hand; n_crt and n_prop are taken from v1.1 unchanged.
import re
v11 = open("ntt_kernels_v11.inc").read()
tail = v11[v11.index("// The three residues of a coefficient -> the coefficient itself (Garner)"):]        # n_crt and n_prop, unchanged
X = [f"x{k}" for k in range(16)]

def stage(bf, s, one=False):
    # stage s of a 16-point group: pairs (k, k + 8 >> s) for k mod (16 >> s) < (8 >> s); twiddle of pair k' = k mod (8 >> s): T[(e + k' M16) << s]
    h = 8 >> s; names = "abcdefgh"
    if one: return " ".join(f"{bf}1({X[k]}, {X[k + h]})" for k in range(16) if k % (2 * h) < h)
    tw = ", ".join(f"{names[k]}_ = T[{'' if s == 0 else str(1 << s) + ' * '}(e{'' if k == 0 else (' + M16' if k == 1 else f' + {k} * M16')})]" for k in range(h))
    return "{ const unsigned " + tw + "; " + " ".join(f"{bf}({X[k]}, {X[k + h]}, {names[k % h]}_)" for k in range(16) if k % (2 * h) < h) + " }"

fwd = " \\\n    ".join([stage("BFF", 0), stage("BFF", 1), stage("BFF", 2), "if (one) { " + stage("BFF", 3, True) + " } else " + stage("BFF", 3)])
inv = " \\\n    ".join(["if (one) { " + stage("BFI", 3, True) + " } else " + stage("BFI", 3), stage("BFI", 2), stage("BFI", 1), stage("BFI", 0)])
load = "unsigned " + ", ".join(f"x{k} = s[SI((b0){'' if k == 0 else (' + (d)' if k == 1 else f' + {k} * (d)')}, l)]" for k in range(16)) + ";"
store = " ".join(f"s[SI((b0){'' if k == 0 else (' + (d)' if k == 1 else f' + {k} * (d)')}, l)] = x{k};" for k in range(16))

head = r'''// ---- the integer kernel (--ntt, v1.4). Residues sit in [candidate][prime][L] as unsigned, lazily reduced. All tables are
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
#define LOAD16(SI, b0, d, l) LOAD16_TEXT
#define STORE16(SI, b0, d, l) STORE16_TEXT
#define R16F(T, e, M16, one) { \
    FWD_TEXT }
#define R16I(T, e, M16, one) { \
    INV_TEXT }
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
'''
head = head.replace("LOAD16_TEXT", load).replace("STORE16_TEXT", store).replace("FWD_TEXT", fwd).replace("INV_TEXT", inv)
# ---- v1.4: the end of a product in one kernel
ldz = lambda lo, hi: ("{ const unsigned " + ", ".join(f"a{k}_ = zc[q0 + {k} * 256], b{k}_ = ttp[q0 + {k} * 256]" for k in range(lo, hi)) + "; " +
                      " ".join(f"x{k} = mmul(a{k}_, b{k}_, p, ni);" for k in range(lo, hi)) + " }")
loadz = "unsigned " + ", ".join(X) + "; \\\n    " + ldz(0, 8) + " \\\n    " + ldz(8, 16)
post = ("if (neg) { const unsigned " + ", ".join(f"g{k}_ = tgp[w + {16 * k}]" for k in range(16)) + "; " + " ".join(f"x{k} = mmul(x{k}, g{k}_, p, ni);" for k in range(16)) + " } \\\n    else { " +
        " ".join(f"x{k} = red2(x{k}, dp);" for k in range(16)) + " } \\\n    " + " ".join(f"x{k} = red2(x{k}, p);" for k in range(16)))
TAILK = r"""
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
#define LOADZ16 LOADZ16_TEXT
#define POST16 POST16_TEXT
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
""".replace("LOADZ16_TEXT", loadz).replace("POST16_TEXT", post)
open("ntt_kernels.inc", "w").write(head + tail + TAILK)
print("ntt_kernels.inc written:", len(head + tail + TAILK), "bytes")
