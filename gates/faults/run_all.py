# every deliberate fault, one at a time (v1.4; the faults of the one-kernel end of a product are the last list). Kernel faults: the self-tests (products at 1024 words and, if that passes,
# at 65,536 words; carry at 1024 words). Faults of the host side of v1.3 also: two complete small batches against the
# residues of the unchanged program (a window with offsets of both signs in falling order = one table of N; three
# unrelated numbers = a table each), where a "note:" or a GEC alarm on stderr counts as caught too.
import subprocess
GM = "-I/usr/local/lib/python3.13/dist-packages/gmpy2 -L/usr/local/lib/python3.13/dist-packages/gmpy2.libs -l:libgmp.so.10 -Wl,-rpath,/usr/local/lib/python3.13/dist-packages/gmpy2.libs".split()
s = open("giant_prp.cu").read()
R2 = "    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2)                                              // round 2: slots 4, 3, 2\n"
R3 = "    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)                                                                                         // round 3: slots 4, 3\n"
SH = "const int sh = (mul == 2 || (sc && sc[i >> lgL] == 2)) ? 1 : 0;"
GRP = "const unsigned j = gi & (d - 1), b0 = ((gi >> ld) << (ld + 4)) + j, e = j << (4 * ph); \\\n                LOAD16(SI, b0, d, l) R16F(sw, e, M16, ld == 0)"
muts = [
 ("Garner: 1/p1 mod p2 off by one", "np.c12 = (unsigned)(pw(p1, p2 - 2, p2) * ((1ULL << 32) % p2) % p2);", "np.c12 = 1 + (unsigned)(pw(p1, p2 - 2, p2) * ((1ULL << 32) % p2) % p2);", 1),
 ("twist table without the bit reversal", "en = (size_t)b * (2 * r[a] + 1), ec = (size_t)b * (2 * r[a]);", "en = (size_t)b * (2 * a + 1), ec = (size_t)b * (2 * r[a]);", 1),
 ("middle: the 1/L missing in a square", "if (mode == 0) r = mmul(mmul(a, a, p, ni), cs, p, ni);", "if (mode == 0) r = mmul(mmul(a, a, p, ni), 1u, p, ni);", 1),
 ("Garner: sign threshold at P/4", "mpz_add_ui(T, P, 1); mpz_tdiv_q_2exp(T, T, 1); np.Hlo", "mpz_add_ui(T, P, 1); mpz_tdiv_q_2exp(T, T, 2); np.Hlo", 1),
 ("forward butterfly without its reduction", "#define BFF(a, b, w) { const unsigned u_ = a, v_ = b; a = red2(u_ + v_, dp);", "#define BFF(a, b, w) { const unsigned u_ = a, v_ = b; a = u_ + v_;", 1),
 ("butterfly back without its reduction", "#define BFI(a, b, w) { const unsigned u_ = red2(a, dp),", "#define BFI(a, b, w) { const unsigned u_ = a,", 1),
 ("16 points forward: second twiddle of stage 2", "b_ = T[4 * (e + M16)]; BFF(x0, x2, a_)", "b_ = T[4 * (e)]; BFF(x0, x2, a_)", 1),
 ("16 points forward: a pair of stage 1 crossed", "BFF(x8, x12, a_) BFF(x9, x13, b_)", "BFF(x8, x13, a_) BFF(x9, x12, b_)", 1),
 ("16 points back: last twiddle of the widest stage", "h_ = T[(e + 7 * M16)]; BFI(x0, x8, a_)", "h_ = T[(e + 6 * M16)]; BFI(x0, x8, a_)", 1),
 ("16 points back: twiddle 1 where it is not", "LOAD16(SI, b0, d, l) R16I(sw, e, M16, ld == 0)", "LOAD16(SI, b0, d, l) R16I(sw, e, M16, ld == 4)", 1),
 ("16 points forward: twiddle 1 where it is not", "LOAD16(SI, b0, d, l) R16F(sw, e, M16, ld == 0)", "LOAD16(SI, b0, d, l) R16F(sw, e, M16, ld == 4)", 1),
 ("group of a phase: wrong first point", GRP, GRP.replace("(ld + 4)", "(ld + 3)"), 1),
 ("left-over stage forward: wrong twiddle", "unsigned u = s[SI(lo, l)], v = s[SI(hi, l)]; BFF(u, v, wv)", "unsigned u = s[SI(lo, l)], v = s[SI(hi, l)]; BFF(u, v, sw[1])", 1),
 ("middle: two rows swapped at the load", "s[SROW(pos, row)] = Ab[(size_t)row * m + pos]; } } TSYNC", "s[SROW(pos, row)] = Ab[(size_t)(row ^ 1) * m + pos]; } } TSYNC", 1),
 ("middle: the operand M not put through the rows", "        if (mode == 3 || mode == 4) nmid1(M, nullptr, nullptr, nullptr, 6);\n", "", 1),
 ("middle: constant spectrum read one place off", "else if (mode == 2) r = mmul(a, Cb[q], p, ni);", "else if (mode == 2) r = mmul(a, Cb[q ^ 1], p, ni);", 1),
 ("carry: sign of the seam ignored", "const long long neg = sigma < 0 ? -1 : 0, m0 = pos == 3 ? neg : 0, m1 = pos == 2 ? neg : 0, m2 = pos == 1 ? neg : 0, m3 = pos == 0 ? neg : 0;\n    long long d0, d1, d2, d3, d4, c0, c1, c2, c3, c4, y;\n    LOAD96", "const long long neg = 0 * sigma, m0 = pos == 3 ? neg : 0, m1 = pos == 2 ? neg : 0, m2 = pos == 1 ? neg : 0, m3 = pos == 0 ? neg : 0;\n    long long d0, d1, d2, d3, d4, c0, c1, c2, c3, c4, y;\n    LOAD96", 1),
 ("carry: round 2 left out", R2, "\n", 1), ("carry: round 3 left out", R3, "\n", 1),
 ("carry: doubling ignored", SH, "const int sh = 0 * mul * (sc ? 1 : 0);", 1),
 ("carry: the scale per candidate ignored", SH, "const int sh = (mul == 2 || (sc && sc[0] == 3)) ? 1 : 0;", 1),
 ("last pass: psi^(-a m) taken from the forward table", "(z, neg, np, dtgi, neg ? dtin : dtic, dtmi, flg)); }", "(z, neg, np, dtg, neg ? dtin : dtic, dtmi, flg)); }", 1),
 ("last pass: the twist of the other ring", "(z, neg, np, dtgi, neg ? dtin : dtic, dtmi, flg)); }", "(z, neg, np, dtgi, neg ? dtic : dtin, dtmi, flg)); }", 1),
 ("first pass: negative words reduced with 2p", "v = xv >= 0 ? (unsigned)xv : (unsigned)xv + 3 * p;", "v = xv >= 0 ? (unsigned)xv : (unsigned)xv + 2 * p;", 1),
 ("first pass: the last 32 columns of a row read one row down", "const int xv = xc[(size_t)a * m + l];", "const int xv = xc[(size_t)a * m + l + (g == nb - 1 && a + 1 < m ? m : 0)];", 1),
 ("last pass: twiddles of the forward table", "(z, neg, np, dtgi, neg ? dtin : dtic, dtmi, flg)); }", "(z, neg, np, dtgi, neg ? dtin : dtic, dtmf, flg)); }", 1),
]
CV = "mmul(Mb[q], red2(Cb[q] + co, dp), p, ni)"
muts13 = [
 ("one table: the number of the candidate not added", [(CV, "mmul(Mb[q], Cb[q], p, ni)", 2)]),
 ("one table: read where a table per candidate would be", [("Cc + (Co ? (size_t)pi * L + (size_t)32 * g * m : off)", "Cc + off", 1)]),
 ("one table: the number of another prime", [("const unsigned co = Co ? Co[c * 3 + pi] : 0;", "const unsigned co = Co ? Co[c * 3] : 0;", 1)]),
 ("one table: the number of another candidate", [("const unsigned co = Co ? Co[c * 3 + pi] : 0;", "const unsigned co = Co ? Co[pi] : 0;", 1)]),
 ("one table: the sum not reduced", [(CV, "mmul(Mb[q], Cb[q] + co, p, ni)", 2)]),
 ("one table: R / L without the 1 / L", [("nrl[i] = R * pw(L % p, p - 2, p) % p;", "nrl[i] = R % p;", 1)]),
 ("one table: negative offsets without the + p", [("(unsigned long long)(((d % p) + p) % p) * nrl[i]", "(unsigned long long)(d % p) * nrl[i]", 1)]),
 ("one table: the offsets of a run left at zero", [("off[3 * (size_t)c + i] = noff((long long)mpz_get_si(d), i); }", "off[3 * (size_t)c + i] = 0; }", 1)]),
 ("one table: unrelated numbers taken for a window", [("if (mpz_cmpabs_ui(d, 2147483647UL) > 0) { shN = 0; break; }", "", 1)]),
 ("one table: the table of candidate 1 instead of 0", [("nfwd(dtmp, zN, 0, nbc1()); nmid1(zN, nullptr, nullptr, nullptr, 5, nullptr, nbc1()); }", "nfwd((double *)((int *)dtmp + L), zN, 0, nbc1()); nmid1(zN, nullptr, nullptr, nullptr, 5, nullptr, nbc1()); }", 1)]),
 ("one table: used in a run without its offsets", [("nmid(Z1, b ? Z2 : nullptr, Z3, zN, b ? 4 : 3, shN ? dNoff : nullptr);", "nmid(Z1, b ? Z2 : nullptr, Z3, zN, b ? 4 : 3, nullptr);", 1)]),
 ("N'' of the batch: 1/N not turned into -1/N", [("mpz_sub(Npp[c], Q, Npp[c]);", "", 1)]),
 ("N'' of the batch: the wrong prefix product", [("mpz_mul(Npp[c], inv, pre[c - 1]); modQ(Npp[c]);", "mpz_mul(Npp[c], inv, pre[c]); modQ(Npp[c]);", 1)]),
 ("N'' of the batch: the inverse not carried down", [("mpz_mul(inv, inv, N[c]); modQ(inv); }", "}", 1)]),
 ("N'' of the batch wrong AND its check switched off", [("mpz_mul(Npp[c], inv, pre[c - 1]); modQ(Npp[c]);", "mpz_mul(Npp[c], inv, pre[c]); modQ(Npp[c]);", 1), ("if (mpz_cmp(chk, Q) != 0) binv = 0; }", "}", 1)]),
 ("N'' of candidate 0 wrong AND its check switched off", [("mpz_set(Npp[0], inv); binv = 1;", "mpz_add_ui(inv, inv, 2); mpz_set(Npp[0], inv); binv = 1;", 1), ("if (mpz_cmp(chk, Q) != 0) binv = 0; }", "}", 1)]),
 ("folding modulo Q without the correction", [("if (mpz_sgn(x) < 0) mpz_add(x, x, Q); };", "};", 1)]),
 ("the way out of Montgomery form left out", [("mul_mont(dx, dtmp, dfa); mul_mont(dtmp, dx, dfb);", "dcopy(dfa, dx); dcopy(dfb, dx);", 1)]),
 ("the way out: times 2 instead of times 1", [("std::vector<long long> one(1, 1);", "std::vector<long long> one(1, 2);", 1)]),
 ("the way out: only candidate 0 gets its 1", [("for (int c = 0; c < K; c++) upload_digits(one, at(dtmp, c)); }", "for (int c = 0; c < 1; c++) upload_digits(one, at(dtmp, c)); }", 1)]),
 ("the last product: a word of its first result changed, once", [("mul_mont(dx, dtmp, dfa); mul_mont(dtmp, dx, dfb);", "mul_mont(dx, dtmp, dfa); if (tries == 0) { CK(cudaStreamSynchronize(strm)); int v_ = 12345; CK(cudaMemcpy((int *)dfa + 5, &v_, 4, cudaMemcpyHostToDevice)); } mul_mont(dtmp, dx, dfb);", 1)]),
 ("the last product: a word of its first result changed, every time", [("mul_mont(dx, dtmp, dfa); mul_mont(dtmp, dx, dfb);", "mul_mont(dx, dtmp, dfa); { CK(cudaStreamSynchronize(strm)); int v_ = 12345; CK(cudaMemcpy((int *)dfa + 5, &v_, 4, cudaMemcpyHostToDevice)); } mul_mont(dtmp, dx, dfb);", 1)]),
 ("the last product done once only and copied", [("mul_mont(dx, dtmp, dfa); mul_mont(dtmp, dx, dfb);", "mul_mont(dx, dtmp, dfa); if (tries >= 0) { CK(cudaStreamSynchronize(strm)); int v_ = 12345; CK(cudaMemcpy((int *)dfa + 5, &v_, 4, cudaMemcpyHostToDevice)); } dcopy(dfb, dfa);", 1)]),
 ("the second way to the verdict looks at rho + 1", [("(mpz_cmp(va[c], rho[c]) == 0)) {", "(mpz_cmp_ui(va[c], 12345) == 0)) {", 1)]),
 ("candidates handed on in hex but read as decimal", [("mpz_init_set_str(N[c], Ns[c].c_str(), 16);", "mpz_init_set_str(N[c], Ns[c].c_str(), 10);", 1)]),
]
# ---- v1.4: the end of a product in one kernel. Judged first by --selftest-tail (the kernel of 512 threads at 1024 words,
# the kernel of 1024 threads at 65,536 words), then as the others.
RC2 = "    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT32(y, d2, c2) \\\n"
RC3 = "    y = d4 + NEGIF(c3, m3); SPLIT32(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT32(y, d3, c3) \\\n"
SH2 = "const int sh = (mul == 2 || (sc && sc[c] == 2)) ? 1 : 0;"
TW = "neg, sigma, sc, mul, dflag, np, dtgi, neg ? dtin : dtic, dtmi"
muts14 = [
 ("end: the four lanes before, row above forgotten", [("LOAD96S(o == 0 && l < 8 ? au : a_, l - 4, d0, c0) LOAD96S(o == 0 && l < 7 ? au : a_, l - 3, d1, c1)", "LOAD96S(a_, l - 4, d0, c0) LOAD96S(a_, l - 3, d1, c1)", 1)]),
 ("end: only the nearest lane before read one row up", [("LOAD96S(o == 0 && l < 5 ? au : a_, l - 1, d3, c3)", "LOAD96S(o == 0 && l < 4 ? au : a_, l - 1, d3, c3)", 1)]),
 ("end: the lanes before start one column late", [("cl = (o + m - 4 + l) & (m - 1)", "cl = (o + m - 3 + l) & (m - 1)", 2)]),
 ("end: Garner takes the residues of primes 1 and 2 crossed", [("r1 = s[8192 + j_], r2 = s[16384 + j_];", "r1 = s[16384 + j_], r2 = s[8192 + j_];", 1)]),
 ("end: Garner without the step down by P", [("    if (hi > np.Hhi || (hi == np.Hhi && sum >= np.Hlo)) { hi = hi - np.Phi - (sum < np.Plo ? 1u : 0u); sum -= np.Plo; } \\\n    s[j_] = (unsigned)sum;", "    s[j_] = (unsigned)sum;", 1)]),
 ("end: sign of the seam ignored", [("m3 = pos == 0 ? sneg : 0; \\\n", "m3 = 0; \\\n", 1)]),
 ("end: the seam at word 1 taken for word 2", [("m1 = pos == 2 ? sneg : 0, m2 = pos == 1 ? sneg : 0, m3 = pos == 0 ? sneg : 0; \\\n", "m1 = pos == 2 ? sneg : 0, m2 = pos == 2 ? sneg : 0, m3 = pos == 0 ? sneg : 0; \\\n", 1)]),
 ("end: carry round 2 left out", [(RC2, "", 1)]),
 ("end: carry round 3 left out", [(RC3, "", 1)]),
 ("end: doubling ignored", [(SH2, "const int sh = 0 * mul * (sc ? 1 : 0);", 2)]),
 ("end: the scale of candidate 0 for all", [(SH2, "const int sh = (mul == 2 || (sc && sc[0] == 2)) ? 1 : 0;", 2)]),
 ("end: top word of a coefficient taken from its middle word", [("long long h_ = (long long)(int)s[16384 + i_];", "long long h_ = (long long)(int)s[8192 + i_];", 1)]),
 ("end: residues not brought below p before Garner", [("s[STL(a, l)] = red2(v, p); } } TSYNC", "s[STL(a, l)] = v; } } TSYNC", 1)]),
 ("end: a flag raised for the wrong candidate", [("atomicAdd(&flag[c], 1); \\\n", "atomicAdd(&flag[0], 1); \\\n", 1)]),
 ("end: the twist of the other ring", [(TW, "neg, sigma, sc, mul, dflag, np, dtgi, neg ? dtic : dtin, dtmi", 2)]),
 ("end: psi^(-a m) from the forward table", [(TW, "neg, sigma, sc, mul, dflag, np, dtg, neg ? dtin : dtic, dtmi", 2)]),
 ("end: one block a candidate too few", [("size_t nbt() const { return (size_t)K * ((fm + 27) / 28); }", "size_t nbt() const { return (size_t)K * ((fm + 27) / 28) - 1; }", 1)]),
 ("end: the last block not moved back", [("o = 28 * kb < m - 28 ? 28 * kb : m - 28;                   // lane 4", "o = 28 * kb;                   // lane 4", 1), ("o = 28 * kb < m - 28 ? 28 * kb : m - 28,\n", "o = 28 * kb,\n", 1)]),
 ("1024 threads: step 2 gives team 1 the prime of team 0", [("stp == 1 ? (hh ? 2 : 0)", "stp == 1 ? (hh ? 0 : 0)", 1)]),
 ("1024 threads: phase II before phase I for prime 2", [("second = stp == 0 ? 0 : stp == 1 ? (hh ? 0 : 1) : 1;", "second = stp == 0 ? 0 : stp == 1 ? 1 : (hh ? 0 : 1);", 1)]),
 ("1024 threads: phase II with the twiddles of group 0", [("LOAD16(STL, w, 16, l) R16I(T, w, M16, 0) POST16", "LOAD16(STL, w, 16, l) R16I(T, 0, M16, 0) POST16", 1)]),
 ("1024 threads: phase I with the twiddles of phase II", [("LOADZ16 R16I(T, 0, M16, 1) STORE16(STL, 16 * w, 1, l)", "LOADZ16 R16I(T, w, M16, 1) STORE16(STL, 16 * w, 1, l)", 1)]),
 ("1024 threads: a point of phase I from the next row", [("x3 = mmul(a3_, b3_, p, ni);", "x3 = mmul(a4_, b4_, p, ni);", 1)]),
 ("1024 threads: psi^(-a m) left out on the ring 2^h + 1", [("#define POST16 if (neg) {", "#define POST16 if (neg > 1) {", 1)]),
 ("1024 threads: one point multiplied by psi of another row", [("x9 = mmul(x9, g9_, p, ni);", "x9 = mmul(x9, g8_, p, ni);", 1)]),
 ("1024 threads: the twiddles of the third prime not loaded", [("TFOR { if (t < 384) sw[t] = tm[t]; } TSYNC", "TFOR { if (t < 256) sw[t] = tm[t]; } TSYNC", 1)]),
 ("1024 threads: Garner leaves out lanes the last block needs", [("if (l >= lmin) for (unsigned i = 0; i < 8; i++) GARNER_S", "if (l >= lmin + 4) for (unsigned i = 0; i < 8; i++) GARNER_S", 1)]),
 ("1024 threads: the last block skips four lanes too many", [("lmin = 28 * kb - o;", "lmin = 28 * kb - o + (kb == 9 ? 4 : 0);", 1)]),
 ("1024 threads: the last block writes lanes it did not work on", [("if (l >= 4 && cl >= 28 * kb) for (unsigned i = 0; i < 8; i++) CARRY_S", "if (l >= 4) for (unsigned i = 0; i < 8; i++) CARRY_S", 1)]),
 ("1024 threads: the carry leaves out the last row of a thread", [("for (unsigned i = 0; i < 8; i++) CARRY_S(8 * w + i, l)", "for (unsigned i = 0; i < 7; i++) CARRY_S(8 * w + i, l)", 1)]),
 ("host: u = x^2 mod Q carried with the seam of the other ring", [("void nquot() { ntail(Z1, 1, -1, 1, nullptr, du);", "void nquot() { ntail(Z1, 1, 1, 1, nullptr, du);", 1)]),
 ("host: the last product's end takes the transform of the other ring", [("ntail(Z1, 0, 1, mul, sc, out); }", "ntail(Z1, 1, 1, mul, sc, out); }", 1)]),
 ("host: the doubling of a step not handed to the one kernel", [("ntail(Z1, 0, 1, mul, sc, out); }", "ntail(Z1, 0, 1, 1, nullptr, out); }", 1)]),
]
def tailtests():
    a = subprocess.run(["./mut/m", "--ntt", "--tail", "1", "--dec", "n3000.txt", "--batch", "6", "--selftest-tail"], capture_output=True, text=True).returncode
    if a: return "one kernel against three, 1024 words"
    b = subprocess.run(["./mut/m", "--ntt", "--tail", "2", "--dec", "n_full.txt", "--batch", "3", "--selftest-tail"], capture_output=True, text=True).returncode
    return "the kernel of 1024 threads against three, 65,536 words" if b else ""
def build(text):
    open("mut/m.cu", "w").write(text)
    r = subprocess.run(["g++", "-O2", "-std=c++17", "-DCPU_TEST", "-x", "c++", "mut/m.cu", "-x", "none"] + GM + ["-o", "mut/m"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:600]
# the fourth batch: three numbers of 32,750 bits, the first 600 steps. 1024 words take numbers up to 32,762 bits, so here every
# product wraps around the ring (the three smaller batches fill a fraction of their words, and a fault at the seam of the
# ring changes nothing in them: the first run of the v1.4 faults showed that).
E2E = [["--ntt", "--base", "wsmall/M.hex", "--offs", "77,13,1,-15,-3001,-2000000001"], ["--ntt", "--dec", "r3.txt"], ["--ntt", "--expr", "1", "3229", "1", "1,3,5"], ["--ntt", "--dec", "rbig.txt", "--stop", "600"]]
def e2e():
    out = []
    for args in E2E:
        r = subprocess.run(["./mut/m"] + args, capture_output=True, text=True)
        rows = [tuple(dict(x.split("=", 1) for x in l.split()[1:])[k] for k in ("idx", "verdict", "res64")) for l in r.stdout.splitlines() if l.startswith("GIANT")]
        out.append((r.returncode, rows, "note:" in r.stderr, "GEC ALARM" in r.stderr or "END CHECK ALARM" in r.stderr))
    return out
build(s); ref = e2e(); assert all(rc == 0 and rows and not note and not alarm for rc, rows, note, alarm in ref), ref
print("reference rows:", [len(rows) for _, rows, _, _ in ref], "; verdicts of the third batch:", [r[1] for r in ref[2][1]], "; source md5:", __import__("hashlib").md5(s.encode()).hexdigest(), flush=True)
caught = 0; total = 0
def selftests():
    a = subprocess.run(["./mut/m", "--ntt", "--dec", "n3000.txt", "--batch", "6", "--selftest-ntt"], capture_output=True, text=True).returncode
    b = subprocess.run(["./mut/m", "--ntt", "--dec", "n3000.txt", "--batch", "3", "--selftest-carry"], capture_output=True, text=True).returncode
    big = 0
    if not a and not b: big = subprocess.run(["./mut/m", "--ntt", "--dec", "n_full.txt", "--batch", "6", "--selftest-ntt"], capture_output=True, text=True).returncode
    return "products at 1024 words" if a else "carry" if b else "products at 65,536 words" if big else ""
assert tailtests() == "" and selftests() == "", "the unchanged program fails a self-test"
for what, old, new, cnt in muts:
    assert s.count(old) == cnt, (what, s.count(old)); build(s.replace(old, new)); where = selftests(); total += 1; caught += bool(where)
    print(f"{what:58s} {'caught: ' + where if where else 'NOT caught'}", flush=True)
for what, edits in muts13:
    t = s
    for old, new, cnt in edits:
        assert t.count(old) == cnt, (what, old[:50], t.count(old)); t = t.replace(old, new)
    build(t); where = selftests()
    if not where:
        got = e2e()
        for k, (rc, rows, note, alarm) in enumerate(got):
            kind = ("the window batch", "the unrelated batch", "the batch with a prime", "the batch at the size limit")[k]
            if rc != 0: where = f"{kind} stops (exit {rc})"; break
            if rows != ref[k][1]: where = f"residues of {kind} differ" + (" (with GEC alarms)" if alarm else ""); break
            if note: where = f"its own check (note on stderr), results of {kind} still right"; break
            if alarm: where = f"an alarm in {kind} (the results still right)"; break
    total += 1; caught += bool(where)
    print(f"{what:58s} {'caught: ' + where if where else 'NOT caught'}", flush=True)
for what, edits in muts14:
    t = s
    for old, new, cnt in edits:
        assert t.count(old) == cnt, (what, old[:50], t.count(old)); t = t.replace(old, new)
    build(t); where = tailtests() or selftests()
    if not where:
        got = e2e()
        for k, (rc, rows, note, alarm) in enumerate(got):
            kind = ("the window batch", "the unrelated batch", "the batch with a prime", "the batch at the size limit")[k]
            if rc != 0: where = f"{kind} stops (exit {rc})"; break
            if rows != ref[k][1]: where = f"residues of {kind} differ" + (" (with GEC alarms)" if alarm else ""); break
            if note: where = f"its own check (note on stderr), results of {kind} still right"; break
            if alarm: where = f"an alarm in {kind} (the results still right)"; break
    total += 1; caught += bool(where)
    print(f"{what:62s} {'caught: ' + where if where else 'NOT caught'}", flush=True)
print(f"faults: {total}, caught: {caught}")
