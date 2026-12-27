// greedy.c - can a better choice of residue classes thin the window? Every prime p <= P removes ONE class of offsets j in
// [-T, T] (N = M + j, M fixed mod p). Start = the campaign design: j = 1 (mod p) for the first nd primes, j = 0 for the rest
// (M = k*P#/d). Then sweeps of coordinate descent: take one prime out, count the live offsets per class (weight 1 - |j|/T,
// the share of T-long windows that hold the offset), put the prime on the best class. Zero is always a candidate, so a sweep
// never makes it worse. After each sweep: live offsets and the chance that one window ends in a gap >= T (hazard per live
// offset pP = e^gamma ln P / ln n, as gapdist.c).  usage: greedy P nd T sweeps [pmin=2] [classes_out.txt]
// v0.2: 32-bit remainders (about twice as fast), writes the classes as lines "p r" for sieve_giant --classes: every prime
//  that is not on class 0, and the first nd primes in any case (the sieve would otherwise put them on class 1).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static long P, T; static uint8_t *cnt, *inl; static int *lst; static long nl;
static double pP;
// greedy_w.c (2026-12-25): the weight of an offset can be its exact value for the goal instead of the triangle 1 - |j|/T:
// the gain in the chance of a gap >= T when one live offset at that distance is removed, from the cover as it stands,
//  w(d) = P(no prime nearer than d on that side) * [ P(record | that side clean through d) - P(other side clean through T - d) ].
// usage: greedy_w P nd T sweeps pmin classes_out.txt wmode [refresh [start_classes.txt]]  wmode 0 = triangle (greedy.c),
// 1 = exact weights, worked out again at the start of every sweep and after every "refresh" primes (0 = only at the start
// of a sweep). start_classes.txt = a cover written by greedy or greedy_w (lines "p r"; a prime not listed is on class 0):
// the search starts from it instead of the campaign design.
static float *wR, *wL; static int wmode = 0;
static void weights(void) {
    int *cR = calloc(T + 2, sizeof(int)), *cL = calloc(T + 2, sizeof(int)); double *Z = malloc(sizeof(double) * (T + 2)), eh = exp(-pP), mx = 0;
    for (long x = 1; x <= T; x++) { cR[x] = cR[x - 1] + (cnt[T + x] == 0); cL[x] = cL[x - 1] + (cnt[T - x] == 0); }
    for (int side = 0; side < 2; side++) { int *cA = side ? cL : cR, *cB = side ? cR : cL; float *w = side ? wL : wR;
        Z[T] = 1.0;  // Z[d] = chance of a record when this side is clean through distance d
        for (long d = T - 1; d >= 0; d--) { long x = d + 1; int live = cA[x] != cA[x - 1]; Z[d] = live ? eh * Z[d + 1] + (1 - eh) * exp(-pP * cB[T - x]) : Z[d + 1]; }
        for (long d = 1; d <= T; d++) { double v = exp(-pP * cA[d - 1]) * (Z[d] - exp(-pP * cB[T - d])); if (v < 0) v = 0; w[d] = (float)v; if (v > mx) mx = v; } }
    for (long d = 1; d <= T; d++) { wR[d] = (float)(wR[d] / mx); wL[d] = (float)(wL[d] / mx); }
    free(cR); free(cL); free(Z);
}
static void report(const char *tag, long moved) {
    long S = 0, Sh = 0; double W = 0; int *cR = calloc(T + 2, sizeof(int)), *cL = calloc(T + 2, sizeof(int));
    for (long x = 1; x <= T; x++) { int r = cnt[T + x] == 0, l = cnt[T - x] == 0; cR[x] = cR[x - 1] + r; cL[x] = cL[x - 1] + l; S += r + l; if (2 * x <= T) Sh += r + l; W += (r + l) * (1.0 - (double)x / T); }
    double pr = exp(-pP * cR[T]);
    for (long j = 1; j <= T; j++) if (cR[j] != cR[j - 1]) pr += exp(-pP * cR[j - 1]) * (1 - exp(-pP)) * exp(-pP * cL[T - j]);
    printf("%-10s live in +-T: %ld  in +-T/2: %ld  weighted: %.0f  E(+-T/2)=%.3f  record chance per window %.1f%%  primes moved %ld  centre %s\n", tag, S, Sh, W, pP * Sh, 100 * pr, moved, cnt[T] ? "dead" : "LIVE");
    fflush(stdout); free(cR); free(cL);
}
int main(int argc, char **argv) {
    P = atol(argv[1]); int nd = atoi(argv[2]); T = atol(argv[3]); int sweeps = atoi(argv[4]); long pmin = argc > 5 ? atol(argv[5]) : 2; const char *outfn = argc > 6 ? argv[6] : 0; wmode = argc > 7 ? atoi(argv[7]) : 0; long refresh = argc > 8 ? atol(argv[8]) : 0; const char *startfn = argc > 9 ? argv[9] : 0;
    char *s = calloc(P + 1, 1); long np = 0; int *pr = malloc(sizeof(int) * 200000), *cls = malloc(sizeof(int) * 200000); double th = 0, lnd = 0;
    for (long i = 2; i <= P; i++) if (!s[i]) { for (long j = i * i; j <= P; j += i) s[j] = 1; th += log((double)i); if (np < nd) lnd += log((double)i); pr[np] = (int)i; cls[np] = np < nd ? 1 % (int)i : 0; np++; }
    double lnn = th - lnd + log(1e3); pP = exp(0.5772156649015329) * log((double)P) / lnn;
    if (startfn) { FILE *f = fopen(startfn, "r"); if (!f) { perror(startfn); return 2; } char line[256]; long got = 0, bad = 0;
        for (long k = 0; k < np; k++) cls[k] = 0;
        while (fgets(line, sizeof line, f)) { long p, r; if (line[0] == '#' || sscanf(line, "%ld %ld", &p, &r) != 2) continue;
            long lo = 0, hi = np - 1, k = -1; while (lo <= hi) { long mid = (lo + hi) / 2; if (pr[mid] == p) { k = mid; break; } if (pr[mid] < p) lo = mid + 1; else hi = mid - 1; }
            if (k < 0 || r < 0 || r >= p) { bad++; continue; } cls[k] = (int)r; got++; }
        fclose(f); printf("start from %s: %ld classes read, %ld lines not understood\n", startfn, got, bad); fflush(stdout); if (bad || !got) return 2; }
    long Lw = 2 * T + 1; cnt = calloc(Lw, 1); inl = calloc(Lw, 1); lst = malloc(sizeof(int) * 40000000L); nl = 0;
    for (long k = 0; k < np; k++) { long p = pr[k]; long first = ((cls[k] - (-T)) % p + p) % p;  // idx = j + T, j = cls (mod p)
        first = ((cls[k] + T) % p + p) % p; for (long x = first; x < Lw; x += p) if (cnt[x] < 255) cnt[x]++; }
    for (long x = 0; x < Lw; x++) if (!cnt[x]) { lst[nl++] = (int)x; inl[x] = 1; }
    printf("P=%ld d=%d# T=%ld ln n=%.0f primes=%ld\n", P, pr[nd - 1], T, lnn, np); report("start", 0);
    float *hist = calloc(P + 1, sizeof(float)); int *touched = malloc(sizeof(int) * 40000000L);
    wR = calloc(T + 2, sizeof(float)); wL = calloc(T + 2, sizeof(float));
    for (int sw = 1; sw <= sweeps; sw++) { long moved = 0, done = 0;
        if (wmode) weights();
        for (long k = np - 1; k >= 0; k--) { long p = pr[k]; if (p < pmin) continue; int c = cls[k];
            if (wmode && refresh && ++done % refresh == 0) weights();
            long first = ((c + T) % p + p) % p;
            for (long x = first; x < Lw; x += p) if (cnt[x] < 255 && --cnt[x] == 0 && !inl[x]) { lst[nl++] = (int)x; inl[x] = 1; }
            long Tm = T % p, nt = 0, w = 0;
            for (long i = 0; i < nl; i++) { int x = lst[i]; if (cnt[x]) { inl[x] = 0; continue; } lst[w++] = x;
                unsigned pu = (unsigned)p, r = ((unsigned)x % pu + pu - (unsigned)Tm) % pu; if (hist[r] == 0) touched[nt++] = (int)r; long a = x > T ? x - T : T - x; hist[r] += (wmode ? (x > T ? wR[a] : x < T ? wL[a] : 1.0f) : 1.0f - (float)a / T) + 1e-6f; }
            nl = w; int best = c; float bv = hist[c] + 1e-4f;  // keep the class unless another is clearly better
            for (long i = 0; i < nt; i++) if (hist[touched[i]] > bv) { bv = hist[touched[i]]; best = touched[i]; }
            for (long i = 0; i < nt; i++) hist[touched[i]] = 0;
            if (best != c) { moved++; cls[k] = best; }
            first = ((best + T) % p + p) % p; for (long x = first; x < Lw; x += p) if (cnt[x] < 255) cnt[x]++;
        }
        char tag[32]; sprintf(tag, "sweep %d", sw); report(tag, moved);
        if (outfn) { FILE *f = fopen(outfn, "w"); if (!f) { perror(outfn); return 2; }  // written after every sweep, so a stopped search leaves its last cover
            fprintf(f, "# classes off zero, greedy_w.c P=%ld nd=%d T=%ld sweeps=%d wmode=%d start=%s\n", P, nd, T, sw, wmode, startfn ? startfn : "design");
            for (long k = 0; k < np; k++) if (cls[k] || k < nd) fprintf(f, "%d %d\n", pr[k], cls[k]); fclose(f); }  // the first nd primes always, also on class 0
        if (!moved) break; }
    long nz = 0; for (long k = 0; k < np; k++) if (cls[k]) nz++; printf("primes off the zero class at the end: %ld of %ld\n", nz, np);
    return 0; }
