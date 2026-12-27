// sieve_giant.c - the centre M of a giant-gap window and the offsets that survive the sieve (2026-12-23, v0.1)
// Every prime p <= P kills ONE class of offsets: j = r_p (mod p) is composite because M = -r_p (mod p).
//   default classes: r_p = 1 for the first nd primes, r_p = 0 for all others (the k * P#/d design, k set by the classes);
//   --classes FILE : lines "p r" override single primes (a cover from greedy.c).
// M0 = the smallest non-negative solution (Chinese remainder theorem), window t has M = M0 + t * P#.
// Then every prime q in (P, B] kills the offsets j = -M (mod q). Survivors of [-X, X] are written in increasing order.
// usage: sieve_giant --P 1450000 [--nd 8] [--classes cover.txt] [--t 0] --X 32000000 --B 1e10 [--threads 64] --out w1
//   writes w1.M.hex (M in hex), w1.surv (one offset per line), w1.info (the counts)
// build: gcc -O3 -march=native -pthread -o sieve_giant sieve_giant.c -lgmp -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <gmp.h>
typedef unsigned long ul;
static ul P = 0, X = 0, B = 0, tw = 0; static int nd = 8, nth = 1; static const char *clsfn = 0, *outp = 0;
static mpz_t M; static unsigned char *alive; static ul W;                 // W = 2X + 1, index = j + X
static ul *bp; static long nbp;                                           // base primes up to sqrt(B)
static ul seg_next; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static ul nq_total = 0;
#define SEG (1UL << 22)
#ifndef PAIRLIM
#define PAIRLIM (1UL << 32)          /* two primes below this share one big division */
#endif

static ul modinv(ul a, ul p) { long t = 0, nt = 1; long r = (long)p, nr = (long)(a % p); while (nr) { long q = r / nr, x = t - q * nt; t = nt; nt = x; x = r - q * nr; r = nr; nr = x; } return (ul)(t < 0 ? t + (long)p : t); }
static inline void kill_class(ul q, ul m) {          // m = M mod q : offsets j = -m (mod q) die
    ul r = m ? q - m : 0; ul idx = (r + X % q) % q; for (; idx < W; idx += q) alive[idx] = 0;
}
static void *worker(void *arg) {
    (void)arg; unsigned char *seg = malloc(SEG); ul nq = 0; ul pend = 0;
    for (;;) {
        pthread_mutex_lock(&mu); ul lo = seg_next; seg_next += SEG; pthread_mutex_unlock(&mu);
        if (lo > B) break; ul hi = lo + SEG - 1; if (hi > B) hi = B;
        memset(seg, 1, SEG);
        for (long i = 0; i < nbp; i++) { ul p = bp[i]; if (p * p > hi) break; ul s = (lo + p - 1) / p * p; if (s < p * p) s = p * p; for (; s <= hi; s += p) seg[s - lo] = 0; }
        for (ul x = lo; x <= hi; x++) if (seg[x - lo]) { nq++;
            if (x < PAIRLIM) { if (pend) { ul m = mpz_fdiv_ui(M, pend * x); kill_class(pend, m % pend); kill_class(x, m % x); pend = 0; } else pend = x; }
            else { if (pend) { kill_class(pend, mpz_fdiv_ui(M, pend)); pend = 0; } kill_class(x, mpz_fdiv_ui(M, x)); } }
        if (pend) { kill_class(pend, mpz_fdiv_ui(M, pend)); pend = 0; }
    }
    free(seg); pthread_mutex_lock(&mu); nq_total += nq; pthread_mutex_unlock(&mu); return 0;
}
int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--P") && i + 1 < argc) P = (ul)atof(argv[++i]);
        else if (!strcmp(argv[i], "--nd") && i + 1 < argc) nd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--classes") && i + 1 < argc) clsfn = argv[++i];
        else if (!strcmp(argv[i], "--t") && i + 1 < argc) tw = strtoul(argv[++i], 0, 10);
        else if (!strcmp(argv[i], "--X") && i + 1 < argc) X = (ul)atof(argv[++i]);
        else if (!strcmp(argv[i], "--B") && i + 1 < argc) B = (ul)atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) outp = argv[++i];
        else { fprintf(stderr, "unknown or incomplete option %s\n", argv[i]); return 2; }
    }
    if (!P || !X || !B || !outp || B <= P || nth < 1 || nth > 1024) { fprintf(stderr, "need --P --X --B (B > P) --out\n"); return 2; }
    // primes to max(P, sqrt(B))
    ul lim = (ul)sqrt((double)B) + 2; if (lim < P) lim = P;
    char *s = calloc(lim + 1, 1); ul np = 0; for (ul i = 2; i <= lim; i++) if (!s[i]) { np++; for (ul j = i * i; j <= lim; j += i) s[j] = 1; }
    bp = malloc(np * sizeof(ul)); nbp = 0; for (ul i = 2; i <= lim; i++) if (!s[i]) bp[nbp++] = i;
    long nP = 0; while (nP < nbp && bp[nP] <= P) nP++;
    ul *cls = calloc(nP, sizeof(ul)); for (long k = 0; k < nP && k < nd; k++) cls[k] = 1 % bp[k];
    long nover = 0;
    if (clsfn) { FILE *f = fopen(clsfn, "r"); if (!f) { perror(clsfn); return 2; } ul p, r; char line[256];
        while (fgets(line, sizeof line, f)) { if (line[0] == '#' || sscanf(line, "%lu %lu", &p, &r) != 2) continue;
            long lo = 0, hi = nP - 1, at = -1; while (lo <= hi) { long mid = (lo + hi) / 2; if (bp[mid] == p) { at = mid; break; } if (bp[mid] < p) lo = mid + 1; else hi = mid - 1; }
            if (at < 0 || r >= p) { fprintf(stderr, "bad class line: %s", line); return 2; } cls[at] = r; nover++; }
        fclose(f); }
    // M0 by the Chinese remainder theorem: Q = product of the primes on class 0, then Garner steps for the others
    mpz_t prod; mpz_init_set_ui(prod, 1); mpz_init_set_ui(M, 0); long nz = 0;
    for (long k = 0; k < nP; k++) if (!cls[k]) mpz_mul_ui(prod, prod, bp[k]); else nz++;
    for (long k = 0; k < nP; k++) if (cls[k]) { ul p = bp[k], a = p - cls[k];                      // M = -r (mod p)
        ul cur = mpz_fdiv_ui(M, p), pm = mpz_fdiv_ui(prod, p), c = (unsigned __int128)((a + p - cur) % p) * modinv(pm, p) % p;
        mpz_addmul_ui(M, prod, c); mpz_mul_ui(prod, prod, p); }
    if (tw) mpz_addmul_ui(M, prod, tw);                                                           // window t: M0 + t * P#
    for (long k = 0; k < nP; k++) { ul p = bp[k]; if ((mpz_fdiv_ui(M, p) + cls[k]) % p) { fprintf(stderr, "CRT self-check failed at p = %lu\n", p); return 3; } }
    // the window and the primes to P
    W = 2 * X + 1; alive = malloc(W); memset(alive, 1, W);
    for (long k = 0; k < nP; k++) { ul p = bp[k]; for (ul idx = (cls[k] + X % p) % p; idx < W; idx += p) alive[idx] = 0; }
    ul sP = 0; for (ul i = 0; i < W; i++) sP += alive[i];
    if (alive[X]) { fprintf(stderr, "the centre itself survives the sieve to P: no prime sits on class 0?\n"); }
    // primes in (P, B]
    seg_next = P + 1; pthread_t *th = malloc(nth * sizeof(pthread_t));
    for (int i = 0; i < nth; i++) pthread_create(&th[i], 0, worker, 0);
    for (int i = 0; i < nth; i++) pthread_join(th[i], 0);
    ul sB = 0, sR = 0, sL = 0; for (ul i = 0; i < W; i++) if (alive[i]) { sB++; if (i > X) sR++; else if (i < X) sL++; }
    char fn[1024];
    snprintf(fn, sizeof fn, "%s.M.hex", outp); FILE *f = fopen(fn, "w"); if (!f) { perror(fn); return 2; } mpz_out_str(f, 16, M); fputc('\n', f); fclose(f);
    snprintf(fn, sizeof fn, "%s.surv", outp); f = fopen(fn, "w"); if (!f) { perror(fn); return 2; }
    for (ul i = 0; i < W; i++) if (alive[i]) fprintf(f, "%ld\n", (long)i - (long)X); fclose(f);
    double lnn = mpz_sizeinbase(M, 2) * log(2.0);
    snprintf(fn, sizeof fn, "%s.info", outp); f = fopen(fn, "w"); if (!f) { perror(fn); return 2; }
    for (int o = 0; o < 2; o++) { FILE *g = o ? f : stdout;
        fprintf(g, "SIEVE GIANT: P=%lu primes=%ld off_zero=%ld (file lines %ld) t=%lu bits=%zu digits=%.0f X=%lu B=%lu primes_in_(P,B]=%lu\n", P, nP, nz, nover, tw, mpz_sizeinbase(M, 2), lnn / log(10.0), X, B, nq_total);
        fprintf(g, "SIEVE GIANT: survivors after P: %lu, after B: %lu (ratio %.4f, ln P / ln B = %.4f), right %lu, left %lu, centre %s\n", sP, sB, (double)sB / (double)sP, log((double)P) / log((double)B), sR, sL, alive[X] ? "LIVE" : "dead"); }
    fclose(f);
    return alive[X] ? 3 : 0;
}
