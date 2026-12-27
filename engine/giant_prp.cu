// giant_prp.cu - GPU base-2 Fermat PRP test for general moduli, several candidates per card (v1.4, 2026-12-25)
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
// v0.9.1: the propagation kernel written out for 4 passes (k_prop4): registers only. See its comment for the measurement that asked for it.
// v0.9: THE CARRY IN INTEGERS. The first run of v0.8 on an RTX 5090 measured what bounds a step: the card does double-
//       precision arithmetic at 1/70 of its single-precision rate (768 G operations a second), every transform pass costs
//       exactly its count of double-precision operations at that rate, and the carry, where each thread rounded five
//       coefficients, was 37% of a step. Now every coefficient is rounded once (k_round) and the propagation runs on
//       integers (k_prop). Same digits as before, bit for bit; the doubling of a set exponent bit is an integer factor.
// v0.8: --fused: OUR OWN TRANSFORM in place of cuFFT, for all seven transforms of a step. The m x m points of a transform
//       (m = 32 .. 256, so L/2 = 1024, 4096, 16384 or 65536 points) are done in TWO passes, each pass doing log2(m) radix-2
//       stages on 1024 points in the shared memory of one block: pass 1 = the m-point transforms down the columns (with the
//       input gathered on the way: the twist of a negacyclic product, or the even/odd packing of a cyclic one), times the
//       twist w_n^(b d) of the two-pass split; pass 2 = the m-point transforms along the rows. Decimation in frequency
//       forward, decimation in time back, so no reordering pass: the spectrum sits in a fixed permuted order (point
//       k = c m + d at row rev(d), column rev(c)) and every pointwise kernel works in that order.
//       The cyclic product of L real words uses the packing z[j] = x[2j] + i x[2j+1] and one transform of L/2 points; the
//       pointwise kernel k_pair then combines points k and n - k (the spectrum of the L real words is E +- w^k O with
//       E, O from Z[k] and conj Z[n-k]). The negacyclic product uses the twist as in v0.7. The formulas were first checked
//       in numpy (two_pass layout, round trip, pair formula, twist), then here against GMP through the gates.
//       --selftest-fft: the fused transform alone against a plain host FFT, and its round trip. Without --fused the
//       program is v0.7 (cuFFT).
// v0.7: WRAPAROUND PRODUCTS. Every product of a ladder step is a product modulo 2^h + 1 or modulo 2^h - 1 (h = 16 L bits,
//       L words), so no transform is zero-padded: a number of L words is multiplied with transforms of L words, half the
//       length of v0.5. The reduction is McLaughlin's form of Montgomery's (Math. Comp. 73 (2004) 899-906), arranged so that
//       nothing is compared or subtracted on the device:
//           u = x^2 mod Q,   m = u * N'' mod Q             Q = 2^h + 1,  N'' = -1/N mod Q      (two negacyclic products)
//           A = x^2 + m N is a multiple of Q,   t = A / Q
//           A mod (2^h - 1) = 2 t,  because Q = 2 mod (2^h - 1)                                   (one cyclic sum of products)
//       |2 t| <= 2 N (1 + tiny) is far below 2^(h-1) (h >= bits(N) + 6), so the balanced digits of A mod (2^h - 1) ARE the
//       integer 2 t. One step: x -> s * x^2 / rho mod N, rho = Q / 2 mod N, s = 1 or 2 (the doubling of a set exponent bit,
//       folded into the last carry pass). x may be negative: the digits are signed, |x| stays below 2.5 N.
//       Transforms per step: 7 of L words (4 negacyclic, 3 cyclic) against 6 of 2 L words in v0.5.
//       A negacyclic product of L real words is a cyclic product of L/2 complex points after the twist
//       z[j] = (x[j] + i x[j + L/2]) * w^j, w = exp(i pi / L) (right-angle convolution); the untwist is done inside the
//       carry kernel. The carry kernel now works on a ring: the carry out of the top word comes back into word 0 with sign
//       +1 (mod 2^h - 1) or -1 (mod 2^h + 1).
//       The exact model of this arithmetic is mcl_ref.py (integers only, checked against pow()).
//       A candidate that shares a factor with 2^h + 1 has no N'': the program says so and stops (2^h + 1 is a Fermat number
//       here; its factors are rare and large).
//       --stop K: only the first K ladder steps; prints the residue of 2^(top K+1 bits of N-1) with verdict=PARTIAL. A check
//       of the arithmetic at full size against GMP that the CPU twin can run in minutes.
//       The Gerbicz-Li check, the batch, the graphs, the ladder and the output line are those of v0.5.
// v0.5: Gerbicz-Li check in the ladder (on by default). Blocks of Lb steps; after block t the state is u_t = u_(t-1)^(2^Lb) *
//       2^(c_t), c_t = the exponent bits of the block. Running product D_t = u_0 * u_1 * ... * u_t (one multiplication per
//       block). Every `span` blocks and at the end: D_t must equal u_0 * (D_(t-1) * 2^H)^(2^Lb) * 2^Lo with C = c_1 + ... +
//       c_t = H * 2^Lb + Lo, computed by Lb more squarings and compared mod N on the host. A mismatch = GEC ALARM, the batch
//       goes back to the last checkpoint. The first S mod Lb steps (before u_0) are computed twice and compared.
//       --gec L (block length, default 1000, 0 = off; shortened to sqrt(steps/2) for small numbers), --gec-span B (default 500),
//       --inject STEP (adds 1 to one digit of candidate 0 at that step: the drill).
// v0.4: K candidates of equal word count in one batched cuFFT plan; the carry pass is ONE kernel: thread (c, pos) redoes the
//       split and the npass - 1 propagation rounds of its npass upstream neighbours and ADDS the last carry without splitting
//       (v0.4.1), so no carry is ever dropped: digits may sit one or two units outside the balanced range, the number is exact.
// v0.5.1: --base M.hex --offs j1,j2,... : N = M + j with M read from a file (hex), for windows whose centre has no formula.
// Measured on an idle RTX 5090, 629,167 digits, batch 64: v0.5 = 0.178 ms per candidate-step (transforms of 2^18 words).
// Arithmetic: balanced 16-bit digits in double precision, cuFFT transforms (D2Z / Z2D of L words, Z2Z of L/2 points), lazy
// reduction, host-side exponent ladder (base 2, left to right: a set bit doubles).
// usage: giant_prp --dec N.txt | --expr k P d j[,j2,...] | --base M.hex --offs j[,j2,...]  [--batch K] [--device D] [--check 1000] [--passes 4] [--profile 50] [--nograph] [--selftest-carry] [--gec 1000] [--gec-span 500] [--inject STEP] [--stop K] [--fused] [--selftest-fft] [--ntt] [--selftest-ntt] [--cthreads 256|512] [--tail 0|1|2] [--smpad BYTES] [--selftest-tail] [--sustain S] [--out res.txt]
//   --dec: one decimal N per line (all the same bit length);  --expr: N = k * P#/d + j for every j of the list
//   --batch K: with ONE number given, run K copies of it (timing and --profile)
//   --tail 0|1|2 (with --ntt): the end of a product in three kernels, in one kernel of 512 threads (default), or in one
//       kernel of 1024 threads (L = 65536 words; other sizes run 1);  --selftest-tail: that one kernel against the three
//   --smpad BYTES (with --ntt): the three transform kernels are launched with BYTES of shared memory they do not use, so
//       that fewer blocks fit a multiprocessor (for measuring what a multiprocessor gets done with fewer blocks on it)
// output, one line per candidate:
//   GIANT idx=<i> bits=<bits> words=<L> L=<L> batch=<K> steps=<s> time=<s> ms/step=<per batch step> ms/cand=<ms/step / K> maxerr=<e> gec=<alarms>/<checks> kern=<cufft|fused|ntt|ntt_t1|ntt_t2> verdict=<PRP|composite|PARTIAL> res64=<hex>
// build: nvcc -O3 -arch=sm_120 -o giant_prp giant_prp.cu -lcufft -lgmp      CPU twin: g++ -O2 -std=c++17 -DCPU_TEST -x c++ giant_prp.cu -x none -lgmp -o giant_prp_cpu
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <complex>
#include <map>
#include <algorithm>
#include <gmp.h>
// a plain host FFT (twiddles from a table): the reference of --selftest-fft, and cuFFT's stand-in in the CPU twin
static void fft_c(std::complex<double> *a, size_t n, bool inverse) {        // unnormalized, forward = exp(-2 pi i jk / n) like cuFFT
    static std::map<size_t, std::vector<std::complex<double>>> tabs;
    std::vector<std::complex<double>> &tw = tabs[n];
    if (tw.empty()) { tw.resize(n / 2 + 1); for (size_t k = 0; k <= n / 2; k++) { double ang = -2.0 * M_PI * (double)k / (double)n; tw[k] = {cos(ang), sin(ang)}; } }
    for (size_t i = 1, j = 0; i < n; i++) { size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) std::swap(a[i], a[j]); }
    for (size_t len = 2; len <= n; len <<= 1) { size_t st = n / len;
        for (size_t i = 0; i < n; i += len) for (size_t j = 0; j < len / 2; j++) { std::complex<double> w = inverse ? std::conj(tw[j * st]) : tw[j * st];
            auto u = a[i + j], v = a[i + j + len / 2] * w; a[i + j] = u + v; a[i + j + len / 2] = u - v; } }
}
#ifndef CPU_TEST
#include <cuda_runtime.h>
#include <cufft.h>
#define LAUNCH(k, nb, args) k<<<nb, 256, 0, strm>>>args
#define LAUNCHB(k, nb, args) k<<<nb, 256, 0, strm>>>args
#define LAUNCHC(k, nb, nt, args) k<<<nb, nt, 0, strm>>>args
#define LAUNCHD(k, nb, nt, bytes, args) k<<<nb, nt, bytes, strm>>>args
#define SHDYN extern __shared__ unsigned sdyn_[]; unsigned *const s = sdyn_, *const sw = sdyn_ + 24576;
#define SHARED __shared__
#define TDECL const unsigned t = threadIdx.x;
#define TFOR
#define TSYNC __syncthreads();
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CF(x) do { cufftResult r_ = (x); if (r_ != CUFFT_SUCCESS) { fprintf(stderr, "cuFFT error %d at %s:%d\n", (int)r_, __FILE__, __LINE__); exit(2); } } while (0)
#else
// ---- CPU twin (g++ -DCPU_TEST): the same host logic and the same kernels, run as loops; a plain complex FFT in place of cuFFT
//      (twiddles from a table, so it is accurate at any length; one step at 2^17 words takes about 0.2 s).
#define __global__
#define __device__
struct dim3_ { unsigned x; }; static dim3_ blockIdx, blockDim = {256}, threadIdx;
#define LAUNCH(k, nb, args) do { for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; for (unsigned t_ = 0; t_ < 256; t_++) { threadIdx.x = t_; k args; } } } while (0)
// kernels that use shared memory are written in phases: TFOR { what every thread does } TSYNC. On the card a phase is the
// kernel text between two __syncthreads(); here it is a loop over the 256 threads of the block, one phase after the other.
#define LAUNCHB(k, nb, args) do { for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } } while (0)
#define LAUNCHC(k, nb, nt, args) do { blockDim.x = (unsigned)(nt); for (size_t b_ = 0; b_ < (size_t)(nb); b_++) { blockIdx.x = (unsigned)b_; k args; } blockDim.x = 256; } while (0)
#define LAUNCHD(k, nb, nt, bytes, args) LAUNCHC(k, nb, nt, args)
// the twin fills the shared memory of a block with junk that differs from block to block before the block starts, as a card
// hands it over: a word that a kernel reads without having written it then gives wrong results here too
#define SHDYN static unsigned sdyn_[3 * 8192 + 384]; for (unsigned q_ = 0; q_ < 3 * 8192 + 384; q_++) sdyn_[q_] = 0xDEADBEEFu + 2654435761u * (q_ + 977u * blockIdx.x); unsigned *const s = sdyn_, *const sw = sdyn_ + 24576;
#define SHARED static
#define TDECL
#ifndef TORDER
#define TFOR for (unsigned t = 0; t < blockDim.x; t++)
#elif TORDER == 1
#define TFOR for (unsigned t_ = 0, t = blockDim.x - 1; t_ < blockDim.x; t_++, t--)
#else
#define TFOR for (unsigned t_ = 0, t = 77 % blockDim.x; t_ < blockDim.x; t_++, t = (t + 389) % blockDim.x)
#endif
#define TSYNC
typedef int cudaStream_t; typedef int cudaGraph_t; typedef int cudaGraphExec_t;
static inline int atomicMax(int *p, int v) { int o = *p; if (v > o) *p = v; return o; }
static inline int atomicAdd(int *p, int v) { int o = *p; *p += v; return o; }
typedef int cudaError_t; static const cudaError_t cudaSuccess = 0; enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
static inline cudaError_t cudaSetDevice(int) { return 0; }
template <class T> static inline cudaError_t cudaMalloc(T **p, size_t n) { *p = (T *)calloc(n, 1); return 0; }
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return 0; }
static inline cudaError_t cudaMemset(void *d, int v, size_t n) { memset(d, v, n); return 0; }
static inline cudaError_t cudaDeviceSynchronize() { return 0; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return 0; }
static inline const char *cudaGetErrorString(cudaError_t) { return "cpu"; }
struct cufftDoubleComplex { double x, y; }; struct cufftHandle { size_t L; int K; }; typedef int cufftResult; static const cufftResult CUFFT_SUCCESS = 0;
enum { CUFFT_D2Z = 1, CUFFT_Z2D = 2, CUFFT_Z2Z = 3 }; enum { CUFFT_FORWARD = -1, CUFFT_INVERSE = 1 };
static inline cufftResult cufftPlanMany(cufftHandle *h, int, int *n, int *, int, int, int *, int, int, int, int batch) { h->L = (size_t)*n; h->K = batch; return 0; }
static inline cudaError_t cudaStreamCreate(cudaStream_t *s) { *s = 0; return 0; }
static inline cufftResult cufftSetStream(cufftHandle, cudaStream_t) { return 0; }
static inline cufftResult cufftExecD2Z(cufftHandle h, double *in, cufftDoubleComplex *out) {        // batch = h.K
    size_t L = h.L, Lc = L / 2 + 1; std::vector<std::complex<double>> a(L);
    for (int c = 0; c < h.K; c++) { for (size_t i = 0; i < L; i++) a[i] = in[c * L + i]; fft_c(a.data(), L, false);
        for (size_t i = 0; i < Lc; i++) { out[c * Lc + i].x = a[i].real(); out[c * Lc + i].y = a[i].imag(); } }
    return 0;
}
static inline cufftResult cufftExecZ2D(cufftHandle h, cufftDoubleComplex *in, double *out) {
    size_t L = h.L, Lc = L / 2 + 1; std::vector<std::complex<double>> a(L);
    for (int c = 0; c < h.K; c++) { for (size_t i = 0; i < Lc; i++) a[i] = {in[c * Lc + i].x, in[c * Lc + i].y};
        for (size_t i = Lc; i < L; i++) a[i] = std::conj(a[L - i]);
        fft_c(a.data(), L, true);
        for (size_t i = 0; i < L; i++) out[c * L + i] = a[i].real(); }
    return 0;
}
static inline cufftResult cufftExecZ2Z(cufftHandle h, cufftDoubleComplex *in, cufftDoubleComplex *out, int dir) {
    size_t n = h.L; std::vector<std::complex<double>> a(n);
    for (int c = 0; c < h.K; c++) { for (size_t i = 0; i < n; i++) a[i] = {in[c * n + i].x, in[c * n + i].y}; fft_c(a.data(), n, dir == CUFFT_INVERSE);
        for (size_t i = 0; i < n; i++) { out[c * n + i].x = a[i].real(); out[c * n + i].y = a[i].imag(); } }
    return 0;
}
#define CK(x) do { (void)(x); } while (0)
#define CF(x) do { (void)(x); } while (0)
#endif

// ---------------------------------------------------------------- device kernels (index i runs over K * n entries, candidate c = i / n)
__global__ void k_mul_scale(cufftDoubleComplex *a, const cufftDoubleComplex *b, size_t n, double s) {          // a = a * b * s
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    double ax = a[i].x, ay = a[i].y, bx = b[i].x, by = b[i].y;
    a[i].x = (ax * bx - ay * by) * s; a[i].y = (ax * by + ay * bx) * s;
}
__global__ void k_sqr_scale(cufftDoubleComplex *a, size_t n, double s) {                                        // a = a^2 * s
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    double ax = a[i].x, ay = a[i].y; a[i].x = (ax * ax - ay * ay) * s; a[i].y = (2.0 * ax * ay) * s;
}
// a = (a * b + c * d) * s: the spectrum of x y + m N. b = nullptr means b = a (a square).
__global__ void k_addmul_scale(cufftDoubleComplex *a, const cufftDoubleComplex *b, const cufftDoubleComplex *c, const cufftDoubleComplex *d, size_t n, double s) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= n) return;
    double ax = a[i].x, ay = a[i].y, bx = b ? b[i].x : ax, by = b ? b[i].y : ay, cx = c[i].x, cy = c[i].y, dx = d[i].x, dy = d[i].y;
    a[i].x = (ax * bx - ay * by + cx * dx - cy * dy) * s; a[i].y = (ax * by + ay * bx + cx * dy + cy * dx) * s;
}
// The twist before a negacyclic transform: L real words of every candidate -> L/2 complex points, z[j] = (x[j] + i x[j + L/2]) * w[j].
__global__ void k_twist(const double *x, const cufftDoubleComplex *w, cufftDoubleComplex *z, size_t Lh, size_t toth) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= toth) return;
    size_t c = i / Lh, j = i - c * Lh; double a = x[2 * c * Lh + j], b = x[2 * c * Lh + j + Lh], wx = w[j].x, wy = w[j].y;
    z[i].x = a * wx - b * wy; z[i].y = a * wy + b * wx;
}
// The carry pass on a ring of L words per candidate, in two launches (v0.9).
// k_round: every coefficient is rounded ONCE. The coefficient at word p is a[p] (pk = 0: a cyclic result of cuFFT), the
// untwisted negacyclic result (pk = 1: Re or Im of g[p mod L/2] * conj(w[p mod L/2])), or Re / Im of g[p / 2] (pk = 2: a
// cyclic result in the even/odd packing of --fused). Its distance to the nearest integer goes to maxerr[c] (scaled 1e6);
// that integer times mul [* sc[c]] (1 or 2: the doubling of a set exponent bit, exact in integers) is stored in X.
__global__ void k_round(const double *a, const cufftDoubleComplex *g, const cufftDoubleComplex *w, int pk, const double *sc, long long mul,
                        int lgL, size_t tot, int *maxerr, long long *X) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t L = (size_t)1 << lgL, Lh = L >> 1, c = i >> lgL, p = i & (L - 1); double v;
    if (pk == 1) { size_t j = p < Lh ? p : p - Lh; double gx = g[c * Lh + j].x, gy = g[c * Lh + j].y, wx = w[j].x, wy = w[j].y; v = p < Lh ? gx * wx + gy * wy : gy * wx - gx * wy; }
    else if (pk == 2) v = (p & 1) ? g[c * Lh + (p >> 1)].y : g[c * Lh + (p >> 1)].x;
    else v = a[i];
    double r = rint(v); int ei = (int)(fabs(v - r) * 1000000.0); if (ei > maxerr[c]) atomicMax(&maxerr[c], ei);
    long long x = (long long)r * mul; if (sc) x *= (long long)sc[c];
    X[i] = x;
}
// k_prop: the propagation, integers only. Thread (c, pos) takes the R + 1 integers pos-R .. pos (indices mod L), splits
// them into balanced digit + carry, runs R - 1 propagation rounds on that small triangle and then ADDS the last incoming
// carry without splitting: nothing is dropped, the digit is in [-B/2 - 2, B/2 + 2] and the number is exact mod
// 2^h - sigma. A carry that leaves word L - 1 enters word 0 multiplied by sigma (+1: modulo 2^h - 1, -1: modulo 2^h + 1);
// every thread applies it at the same place, so all threads see the same digits. Bounds for |coefficient| <= 2^49 (two
// products of 2^17 words, doubled), W = 16: carry 2^33 after the split, 2^17 + 1 after round 1, 3 after round 2, 1 after
// round 3: R = 4 is exact. flag[c] counts last carries above 2 (R too small).
// Until v0.8 this was one kernel in which every thread rounded its R + 1 upstream coefficients itself: five
// double-precision roundings per word. Measured on an RTX 5090 (2026-12-24): double-precision operations run at 1/70 of
// the single-precision rate, and that carry was 37% of a step (9.4 us per candidate; a whole transform pass is 2.7 to 3.7).
__global__ void k_prop(const long long *X, int lgL, size_t tot, int W, int R, long long sigma, int *flag, double *out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t L = (size_t)1 << lgL, c = i >> lgL, pos = i & (L - 1);
    long long B = 1LL << W, h = B >> 1, d[9], cy[9];
    int tb = pos < (size_t)R ? R - 1 - (int)pos : -1;          // the slot (0 .. R-1) that holds word L - 1, if the triangle crosses the seam
    for (int t = 0; t <= R; t++) { size_t p = pos + t >= (size_t)R ? pos + t - R : pos + t + L - R; long long x = X[(c << lgL) + p], lo = x & (B - 1); if (lo >= h) lo -= B; d[t] = lo; cy[t] = (x - lo) >> W; }
    for (int r = 1; r < R; r++) for (int t = R; t >= r; t--) { long long x = d[t] + (t - 1 == tb ? sigma * cy[t - 1] : cy[t - 1]); long long lo = x & (B - 1); if (lo >= h) lo -= B; d[t] = lo; cy[t] = (x - lo) >> W; }
    long long cin = R - 1 == tb ? sigma * cy[R - 1] : cy[R - 1]; if (cin > 2 || cin < -2) atomicAdd(&flag[c], 1);
    out[i] = (double)(d[R] + cin);
}
// k_prop4: k_prop for R = 4 and W = 16 with nothing but registers (v0.9.1). The first run of v0.9 on the card timed the two
// carry kernels apart: the rounding 1.7 us per candidate, the propagation 8.9. In k_prop the loop lengths are run-time
// values, so the compiler cannot unroll the triangle and keeps d[] and cy[] in the thread's local memory: about fifty
// memory accesses per word. Here the fourteen splits are written out on ten scalars. Slots 0 .. 4 are the words
// pos-4 .. pos; the carry out of slot t goes into slot t + 1 and is negated when slot t is word L - 1 of a ring
// modulo 2^h + 1 (mask m_t = -1). The result is the same as k_prop's, bit for bit (--selftest-carry compares them).
#define SPLIT16(x, lo, cy) { lo = (x) & 0xFFFF; if (lo >= 0x8000) lo -= 0x10000; cy = ((x) - lo) >> 16; }
#define NEGIF(c, m) (((c) ^ (m)) - (m))
__global__ void k_prop4(const long long *X, int lgL, size_t tot, long long sigma, int *flag, double *out) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t L = (size_t)1 << lgL, base = i & ~(L - 1), pos = i & (L - 1);
    const long long neg = sigma < 0 ? -1 : 0, m0 = pos == 3 ? neg : 0, m1 = pos == 2 ? neg : 0, m2 = pos == 1 ? neg : 0, m3 = pos == 0 ? neg : 0;
    const long long x0 = X[base + ((pos + L - 4) & (L - 1))], x1 = X[base + ((pos + L - 3) & (L - 1))], x2 = X[base + ((pos + L - 2) & (L - 1))], x3 = X[base + ((pos + L - 1) & (L - 1))], x4 = X[i];
    long long d0, d1, d2, d3, d4, c0, c1, c2, c3, c4, y;
    SPLIT16(x0, d0, c0) SPLIT16(x1, d1, c1) SPLIT16(x2, d2, c2) SPLIT16(x3, d3, c3) SPLIT16(x4, d4, c4)
    y = d4 + NEGIF(c3, m3); SPLIT16(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT16(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT16(y, d2, c2)  y = d1 + NEGIF(c0, m0); SPLIT16(y, d1, c1)   // round 1: slots 4, 3, 2, 1
    y = d4 + NEGIF(c3, m3); SPLIT16(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT16(y, d3, c3)  y = d2 + NEGIF(c1, m1); SPLIT16(y, d2, c2)                                              // round 2: slots 4, 3, 2
    y = d4 + NEGIF(c3, m3); SPLIT16(y, d4, c4)  y = d3 + NEGIF(c2, m2); SPLIT16(y, d3, c3)                                                                                         // round 3: slots 4, 3
    const long long cin = NEGIF(c3, m3); if (cin > 2 || cin < -2) atomicAdd(&flag[i >> lgL], 1);
    (void)d0; (void)c4; out[i] = (double)(d4 + cin);
}

// ---- the fused transform (--fused). n = m * m points per candidate, idx = row * m + col, 1024 points per block.
// The stages of the 1024 / m transforms of m points that sit in s[line * m + pos]: 512 butterflies a stage, two per thread.
#define FFT_STAGES(s, lg, tm, inverse) \
    for (int st_ = 0; st_ < (lg); st_++) { const int ls_ = (inverse) ? st_ : (lg) - 1 - st_; const unsigned sp_ = 1u << ls_; /* the span of this stage */ \
        TFOR { for (unsigned q_ = 0; q_ < 2; q_++) { unsigned be_ = t + 256 * q_, ln_ = be_ >> ((lg) - 1), i_ = be_ & ((1u << ((lg) - 1)) - 1), lo_ = (ln_ << (lg)) + ((i_ >> ls_) << (ls_ + 1)) + (i_ & (sp_ - 1)), hi_ = lo_ + sp_; \
            cufftDoubleComplex w_ = tm[(i_ & (sp_ - 1)) << ((lg) - 1 - ls_)], u_ = s[lo_], v_ = s[hi_]; \
            if (!(inverse)) { double dx_ = u_.x - v_.x, dy_ = u_.y - v_.y; s[lo_].x = u_.x + v_.x; s[lo_].y = u_.y + v_.y; s[hi_].x = dx_ * w_.x - dy_ * w_.y; s[hi_].y = dx_ * w_.y + dy_ * w_.x; } \
            else { double vx_ = v_.x * w_.x + v_.y * w_.y, vy_ = v_.y * w_.x - v_.x * w_.y; s[lo_].x = u_.x + vx_; s[lo_].y = u_.y + vy_; s[hi_].x = u_.x - vx_; s[hi_].y = u_.y - vy_; } } } TSYNC }
// Pass over the columns. Forward: gather the input (pack 0: the complex array z itself; 1: the twist of L real words,
// (x[j] + i x[j + n]) * wn[j]; 2: the even/odd pairs x[2j] + i x[2j + 1]), transform down the rows of 1024 / m columns,
// multiply row position a of column b by tn[b * rev(a)] (the twist of the two-pass split: the output index of a column
// transform sits bit-reversed), store. Inverse: undo that twist, transform back, store.
__global__ void k_cols(cufftDoubleComplex *z, const double *x, int pack, const cufftDoubleComplex *wn, const cufftDoubleComplex *tm, const cufftDoubleComplex *tn, const unsigned *rev, int lg, int inverse) {
    SHARED cufftDoubleComplex s[1024]; TDECL
    const unsigned m = 1u << lg, G = 1024u >> lg; const size_t c = blockIdx.x >> (2 * lg - 10), n = (size_t)m * m; const unsigned g = blockIdx.x & ((1u << (2 * lg - 10)) - 1);
    TFOR { for (unsigned q = 0; q < 4; q++) { unsigned e = t + 256 * q, line = e >> lg, a = e & (m - 1), b = g * G + line; size_t idx = ((size_t)a << lg) + b; cufftDoubleComplex v;
        if (inverse) { cufftDoubleComplex y = z[c * n + idx], w = tn[(size_t)b * rev[a]]; v.x = y.x * w.x + y.y * w.y; v.y = y.y * w.x - y.x * w.y; }
        else if (pack == 0) v = z[c * n + idx];
        else if (pack == 1) { double p = x[2 * c * n + idx], r = x[2 * c * n + idx + n], wx = wn[idx].x, wy = wn[idx].y; v.x = p * wx - r * wy; v.y = p * wy + r * wx; }
        else { v.x = x[2 * c * n + 2 * idx]; v.y = x[2 * c * n + 2 * idx + 1]; }
        s[e] = v; } } TSYNC
    FFT_STAGES(s, lg, tm, inverse)
    TFOR { for (unsigned q = 0; q < 4; q++) { unsigned e = t + 256 * q, line = e >> lg, a = e & (m - 1), b = g * G + line; size_t idx = ((size_t)a << lg) + b; cufftDoubleComplex v = s[e];
        if (!inverse) { cufftDoubleComplex w = tn[(size_t)b * rev[a]]; double vx = v.x * w.x - v.y * w.y; v.y = v.x * w.y + v.y * w.x; v.x = vx; }
        z[c * n + idx] = v; } } TSYNC
}
// Pass along the rows: 1024 / m whole rows = 1024 consecutive points per block.
__global__ void k_rows(cufftDoubleComplex *z, const cufftDoubleComplex *tm, int lg, int inverse) {
    SHARED cufftDoubleComplex s[1024]; TDECL
    cufftDoubleComplex *base = z + (size_t)blockIdx.x * 1024;         // candidates follow each other, n = m * m is a multiple of 1024
    TFOR { for (unsigned q = 0; q < 4; q++) s[t + 256 * q] = base[t + 256 * q]; } TSYNC
    FFT_STAGES(s, lg, tm, inverse)
    TFOR { for (unsigned q = 0; q < 4; q++) base[t + 256 * q] = s[t + 256 * q]; } TSYNC
}
// The pointwise step of a cyclic product in the even/odd packing: a = (a * b + c2 * d) * s as products of L real words
// (b = nullptr: b = a). Thread k = 0 .. n/2 of a candidate owns the points k and n - k of every operand. With Z the packed
// transform, E = (Z[k] + conj Z[n-k]) / 2 and O = (Z[k] - conj Z[n-k]) / 2i are the transforms of the even and the odd
// words, and the spectrum of the L words is P = E + w O at k and M = E - w O at k + n (w = tL[k] = exp(-2 pi i k / L)).
// Products are taken on P and on M, then packed again: E' = (P' + M') / 2, O' = conj(w) (P' - M') / 2,
// Z'[k] = E' + i O', Z'[n-k] = conj E' + i conj O'. Points sit at row rev(k mod m), column rev(k div m).
__global__ void k_pair(cufftDoubleComplex *a, const cufftDoubleComplex *b, const cufftDoubleComplex *c2, const cufftDoubleComplex *d, const cufftDoubleComplex *tL, const unsigned *rev, int lg, size_t tot, double s) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; if (i >= tot) return;
    const size_t m = (size_t)1 << lg, n = m * m, per = n / 2 + 1, c = i / per, k = i - c * per, kk = k ? n - k : 0;
    const size_t pk = c * n + ((size_t)rev[k & (m - 1)] << lg) + rev[k >> lg], pq = c * n + ((size_t)rev[kk & (m - 1)] << lg) + rev[kk >> lg];
    double wx = tL[k].x, wy = tL[k].y, P[4][2], M[4][2];
    for (int o = 0; o < 4; o++) { const cufftDoubleComplex *Z = o == 0 ? a : o == 1 ? (b ? b : a) : o == 2 ? c2 : d;
        double sx = Z[pk].x + Z[pq].x, sy = Z[pk].y - Z[pq].y, dx_ = Z[pk].x - Z[pq].x, dy_ = Z[pk].y + Z[pq].y;
        double ex = 0.5 * sx, ey = 0.5 * sy, ox = 0.5 * dy_, oy = -0.5 * dx_, tx = wx * ox - wy * oy, ty = wx * oy + wy * ox;
        P[o][0] = ex + tx; P[o][1] = ey + ty; M[o][0] = ex - tx; M[o][1] = ey - ty; }
    double c1x = P[0][0] * P[1][0] - P[0][1] * P[1][1] + P[2][0] * P[3][0] - P[2][1] * P[3][1], c1y = P[0][0] * P[1][1] + P[0][1] * P[1][0] + P[2][0] * P[3][1] + P[2][1] * P[3][0];
    double c2x = M[0][0] * M[1][0] - M[0][1] * M[1][1] + M[2][0] * M[3][0] - M[2][1] * M[3][1], c2y = M[0][0] * M[1][1] + M[0][1] * M[1][0] + M[2][0] * M[3][1] + M[2][1] * M[3][0];
    double ex = 0.5 * (c1x + c2x), ey = 0.5 * (c1y + c2y), hx = 0.5 * (c1x - c2x), hy = 0.5 * (c1y - c2y), ox = wx * hx + wy * hy, oy = wx * hy - wy * hx;
    a[pk].x = (ex - oy) * s; a[pk].y = (ey + ox) * s; a[pq].x = (ex + oy) * s; a[pq].y = (ox - ey) * s;
}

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
// ---------------------------------------------------------------- host side
struct Giant {
    int W, npass, K; size_t L, Lh, Lc, tot, toth, totc, hbits; mpz_t *N, *Npp, *rho, Q;   // Q = 2^h + 1, N'' = -1/N mod Q, rho = Q/2 mod N
    double *dD, *dDs, *dxs, *dxc, *dDc, *dU0, *dC; // Gerbicz: product, its copy before the last block, saved x, checkpoint x / D, u_0, scratch
    long gecL = 1000, gecSpan = 500, gec_alarms = 0, gec_checks = 0, inject = -1, main_steps = 0, stop = 0; int inject_done = 0, check_every = 1000;
    std::chrono::steady_clock::time_point t0; size_t total_steps = 0;
    double *dx, *du, *dm, *dA, *dtmp, *dfa, *dfb, *dscm;       // digit arrays as doubles, K * L (dA = raw cyclic output); dscm = per-candidate scale of a mixed step
    long long *dX; int lgL;                        // the rounded coefficients between the two kernels of the carry, K * L; log2 L
    cufftDoubleComplex *F1, *F2, *F3, *fN;         // cyclic spectra, K * (L/2 + 1); fN = spectrum of N
    cufftDoubleComplex *G1, *G2, *G3, *gNpp, *dw;  // negacyclic spectra, K * L/2; gNpp = spectrum of N''; dw = the L/2 twist factors
    int fused = 0, flg = 0; unsigned fm = 0; cufftDoubleComplex *gN, *dtm, *dtn, *dtL; unsigned *drev;   // --fused: m, packed spectrum of N, tables exp(-2 pi i k / m), / n, / L, bit reversal
    int tail = 1, smpad = 0;                      // v1.4: the end of a product in one kernel: 1 = n_tail, 2 = n_tail2 (1024 threads, L = 65536 words only); 0 = the three kernels of v1.3. smpad: see --smpad
    unsigned *dNoff = nullptr; int shN = 0; unsigned long long nrl[3] = {0, 0, 0}; long sustain = 0; double sus_ms = 0; std::chrono::steady_clock::time_point tsus;   // v1.3: one table of N for the batch (the offsets, the flag, R / L mod p); --sustain
    int ntt = 0, cth = 512; unsigned *Z1, *Z2, *Z3, *zNpp, *zN, *dC96, *dtg, *dtgi, *dttn, *dttc, *dtin, *dtic, *dtmf, *dtmi; NttP np;   // --ntt: three work arrays of residues, the spectra of N'' and N, the 96-bit coefficients; tables: psi^(a m) and inverse, the twists (two rings, forward and back), the m-th roots (forward, back)
    int *dmaxerr, *dflag; cufftHandle planF, planB, planZ; cudaStream_t strm; int nograph = 0;
#ifndef CPU_TEST
    cudaGraphExec_t g1 = nullptr, g2 = nullptr, gM = nullptr;
#endif
    size_t blocks(size_t k) const { return (k + 255) / 256; }

    // x >= 0 -> L balanced digits. wrap = 0: x must fit as it is. wrap = +1 / -1: what does not fit goes back into word 0
    // with that sign (the value modulo 2^h - 1 / 2^h + 1).
    bool to_digits(const mpz_t x, std::vector<long long> &out, int wrap) {
        if (mpz_sgn(x) < 0) { fprintf(stderr, "to_digits: negative input\n"); exit(2); }
        out.assign(L, 0); mpz_t lo, hi; mpz_init(lo); mpz_init(hi); mpz_tdiv_r_2exp(lo, x, hbits); mpz_tdiv_q_2exp(hi, x, hbits);
        if (mpz_cmp_ui(hi, 1) > 0) { mpz_clear(lo); mpz_clear(hi); return false; }
        long long ov = (long long)mpz_get_ui(hi), carry = 0, B = 1LL << W, hf = B >> 1;
        std::vector<uint32_t> u(L, 0); size_t cnt = 0;
        if (W == 32) mpz_export(u.data(), &cnt, -1, 4, 0, 0, lo); else { std::vector<uint16_t> u16(L, 0); mpz_export(u16.data(), &cnt, -1, 2, 0, 0, lo); for (size_t i = 0; i < L; i++) u[i] = u16[i]; }
        for (size_t i = 0; i < L; i++) { long long d = (long long)u[i] + carry; carry = 0; if (d >= hf) { d -= B; carry = 1; } out[i] = d; }
        mpz_clear(lo); mpz_clear(hi); ov += carry; if (ov && !wrap) return false;
        if (W != 32) { out[0] += wrap * ov; return true; }
        long long cy = wrap * ov;                                 // 32-bit words are stored as int32: what comes back into word 0 is carried on
        for (int pass = 0; pass < 2 && cy; pass++) { for (size_t i = 0; i < L && cy; i++) { long long d = out[i] + cy; cy = 0; if (d >= hf) { d -= B; cy = 1; } else if (d < -hf) { d += B; cy = -1; } out[i] = d; } cy *= wrap; }
        return cy == 0;
    }
    double *at(double *base, int c) const { return ntt ? (double *)((int *)base + (size_t)c * L) : base + (size_t)c * L; }   // start of candidate c in a digit array (--ntt: int32 words)
    void upload_digits(const std::vector<long long> &d, double *dst) {      // dst = start of one candidate's L entries
        if (ntt) { std::vector<int> hi(L, 0); for (size_t i = 0; i < d.size(); i++) hi[i] = (int)d[i]; CK(cudaMemcpy(dst, hi.data(), L * 4, cudaMemcpyHostToDevice)); return; }
        std::vector<double> h(L, 0.0); for (size_t i = 0; i < d.size(); i++) h[i] = (double)d[i];
        CK(cudaMemcpy(dst, h.data(), L * sizeof(double), cudaMemcpyHostToDevice));
    }
    void fwd_c(double *in, cufftDoubleComplex *out) { CF(cufftExecD2Z(planF, in, out)); }                                    // cyclic: L words -> L/2 + 1 points
    void inv_c(cufftDoubleComplex *in, double *out) { CF(cufftExecZ2D(planB, in, out)); }
    // the fused transform of every candidate: pack 0 = z in place, 1 = twist of the L words of x, 2 = even/odd pairs of x
    size_t fblocks() const { return (size_t)K * (Lh / 1024); }
    size_t pairs() const { return (size_t)K * (Lh / 2 + 1); }
    void ffwd(int pack, const double *x, cufftDoubleComplex *z) { LAUNCHB(k_cols, fblocks(), (z, x, pack, dw, dtm, dtn, drev, flg, 0)); LAUNCHB(k_rows, fblocks(), (z, dtm, flg, 0)); }
    void finv(cufftDoubleComplex *z) { LAUNCHB(k_rows, fblocks(), (z, dtm, flg, 1)); LAUNCHB(k_cols, fblocks(), (z, nullptr, 0, dw, dtm, dtn, drev, flg, 1)); }
    void fwd_n(const double *in, cufftDoubleComplex *out) {                                                                  // negacyclic: L words -> L/2 points
        if (fused) { ffwd(1, in, out); return; }
        LAUNCH(k_twist, blocks(toth), (in, dw, out, Lh, toth)); CF(cufftExecZ2Z(planZ, out, out, CUFFT_FORWARD)); }
    void inv_n(cufftDoubleComplex *io) { if (fused) finv(io); else CF(cufftExecZ2Z(planZ, io, io, CUFFT_INVERSE)); }       // the untwist is in the carry
    void carry(const double *a, const cufftDoubleComplex *g, int pk, long long sigma, double scale, const double *sc, double *out) {
        LAUNCH(k_round, blocks(tot), (a, g, dw, pk, sc, (long long)scale, lgL, tot, dmaxerr, dX)); prop(sigma, out); }
    void prop(long long sigma, double *out) {                       // the unrolled kernel when it applies (4 passes, 16-bit words), the general one otherwise
        if (npass == 4 && W == 16) LAUNCH(k_prop4, blocks(tot), (dX, lgL, tot, sigma, dflag, out)); else LAUNCH(k_prop, blocks(tot), (dX, lgL, tot, W, npass, sigma, dflag, out)); }
    void carry_n(const cufftDoubleComplex *g, double *out) { carry(nullptr, g, 1, -1LL, 1.0, nullptr, out); }                               // negacyclic, untwist inside
    void carry_c(const double *a, double scale, const double *sc, double *out) { carry(a, nullptr, 0, 1LL, scale, sc, out); }                // cyclic, cuFFT's real output
    void carry_p(const cufftDoubleComplex *g, double scale, const double *sc, double *out) { carry(nullptr, g, 2, 1LL, scale, sc, out); }    // cyclic, even/odd packing
    // the cyclic half of a step: out = scale * (a b + m N mod 2^h - 1), with m in dm (b = nullptr: a^2)
    void cyc(double *a, double *b, double scale, const double *sc, double *out) {
        if (fused) { double sn = 1.0 / (double)Lh;
            ffwd(2, dm, G3); ffwd(2, a, G1); if (b) ffwd(2, b, G2);
            LAUNCH(k_pair, blocks(pairs()), (G1, b ? G2 : nullptr, G3, gN, dtL, drev, flg, pairs(), sn)); finv(G1); carry_p(G1, scale, sc, out); return; }
        double sl = 1.0 / (double)L;
        fwd_c(dm, F3); fwd_c(a, F1); if (b) fwd_c(b, F2);
        LAUNCH(k_addmul_scale, blocks(totc), (F1, b ? F2 : nullptr, F3, fN, totc, sl)); inv_c(F1, dA); carry_c(dA, scale, sc, out);
    }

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
    void init(std::vector<std::string> &Ns, int W_, int dev, int npass_) {
        W = W_; npass = npass_; K = (int)Ns.size(); CK(cudaSetDevice(dev));
        if (npass < 1 || npass > 8) { fprintf(stderr, "--passes must be 1..8\n"); exit(2); }
        N = new mpz_t[K]; Npp = new mpz_t[K]; rho = new mpz_t[K]; size_t maxbits = 0, minbits = (size_t)-1;
        for (int c = 0; c < K; c++) { mpz_init_set_str(N[c], Ns[c].c_str(), 16); mpz_init(Npp[c]); mpz_init(rho[c]); size_t b = mpz_sizeinbase(N[c], 2); if (b > maxbits) maxbits = b; if (b < minbits) minbits = b;
            if (mpz_even_p(N[c]) || mpz_cmp_ui(N[c], 3) <= 0) { fprintf(stderr, "N must be odd and > 3 (candidate %d)\n", c); exit(2); } }
        if (maxbits != minbits) { fprintf(stderr, "all candidates of a batch must have the same bit length (%zu .. %zu)\n", minbits, maxbits); exit(2); }
        if (ntt) { L = 1024; flg = 5; while ((size_t)W * L < maxbits + 6 && flg < 8) { L <<= 2; flg++; }        // L = m x m words of 32 bits, m = 32 .. 256
            if ((size_t)W * L < maxbits + 6) { fprintf(stderr, "--ntt takes numbers up to %zu bits; this one has %zu\n", (size_t)W * L - 6, maxbits); exit(2); } fm = 1u << flg; }
        else { L = 16; while ((size_t)W * L < maxbits + 6) L <<= 1; }         // h = W L >= bits + 6: N <= 2^h / 64, the bound of the header
        Lh = L / 2; Lc = L / 2 + 1; hbits = (size_t)W * L; tot = (size_t)K * L; toth = (size_t)K * Lh; totc = (size_t)K * Lc; lgL = 0; while (((size_t)1 << lgL) < L) lgL++;
        if (fused) { fm = 0; for (int g = 5; g <= 8; g++) if (((size_t)1 << (2 * g)) == Lh) { fm = 1u << g; flg = g; }
            if (!fm) { fprintf(stderr, "--fused wants transforms of 1024, 4096, 16384 or 65536 points; this number needs %zu: run it without --fused\n", Lh); exit(2); } }
        mpz_init(Q); mpz_ui_pow_ui(Q, 2, hbits); mpz_add_ui(Q, Q, 1);
        CK(cudaStreamCreate(&strm));
        { double **g[7] = {&dx, &du, &dm, &dA, &dtmp, &dfa, &dfb}; for (int i = 0; i < 7; i++) { CK(cudaMalloc(g[i], tot * 8)); CK(cudaMemset(*g[i], 0, tot * 8)); } }
        if (gecL > 0) { double **g[7] = {&dD, &dDs, &dxs, &dxc, &dDc, &dU0, &dC}; for (int i = 0; i < 7; i++) { CK(cudaMalloc(g[i], tot * 8)); CK(cudaMemset(*g[i], 0, tot * 8)); } }
        if (!ntt) { CK(cudaMalloc(&F1, totc * 16)); CK(cudaMalloc(&F2, totc * 16)); CK(cudaMalloc(&F3, totc * 16)); CK(cudaMalloc(&fN, totc * 16));
        CK(cudaMalloc(&G1, toth * 16)); CK(cudaMalloc(&G2, toth * 16)); CK(cudaMalloc(&G3, toth * 16)); CK(cudaMalloc(&gNpp, toth * 16)); CK(cudaMalloc(&gN, toth * 16)); CK(cudaMalloc(&dw, Lh * 16));
            CK(cudaMalloc(&dX, tot * 8)); }
        CK(cudaMalloc(&dmaxerr, 4 * K)); CK(cudaMalloc(&dflag, 4 * K)); CK(cudaMalloc(&dscm, 8 * K)); CK(cudaMemset(dmaxerr, 0, 4 * K)); CK(cudaMemset(dflag, 0, 4 * K));
        int nn = (int)L, nh = (int)Lh;
        if (ntt) ntt_setup();
        else if (!fused) {
            CF(cufftPlanMany(&planF, 1, &nn, nullptr, 1, nn, nullptr, 1, nn / 2 + 1, CUFFT_D2Z, K)); CF(cufftPlanMany(&planB, 1, &nn, nullptr, 1, nn / 2 + 1, nullptr, 1, nn, CUFFT_Z2D, K));
            CF(cufftPlanMany(&planZ, 1, &nh, nullptr, 1, nh, nullptr, 1, nh, CUFFT_Z2Z, K));
            CF(cufftSetStream(planF, strm)); CF(cufftSetStream(planB, strm)); CF(cufftSetStream(planZ, strm));
        } else {                                                              // the tables of the fused transform
            unsigned m = fm; int lg = 0; while ((1u << lg) < m) lg++;
            std::vector<cufftDoubleComplex> a(m / 2), b(Lh), c(Lh / 2 + 1); std::vector<unsigned> r(m);
            for (unsigned k = 0; k < m / 2; k++) { double ang = -2.0 * M_PI * (double)k / (double)m; a[k].x = cos(ang); a[k].y = sin(ang); }
            for (size_t k = 0; k < Lh; k++) { double ang = -2.0 * M_PI * (double)k / (double)Lh; b[k].x = cos(ang); b[k].y = sin(ang); }
            for (size_t k = 0; k <= Lh / 2; k++) { double ang = -2.0 * M_PI * (double)k / (double)L; c[k].x = cos(ang); c[k].y = sin(ang); }
            for (unsigned i = 0; i < m; i++) { unsigned v = 0; for (int j = 0; j < lg; j++) if (i >> j & 1) v |= 1u << (lg - 1 - j); r[i] = v; }
            CK(cudaMalloc(&dtm, (m / 2) * 16)); CK(cudaMalloc(&dtn, Lh * 16)); CK(cudaMalloc(&dtL, (Lh / 2 + 1) * 16)); CK(cudaMalloc(&drev, m * 4));
            CK(cudaMemcpy(dtm, a.data(), (m / 2) * 16, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dtn, b.data(), Lh * 16, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dtL, c.data(), (Lh / 2 + 1) * 16, cudaMemcpyHostToDevice)); CK(cudaMemcpy(drev, r.data(), m * 4, cudaMemcpyHostToDevice));
        }
        if (!ntt) { std::vector<cufftDoubleComplex> hw(Lh); for (size_t j = 0; j < Lh; j++) { double ang = M_PI * (double)j / (double)L; hw[j].x = cos(ang); hw[j].y = sin(ang); }
          CK(cudaMemcpy(dw, hw.data(), Lh * 16, cudaMemcpyHostToDevice)); }
        std::vector<long long> d; mpz_t t; mpz_init(t);
        for (int c = 0; c < K; c++) { if (!to_digits(N[c], d, 0)) { fprintf(stderr, "N does not fit\n"); exit(2); } upload_digits(d, at(dtmp, c)); }
        if (ntt) ntt_table_of_N(N); else if (fused) ffwd(2, dtmp, gN); else fwd_c(dtmp, fN);
        // v1.3: N'' = -1/N mod Q for the whole batch from ONE inversion (Montgomery's trick: Q is the same modulus for all).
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
                if (!binv) fprintf(stderr, "note: the inversion of the batch did not check; every N'' is computed on its own\n");
            }
            for (int c = 0; c < K; c++) mpz_clear(pre[c]); delete[] pre; mpz_clear(inv); mpz_clear(hi); mpz_clear(chk);
        }
        for (int c = 0; c < K; c++) {
            if (c && mpz_cmp(N[c], N[0]) == 0) { mpz_set(Npp[c], Npp[0]); mpz_set(rho[c], rho[0]); }                    // --batch copies
            else {
                if (!binv) { if (!mpz_invert(Npp[c], N[c], Q)) { fprintf(stderr, "candidate %d shares a factor with 2^%zu + 1 (so it is composite, or a divisor of that Fermat number): this kernel cannot test it, use giant_prp v0.5 for it\n", c, hbits); exit(7); }
                mpz_neg(Npp[c], Npp[c]); mpz_mod(Npp[c], Npp[c], Q); }                                                  // N'' = -1/N mod Q
                mpz_add_ui(t, N[c], 1); mpz_tdiv_q_2exp(t, t, 1); mpz_mul(rho[c], Q, t); mpz_mod(rho[c], rho[c], N[c]); // rho = Q / 2 mod N
            }
            if (!to_digits(Npp[c], d, -1)) { fprintf(stderr, "N'' does not fit\n"); exit(2); } upload_digits(d, at(dtmp, c)); }
        if (ntt) { nfwd(dtmp, zNpp, 1); nmid(zNpp, nullptr, nullptr, nullptr, 5); } else fwd_n(dtmp, gNpp);
        mpz_clear(t); CK(cudaDeviceSynchronize());
    }
    // u = (the negacyclic product whose spectrum is in G1) mod Q, m = u * N'' mod Q
    void quotient() {
        double sn = 1.0 / (double)Lh;
        inv_n(G1); carry_n(G1, du);                                                                      // u, digits
        fwd_n(du, G1); LAUNCH(k_mul_scale, blocks(toth), (G1, gNpp, toth, sn)); inv_n(G1); carry_n(G1, dm); // m, digits
    }
    // x -> x^2 / rho * (scale [* sc[c]]). scale 2 = the doubling of a set exponent bit.
    void sqr_body(double scale, const double *sc) {
        if (ntt) { nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0); nquot(); ncyc(dx, nullptr, (int)scale, (const int *)sc, dx); return; }
        double sn = 1.0 / (double)Lh;
        fwd_n(dx, G1); LAUNCH(k_sqr_scale, blocks(toth), (G1, toth, sn)); quotient();
        cyc(dx, nullptr, scale, sc, dx);                                                                 // x^2 + m N mod 2^h - 1 = 2 t, the new x
    }
    // out = a * b / rho (out may be a or b). Used once per Gerbicz block and in the check, no graph.
    void mul_mont(double *a, double *b, double *out) {
        if (ntt) { nfwd(a, Z1, 1); nfwd(b, Z2, 1); nmid(Z1, Z2, nullptr, nullptr, 1); nquot(); ncyc(a, b, 1, nullptr, out); return; }
        double sn = 1.0 / (double)Lh;
        fwd_n(a, G1); fwd_n(b, G2); LAUNCH(k_mul_scale, blocks(toth), (G1, G2, toth, sn)); quotient();
        cyc(a, b, 1.0, nullptr, out);
    }
    void dcopy(double *dst, const double *src) { CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(dst, src, tot * (ntt ? 4 : 8), cudaMemcpyDeviceToDevice)); }
#ifndef CPU_TEST
    cudaGraphExec_t record(double scale, const double *sc) {
        cudaGraph_t g; cudaGraphExec_t e;
        CK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeGlobal)); sqr_body(scale, sc); CK(cudaStreamEndCapture(strm, &g));
        CK(cudaGraphInstantiate(&e, g, 0)); CK(cudaGraphDestroy(g)); return e;
    }
#endif
    // one ladder step for the whole batch: mode 0 = square, 1 = square and double, 2 = per-candidate (hsc[c] = 1 or 2)
    void step(int mode, const std::vector<double> &hsc) {
        if (mode == 2) { CK(cudaStreamSynchronize(strm));
            if (ntt) { std::vector<int> hi(K); for (int c = 0; c < K; c++) hi[c] = (int)hsc[c]; CK(cudaMemcpy(dscm, hi.data(), 4 * (size_t)K, cudaMemcpyHostToDevice)); }
            else CK(cudaMemcpy(dscm, hsc.data(), 8 * (size_t)K, cudaMemcpyHostToDevice)); }
#ifndef CPU_TEST
        if (!nograph) {
            cudaGraphExec_t &g = mode == 0 ? g1 : mode == 1 ? g2 : gM;
            if (!g) g = record(mode == 1 ? 2.0 : 1.0, mode == 2 ? dscm : nullptr);
            CK(cudaGraphLaunch(g, strm)); return;
        }
#endif
        sqr_body(mode == 1 ? 2.0 : 1.0, mode == 2 ? dscm : nullptr);
    }

#ifndef CPU_TEST
    // --profile: time each phase of one squaring with CUDA events, averaged over `reps` steps (no graph); with --fused
    // also the cost of each kind of pass alone (a pass that costs like the pointwise one is bound by memory, not arithmetic)
    void profile_ntt(int reps) {
        const int NP = 6; const char *names[NP] = {"x^2 mod Q: first pass, middle", "its end (last pass, Garner, carry)", "u N'' mod Q: first pass, middle", "its end", "x^2 + m N mod 2^h-1: 2 first, 2 middle", "its end"};
        cudaEvent_t ev[NP + 1]; for (int i = 0; i <= NP; i++) CK(cudaEventCreate(&ev[i]));
        double acc[NP] = {0};
        for (int r = 0; r < reps; r++) {
            CK(cudaEventRecord(ev[0], strm));
            nfwd(dx, Z1, 1); nmid(Z1, nullptr, nullptr, nullptr, 0);                         CK(cudaEventRecord(ev[1], strm));
            ntail(Z1, 1, -1, 1, nullptr, du);                                                CK(cudaEventRecord(ev[2], strm));
            nfwd(du, Z1, 1); nmid(Z1, nullptr, nullptr, zNpp, 2);                            CK(cudaEventRecord(ev[3], strm));
            ntail(Z1, 1, -1, 1, nullptr, dm);                                                CK(cudaEventRecord(ev[4], strm));
            nfwd(dm, Z3, 0); nfwd(dx, Z1, 0); nmid(Z1, nullptr, Z3, zN, 3, shN ? dNoff : nullptr);     CK(cudaEventRecord(ev[5], strm));
            ntail(Z1, 0, 1, 1, nullptr, dx);                                                 CK(cudaEventRecord(ev[6], strm));
            CK(cudaEventSynchronize(ev[6]));
            for (int i = 0; i < NP; i++) { float ms; CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); if (r >= 5) acc[i] += ms; }
        }
        double tot_ = 0; for (int i = 0; i < NP; i++) tot_ += acc[i];
        printf("profile over %d steps (ntt%s, L = %zu words, batch %d): total %.3f ms/step = %.4f ms per candidate-step\n", reps - 5, tail2() ? ", the end in one kernel of 1024 threads" : tail ? ", the end in one kernel" : ", the end in three kernels", L, K, tot_ / (reps - 5), tot_ / (reps - 5) / K);
        for (int i = 0; i < NP; i++) printf("  %-40s %8.1f us  %5.1f%%\n", names[i], 1000.0 * acc[i] / (reps - 5), 100.0 * acc[i] / tot_);
        const char *pn[11] = {"first pass, modulo 2^h + 1", "first pass, modulo 2^h - 1", "middle, square", "middle, times a constant", "middle, x^2 + m N", "rows forward only", "last pass", "Garner", "carry", "end of a product in one kernel", "the same with 1024 threads"};
        for (int k = 0; k < (tail2() ? 11 : tail ? 10 : 9); k++) {                 // the one-kernel ends only when --tail asked for one (its trial launch at set-up has then vouched for it)
            CK(cudaEventRecord(ev[0], strm));
            for (int r = 0; r < reps; r++) {
                if (k == 0) nfwd(du, Z2, 1); else if (k == 1) nfwd(du, Z2, 0); else if (k == 2) nmid1(Z2, nullptr, nullptr, nullptr, 0); else if (k == 3) nmid1(Z2, nullptr, nullptr, zNpp, 2);
                else if (k == 4) nmid1(Z2, nullptr, Z3, zN, 3, shN ? dNoff : nullptr); else if (k == 5) nmid1(Z3, nullptr, nullptr, nullptr, 6); else if (k == 6) ninv1(Z2, 1); else if (k == 7) ncrt(Z2); else if (k == 8) nprop(-1, 1, nullptr, dtmp); else { const int keep = tail; tail = k == 9 ? 1 : 2; ntail(Z2, 1, -1, 1, nullptr, dtmp); tail = keep; }
            }
            CK(cudaEventRecord(ev[1], strm)); CK(cudaEventSynchronize(ev[1])); float ms; CK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
            printf("  one %-30s %8.1f us per batch  %7.2f us per candidate\n", pn[k], 1000.0 * ms / reps, 1000.0 * ms / reps / K);
        }
        CK(cudaMemset(dflag, 0, 4 * (size_t)K));
    }
    void profile(int reps) {
        if (ntt) { profile_ntt(reps); return; }
        const int NP = 6; const char *names[NP] = {"x^2 mod Q (fwd, sqr, inv)", "carry u", "u N'' mod Q (fwd, mul, inv)", "carry m", "x^2 + m N mod 2^h-1 (2 fwd, inv)", "carry x"};
        cudaEvent_t ev[NP + 1]; for (int i = 0; i <= NP; i++) CK(cudaEventCreate(&ev[i]));
        double acc[NP] = {0}; double sn = 1.0 / (double)Lh, sl = 1.0 / (double)L;
        for (int r = 0; r < reps; r++) {
            CK(cudaEventRecord(ev[0], strm));
            fwd_n(dx, G1); LAUNCH(k_sqr_scale, blocks(toth), (G1, toth, sn)); inv_n(G1);                  CK(cudaEventRecord(ev[1], strm));
            carry_n(G1, du);                                                                              CK(cudaEventRecord(ev[2], strm));
            fwd_n(du, G1); LAUNCH(k_mul_scale, blocks(toth), (G1, gNpp, toth, sn)); inv_n(G1);            CK(cudaEventRecord(ev[3], strm));
            carry_n(G1, dm);                                                                              CK(cudaEventRecord(ev[4], strm));
            if (fused) { ffwd(2, dm, G3); ffwd(2, dx, G1); LAUNCH(k_pair, blocks(pairs()), (G1, nullptr, G3, gN, dtL, drev, flg, pairs(), sn)); finv(G1); }
            else { fwd_c(dm, F3); fwd_c(dx, F1); LAUNCH(k_addmul_scale, blocks(totc), (F1, nullptr, F3, fN, totc, sl)); inv_c(F1, dA); }
                                                                                                          CK(cudaEventRecord(ev[5], strm));
            if (fused) carry_p(G1, 1.0, nullptr, dx); else carry_c(dA, 1.0, nullptr, dx);                 CK(cudaEventRecord(ev[6], strm));
            CK(cudaEventSynchronize(ev[6]));
            for (int i = 0; i < NP; i++) { float ms; CK(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); if (r >= 5) acc[i] += ms; }
        }
        double tot_ = 0; for (int i = 0; i < NP; i++) tot_ += acc[i];
        printf("profile over %d steps (%s, L = %zu words, batch %d): total %.3f ms/step = %.4f ms per candidate-step\n", reps - 5, fused ? "fused" : "cuFFT", L, K, tot_ / (reps - 5), tot_ / (reps - 5) / K);
        for (int i = 0; i < NP; i++) printf("  %-36s %8.1f us  %5.1f%%\n", names[i], 1000.0 * acc[i] / (reps - 5), 100.0 * acc[i] / tot_);
        if (!fused) return;
        const char *pn[7] = {"columns pass, twist input", "columns pass, even/odd input", "rows pass", "columns pass back", "pointwise square", "rounding (untwist inside)", "carry propagation"};
        for (int k = 0; k < 7; k++) {
            CK(cudaEventRecord(ev[0], strm));
            for (int r = 0; r < reps; r++) {
                if (k == 0) LAUNCHB(k_cols, fblocks(), (G2, du, 1, dw, dtm, dtn, drev, flg, 0));
                else if (k == 1) LAUNCHB(k_cols, fblocks(), (G2, du, 2, dw, dtm, dtn, drev, flg, 0));
                else if (k == 2) LAUNCHB(k_rows, fblocks(), (G2, dtm, flg, r & 1));
                else if (k == 3) LAUNCHB(k_cols, fblocks(), (G2, nullptr, 0, dw, dtm, dtn, drev, flg, 1));
                else if (k == 4) LAUNCH(k_sqr_scale, blocks(toth), (G2, toth, 1e-3));
                else if (k == 5) LAUNCH(k_round, blocks(tot), (nullptr, G3, dw, 1, nullptr, 1LL, lgL, tot, dmaxerr, dX));
                else prop(-1LL, dtmp);
            }
            CK(cudaEventRecord(ev[1], strm)); CK(cudaEventSynchronize(ev[1])); float ms; CK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
            printf("  one %-30s %8.1f us per batch  %7.2f us per candidate\n", pn[k], 1000.0 * ms / reps, 1000.0 * ms / reps / K);
        }
        CK(cudaMemset(dflag, 0, 4 * (size_t)K)); CK(cudaMemset(dmaxerr, 0, 4 * (size_t)K));
    }
#endif
    // --selftest-fft (with --fused): the fused transform alone. Random points; the forward transform must equal a plain host
    // FFT point by point (point k at row rev(k mod m), column rev(k div m)), and back must give n times the input.
    int selftest_fft() {
        size_t n = Lh; unsigned m = fm; std::vector<cufftDoubleComplex> h(toth), o(toth), q(toth); uint64_t st = 0x2545F4914F6CDD1DULL; int bad = 0;
        for (size_t i = 0; i < toth; i++) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; h[i].x = (double)(int64_t)(st >> 40) - 8388608.0; st ^= st << 13; st ^= st >> 7; st ^= st << 17; h[i].y = (double)(int64_t)(st >> 40) - 8388608.0; }
        CK(cudaMemcpy(G1, h.data(), toth * 16, cudaMemcpyHostToDevice)); ffwd(0, nullptr, G1); CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(o.data(), G1, toth * 16, cudaMemcpyDeviceToHost));
        finv(G1); CK(cudaStreamSynchronize(strm)); CK(cudaMemcpy(q.data(), G1, toth * 16, cudaMemcpyDeviceToHost));
        std::vector<unsigned> r(m); int lg = 0; while ((1u << lg) < m) lg++;
        for (unsigned i = 0; i < m; i++) { unsigned v = 0; for (int j = 0; j < lg; j++) if (i >> j & 1) v |= 1u << (lg - 1 - j); r[i] = v; }
        std::vector<std::complex<double>> a(n);
        for (int c = 0; c < K; c++) {
            for (size_t i = 0; i < n; i++) a[i] = {h[c * n + i].x, h[c * n + i].y};
            fft_c(a.data(), n, false); double e1 = 0, e2 = 0, sc1 = 0;
            for (size_t k = 0; k < n; k++) { size_t p = c * n + (size_t)r[k % m] * m + r[k / m]; double d = hypot(o[p].x - a[k].real(), o[p].y - a[k].imag()); if (d > e1) e1 = d; if (std::abs(a[k]) > sc1) sc1 = std::abs(a[k]); }
            for (size_t i = 0; i < n; i++) { double d = hypot(q[c * n + i].x / (double)n - h[c * n + i].x, q[c * n + i].y / (double)n - h[c * n + i].y); if (d > e2) e2 = d; }
            int ok = e1 <= 1e-9 * sc1 && e2 <= 1e-6; if (!ok) bad++;
            if (!ok || c < 2) printf("selftest fft: candidate %d %s  forward differs from the host FFT by %.2e of the largest point, round trip error %.2e\n", c, ok ? "PASS" : "FAIL", e1 / sc1, e2);
        }
        printf("SELFTEST FFT: %s (m = %u, %zu points, batch %d)\n", bad ? "FAIL" : "PASS", m, n, K); return bad;
    }
    // --selftest-carry: the carry kernel alone against GMP, on the ring, for both signs of the seam and for scale 1 and 2.
    // Candidate 0 = a ripple (every word one below the top, one carry runs through all of them and across the seam), the
    // others = random coefficients up to 2^47. The digits must give the same number modulo 2^h - sigma.
    int selftest_carry() {
        int bad = 0; mpz_t want, got, mod; mpz_init(want); mpz_init(got); mpz_init(mod); uint64_t st = 0x9E3779B97F4A7C15ULL;
        for (int sg = 1; sg >= -1; sg -= 2) for (int sc2 = 1; sc2 <= 2; sc2++) {
            std::vector<double> h(tot, 0.0);
            for (int c = 0; c < K; c++) for (size_t i = 0; i < L; i++) {
                if (c == 0) h[i] = (i == 0) ? 32768.0 : 32767.0;
                else { st ^= st << 13; st ^= st >> 7; st ^= st << 17; long long v = (long long)(st >> 16) - (1LL << 47); h[(size_t)c * L + i] = (double)v; } }
            CK(cudaMemcpy(dA, h.data(), tot * 8, cudaMemcpyHostToDevice)); CK(cudaMemset(dflag, 0, 4 * (size_t)K));
            LAUNCH(k_round, blocks(tot), (dA, nullptr, nullptr, 0, nullptr, (long long)sc2, lgL, tot, dmaxerr, dX)); prop((long long)sg, dtmp); CK(cudaStreamSynchronize(strm));
            std::vector<double> o(tot); CK(cudaMemcpy(o.data(), dtmp, tot * 8, cudaMemcpyDeviceToHost));
            if (npass == 4 && W == 16) {                                // the unrolled kernel against the general one
                std::vector<int> f0(K); CK(cudaMemcpy(f0.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
                LAUNCH(k_prop, blocks(tot), (dX, lgL, tot, W, npass, (long long)sg, dflag, du)); CK(cudaStreamSynchronize(strm));
                std::vector<double> o2(tot); CK(cudaMemcpy(o2.data(), du, tot * 8, cudaMemcpyDeviceToHost)); size_t diff = 0; for (size_t q = 0; q < tot; q++) if (o[q] != o2[q]) diff++;
                if (diff) { bad++; printf("selftest carry: seam %+d scale %d: the unrolled kernel differs from the general one in %zu words FAIL\n", sg, sc2, diff); }
                CK(cudaMemcpy(dflag, f0.data(), 4 * (size_t)K, cudaMemcpyHostToDevice)); }
            std::vector<int> un(K); CK(cudaMemcpy(un.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
            mpz_ui_pow_ui(mod, 2, hbits); if (sg > 0) mpz_sub_ui(mod, mod, 1); else mpz_add_ui(mod, mod, 1);
            for (int c = 0; c < K; c++) {
                mpz_set_ui(want, 0); mpz_set_ui(got, 0); double mx = 0;
                for (size_t i = L; i-- > 0;) { long long a = (long long)h[(size_t)c * L + i], g = (long long)o[(size_t)c * L + i]; if (fabs((double)g) > mx) mx = fabs((double)g);
                    mpz_mul_2exp(want, want, W); if (a >= 0) mpz_add_ui(want, want, (unsigned long)a); else mpz_sub_ui(want, want, (unsigned long)(-a));
                    mpz_mul_2exp(got, got, W); if (g >= 0) mpz_add_ui(got, got, (unsigned long)g); else mpz_sub_ui(got, got, (unsigned long)(-g)); }
                mpz_mul_ui(want, want, (unsigned long)sc2); mpz_sub(want, want, got); int exact = mpz_divisible_p(want, mod) != 0;
                int ok = exact && mx <= 32770.0 && un[c] == 0; if (!ok) bad++;
                if (!ok || c < 2) printf("selftest carry: seam %+d scale %d candidate %d %s  exact=%d maxdigit=%.0f flag=%d\n", sg, sc2, c, ok ? "PASS" : "FAIL", exact, mx, un[c]); }
        }
        printf("SELFTEST CARRY: %s (passes %d, L = %zu, batch %d, both seams, scale 1 and 2)\n", bad ? "FAIL" : "PASS", npass, L, K);
        CK(cudaMemset(dflag, 0, 4 * (size_t)K)); CK(cudaMemset(dmaxerr, 0, 4 * (size_t)K)); mpz_clear(want); mpz_clear(got); mpz_clear(mod); return bad;
    }
    void start_values() {                                   // 2 in Montgomery form (2 rho mod N), every candidate
        mpz_t x; mpz_init(x); std::vector<long long> d;
        for (int c = 0; c < K; c++) { mpz_mul_2exp(x, rho[c], 1); mpz_mod(x, x, N[c]); to_digits(x, d, 0); upload_digits(d, at(dx, c)); }
        mpz_clear(x);
    }
    void guards(long steps, double &worst) {
        CK(cudaStreamSynchronize(strm));
        std::vector<int> me(K), un(K); CK(cudaMemcpy(me.data(), dmaxerr, 4 * (size_t)K, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(un.data(), dflag, 4 * (size_t)K, cudaMemcpyDeviceToHost));
        worst = 0;
        for (int c = 0; c < K; c++) {
            if (me[c] > 250000) { fprintf(stderr, "ROUND OFF %.4f at step %ld (candidate %d): stop\n", me[c] / 1e6, steps, c); exit(4); }
            if (un[c]) { if (ntt) fprintf(stderr, "CARRY NOT PLACED (%d words) by step %ld (candidate %d): stop; test this candidate with --fused\n", un[c], steps, c);
                else fprintf(stderr, "CARRY TOO LARGE (%d) by step %ld (candidate %d): stop, rerun with --passes %d\n", un[c], steps, c, npass + 1);
                exit(5); }
            if (me[c] / 1e6 > worst) worst = me[c] / 1e6; }
    }
    // signed digits (doubles, possibly a little outside the balanced range) -> signed integer, linear time
    void digits_to_mpz(const double *h, mpz_t out, mpz_t tmp) {
        std::vector<uint16_t> pos(L, 0), neg(L, 0);
        for (size_t i = 0; i < L; i++) { long long v = (long long)h[i]; if (v > 65535 || v < -65535) { fprintf(stderr, "digit out of range %lld\n", v); exit(2); } if (v >= 0) pos[i] = (uint16_t)v; else neg[i] = (uint16_t)(-v); }
        mpz_import(out, L, -1, 2, 0, 0, pos.data()); mpz_import(tmp, L, -1, 2, 0, 0, neg.data()); mpz_sub(out, out, tmp);
    }
    void ints_to_mpz(const int *h, mpz_t out, mpz_t tmp) {                  // the same for the int32 words of --ntt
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
        for (int c = 0; c < K; c++) { digits_to_mpz(h.data() + (size_t)c * L, vals[c], tmp); mpz_mod(vals[c], vals[c], N[c]); } mpz_clear(tmp);
    }
    // `count` ladder steps for the whole batch, bit `top` of E[c] first. main = these are steps of the test itself.
    void ladder(mpz_t *E, long top, long count, bool main) {
        std::vector<double> hsc(K); double worst = 0;
        for (long q = 0; q < count; q++) { long i = top - q;
            int ones = 0; for (int c = 0; c < K; c++) { int b = mpz_tstbit(E[c], i); ones += b; hsc[c] = b ? 2.0 : 1.0; }
            step(ones == 0 ? 0 : ones == K ? 1 : 2, hsc);
            if (!main) continue;
            if (sustain > 0 && main_steps == (long)total_steps - sustain) { CK(cudaStreamSynchronize(strm)); tsus = std::chrono::steady_clock::now(); }
            main_steps++;
            if (inject >= 0 && !inject_done && main_steps == inject) { CK(cudaStreamSynchronize(strm));
                if (ntt) { int v; CK(cudaMemcpy(&v, (int *)dx + 3, 4, cudaMemcpyDeviceToHost)); v += 1; CK(cudaMemcpy((int *)dx + 3, &v, 4, cudaMemcpyHostToDevice)); }
                else { double v; CK(cudaMemcpy(&v, dx + 3, 8, cudaMemcpyDeviceToHost)); v += 1.0; CK(cudaMemcpy(dx + 3, &v, 8, cudaMemcpyHostToDevice)); }
                inject_done = 1; fprintf(stderr, "  INJECTED an error at step %ld (candidate 0)\n", main_steps); }
            if (check_every && main_steps % check_every == 0) {
                guards(main_steps, worst);
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fprintf(stderr, "  step %ld of %zu  %.3f ms/step  %.4f ms/cand  maxerr %.4f  gec %ld/%ld  eta %.1f min\n", main_steps, total_steps, 1000.0 * el / main_steps, 1000.0 * el / main_steps / K, worst, gec_alarms, gec_checks, el / main_steps * (total_steps - main_steps) / 60);
            }
        }
    }
    void alarm(const char *where) {
        gec_alarms++; fprintf(stderr, "  GEC ALARM #%ld (%s) near step %ld: back to the last checkpoint\n", gec_alarms, where, main_steps);
        if (gec_alarms > 5) { fprintf(stderr, "GEC: more than 5 alarms, stop\n"); exit(6); }
    }
    long run(std::vector<std::string> &res_hex, std::vector<int> &prp, std::vector<double> &maxerr) {
        mpz_t *e = new mpz_t[K], *va = new mpz_t[K], *vb = new mpz_t[K], *Cs = new mpz_t[K], *Cck = new mpz_t[K], *Lo = new mpz_t[K];
        for (int c = 0; c < K; c++) { mpz_init(e[c]); mpz_sub_ui(e[c], N[c], 1); mpz_init(va[c]); mpz_init(vb[c]); mpz_init(Cs[c]); mpz_init(Cck[c]); mpz_init(Lo[c]); }
        size_t bits = mpz_sizeinbase(e[0], 2); for (int c = 1; c < K; c++) if (mpz_sizeinbase(e[c], 2) != bits) { fprintf(stderr, "exponents of different length in one batch\n"); exit(2); }
        long S = (long)bits - 1; if (stop > 0 && stop < S) S = stop; else stop = 0;
        total_steps = (size_t)S; t0 = std::chrono::steady_clock::now(); double worst = 0;
        long Lb = 0; if (gecL > 0 && !stop) { Lb = (long)sqrt((double)S / 2.0); if (Lb < 4) Lb = 4; if (Lb > gecL) Lb = gecL; }
        if (!Lb) { start_values(); main_steps = 0; ladder(e, (long)bits - 2, S, true); }
        else {
            long r = S % Lb, nb = S / Lb, span = gecSpan < Lb ? gecSpan : Lb; if (span < 1) span = 1;
            for (;;) {                                                  // the first r steps, twice
                start_values(); main_steps = 0; if (!r) break;
                ladder(e, (long)bits - 2, r, true); canon(dx, va);
                start_values(); main_steps = 0; ladder(e, (long)bits - 2, r, true); canon(dx, vb);
                int bad = 0; for (int c = 0; c < K; c++) if (mpz_cmp(va[c], vb[c])) bad = 1;
                gec_checks++; if (!bad) break; alarm("first steps");
            }
            dcopy(dU0, dx); dcopy(dD, dx); dcopy(dxc, dx); dcopy(dDc, dx);
            long t = 0, tck = 0, pos = (long)bits - 2 - r, posck = pos, stepsck = main_steps; mpz_t tmp, cst; mpz_init(tmp); mpz_init(cst); std::vector<long long> d;
            while (t < nb) {
                ladder(e, pos, Lb, true);
                for (int c = 0; c < K; c++) { mpz_tdiv_q_2exp(tmp, e[c], (mp_bitcnt_t)(pos - Lb + 1)); mpz_tdiv_r_2exp(tmp, tmp, (mp_bitcnt_t)Lb); mpz_add(Cs[c], Cs[c], tmp); }
                pos -= Lb; t++;
                bool chk = (t % span == 0) || t == nb;
                if (chk) dcopy(dDs, dD);
                mul_mont(dD, dx, dD);                                    // D_t = D_(t-1) * u_t
                if (!chk) continue;
                dcopy(dxs, dx);
                for (int c = 0; c < K; c++) { mpz_tdiv_q_2exp(tmp, Cs[c], (mp_bitcnt_t)Lb); mpz_tdiv_r_2exp(Lo[c], Cs[c], (mp_bitcnt_t)Lb);
                    mpz_mul_2exp(cst, rho[c], mpz_get_ui(tmp)); mpz_mod(cst, cst, N[c]); to_digits(cst, d, 0); upload_digits(d, at(dC, c)); }      // 2^H in Montgomery form
                mul_mont(dDs, dC, dx); ladder(Lo, Lb - 1, Lb, false); mul_mont(dx, dU0, dC);       // u_0 * (D_(t-1) 2^H)^(2^Lb) * 2^Lo
                guards(main_steps, worst); canon(dC, va); canon(dD, vb);
                int bad = 0; for (int c = 0; c < K; c++) if (mpz_cmp(va[c], vb[c])) bad = 1;
                gec_checks++;
                if (!bad) { dcopy(dx, dxs); dcopy(dxc, dxs); dcopy(dDc, dD); tck = t; posck = pos; stepsck = main_steps; for (int c = 0; c < K; c++) mpz_set(Cck[c], Cs[c]); }
                else { alarm("block check"); dcopy(dx, dxc); dcopy(dD, dDc); t = tck; pos = posck; main_steps = stepsck; for (int c = 0; c < K; c++) mpz_set(Cs[c], Cck[c]); }
            }
            mpz_clear(tmp); mpz_clear(cst);
        }
        guards(main_steps, worst);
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
            if (tries == 2) { fprintf(stderr, "END CHECK: the last product gave two different results three times: stop\n"); exit(6); }
            fprintf(stderr, "  END CHECK ALARM: the last product gave two different results, it is repeated\n");
        }
        dcopy(dx, dfa);
        std::vector<double> h(ntt ? 0 : tot); std::vector<int> hi(ntt ? tot : 0);
        if (ntt) CK(cudaMemcpy(hi.data(), dx, tot * 4, cudaMemcpyDeviceToHost)); else CK(cudaMemcpy(h.data(), dx, tot * 8, cudaMemcpyDeviceToHost));
        std::vector<int> me(K); CK(cudaMemcpy(me.data(), dmaxerr, 4 * (size_t)K, cudaMemcpyDeviceToHost));
        mpz_t x, tmp2; mpz_init(x); mpz_init(tmp2);
        res_hex.resize(K); prp.resize(K); maxerr.resize(K);
        for (int c = 0; c < K; c++) {
            if (ntt) ints_to_mpz(hi.data() + (size_t)c * L, x, tmp2); else digits_to_mpz(h.data() + (size_t)c * L, x, tmp2);
            mpz_mod(x, x, N[c]);                             // canonical
            if ((mpz_cmp_ui(x, 1) == 0) != (mpz_cmp(va[c], rho[c]) == 0)) { fprintf(stderr, "END CHECK: candidate %d is 1 by one way and not by the other: stop\n", c); exit(6); }
            prp[c] = stop ? 2 : mpz_cmp_ui(x, 1) == 0; char *hx = mpz_get_str(nullptr, 16, x); res_hex[c] = hx; free(hx); maxerr[c] = me[c] / 1e6;
        }
        return S;
    }
};

static void primorial(mpz_t out, unsigned long P) {
    std::vector<char> s(P + 1, 1); mpz_set_ui(out, 1);
    for (unsigned long i = 2; i <= P; i++) if (s[i]) { mpz_mul_ui(out, out, i); for (unsigned long j = i * i; j <= P; j += i) s[j] = 0; }
}
int main(int argc, char **argv) {
    int dev = 0, W = 16, check = 1000, npass = 4, prof = 0, nograph = 0, batch = 0, selftest = 0, fused = 0, selffft = 0, ntt = 0, selfntt = 0, cth = 512, tail = 1, selftail = 0, smpad = 0; long gecL = 1000, gecSpan = 500, inject = -1, stop = 0, sustain = 0; const char *dec = nullptr, *outfn = nullptr, *basefn = nullptr; std::string offs; std::vector<std::string> Ns;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--dec" && i + 1 < argc) dec = argv[++i];
        else if (a == "--expr" && i + 4 < argc) { mpz_t Pf, k, M, Nn; mpz_init(Pf); mpz_init(M); mpz_init(Nn); unsigned long P = strtoul(argv[i + 2], 0, 10); primorial(Pf, P);
            mpz_init_set_str(k, argv[i + 1], 10); mpz_mul(M, Pf, k); mpz_divexact_ui(M, M, strtoul(argv[i + 3], 0, 10));
            std::string js = argv[i + 4]; size_t p0 = 0;
            while (p0 <= js.size()) { size_t p1 = js.find(',', p0); if (p1 == std::string::npos) p1 = js.size(); long j = atol(js.substr(p0, p1 - p0).c_str());
                if (j >= 0) mpz_add_ui(Nn, M, j); else mpz_sub_ui(Nn, M, -j); char *sN = mpz_get_str(nullptr, 16, Nn); Ns.push_back(sN); free(sN); p0 = p1 + 1; }
            i += 4; mpz_clear(Pf); mpz_clear(k); mpz_clear(M); mpz_clear(Nn); }
        else if (a == "--base" && i + 1 < argc) basefn = argv[++i];
        else if (a == "--offs" && i + 1 < argc) offs = argv[++i];
        else if (a == "--device" && i + 1 < argc) dev = atoi(argv[++i]);
        else if (a == "--W" && i + 1 < argc) W = atoi(argv[++i]);
        else if (a == "--check" && i + 1 < argc) check = atoi(argv[++i]);
        else if (a == "--passes" && i + 1 < argc) npass = atoi(argv[++i]);
        else if (a == "--profile" && i + 1 < argc) prof = atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = atoi(argv[++i]);
        else if (a == "--nograph") nograph = 1;
        else if (a == "--selftest-carry") selftest = 1;
        else if (a == "--selftest-fft") selffft = 1;
        else if (a == "--fused") fused = 1;
        else if (a == "--ntt") ntt = 1;
        else if (a == "--selftest-ntt") selfntt = 1;
        else if (a == "--cthreads" && i + 1 < argc) cth = atoi(argv[++i]);
        else if (a == "--sustain" && i + 1 < argc) sustain = atol(argv[++i]);
        else if (a == "--tail" && i + 1 < argc) tail = atoi(argv[++i]);
        else if (a == "--smpad" && i + 1 < argc) smpad = atoi(argv[++i]);
        else if (a == "--selftest-tail") selftail = 1;
        else if (a == "--gec" && i + 1 < argc) gecL = atol(argv[++i]);
        else if (a == "--gec-span" && i + 1 < argc) gecSpan = atol(argv[++i]);
        else if (a == "--inject" && i + 1 < argc) inject = atol(argv[++i]);
        else if (a == "--stop" && i + 1 < argc) stop = atol(argv[++i]);
        else if (a == "--out" && i + 1 < argc) outfn = argv[++i];
        else { fprintf(stderr, "unknown or incomplete option %s\n", a.c_str()); return 2; }
    }
    if (dec) { FILE *f = fopen(dec, "r"); if (!f) { perror(dec); return 2; } mpz_t t; mpz_init(t);
        while (mpz_inp_str(t, f, 10) > 0) { char *sN = mpz_get_str(nullptr, 16, t); Ns.push_back(sN); free(sN); } fclose(f); mpz_clear(t); }
    if (basefn) { FILE *f = fopen(basefn, "r"); if (!f) { perror(basefn); return 2; } mpz_t M, Nn; mpz_init(M); mpz_init(Nn);
        if (mpz_inp_str(M, f, 16) == 0 || offs.empty()) { fprintf(stderr, "--base wants a hex number in the file and --offs j1,j2,...\n"); return 2; } fclose(f);
        size_t p0 = 0; while (p0 <= offs.size()) { size_t p1 = offs.find(',', p0); if (p1 == std::string::npos) p1 = offs.size(); long j = atol(offs.substr(p0, p1 - p0).c_str());
            if (j >= 0) mpz_add_ui(Nn, M, j); else mpz_sub_ui(Nn, M, -j); char *sN = mpz_get_str(nullptr, 16, Nn); Ns.push_back(sN); free(sN); p0 = p1 + 1; }
        mpz_clear(M); mpz_clear(Nn); }
    if (Ns.empty() || W != 16 || (ntt && fused)) { fprintf(stderr, "need --dec, --expr or --base with --offs; W = 16 only; --ntt and --fused exclude each other\n"); return 2; }
    if (ntt) W = 32;
    if (cth != 256 && cth != 512) { fprintf(stderr, "--cthreads is 256 or 512\n"); return 2; }
    if (tail < 0 || tail > 2) { fprintf(stderr, "--tail is 0 (three kernels), 1 (one kernel) or 2 (one kernel of 1024 threads)\n"); return 2; }
    if (smpad < 0 || smpad > 68000) { fprintf(stderr, "--smpad is 0 to 68000 bytes\n"); return 2; }
    if (batch > 1) { if (Ns.size() != 1) { fprintf(stderr, "--batch K wants exactly one number\n"); return 2; } Ns.resize(batch, Ns[0]); }
    Giant g; g.gecL = gecL; g.gecSpan = gecSpan; g.inject = inject; g.stop = stop; g.check_every = check; g.fused = fused; g.ntt = ntt; g.cth = cth; g.tail = tail; g.smpad = smpad; g.sustain = sustain; g.init(Ns, W, dev, npass); g.nograph = nograph;
    if (selffft) { if (!fused) { fprintf(stderr, "--selftest-fft wants --fused\n"); return 2; } return g.selftest_fft() ? 3 : 0; }
    if (selftail) { if (!ntt) { fprintf(stderr, "--selftest-tail wants --ntt\n"); return 2; } return g.selftest_tail() ? 3 : 0; }
    if (selfntt) { if (!ntt) { fprintf(stderr, "--selftest-ntt wants --ntt\n"); return 2; } return g.selftest_ntt() ? 3 : 0; }
    if (selftest) return (ntt ? g.selftest_carry_ntt() : g.selftest_carry()) ? 3 : 0;
#ifndef CPU_TEST
    if (prof) { g.start_values(); g.profile(prof); return 0; }
#else
    (void)prof;
#endif
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> res; std::vector<int> prp; std::vector<double> maxerr; long steps = g.run(res, prp, maxerr);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (int c = 0; c < g.K; c++) { std::string r64 = res[c].size() > 16 ? res[c].substr(res[c].size() - 16) : res[c]; size_t nz = r64.find_first_not_of('0'); r64 = nz == std::string::npos ? "0" : r64.substr(nz);
        printf("GIANT idx=%d bits=%zu words=%zu L=%zu batch=%d steps=%ld time=%.1f ms/step=%.3f ms/cand=%.4f maxerr=%.4f gec=%ld/%ld kern=%s verdict=%s res64=%s\n",
               c, mpz_sizeinbase(g.N[c], 2), g.L, g.L, g.K, steps, sec, 1000.0 * sec / steps, 1000.0 * sec / steps / g.K, maxerr[c], g.gec_alarms, g.gec_checks, g.ntt ? (g.tail2() ? "ntt_t2" : g.tail ? "ntt_t1" : "ntt") : g.fused ? "fused" : "cufft", prp[c] == 2 ? "PARTIAL" : prp[c] ? "PRP" : "composite", r64.c_str()); }
    if (g.sus_ms > 0) printf("SUSTAIN last %ld steps: %.3f ms/step = %.4f ms per candidate-step (whole run: %.4f)\n", sustain, g.sus_ms, g.sus_ms / g.K, 1000.0 * sec / steps / g.K);
    if (outfn) { FILE *f = fopen(outfn, "w"); if (!f) { perror(outfn); return 2; } for (int c = 0; c < g.K; c++) fprintf(f, "%s\n", res[c].c_str()); fclose(f); }
    return 0;
}
