#include "core/kernels.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2,fma,popcnt")))
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace binnocr {
namespace {
int up(int a, int b) { return (a + b - 1) / b; }
#if defined(__x86_64__)
const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
const bool has_avx2 = false;
#endif
}  // namespace

BitPanels pack_bits(const int8_t* w, int m, int n) {
    assert(n <= 65535);  // mismatch counts are summed in 16 bits
    BitPanels r{n, m, {}};
    const int g = up(n, 8);
    r.w.assign(size_t(up(m, 32)) * g * 32, 0);
    for (int o = 0; o < m; o++)
        for (int i = 0; i < n; i++)
            if (w[size_t(o) * n + i] > 0) r.w[(size_t(o / 32) * g + i / 8) * 32 + o % 32] |= uint8_t(1u << (i % 8));
    return r;
}

void w1a1_scalar(const BitPanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
    const int g = up(b.n, 8);
    for (int p = 0; p < positions; p++)
        for (int o = 0; o < b.m; o++) {
            int d = 0;
            for (int i = 0; i < g; i++)
                d += std::popcount(uint8_t(x[p * stride + i] ^ b.w[(size_t(o / 32) * g + i) * 32 + o % 32]));
            y[size_t(p) * b.m + o] = b.n - 2 * d;
        }
}

BytePanels pack_bytes(const int8_t* w, int m, int n) {
    BytePanels r{n, m, {}};
    const int g = up(n, 4);
    r.w.assign(size_t(up(m, 16)) * g * 64, 0);
    for (int o = 0; o < m; o++)
        for (int i = 0; i < n; i++) r.w[(size_t(o / 16) * g + i / 4) * 64 + (o % 16) * 4 + i % 4] = w[size_t(o) * n + i];
    return r;
}

void bytes_scalar(const BytePanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
    const int g = up(b.n, 4);
    for (int p = 0; p < positions; p++)
        for (int o = 0; o < b.m; o++) {
            int32_t s = 0;
            for (int i = 0; i < b.n; i++)
                s += b.w[(size_t(o / 16) * g + i / 4) * 64 + (o % 16) * 4 + i % 4] * int32_t(x[p * stride + i]);
            y[size_t(p) * b.m + o] = s;
        }
}

#if defined(__x86_64__)
namespace {

// Entry [a][b] is popcount(a ^ b): the mismatch count of two nibbles, read by vpshufb.
struct Lut {
    alignas(16) uint8_t t[16][16];
    constexpr Lut() : t{} {
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++) t[a][b] = uint8_t(std::popcount(unsigned(a ^ b)));
    }
};
constexpr Lut kLut;

template <int P>
AVX2 void w1a1_tile(const uint8_t* w, int g, const uint8_t* x, size_t stride, uint16_t* out) {
    const __m256i lo = _mm256_set1_epi8(15);
    __m256i s0[P], s1[P];
    for (int p = 0; p < P; p++) s0[p] = s1[p] = _mm256_setzero_si256();
    for (int i = 0; i < g;) {
        const int end = std::min(g, i + 31);  // 31 * 8 <= 255
        __m256i a[P];
        for (int p = 0; p < P; p++) a[p] = _mm256_setzero_si256();
        for (; i < end; i++) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 32));
            const __m256i l = _mm256_and_si256(v, lo), h = _mm256_and_si256(_mm256_srli_epi16(v, 4), lo);
            for (int p = 0; p < P; p++) {
                const uint8_t xb = x[p * stride + i];
                const __m256i tl = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kLut.t[xb & 15]));
                const __m256i th = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kLut.t[xb >> 4]));
                a[p] = _mm256_add_epi8(a[p], _mm256_add_epi8(_mm256_shuffle_epi8(tl, l), _mm256_shuffle_epi8(th, h)));
            }
        }
        for (int p = 0; p < P; p++) {
            s0[p] = _mm256_add_epi16(s0[p], _mm256_cvtepu8_epi16(_mm256_castsi256_si128(a[p])));
            s1[p] = _mm256_add_epi16(s1[p], _mm256_cvtepu8_epi16(_mm256_extracti128_si256(a[p], 1)));
        }
    }
    for (int p = 0; p < P; p++) {
        _mm256_storeu_si256((__m256i*)(out + p * 32), s0[p]);
        _mm256_storeu_si256((__m256i*)(out + p * 32 + 16), s1[p]);
    }
}

// Four positions of W1A8 with every register named: the compiler keeps all of them in registers, which it does not for arrays.
AVX2 void w1a8_tile4(const int8_t* w, int g, const uint8_t* x, size_t stride, int32_t* out) {
    const __m256i one = _mm256_set1_epi16(1), zero = _mm256_setzero_si256();
    const uint8_t *x0 = x, *x1 = x + stride, *x2 = x + 2 * stride, *x3 = x + 3 * stride;
    alignas(32) int32_t s[4][16] = {};
    for (int i = 0; i < g;) {
        const int end = std::min(g, i + 64);  // 64 * 510 <= 32767
        __m256i a0 = zero, b0 = zero, a1 = zero, b1 = zero, a2 = zero, b2 = zero, a3 = zero, b3 = zero;
        #pragma GCC unroll 4
        for (; i < end; ++i) {
            const __m256i u = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64)), v = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64 + 32));
            int32_t q0, q1, q2, q3;
            std::memcpy(&q0, x0 + size_t(i) * 4, 4), std::memcpy(&q1, x1 + size_t(i) * 4, 4), std::memcpy(&q2, x2 + size_t(i) * 4, 4), std::memcpy(&q3, x3 + size_t(i) * 4, 4);
            const __m256i v0 = _mm256_set1_epi32(q0), v1 = _mm256_set1_epi32(q1), v2 = _mm256_set1_epi32(q2), v3 = _mm256_set1_epi32(q3);
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(v0, u)), b0 = _mm256_add_epi16(b0, _mm256_maddubs_epi16(v0, v));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(v1, u)), b1 = _mm256_add_epi16(b1, _mm256_maddubs_epi16(v1, v));
            a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(v2, u)), b2 = _mm256_add_epi16(b2, _mm256_maddubs_epi16(v2, v));
            a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(v3, u)), b3 = _mm256_add_epi16(b3, _mm256_maddubs_epi16(v3, v));
        }
        const __m256i a[4] = {a0, a1, a2, a3}, b[4] = {b0, b1, b2, b3};
        for (int p = 0; p < 4; ++p) {
            __m256i *l = (__m256i*)s[p], *h = (__m256i*)(s[p] + 8);
            _mm256_store_si256(l, _mm256_add_epi32(_mm256_load_si256(l), _mm256_madd_epi16(a[p], one)));
            _mm256_store_si256(h, _mm256_add_epi32(_mm256_load_si256(h), _mm256_madd_epi16(b[p], one)));
        }
    }
    std::memcpy(out, s, sizeof(s));
}

template <bool Bin, int P>
AVX2 void byte_tile(const int8_t* w, int g, const uint8_t* x, size_t stride, int32_t* out) {
    const __m256i one = _mm256_set1_epi16(1);
    if constexpr (Bin) {
        alignas(32) int32_t s[P][16];
        std::memset(s, 0, sizeof(s));
        for (int i = 0; i < g;) {
            const int end = std::min(g, i + 64);  // 64 * 510 <= 32767
            __m256i a0[P], a1[P];
            for (int p = 0; p < P; p++) a0[p] = a1[p] = _mm256_setzero_si256();
            for (; i < end; i++) {
                const __m256i w0 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64));
                const __m256i w1 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64 + 32));
                for (int p = 0; p < P; p++) {
                    int32_t q;
                    std::memcpy(&q, x + p * stride + size_t(i) * 4, 4);
                    const __m256i v = _mm256_set1_epi32(q);
                    a0[p] = _mm256_add_epi16(a0[p], _mm256_maddubs_epi16(v, w0));
                    a1[p] = _mm256_add_epi16(a1[p], _mm256_maddubs_epi16(v, w1));
                }
            }
            for (int p = 0; p < P; p++) {
                __m256i s0 = _mm256_load_si256((const __m256i*)(s[p]));
                __m256i s1 = _mm256_load_si256((const __m256i*)(s[p] + 8));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0[p], one));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1[p], one));
                _mm256_store_si256((__m256i*)(s[p]), s0);
                _mm256_store_si256((__m256i*)(s[p] + 8), s1);
            }
        }
        std::memcpy(out, s, sizeof(s));
    } else {
        __m256i s0[P], s1[P];
        for (int p = 0; p < P; p++) s0[p] = s1[p] = _mm256_setzero_si256();
        for (int i = 0; i < g; i++) {
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64 + 32));
            for (int p = 0; p < P; p++) {
                int32_t q;
                std::memcpy(&q, x + p * stride + size_t(i) * 4, 4);
                const __m256i v = _mm256_set1_epi32(q);
                const __m256i m0 = _mm256_maddubs_epi16(v, w0), m1 = _mm256_maddubs_epi16(v, w1);
                s0[p] = _mm256_add_epi32(s0[p], _mm256_madd_epi16(m0, one));
                s1[p] = _mm256_add_epi32(s1[p], _mm256_madd_epi16(m1, one));
            }
        }
        for (int p = 0; p < P; p++) {
            _mm256_storeu_si256((__m256i*)(out + p * 16), s0[p]);
            _mm256_storeu_si256((__m256i*)(out + p * 16 + 8), s1[p]);
        }
    }
}

template <int P>
AVX2 void packed_w1_tile(const uint32_t* w, int g, const uint8_t* x, size_t stride, int32_t* out) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i one16 = _mm256_set1_epi16(1);
    alignas(32) int32_t s[P][16];
    std::memset(s, 0, sizeof(s));
    for (int i = 0; i < g;) {
        const int end = std::min(g, i + 64);
        __m256i a0[P], a1[P];
        for (int p = 0; p < P; p++) a0[p] = a1[p] = _mm256_setzero_si256();
        for (; i < end; i++) {
            const __m256i b0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(w[size_t(i) * 2])), shuf);
            const __m256i b1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(w[size_t(i) * 2 + 1])), shuf);
            const __m256i w0 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b0, mask), zero), one8);
            const __m256i w1 = _mm256_or_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b1, mask), zero), one8);
            for (int p = 0; p < P; p++) {
                int32_t q;
                std::memcpy(&q, x + p * stride + size_t(i) * 4, 4);
                const __m256i v = _mm256_set1_epi32(q);
                a0[p] = _mm256_add_epi16(a0[p], _mm256_maddubs_epi16(v, w0));
                a1[p] = _mm256_add_epi16(a1[p], _mm256_maddubs_epi16(v, w1));
            }
        }
        for (int p = 0; p < P; p++) {
            __m256i s0 = _mm256_load_si256((const __m256i*)(s[p]));
            __m256i s1 = _mm256_load_si256((const __m256i*)(s[p] + 8));
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(a0[p], one16));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(a1[p], one16));
            _mm256_store_si256((__m256i*)(s[p]), s0);
            _mm256_store_si256((__m256i*)(s[p] + 8), s1);
        }
    }
    std::memcpy(out, s, sizeof(s));
}

AVX2 void w1a1_avx2(const BitPanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads) {
    const int g = up(b.n, 8);
    const int n_panels = up(b.m, 32);
    const bool use_omp = (threads > 1) && (n_panels >= 2) && (int64_t(positions) * b.m * b.n >= 65536);
    #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
    for (int ob = 0; ob < n_panels; ++ob) {
        const __m256i n = _mm256_set1_epi32(b.n);
        const int o = ob * 32;
        const uint8_t* w = b.w.data() + size_t(ob) * g * 32;
        const int k = std::min(32, b.m - o);
        for (int p = 0; p < positions;) {
            uint16_t t[4 * 32];
            const int c = positions - p >= 4 ? 4 : 1;
            if (c == 4) w1a1_tile<4>(w, g, x + p * stride, stride, t);
            else w1a1_tile<1>(w, g, x + p * stride, stride, t);
            for (int q = 0; q < c; q++) {
                int32_t r[32];
                for (int j = 0; j < 32; j += 8) {
                    const __m256i d = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(t + q * 32 + j)));
                    _mm256_storeu_si256((__m256i*)(r + j), _mm256_sub_epi32(n, _mm256_add_epi32(d, d)));
                }
                std::memcpy(y + size_t(p + q) * b.m + o, r, k * 4);
            }
            p += c;
        }
    }
}

template <bool Bin>
AVX2 void bytes_avx2(const BytePanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads) {
    const int g = up(b.n, 4);
    const int n_panels = up(b.m, 16);
    const bool use_omp = (threads > 1) && (n_panels >= 4) && (int64_t(positions) * b.m * b.n >= 262144);
    #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
    for (int ob = 0; ob < n_panels; ++ob) {
        const int o = ob * 16;
        const int8_t* w = b.w.data() + size_t(ob) * g * 64;
        const int k = std::min(16, b.m - o);
        for (int p = 0; p < positions;) {
            int32_t t[4 * 16];
            const int rem = positions - p;
            int c;
            if (rem >= 4) { c = 4; if constexpr (Bin) w1a8_tile4(w, g, x + p * stride, stride, t); else byte_tile<Bin, 4>(w, g, x + p * stride, stride, t); }
            else if (rem == 3) { c = 3; byte_tile<Bin, 3>(w, g, x + p * stride, stride, t); }
            else if (rem == 2) { c = 2; byte_tile<Bin, 2>(w, g, x + p * stride, stride, t); }
            else { c = 1; byte_tile<Bin, 1>(w, g, x + p * stride, stride, t); }
            for (int q = 0; q < c; q++) std::memcpy(y + size_t(p + q) * b.m + o, t + q * 16, k * 4);
            p += c;
        }
    }
}

AVX2 void packed_w1_avx2(const PackedW1Panels& b, const uint8_t* x, size_t stride, int positions, int32_t* y, int threads) {
    const int g = up(b.n, 4);
    const int n_panels = up(b.m, 16);
    const bool use_omp = (threads > 1) && (n_panels >= 4) && (int64_t(positions) * b.m * b.n >= 262144);
    #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
    for (int ob = 0; ob < n_panels; ++ob) {
        const int o = ob * 16;
        const uint32_t* w = b.w.data() + size_t(ob) * g * 2;
        const int k = std::min(16, b.m - o);
        for (int p = 0; p < positions;) {
            int32_t t[4 * 16];
            const int rem = positions - p;
            int c;
            if (rem >= 4) { c = 4; packed_w1_tile<4>(w, g, x + p * stride, stride, t); }
            else if (rem == 3) { c = 3; packed_w1_tile<3>(w, g, x + p * stride, stride, t); }
            else if (rem == 2) { c = 2; packed_w1_tile<2>(w, g, x + p * stride, stride, t); }
            else { c = 1; packed_w1_tile<1>(w, g, x + p * stride, stride, t); }
            for (int q = 0; q < c; q++) std::memcpy(y + size_t(p + q) * b.m + o, t + q * 16, k * 4);
            p += c;
        }
    }
}

// W1A8 by table lookup. The 16 possible sums of every four inputs are laid down as low and high bytes; the weight bits of 32 outputs
// pick them with one shuffle. Two positions at a time share the work on the weights.
AVX2 int32_t lut_tables(const uint8_t* q, int g, size_t stride, uint8_t* tab) {  // 64 bytes for every eight inputs; returns the sum of the row
    // Four products with 0 or 1 for each of the 16 sums, in the order in which the horizontal additions leave them.
    alignas(32) static const auto mask = [] {
        struct { uint8_t b[64]; } m{};
        const int first[4] = {0, 8, 4, 12};
        for (int l = 0; l < 4; ++l) for (int e = 0; e < 4; ++e) for (int j = 0; j < 4; ++j) m.b[l * 16 + e * 4 + j] = static_cast<uint8_t>(((first[l] + e) >> j) & 1);
        return m;
    }();
    const __m256i m0 = _mm256_loadu_si256((const __m256i*)mask.b), m1 = _mm256_loadu_si256((const __m256i*)(mask.b + 32));
    const __m256i low8 = _mm256_set1_epi16(255), zero = _mm256_setzero_si256();
    const int full = std::min(2 * g, static_cast<int>(stride / 4));
    int i = 0;
    for (; i < full; ++i) {
        int32_t v;
        std::memcpy(&v, q + size_t(i) * 4, 4);
        const __m256i x = _mm256_set1_epi32(v), t = _mm256_hadd_epi16(_mm256_maddubs_epi16(x, m0), _mm256_maddubs_epi16(x, m1));
        const __m256i two = _mm256_packus_epi16(_mm256_and_si256(t, low8), _mm256_srli_epi16(t, 8));
        _mm256_store_si256((__m256i*)(tab + size_t(i) * 32), _mm256_permute4x64_epi64(two, 0xD8));
    }
    for (; i < 2 * g; ++i) _mm256_store_si256((__m256i*)(tab + size_t(i) * 32), zero);
    __m256i sum = zero;
    int k = 0;
    for (; k + 32 <= full * 4; k += 32) sum = _mm256_add_epi64(sum, _mm256_sad_epu8(_mm256_loadu_si256((const __m256i*)(q + k)), zero));
    alignas(32) int64_t s[4];
    _mm256_store_si256((__m256i*)s, sum);
    int64_t total = s[0] + s[1] + s[2] + s[3];
    for (; k < full * 4; ++k) total += q[k];
    return static_cast<int32_t>(total);
}

struct LutSums { __m256i even[2], odd[2]; };  // sums of the outputs 0, 2, 4, ... and 1, 3, 5, ..., as 32-bit numbers

AVX2 inline void lut_widen(__m256i* s, __m256i v) {
    s[0] = _mm256_add_epi32(s[0], _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)));
    s[1] = _mm256_add_epi32(s[1], _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)));
}

struct LutPart { __m256i all, odd, high; };  // `all` holds even + 256 * odd bytes, modulo 2^16

AVX2 inline __attribute__((always_inline)) void lut_step(LutPart& s, const uint8_t* tab, __m256i a, __m256i c) {
    const __m128i* t = (const __m128i*)tab;
    const __m256i l0 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(t)), a);
    const __m256i l1 = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(t + 2)), c);
    s.high = _mm256_add_epi8(s.high, _mm256_add_epi8(_mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(t + 1)), a),
                                                     _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(t + 3)), c)));
    s.all = _mm256_add_epi16(s.all, _mm256_add_epi16(l0, l1));
    s.odd = _mm256_add_epi16(s.odd, _mm256_add_epi16(_mm256_srli_epi16(l0, 8), _mm256_srli_epi16(l1, 8)));
}

template <int R>
AVX2 void lut_block(const uint8_t* w, int g, const uint8_t* const* tab, LutSums* out) {
    const __m256i low4 = _mm256_set1_epi8(15), zero = _mm256_setzero_si256();
    for (int r = 0; r < R; ++r) out[r] = {{zero, zero}, {zero, zero}};
    for (int i = 0; i < g;) {
        const int end = std::min(g, i + 40);  // the high bytes are at most 3, twice per group: 40 * 6 <= 255
        LutPart p0{zero, zero, zero}, p1{zero, zero, zero};
        for (; i < end; ++i) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 32));
            const __m256i a = _mm256_and_si256(v, low4), c = _mm256_and_si256(_mm256_srli_epi16(v, 4), low4);
            lut_step(p0, tab[0] + size_t(i) * 64, a, c);
            if constexpr (R == 2) lut_step(p1, tab[1] + size_t(i) * 64, a, c);
        }
        const LutPart* part[2] = {&p0, &p1};
        for (int r = 0; r < R; ++r) {
            const LutPart& p = *part[r];
            lut_widen(out[r].even, _mm256_sub_epi16(p.all, _mm256_slli_epi16(p.odd, 8)));
            lut_widen(out[r].even, _mm256_slli_epi16(p.high, 8));
            lut_widen(out[r].odd, p.odd);
            lut_widen(out[r].odd, _mm256_andnot_si256(_mm256_set1_epi16(255), p.high));
        }
    }
}

// Inputs with weight +1 were summed: the sum over all with their signs is twice that, less the sum of the row.
AVX2 void lut_store(int32_t* out, int m, const LutSums& s, int32_t total) {
    const __m256i t = _mm256_set1_epi32(total);
    alignas(32) int32_t tmp[32];
    int32_t* to = m >= 32 ? out : tmp;
    for (int h = 0; h < 2; ++h) {
        const __m256i a = _mm256_sub_epi32(_mm256_slli_epi32(s.even[h], 1), t), b = _mm256_sub_epi32(_mm256_slli_epi32(s.odd[h], 1), t);
        const __m256i l = _mm256_unpacklo_epi32(a, b), u = _mm256_unpackhi_epi32(a, b);
        _mm256_storeu_si256((__m256i*)(to + 16 * h), _mm256_permute2x128_si256(l, u, 0x20));
        _mm256_storeu_si256((__m256i*)(to + 16 * h + 8), _mm256_permute2x128_si256(l, u, 0x31));
    }
    if (m < 32) std::memcpy(out, tmp, size_t(m) * 4);
}

AVX2 void w1a8_lut_avx2(const BitPanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
    const int g = up(b.n, 8), n_panels = up(b.m, 32);
    const size_t one = size_t(g) * 64;
    thread_local std::vector<uint8_t> store;
    if (store.size() < 2 * one + 32) store.resize(2 * one + 32);
    uint8_t* base = store.data() + (32 - reinterpret_cast<uintptr_t>(store.data()) % 32) % 32;
    const uint8_t* tab[2] = {base, base + one};
    for (int p = 0; p < positions; p += 2) {
        const int rows = std::min(2, positions - p);
        int32_t total[2] = {};
        for (int r = 0; r < rows; ++r) total[r] = lut_tables(x + size_t(p + r) * stride, g, stride, base + one * size_t(r));
        for (int ob = 0; ob < n_panels; ++ob) {
            const uint8_t* w = b.w.data() + size_t(ob) * g * 32;
            LutSums s[2];
            rows == 2 ? lut_block<2>(w, g, tab, s) : lut_block<1>(w, g, tab, s);
            for (int r = 0; r < rows; ++r) lut_store(y + size_t(p + r) * b.m + ob * 32, std::min(32, b.m - ob * 32), s[r], total[r]);
        }
    }
}

AVX2 void quantize_row_avx2(const float* x, int n, uint8_t* qx, float& xmin, float& scale) {
    int i = 0;
    float lo = x[0], hi = x[0];
    if (n >= 8) {
        __m256 vlo = _mm256_loadu_ps(x);
        __m256 vhi = vlo;
        for (i = 8; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            vlo = _mm256_min_ps(vlo, vx);
            vhi = _mm256_max_ps(vhi, vx);
        }
        __m128 l4 = _mm_min_ps(_mm256_castps256_ps128(vlo), _mm256_extractf128_ps(vlo, 1));
        __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(vhi), _mm256_extractf128_ps(vhi, 1));
        l4 = _mm_min_ps(l4, _mm_movehl_ps(l4, l4));
        h4 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
        l4 = _mm_min_ss(l4, _mm_shuffle_ps(l4, l4, 1));
        h4 = _mm_max_ss(h4, _mm_shuffle_ps(h4, h4, 1));
        lo = _mm_cvtss_f32(l4);
        hi = _mm_cvtss_f32(h4);
    }
    for (; i < n; ++i) {
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    const float rng = std::max(hi - lo, 1e-8f);
    const float s = rng / 255.0f;
    const float inv_s = 255.0f / rng;
    xmin = lo;
    scale = s;

    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vinv = _mm256_set1_ps(inv_s);
    const __m256 vhalf = _mm256_set1_ps(0.5f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i q0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vlo), vinv, vhalf));
        __m256i q1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vlo), vinv, vhalf));
        __m256i q2 = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 16), vlo), vinv, vhalf));
        __m256i q3 = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 24), vlo), vinv, vhalf));
        __m256i p01 = _mm256_packus_epi32(q0, q1);
        __m256i p23 = _mm256_packus_epi32(q2, q3);
        __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
        _mm256_storeu_si256((__m256i*)(qx + i), p8);
    }
    for (; i + 8 <= n; i += 8) {
        __m256i q0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vlo), vinv, vhalf));
        __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        _mm_storel_epi64((__m128i*)(qx + i), _mm_packus_epi16(p16, p16));
    }
    for (; i < n; ++i) {
        int q = static_cast<int>((x[i] - lo) * inv_s + 0.5f);
        qx[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
    }
}

// The second half of quantize_row_avx2, with a known range.
AVX2 void quantize_span_avx2(const float* x, int n, float lo, float inv_s, uint8_t* qx) {
    const __m256 vlo = _mm256_set1_ps(lo), vinv = _mm256_set1_ps(inv_s), vhalf = _mm256_set1_ps(0.5f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const auto q = [&](int i) __attribute__((target("avx2,fma"), always_inline)) { return _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vlo), vinv, vhalf)); };
    int i = 0;
    for (; i + 32 <= n; i += 32)
        _mm256_storeu_si256((__m256i*)(qx + i), _mm256_permutevar8x32_epi32(_mm256_packus_epi16(_mm256_packus_epi32(q(i), q(i + 8)), _mm256_packus_epi32(q(i + 16), q(i + 24))), perm));
    for (; i + 8 <= n; i += 8) {
        const __m256i q0 = q(i);
        const __m128i p16 = _mm_packus_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
        _mm_storel_epi64((__m128i*)(qx + i), _mm_packus_epi16(p16, p16));
    }
    for (; i < n; ++i) qx[i] = static_cast<uint8_t>(std::clamp(static_cast<int>((x[i] - lo) * inv_s + 0.5f), 0, 255));
}

AVX2 int finish_w1a8_avx2(const int32_t* acc, float lo, float step, const float* w_sum, const float* scale, const float* bias, const float* shortcut,
                          const float* slope, int n, float* y) {
    const __m256 vlo = _mm256_set1_ps(lo), vst = _mm256_set1_ps(step);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 a = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(acc + i)));
        const __m256 u = _mm256_fmadd_ps(a, vst, _mm256_mul_ps(vlo, _mm256_loadu_ps(w_sum + i)));
        const __m256 v = _mm256_add_ps(_mm256_fmadd_ps(u, _mm256_loadu_ps(scale + i), _mm256_loadu_ps(bias + i)), _mm256_loadu_ps(shortcut + i));
        _mm256_storeu_ps(y + i, _mm256_blendv_ps(v, _mm256_mul_ps(v, _mm256_loadu_ps(slope + i)), v));  // the sign bit selects
    }
    return i;
}

AVX2 void pixel_ranges_avx2(const float* x, int count, int c, float* lo, float* hi) {
    for (int p = 0; p < count; ++p, x += c) {
        __m256 a = _mm256_loadu_ps(x), b = a;
        for (int i = 8; i + 8 <= c; i += 8) {
            const __m256 v = _mm256_loadu_ps(x + i);
            a = _mm256_min_ps(a, v), b = _mm256_max_ps(b, v);
        }
        __m128 l = _mm_min_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)), h = _mm_max_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1));
        l = _mm_min_ps(l, _mm_movehl_ps(l, l)), h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        lo[p] = _mm_cvtss_f32(_mm_min_ss(l, _mm_shuffle_ps(l, l, 1))), hi[p] = _mm_cvtss_f32(_mm_max_ss(h, _mm_shuffle_ps(h, h, 1)));
    }
}

AVX2 float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

AVX2 void matmul_i8_f32_avx2(const int8_t* w, const float* scale, const float* bias,
                             const float* x, int P, int m, int n, float* y, int threads) {
    const int n4 = m / 4;
    const bool use_omp = (threads > 1) && (n4 >= 8) && (int64_t(P) * m * n >= 131072);
    #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
    for (int ob = 0; ob < n4; ++ob) {
        const int o = ob * 4;
        const int8_t* w0 = w + size_t(o + 0) * n;
        const int8_t* w1 = w + size_t(o + 1) * n;
        const int8_t* w2 = w + size_t(o + 2) * n;
        const int8_t* w3 = w + size_t(o + 3) * n;
        for (int p = 0; p < P; ++p) {
            const float* xp = x + size_t(p) * n;
            float* yp = y + size_t(p) * m;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= n; d += 8) {
                __m256 vx = _mm256_loadu_ps(xp + d);
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w0 + d)))), vx, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w1 + d)))), vx, a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w2 + d)))), vx, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(w3 + d)))), vx, a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; d < n; ++d) {
                float xd = xp[d];
                s0 += w0[d] * xd; s1 += w1[d] * xd; s2 += w2[d] * xd; s3 += w3[d] * xd;
            }
            yp[o + 0] = s0 * scale[o + 0] + bias[o + 0];
            yp[o + 1] = s1 * scale[o + 1] + bias[o + 1];
            yp[o + 2] = s2 * scale[o + 2] + bias[o + 2];
            yp[o + 3] = s3 * scale[o + 3] + bias[o + 3];
        }
    }
    for (int o = n4 * 4; o < m; ++o) {
        const int8_t* wo = w + size_t(o) * n;
        for (int p = 0; p < P; ++p) {
            const float* xp = x + size_t(p) * n;
            float* yp = y + size_t(p) * m;
            __m256 a0 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 8 <= n; d += 8) {
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(wo + d)))),
                                     _mm256_loadu_ps(xp + d), a0);
            }
            float s0 = hsum256_ps(a0);
            for (; d < n; ++d) s0 += wo[d] * xp[d];
            yp[o] = s0 * scale[o] + bias[o];
        }
    }
}

// ============================================================================
// BiTorch Standalone AVX2/POPCNT + Harley-Seal CSA W1A1 BGEMM & Bit-Packer
// Ported from BiTorch/csrc/cpu/{pack_avx2.cpp, bgemm_avx2.cpp} (zero LibTorch dep)
// ============================================================================

AVX2 void bitorch_pack_bits_avx2(const float* input, uint64_t* output, int rows, int cols, int threads) {
    const size_t words = bitorch_words_u64(cols);
    const int full_words = cols / 64;
    const int rem = cols % 64;
    const bool use_omp = (threads > 1) && (int64_t(rows) * cols >= 65536);
    #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
    for (int r = 0; r < rows; ++r) {
        const float* in_row = input + size_t(r) * cols;
        uint64_t* out_row = output + size_t(r) * words;
        const __m256 zero = _mm256_setzero_ps();
        for (int w = 0; w < full_words; ++w) {
            const float* p = in_row + size_t(w) * 64;
            uint64_t m0 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p +  0), zero, _CMP_GE_OQ)));
            uint64_t m1 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p +  8), zero, _CMP_GE_OQ)));
            uint64_t m2 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 16), zero, _CMP_GE_OQ)));
            uint64_t m3 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 24), zero, _CMP_GE_OQ)));
            uint64_t m4 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 32), zero, _CMP_GE_OQ)));
            uint64_t m5 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 40), zero, _CMP_GE_OQ)));
            uint64_t m6 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 48), zero, _CMP_GE_OQ)));
            uint64_t m7 = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(p + 56), zero, _CMP_GE_OQ)));
            out_row[w] = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24) |
                         (m4 << 32) | (m5 << 40) | (m6 << 48) | (m7 << 56);
        }
        if (rem > 0) {
            uint64_t tail = 0;
            const float* p = in_row + size_t(full_words) * 64;
            for (int b = 0; b < rem; ++b) {
                if (p[b] >= 0.0f) tail |= (uint64_t(1) << b);
            }
            out_row[full_words] = tail;
        }
    }
}

AVX2 static inline __m256i bt_popcnt256(__m256i v, __m256i lookup, __m256i low_mask) {
    __m256i lo = _mm256_and_si256(v, low_mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low_mask);
    return _mm256_sad_epu8(_mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo),
                                           _mm256_shuffle_epi8(lookup, hi)),
                           _mm256_setzero_si256());
}

AVX2 static inline void bt_csa256(__m256i& h, __m256i& l, __m256i a, __m256i b, __m256i c) {
    __m256i u = _mm256_xor_si256(a, b);
    h = _mm256_or_si256(_mm256_and_si256(a, b), _mm256_and_si256(u, c));
    l = _mm256_xor_si256(u, c);
}

AVX2 static inline int32_t bt_hsum_epi64(__m256i v) {
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return static_cast<int32_t>(_mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1));
}

AVX2 static inline __m256i bt_load_xor256(const uint64_t* a, const uint64_t* b, size_t off) {
    return _mm256_xor_si256(_mm256_loadu_si256((const __m256i*)(a + off)),
                            _mm256_loadu_si256((const __m256i*)(b + off)));
}

AVX2 static inline void bt_accum_pop8(__m256i va, __m256i vb, __m256i lookup, __m256i low_mask, __m256i& dst) {
    __m256i x = _mm256_xor_si256(va, vb);
    __m256i lo = _mm256_and_si256(x, low_mask);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
    dst = _mm256_add_epi8(dst, _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo),
                                               _mm256_shuffle_epi8(lookup, hi)));
}

AVX2 static inline int32_t bt_xnor_popcnt_vec(const uint64_t* __restrict__ a,
                                             const uint64_t* __restrict__ b,
                                             size_t K_words) {
    size_t k = 0;
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    __m256i total = _mm256_setzero_si256();
    if (K_words >= 32) {
        __m256i ones = _mm256_setzero_si256(), twos = _mm256_setzero_si256();
        __m256i fours = _mm256_setzero_si256(), eights = _mm256_setzero_si256();
        for (; k + 32 <= K_words; k += 32) {
            __m256i twosA, twosB, foursA, foursB;
            bt_csa256(twosA, ones, ones, bt_load_xor256(a, b, k + 0),  bt_load_xor256(a, b, k + 4));
            bt_csa256(twosB, ones, ones, bt_load_xor256(a, b, k + 8),  bt_load_xor256(a, b, k + 12));
            bt_csa256(foursA, twos, twos, twosA, twosB);
            bt_csa256(twosA, ones, ones, bt_load_xor256(a, b, k + 16), bt_load_xor256(a, b, k + 20));
            bt_csa256(twosB, ones, ones, bt_load_xor256(a, b, k + 24), bt_load_xor256(a, b, k + 28));
            bt_csa256(foursB, twos, twos, twosA, twosB);
            bt_csa256(eights, fours, fours, foursA, foursB);
            total = _mm256_add_epi64(total, bt_popcnt256(eights, lookup, low_mask));
        }
        total = _mm256_slli_epi64(total, 3);
        total = _mm256_add_epi64(total, _mm256_slli_epi64(bt_popcnt256(fours, lookup, low_mask), 2));
        total = _mm256_add_epi64(total, _mm256_slli_epi64(bt_popcnt256(twos, lookup, low_mask), 1));
        total = _mm256_add_epi64(total, bt_popcnt256(ones, lookup, low_mask));
    }
    for (; k + 4 <= K_words; k += 4) {
        __m256i x = bt_load_xor256(a, b, k);
        total = _mm256_add_epi64(total, bt_popcnt256(x, lookup, low_mask));
    }
    int32_t acc = bt_hsum_epi64(total);
    for (; k < K_words; ++k) acc += static_cast<int32_t>(_mm_popcnt_u64(a[k] ^ b[k]));
    return acc;
}

AVX2 static inline void bt_microkernel_4x4(
    const uint64_t* __restrict__ A, const uint64_t* __restrict__ B,
    float* __restrict__ C, const float* __restrict__ alpha, const float* __restrict__ bias,
    int m, int n, int N, int K, size_t K_words) {
    const uint64_t* a0 = A + size_t(m + 0) * K_words;
    const uint64_t* a1 = A + size_t(m + 1) * K_words;
    const uint64_t* a2 = A + size_t(m + 2) * K_words;
    const uint64_t* a3 = A + size_t(m + 3) * K_words;
    const uint64_t* b0 = B + size_t(n + 0) * K_words;
    const uint64_t* b1 = B + size_t(n + 1) * K_words;
    const uint64_t* b2 = B + size_t(n + 2) * K_words;
    const uint64_t* b3 = B + size_t(n + 3) * K_words;
    int32_t acc[4][4] = {{0}};
    if (K_words >= 4) {
        const __m256i lookup = _mm256_setr_epi8(
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
        const __m256i low_mask = _mm256_set1_epi8(0x0F);
        const __m256i zero = _mm256_setzero_si256();
        __m256i vtot[4][4];
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) vtot[i][j] = zero;
        size_t k = 0;
        while (k + 4 <= K_words) {
            const size_t chunk_end = std::min(k + 120, K_words & ~size_t(3));
            __m256i vacc8[4][4];
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) vacc8[i][j] = zero;
            for (; k < chunk_end; k += 4) {
                __m256i va0 = _mm256_loadu_si256((const __m256i*)(a0 + k));
                __m256i va1 = _mm256_loadu_si256((const __m256i*)(a1 + k));
                __m256i va2 = _mm256_loadu_si256((const __m256i*)(a2 + k));
                __m256i va3 = _mm256_loadu_si256((const __m256i*)(a3 + k));
                const uint64_t* bs[4] = {b0 + k, b1 + k, b2 + k, b3 + k};
                for (int j = 0; j < 4; ++j) {
                    __m256i vb = _mm256_loadu_si256((const __m256i*)(bs[j]));
                    bt_accum_pop8(va0, vb, lookup, low_mask, vacc8[0][j]);
                    bt_accum_pop8(va1, vb, lookup, low_mask, vacc8[1][j]);
                    bt_accum_pop8(va2, vb, lookup, low_mask, vacc8[2][j]);
                    bt_accum_pop8(va3, vb, lookup, low_mask, vacc8[3][j]);
                }
            }
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    vtot[i][j] = _mm256_add_epi64(vtot[i][j], _mm256_sad_epu8(vacc8[i][j], zero));
        }
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = bt_hsum_epi64(vtot[i][j]);
        for (; k < K_words; ++k) {
            uint64_t wa[4] = {a0[k], a1[k], a2[k], a3[k]};
            uint64_t wb[4] = {b0[k], b1[k], b2[k], b3[k]};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += static_cast<int32_t>(_mm_popcnt_u64(wa[i] ^ wb[j]));
        }
    } else {
        for (size_t k = 0; k < K_words; ++k) {
            uint64_t wa[4] = {a0[k], a1[k], a2[k], a3[k]};
            uint64_t wb[4] = {b0[k], b1[k], b2[k], b3[k]};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += static_cast<int32_t>(_mm_popcnt_u64(wa[i] ^ wb[j]));
        }
    }
    const float Kf = static_cast<float>(K);
    const float al[4] = {alpha ? alpha[n+0] : 1.f, alpha ? alpha[n+1] : 1.f, alpha ? alpha[n+2] : 1.f, alpha ? alpha[n+3] : 1.f};
    const float bi[4] = {bias ? bias[n+0] : 0.f, bias ? bias[n+1] : 0.f, bias ? bias[n+2] : 0.f, bias ? bias[n+3] : 0.f};
    for (int i = 0; i < 4; ++i) {
        float* c_row = C + size_t(m + i) * N + n;
        for (int j = 0; j < 4; ++j) c_row[j] = (Kf - 2.0f * static_cast<float>(acc[i][j])) * al[j] + bi[j];
    }
}

AVX2 void bitorch_bgemm_avx2(const uint64_t* A, const uint64_t* B, float* C,
                             const float* alpha, const float* bias, int M, int N, int K, int threads) {
    const size_t K_words = bitorch_words_u64(K);
    const float Kf = static_cast<float>(K);
    constexpr int BM = 64, BN = 64;
    const int nm = up(M, BM), nn = up(N, BN), total_tiles = nm * nn;
    const bool use_omp = (threads > 1) && (int64_t(M) * N * int64_t(K_words) >= 8192);
    if (total_tiles >= 4) {
        #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp)
        for (int tile = 0; tile < total_tiles; ++tile) {
            const int m0 = (tile / nn) * BM, n0 = (tile % nn) * BN;
            const int m_end = std::min(m0 + BM, M), n_end = std::min(n0 + BN, N);
            int m = m0;
            for (; m + 4 <= m_end; m += 4) {
                int n = n0;
                for (; n + 4 <= n_end; n += 4) bt_microkernel_4x4(A, B, C, alpha, bias, m, n, N, K, K_words);
                for (; n < n_end; ++n) {
                    const float al = alpha ? alpha[n] : 1.f, bi = bias ? bias[n] : 0.f;
                    for (int ii = 0; ii < 4; ++ii) {
                        int32_t p = bt_xnor_popcnt_vec(A + size_t(m + ii) * K_words, B + size_t(n) * K_words, K_words);
                        C[size_t(m + ii) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                    }
                }
            }
            for (; m < m_end; ++m) {
                for (int n = n0; n < n_end; ++n) {
                    int32_t p = bt_xnor_popcnt_vec(A + size_t(m) * K_words, B + size_t(n) * K_words, K_words);
                    const float al = alpha ? alpha[n] : 1.f, bi = bias ? bias[n] : 0.f;
                    C[size_t(m) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                }
            }
        }
    } else if (M >= 4) {
        const int m_blocks = up(M, 4);
        #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp && m_blocks >= 2)
        for (int mb = 0; mb < m_blocks; ++mb) {
            const int m0 = mb * 4;
            if (m0 + 4 <= M) {
                int n = 0;
                for (; n + 4 <= N; n += 4) bt_microkernel_4x4(A, B, C, alpha, bias, m0, n, N, K, K_words);
                for (; n < N; ++n) {
                    const float al = alpha ? alpha[n] : 1.f, bi = bias ? bias[n] : 0.f;
                    for (int ii = 0; ii < 4; ++ii) {
                        int32_t p = bt_xnor_popcnt_vec(A + size_t(m0 + ii) * K_words, B + size_t(n) * K_words, K_words);
                        C[size_t(m0 + ii) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                    }
                }
            } else {
                for (int m = m0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        int32_t p = bt_xnor_popcnt_vec(A + size_t(m) * K_words, B + size_t(n) * K_words, K_words);
                        const float al = alpha ? alpha[n] : 1.f, bi = bias ? bias[n] : 0.f;
                        C[size_t(m) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
                    }
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static) num_threads(threads) if(use_omp && N >= 16)
        for (int n = 0; n < N; ++n) {
            const uint64_t* b_row = B + size_t(n) * K_words;
            const float al = alpha ? alpha[n] : 1.f, bi = bias ? bias[n] : 0.f;
            for (int m = 0; m < M; ++m) {
                int32_t p = bt_xnor_popcnt_vec(A + size_t(m) * K_words, b_row, K_words);
                C[size_t(m) * N + n] = (Kf - 2.0f * static_cast<float>(p)) * al + bi;
            }
        }
    }
}
}  // namespace
#endif

void w1a1(const BitPanels& b, const uint8_t* x, size_t s, int p, int32_t* y, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return w1a1_avx2(b, x, s, p, y, threads);
#endif
    (void)threads;
    w1a1_scalar(b, x, s, p, y);
}
void w1a8(const BytePanels& b, const uint8_t* x, size_t s, int p, int32_t* y, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return bytes_avx2<true>(b, x, s, p, y, threads);
#endif
    (void)threads;
    bytes_scalar(b, x, s, p, y);
}
void int8(const BytePanels& b, const uint8_t* x, size_t s, int p, int32_t* y, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return bytes_avx2<false>(b, x, s, p, y, threads);
#endif
    (void)threads;
    bytes_scalar(b, x, s, p, y);
}

PackedW1Panels pack_w1(const int8_t* w, int m, int n) {
    PackedW1Panels r{n, m, {}};
    const int g = up(n, 4);
    r.w.assign(size_t(up(m, 16)) * g * 2, 0u);
    for (int o = 0; o < m; ++o) {
        const int ob = o / 16, ol = o % 16;
        const int half = ol >> 3, lane = (ol & 7) * 4;
        for (int i = 0; i < n; ++i) {
            if (w[size_t(o) * n + i] > 0) {
                r.w[(size_t(ob) * g + i / 4) * 2 + half] |= uint32_t(1u) << (lane + (i & 3));
            }
        }
    }
    return r;
}

PackedW1Panels pack_w1_from_bit1(const uint8_t* bit1, int m, int n, std::vector<float>& w_sum) {
    PackedW1Panels r{n, m, {}};
    const int g = up(n, 4);
    const size_t row_bytes = (size_t(n) + 7) / 8;
    r.w.assign(size_t(up(m, 16)) * g * 2, 0u);
    w_sum.assign(m, 0.f);
    for (int o = 0; o < m; ++o) {
        const uint8_t* row = bit1 + size_t(o) * row_bytes;
        const int ob = o / 16, ol = o % 16;
        const int half = ol >> 3, lane = (ol & 7) * 4;
        int pos_cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (row[i >> 3] & (1u << (i & 7))) {
                r.w[(size_t(ob) * g + i / 4) * 2 + half] |= uint32_t(1u) << (lane + (i & 3));
                ++pos_cnt;
            }
        }
        w_sum[o] = static_cast<float>(2 * pos_cnt - n);
    }
    return r;
}

void w1a8_packed(const PackedW1Panels& b, const uint8_t* x, size_t s, int p, int32_t* y, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return packed_w1_avx2(b, x, s, p, y, threads);
#endif
    (void)threads;
    const int g = up(b.n, 4);
    for (int pos = 0; pos < p; ++pos) {
        for (int o = 0; o < b.m; ++o) {
            const int ob = o / 16, ol = o % 16;
            const int half = ol >> 3, lane = (ol & 7) * 4;
            int32_t acc = 0;
            for (int i = 0; i < b.n; ++i) {
                uint32_t word = b.w[(size_t(ob) * g + i / 4) * 2 + half];
                int32_t wv = ((word >> (lane + (i & 3))) & 1u) ? 1 : -1;
                acc += wv * int32_t(x[pos * s + i]);
            }
            y[size_t(pos) * b.m + o] = acc;
        }
    }
}

void w1a8_lut(const BitPanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
#if defined(__x86_64__)
    if (has_avx2) return w1a8_lut_avx2(b, x, stride, positions, y);
#endif
    const int g = up(b.n, 8);
    for (int p = 0; p < positions; ++p)
        for (int o = 0; o < b.m; ++o) {
            int32_t acc = 0;
            for (int i = 0; i < b.n; ++i) acc += (b.w[(size_t(o / 32) * g + i / 8) * 32 + o % 32] >> (i % 8) & 1 ? 1 : -1) * int32_t(x[size_t(p) * stride + i]);
            y[size_t(p) * b.m + o] = acc;
        }
}

void quantize_row_minmax_u8(const float* x, int n, uint8_t* qx, float& xmin, float& scale) {
#if defined(__x86_64__)
    if (has_avx2) return quantize_row_avx2(x, n, qx, xmin, scale);
#endif
    float lo = x[0], hi = x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    const float rng = std::max(hi - lo, 1e-8f);
    const float s = rng / 255.0f;
    const float inv_s = 255.0f / rng;
    xmin = lo;
    scale = s;
    for (int i = 0; i < n; ++i) {
        int q = static_cast<int>((x[i] - lo) * inv_s + 0.5f);
        qx[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
    }
}

void quantize_minmax_u8(const float* x, int P, int n, size_t stride,
                        uint8_t* qx, float* xmins, float* scales) {
    const size_t pad = stride - size_t(n);
    for (int p = 0; p < P; ++p) {
        uint8_t* qp = qx + size_t(p) * stride;
        quantize_row_minmax_u8(x + size_t(p) * n, n, qp, xmins[p], scales[p]);
        if (pad > 0) std::memset(qp + n, 0, pad);
    }
}

void finish_w1a8(const int32_t* acc, float lo, float step, const float* w_sum, const float* scale, const float* bias, const float* shortcut,
                 const float* slope, int n, float* y) {
    int i = 0;
#if defined(__x86_64__)
    if (has_avx2) i = finish_w1a8_avx2(acc, lo, step, w_sum, scale, bias, shortcut, slope, n, y);
#endif
    for (; i < n; ++i) {
        const float v = (lo * w_sum[i] + step * static_cast<float>(acc[i])) * scale[i] + bias[i] + shortcut[i];
        y[i] = v >= 0.f ? v : v * slope[i];
    }
}

void pixel_ranges(const float* x, int count, int c, float* lo, float* hi) {
#if defined(__x86_64__)
    if (has_avx2 && c >= 8 && c % 8 == 0) return pixel_ranges_avx2(x, count, c, lo, hi);
#endif
    for (int p = 0; p < count; ++p, x += c) {
        const auto [a, b] = std::minmax_element(x, x + c);
        lo[p] = *a, hi[p] = *b;
    }
}

void quantize_patches3x3(const float* x, int H, int W, int c, const float* lo, const float* hi, int iy, int ix, int step, int n,
                         uint8_t* qx, size_t stride, float* xmins, float* scales) {
    const size_t K = static_cast<size_t>(c) * 9;
    const auto span = [](const float* v, int len, float l, float inv, uint8_t* q) {
#if defined(__x86_64__)
        if (has_avx2) return quantize_span_avx2(v, len, l, inv, q);
#endif
        for (int i = 0; i < len; ++i) q[i] = static_cast<uint8_t>(std::clamp(static_cast<int>((v[i] - l) * inv + 0.5f), 0, 255));
    };
    for (int p = 0; p < n; ++p, ix += step, qx += stride) {
        const int x0 = std::max(0, ix), x1 = std::min(W, ix + 3), y0 = std::max(0, iy), y1 = std::min(H, iy + 3);
        const bool inside = x1 - x0 == 3 && y1 - y0 == 3;
        float a = inside ? 1e30f : 0.f, b = inside ? -1e30f : 0.f;
        for (int yy = y0; yy < y1; ++yy)
            for (int xx = x0; xx < x1; ++xx) {
                const size_t at = static_cast<size_t>(yy) * W + xx;
                a = std::min(a, lo[at]), b = std::max(b, hi[at]);
            }
        const float rng = std::max(b - a, 1e-8f), inv = 255.0f / rng;
        xmins[p] = a, scales[p] = rng / 255.0f;
        if (!inside) std::memset(qx, std::clamp(static_cast<int>((0.f - a) * inv + 0.5f), 0, 255), K);
        for (int yy = y0; yy < y1; ++yy)
            span(x + (static_cast<size_t>(yy) * W + x0) * c, (x1 - x0) * c, a, inv, qx + static_cast<size_t>((yy - iy) * 3 + x0 - ix) * c);
        if (stride > K) std::memset(qx + K, 0, stride - K);
    }
}

void bitorch_pack_bits_f32(const float* input, uint64_t* output, int rows, int cols, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return bitorch_pack_bits_avx2(input, output, rows, cols, threads);
#endif
    (void)threads;
    const size_t words = bitorch_words_u64(cols);
    for (int r = 0; r < rows; ++r) {
        const float* in_row = input + size_t(r) * cols;
        uint64_t* out_row = output + size_t(r) * words;
        std::memset(out_row, 0, words * sizeof(uint64_t));
        for (int c = 0; c < cols; ++c) {
            if (in_row[c] >= 0.0f) out_row[c >> 6] |= (uint64_t(1) << (c & 63));
        }
    }
}

void bitorch_bgemm_w1a1(const uint64_t* A_packed, const uint64_t* B_packed, float* C,
                        const float* alpha, const float* bias, int M, int N, int K, int threads) {
    if (M <= 0 || N <= 0) return;
#if defined(__x86_64__)
    if (has_avx2) return bitorch_bgemm_avx2(A_packed, B_packed, C, alpha, bias, M, N, K, threads);
#endif
    (void)threads;
    const size_t K_words = bitorch_words_u64(K);
    const float Kf = static_cast<float>(K);
    for (int m = 0; m < M; ++m) {
        const uint64_t* a_row = A_packed + size_t(m) * K_words;
        for (int n = 0; n < N; ++n) {
            const uint64_t* b_row = B_packed + size_t(n) * K_words;
            int32_t d = 0;
            for (size_t k = 0; k < K_words; ++k) d += std::popcount(a_row[k] ^ b_row[k]);
            const float al = alpha ? alpha[n] : 1.0f;
            const float bi = bias ? bias[n] : 0.0f;
            C[size_t(m) * N + n] = (Kf - 2.0f * static_cast<float>(d)) * al + bi;
        }
    }
}

namespace {
// R rows of x against one panel. Sixteen outputs take two registers a row, so six rows fill the register file.
template <int R>
AVX2 void panel_kernel(const float* w, int n, const float* x, size_t xs, float* out) {
    __m256 a[R], b[R];
    for (int r = 0; r < R; ++r) a[r] = b[r] = _mm256_setzero_ps();
    for (int d = 0; d < n; ++d, w += 16) {
        const __m256 w0 = _mm256_loadu_ps(w), w1 = _mm256_loadu_ps(w + 8);
        for (int r = 0; r < R; ++r) {
            const __m256 v = _mm256_broadcast_ss(x + static_cast<size_t>(r) * xs + d);
            a[r] = _mm256_fmadd_ps(v, w0, a[r]);
            b[r] = _mm256_fmadd_ps(v, w1, b[r]);
        }
    }
    for (int r = 0; r < R; ++r) _mm256_storeu_ps(out + r * 16, a[r]), _mm256_storeu_ps(out + r * 16 + 8, b[r]);
}
}  // namespace

void FloatPanels::init(const int8_t* weights, const float* scale, int outputs, int inputs) {
    m = outputs, n = inputs;
    const int panels = (m + 15) / 16;
    w.assign(static_cast<size_t>(panels) * 16 * static_cast<size_t>(n), 0.f);
    for (int o = 0; o < m; ++o)
        for (int d = 0; d < n; ++d)
            w[static_cast<size_t>(o / 16) * 16 * static_cast<size_t>(n) + static_cast<size_t>(d) * 16 + static_cast<size_t>(o % 16)] = scale[o] * static_cast<float>(weights[static_cast<size_t>(o) * static_cast<size_t>(n) + static_cast<size_t>(d)]);
}

void FloatPanels::run(const float* x, int P, const float* bias, float* y) const {
    const auto N = static_cast<size_t>(n);
    float out[6 * 16];
    for (int p0 = 0; p0 * 16 < m; ++p0) {
        const float* pw = w.data() + static_cast<size_t>(p0) * 16 * N;
        const int o0 = p0 * 16, no = std::min(16, m - o0);
        for (int p = 0; p < P; p += 6) {
            const int r = std::min(6, P - p);
            const float* xp = x + static_cast<size_t>(p) * N;
            if (has_avx2) {
                switch (r) {
                    case 6: panel_kernel<6>(pw, n, xp, N, out); break;
                    case 5: panel_kernel<5>(pw, n, xp, N, out); break;
                    case 4: panel_kernel<4>(pw, n, xp, N, out); break;
                    case 3: panel_kernel<3>(pw, n, xp, N, out); break;
                    case 2: panel_kernel<2>(pw, n, xp, N, out); break;
                    default: panel_kernel<1>(pw, n, xp, N, out);
                }
            } else {
                std::fill(out, out + 96, 0.f);
                for (int q = 0; q < r; ++q)
                    for (int d = 0; d < n; ++d)
                        for (int k = 0; k < 16; ++k) out[q * 16 + k] += xp[static_cast<size_t>(q) * N + static_cast<size_t>(d)] * pw[d * 16 + k];
            }
            for (int q = 0; q < r; ++q)
                for (int k = 0; k < no; ++k) y[static_cast<size_t>(p + q) * static_cast<size_t>(m) + static_cast<size_t>(o0 + k)] = out[q * 16 + k] + bias[o0 + k];
        }
    }
}

void matmul_i8_f32(const int8_t* w, const float* scale, const float* bias,
                   const float* x, int P, int m, int n, float* y, int threads) {
#if defined(__x86_64__)
    if (has_avx2) return matmul_i8_f32_avx2(w, scale, bias, x, P, m, n, y, threads);
#endif
    (void)threads;
    for (int p = 0; p < P; ++p) {
        const float* xp = x + size_t(p) * n;
        float* yp = y + size_t(p) * m;
        for (int o = 0; o < m; ++o) {
            const int8_t* wo = w + size_t(o) * n;
            float s = 0.f;
            for (int d = 0; d < n; ++d) s += static_cast<float>(wo[d]) * xp[d];
            yp[o] = s * scale[o] + bias[o];
        }
    }
}

}  // namespace binnocr

// For the CUDA test: compare against the CPU kernel through ctypes.
extern "C" void binnocr_w1a1(const int8_t* w, int m, int n, const uint8_t* x, int positions, int32_t* y) {
    binnocr::w1a1(binnocr::pack_bits(w, m, n), x, binnocr::bit_stride(n), positions, y);
}
