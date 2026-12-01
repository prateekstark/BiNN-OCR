#include "core/kernels.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cstring>

#if defined(__x86_64__)
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2,popcnt")))
#endif

namespace binnocr {
namespace {
int up(int a, int b) { return (a + b - 1) / b; }
#if defined(__x86_64__)
const bool has_avx2 = __builtin_cpu_supports("avx2");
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

template <bool Bin, int P>
AVX2 void byte_tile(const int8_t* w, int g, const uint8_t* x, size_t stride, int32_t* out) {
    const __m256i one = _mm256_set1_epi16(1);
    __m256i s0[P], s1[P];
    for (int p = 0; p < P; p++) s0[p] = s1[p] = _mm256_setzero_si256();
    for (int i = 0; i < g;) {
        const int end = Bin ? std::min(g, i + 64) : g;  // 64 * 510 <= 32767
        __m256i a0[P], a1[P];
        for (int p = 0; p < P; p++) a0[p] = a1[p] = _mm256_setzero_si256();
        for (; i < end; i++) {
            const __m256i w0 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64));
            const __m256i w1 = _mm256_loadu_si256((const __m256i*)(w + size_t(i) * 64 + 32));
            for (int p = 0; p < P; p++) {
                int32_t q;
                std::memcpy(&q, x + p * stride + size_t(i) * 4, 4);
                const __m256i v = _mm256_set1_epi32(q);
                const __m256i m0 = _mm256_maddubs_epi16(v, w0), m1 = _mm256_maddubs_epi16(v, w1);
                if constexpr (Bin) {
                    a0[p] = _mm256_add_epi16(a0[p], m0), a1[p] = _mm256_add_epi16(a1[p], m1);
                } else {
                    s0[p] = _mm256_add_epi32(s0[p], _mm256_madd_epi16(m0, one));
                    s1[p] = _mm256_add_epi32(s1[p], _mm256_madd_epi16(m1, one));
                }
            }
        }
        if constexpr (Bin)
            for (int p = 0; p < P; p++) {
                s0[p] = _mm256_add_epi32(s0[p], _mm256_madd_epi16(a0[p], one));
                s1[p] = _mm256_add_epi32(s1[p], _mm256_madd_epi16(a1[p], one));
            }
    }
    for (int p = 0; p < P; p++) {
        _mm256_storeu_si256((__m256i*)(out + p * 16), s0[p]);
        _mm256_storeu_si256((__m256i*)(out + p * 16 + 8), s1[p]);
    }
}

AVX2 void w1a1_avx2(const BitPanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
    const int g = up(b.n, 8);
    const __m256i n = _mm256_set1_epi32(b.n);
    for (int o = 0; o < b.m; o += 32) {
        const uint8_t* w = b.w.data() + size_t(o / 32) * g * 32;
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
AVX2 void bytes_avx2(const BytePanels& b, const uint8_t* x, size_t stride, int positions, int32_t* y) {
    const int g = up(b.n, 4);
    for (int o = 0; o < b.m; o += 16) {
        const int8_t* w = b.w.data() + size_t(o / 16) * g * 64;
        const int k = std::min(16, b.m - o);
        for (int p = 0; p < positions;) {
            int32_t t[4 * 16];
            const int c = positions - p >= 4 ? 4 : 1;
            if (c == 4) byte_tile<Bin, 4>(w, g, x + p * stride, stride, t);
            else byte_tile<Bin, 1>(w, g, x + p * stride, stride, t);
            for (int q = 0; q < c; q++) std::memcpy(y + size_t(p + q) * b.m + o, t + q * 16, k * 4);
            p += c;
        }
    }
}
}  // namespace
#endif

void w1a1(const BitPanels& b, const uint8_t* x, size_t s, int p, int32_t* y) {
#if defined(__x86_64__)
    if (has_avx2) return w1a1_avx2(b, x, s, p, y);
#endif
    w1a1_scalar(b, x, s, p, y);
}
void w1a8(const BytePanels& b, const uint8_t* x, size_t s, int p, int32_t* y) {
#if defined(__x86_64__)
    if (has_avx2) return bytes_avx2<true>(b, x, s, p, y);
#endif
    bytes_scalar(b, x, s, p, y);
}
void int8(const BytePanels& b, const uint8_t* x, size_t s, int p, int32_t* y) {
#if defined(__x86_64__)
    if (has_avx2) return bytes_avx2<false>(b, x, s, p, y);
#endif
    bytes_scalar(b, x, s, p, y);
}

}  // namespace binnocr

// For the CUDA test: compare against the CPU kernel through ctypes.
extern "C" void binnocr_w1a1(const int8_t* w, int m, int n, const uint8_t* x, int positions, int32_t* y) {
    binnocr::w1a1(binnocr::pack_bits(w, m, n), x, binnocr::bit_stride(n), positions, y);
}
