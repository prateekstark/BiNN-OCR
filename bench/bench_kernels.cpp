// Gate G0: random-weight recognizer latency, one thread, one 32 x W line.
// Binary nets use twice the width of the INT8 net, so about 4x its weights and MACs.
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>

#include "core/kernels.h"
using namespace binnocr;
enum Kind { W1A1, W1A8, INT8 };
static const char* names[] = {"W1A1", "W1A8", "INT8"};
static std::mt19937 rng(1);
static void post(const int32_t*, const float*, const float*, const float*, const float*, float*, int);

// One layer: gather patches, matrix kernel, scale + bias + shortcut + PReLU in float, then requantize.
struct Layer {
    Kind k;
    int ci, co, kh, kw, sh, sw, ph, pw, dil, H, W, OH, OW, n;
    BitPanels bp;
    BytePanels wp;
    std::vector<float> a, b, pr;
    std::vector<uint8_t> patch;
    std::vector<int32_t> acc;
    size_t cs, ps;  // bytes per input pixel, bytes per patch
    Layer(Kind k, int ci, int co, int kh, int kw, int sh, int sw, int ph, int pw, int dil, int H, int W)
        : k(k), ci(ci), co(co), kh(kh), kw(kw), sh(sh), sw(sw), ph(ph), pw(pw), dil(dil), H(H), W(W) {
        OH = (H + 2 * ph - kh) / sh + 1, OW = (W + 2 * pw - dil * (kw - 1) - 1) / sw + 1, n = ci * kh * kw;
        std::vector<int8_t> w(size_t(co) * n);
        for (auto& v : w) v = k == INT8 ? int8_t(int(rng() % 255) - 127) : (rng() & 1 ? 1 : -1);
        if (k == W1A1) bp = pack_bits(w.data(), co, n);
        else wp = pack_bytes(w.data(), co, n);
        cs = k == W1A1 ? ci / 8 : ci, ps = k == W1A1 ? bit_stride(n) : byte_stride(n);
        if (k == W1A1 && ci % 8) std::abort();
        patch.assign(ps * OW, 0), acc.resize(size_t(OW) * co);
        float s = 1.f / std::sqrt(float(n)) / (k == W1A1 ? 1 : k == W1A8 ? 64 : 4000);
        a.assign(co, s), b.assign(co, 0.01f), pr.assign(co, 0.25f);
    }
    size_t params() const { return size_t(co) * n; }
    double macs() const { return double(params()) * OH * OW; }
    // in: H*W*cs quantized; sc: shortcut of OH*OW*co floats, or null; out: floats OH*OW*co
    double kern = 0;
    void run(const uint8_t* in, const float* sc, float* out) {
        for (int y = 0; y < OH; y++) {
            for (int x = 0; x < OW; x++) {
                uint8_t* q = patch.data() + size_t(x) * ps;
                for (int i = 0; i < kh; i++)
                    for (int j = 0; j < kw; j++, q += cs) {
                        int yy = y * sh + i - ph, xx = x * sw + j * dil - pw;
                        if (yy < 0 || yy >= H || xx < 0 || xx >= W) std::memset(q, k == W1A1 ? 0 : k == W1A8 ? 128 : 64, cs);
                        else std::memcpy(q, in + (size_t(yy) * W + xx) * cs, cs);
                    }
            }
            auto t = std::chrono::steady_clock::now();
            if (k == W1A1) w1a1(bp, patch.data(), ps, OW, acc.data());
            else if (k == W1A8) w1a8(wp, patch.data(), ps, OW, acc.data());
            else int8(wp, patch.data(), ps, OW, acc.data());
            kern += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            for (int x = 0; x < OW; x++) {
                const int32_t* __restrict r = acc.data() + size_t(x) * co;
                float* __restrict o = out + (size_t(y) * OW + x) * co;
                const float* s = sc ? sc + (size_t(y) * OW + x) * co : nullptr;
                post(r, a.data(), b.data(), pr.data(), s, o, co);
            }
        }
    }
};

static void quant(Kind k, const float* f, size_t n, uint8_t* q) {  // n is a multiple of 8
    if (k == W1A1) {
        for (size_t i = 0; i < n; i += 8)
            q[i / 8] = uint8_t(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(f + i), _mm256_setzero_ps(), _CMP_GE_OQ)));
    } else {
        const __m256 m = _mm256_set1_ps(16.f), z = _mm256_set1_ps(k == INT8 ? 64.f : 128.f);
        const __m256i hi = _mm256_set1_epi32(k == INT8 ? 127 : 255);
        for (size_t i = 0; i < n; i += 8) {
            __m256i v = _mm256_cvttps_epi32(_mm256_fmadd_ps(_mm256_loadu_ps(f + i), m, z));
            v = _mm256_min_epi32(_mm256_max_epi32(v, _mm256_setzero_si256()), hi);
            __m128i w = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            _mm_storel_epi64((__m128i*)(q + i), _mm_packus_epi16(w, w));
        }
    }
}

// scale, bias, shortcut, PReLU; n is a multiple of 8
static void post(const int32_t* r, const float* a, const float* b, const float* pr, const float* s, float* o, int n) {
    const __m256 zero = _mm256_setzero_ps();
    for (int c = 0; c < n; c += 8) {
        __m256 v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(r + c))), _mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c));
        if (s) v = _mm256_add_ps(v, _mm256_loadu_ps(s + c));
        _mm256_storeu_ps(o + c, _mm256_blendv_ps(v, _mm256_mul_ps(v, _mm256_loadu_ps(pr + c)), _mm256_cmp_ps(v, zero, _CMP_LT_OQ)));
    }
}

struct Net {
    Kind k;
    std::vector<Layer> l;
    std::vector<uint8_t> q, img;
    std::vector<float> x, y, s;
    Net(Kind k, int C2, int C3, int D, int L, int W) : k(k) {
        l.emplace_back(INT8, 1, 32, 3, 3, 2, 2, 1, 1, 1, 32, W);
        auto add = [&](int ci, int co, int sh, int sw) {
            auto& p = l.back();
            int H = p.OH, W2 = p.OW;
            l.emplace_back(k, ci, co, 3, 3, sh, sw, 1, 1, 1, H, W2);
        };
        add(32, C2, 2, 2), add(C2, C2, 1, 1), add(C2, C2, 1, 1);
        add(C2, C3, 2, 1), add(C3, C3, 1, 1), add(C3, C3, 1, 1);
        { int H = l.back().OH, W2 = l.back().OW; l.emplace_back(k, C3, D, 4, 1, 1, 1, 0, 0, 1, H, W2); }
        for (int i = 0; i < L; i++) {
            int d = 1 << (i % 3), W2 = l.back().OW;
            l.emplace_back(k, D, D, 1, 5, 1, 1, 0, 2 * d, d, 1, W2);
        }
        size_t mx = 0;
        for (auto& v : l) mx = std::max(mx, size_t(v.OH) * v.OW * v.co + 64);
        x.assign(mx, 0), y.assign(mx, 0), q.assign(mx, 0), img.resize(32 * W);
        for (auto& v : img) v = rng() & 127;
    }
    float run() {
        l[0].run(img.data(), nullptr, x.data());
        for (size_t i = 1; i < l.size(); i++) {
            auto& c = l[i];
            size_t in = size_t(c.H) * c.W * c.ci;
            quant(k, x.data(), in, q.data());
            bool same = c.ci == c.co && c.OH == c.H && c.OW == c.W;
            c.run(q.data(), same ? x.data() : nullptr, y.data());
            std::swap(x, y);
        }
        return x[0];
    }
    size_t params() { size_t s = 0; for (auto& v : l) s += v.params(); return s; }
    double macs() { double s = 0; for (auto& v : l) s += v.macs(); return s; }
};

int main(int argc, char** argv) {
    const int W = argc > 1 ? std::atoi(argv[1]) : 512, reps = argc > 2 ? std::atoi(argv[2]) : 30;
    std::vector<Net> nets;
    nets.emplace_back(INT8, 48, 96, 320, 4, W);
    nets.emplace_back(W1A8, 96, 192, 640, 4, W);
    nets.emplace_back(W1A1, 96, 192, 640, 4, W);
    nets.emplace_back(INT8, 96, 192, 640, 4, W);
    std::vector<std::vector<double>> t(nets.size());
    std::vector<double> kn(nets.size(), 1e9);
    volatile float sink = 0;
    for (int r = 0; r < reps + 2; r++)  // interleaved, so drift hits every net alike
        for (size_t i = 0; i < nets.size(); i++) {
            for (auto& c : nets[i].l) c.kern = 0;
            auto a = std::chrono::steady_clock::now();
            sink = sink + nets[i].run();
            double d = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            if (r < 2) continue;
            t[i].push_back(d);
            double ks = 0;
            for (auto& c : nets[i].l) ks += c.kern;
            kn[i] = std::min(kn[i], ks);
        }
    printf("line 32x%d, 1 thread, %d interleaved repeats\n%-5s %9s %9s %9s %9s %10s %10s\n", W, reps, "net", "weights M", "GMAC", "min ms", "median ms", "kernel ms", "GMAC/s");
    for (size_t i = 0; i < nets.size(); i++) {
        std::sort(t[i].begin(), t[i].end());
        printf("%-5s %9.2f %9.3f %9.2f %9.2f %10.2f %10.1f\n", names[nets[i].k], nets[i].params() / 1e6, nets[i].macs() / 1e9,
               t[i][0] * 1e3, t[i][t[i].size() / 2] * 1e3, kn[i] * 1e3, nets[i].macs() / kn[i] / 1e9);
    }
    double g = t[0][t[0].size() / 2];
    for (int i : {1, 2}) printf("G0 %s 10M / INT8 2.5M, median: %.2fx (%s)\n", names[nets[i].k], t[i][t[i].size() / 2] / g, t[i][t[i].size() / 2] <= g ? "pass" : "fail");
}
