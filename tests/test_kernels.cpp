// SIMD must equal scalar, and scalar must equal the plain definition, exactly.
#include <cstdio>
#include <random>

#include "core/kernels.h"
using namespace binnocr;

int main() {
    std::mt19937 rng(7);
    int bad = 0, cases = 0;
    auto run = [&](int n, int m, int P, int mode) {  // mode 0 random, 1 extreme values
        cases++;
        std::vector<int8_t> wb(size_t(m) * n), wi(size_t(m) * n);
        for (size_t i = 0; i < wb.size(); i++) {
            wb[i] = mode || (rng() & 1) ? 1 : -1;
            wi[i] = mode ? (mode == 1 ? 127 : -127) : int8_t(int(rng() % 255) - 127);
            if (mode == 2) wb[i] = -1;
        }
        const size_t sb = bit_stride(n), s8 = byte_stride(n);
        std::vector<uint8_t> xb(sb * P, 0), x8(s8 * P, 0), x7(s8 * P, 0);
        std::vector<int> sg(size_t(P) * n);
        for (int p = 0; p < P; p++)
            for (int i = 0; i < n; i++) {
                bool on = mode ? true : rng() & 1;
                sg[size_t(p) * n + i] = on ? 1 : -1;
                if (on) xb[p * sb + i / 8] |= uint8_t(1u << (i % 8));
                x8[p * s8 + i] = mode ? 255 : uint8_t(rng());
                x7[p * s8 + i] = mode ? 127 : uint8_t(rng() & 127);
            }
        auto B = pack_bits(wb.data(), m, n);
        auto W = pack_bytes(wb.data(), m, n), I = pack_bytes(wi.data(), m, n);
        auto WP = pack_w1(wb.data(), m, n);
        std::vector<int32_t> l(size_t(P) * m);
        std::vector<int32_t> a(size_t(P) * m), b(a), c(a), d(a), e(a), f(a), g(a);
        w1a1(B, xb.data(), sb, P, a.data(), 4), w1a1_scalar(B, xb.data(), sb, P, b.data());
        w1a8(W, x8.data(), s8, P, c.data(), 4), bytes_scalar(W, x8.data(), s8, P, d.data());
        w1a8_packed(WP, x8.data(), s8, P, g.data(), 4);
        w1a8_lut(B, x8.data(), s8, P, l.data());
        int8(I, x7.data(), s8, P, e.data(), 4), bytes_scalar(I, x7.data(), s8, P, f.data());
        for (int p = 0; p < P; p++)
            for (int o = 0; o < m; o++) {
                int32_t r1 = 0, r8 = 0, ri = 0;
                for (int i = 0; i < n; i++) {
                    r1 += wb[size_t(o) * n + i] * sg[size_t(p) * n + i];
                    r8 += wb[size_t(o) * n + i] * x8[p * s8 + i];
                    ri += wi[size_t(o) * n + i] * x7[p * s8 + i];
                }
                size_t k = size_t(p) * m + o;
                if (a[k] != r1 || b[k] != r1 || c[k] != r8 || d[k] != r8 || g[k] != r8 || l[k] != r8 || e[k] != ri || f[k] != ri) bad++;
            }
    };
    for (int n : {1, 3, 4, 7, 8, 9, 31, 32, 33, 100, 247, 248, 249, 256, 257, 288, 864, 1000, 3200})
        for (int m : {1, 15, 16, 17, 31, 32, 33, 100})
            for (int P : {1, 3, 4, 5, 9}) run(n, m, P, 0);
    for (int n : {256, 257, 3200, 9000})
        for (int mode : {1, 2}) run(n, 33, 5, mode);

    // BiTorch standalone Harley-Seal + 4x4 AVX2 W1A1 BGEMM exactness check (1T & 4T)
    for (int K : {1, 63, 64, 65, 256, 384, 2048, 2111}) {
        for (int M : {1, 3, 4, 9, 65}) {
            for (int N : {1, 4, 17, 65}) {
                cases++;
                std::vector<float> Af(size_t(M) * K), Bf(size_t(N) * K), alpha(N), bias(N), C1(size_t(M) * N), C4(size_t(M) * N);
                for (auto& v : Af) v = (rng() & 1) ? 1.f : -1.f;
                for (auto& v : Bf) v = (rng() & 1) ? 1.f : -1.f;
                for (int j = 0; j < N; ++j) { alpha[j] = 0.25f * float((j % 5) + 1); bias[j] = -0.5f + 0.1f * float(j % 7); }
                const size_t Kw = bitorch_words_u64(K);
                std::vector<uint64_t> Ap(size_t(M) * Kw), Bp(size_t(N) * Kw);
                bitorch_pack_bits_f32(Af.data(), Ap.data(), M, K, 4);
                bitorch_pack_bits_f32(Bf.data(), Bp.data(), N, K, 4);
                bitorch_bgemm_w1a1(Ap.data(), Bp.data(), C1.data(), alpha.data(), bias.data(), M, N, K, 1);
                bitorch_bgemm_w1a1(Ap.data(), Bp.data(), C4.data(), alpha.data(), bias.data(), M, N, K, 4);
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        int32_t dot = 0;
                        for (int k = 0; k < K; ++k) dot += int(Af[size_t(m) * K + k]) * int(Bf[size_t(n) * K + k]);
                        float ref = float(dot) * alpha[n] + bias[n];
                        float v1 = C1[size_t(m) * N + n], v4 = C4[size_t(m) * N + n];
                        if (std::abs(v1 - ref) > 1e-3f || std::abs(v4 - ref) > 1e-3f) bad++;
                    }
                }
            }
        }
    }
    // Dense layer with packed weights against the plain one.
    for (int m : {1, 15, 16, 17, 512, 932})
        for (int n : {1, 7, 384})
            for (int P : {1, 2, 5, 6, 7, 13}) {
                cases++;
                std::vector<int8_t> w(size_t(m) * n);
                std::vector<float> scale(m), bias(m), x(size_t(P) * n), y(size_t(P) * m), z(size_t(P) * m);
                for (auto& v : w) v = int8_t(int(rng() % 255) - 127);
                for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 500.f;
                for (int o = 0; o < m; ++o) scale[o] = 0.001f * float(1 + rng() % 9), bias[o] = float(int(rng() % 21) - 10) / 10.f;
                matmul_i8_f32(w.data(), scale.data(), bias.data(), x.data(), P, m, n, y.data());
                FloatPanels f;
                f.init(w.data(), scale.data(), m, n);
                f.run(x.data(), P, bias.data(), z.data());
                for (size_t k = 0; k < y.size(); ++k) if (std::abs(y[k] - z[k]) > 1e-3f * (1.f + std::abs(y[k]))) bad++;
            }
    printf("%d cases, %d wrong outputs\n", cases, bad);
    return bad != 0;
}
