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
        std::vector<int32_t> a(size_t(P) * m), b(a), c(a), d(a), e(a), f(a);
        w1a1(B, xb.data(), sb, P, a.data()), w1a1_scalar(B, xb.data(), sb, P, b.data());
        w1a8(W, x8.data(), s8, P, c.data()), bytes_scalar(W, x8.data(), s8, P, d.data());
        int8(I, x7.data(), s8, P, e.data()), bytes_scalar(I, x7.data(), s8, P, f.data());
        for (int p = 0; p < P; p++)
            for (int o = 0; o < m; o++) {
                int32_t r1 = 0, r8 = 0, ri = 0;
                for (int i = 0; i < n; i++) {
                    r1 += wb[size_t(o) * n + i] * sg[size_t(p) * n + i];
                    r8 += wb[size_t(o) * n + i] * x8[p * s8 + i];
                    ri += wi[size_t(o) * n + i] * x7[p * s8 + i];
                }
                size_t k = size_t(p) * m + o;
                if (a[k] != r1 || b[k] != r1 || c[k] != r8 || d[k] != r8 || e[k] != ri || f[k] != ri) bad++;
            }
    };
    for (int n : {1, 3, 4, 7, 8, 9, 31, 32, 33, 100, 247, 248, 249, 256, 257, 288, 864, 1000, 3200})
        for (int m : {1, 15, 16, 17, 31, 32, 33, 100})
            for (int P : {1, 3, 4, 5, 9}) run(n, m, P, 0);
    for (int n : {256, 257, 3200, 9000})
        for (int mode : {1, 2}) run(n, 33, 5, mode);
    printf("%d cases, %d wrong outputs\n", cases, bad);
    return bad != 0;
}
