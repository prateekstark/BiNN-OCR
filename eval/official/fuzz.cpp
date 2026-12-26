// Fuzzy string primitives matching the definitions used by olmOCR-bench:
//   ratio / partial_ratio : rapidfuzz.fuzz (normalized indel similarity, 0..100)
//   near_matches          : fuzzysearch.find_near_matches (Levenshtein, max_l_dist)
// Build: g++ -O3 -march=native -shared -fPIC fuzz.cpp -o libfuzz.so
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
using u32 = uint32_t;
using u64 = uint64_t;

namespace {
struct Pattern {
    int m, words;
    std::unordered_map<u32, std::vector<u64>> bits;
    Pattern(const u32* a, int n) : m(n), words((n + 63) / 64) {
        for (int i = 0; i < n; ++i) {
            auto& v = bits[a[i]];
            if (v.empty()) v.assign(words, 0);
            v[i / 64] |= u64(1) << (i % 64);
        }
    }
};
// Bit-parallel LCS length (Hyyro 2004).
int lcs(const std::vector<const u64*>& masks, int from, int to, const Pattern& p, std::vector<u64>& S) {
    std::fill(S.begin(), S.end(), ~u64(0));
    for (int j = from; j < to; ++j) {
        const u64* M = masks[j];
        if (!M) continue;
        unsigned char carry = 0;
        for (int w = 0; w < p.words; ++w) {
            const u64 u = S[w] & M[w];
            const u64 s1 = S[w] + u, s2 = s1 + carry;
            carry = (s1 < u) || (s2 < s1);
            S[w] = s2 | (S[w] - u);
        }
    }
    int r = 0;
    for (int w = 0; w < p.words; ++w) {
        u64 v = ~S[w];
        if (w == p.words - 1 && p.m % 64) v &= (u64(1) << (p.m % 64)) - 1;
        r += __builtin_popcountll(v);
    }
    return r;
}
std::vector<const u64*> lookup(const Pattern& p, const u32* b, int n) {
    std::vector<const u64*> r(n, nullptr);
    for (int j = 0; j < n; ++j) {
        auto it = p.bits.find(b[j]);
        if (it != p.bits.end()) r[j] = it->second.data();
    }
    return r;
}
double partial(const u32* a, int m, const u32* b, int n) {
    Pattern p(a, m);
    auto masks = lookup(p, b, n);
    std::vector<u64> S(p.words);
    double best = 0;
    for (int st = -(m - 1); st < n; ++st) {  // full windows plus truncated ones at both ends
        const int f = std::max(0, st), t = std::min(n, st + m);
        if (200.0 * std::min(m, t - f) / (m + t - f) <= best) continue;
        best = std::max(best, 200.0 * lcs(masks, f, t, p, S) / (m + t - f));
        if (best >= 100.0) break;
    }
    return best;
}
}  // namespace

extern "C" {
double fz_ratio(const u32* a, int m, const u32* b, int n) {
    if (!m && !n) return 100.0;
    if (!m || !n) return 0.0;
    Pattern p(a, m);
    std::vector<u64> S(p.words);
    return 200.0 * lcs(lookup(p, b, n), 0, n, p, S) / (m + n);
}
double fz_partial_ratio(const u32* a, int m, const u32* b, int n) {
    if (!m && !n) return 100.0;
    if (!m || !n) return 0.0;
    if (m > n) return partial(b, n, a, m);
    const double r = partial(a, m, b, n);
    return m == n ? std::max(r, partial(b, n, a, m)) : r;
}
// Writes up to cap match starts (best match of each overlapping group); returns the count.
int fz_near_matches(const u32* a, int m, const u32* b, int n, int k, int* starts, int cap) {
    std::vector<int> D(m + 1), S(m + 1), D2(m + 1), S2(m + 1);
    for (int i = 0; i <= m; ++i) { D[i] = i; S[i] = 0; }
    int cnt = 0, gEnd = -1, gStart = 0, gDist = 0;
    bool open = false;
    auto flush = [&] { if (open && cnt < cap) starts[cnt++] = gStart; open = false; };
    for (int j = 1; j <= n; ++j) {
        D2[0] = 0; S2[0] = j;
        for (int i = 1; i <= m; ++i) {
            int d = D[i - 1] + (a[i - 1] != b[j - 1]), s = S[i - 1];
            if (D[i] + 1 < d) { d = D[i] + 1; s = S[i]; }
            if (D2[i - 1] + 1 < d) { d = D2[i - 1] + 1; s = S2[i - 1]; }
            D2[i] = d; S2[i] = s;
        }
        D.swap(D2); S.swap(S2);
        if (D[m] <= k) {
            if (open && S[m] < gEnd) {
                if (D[m] < gDist) { gDist = D[m]; gStart = S[m]; }
            } else {
                flush();
                open = true; gDist = D[m]; gStart = S[m];
            }
            gEnd = j;
        }
    }
    flush();
    return cnt;
}
}
