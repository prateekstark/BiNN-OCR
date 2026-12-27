#include "structure/table_net.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <numbers>
#include <set>

#include "core/parallel.h"
#include "text/unicode.h"

namespace binnocr {
namespace {

constexpr int kBins = 192, kMaxWords = 512, kMaxLines = 96, kFeat = 24, kWorkers = 8;

bool digit(char32_t c) { return (c >= '0' && c <= '9') || (c >= 0x966 && c < 0xD70 && (c & 0x7F) >= 0x66 && (c & 0x7F) <= 0x6F); }
bool upper(char32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 0xC0 && c <= 0xDE && c != 0xD7) || (c >= 0x391 && c <= 0x3A9) || (c >= 0x400 && c <= 0x42F); }
bool lower(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 0xDF && c <= 0xFF && c != 0xF7) || (c >= 0x3B1 && c <= 0x3C9) || (c >= 0x430 && c <= 0x45F); }
bool alpha(char32_t c) { return upper(c) || lower(c) || (c >= 0x100 && !digit(c) && !(c >= 0x2000 && c < 0x2C00) && !(c >= 0x3000 && c < 0x3040) && !(c >= 0x900 && c < 0xD80 && ((c & 0x7F) <= 3 || ((c & 0x7F) >= 0x3C && (c & 0x7F) <= 0x4F && (c & 0x7F) != 0x3D)))); }
char32_t low(char32_t c) { return !upper(c) ? c : c < 0x100 ? c + 32 : c < 0x400 ? c + 32 : c < 0x410 ? c + 80 : c + 32; }
bool dot(char32_t c) { return c == '.' || c == 0x2026 || c == 0xB7 || c == 0x2022 || c == '_' || c == ' '; }

// Letters without the marks of the text styles.
std::u32string plain(const std::string& s) {
    std::string t;
    for (size_t i = 0; i < s.size(); ++i) { if (s[i] == '\x01' || s[i] == '\x02') ++i; else t += s[i]; }
    return decode_utf8(t);
}

int hash_word(const std::u32string& t) {
    uint32_t v = 5381;
    for (size_t i = 0; i < t.size() && i < 12; ++i) v = v * 33 + (digit(t[i]) ? U'0' : low(t[i]));
    return static_cast<int>(v % 2048);
}

void text_features(const std::u32string& t, float* f) {
    const float n = std::max<float>(1, static_cast<float>(t.size()));
    float d = 0, a = 0;
    bool pct = false;
    for (char32_t c : t) d += digit(c), a += alpha(c), pct = pct || c == '%';
    const char32_t first = t.empty() ? 0 : t[0], last = t.empty() ? 0 : t.back();
    const bool year = t.size() == 4 && ((t[0] == '1' && t[1] == '9') || (t[0] == '2' && t[1] == '0')) && digit(t[2]) && digit(t[3]);
    const bool dash = t == U"\x2014" || t == U"-" || t == U"\x2013" || t == U"--", money = t == U"$" || t == U"\x20AC" || t == U"\xA3" || t == U"\xA5";
    const float v[12] = {d / n, a / n, float(upper(first)), float(lower(first)), float(money), float(pct), float(first == '('), float(last == ':'), float(last == ','), float(dash), float(year), std::min(n, 20.f) / 20};
    std::copy(v, v + 12, f);
}

float dotp(const float* a, const float* b, int n) { float s = 0; for (int i = 0; i < n; ++i) s += a[i] * b[i]; return s; }

void norm(float* x, int n, int d, const std::vector<float>& w, const std::vector<float>& b) {
    for (int i = 0; i < n; ++i, x += d) {
        float m = 0, v = 0;
        for (int k = 0; k < d; ++k) m += x[k];
        m /= static_cast<float>(d);
        for (int k = 0; k < d; ++k) v += (x[k] - m) * (x[k] - m);
        const float s = 1.f / std::sqrt(v / static_cast<float>(d) + 1e-5f);
        for (int k = 0; k < d; ++k) x[k] = (x[k] - m) * s * w[static_cast<size_t>(k)] + b[static_cast<size_t>(k)];
    }
}

// e^x for x <= 0 in a form that the compiler turns into vector code; relative error below 1e-6.
inline float exp_below(float x) {
    x = std::max(x, -80.f);
    const auto n = static_cast<int32_t>(x * 1.44269504f - 0.5f);
    const float r = x - static_cast<float>(n) * 0.693147181f;
    const float p = 1.f + r * (1.f + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f)))));
    return p * std::bit_cast<float>((n + 127) << 23);
}

void softmax(float* x, int n) {
    float m = x[0], s = 0;
    for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
    for (int i = 0; i < n; ++i) x[i] = exp_below(x[i] - m);
    for (int i = 0; i < n; ++i) s += x[i];
    for (int i = 0; i < n; ++i) x[i] /= s;
}

// Matrix product c = a * b. b lies in panels of 16 columns (panel, row, column), and c has room for whole panels.
typedef float V8 __attribute__((vector_size(32), aligned(4)));
constexpr int kPanel = 16;

template <int R>
void tile(const float* a, size_t lda, const float* b, int inner, float* c, size_t ldc) {
    V8 s[R][2] = {};
    for (int i = 0; i < inner; ++i, b += kPanel) {
        const V8 x = *reinterpret_cast<const V8*>(b), y = *reinterpret_cast<const V8*>(b + 8);
        for (int r = 0; r < R; ++r) {
            const float v = a[static_cast<size_t>(r) * lda + static_cast<size_t>(i)];
            s[r][0] += x * v, s[r][1] += y * v;
        }
    }
    for (int r = 0; r < R; ++r) std::memcpy(c + static_cast<size_t>(r) * ldc, s[r], sizeof s[r]);
}

void product(const float* a, size_t lda, int rows, const float* b, int inner, int cols, float* c, size_t ldc) {
    for (int k = 0; k < cols; k += kPanel, b += static_cast<size_t>(inner) * kPanel) {
        int r = 0;
        for (; r + 4 <= rows; r += 4) tile<4>(a + static_cast<size_t>(r) * lda, lda, b, inner, c + static_cast<size_t>(r) * ldc + k, ldc);
        for (; r < rows; ++r) tile<1>(a + static_cast<size_t>(r) * lda, lda, b, inner, c + static_cast<size_t>(r) * ldc + k, ldc);
    }
}

// Share of tables whose grid is fully right at this certainty of the model, measured on 3,000 validation tables, half of them with
// scan damage (PubTables-1M and FinTabNet.c). On the half that was not used for the fit the mean gap was 0.026.
float right_share(float sure) {
    static constexpr float at[] = {0.f, 0.92f, 0.95f, 0.97f, 0.985f, 0.993f, 0.998f, 0.9995f, 1.f}, share[] = {0.f, 0.15f, 0.33f, 0.45f, 0.50f, 0.65f, 0.85f, 0.91f, 0.98f};
    size_t k = 1;
    while (k + 1 < std::size(at) && sure > at[k]) ++k;
    return share[k - 1] + (share[k] - share[k - 1]) * std::clamp((sure - at[k - 1]) / (at[k] - at[k - 1]), 0.f, 1.f);
}

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

}  // namespace

void TableNet::Bits::run(const float* x, int rows, float* y) const {
    const size_t stride = byte_stride(w.n);
    std::vector<uint8_t> q(static_cast<size_t>(rows) * stride);
    std::vector<float> lo(static_cast<size_t>(rows)), step(static_cast<size_t>(rows));
    std::vector<int32_t> acc(static_cast<size_t>(rows) * static_cast<size_t>(w.m));
    quantize_minmax_u8(x, rows, w.n, stride, q.data(), lo.data(), step.data());
    w1a8(w, q.data(), stride, rows, acc.data(), 1);
    for (int r = 0; r < rows; ++r) {
        const int32_t* a = acc.data() + r * w.m;
        float* o = y + r * w.m;
        const float l = lo[static_cast<size_t>(r)], s = step[static_cast<size_t>(r)];
        for (int k = 0; k < w.m; ++k) o[k] = (static_cast<float>(a[k]) * s + l * sum[static_cast<size_t>(k)]) * scale[static_cast<size_t>(k)] + bias[static_cast<size_t>(k)];
    }
}

bool TableNet::load(const std::string& path) {
    layers_.clear();
    std::ifstream f(path, std::ios::binary);
    const std::vector<char> b((std::istreambuf_iterator<char>(f)), {});
    if (b.size() < 12 || std::memcmp(b.data(), "BTN1", 4) != 0) return false;
    int32_t h[2];
    std::memcpy(h, b.data() + 4, 8);
    const int d = h[0], n = h[1];
    if (d < 16 || d > 1024 || d % heads_ || n < 1 || n > 16) return false;
    size_t p = 12;
    bool good = true;
    auto take = [&](size_t count) -> const char* { if (p + count > b.size()) { good = false; return nullptr; } p += count; return b.data() + p - count; };
    auto half = [](const char* at) {  // 16-bit float
        uint16_t v;
        std::memcpy(&v, at, 2);
        const int e = (v >> 10) & 31, m = v & 1023;
        const float x = e ? std::ldexp(static_cast<float>(m + 1024), e - 25) : std::ldexp(static_cast<float>(m), -24);
        return v & 0x8000 ? -x : x;
    };
    auto vec = [&](std::vector<float>& v, int count) {
        const char* c = take(static_cast<size_t>(count) * 2);
        v.assign(static_cast<size_t>(count), 0.f);
        if (c) for (int k = 0; k < count; ++k) v[static_cast<size_t>(k)] = half(c + 2 * k);
    };
    auto rows = [&](std::vector<float>& v, int m, int width) {  // a scale and 8-bit values for every row
        std::vector<float> s;
        vec(s, m);
        const char* c = take(static_cast<size_t>(m) * static_cast<size_t>(width));
        v.assign(static_cast<size_t>(m) * static_cast<size_t>(width), 0.f);
        if (c) for (int r = 0; r < m; ++r) for (int k = 0; k < width; ++k) v[static_cast<size_t>(r * width + k)] = s[static_cast<size_t>(r)] * static_cast<float>(static_cast<int8_t>(c[r * width + k]));
    };
    auto lin = [&](Linear& l, int in, int out) { l.in = in, l.out = out; rows(l.w, out, in); vec(l.b, out); };
    auto signs = [&](std::vector<int8_t>& v, int m, int width) {
        const size_t line = static_cast<size_t>(width + 7) / 8;
        const char* c = take(static_cast<size_t>(m) * line);
        v.assign(static_cast<size_t>(m) * static_cast<size_t>(width), -1);
        if (c) for (int r = 0; r < m; ++r) for (int k = 0; k < width; ++k) if (static_cast<uint8_t>(c[static_cast<size_t>(r) * line + static_cast<size_t>(k / 8)]) >> (k & 7) & 1) v[static_cast<size_t>(r * width + k)] = 1;
    };
    auto bits = [&](Bits& l, int in, int out) {
        std::vector<int8_t> v;
        signs(v, out, in);
        vec(l.scale, out), vec(l.bias, out);
        l.w = pack_bytes(v.data(), out, in);
        l.sum.assign(static_cast<size_t>(out), 0.f);
        for (int r = 0; r < out; ++r) for (int k = 0; k < in; ++k) l.sum[static_cast<size_t>(r)] += v[static_cast<size_t>(r * in + k)];
    };
    d_ = d;
    lin(word_, kFeat, d); lin(bin_, kFeat, d); lin(line_, kFeat, d); lin(wave_, 12, d);
    std::vector<int8_t> table;
    std::vector<float> scale;
    signs(table, 2048, d), vec(scale, d);
    emb_.resize(table.size());
    for (size_t k = 0; k < table.size(); ++k) emb_[k] = static_cast<float>(table[k]) * scale[k % static_cast<size_t>(d)];
    rows(pos_, kMaxLines, d), rows(kind_, 3, d);
    std::vector<Layer> ls(static_cast<size_t>(n));
    for (auto& l : ls) {
        for (int k = 0; k < 4; ++k) vec(l.n[k], d), vec(l.b[k], d);
        bits(l.qkv, d, 3 * d), bits(l.proj, d, d), bits(l.up, d, 3 * d), bits(l.down, 3 * d, d);
    }
    vec(norm_, d), vec(normb_, d);
    lin(col_, d, 1); lin(new_, d, 1); lin(ask_, d, 96); lin(at_, d, 48); lin(upq_, d, 48); lin(top_, d, 48);
    if (!good || p != b.size()) return false;
    layers_ = std::move(ls);
    return true;
}

bool TableNet::ask(const std::vector<TWord>& words, const std::vector<int>& ids, const std::vector<TRule>& rules, Answer& A) const {
    A = {};
    struct W { float x0, y0, x1, y1; std::u32string t; };
    std::vector<W> w;
    for (int i : ids) {
        const auto& q = words[static_cast<size_t>(i)];
        std::u32string t = plain(q.text);
        const size_t all = t.size();
        size_t n = all;
        while (n > 0 && dot(t[n - 1])) --n;
        if (n == 0) continue;
        float x1 = q.x1;
        if (all - n >= 3) x1 = q.x0 + (q.x1 - q.x0) * static_cast<float>(n) / static_cast<float>(all), t.resize(n);
        w.push_back({q.x0, q.y0, x1, q.y1, std::move(t)});
        A.words.push_back(i);
    }
    const int nw = static_cast<int>(w.size());
    if (nw < 4 || nw > kMaxWords) return false;
    // text lines
    std::vector<int> o(w.size());
    for (int i = 0; i < nw; ++i) o[static_cast<size_t>(i)] = i;
    auto cy = [&](int i) { return 0.5f * (w[static_cast<size_t>(i)].y0 + w[static_cast<size_t>(i)].y1); };
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return cy(a) < cy(b); });
    std::vector<float> at, high;
    for (int i : o) {
        const float c = cy(i), h = w[static_cast<size_t>(i)].y1 - w[static_cast<size_t>(i)].y0;
        if (!A.lines.empty() && std::abs(c - at.back()) < 0.45f * std::max(4.f, std::min(h, high.back()))) A.lines.back().push_back(i), at.back() += (c - at.back()) / static_cast<float>(A.lines.back().size());
        else A.lines.push_back({i}), at.push_back(c), high.push_back(h);
    }
    const int nl = static_cast<int>(A.lines.size());
    if (nl > kMaxLines) return false;
    float x0 = 1e9f, x1 = -1e9f;
    std::vector<float> hs;
    for (const auto& q : w) x0 = std::min(x0, q.x0), x1 = std::max(x1, q.x1), hs.push_back(q.y1 - q.y0);
    std::sort(hs.begin(), hs.end());
    float h = 0.5f * (hs[(hs.size() - 1) / 2] + hs[hs.size() / 2]);
    if (h == 0) h = 1;
    A.x0 = x0, A.x1 = x1;
    const float X = std::max(1.f, x1 - x0);
    std::vector<int> row(w.size());
    for (int n = 0; n < nl; ++n) {
        auto& l = A.lines[static_cast<size_t>(n)];
        std::stable_sort(l.begin(), l.end(), [&](int a, int b) { return w[static_cast<size_t>(a)].x0 < w[static_cast<size_t>(b)].x0; });
        float s = 0;
        for (int i : l) row[static_cast<size_t>(i)] = n, s += cy(i);
        at[static_cast<size_t>(n)] = s / static_cast<float>(l.size());
    }
    // Ruling lines: level ones between two text lines, upright ones beside words and across places.
    struct Ruled { float a, z, at; };
    std::vector<Ruled> level, post;
    float y0 = 1e9f, y1 = -1e9f;
    for (const auto& q : w) y0 = std::min(y0, q.y0), y1 = std::max(y1, q.y1);
    for (const auto& q : rules) {
        if (q.x1 - q.x0 >= q.y1 - q.y0) level.push_back({q.x0, q.x1, 0.5f * (q.y0 + q.y1)});
        else post.push_back({q.y0, q.y1, 0.5f * (q.x0 + q.x1)});
    }
    std::vector<std::vector<Ruled>> above(static_cast<size_t>(nl) + 1);
    for (int n = 0; n <= nl; ++n) {
        const float from = n ? at[static_cast<size_t>(n - 1)] : at[0] - 2.5f * h, to = n < nl ? at[static_cast<size_t>(n)] : at.back() + 2.5f * h;
        for (const auto& q : level) if (q.at > from && q.at < to) above[static_cast<size_t>(n)].push_back(q);
    }
    auto share = [&](const std::vector<Ruled>& v) { float s = 0; for (const auto& q : v) s += std::max(0.f, std::min(q.z, x1) - std::max(q.a, x0)); return std::min(1.f, s / X); };
    auto over = [&](const std::vector<Ruled>& v, float c) { return float(std::any_of(v.begin(), v.end(), [&](const Ruled& q) { return q.a < c && c < q.z; })); };
    auto fence = [&](float a, float b, float y) { return float(std::any_of(post.begin(), post.end(), [&](const Ruled& q) { return a < q.at && q.at < b && q.a < y && y < q.z; })); };
    // tokens: words, places, lines
    const int T = nw + kBins + nl, d = d_;
    std::vector<float> z(static_cast<size_t>(T * d), 0.f);
    auto tok = [&](int t) { return z.data() + t * d; };
    auto add = [&](const Linear& l, const float* f, float* out) { for (int k = 0; k < l.out; ++k) out[k] += dotp(l.w.data() + k * l.in, f, l.in) + l.b[static_cast<size_t>(k)]; };
    auto plus = [&](const std::vector<float>& v, int i, float* out) { for (int k = 0; k < d; ++k) out[k] += v[static_cast<size_t>(i * d + k)]; };
    auto wave = [&](float x, float* out) {
        float f[12];
        for (int k = 0; k < 6; ++k) { const float a = x * static_cast<float>(1 << k) * std::numbers::pi_v<float>; f[k] = std::sin(a), f[k + 6] = std::cos(a); }
        add(wave_, f, out);
    };
    for (int n = 0; n < nl; ++n) {
        const auto& l = A.lines[static_cast<size_t>(n)];
        for (size_t k = 0; k < l.size(); ++k) {
            const int i = l[k];
            const auto& q = w[static_cast<size_t>(i)];
            const float left = k ? (q.x0 - w[static_cast<size_t>(l[k - 1])].x1) / h : 9.f, right = k + 1 < l.size() ? (w[static_cast<size_t>(l[k + 1])].x0 - q.x1) / h : 9.f;
            float f[kFeat] = {(q.x0 - x0) / X, (q.x1 - x0) / X, static_cast<float>(n) / kMaxLines, std::min(4.f, (q.y1 - q.y0) / h) / 2, std::clamp(left, -1.f, 9.f) / 9, std::clamp(right, -1.f, 9.f) / 9, float(k == 0), X / h / 100};
            text_features(q.t, f + 8);
            const float cx = 0.5f * (q.x0 + q.x1), my = 0.5f * (q.y0 + q.y1);
            f[20] = over(above[static_cast<size_t>(n)], cx), f[21] = over(above[static_cast<size_t>(n) + 1], cx);
            f[22] = fence(k ? w[static_cast<size_t>(l[k - 1])].x1 - 1 : q.x0 - 2 * h, q.x0 + 1, my), f[23] = fence(q.x1 - 1, k + 1 < l.size() ? w[static_cast<size_t>(l[k + 1])].x0 + 1 : q.x1 + 2 * h, my);
            add(word_, f, tok(i)); plus(emb_, hash_word(q.t), tok(i)); plus(pos_, n, tok(i)); wave(0.5f * (f[0] + f[1]), tok(i)); plus(kind_, 0, tok(i));
        }
        const auto& a = w[static_cast<size_t>(l.front())];
        float f[kFeat] = {static_cast<float>(n) / kMaxLines, std::min(9.f, n ? (at[static_cast<size_t>(n)] - at[static_cast<size_t>(n - 1)]) / h : 9.f) / 9, std::min(9.f, n + 1 < nl ? (at[static_cast<size_t>(n + 1)] - at[static_cast<size_t>(n)]) / h : 9.f) / 9,
                          (a.x0 - x0) / X, (w[static_cast<size_t>(l.back())].x1 - x0) / X, static_cast<float>(l.size()) / 30, 0, static_cast<float>(nl) / kMaxLines};
        for (int i : l) f[6] += std::any_of(w[static_cast<size_t>(i)].t.begin(), w[static_cast<size_t>(i)].t.end(), digit) / static_cast<float>(l.size());
        text_features(a.t, f + 8);
        const auto &up = above[static_cast<size_t>(n)], &under = above[static_cast<size_t>(n) + 1];
        f[20] = share(up), f[21] = share(under), f[22] = std::min(1.f, static_cast<float>(up.size()) / 8), f[23] = float(!level.empty());
        float* t = tok(nw + kBins + n);
        add(line_, f, t); plus(pos_, n, t); wave(f[3], t); plus(kind_, 2, t);
    }
    for (int b = 0; b < kBins; ++b) {
        const float c = x0 + (x1 - x0) * (static_cast<float>(b) + 0.5f) / kBins;
        float hit = 0, ruled = 0;
        const float step = (x1 - x0) / kBins;
        for (const auto& q : w) hit += q.x0 < c && q.x1 > c;
        for (const auto& q : post) if (std::abs(q.at - c) <= step) ruled += std::max(0.f, std::min(q.z, y1) - std::max(q.a, y0)) / std::max(1.f, y1 - y0);
        const float f[kFeat] = {(static_cast<float>(b) + 0.5f) / kBins, hit / static_cast<float>(nw), std::min(1.f, hit / static_cast<float>(nl)), float(hit == 0), X / h / 100, std::min(1.f, ruled), float(!post.empty())};
        add(bin_, f, tok(nw + b)); wave(f[0], tok(nw + b)); plus(kind_, 1, tok(nw + b));
    }
    // encoder
    // Only attention looks at other tokens. All the rest of a layer, and the first step of the next one, is done block by block
    // in one parallel loop.
    const int hd = d / heads_;
    const auto whole = [](int n) { return static_cast<size_t>((n + kPanel - 1) / kPanel * kPanel); };
    const size_t wide = whole(T), deep = whole(hd), key_size = wide * static_cast<size_t>(hd), value_size = deep * static_cast<size_t>(T);
    std::vector<float> q(static_cast<size_t>(T * d) * 3), keys(key_size * static_cast<size_t>(heads_)), values(value_size * static_cast<size_t>(heads_));
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    constexpr int kBlock = 16;
    auto blocks = [&](const std::function<void(int, int)>& fn) { parallel_for((T + kBlock - 1) / kBlock, kWorkers, [&](int k) { fn(k * kBlock, std::min(kBlock, T - k * kBlock)); }); };
    auto ask_all = [&](const Layer& L, int t, int n, std::vector<float>& x) {  // queries, keys and values
        std::copy_n(tok(t), n * d, x.data());
        norm(x.data(), n, d, L.n[0], L.b[0]);
        L.qkv.run(x.data(), n, q.data() + t * 3 * d);
    };
    blocks([&](int t, int n) { std::vector<float> x(static_cast<size_t>(n * d)); ask_all(layers_[0], t, n, x); });
    for (size_t at_layer = 0; at_layer < layers_.size(); ++at_layer) {
        const Layer& L = layers_[at_layer];
        parallel_for(heads_, kWorkers, [&](int k) {
            float *key = keys.data() + static_cast<size_t>(k) * key_size, *value = values.data() + static_cast<size_t>(k) * value_size;
            for (int u = 0; u < T; ++u) {
                const float* from = q.data() + u * 3 * d + d + k * hd;
                float* to = key + static_cast<size_t>(u / kPanel * kPanel) * static_cast<size_t>(hd) + u % kPanel;
                for (int i = 0; i < hd; ++i) to[i * kPanel] = scale * from[i];
                for (int i = 0; i < hd; ++i) value[static_cast<size_t>(i / kPanel * T + u) * kPanel + static_cast<size_t>(i % kPanel)] = from[d + i];
            }
        });
        // The queries are kept apart: the loop below already writes those of the next layer.
        std::vector<float> asked(static_cast<size_t>(T * d));
        for (int t = 0; t < T; ++t) std::copy_n(q.data() + t * 3 * d, d, asked.data() + t * d);
        blocks([&](int t, int n) {
            std::vector<float> s(wide * kBlock), out(deep * kBlock), x(static_cast<size_t>(n * d)), part(x.size()), up(x.size() * 3);
            for (int k = 0; k < heads_; ++k) {
                product(asked.data() + t * d + k * hd, static_cast<size_t>(d), n, keys.data() + static_cast<size_t>(k) * key_size, hd, T, s.data(), wide);
                for (int r = 0; r < n; ++r) softmax(s.data() + static_cast<size_t>(r) * wide, T);
                product(s.data(), wide, n, values.data() + static_cast<size_t>(k) * value_size, T, hd, out.data(), deep);
                for (int r = 0; r < n; ++r) std::copy_n(out.data() + static_cast<size_t>(r) * deep, hd, x.data() + r * d + k * hd);
            }
            float* to = tok(t);
            L.proj.run(x.data(), n, part.data());
            norm(part.data(), n, d, L.n[1], L.b[1]);
            for (size_t k = 0; k < x.size(); ++k) x[k] = to[k] += part[k];
            norm(x.data(), n, d, L.n[2], L.b[2]);
            L.up.run(x.data(), n, up.data());
            for (float& v : up) v = std::max(v, 0.f);
            L.down.run(up.data(), n, part.data());
            norm(part.data(), n, d, L.n[3], L.b[3]);
            for (size_t k = 0; k < x.size(); ++k) to[k] += part[k];
            if (at_layer + 1 < layers_.size()) ask_all(layers_[at_layer + 1], t, n, x);
        });
    }
    norm(z.data(), T, d, norm_, normb_);
    // answers
    auto one = [&](const Linear& l, int t) { float v = 0; add(l, tok(t), &v); return sigmoid(v); };
    for (int b = 0; b < kBins; ++b) A.col.push_back(one(col_, nw + b));
    for (int n = 0; n < nl; ++n) A.start.push_back(one(new_, nw + kBins + n));
    std::vector<float> kb(kBins * 48, 0.f), kl(static_cast<size_t>(nl) * 48, 0.f);
    for (int b = 0; b < kBins; ++b) add(at_, tok(nw + b), kb.data() + b * 48);
    for (int n = 0; n < nl; ++n) add(top_, tok(nw + kBins + n), kl.data() + n * 48);
    A.left.resize(static_cast<size_t>(nw * kBins)), A.right.resize(static_cast<size_t>(nw * kBins)), A.up.resize(static_cast<size_t>(nw * nl));
    for (int i = 0; i < nw; ++i) {
        float a[96] = {}, u[48] = {};
        add(ask_, tok(i), a), add(upq_, tok(i), u);
        float *l = A.left.data() + i * kBins, *r = A.right.data() + i * kBins, *p = A.up.data() + i * nl;
        for (int b = 0; b < kBins; ++b) l[b] = dotp(a, kb.data() + b * 48, 48) / 7, r[b] = dotp(a + 48, kb.data() + b * 48, 48) / 7;
        for (int n = 0; n < nl; ++n) p[n] = dotp(u, kl.data() + n * 48, 48) / 7;
        softmax(l, kBins), softmax(r, kBins), softmax(p, nl);
    }
    return true;
}

bool TableNet::rebuild(BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules) const {
    std::vector<int> ids;
    for (size_t i = 0; i < words.size(); ++i) {
        const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
        if (cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) ids.push_back(static_cast<int>(i));
    }
    Answer a;
    std::vector<TRule> near;
    for (const auto& q : rules) if (q.x1 > t.x0 - 5 && q.x0 < t.x1 + 5 && q.y1 > t.y0 - 8 && q.y0 < t.y1 + 8) near.push_back(q);
    if (!ok() || !ask(words, ids, near, a)) return false;
    const float X = a.x1 - a.x0;
    // A small raised or lowered sign belongs to the word it touches, also when it stands in a text line of its own.
    std::vector<int> host(a.words.size(), -1);
    for (size_t i = 0; i < a.words.size(); ++i) {
        const auto& q = words[static_cast<size_t>(a.words[i])];
        for (size_t k = 0; k < a.words.size() && host[i] < 0; ++k) {
            const auto& w = words[static_cast<size_t>(a.words[k])];
            const float h = w.y1 - w.y0;
            if (k != i && host[k] < 0 && q.y1 - q.y0 <= 0.8f * h && q.x1 - q.x0 <= 2 * h && std::abs(q.x0 - w.x1) <= 0.3f * h && q.y1 >= w.y0 + 0.1f * h && q.y0 <= w.y1 - 0.1f * h) host[i] = static_cast<int>(k);
        }
    }
    for (size_t i = 0; i < host.size(); ++i) {
        if (host[i] < 0) continue;
        for (auto& l : a.lines) std::erase(l, static_cast<int>(i));
        for (auto& l : a.lines) if (const auto k = std::find(l.begin(), l.end(), host[i]); k != l.end()) { l.insert(k + 1, static_cast<int>(i)); break; }
    }
    // The emptiest place of every run of places that were called a gap.
    std::vector<float> cuts;
    for (int b = 0; b < kBins;) {
        if (a.col[static_cast<size_t>(b)] < 0.5f) { ++b; continue; }
        int e = b;
        while (e < kBins && a.col[static_cast<size_t>(e)] >= 0.5f) ++e;
        float best_x = 0, best_far = 0;
        int best = 1 << 30;
        for (int k = 0; k <= 4 * (e - b); ++k) {
            const float x = a.x0 + (static_cast<float>(b) + 0.25f * static_cast<float>(k)) / kBins * X;
            int over = 0;
            float far = 1e9f;
            for (int i : a.words) { const auto& q = words[static_cast<size_t>(i)]; over += q.x0 < x && q.x1 > x; far = std::min({far, std::abs(q.x0 - x), std::abs(q.x1 - x)}); }
            if (over < best || (over == best && far > best_far)) best = over, best_far = far, best_x = x;
        }
        cuts.push_back(best_x);
        b = e;
    }
    // A border that the rules found and the model does not rule out.
    for (float x : t.cuts) {
        const auto at = static_cast<int>((x - a.x0) / X * kBins);
        float p = 0;
        for (int b = std::max(0, at - 1); b <= std::min(kBins - 1, at + 1); ++b) p = std::max(p, a.col[static_cast<size_t>(b)]);
        if (p < kMaybe) continue;
        const bool known = std::any_of(cuts.begin(), cuts.end(), [&](float y) {
            const auto between = std::count_if(a.words.begin(), a.words.end(), [&](int i) { const auto& q = words[static_cast<size_t>(i)]; const float c = 0.5f * (q.x0 + q.x1); return c > std::min(x, y) && c < std::max(x, y); });
            return between * 5 <= static_cast<long>(a.lines.size());
        });
        if (!known) cuts.push_back(x);
    }
    std::sort(cuts.begin(), cuts.end());
    std::erase_if(cuts, [&](float x) {
        bool l = false, r = false;
        for (int i : a.words) { const auto& q = words[static_cast<size_t>(i)]; (0.5f * (q.x0 + q.x1) < x ? l : r) = true; }
        return !l || !r;
    });
    size_t nc = cuts.size() + 1;
    const size_t nl = a.lines.size();
    std::vector<size_t> col(kBins), start;
    for (int b = 0; b < kBins; ++b) col[static_cast<size_t>(b)] = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), a.x0 + (static_cast<float>(b) + 0.5f) / kBins * X) - cuts.begin());
    for (size_t n = 0; n < nl; ++n) if (!a.lines[n].empty() && (start.empty() || a.start[n] >= 0.5f)) start.push_back(n);
    if (nc < 2 || start.size() < 2) return false;
    // Words with no more than a space between them are one phrase and stand in one cell: they answer together. Two numbers are no phrase.
    {
        std::vector<float> high;
        for (int i : a.words) high.push_back(words[static_cast<size_t>(i)].y1 - words[static_cast<size_t>(i)].y0);
        std::nth_element(high.begin(), high.begin() + static_cast<long>(high.size() / 2), high.end());
        const float space = 0.4f * high[high.size() / 2];
        auto number = [&](int i) { const auto& s = words[static_cast<size_t>(a.words[static_cast<size_t>(i)])].text; return std::any_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; }) || s.size() < 2; };
        auto share = [&](std::vector<float>& p, size_t n, const std::vector<int>& l, size_t from, size_t to) {
            for (size_t b = 0; b < n; ++b) {
                float sum = 0;
                for (size_t k = from; k < to; ++k) sum += p[static_cast<size_t>(l[k]) * n + b];
                for (size_t k = from; k < to; ++k) p[static_cast<size_t>(l[k]) * n + b] = sum / static_cast<float>(to - from);
            }
        };
        for (const auto& l : a.lines)
            for (size_t k = 0; k < l.size();) {
                size_t e = k + 1;
                auto at = [&](size_t j) -> const TWord& { return words[static_cast<size_t>(a.words[static_cast<size_t>(l[j])])]; };
                while (e < l.size() && at(e).x0 - at(e - 1).x1 < space && !(number(l[e]) && number(l[e - 1])) &&
                       std::none_of(near.begin(), near.end(), [&](const TRule& q) { return q.y1 - q.y0 > q.x1 - q.x0 && q.x0 > at(e - 1).x1 - 1 && q.x1 < at(e).x0 + 1 && q.y0 < at(e).y1 && q.y1 > at(e).y0; })) ++e;
                if (e - k > 1) share(a.left, kBins, l, k, e), share(a.right, kBins, l, k, e), share(a.up, nl, l, k, e);
                k = e;
            }
    }
    for (size_t i = 0; i < host.size(); ++i) {
        if (host[i] < 0) continue;
        const long k = host[i], to = static_cast<long>(i), n = static_cast<long>(nl);
        std::copy_n(a.left.begin() + k * kBins, kBins, a.left.begin() + to * kBins);
        std::copy_n(a.right.begin() + k * kBins, kBins, a.right.begin() + to * kBins);
        std::copy_n(a.up.begin() + k * n, n, a.up.begin() + to * n);
    }
    // The words of a text line mostly stand in one row: each word's answer is weighed with that of its line.
    for (const auto& l : a.lines) {
        if (l.size() < 2) continue;
        std::vector<float> mean(nl, 0.f);
        for (int i : l) for (size_t n = 0; n < nl; ++n) mean[n] += a.up[static_cast<size_t>(i) * nl + n] / static_cast<float>(l.size());
        for (int i : l) for (size_t n = 0; n < nl; ++n) a.up[static_cast<size_t>(i) * nl + n] = 0.5f * (a.up[static_cast<size_t>(i) * nl + n] + mean[n]);
    }
    std::vector<float> in(nc);
    auto most = [&](const float* p) {  // the column with the largest share, and how large it is
        std::fill(in.begin(), in.end(), 0.f);
        for (size_t b = 0; b < kBins; ++b) in[col[b]] += p[b];
        const auto top = std::max_element(in.begin(), in.end());
        return std::pair(static_cast<size_t>(top - in.begin()), *top);
    };
    struct Place { size_t row = 0, c = 0, e = 0; };
    std::vector<Place> place(a.words.size());
    float doubt = 0, outside = 0, astray = 0;
    for (size_t i = 0; i < place.size(); ++i) {
        const float* u = a.up.data() + i * nl;
        auto& q = place[i];
        for (size_t k = 1; k < start.size(); ++k) if (u[start[k]] > u[start[q.row]]) q.row = k;
        astray += 1 - u[start[q.row]];
        q.row = start[q.row];
        const auto l = most(a.left.data() + i * kBins), e = most(a.right.data() + i * kBins);
        q.c = l.first, q.e = std::max(l.first, e.first);
        doubt += 1 - std::min(l.second, e.second);
        const auto& w = words[static_cast<size_t>(a.words[i])];
        const auto at = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), 0.5f * (w.x0 + w.x1)) - cuts.begin());
        outside += at < q.c || at > q.e;
    }
    // Unsure about the columns or rows of its words, or words that do not stand in their columns: the grid stays as it was.
    const auto count = static_cast<float>(place.size());
    t.block.grid = right_share(1.f - std::min(1.f, std::max(doubt, astray) / count));
    if (doubt > kDoubt * count || outside > kOutside * count || astray > kAstray * count) return false;
    // Two lines are two rows when a number stands under a number, or when the rules saw it so and the model does not rule it out.
    {
        struct Seen { int words = 0, letters = 0, digits = 0; bool number() const { return digits > 0 && letters == 0; } };
        auto cell = [&](size_t from, size_t to, size_t r, size_t c) {
            Seen v;
            for (size_t n = from; n <= to; ++n) for (int i : a.lines[n]) {
                const auto& q = place[static_cast<size_t>(i)];
                if (q.row != r || q.c != c) continue;
                const auto& s = words[static_cast<size_t>(a.words[static_cast<size_t>(i)])].text;
                ++v.words;
                v.letters += std::any_of(s.begin(), s.end(), [](char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; });
                v.digits += std::any_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
            }
            return v;
        };
        for (size_t n = 1, up = 0; n < nl; ++n) {
            if (!a.lines[n - 1].empty()) up = n - 1;  // the text line above
            if (a.lines[n].empty()) continue;
            std::vector<int> votes(nl, 0);
            for (int i : a.lines[n]) ++votes[place[static_cast<size_t>(i)].row];
            const auto r = static_cast<size_t>(std::max_element(votes.begin(), votes.end()) - votes.begin());  // the row of this line
            if (r >= n) continue;
            float y0 = 1e9f, y1 = -1e9f;
            for (int i : a.lines[n]) { const auto& w = words[static_cast<size_t>(a.words[static_cast<size_t>(i)])]; y0 = std::min(y0, w.y0), y1 = std::max(y1, w.y1); }
            bool split = false;
            size_t under = 0, other = 0;
            for (size_t c = 0; c < nc; ++c) {
                const Seen x = cell(r, up, r, c), y = cell(n, n, r, c);
                if (x.words && y.words) ++(x.number() && y.number() ? under : other);
            }
            // A line with nothing but a first cell above a line with one: a group heading or a wrapped label. The rules know the distances.
            const bool ruled = std::any_of(t.row_y.begin(), t.row_y.end(), [&](float y) { return y > y0 && y < y1; });
            const bool alone = !a.lines[up].empty() && std::all_of(a.lines[up].begin(), a.lines[up].end(), [&](int i) { return place[static_cast<size_t>(i)].c == 0; });
            split = split || under > other || under >= 2 || (ruled && (a.start[n] >= kMaybe || (alone && cell(n, n, r, 0).words > 0)));
            if (!split) continue;
            if (!std::binary_search(start.begin(), start.end(), n)) start.insert(std::upper_bound(start.begin(), start.end(), n), n);
            for (size_t m = n; m < nl; ++m) for (int i : a.lines[m]) if (place[static_cast<size_t>(i)].row == r) place[static_cast<size_t>(i)].row = n;
        }
    }
    const size_t nr = start.size();
    // No column for cells that only span others, and none that is all but empty and shares no row with the next one.
    size_t left = nc;
    auto drop = [&](size_t j) {
        for (auto& p : place) p.c -= p.c > j, p.e -= p.e > j;
        cuts.erase(cuts.begin() + static_cast<long>(j));
        --left;
    };
    for (size_t j = 0; j < left && left > 1;) {
        if (std::none_of(place.begin(), place.end(), [&](const Place& p) { return p.c == j && p.e == j; })) drop(j + 1 < left ? j : j - 1);
        else ++j;
    }
    for (size_t j = 0; j + 1 < left;) {
        std::vector<char> has(2 * nr, 0);
        for (const auto& p : place) if (p.c == j || p.c == j + 1) has[2 * static_cast<size_t>(std::find(start.begin(), start.end(), p.row) - start.begin()) + (p.c - j)] = 1;
        size_t x = 0, y = 0, both = 0;
        for (size_t r = 0; r < nr; ++r) x += has[2 * r], y += has[2 * r + 1], both += has[2 * r] && has[2 * r + 1];
        if (both > 0 || std::min(x, y) * 8 > nr) ++j;
        else drop(j);
    }
    if (left < 2) return false;
    nc = left;
    // A row with nothing but a first cell reaches as far as its text does.
    for (size_t r = 0; r < nr; ++r) {
        bool alone = true;
        float x1 = -1e9f;
        for (size_t i = 0; i < place.size(); ++i) if (place[i].row == start[r]) alone = alone && place[i].c == 0, x1 = std::max(x1, words[static_cast<size_t>(a.words[i])].x1);
        if (!alone) continue;
        const auto e = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), x1) - cuts.begin());
        for (auto& p : place) if (p.row == start[r]) p.e = std::min(p.e, e);
    }
    struct C { std::string t; size_t to = 0; };
    std::vector<std::vector<C>> g(nr, std::vector<C>(nc));
    for (const auto& l : a.lines)
        for (int i : l) {
            const auto& p = place[static_cast<size_t>(i)];
            auto& q = g[static_cast<size_t>(std::find(start.begin(), start.end(), p.row) - start.begin())][p.c];
            const std::string& s = words[static_cast<size_t>(a.words[static_cast<size_t>(i)])].text;
            if (!q.t.empty() && !join_hyphen(q.t, s)) q.t += ' ';
            q.t += s;
            q.to = std::max(q.to, p.e);
        }
    // As many letters as before are headings.
    size_t head = 0, seen = 0;
    auto size = [](const std::string& s) { return static_cast<size_t>(std::count_if(s.begin(), s.end(), [](char c) { return c != ' '; })); };
    for (const auto& r : t.block.table_cells) if (!r.empty() && r[0].header) for (const auto& c : r) head += size(c.text);
    std::vector<std::vector<std::string>> rows;
    std::vector<std::vector<TableCell>> cells;
    for (size_t r = 0; r < nr; ++r) {
        size_t here = 0;
        for (const auto& c : g[r]) here += size(c.t);
        if (here == 0) continue;
        const bool h = rows.empty() || static_cast<float>(seen) + 0.5f * static_cast<float>(here) < static_cast<float>(head);
        seen += here;
        rows.emplace_back(nc);
        cells.emplace_back();
        for (size_t c = 0; c < nc;) {
            size_t e = c;
            if (!g[r][c].t.empty()) while (e < g[r][c].to && e + 1 < nc && g[r][e + 1].t.empty()) ++e;
            rows.back()[c] = g[r][c].t;
            cells.back().push_back({g[r][c].t, 1, static_cast<int>(e - c + 1), h});
            c = e + 1;
        }
    }
    if (rows.size() < 2) return false;
    t.block.table_rows = std::move(rows), t.block.table_cells = std::move(cells), t.cuts = std::move(cuts);
    return true;
}

}  // namespace binnocr
