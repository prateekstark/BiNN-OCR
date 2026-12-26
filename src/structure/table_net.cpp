#include "structure/table_net.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <set>

#include "text/unicode.h"

namespace binnocr {
namespace {

constexpr int kBins = 192, kMaxWords = 512, kMaxLines = 96, kFeat = 24;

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

void softmax(float* x, int n) {
    const float m = *std::max_element(x, x + n);
    float s = 0;
    for (int i = 0; i < n; ++i) s += x[i] = std::exp(x[i] - m);
    for (int i = 0; i < n; ++i) x[i] /= s;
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
    const int hd = d / heads_;
    const auto size = static_cast<size_t>(T * d);
    std::vector<float> x, q(size * 3), y(size), part(size), s(static_cast<size_t>(T)), keys(static_cast<size_t>(T * hd)), values(static_cast<size_t>(T * hd));
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    for (const auto& L : layers_) {
        x = z;
        norm(x.data(), T, d, L.n[0], L.b[0]);
        L.qkv.run(x.data(), T, q.data());
        std::fill(y.begin(), y.end(), 0.f);
        for (int k = 0; k < heads_; ++k) {
            for (int u = 0; u < T; ++u) std::copy_n(q.data() + u * 3 * d + d + k * hd, hd, keys.data() + u * hd), std::copy_n(q.data() + u * 3 * d + 2 * d + k * hd, hd, values.data() + u * hd);
            for (int t = 0; t < T; ++t) {
                const float* a = q.data() + t * 3 * d + k * hd;
                for (int u = 0; u < T; ++u) s[static_cast<size_t>(u)] = scale * dotp(a, keys.data() + u * hd, hd);
                softmax(s.data(), T);
                float* out = y.data() + t * d + k * hd;
                for (int u = 0; u < T; ++u) { const float p = s[static_cast<size_t>(u)], *v = values.data() + u * hd; for (int i = 0; i < hd; ++i) out[i] += p * v[i]; }
            }
        }
        L.proj.run(y.data(), T, part.data());
        norm(part.data(), T, d, L.n[1], L.b[1]);
        for (size_t k = 0; k < size; ++k) z[k] += part[k];
        x = z;
        norm(x.data(), T, d, L.n[2], L.b[2]);
        L.up.run(x.data(), T, q.data());
        for (float& v : q) v = std::max(v, 0.f);
        L.down.run(q.data(), T, part.data());
        norm(part.data(), T, d, L.n[3], L.b[3]);
        for (size_t k = 0; k < size; ++k) z[k] += part[k];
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

bool TableNet::rebuild(BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules, float sure) const {
    std::vector<int> ids;
    for (size_t i = 0; i < words.size(); ++i) {
        const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
        if (cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) ids.push_back(static_cast<int>(i));
    }
    Answer a;
    std::vector<TRule> near;
    for (const auto& q : rules) if (q.x1 > t.x0 - 5 && q.x0 < t.x1 + 5 && q.y1 > t.y0 - 8 && q.y0 < t.y1 + 8) near.push_back(q);
    if (!ok() || !ask(words, ids, near, a)) return false;
    float doubt = 0;  // the least certain of the answers about columns and rows
    for (float p : a.start) doubt = std::max(doubt, std::min(p, 1 - p));
    const float X = a.x1 - a.x0;
    // The emptiest place of every run of places that were called a gap.
    std::vector<float> cuts;
    for (int b = 0; b < kBins;) {
        if (a.col[static_cast<size_t>(b)] < 0.5f) { ++b; continue; }
        int e = b;
        float peak = 0;
        while (e < kBins && a.col[static_cast<size_t>(e)] >= 0.5f) peak = std::max(peak, a.col[static_cast<size_t>(e)]), ++e;
        doubt = std::max(doubt, 1 - peak);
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
    std::erase_if(cuts, [&](float x) {
        bool l = false, r = false;
        for (int i : a.words) { const auto& q = words[static_cast<size_t>(i)]; (0.5f * (q.x0 + q.x1) < x ? l : r) = true; }
        return !l || !r;
    });
    const size_t nc = cuts.size() + 1, nl = a.lines.size();
    std::vector<size_t> col(kBins), start;
    for (int b = 0; b < kBins; ++b) col[static_cast<size_t>(b)] = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), a.x0 + (static_cast<float>(b) + 0.5f) / kBins * X) - cuts.begin());
    for (size_t n = 0; n < nl; ++n) if (n == 0 || a.start[n] >= 0.5f) start.push_back(n);
    const size_t nr = start.size();
    if (nc < 2 || nr < 2 || doubt > 1.f - sure) return false;
    auto most = [&](const float* p) { std::vector<float> s(nc, 0.f); for (size_t b = 0; b < kBins; ++b) s[col[b]] += p[b]; return static_cast<size_t>(std::max_element(s.begin(), s.end()) - s.begin()); };
    struct C { std::string t; size_t to = 0; int n = 0; };
    std::vector<std::vector<C>> g(nr, std::vector<C>(nc));
    for (const auto& l : a.lines)
        for (int i : l) {
            const float* u = a.up.data() + static_cast<size_t>(i) * nl;
            size_t r = 0;
            for (size_t k = 1; k < nr; ++k) if (u[start[k]] > u[start[r]]) r = k;
            const size_t c = most(a.left.data() + i * kBins), e = std::max(c, most(a.right.data() + i * kBins));
            auto& q = g[r][c];
            const std::string& s = words[static_cast<size_t>(a.words[static_cast<size_t>(i)])].text;
            if (!q.t.empty()) q.t += ' ';
            q.t += s;
            q.to = std::max(q.to, e);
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
