#include "vision/formula_find.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace binnocr {
namespace {

struct Comp { int x0, y0, x1, y1, area; float w() const { return static_cast<float>(x1 - x0); } float h() const { return static_cast<float>(y1 - y0); } };

int find_root(std::vector<int>& p, int a) {
    while (p[static_cast<size_t>(a)] != a) a = p[static_cast<size_t>(a)] = p[static_cast<size_t>(p[static_cast<size_t>(a)])];
    return a;
}

// Ink darker than its surroundings (mean of a square window).
std::vector<uint8_t> ink_mask(const GrayImage& img, int r) {
    const size_t W = static_cast<size_t>(img.w), H = static_cast<size_t>(img.h);
    std::vector<uint32_t> sum((W + 1) * (H + 1), 0);
    for (size_t y = 0; y < H; ++y) {
        uint32_t row = 0;
        for (size_t x = 0; x < W; ++x) {
            row += img.px[y * W + x];
            sum[(y + 1) * (W + 1) + x + 1] = sum[y * (W + 1) + x + 1] + row;
        }
    }
    std::vector<uint8_t> m(W * H);
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) {
            const size_t a0 = static_cast<size_t>(std::max(0, x - r)), a1 = static_cast<size_t>(std::min(img.w, x + r + 1));
            const size_t b0 = static_cast<size_t>(std::max(0, y - r)), b1 = static_cast<size_t>(std::min(img.h, y + r + 1));
            const uint32_t s = sum[b1 * (W + 1) + a1] - sum[b0 * (W + 1) + a1] - sum[b1 * (W + 1) + a0] + sum[b0 * (W + 1) + a0];
            const float mean = static_cast<float>(s) / static_cast<float>((a1 - a0) * (b1 - b0));
            m[static_cast<size_t>(y) * W + static_cast<size_t>(x)] = static_cast<float>(img.px[static_cast<size_t>(y) * W + static_cast<size_t>(x)]) < 0.80f * mean - 4.f;
        }
    return m;
}

std::vector<Comp> components(const std::vector<uint8_t>& m, int W, int H) {
    struct Run { int y, a, b; };
    std::vector<Run> runs;
    std::vector<int> parent;
    size_t prev0 = 0, prev1 = 0;
    for (int y = 0; y < H; ++y) {
        const size_t cur0 = runs.size();
        for (int x = 0; x < W;) {
            if (!m[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)]) { ++x; continue; }
            int e = x;
            while (e < W && m[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(e)]) ++e;
            const int id = static_cast<int>(runs.size());
            runs.push_back({y, x, e});
            parent.push_back(id);
            for (size_t k = prev0; k < prev1; ++k)
                if (runs[k].a <= e && runs[k].b >= x) parent[static_cast<size_t>(find_root(parent, id))] = find_root(parent, static_cast<int>(k));
            x = e;
        }
        prev0 = cur0, prev1 = runs.size();
    }
    std::vector<int> slot(runs.size(), -1);
    std::vector<Comp> out;
    for (size_t i = 0; i < runs.size(); ++i) {
        const size_t r = static_cast<size_t>(find_root(parent, static_cast<int>(i)));
        if (slot[r] < 0) { slot[r] = static_cast<int>(out.size()); out.push_back({runs[i].a, runs[i].y, runs[i].b, runs[i].y + 1, 0}); }
        Comp& c = out[static_cast<size_t>(slot[r])];
        c.x0 = std::min(c.x0, runs[i].a), c.x1 = std::max(c.x1, runs[i].b);
        c.y0 = std::min(c.y0, runs[i].y), c.y1 = std::max(c.y1, runs[i].y + 1);
        c.area += runs[i].b - runs[i].a;
    }
    return out;
}

}  // namespace

std::vector<LineBox> find_display_formulas(const GrayImage& img, const std::vector<LineBox>& boxes, const std::vector<char>& prose, float u) {
    if (img.w < 32 || img.h < 32 || u < 8.f) return {};
    auto mask = ink_mask(img, std::max(8, static_cast<int>(1.5f * u)));
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (!prose[i]) continue;
        const int x0 = std::clamp(static_cast<int>(boxes[i].x0) - 2, 0, img.w), x1 = std::clamp(static_cast<int>(boxes[i].x1) + 3, x0, img.w);
        const int y0 = std::clamp(static_cast<int>(boxes[i].y0) - 1, 0, img.h), y1 = std::clamp(static_cast<int>(boxes[i].y1) + 2, y0, img.h);
        for (int y = y0; y < y1; ++y) std::fill_n(mask.begin() + static_cast<long>(y) * img.w + x0, x1 - x0, uint8_t{0});
    }
    auto all = components(mask, img.w, img.h);
    // Drawings and page borders: large, and not a bar or a root sign.
    std::vector<Comp> figure, c;
    for (const auto& q : all)
        if (q.h() > 5.f * u || (q.w() > 6.f * u && q.h() > 3.f * u)) figure.push_back(q);
    for (const auto& q : all) {
        if (q.area < std::max(3.f, 0.004f * u * u) || q.h() > 5.f * u || q.w() > 25.f * u) continue;
        const int cx = (q.x0 + q.x1) / 2, cy = (q.y0 + q.y1) / 2;
        if (std::any_of(figure.begin(), figure.end(), [&](const Comp& f) { return cx >= f.x0 && cx <= f.x1 && cy >= f.y0 && cy <= f.y1; })) continue;
        c.push_back(q);
    }
    if (c.size() < 3 || c.size() > 20000) return {};
    std::sort(c.begin(), c.end(), [](const Comp& a, const Comp& b) { return a.x0 < b.x0; });
    const size_t n = c.size();
    auto flat = [&](const Comp& q) { return q.h() <= std::max(3.f, 0.22f * u) && q.w() >= 0.25f * u && q.w() > 2.5f * q.h(); };
    std::vector<char> sign(n, 0), bar(n, 0);
    for (size_t i = 0; i < n; ++i) {
        const Comp& a = c[i];
        if (flat(a)) {
            bool above = false, below = false;
            for (size_t j = 0; j < n && c[j].x0 < a.x1; ++j) {
                if (j == i || c[j].x1 <= a.x0) continue;
                const Comp& b = c[j];
                const float ov = static_cast<float>(std::min(a.x1, b.x1) - std::max(a.x0, b.x0));
                const float gap = static_cast<float>(b.y0 > a.y0 ? b.y0 - a.y1 : a.y0 - b.y1);
                if (flat(b) && b.w() < 1.6f * u && ov > 0.75f * std::max(a.w(), b.w()) && gap > 0.05f * u && gap < 0.45f * u) sign[i] = 1;  // equals
                if (!flat(b) && b.h() > 0.25f * u && gap > -0.1f * u && gap < 0.6f * u && ov > 0.5f * std::min(a.w(), b.w())) (b.y0 > a.y0 ? below : above) = true;
            }
            if (!sign[i] && a.w() >= 0.45f * u && above && below) bar[i] = 1;
        } else if (a.h() > 1.35f * u && a.w() < 1.3f * u && a.w() > 0.15f * u) {
            sign[i] = 2;  // integral, sum or large bracket; not enough on its own
        }
    }
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    auto join = [&](size_t a, size_t b) { p[static_cast<size_t>(find_root(p, static_cast<int>(a)))] = find_root(p, static_cast<int>(b)); };
    for (size_t i = 0; i < n; ++i) {
        const Comp& a = c[i];
        const float pa = flat(a) ? 0.3f * u : 0.f;
        for (size_t j = i + 1; j < n && static_cast<float>(c[j].x0 - a.x1) <= 1.15f * u; ++j) {
            const Comp& b = c[j];
            const float pb = flat(b) ? 0.3f * u : 0.f;
            const float ay0 = static_cast<float>(a.y0) - pa, ay1 = static_cast<float>(a.y1) + pa, by0 = static_cast<float>(b.y0) - pb, by1 = static_cast<float>(b.y1) + pb;
            const float v = std::min(ay1, by1) - std::max(ay0, by0);
            const float small = std::min(ay1 - ay0, by1 - by0);
            const float x_gap = static_cast<float>(std::max(a.x0, b.x0) - std::min(a.x1, b.x1));
            // Same row, or a script or dot close by.
            if (v > 0.35f * small && v > 0.f) { join(i, j); continue; }
            if (x_gap < 0.25f * u && v > -0.12f * u && small < 0.55f * u) { join(i, j); continue; }
            // What stands on a bar or under it.
            if ((bar[i] || bar[j]) && x_gap < 0.f && v > -0.35f * u) join(i, j);
        }
    }
    struct Group { int x0 = 1 << 30, y0 = 1 << 30, x1 = 0, y1 = 0, n = 0, eq = 0, bars = 0, tall = 0; };
    std::vector<Group> g(n);
    for (size_t i = 0; i < n; ++i) {
        Group& q = g[static_cast<size_t>(find_root(p, static_cast<int>(i)))];
        q.x0 = std::min(q.x0, c[i].x0), q.y0 = std::min(q.y0, c[i].y0), q.x1 = std::max(q.x1, c[i].x1), q.y1 = std::max(q.y1, c[i].y1);
        ++q.n;
        q.eq += sign[i] == 1, q.tall += sign[i] == 2, q.bars += bar[i];
    }
    std::vector<LineBox> out;
    for (const auto& q : g) {
        const float w = static_cast<float>(q.x1 - q.x0), h = static_cast<float>(q.y1 - q.y0);
        if (q.n < 4 || w < 1.8f * u || h < 0.6f * u || h > 7.f * u) continue;
        if (q.eq < 2 && q.bars < 1 && q.tall < 1) continue;  // an equals sign is two bars
        LineBox b;
        b.x0 = static_cast<float>(q.x0), b.y0 = static_cast<float>(q.y0), b.x1 = static_cast<float>(q.x1), b.y1 = static_cast<float>(q.y1);
        b.role = "body";
        out.push_back(std::move(b));
    }
    return out;
}

void merge_row_pieces(std::vector<LineBox>& boxes, const std::vector<char>& prose, float u, std::vector<char>& keep, std::vector<char>& grown) {
    keep.assign(boxes.size(), 1);
    grown.assign(boxes.size(), 0);
    std::vector<size_t> ord(boxes.size());
    std::iota(ord.begin(), ord.end(), size_t{0});
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return boxes[a].x0 < boxes[b].x0; });
    for (size_t a = 0; a < ord.size(); ++a) {
        const size_t i = ord[a];
        if (!keep[i]) continue;
        for (size_t b = a + 1; b < ord.size(); ++b) {
            const size_t j = ord[b];
            if (!keep[j]) continue;
            LineBox &p = boxes[i], &q = boxes[j];
            const float gap = q.x0 - p.x1, v = std::min(p.y1, q.y1) - std::max(p.y0, q.y0);
            const float hp = p.y1 - p.y0, hq = q.y1 - q.y0;
            if (gap < -0.3f * u || gap > 1.1f * u || v < 0.6f * std::min(hp, hq) || std::max(hp, hq) > 1.7f * u) continue;
            if (prose[i] && prose[j] && gap > 0.8f * u) continue;  // two columns of text
            p.x1 = std::max(p.x1, q.x1), p.y0 = std::min(p.y0, q.y0), p.y1 = std::max(p.y1, q.y1);
            keep[j] = 0;
            grown[i] = 1;
        }
    }
}

std::vector<std::pair<float, float>> find_inline_formulas(const GrayImage& img, const LineBox& line, float u) {
    const int x0 = std::clamp(static_cast<int>(line.x0) - 2, 0, img.w - 1), x1 = std::clamp(static_cast<int>(line.x1) + 3, x0 + 1, img.w);
    const int y0 = std::clamp(static_cast<int>(line.y0) - 2, 0, img.h - 1), y1 = std::clamp(static_cast<int>(line.y1) + 3, y0 + 1, img.h);
    GrayImage cut;
    cut.w = x1 - x0, cut.h = y1 - y0;
    cut.px.resize(static_cast<size_t>(cut.w) * static_cast<size_t>(cut.h));
    for (int y = 0; y < cut.h; ++y) std::copy_n(img.px.begin() + static_cast<long>(y0 + y) * img.w + x0, cut.w, cut.px.begin() + static_cast<long>(y) * cut.w);
    auto c = components(ink_mask(cut, std::max(8, static_cast<int>(1.5f * u))), cut.w, cut.h);
    std::erase_if(c, [&](const Comp& q) { return static_cast<float>(q.area) < std::max(3.f, 0.004f * u * u); });
    std::sort(c.begin(), c.end(), [](const Comp& a, const Comp& b) { return a.x0 < b.x0; });
    // Pieces between gaps. kind: 0 other, 1 equals sign, 2 other operator (a lone bar, plus or cross).
    struct Piece { int x0, x1, n = 1, kind = 0; float top, bottom; };
    std::vector<Piece> p;
    auto flat = [&](const Comp& q) { return q.h() <= std::max(3.f, 0.22f * u) && q.w() >= 0.3f * u && q.w() < 1.5f * u; };
    std::vector<std::vector<Comp>> in;
    for (const auto& q : c) {
        if (!p.empty() && static_cast<float>(q.x0 - p.back().x1) < 0.2f * u) {
            p.back().x1 = std::max(p.back().x1, q.x1);
            ++p.back().n;
            in.back().push_back(q);
        } else {
            p.push_back({q.x0, q.x1, 1, 0, 0.f, 0.f});
            in.push_back({q});
        }
    }
    for (size_t i = 0; i < p.size(); ++i) {
        const auto& k = in[i];
        if (k.size() == 2 && flat(k[0]) && flat(k[1]) && std::min(k[0].x1, k[1].x1) - std::max(k[0].x0, k[1].x0) > 0.7f * std::max(k[0].w(), k[1].w())) p[i].kind = 1;
        else if (k.size() == 1 && flat(k[0])) p[i].kind = 2;
        else if (k.size() == 1 && k[0].h() > 0.4f * u && k[0].h() < 0.95f * u && std::abs(k[0].w() - k[0].h()) < 0.25f * u && static_cast<float>(k[0].area) < 0.42f * k[0].w() * k[0].h()) p[i].kind = 2;  // plus
    }
    std::vector<std::pair<float, float>> out;
    const float widest = 5.f * u;  // wider operands are words
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i].kind != 1) continue;
        size_t a = i, b = i;
        auto fits = [&](size_t k) { return static_cast<float>(p[k].x1 - p[k].x0) <= widest; };
        while (a > 0 && p[a - 1].kind == 0 && fits(a - 1)) {
            --a;
            if (a > 0 && p[a - 1].kind != 0) --a; else break;
        }
        while (b + 1 < p.size()) {
            size_t k = b + 1;
            while (k < p.size() && p[k].kind == 2) ++k;  // a sign in front of the operand
            if (k >= p.size() || p[k].kind != 0 || !fits(k)) break;
            b = k;
            if (b + 1 < p.size() && p[b + 1].kind != 0) ++b; else break;
        }
        while (b > i && p[b].kind != 0) --b;
        if (a == i || b == i) continue;
        const float l = static_cast<float>(x0 + p[a].x0), r = static_cast<float>(x0 + p[b].x1);
        if (!out.empty() && l <= out.back().second + 1.f) out.back().second = std::max(out.back().second, r);
        else out.emplace_back(l, r);
        i = std::max(i, b);
    }
    return out;
}

}  // namespace binnocr
