#include "vision/image_rules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace binnocr {
namespace {

// 1 where a pixel is darker than its surroundings. Filled dark bands count as ink through the absolute limit.
std::vector<uint8_t> ink_mask(const GrayImage& img) {
    const int W = img.w, H = img.h, r = std::max(8, std::min(W, H) / 80);
    std::vector<uint32_t> integ(static_cast<size_t>(W + 1) * (H + 1), 0);
    for (int y = 0; y < H; ++y) {
        uint32_t run = 0;
        for (int x = 0; x < W; ++x) {
            run += img.px[static_cast<size_t>(y) * W + x];
            integ[static_cast<size_t>(y + 1) * (W + 1) + x + 1] = integ[static_cast<size_t>(y) * (W + 1) + x + 1] + run;
        }
    }
    std::vector<uint8_t> ink(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y) {
        const int ya = std::max(0, y - r), yb = std::min(H, y + r + 1);
        const uint32_t *A = integ.data() + static_cast<size_t>(ya) * (W + 1), *B = integ.data() + static_cast<size_t>(yb) * (W + 1);
        for (int x = 0; x < W; ++x) {
            const int xa = std::max(0, x - r), xb = std::min(W, x + r + 1);
            const float mean = static_cast<float>(B[xb] - B[xa] - A[xb] + A[xa]) / static_cast<float>((xb - xa) * (yb - ya));
            const float v = img.px[static_cast<size_t>(y) * W + x];
            ink[static_cast<size_t>(y) * W + x] = v < mean - std::max(12.f, 0.10f * mean) || v < 90.f;
        }
    }
    return ink;
}

struct Blob { int x0, y0, x1, y1, area; };

// Connected groups of pixels that lie in ink runs of at least `len` along x (or along y when `vertical`).
// Runs may skip `skip` white pixels, for dotted and worn lines.
std::vector<Blob> long_runs(const std::vector<uint8_t>& ink, int W, int H, int len, int skip, bool vertical) {
    const int A = vertical ? W : H, L = vertical ? H : W;  // across, along
    auto at = [&](int a, int l) { return vertical ? ink[static_cast<size_t>(l) * W + a] : ink[static_cast<size_t>(a) * W + l]; };
    struct Run { int l0, l1, id; };
    std::vector<Run> prev, cur;
    std::vector<int> parent;
    std::vector<Blob> box;  // x along the line, y across
    auto find = [&](int i) { while (parent[i] != i) i = parent[i] = parent[parent[i]]; return i; };
    for (int a = 0; a < A; ++a) {
        cur.clear();
        for (int l = 0; l < L;) {
            if (!at(a, l)) { ++l; continue; }
            const int s = l;
            int e = l + 1, on = 1;
            for (int k = e, miss = 0; k < L && miss <= skip; ++k) {
                if (at(a, k)) { e = k + 1; ++on; miss = 0; }
                else ++miss;
            }
            if (e - s >= len && on * 10 >= (e - s) * 8) cur.push_back({s, e, -1});
            l = e + 1;
        }
        size_t p = 0;
        for (auto& r : cur) {
            while (p < prev.size() && prev[p].l1 < r.l0 - 3) ++p;
            for (size_t q = p; q < prev.size() && prev[q].l0 <= r.l1 + 3; ++q) {
                const int o = find(prev[q].id);
                if (r.id < 0) r.id = o;
                else if (o != r.id) {
                    parent[o] = r.id;
                    Blob &x = box[r.id], &y = box[o];
                    x.x0 = std::min(x.x0, y.x0); x.y0 = std::min(x.y0, y.y0); x.x1 = std::max(x.x1, y.x1); x.y1 = std::max(x.y1, y.y1); x.area += y.area;
                }
            }
            if (r.id < 0) { r.id = static_cast<int>(parent.size()); parent.push_back(r.id); box.push_back({r.l0, a, r.l1, a + 1, 0}); }
            Blob& b = box[r.id];
            b.x0 = std::min(b.x0, r.l0); b.x1 = std::max(b.x1, r.l1); b.y1 = a + 1; b.area += r.l1 - r.l0;
        }
        prev.swap(cur);
    }
    std::vector<Blob> out;
    for (size_t i = 0; i < parent.size(); ++i) if (parent[i] == static_cast<int>(i)) out.push_back(box[i]);
    return out;
}

}  // namespace

std::vector<TRule> detect_image_rules(const GrayImage& img) {
    std::vector<TRule> out;
    if (img.w < 100 || img.h < 100) return out;
    const auto ink = ink_mask(img);
    const int unit = std::max(img.w, img.h);
    const int len = std::max(28, unit / 45), thick = std::max(5, unit / 260);
    for (const bool vertical : {false, true}) {
        for (const auto& b : long_runs(ink, img.w, img.h, len, 2, vertical)) {
            const int L = b.x1 - b.x0, T = b.y1 - b.y0;
            // A slanted line covers more rows than it is thick: judge thickness by its area.
            const float t = static_cast<float>(b.area) / static_cast<float>(L);
            const int margin = unit / 200;
            const int across = vertical ? img.w : img.h;
            if (b.y0 < margin || b.y1 > across - margin) continue;  // scanner border
            auto add = [&](float c) {
                vertical ? out.push_back({c - 0.5f, static_cast<float>(b.x0), c + 0.5f, static_cast<float>(b.x1)})
                         : out.push_back({static_cast<float>(b.x0), c - 0.5f, static_cast<float>(b.x1), c + 0.5f});
            };
            if (t <= static_cast<float>(thick) && T <= thick + L / 60) {
                if (L >= (vertical ? unit / 60 : unit / 30)) add(0.5f * static_cast<float>(b.y0 + b.y1));
            } else if (!vertical && L > unit / 8 && T < unit / 12 && t > 0.6f * static_cast<float>(T)) {
                add(static_cast<float>(b.y0));  // a filled band: its two long edges separate rows
                add(static_cast<float>(b.y1));
            }
        }
    }
    return out;
}

std::vector<LineBox> split_line_cells(const GrayImage& img, const LineBox& line, const std::vector<TRule>& rules, float min_gap) {
    const int x0 = std::clamp(static_cast<int>(line.x0), 0, img.w - 1), x1 = std::clamp(static_cast<int>(line.x1), x0 + 1, img.w);
    const int y0 = std::clamp(static_cast<int>(line.y0), 0, img.h - 1), y1 = std::clamp(static_cast<int>(line.y1), y0 + 1, img.h);
    std::vector<uint8_t> px;
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; x += 2) px.push_back(img.px[static_cast<size_t>(y) * img.w + x]);
    std::nth_element(px.begin(), px.begin() + static_cast<long>(px.size() * 7 / 10), px.end());
    const int bg = px[px.size() * 7 / 10], thr = bg - std::max(25, bg / 5);
    std::vector<int> ink(static_cast<size_t>(x1 - x0), 0);
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) ink[static_cast<size_t>(x - x0)] += img.px[static_cast<size_t>(y) * img.w + x] < thr;
    const float cy = 0.5f * (line.y0 + line.y1);
    std::vector<char> cut(ink.size(), 0);
    for (const auto& r : rules) {
        if (r.x1 - r.x0 >= r.y1 - r.y0 || r.y0 > cy || r.y1 < cy) continue;
        for (int x = static_cast<int>(r.x0) - 2; x <= static_cast<int>(r.x1) + 2; ++x)
            if (x >= x0 && x < x1) { cut[static_cast<size_t>(x - x0)] = 1; ink[static_cast<size_t>(x - x0)] = 0; }
    }
    std::vector<LineBox> out;
    int s = -1, e = -1;
    bool barrier = false;
    auto flush = [&] {
        if (s >= 0 && e - s >= 3) {
            LineBox b = line;
            b.id = line.id + "_c" + std::to_string(out.size());
            b.x0 = static_cast<float>(x0 + s);
            b.x1 = static_cast<float>(x0 + e);
            out.push_back(std::move(b));
        }
        s = -1;
    };
    for (int i = 0; i < static_cast<int>(ink.size()); ++i) {
        barrier = barrier || cut[static_cast<size_t>(i)];
        if (!ink[static_cast<size_t>(i)]) continue;
        if (s >= 0 && (barrier || static_cast<float>(i - e) > min_gap)) flush();
        if (s < 0) s = i;
        e = i + 1;
        barrier = false;
    }
    flush();
    return out;
}

}  // namespace binnocr
