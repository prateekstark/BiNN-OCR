#include "vision/picture_find.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace binnocr {
namespace {

float shared(const PictureBox& a, const PictureBox& b) {
    return std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) * std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
}
float area(const PictureBox& a) { return (a.x1 - a.x0) * (a.y1 - a.y0); }

}  // namespace

std::vector<PictureBox> find_pictures(const GrayImage& img, const std::vector<PictureBox>& text, const std::vector<PictureBox>& tables) {
    // About 850 pixels across are enough: letters stay small, pictures stay whole.
    const int f = std::max(1, static_cast<int>(std::lround(img.w / 850.0)));
    const int w = img.w / f, h = img.h / f;
    if (w < 100 || h < 100) return {};
    std::vector<uint8_t> px(static_cast<size_t>(w) * static_cast<size_t>(h));
    std::array<size_t, 32> hist{};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int s = 0;
            for (int b = 0; b < f; ++b) for (int a = 0; a < f; ++a) s += img.px[static_cast<size_t>(y * f + b) * static_cast<size_t>(img.w) + static_cast<size_t>(x * f + a)];
            const auto v = static_cast<uint8_t>(s / (f * f));
            px[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = v;
            ++hist[v >> 3];
        }
    const int paper = static_cast<int>(std::max_element(hist.begin(), hist.end()) - hist.begin()) * 8 + 4;
    auto ink = [&](int x, int y) { return std::abs(static_cast<int>(px[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)]) - paper) > 40; };

    // Connected ink, by runs.
    struct Run { int x0, x1, y; };
    std::vector<Run> runs;
    std::vector<int> par;
    auto root = [&](int v) { while (par[static_cast<size_t>(v)] != v) v = par[static_cast<size_t>(v)] = par[static_cast<size_t>(par[static_cast<size_t>(v)])]; return v; };
    size_t above = 0, row = 0;
    for (int y = 0; y < h; ++y) {
        const size_t start = runs.size();
        for (int x = 0; x < w;) {
            if (!ink(x, y)) { ++x; continue; }
            int e = x;
            while (e < w && ink(e, y)) ++e;
            runs.push_back({x, e, y});
            par.push_back(static_cast<int>(par.size()));
            x = e;
        }
        size_t a = above;
        for (size_t k = start; k < runs.size(); ++k) {
            while (a < row && runs[a].x1 < runs[k].x0) ++a;
            for (size_t m = a; m < row && runs[m].x0 <= runs[k].x1; ++m) par[static_cast<size_t>(root(static_cast<int>(k)))] = root(static_cast<int>(m));
        }
        above = start, row = runs.size();
    }
    struct Part { PictureBox b; float n; };
    std::vector<int> slot(runs.size(), -1);
    std::vector<Part> all;
    for (size_t k = 0; k < runs.size(); ++k) {
        const auto r = static_cast<size_t>(root(static_cast<int>(k)));
        const PictureBox b{static_cast<float>(runs[k].x0), static_cast<float>(runs[k].y), static_cast<float>(runs[k].x1), static_cast<float>(runs[k].y + 1)};
        if (slot[r] < 0) { slot[r] = static_cast<int>(all.size()); all.push_back({b, 0.f}); }
        Part& p = all[static_cast<size_t>(slot[r])];
        p.b = {std::min(p.b.x0, b.x0), std::min(p.b.y0, b.y0), std::max(p.b.x1, b.x1), std::max(p.b.y1, b.y1)};
        p.n += b.x1 - b.x0;
    }
    const float W = static_cast<float>(w), H = static_cast<float>(h), s = 1.f / static_cast<float>(f);
    auto scaled = [&](const std::vector<PictureBox>& v) { std::vector<PictureBox> o; for (const auto& b : v) o.push_back({b.x0 * s, b.y0 * s, b.x1 * s, b.y1 * s}); return o; };
    const auto lines = scaled(text), grids = scaled(tables);
    auto covered = [&](const PictureBox& b, const std::vector<PictureBox>& by) { float c = 0.f; for (const auto& t : by) c += shared(b, t); return c / area(b); };

    std::vector<PictureBox> bars;
    std::vector<Part> p;
    for (const auto& q : all) {
        const float bw = q.b.x1 - q.b.x0, bh = q.b.y1 - q.b.y0, fill = q.n / area(q.b);
        if (covered(q.b, grids) > 0.5f) continue;
        if (std::min(bw, bh) >= 4.f && std::max(bw, bh) >= 8.f && std::min(bw, bh) < 0.12f * W && fill > 0.93f && covered(q.b, lines) < 0.5f) bars.push_back({q.b.x0, q.b.y0, q.b.x1, q.b.y1, true});
        if (std::min(bw, bh) < 0.02f * W || std::max(bw, bh) < 0.03f * W) continue;
        if (area(q.b) > 0.9f * W * H) continue;              // the frame or the shadow of the whole page
        if (covered(q.b, lines) > (fill > 0.35f ? 0.3f : 0.12f)) continue;  // letters, or a box around text
        p.push_back(q);
    }
    if (p.size() > 600) return {};
    for (bool again = true; again;) {  // pieces of one picture lie in each other's boxes
        again = false;
        for (size_t i = 0; i < p.size(); ++i)
            for (size_t j = i + 1; j < p.size();) {
                if (shared(p[i].b, p[j].b) < 0.1f * std::min(area(p[i].b), area(p[j].b))) { ++j; continue; }
                p[i].b = {std::min(p[i].b.x0, p[j].b.x0), std::min(p[i].b.y0, p[j].b.y0), std::max(p[i].b.x1, p[j].b.x1), std::max(p[i].b.y1, p[j].b.y1)};
                p[i].n += p[j].n;
                p[j] = p.back(), p.pop_back();
                again = true;
            }
    }
    // Photographs that touch at a corner or by a shadow: cut where a whole row or column is nearly white.
    for (size_t i = 0; i < p.size() && p.size() < 600; ++i) {
        const float whole = p[i].n / area(p[i].b);
        if (whole < 0.35f || covered(p[i].b, lines) > 0.3f || area(p[i].b) > 0.9f * W * H) continue;
        for (bool cut = true; cut;) {
            cut = false;
            const PictureBox b = p[i].b;
            const int x0 = static_cast<int>(b.x0), x1 = static_cast<int>(b.x1), y0 = static_cast<int>(b.y0), y1 = static_cast<int>(b.y1);
            for (int across = 0; across < 2 && !cut; ++across) {
                const int from = across ? x0 : y0, to = across ? x1 : y1, least = static_cast<int>(0.06f * W);
                int at = -1;
                float lowest = 0.1f;
                for (int k = from + least; k < to - least; ++k) {
                    int n = 0;
                    if (across) for (int y = y0; y < y1; ++y) n += ink(k, y);
                    else for (int x = x0; x < x1; ++x) n += ink(x, k);
                    const float share = static_cast<float>(n) / static_cast<float>(across ? y1 - y0 : x1 - x0);
                    if (share < lowest) lowest = share, at = k;
                }
                if (at < 0) continue;
                // Both sides shrink to their own ink.
                auto fit = [&](int a0, int b0, int a1, int b1) {
                    PictureBox r{1e9f, 1e9f, 0.f, 0.f};
                    float n = 0.f;
                    for (int y = b0; y < b1; ++y) {
                        int c = 0, l = a1, h2 = a0;
                        for (int x = a0; x < a1; ++x) if (ink(x, y)) ++c, l = std::min(l, x), h2 = std::max(h2, x + 1);
                        if (c * 20 < a1 - a0) continue;
                        n += static_cast<float>(c);
                        r = {std::min(r.x0, static_cast<float>(l)), std::min(r.y0, static_cast<float>(y)), std::max(r.x1, static_cast<float>(h2)), std::max(r.y1, static_cast<float>(y + 1))};
                    }
                    return Part{r, n};
                };
                const Part u = across ? fit(x0, y0, at, y1) : fit(x0, y0, x1, at), v = across ? fit(at + 1, y0, x1, y1) : fit(x0, at + 1, x1, y1);
                if (u.n <= 0.f || v.n <= 0.f) continue;
                p[i] = u;
                p.push_back(v);
                cut = true;
            }
        }
    }
    const float back = static_cast<float>(f);
    std::vector<PictureBox> out;
    for (const auto& q : p) {
        const float bw = q.b.x1 - q.b.x0, bh = q.b.y1 - q.b.y0, fill = q.n / area(q.b);
        if (std::min(bw, bh) < 0.025f * W || area(q.b) < 0.0012f * W * H || fill < 0.02f || area(q.b) > 0.9f * W * H) continue;
        if (covered(q.b, lines) > (fill > 0.35f ? 0.3f : 0.12f) || std::max(bw, bh) > 15.f * std::min(bw, bh)) continue;
        out.push_back({q.b.x0 * back, q.b.y0 * back, q.b.x1 * back, q.b.y1 * back, false, fill > 0.5f});
    }
    for (auto& b : bars) out.push_back({b.x0 * back, b.y0 * back, b.x1 * back, b.y1 * back, true});
    return out;
}

}  // namespace binnocr
