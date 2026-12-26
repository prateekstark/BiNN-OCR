#include "vision/label_read.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>

#include "core/parallel.h"

namespace binnocr {
namespace {

// Letters of one word; centre line from (cx, cy) along (dx, dy).
struct Group { std::vector<int> s; float cx = 0, cy = 0, dx = 1, dy = 0, a0 = 0, a1 = 0, h = 0; };

float percentile(std::vector<float> v, float q) {
    if (v.empty()) return 0.f;
    const auto k = static_cast<size_t>(q * static_cast<float>(v.size() - 1));
    std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
    return v[k];
}

void measure(Group& g, const std::vector<LetterShape>& s) {
    // Height of the letters across the direction, from their upright boxes.
    const float c = std::abs(g.dx), n = std::abs(g.dy);
    std::vector<float> h, across;
    for (int k : g.s) {
        const auto& q = s[static_cast<size_t>(k)];
        h.push_back(std::max((q.y1 - q.y0) / (c + 0.6f * n), (q.x1 - q.x0) / (n + 0.6f * c) * (n > 0.3f ? 1.f : 0.f)));
        across.push_back(-0.5f * (q.x0 + q.x1) * g.dy + 0.5f * (q.y0 + q.y1) * g.dx);
    }
    g.h = percentile(h, 0.8f);
    float lo = 1e9f, hi = -1e9f, sx = 0, sy = 0;
    for (int k : g.s) { const auto& q = s[static_cast<size_t>(k)]; sx += 0.5f * (q.x0 + q.x1), sy += 0.5f * (q.y0 + q.y1); }
    g.cx = sx / static_cast<float>(g.s.size()), g.cy = sy / static_cast<float>(g.s.size());
    if (n < 0.1f) {  // level: the real box
        float y0 = 1e9f, y1 = -1e9f;
        for (int k : g.s) { const auto& q = s[static_cast<size_t>(k)]; lo = std::min(lo, q.x0), hi = std::max(hi, q.x1), y0 = std::min(y0, q.y0), y1 = std::max(y1, q.y1); }
        g.cy = 0.5f * (y0 + y1), g.h = y1 - y0;
        g.a0 = lo - g.cx, g.a1 = hi - g.cx;
        return;
    }
    const float mid = percentile(across, 0.5f), now = -g.cx * g.dy + g.cy * g.dx;
    g.cx += -g.dy * (mid - now), g.cy += g.dx * (mid - now);
    for (int k : g.s) {
        const auto& q = s[static_cast<size_t>(k)];
        const float at = (0.5f * (q.x0 + q.x1) - g.cx) * g.dx + (0.5f * (q.y0 + q.y1) - g.cy) * g.dy;
        lo = std::min(lo, at), hi = std::max(hi, at);
    }
    g.a0 = lo - 0.35f * g.h, g.a1 = hi + 0.35f * g.h;
}

}  // namespace

std::vector<ReadLabel> read_drawn_labels(const std::vector<LetterShape>& s, const GrayImage& img, float scale, const Recognizer& rec, int threads) {
    std::vector<ReadLabel> out;
    if (s.size() < 10 || s.size() > 8000) return out;
    std::vector<int> par(s.size());
    std::iota(par.begin(), par.end(), 0);
    auto root = [&](int v) { while (par[static_cast<size_t>(v)] != v) v = par[static_cast<size_t>(v)] = par[static_cast<size_t>(par[static_cast<size_t>(v)])]; return v; };
    std::vector<int> by(s.size());
    std::iota(by.begin(), by.end(), 0);
    std::sort(by.begin(), by.end(), [&](int a, int b) { return s[static_cast<size_t>(a)].x0 < s[static_cast<size_t>(b)].x0; });
    const auto size_of = [](const LetterShape& q) { return std::max(q.x1 - q.x0, q.y1 - q.y0); };
    // The angle of tilted labels: where the nearest letters of the letters stand, apart from beside them.
    std::vector<float> near(s.size(), 1e9f), way(s.size(), 0.f);
    for (size_t i = 0; i < by.size(); ++i) {
        const auto& a = s[static_cast<size_t>(by[i])];
        if (size_of(a) < 2.4f) continue;
        for (size_t j = i + 1; j < by.size(); ++j) {
            const auto& b = s[static_cast<size_t>(by[j])];
            if (b.x0 > a.x1 + 14.f) break;
            if (a.rgb != b.rgb || size_of(b) < 2.4f) continue;
            const float dx = 0.5f * (b.x0 + b.x1 - a.x0 - a.x1), dy = 0.5f * (b.y0 + b.y1 - a.y0 - a.y1), d = std::hypot(dx, dy);
            if (d < 0.35f * size_of(a) || d > 1.2f * std::max(size_of(a), size_of(b)) || (b.x1 < a.x1 + 0.1f && b.y0 > a.y0 - 0.1f && b.y1 < a.y1 + 0.1f)) continue;
            const float t = dx < 0 ? std::atan2(-dy, -dx) : std::atan2(dy, dx);  // -90..90 degrees
            if (d < near[static_cast<size_t>(by[i])]) near[static_cast<size_t>(by[i])] = d, way[static_cast<size_t>(by[i])] = t;
            if (d < near[static_cast<size_t>(by[j])]) near[static_cast<size_t>(by[j])] = d, way[static_cast<size_t>(by[j])] = t;
        }
    }
    float tilt = 0.f;
    {
        std::vector<int> bin(36, 0);
        int all = 0;
        for (size_t k = 0; k < s.size(); ++k) if (near[k] < 1e8f) ++all, ++bin[static_cast<size_t>(std::clamp((way[k] + 1.5708f) / 0.08727f, 0.f, 35.f))];
        int best = 0;
        size_t at = 0;
        for (size_t b = 0; b < 36; ++b) {
            if (b >= 14 && b <= 21) continue;  // level, within 20 degrees
            const int n = bin[b] + bin[(b + 1) % 36] + bin[(b + 35) % 36];  // straight up and straight down are one direction
            if (n > best) best = n, at = b;
        }
        if (best >= 8 && best * 8 >= all) {
            std::vector<float> v;
            for (size_t k = 0; k < s.size(); ++k) {
                if (near[k] > 1e8f) continue;
                float d = way[k] - (static_cast<float>(at) * 0.08727f + 0.0436f - 1.5708f);
                if (d > 1.5708f) d -= 3.14159f; else if (d < -1.5708f) d += 3.14159f;
                if (std::abs(d) < 0.14f) v.push_back(d);
            }
            tilt = static_cast<float>(at) * 0.08727f + 0.0436f - 1.5708f + percentile(v, 0.5f);
            if (std::abs(tilt) > 1.45f) tilt = -1.5708f;  // upright text runs upwards
        }
    }
    const float tx = std::cos(tilt), ty = std::sin(tilt);
    std::vector<char> tilted(s.size(), 0);
    std::vector<std::pair<int, int>> level_pairs, inner;
    for (size_t i = 0; i < by.size(); ++i)
        for (size_t j = i + 1; j < by.size(); ++j) {
            const auto &a = s[static_cast<size_t>(by[i])], &b = s[static_cast<size_t>(by[j])];
            if (b.x0 > a.x1 + 14.f) break;
            if (a.rgb != b.rgb) continue;
            const float S = std::max({size_of(a), size_of(b), 2.4f}), least = std::min(size_of(a), size_of(b));
            const float dx = 0.5f * (b.x0 + b.x1 - a.x0 - a.x1), dy = 0.5f * (b.y0 + b.y1 - a.y0 - a.y1);
            if (b.x0 > a.x0 - 0.1f && b.x1 < a.x1 + 0.1f && b.y0 > a.y0 - 0.1f && b.y1 < a.y1 + 0.1f) { inner.push_back({by[i], by[j]}); continue; }  // the hole of an o
            if (tilt != 0.f && least > 0.45f * S) {
                const float along = std::abs(dx * tx + dy * ty), off = std::abs(-dx * ty + dy * tx);
                if (off < 0.26f * S && along < 1.25f * S && along > 0.2f * S) { tilted[static_cast<size_t>(by[i])] = tilted[static_cast<size_t>(by[j])] = 1; par[static_cast<size_t>(root(by[j]))] = root(by[i]); continue; }
            }
            const float over = std::min(a.y1, b.y1) - std::max(a.y0, b.y0), low = std::min(a.y1 - a.y0, b.y1 - b.y0);
            if (b.x0 - a.x1 < 0.22f * S + 0.15f && over > 0.72f * low) level_pairs.push_back({by[i], by[j]});
        }
    for (const auto& [a, b] : inner) par[static_cast<size_t>(root(b))] = root(a);
    for (const auto& [a, b] : level_pairs) if (!tilted[static_cast<size_t>(a)] && !tilted[static_cast<size_t>(b)]) par[static_cast<size_t>(root(b))] = root(a);
    // Dots, accents, commas and the pieces of a letter go to the nearest word.
    for (size_t k = 0; k < s.size(); ++k) {
        const auto& q = s[k];
        if (root(static_cast<int>(k)) != static_cast<int>(k) || tilted[k]) continue;
        int best = -1;
        float bd = 0.f;
        for (size_t m = 0; m < s.size(); ++m) {
            const auto& o = s[m];
            if (m == k || o.rgb != q.rgb || size_of(q) > 0.55f * size_of(o) || size_of(o) < 2.4f) continue;
            const float gx = std::max({0.f, o.x0 - q.x1, q.x0 - o.x1}), gy = std::max({0.f, o.y0 - q.y1, q.y0 - o.y1}), d = gx + gy;
            if (d < 0.3f * size_of(o) && (best < 0 || d < bd)) bd = d, best = static_cast<int>(m);
        }
        if (best >= 0) par[k] = root(best);
    }
    std::vector<int> slot(s.size(), -1);
    std::vector<Group> g;
    for (size_t k = 0; k < s.size(); ++k) {
        const auto r = static_cast<size_t>(root(static_cast<int>(k)));
        if (slot[r] < 0) slot[r] = static_cast<int>(g.size()), g.emplace_back();
        Group& q = g[static_cast<size_t>(slot[r])];
        q.s.push_back(static_cast<int>(k));
        if (tilted[k]) q.dx = tx, q.dy = ty;
    }
    if (g.size() > 1500) return out;
    for (auto& q : g) measure(q, s);
    // Words of one label stand in line.
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < g.size(); ++i)
            for (size_t j = 0; j < g.size(); ++j) {
                if (i == j) continue;
                Group &a = g[i], &b = g[j];
                if (std::abs(a.dy - b.dy) > 0.01f || s[static_cast<size_t>(a.s[0])].rgb != s[static_cast<size_t>(b.s[0])].rgb) continue;
                const float ex = b.cx - a.cx, ey = b.cy - a.cy, along = ex * a.dx + ey * a.dy, off = std::abs(-ex * a.dy + ey * a.dx), h = std::max(a.h, b.h);
                const float gap = along + b.a0 - a.a1;
                if (along <= 0 || off > 0.4f * h || gap > (std::abs(a.dy) < 0.1f ? 0.55f : 0.75f) * h || gap < -0.5f * h) continue;
                a.s.insert(a.s.end(), b.s.begin(), b.s.end());
                measure(a, s);
                g[j] = g.back(), g.pop_back();
                more = true;
                if (i >= g.size()) break;
                j = static_cast<size_t>(-1);
            }
    }
    // The tick mark of an axis at the end of a level name.
    for (auto& q : g) {
        if (std::abs(q.dy) > 0.1f || q.s.size() < 4) continue;
        const auto last = std::max_element(q.s.begin(), q.s.end(), [&](int a, int b) { return s[static_cast<size_t>(a)].x1 < s[static_cast<size_t>(b)].x1; });
        const auto& t = s[static_cast<size_t>(*last)];
        if (t.y1 - t.y0 < 0.22f * q.h && t.x1 - t.x0 > 2.f * (t.y1 - t.y0)) q.s.erase(last), measure(q, s);
    }
    std::erase_if(g, [&](const Group& q) {
        const bool solid = std::all_of(q.s.begin(), q.s.end(), [&](int k) { return s[static_cast<size_t>(k)].box; });
        return q.h < 2.2f || q.h > 16.f || (solid && q.s.size() < 3);
    });
    std::vector<ReadLabel> all(g.size());
    parallel_for(static_cast<int>(g.size()), threads, [&](int k) {
        const Group& q = g[static_cast<size_t>(k)];
        const bool level = std::abs(q.dy) < 0.1f;
        // A narrow cut keeps the neighbours out, a wide one never clips a letter: the surer reading counts.
        RecResult r;
        for (float reach : {0.68f, 0.75f}) {
            if (level && reach > 0.7f) break;
            const float pad = 0.18f * q.h + 0.4f, side = level ? 0.1f * q.h + 0.3f : pad, half = (level ? 0.5f : reach) * q.h + pad;
            const int w = std::max(8, static_cast<int>((q.a1 - q.a0 + 2 * side) * scale)), h = std::max(8, static_cast<int>(2 * half * scale));
            std::vector<uint8_t> px(static_cast<size_t>(w) * static_cast<size_t>(h), 255);
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    const float al = q.a0 - side + (static_cast<float>(x) + 0.5f) / scale, ac = -half + (static_cast<float>(y) + 0.5f) / scale;
                    const float ux = q.cx + al * q.dx - ac * q.dy, uy = q.cy + al * q.dy + ac * q.dx;
                    // Names under a chart stand so close that the next ones reach into the cut: only what lies in the boxes of these letters counts.
                    if (!level && (std::abs(ac) > (reach + 0.05f) * q.h - (reach < 0.7f ? 0.1f * q.h : 0.f) || std::none_of(q.s.begin(), q.s.end(), [&](int m) { const auto& b = s[static_cast<size_t>(m)]; return ux > b.x0 - 0.35f && ux < b.x1 + 0.35f && uy > b.y0 - 0.35f && uy < b.y1 + 0.35f; }))) continue;
                    const float ix = ux * scale - 0.5f, iy = uy * scale - 0.5f;
                    const int x0 = static_cast<int>(std::floor(ix)), y0 = static_cast<int>(std::floor(iy));
                    if (x0 < 0 || y0 < 0 || x0 + 1 >= img.w || y0 + 1 >= img.h) continue;
                    const float fx = ix - static_cast<float>(x0), fy = iy - static_cast<float>(y0);
                    const uint8_t* p = img.px.data() + static_cast<size_t>(y0) * static_cast<size_t>(img.w) + x0;
                    px[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = static_cast<uint8_t>(
                        (1 - fy) * ((1 - fx) * p[0] + fx * p[1]) + fy * ((1 - fx) * p[img.w] + fx * p[img.w + 1]) + 0.5f);
                }
            // Pale letters are made as dark as printed ones.
            const auto [dark, light] = std::minmax_element(px.begin(), px.end());
            if (const int lo = *dark, hi = *light; lo > 40 && hi - lo > 40) for (auto& v : px) { const int u = (v - lo) * 255 / (hi - lo); v = static_cast<uint8_t>(u * u / 255); }  // thin strokes most of all
            auto t = rec.recognize(px.data(), w, h, "en");
            if (reach < 0.7f || t.confidence > r.confidence + 0.01f) r = std::move(t);
        }
        ReadLabel l{q.cx + q.a0, q.cy - 0.5f * q.h, q.cx + q.a1, q.cy + 0.5f * q.h, 0, 0, level, r.text, r.confidence};
        const float end = q.dy < 0 ? q.a1 : q.a0;
        l.x = q.cx + end * q.dx, l.y = q.cy + end * q.dy;
        all[static_cast<size_t>(k)] = std::move(l);
    });
    for (size_t k = 0; k < all.size(); ++k) {
        auto& l = all[k];
        while (!l.text.empty() && l.text.back() == ' ') l.text.pop_back();
        while (!l.text.empty() && l.text.front() == ' ') l.text.erase(l.text.begin());
        if (l.text.empty() || l.confidence < 0.6f) continue;
        // A single shape is a mark of the drawing unless it is a digit.
        if (g[k].s.size() == 1 && !(l.text.size() == 1 && std::isdigit(static_cast<unsigned char>(l.text[0])))) continue;
        out.push_back(std::move(l));
    }
    return out;
}

std::vector<LetterShape> letter_shapes(const GrayImage& img, float scale) {
    std::vector<LetterShape> out;
    const auto W = static_cast<size_t>(img.w);
    std::vector<char> seen(img.px.size(), 0);
    std::vector<size_t> todo;
    for (size_t k = 0; k < img.px.size(); ++k) {
        if (seen[k] || img.px[k] > 150) continue;
        int x0 = img.w, y0 = img.h, x1 = 0, y1 = 0;
        size_t n = 0;
        seen[k] = 1, todo.assign(1, k);
        while (!todo.empty()) {
            const size_t q = todo.back();
            todo.pop_back(), ++n;
            const int x = static_cast<int>(q % W), y = static_cast<int>(q / W);
            x0 = std::min(x0, x), x1 = std::max(x1, x + 1), y0 = std::min(y0, y), y1 = std::max(y1, y + 1);
            for (int b = std::max(0, y - 1); b <= std::min(img.h - 1, y + 1); ++b)
                for (int a = std::max(0, x - 1); a <= std::min(img.w - 1, x + 1); ++a)
                    if (const size_t to = static_cast<size_t>(b) * W + static_cast<size_t>(a); !seen[to] && img.px[to] <= 150) seen[to] = 1, todo.push_back(to);
        }
        const float w = static_cast<float>(x1 - x0) / scale, h = static_cast<float>(y1 - y0) / scale;
        if (n < 4 || w > 45.f || h > 45.f || std::min(w, h) > 13.f) continue;
        const bool box = n * 100 > static_cast<size_t>(x1 - x0) * static_cast<size_t>(y1 - y0) * 95;
        if (box && std::max(w, h) > 9.f) continue;  // a rule or a bar
        out.push_back({static_cast<float>(x0) / scale, static_cast<float>(y0) / scale, static_cast<float>(x1) / scale, static_cast<float>(y1) / scale, 0, box});
    }
    return out;
}

}  // namespace binnocr
