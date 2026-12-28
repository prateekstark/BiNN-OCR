#include "vision/photo.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/parallel.h"

namespace binnocr {
namespace {

struct Small {  // the page at about 400 pixels on its long side
    int w = 0, h = 0, scale = 1;
    std::vector<float> px;
    float at(int x, int y) const { return px[static_cast<size_t>(y) * w + x]; }
};

Small shrink(const GrayImage& img) {
    Small s;
    s.scale = std::max(1, std::max(img.w, img.h) / 400);
    s.w = img.w / s.scale, s.h = img.h / s.scale;
    s.px.resize(static_cast<size_t>(s.w) * s.h);
    for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x) {
            int sum = 0;
            for (int j = 0; j < s.scale; ++j) {
                const uint8_t* p = img.px.data() + static_cast<size_t>(y * s.scale + j) * img.w + x * s.scale;
                for (int i = 0; i < s.scale; ++i) sum += p[i];
            }
            s.px[static_cast<size_t>(y) * s.w + x] = static_cast<float>(sum) / static_cast<float>(s.scale * s.scale);
        }
    return s;
}

// Position of an edge along its side: d = a + b t + c t (1 - t), t from 0 to 1 along the side, d the distance from it.
struct Edge {
    float a = 0, b = 0, c = 0, share = 0;
    float at(float t) const { return a + b * t + c * t * (1.f - t); }
};

bool solve3(std::array<std::array<double, 4>, 3> m, float* out) {
    for (int i = 0; i < 3; ++i) {
        int p = i;
        for (int r = i + 1; r < 3; ++r) if (std::abs(m[r][i]) > std::abs(m[p][i])) p = r;
        if (std::abs(m[p][i]) < 1e-9) return false;
        std::swap(m[i], m[p]);
        for (int r = 0; r < 3; ++r) {
            if (r == i) continue;
            const double f = m[r][i] / m[i][i];
            for (int k = i; k < 4; ++k) m[r][k] -= f * m[i][k];
        }
    }
    for (int i = 0; i < 3; ++i) out[i] = static_cast<float>(m[i][3] / m[i][i]);
    return true;
}

// The sheet's edge on one side (0 left, 1 right, 2 top, 3 bottom) between t0 and t1: the curve on which most rows step from
// dark to light. The share of these rows says how sure it is.
Edge find_edge(const Small& s, int side, float t0, float t1) {
    const bool upright = side < 2;
    const int n = upright ? s.h : s.w, depth = upright ? s.w : s.h;
    auto px = [&](int d, int i) {
        const int k = side & 1 ? depth - 1 - d : d;
        return upright ? s.at(k, i) : s.at(i, k);
    };
    struct Step { float t, d, g; };
    std::vector<std::vector<Step>> rows;
    const int reach = depth * 9 / 20;
    const int first = std::max(1, static_cast<int>(t0 * static_cast<float>(n))), last = std::min(n - 2, static_cast<int>(t1 * static_cast<float>(n)));
    Edge best;
    if (last - first < n / 6) return best;
    std::vector<float> line(static_cast<size_t>(reach) + 6), g(static_cast<size_t>(reach));
    for (int i = first; i <= last; ++i) {
        for (int d = 0; d < reach + 5 && d < depth; ++d) line[static_cast<size_t>(d)] = (px(d, i - 1) + px(d, i) + px(d, i + 1)) / 3.f;
        std::fill(g.begin(), g.end(), 0.f);
        for (int d = 4; d + 4 < reach; ++d) {
            const float* q = line.data() + d;
            const float out = (q[-2] + q[-3] + q[-4]) / 3.f, in = (q[1] + q[2] + q[3]) / 3.f;
            g[static_cast<size_t>(d)] = in > out + 0.05f * in && in > 24.f ? (in - out) / in : 0.f;
        }
        std::vector<Step> v;
        for (int d = 5; d + 5 < reach; ++d) {
            const float q = g[static_cast<size_t>(d)];
            if (q > 0.f && q >= g[static_cast<size_t>(d - 1)] && q > g[static_cast<size_t>(d + 1)]) v.push_back({static_cast<float>(i) / static_cast<float>(n), static_cast<float>(d), q});
        }
        // The strongest steps, and the outermost ones: dark print on the sheet can outdo its edge.
        if (v.size() > 7) {
            std::sort(v.begin() + 2, v.end(), [](const Step& a, const Step& b) { return a.g > b.g; });
            v.resize(7);
        }
        rows.push_back(std::move(v));
    }
    unsigned seed = 7;
    auto next = [&](size_t m) { seed = seed * 1103515245u + 12345u; return static_cast<size_t>((seed >> 8) % m); };
    auto count = [&](const Edge& e, float tol, std::vector<Step>* in, float* force) {
        int hits = 0;
        float sum = 0.f;
        for (const auto& r : rows) {
            const Step* near = nullptr;
            for (const auto& p : r) if (std::abs(p.d - e.at(p.t)) <= tol && (!near || p.g > near->g)) near = &p;
            if (!near) continue;
            ++hits, sum += std::min(near->g, 0.3f);
            if (in) in->push_back(*near);
        }
        if (force) *force = sum / static_cast<float>(rows.size());
        return static_cast<float>(hits) / static_cast<float>(rows.size());
    };
    float best_score = 0.f;
    const size_t gap = rows.size() / 6;
    for (int trial = 0; trial < 1500; ++trial) {
        std::array<size_t, 3> at = {next(rows.size()), next(rows.size()), next(rows.size())};
        std::sort(at.begin(), at.end());
        if (at[1] - at[0] < gap || at[2] - at[1] < gap) continue;
        std::array<std::array<double, 4>, 3> m{};
        bool ok = true;
        for (size_t k = 0; k < 3 && ok; ++k) {
            const auto& r = rows[at[k]];
            if (r.empty()) { ok = false; break; }
            const Step& p = r[next(std::min<size_t>(r.size(), trial % 2 ? 2 : 7))];
            m[k] = {1.0, p.t, static_cast<double>(p.t) * (1.0 - p.t), p.d};
        }
        float q[3];
        if (!ok || !solve3(m, q)) continue;
        Edge e{q[0], q[1], q[2], 0.f};
        if (std::abs(e.b) > 0.5f * static_cast<float>(n) || std::abs(e.c) > 0.30f * static_cast<float>(n)) continue;
        float force = 0.f;
        e.share = count(e, 1.6f, nullptr, &force);
        // Of two good curves the clearer, the straighter and the outer one.
        const float score = e.share + force - 0.2f * e.at(0.5f * (t0 + t1)) / static_cast<float>(reach) - 0.4f * std::abs(e.c) / static_cast<float>(n);
        if (score > best_score) best = e, best_score = score;
    }
    if (best.share < 0.25f) return best;
    // Least squares on the points of the best curve.
    for (int round = 0; round < 2; ++round) {
        std::vector<Step> in;
        count(best, 2.f, &in, nullptr);
        std::array<std::array<double, 4>, 3> m{};
        for (const auto& p : in) {
            const double f[4] = {1.0, p.t, static_cast<double>(p.t) * (1.0 - p.t), p.d};
            for (size_t r = 0; r < 3; ++r) for (size_t c = 0; c < 4; ++c) m[r][c] += f[r] * f[c];
        }
        float q[3];
        if (!solve3(m, q)) break;
        const Edge e{q[0], q[1], q[2], 0.f};
        const float share = count(e, 1.6f, nullptr, nullptr);
        if (share < best.share) break;
        best = e, best.share = share;
    }
    return best;
}

struct P2 { float x = 0, y = 0; };

// Homography from the unit square to four corners (top left, top right, bottom right, bottom left).
std::array<float, 8> square_to(const std::array<P2, 4>& c) {
    const float dx1 = c[1].x - c[2].x, dx2 = c[3].x - c[2].x, sx = c[0].x - c[1].x + c[2].x - c[3].x;
    const float dy1 = c[1].y - c[2].y, dy2 = c[3].y - c[2].y, sy = c[0].y - c[1].y + c[2].y - c[3].y;
    const float det = dx1 * dy2 - dx2 * dy1;
    const float g = std::abs(det) < 1e-6f ? 0.f : (sx * dy2 - dx2 * sy) / det, h = std::abs(det) < 1e-6f ? 0.f : (dx1 * sy - sx * dy1) / det;
    return {c[1].x - c[0].x + g * c[1].x, c[3].x - c[0].x + h * c[3].x, c[0].x, c[1].y - c[0].y + g * c[1].y, c[3].y - c[0].y + h * c[3].y, c[0].y, g, h};
}

P2 project(const std::array<float, 8>& m, float u, float v) {
    const float w = m[6] * u + m[7] * v + 1.f;
    return {(m[0] * u + m[1] * v + m[2]) / w, (m[3] * u + m[4] * v + m[5]) / w};
}

float percentile(std::vector<float> v, float q) {
    if (v.empty()) return 0.f;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * static_cast<float>(v.size())));
    std::nth_element(v.begin(), v.begin() + static_cast<long>(k), v.end());
    return v[k];
}

}  // namespace

bool straighten_sheet(GrayImage& img, int threads) {
    if (img.w < 600 || img.h < 600) return false;
    const Small s = shrink(img);
    const auto sw = static_cast<float>(s.w), sh = static_cast<float>(s.h);
    std::array<Edge, 4> e;
    // A point on an edge, in small-image coordinates; t runs left to right or top to bottom.
    auto on = [&](int side, float t) -> P2 {
        const float d = e[static_cast<size_t>(side)].at(t) - 0.5f;  // the step shows between one pixel before and one behind the edge
        if (side == 0) return {d, t * sh};
        if (side == 1) return {sw - d, t * sh};
        if (side == 2) return {t * sw, d};
        return {t * sw, sh - d};
    };
    auto corner = [&](int across, int down) {  // where a left or right edge meets a top or bottom edge
        P2 p{down == 0 ? 0.f : sw, across == 2 ? 0.f : sh};
        for (int i = 0; i < 12; ++i) {
            p.x = on(down, std::clamp(p.y / sh, -0.2f, 1.2f)).x;
            p.y = on(across, std::clamp(p.x / sw, -0.2f, 1.2f)).y;
        }
        return p;
    };
    auto corners = [&] { return std::array<P2, 4>{corner(2, 0), corner(2, 1), corner(3, 1), corner(3, 0)}; };
    // Outside the edge it must be darker than on the sheet.
    float outside = 0.f, inside = 0.f;
    int n = 0;
    auto stands_out = [&](int k, float t0, float t1) {
        std::vector<float> o, i;
        int goes_on = 0, places = 0;
        for (float t = t0 + 0.06f; t < t1 - 0.06f; t += 0.015f) {
            const P2 p = on(k, t);
            const float ix = k == 0 ? 1.f : k == 1 ? -1.f : 0.f, iy = k == 2 ? 1.f : k == 3 ? -1.f : 0.f;
            for (int r = 2; r <= 9; ++r) {
                const int ox = static_cast<int>(p.x - ix * static_cast<float>(r)), oy = static_cast<int>(p.y - iy * static_cast<float>(r)), jx = static_cast<int>(p.x + ix * static_cast<float>(r)), jy = static_cast<int>(p.y + iy * static_cast<float>(r));
                if (ox >= 0 && oy >= 0 && ox < s.w && oy < s.h) o.push_back(s.at(ox, oy));
                if (jx >= 0 && jy >= 0 && jx < s.w && jy < s.h) i.push_back(s.at(jx, jy));
            }
            // Paper as light as this side of the edge also lies beyond it: the edge of a column or a picture, not of the sheet.
            float here = 0.f, beyond = 0.f;
            for (int r = 2; r < 400; ++r) {
                const int ox = static_cast<int>(p.x - ix * static_cast<float>(r)), oy = static_cast<int>(p.y - iy * static_cast<float>(r)), jx = static_cast<int>(p.x + ix * static_cast<float>(r)), jy = static_cast<int>(p.y + iy * static_cast<float>(r));
                if (r <= 12 && jx >= 0 && jy >= 0 && jx < s.w && jy < s.h) here = std::max(here, s.at(jx, jy));
                if (ox < 0 || oy < 0 || ox >= s.w || oy >= s.h) { if (r > 12) break; continue; }
                beyond = std::max(beyond, s.at(ox, oy));
            }
            ++places, goes_on += beyond > 0.97f * here;
        }
        if (goes_on * 2 > places) return false;
        if (o.size() < 40 || i.size() < 40) return false;
        const float a = percentile(o, 0.7f), b = percentile(i, 0.6f);
        if (a > 0.94f * b) return false;
        outside += a, inside += b, ++n;
        return true;
    };
    std::array<std::array<float, 2>, 4> range;
    range.fill({0.06f, 0.94f});
    int found = 0;
    float weakest = 1.f;
    for (int round = 0; round < 3; ++round) {
        found = 0, n = 0, outside = inside = 0.f, weakest = 1.f;
        std::array<bool, 4> have{};
        for (int k = 0; k < 4; ++k) {
            const auto [t0, t1] = range[static_cast<size_t>(k)];
            e[static_cast<size_t>(k)] = find_edge(s, k, t0, t1);
            const float share = e[static_cast<size_t>(k)].share;
            have[static_cast<size_t>(k)] = share >= (round == 0 ? 0.3f : 0.55f) && stands_out(k, t0, t1);
            if (have[static_cast<size_t>(k)]) ++found, weakest = std::min(weakest, share);
        }
        if (found < 2) return false;
        // Sides on which the sheet runs out of the picture: parallel to the opposite side, or square to the others.
        for (int k = 0; k < 4; ++k) {
            const auto i = static_cast<size_t>(k), other = static_cast<size_t>(k ^ 1);
            if (have[i]) continue;
            float b = 0.f;
            if (have[other]) b = -e[other].b;
            else {
                const int x = k < 2 ? 2 : 0;  // the sides that cross this one
                float tilt = 0.f;
                for (int j = x; j < x + 2; ++j) if (have[static_cast<size_t>(j)]) tilt += (j & 1 ? -1.f : 1.f) * e[static_cast<size_t>(j)].b / (k < 2 ? sw : sh) / static_cast<float>(static_cast<int>(have[static_cast<size_t>(x)]) + static_cast<int>(have[static_cast<size_t>(x) + 1]));
                b = -tilt * (k < 2 ? sh : sw) * (k & 1 ? -1.f : 1.f);
            }
            e[i] = Edge{-std::max(0.f, b), b, 0.f, 0.f};
        }
        // Each side again, only as far as the sheet goes.
        const auto c = corners();
        const std::array<std::array<float, 2>, 4> now = {{{c[0].y / sh, c[3].y / sh}, {c[1].y / sh, c[2].y / sh}, {c[0].x / sw, c[1].x / sw}, {c[3].x / sw, c[2].x / sw}}};
        for (size_t k = 0; k < 4; ++k) {
            const float pad = 0.03f * (now[k][1] - now[k][0]);
            range[k] = {std::clamp(now[k][0] + pad, 0.f, 1.f), std::clamp(now[k][1] - pad, 0.f, 1.f)};
        }
    }
    if (found == 2 && weakest < 0.68f) return false;
    const std::array<P2, 4> c = corners();
    float area = 0.f;
    for (size_t i = 0; i < 4; ++i) area += 0.5f * (c[i].x * c[(i + 1) % 4].y - c[(i + 1) % 4].x * c[i].y);
    if (area < 0.2f * sw * sh || area > 1.8f * sw * sh) return false;
    const auto m = square_to(c);
    auto len = [](P2 a, P2 b) { return std::hypot(a.x - b.x, a.y - b.y); };
    const auto scale = static_cast<float>(s.scale);
    const int W = static_cast<int>(scale * std::max(len(c[0], c[1]), len(c[3], c[2]))), H = static_cast<int>(scale * std::max(len(c[0], c[3]), len(c[1], c[2])));
    if (W < 400 || H < 400) return false;
    // How far each edge bends away from the straight side of the quadrangle, spread over the sheet.
    constexpr int kSteps = 64;
    std::array<std::array<float, kSteps + 1>, 4> bend{};
    for (int k = 0; k < 4; ++k)
        for (int i = 0; i <= kSteps; ++i) {
            const float t = static_cast<float>(i) / kSteps;
            const P2 p = k == 0 ? project(m, 0, t) : k == 1 ? project(m, 1, t) : k == 2 ? project(m, t, 0) : project(m, t, 1);
            bend[static_cast<size_t>(k)][static_cast<size_t>(i)] = k < 2 ? on(k, std::clamp(p.y / sh, -0.2f, 1.2f)).x - p.x : on(k, std::clamp(p.x / sw, -0.2f, 1.2f)).y - p.y;
        }
    auto bent = [&](int k, float t) {
        const float f = std::clamp(t, 0.f, 1.f) * kSteps;
        const int i = std::min(kSteps - 1, static_cast<int>(f));
        const auto& b = bend[static_cast<size_t>(k)];
        return b[static_cast<size_t>(i)] + (f - static_cast<float>(i)) * (b[static_cast<size_t>(i) + 1] - b[static_cast<size_t>(i)]);
    };
    GrayImage out;
    out.w = W, out.h = H;
    out.px.assign(static_cast<size_t>(W) * H, 255);
    const int rim = std::max(4, s.scale * 3 / 2);  // the edge itself is a dark line
    parallel_ranges(H, threads, [&](int y0, int y1) {
        std::vector<float> top(static_cast<size_t>(W)), bottom(static_cast<size_t>(W));
        for (int x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
            top[static_cast<size_t>(x)] = bent(2, u), bottom[static_cast<size_t>(x)] = bent(3, u);
        }
        for (int y = std::max(y0, rim); y < std::min(y1, H - rim); ++y) {
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(H), left = bent(0, v), right = bent(1, v);
            for (int x = rim; x < W - rim; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
                P2 p = project(m, u, v);
                p.x += (1.f - u) * left + u * right, p.y += (1.f - v) * top[static_cast<size_t>(x)] + v * bottom[static_cast<size_t>(x)];
                const float fx = p.x * scale - 0.5f, fy = p.y * scale - 0.5f;
                const int ix = static_cast<int>(std::floor(fx)), iy = static_cast<int>(std::floor(fy));
                if (ix < 0 || iy < 0 || ix + 1 >= img.w || iy + 1 >= img.h) continue;
                const float ax = fx - static_cast<float>(ix), ay = fy - static_cast<float>(iy);
                const uint8_t* q = img.px.data() + static_cast<size_t>(iy) * img.w + ix;
                out.px[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>((1.f - ay) * ((1.f - ax) * q[0] + ax * q[1]) + ay * ((1.f - ax) * q[img.w] + ax * q[img.w + 1]) + 0.5f);
            }
        }
    });
    std::fprintf(stderr, "[photo] sheet %dx%d of %dx%d, edges %.2f %.2f %.2f %.2f, around it %.0f, paper %.0f\n", W, H, img.w, img.h, e[0].share, e[1].share, e[2].share, e[3].share, outside / static_cast<float>(n), inside / static_cast<float>(n));
    img = std::move(out);
    return true;
}

bool even_light(GrayImage& img, int threads) {
    const int b = std::max(8, std::max(img.w, img.h) / 150), W = img.w / b, H = img.h / b;
    if (W < 12 || H < 12) return false;
    std::vector<float> paper(static_cast<size_t>(W) * H);
    parallel_ranges(H, threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < W; ++x) {
                std::array<int, 256> hist{};
                for (int j = 0; j < b; ++j) for (int i = 0; i < b; ++i) ++hist[img.px[static_cast<size_t>(y * b + j) * img.w + static_cast<size_t>(x * b + i)]];
                int left = b * b / 10, v = 255;
                while (v > 0 && (left -= hist[static_cast<size_t>(v)]) > 0) --v;
                paper[static_cast<size_t>(y) * W + x] = static_cast<float>(v);
            }
    });
    // Closing: letters, rules and small pictures do not count as shade.
    auto spread = [&](std::vector<float>& p, int r, bool most) {
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<float> q(p.size());
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    float v = p[static_cast<size_t>(y) * W + x];
                    for (int d = -r; d <= r; ++d) {
                        const int xx = std::clamp(pass ? x : x + d, 0, W - 1), yy = std::clamp(pass ? y + d : y, 0, H - 1);
                        const float o = p[static_cast<size_t>(yy) * W + xx];
                        v = most ? std::max(v, o) : std::min(v, o);
                    }
                    q[static_cast<size_t>(y) * W + x] = v;
                }
            p = std::move(q);
        }
    };
    spread(paper, 3, true), spread(paper, 3, false);
    for (int pass = 0; pass < 4; ++pass) {  // smooth
        std::vector<float> q(paper.size());
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const int xa = std::max(0, x - 1), xb = std::min(W - 1, x + 1), ya = std::max(0, y - 1), yb = std::min(H - 1, y + 1);
                q[static_cast<size_t>(y) * W + x] = pass % 2 ? (paper[static_cast<size_t>(ya) * W + x] + 2 * paper[static_cast<size_t>(y) * W + x] + paper[static_cast<size_t>(yb) * W + x]) / 4
                                                             : (paper[static_cast<size_t>(y) * W + xa] + 2 * paper[static_cast<size_t>(y) * W + x] + paper[static_cast<size_t>(y) * W + xb]) / 4;
            }
        paper = std::move(q);
    }
    const float dark = percentile(paper, 0.05f), bright = percentile(paper, 0.95f);
    if (dark > 0.8f * bright) return false;
    std::fprintf(stderr, "[photo] light evened, paper from %.0f to %.0f\n", dark, bright);
    parallel_ranges(img.h, threads, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const float fy = std::clamp((static_cast<float>(y) + 0.5f) / static_cast<float>(b) - 0.5f, 0.f, static_cast<float>(H - 1));
            const int iy = std::min(H - 2, static_cast<int>(fy));
            const float ay = fy - static_cast<float>(iy);
            for (int x = 0; x < img.w; ++x) {
                const float fx = std::clamp((static_cast<float>(x) + 0.5f) / static_cast<float>(b) - 0.5f, 0.f, static_cast<float>(W - 1));
                const int ix = std::min(W - 2, static_cast<int>(fx));
                const float ax = fx - static_cast<float>(ix);
                const float* p = paper.data() + static_cast<size_t>(iy) * W + ix;
                const float v = (1.f - ay) * ((1.f - ax) * p[0] + ax * p[1]) + ay * ((1.f - ax) * p[W] + ax * p[W + 1]);
                uint8_t& q = img.px[static_cast<size_t>(y) * img.w + x];
                q = static_cast<uint8_t>(std::min(255.f, static_cast<float>(q) * 245.f / std::max(v, 12.f)));
            }
        }
    });
    return true;
}

int turn_dark_areas(GrayImage& img, const Recognizer& rec, int threads) {
    const int b = std::max(6, std::max(img.w, img.h) / 220), W = img.w / b, H = img.h / b;
    if (W < 8 || H < 4) return 0;
    std::vector<uint8_t> ground(static_cast<size_t>(W) * H);  // median of each block: the ground, as letters cover less than half
    parallel_ranges(H, threads, [&](int y0, int y1) {
        std::vector<uint8_t> v;
        for (int y = y0; y < y1; ++y)
            for (int x = 0; x < W; ++x) {
                v.clear();
                for (int j = 0; j < b; j += 2) for (int i = 0; i < b; ++i) v.push_back(img.px[static_cast<size_t>(y * b + j) * img.w + static_cast<size_t>(x * b + i)]);
                std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
                ground[static_cast<size_t>(y) * W + x] = v[v.size() / 2];
            }
    });
    constexpr int kDark = 135;
    std::vector<int> area(ground.size(), 0);
    int areas = 0, turned = 0, tried = 0;
    std::vector<int> stack, cells;
    struct Found { int id, x0, y0, x1, y1; size_t size; };
    std::vector<Found> found;
    for (size_t s = 0; s < ground.size(); ++s) {
        if (area[s] || ground[s] >= kDark) continue;
        Found f{++areas, W, H, 0, 0, 0};
        stack.assign(1, static_cast<int>(s)), area[s] = f.id;
        while (!stack.empty()) {
            const int c = stack.back(), x = c % W, y = c / W;
            stack.pop_back(), ++f.size;
            f.x0 = std::min(f.x0, x), f.x1 = std::max(f.x1, x), f.y0 = std::min(f.y0, y), f.y1 = std::max(f.y1, y);
            for (const auto& [dx, dy] : {std::array{1, 0}, std::array{-1, 0}, std::array{0, 1}, std::array{0, -1}}) {
                const int nx = x + dx, ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                const auto k = static_cast<size_t>(ny) * W + nx;
                // A slide may glow in the middle: slowly brighter ground still belongs to it.
                if (!area[k] && (ground[k] < kDark || (ground[k] < 200 && std::abs(ground[k] - ground[static_cast<size_t>(c)]) < 14))) area[k] = f.id, stack.push_back(static_cast<int>(k));
            }
        }
        const size_t box = static_cast<size_t>(f.x1 - f.x0 + 1) * (f.y1 - f.y0 + 1);
        if (f.x1 - f.x0 >= 5 && f.y1 - f.y0 >= 1 && f.size * 2 >= box) found.push_back(f);
    }
    std::sort(found.begin(), found.end(), [](const Found& l, const Found& r) { return l.size > r.size; });
    for (const Found& f : found) {
        if (++tried > 24) break;
        // The area with its holes: large letters are light blocks inside it.
        const int aw = f.x1 - f.x0 + 1, ah = f.y1 - f.y0 + 1;
        std::vector<char> in(static_cast<size_t>(aw + 2) * (ah + 2), 1);
        std::vector<int> way(1, 0);
        in[0] = 0;
        while (!way.empty()) {  // from outside
            const int c = way.back(), x = c % (aw + 2), y = c / (aw + 2);
            way.pop_back();
            for (const auto& [dx, dy] : {std::array{1, 0}, std::array{-1, 0}, std::array{0, 1}, std::array{0, -1}}) {
                const int nx = x + dx, ny = y + dy;
                if (nx < 0 || ny < 0 || nx >= aw + 2 || ny >= ah + 2) continue;
                const auto k = static_cast<size_t>(ny) * (aw + 2) + nx;
                const bool wall = nx > 0 && ny > 0 && nx <= aw && ny <= ah && area[static_cast<size_t>(f.y0 + ny - 1) * W + f.x0 + nx - 1] == f.id;
                if (in[k] && !wall) in[k] = 0, way.push_back(static_cast<int>(k));
            }
        }
        // A small dark thing that is no bar or box: a letter of a headline, a logo.
        size_t filled = 0;
        for (int y = 1; y <= ah; ++y) for (int x = 1; x <= aw; ++x) filled += in[static_cast<size_t>(y) * (aw + 2) + x];
        if (filled * 5 < static_cast<size_t>(aw) * ah * 4 && filled * 25 < static_cast<size_t>(W) * H) continue;
        auto inside = [&](int bx, int by) { return bx >= f.x0 && by >= f.y0 && bx <= f.x1 && by <= f.y1 && in[static_cast<size_t>(by - f.y0 + 1) * (aw + 2) + (bx - f.x0 + 1)]; };
        // Brightness of the ground (it may change over a slide) and of the letters.
        std::vector<float> dark(static_cast<size_t>(aw) * ah), all;
        for (int y = 0; y < ah; ++y)
            for (int x = 0; x < aw; ++x) {
                std::vector<float> near;
                for (int j = -3; j <= 3; ++j) for (int i = -3; i <= 3; ++i) {
                    const int bx = f.x0 + x + i, by = f.y0 + y + j;
                    if (bx >= f.x0 && by >= f.y0 && bx <= f.x1 && by <= f.y1 && area[static_cast<size_t>(by) * W + bx] == f.id) near.push_back(ground[static_cast<size_t>(by) * W + bx]);
                }
                dark[static_cast<size_t>(y) * aw + x] = near.empty() ? 60.f : percentile(near, 0.5f);
            }
        const int px0 = f.x0 * b, py0 = f.y0 * b, px1 = std::min(img.w, (f.x1 + 1) * b), py1 = std::min(img.h, (f.y1 + 1) * b);
        for (int y = py0; y < py1; y += 2) for (int x = px0; x < px1; x += 2) if (inside(x / b, y / b)) {
            const float over = static_cast<float>(img.px[static_cast<size_t>(y) * img.w + x]) - dark[static_cast<size_t>(y / b - f.y0) * aw + x / b - f.x0];
            if (over > 45.f) all.push_back(over);
        }
        if (all.size() < 40) continue;  // nothing on it
        const float light = std::max(60.f, percentile(all, 0.7f));
        GrayImage part;
        part.w = px1 - px0 + 24, part.h = py1 - py0 + 24;
        part.px.assign(static_cast<size_t>(part.w) * part.h, 248);
        for (int y = py0; y < py1; ++y) for (int x = px0; x < px1; ++x) if (inside(x / b, y / b)) {
            const float over = static_cast<float>(img.px[static_cast<size_t>(y) * img.w + x]) - dark[static_cast<size_t>(y / b - f.y0) * aw + x / b - f.x0];
            part.px[static_cast<size_t>(y - py0 + 12) * part.w + (x - px0 + 12)] = static_cast<uint8_t>(std::clamp(248.f - 228.f * over / light, 0.f, 248.f));
        }
        // Letters read for sure on the longest lines, and all letters read there.
        auto reads = [&](const GrayImage& g) {
            auto lines = detect_printed_lines(g, 0, "dark");
            if (lines.empty()) lines = detect_text_lines(g, 0, "dark");
            std::sort(lines.begin(), lines.end(), [](const LineBox& l, const LineBox& r) { return l.x1 - l.x0 > r.x1 - r.x0; });
            lines.resize(std::min<size_t>(lines.size(), 8));
            std::vector<RecResult> read(lines.size());
            parallel_for(static_cast<int>(lines.size()), threads, [&](int k) {
                const GrayImage c = crop_line(g, lines[static_cast<size_t>(k)], 3);
                read[static_cast<size_t>(k)] = rec.recognize(c.px.data(), c.w, c.h);
            });
            std::array<size_t, 2> n{};
            for (const auto& r : read) n[1] += r.text.size(), n[0] += r.confidence >= 0.85f && r.text.size() >= 3 ? r.text.size() : 0;
            return n;
        };
        const auto [sure, total] = reads(part);
        if (sure < 4 || sure * 5 < total * 3) continue;
        // A page in the shade is dark too, but reads as it is.
        GrayImage plain;
        plain.w = part.w, plain.h = part.h;
        plain.px.assign(part.px.size(), 248);
        for (int y = py0; y < py1; ++y) std::copy_n(img.px.begin() + static_cast<long>(y) * img.w + px0, px1 - px0, plain.px.begin() + static_cast<long>(y - py0 + 12) * plain.w + 12);
        even_light(plain, threads);
        if (reads(plain)[0] * 3 > sure * 2) continue;
        for (int y = py0; y < py1; ++y) for (int x = px0; x < px1; ++x) if (inside(x / b, y / b)) img.px[static_cast<size_t>(y) * img.w + x] = part.px[static_cast<size_t>(y - py0 + 12) * part.w + (x - px0 + 12)];
        // The rest of the ground in the blocks around it, up to the first light pixel.
        auto clear = [&](int x, int y, int dx, int dy) {
            for (int k = 0; k < b + 2; ++k, x += dx, y += dy) {
                if (x < 0 || y < 0 || x >= img.w || y >= img.h || inside(x / b, y / b)) return;
                uint8_t& q = img.px[static_cast<size_t>(y) * img.w + x];
                if (q > 190) return;
                q = 248;
            }
        };
        for (int y = py0; y < py1; ++y) for (int x = f.x0; x <= f.x1; ++x) if (inside(x, y / b)) clear(x * b - 1, y, -1, 0), clear((x + 1) * b, y, 1, 0);
        for (int x = std::max(0, px0 - b); x < std::min(img.w, px1 + b); ++x) for (int y = f.y0; y <= f.y1; ++y) if (inside(std::clamp(x / b, f.x0, f.x1), y)) clear(x, y * b - 1, 0, -1), clear(x, (y + 1) * b, 0, 1);
        ++turned;
    }
    if (turned) std::fprintf(stderr, "[photo] %d of %d dark areas turned over\n", turned, tried);
    return turned;
}

Cutout set_on_page(GrayImage& img) {
    Cutout cut;
    const int W = img.w, H = img.h;
    if (W < 8 || H < 8 || H > 2000) return cut;
    // Threshold between ink and paper that parts the grey values best (Otsu).
    std::array<double, 256> count{};
    for (uint8_t v : img.px) ++count[v];
    double all = 0, below = 0, n_below = 0, best = -1;
    const double n = static_cast<double>(img.px.size());
    for (int v = 0; v < 256; ++v) all += v * count[static_cast<size_t>(v)];
    int limit = 128;
    for (int v = 0; v < 255; ++v) {
        n_below += count[static_cast<size_t>(v)], below += v * count[static_cast<size_t>(v)];
        if (n_below < 1 || n - n_below < 1) continue;
        const double d = below / n_below - (all - below) / (n - n_below), apart = n_below * (n - n_below) * d * d;
        if (apart > best) best = apart, limit = v;
    }
    // Heights of the pieces of ink, each counted by its width: words joined by a headline weigh more than dots.
    std::vector<uint8_t> seen(img.px.size(), 0);
    std::vector<int> todo;
    std::vector<std::pair<int, int>> pieces;  // height, width
    size_t ink = 0;
    for (int at = 0; at < W * H; ++at) {
        if (seen[static_cast<size_t>(at)] || img.px[static_cast<size_t>(at)] > limit) continue;
        int x0 = W, x1 = 0, y0 = H, y1 = 0;
        const size_t before = ink;
        todo.assign(1, at), seen[static_cast<size_t>(at)] = 1;
        while (!todo.empty()) {
            const int p = todo.back(), x = p % W, y = p / W;
            todo.pop_back(), ++ink;
            x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
            for (int j = std::max(0, y - 1); j <= std::min(H - 1, y + 1); ++j)
                for (int i = std::max(0, x - 1); i <= std::min(W - 1, x + 1); ++i) {
                    const size_t q = static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
                    if (!seen[q] && img.px[q] <= limit) seen[q] = 1, todo.push_back(static_cast<int>(q));
                }
        }
        const int h = y1 - y0 + 1, w = x1 - x0 + 1;
        const bool frame = w * 5 > W * 3 && h * 5 > H * 3 && (ink - before) * 12 < static_cast<size_t>(w) * static_cast<size_t>(h);
        // The dark ground beside a sheet, not a letter.
        const bool ground = h > 200 && (x0 == 0 || y0 == 0 || x1 == W - 1 || y1 == H - 1);
        if (h >= 5 && w <= 30 * h && !(h > 12 * w) && !frame && !ground) pieces.emplace_back(h, w);
    }
    if (pieces.empty() || ink * 2 > img.px.size()) return cut;
    std::sort(pieces.begin(), pieces.end());
    long total = 0, half = 0;
    for (const auto& [h, w] : pieces) total += w;
    float letter = 0;
    for (const auto& [h, w] : pieces) if (half += w; half * 2 >= total) { letter = static_cast<float>(h); break; }
    if (static_cast<float>(H) > 30.f * letter) return cut;
    // Margins in the usual grey of the border.
    std::vector<uint8_t> rim;
    for (int x = 0; x < W; ++x) rim.push_back(img.px[static_cast<size_t>(x)]), rim.push_back(img.px[static_cast<size_t>(H - 1) * static_cast<size_t>(W) + static_cast<size_t>(x)]);
    for (int y = 0; y < H; ++y) rim.push_back(img.px[static_cast<size_t>(y) * static_cast<size_t>(W)]), rim.push_back(img.px[static_cast<size_t>(y + 1) * static_cast<size_t>(W) - 1]);
    std::nth_element(rim.begin(), rim.begin() + static_cast<long>(rim.size() / 2), rim.end());
    const uint8_t paper = rim[rim.size() / 2];
    cut.letter = letter, cut.left = static_cast<int>(3.f * letter), cut.top = std::max(static_cast<int>(3.f * letter), static_cast<int>(0.5f * (32.f * letter - static_cast<float>(H))));
    if (static_cast<double>(W + 2 * cut.left) * (H + 2 * cut.top) > 6e7) return Cutout{};  // a wrong letter height must not cost gigabytes
    GrayImage page;
    page.w = W + 2 * cut.left, page.h = H + 2 * cut.top;
    page.px.assign(static_cast<size_t>(page.w) * static_cast<size_t>(page.h), paper);
    for (int y = 0; y < H; ++y) std::copy_n(img.px.begin() + static_cast<long>(y) * W, W, page.px.begin() + static_cast<long>(y + cut.top) * page.w + cut.left);
    img = std::move(page);
    return cut;
}

}  // namespace binnocr
