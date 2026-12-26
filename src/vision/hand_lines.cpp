// Line finder for handwritten pages. Letters of one line are often apart and those of neighbouring lines touch, so nothing is
// linked here. Handwriting has an even line pitch instead: the pitch comes from the autocorrelation of the ink profile, and
// every line is followed from the middle of the page to both sides through narrow strips.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "vision/line_detect.h"

namespace binnocr {
namespace {

using Profile = std::vector<float>;

Profile smooth(const Profile& p, float sigma) {
    const int r = std::max(1, static_cast<int>(3.f * sigma)), n = static_cast<int>(p.size());
    std::vector<float> k(static_cast<size_t>(r) + 1);
    float sum = 0;
    for (int i = 0; i <= r; ++i) k[static_cast<size_t>(i)] = std::exp(-0.5f * static_cast<float>(i * i) / (sigma * sigma)), sum += (i ? 2.f : 1.f) * k[static_cast<size_t>(i)];
    Profile out(p.size());
    for (int y = 0; y < n; ++y) {
        float v = k[0] * p[static_cast<size_t>(y)];
        for (int i = 1; i <= r; ++i) v += k[static_cast<size_t>(i)] * (p[static_cast<size_t>(std::max(0, y - i))] + p[static_cast<size_t>(std::min(n - 1, y + i))]);
        out[static_cast<size_t>(y)] = v / sum;
    }
    return out;
}

// The distance of the lines, 0 when the profile does not repeat.
float pitch(const Profile& p) {
    const int n = static_cast<int>(p.size());
    const float mean = std::accumulate(p.begin(), p.end(), 0.f) / static_cast<float>(std::max(1, n));
    auto corr = [&](int k) { double s = 0; for (int i = 0; i + k < n; ++i) s += static_cast<double>(p[static_cast<size_t>(i)] - mean) * (p[static_cast<size_t>(i + k)] - mean); return s; };
    const double all = corr(0);
    if (all <= 0) return 0;
    std::vector<double> f;
    const int top = std::min(260, n / 3);
    for (int k = 0; k <= top; ++k) f.push_back(corr(k) / all);
    int best = 0;
    for (int k = 19; k < top; ++k) {
        const auto i = static_cast<size_t>(k);
        if (f[i] > f[i - 1] && f[i] >= f[i + 1] && f[i] > 0.12 && (!best || f[i] > 1.15 * f[static_cast<size_t>(best)])) best = k;
    }
    return static_cast<float>(best);
}

}  // namespace

std::vector<LineBox> detect_hand_lines(const GrayImage& img, int page_idx, const std::string& page_id) {
    std::vector<LineBox> out;
    const int W = img.w, H = img.h;
    if (W < 200 || H < 200) return out;
    const auto w = static_cast<size_t>(W), h = static_cast<size_t>(H);
    // Ink: darker than its surroundings.
    std::vector<double> s1((w + 1) * (h + 1)), s2((w + 1) * (h + 1));
    for (size_t y = 0; y < h; ++y) {
        double a = 0, b = 0;
        for (size_t x = 0; x < w; ++x) {
            const double v = img.px[y * w + x];
            a += v, b += v * v;
            s1[(y + 1) * (w + 1) + x + 1] = s1[y * (w + 1) + x + 1] + a;
            s2[(y + 1) * (w + 1) + x + 1] = s2[y * (w + 1) + x + 1] + b;
        }
    }
    std::vector<uint8_t> ink(w * h);
    const int r = std::clamp(W / 55, 15, 60);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const auto x0 = static_cast<size_t>(std::max(0, x - r)), x1 = static_cast<size_t>(std::min(W, x + r + 1)), y0 = static_cast<size_t>(std::max(0, y - r)), y1 = static_cast<size_t>(std::min(H, y + r + 1));
            const double n = static_cast<double>((x1 - x0) * (y1 - y0));
            auto box = [&](const std::vector<double>& s) { return s[y1 * (w + 1) + x1] - s[y0 * (w + 1) + x1] - s[y1 * (w + 1) + x0] + s[y0 * (w + 1) + x0]; };
            const double m = box(s1) / n, sd = std::sqrt(std::max(0.0, box(s2) / n - m * m)), v = img.px[static_cast<size_t>(y) * w + static_cast<size_t>(x)];
            ink[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = v < m * (1 + 0.25 * (sd / 128 - 1)) && v < m - 12;
        }
    // Two pages side by side: a light band near the middle.
    std::vector<std::pair<int, int>> cols = {{0, W}};
    if (static_cast<float>(W) > 1.15f * static_cast<float>(H)) {
        Profile v(w, 0.f);
        for (int y = H / 10; y < H * 9 / 10; ++y) for (int x = 0; x < W; ++x) v[static_cast<size_t>(x)] += ink[static_cast<size_t>(y) * w + static_cast<size_t>(x)];
        v = smooth(v, static_cast<float>(W) * 0.006f);
        const auto at = [&](double f) { return v.begin() + static_cast<long>(f * W); };
        const auto g = std::min_element(at(0.38), at(0.62));
        const float left = std::accumulate(at(0.08), at(0.38), 0.f) / static_cast<float>(0.30 * W), right = std::accumulate(at(0.62), at(0.92), 0.f) / static_cast<float>(0.30 * W);
        if (*g < 0.25f * std::min(left, right)) cols = {{0, static_cast<int>(g - v.begin())}, {static_cast<int>(g - v.begin()), W}};
    }
    for (auto [x0, x1] : cols) {
        std::vector<int> per(w, 0);
        for (int y = 0; y < H; ++y) for (int x = x0; x < x1; ++x) per[static_cast<size_t>(x)] += ink[static_cast<size_t>(y) * w + static_cast<size_t>(x)];
        while (x0 < x1 && per[static_cast<size_t>(x0)] * 100 <= H) ++x0;
        while (x1 > x0 && per[static_cast<size_t>(x1 - 1)] * 100 <= H) --x1;
        if (x1 - x0 < 150) continue;
        const int n = std::clamp((x1 - x0) / 160, 4, 12);
        std::vector<Profile> strip(static_cast<size_t>(n), Profile(h, 0.f));
        std::vector<float> mid(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            const int a = x0 + (x1 - x0) * i / n, b = x0 + (x1 - x0) * (i + 1) / n;
            mid[static_cast<size_t>(i)] = 0.5f * static_cast<float>(a + b);
            for (int y = 0; y < H; ++y) {
                int s = 0;
                for (int x = a; x < b; ++x) s += ink[static_cast<size_t>(y) * w + static_cast<size_t>(x)];
                strip[static_cast<size_t>(i)][static_cast<size_t>(y)] = static_cast<float>(s) / static_cast<float>(b - a);
            }
        }
        Profile centre(h, 0.f);
        const int from = n / 4, many = std::max(2, n / 2);
        for (int i = from; i < std::min(n, from + many); ++i) for (size_t y = 0; y < h; ++y) centre[y] += strip[static_cast<size_t>(i)][y];
        float T = pitch(smooth(centre, 3.f));
        if (T <= 0) {
            std::vector<float> each;
            for (const auto& p : strip) if (const float t = pitch(smooth(p, 3.f)); t > 0) each.push_back(t);
            if (each.empty()) continue;
            std::nth_element(each.begin(), each.begin() + static_cast<long>(each.size() / 2), each.end());
            T = each[each.size() / 2];
        }
        std::vector<float> high(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) strip[static_cast<size_t>(i)] = smooth(strip[static_cast<size_t>(i)], 0.16f * T), high[static_cast<size_t>(i)] = *std::max_element(strip[static_cast<size_t>(i)].begin(), strip[static_cast<size_t>(i)].end());
        const int start = n / 2;
        const Profile& p = strip[static_cast<size_t>(start)];
        Profile sorted = p;
        std::nth_element(sorted.begin(), sorted.begin() + static_cast<long>(sorted.size() * 95 / 100), sorted.end());
        const float floor = 0.25f * sorted[sorted.size() * 95 / 100];
        struct Path { std::vector<float> y; float mean; };
        std::vector<Path> paths;
        for (int y = 2; y + 2 < H; ++y) {
            const auto k = static_cast<size_t>(y);
            if (!(p[k] > p[k - 1] && p[k] >= p[k + 1] && p[k] > floor)) continue;
            Path q{std::vector<float>(static_cast<size_t>(n), static_cast<float>(y)), 0};
            for (int d : {1, -1}) {
                float cur = static_cast<float>(y), sl = 0;
                for (int i = start + d; i >= 0 && i < n; i += d) {
                    const auto& s = strip[static_cast<size_t>(i)];
                    const float guess = cur + sl;
                    float best = 0, at = guess;
                    for (int z = std::max(0, static_cast<int>(guess - 0.3f * T)); z <= std::min(H - 1, static_cast<int>(guess + 0.3f * T)); ++z) {
                        const float v = s[static_cast<size_t>(z)] * (1.f - 0.5f * std::abs(static_cast<float>(z) - guess) / (0.3f * T));
                        if (v > best) best = v, at = static_cast<float>(z);
                    }
                    if (best <= 0.1f * high[static_cast<size_t>(i)]) at = guess;
                    sl = 0.6f * sl + 0.4f * (at - cur);
                    cur = at;
                    q.y[static_cast<size_t>(i)] = cur;
                }
            }
            q.mean = std::accumulate(q.y.begin(), q.y.end(), 0.f) / static_cast<float>(n);
            paths.push_back(std::move(q));
        }
        std::sort(paths.begin(), paths.end(), [](const Path& a, const Path& b) { return a.mean < b.mean; });
        float last = -1e9f;
        for (const auto& q : paths) {
            if (q.mean - last < 0.45f * T) continue;
            // Least squares: y = c + b u + a u^2 around the middle.
            const float ref = 0.5f * static_cast<float>(x0 + x1);
            double S[5] = {}, R[3] = {};
            for (int i = 0; i < n; ++i) {
                const double u = (mid[static_cast<size_t>(i)] - ref) / static_cast<double>(x1 - x0);
                double e = 1;
                for (int k = 0; k < 5; ++k, e *= u) { S[k] += e; if (k < 3) R[k] += e * q.y[static_cast<size_t>(i)]; }
            }
            const double det = S[0] * (S[2] * S[4] - S[3] * S[3]) - S[1] * (S[1] * S[4] - S[2] * S[3]) + S[2] * (S[1] * S[3] - S[2] * S[2]);
            if (std::abs(det) < 1e-12) continue;
            const double c = (R[0] * (S[2] * S[4] - S[3] * S[3]) - S[1] * (R[1] * S[4] - S[3] * R[2]) + S[2] * (R[1] * S[3] - S[2] * R[2])) / det;
            const double b = (S[0] * (R[1] * S[4] - R[2] * S[3]) - R[0] * (S[1] * S[4] - S[2] * S[3]) + S[2] * (S[1] * R[2] - S[2] * R[1])) / det;
            const double a = (S[0] * (S[2] * R[2] - S[3] * R[1]) - S[1] * (S[1] * R[2] - S[2] * R[1]) + R[0] * (S[1] * S[3] - S[2] * S[2])) / det;
            LineBox box;
            box.page_idx = page_idx, box.page_id = page_id;
            box.id = page_id + "_h" + std::to_string(out.size());
            box.xref = ref, box.slope = static_cast<float>(b / (x1 - x0)), box.curve = static_cast<float>(a / (static_cast<double>(x1 - x0) * (x1 - x0)));
            box.y0 = static_cast<float>(c) - 0.62f * T, box.y1 = static_cast<float>(c) + 0.5f * T;
            // From the first to the last ink of the line.
            int l = x1, rr = x0;
            for (int x = x0; x < x1; ++x) {
                const float u = static_cast<float>(x) - ref, y = static_cast<float>(c) + box.slope * u + box.curve * u * u;
                int s = 0;
                for (int z = std::max(0, static_cast<int>(y - 0.35f * T)); z < std::min(H, static_cast<int>(y + 0.3f * T)); ++z) s += ink[static_cast<size_t>(z) * w + static_cast<size_t>(x)];
                if (s >= 2) l = std::min(l, x), rr = std::max(rr, x);
            }
            if (rr - l < static_cast<int>(0.8f * T)) continue;
            box.x0 = static_cast<float>(l) - 0.15f * T, box.x1 = static_cast<float>(rr) + 0.15f * T;
            box.x0 = std::max(0.f, box.x0), box.x1 = std::min(static_cast<float>(W), box.x1);
            out.push_back(std::move(box));
            last = q.mean;
        }
    }
    return out;
}

}  // namespace binnocr
