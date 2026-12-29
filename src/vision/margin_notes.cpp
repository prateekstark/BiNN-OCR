#include "vision/margin_notes.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace binnocr {

namespace {

// The straight line x = a + b * y that most of the points lie on, within `tol`. Returns how many do.
int common_edge(const std::vector<std::pair<float, float>>& pts, float tol, float& a, float& b) {  // y, x
    int best = 0;
    for (size_t i = 0; i < pts.size(); ++i)
        for (size_t j = i; j < pts.size(); ++j) {
            const float dy = pts[j].first - pts[i].first;
            if (i != j && std::abs(dy) < 6.f * tol) continue;
            const float sb = i == j ? 0.f : (pts[j].second - pts[i].second) / dy;
            if (std::abs(sb) > 0.06f) continue;
            const float sa = pts[i].second - sb * pts[i].first;
            int n = 0;
            for (const auto& [y, x] : pts) n += std::abs(x - sa - sb * y) < tol;
            if (n > best) best = n, a = sa, b = sb;
        }
    return best;
}

}  // namespace

TextEdges find_text_edges(const std::vector<LineBox>& lines, float page_width) {
    TextEdges e;
    if (lines.size() < 10 || lines.size() > 1500) return e;
    std::vector<float> hs;
    for (const auto& b : lines) hs.push_back(b.h());
    std::nth_element(hs.begin(), hs.begin() + static_cast<long>(hs.size() / 2), hs.end());
    const float h = e.h = std::max(4.f, hs[hs.size() / 2]);
    // Wide word spaces cut the lines of some prints into pieces: put them together first.
    std::vector<size_t> order(lines.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return lines[a].x0 < lines[b].x0; });
    std::vector<char> used(lines.size(), 0);
    std::vector<std::pair<float, float>> l, r, long_l, long_r;  // height on the page, end of the row; long_: the piece there is no note
    std::vector<std::pair<float, float>> gaps;  // inside of the rows
    for (size_t k = 0; k < order.size(); ++k) {
        if (used[order[k]]) continue;
        const LineBox& first = lines[order[k]];
        float x1 = first.x1, y = first.cy(), last = first.w();
        std::vector<std::pair<float, float>> own;
        for (size_t m = k + 1; m < order.size() && lines[order[m]].x0 < x1 + 1.8f * h; ++m) {
            const LineBox& b = lines[order[m]];
            if (used[order[m]] || b.x0 < x1 - 0.3f * h || std::abs(b.cy() - y) > 0.45f * h) continue;
            own.push_back({x1, b.x0});
            used[order[m]] = 1, x1 = b.x1, y = b.cy(), last = b.w();
        }
        if (x1 - first.x0 > 0.45f * page_width) {
            l.push_back({first.cy(), first.x0}), r.push_back({y, x1});
            gaps.insert(gaps.end(), own.begin(), own.end());
            if (first.w() > 0.3f * page_width) long_l.push_back(l.back());
            if (last > 0.3f * page_width) long_r.push_back(r.back());
            e.top = std::min(e.top, first.y0), e.bottom = std::max(e.bottom, first.y1);
        }
    }
    const int all = static_cast<int>(l.size());
    if (all < 10 || all > 150) return e;
    // A gap that many rows have at the same place is the space between two columns.
    for (const auto& g : gaps) {
        const float x = 0.5f * (g.first + g.second);
        if (std::count_if(gaps.begin(), gaps.end(), [x](const auto& o) { return o.first < x && o.second > x; }) * 10 >= std::max(60, all * 5)) return e;
    }
    const float tol = 0.45f * h;
    const int nl = common_edge(l, tol, e.la, e.lb), nr = common_edge(r, tol, e.ra, e.rb);
    e.found = nl >= 8 && nr >= 8 && nl * 5 >= all * 2 && nr * 5 >= all * 2;
    // Quotations are set in: the edge of the text is further out when four rows share a place there.
    auto outer = [&](const std::vector<std::pair<float, float>>& pts, float a, float b, float sign) {
        float best = 0.f;
        for (const auto& [y, x] : pts) {
            const float d = sign * (x - a - b * y);
            if (d < 2.f * tol || d > 7.f * h || d < best) continue;
            if (std::count_if(pts.begin(), pts.end(), [&](const auto& q) { return std::abs(sign * (q.second - a - b * q.first) - d) < tol; }) >= 4) best = d;
        }
        return a + sign * best;
    };
    e.la = outer(long_l, e.la, e.lb, -1.f), e.ra = outer(long_r, e.ra, e.rb, 1.f);
    return e;
}

void mark_margin_notes(const GrayImage& img, std::vector<LineBox>& lines) {
    const auto width = static_cast<float>(img.w);
    const TextEdges e = find_text_edges(lines, width);
    if (!e.found) return;
    const float h = e.h;
    for (const bool right : {false, true}) {
        std::vector<size_t> beside, joined;
        bool words = false;  // wider than a list mark or a line number
        size_t apart = 0;    // further from the text than a list mark
        for (size_t i = 0; i < lines.size(); ++i) {
            const LineBox& b = lines[i];
            const float y = b.cy(), edge = right ? e.right(y) : e.left(y);
            const float out = right ? b.x1 - edge : edge - b.x0, in = right ? edge - b.x0 : b.x1 - edge;  // how far it reaches to either side
            if (y < e.top - (in < -0.4f * h ? 8.f : 1.f) * h || y > e.bottom + h || out < 0.6f * h || b.h() > 2.5f * h) continue;
            if (in < 0.4f * h) {
                if (b.w() > 0.3f * width) continue;
                beside.push_back(i);
                words = words || b.w() > 2.5f * h;
                apart += in < -1.4f * h;
            } else if (out > 1.2f * h && in > 4.f * h) {
                joined.push_back(i);
                words = words || out > 3.f * h;
            }
        }
        const bool sure = beside.size() + joined.size() >= 2 && (words || apart >= 2);
        for (size_t i : beside) if (sure || (right ? lines[i].x0 - e.right(lines[i].cy()) : e.left(lines[i].cy()) - lines[i].x1) > 1.4f * h) lines[i].role = "margin";
        if (!sure) continue;
        for (size_t i : joined) {
            const LineBox b = lines[i];
            const float edge = right ? e.right(b.cy()) : e.left(b.cy());
            // The widest gap in the ink next to the edge.
            const GrayImage line = crop_line(img, b, 0);
            const float x0 = std::floor(b.x0);
            const auto at = [&](float x) { return std::clamp(static_cast<int>(x - x0), 0, line.w - 1); };
            const int lo = at(right ? edge - 0.35f * h : edge - 1.6f * h), hi = at(right ? edge + 1.6f * h : edge + 0.35f * h);
            int cut = 0, run = 0, longest = 0;
            for (int x = lo; x <= hi; ++x) {
                int ink = 0;
                for (int y = line.h / 10; y < line.h - line.h / 10; ++y) ink += line.px[static_cast<size_t>(y) * line.w + x] < 140;
                run = ink == 0 ? run + 1 : 0;
                if (run > longest) longest = run, cut = x - run / 2;
            }
            if (static_cast<float>(longest) < 0.12f * h) continue;  // no gap: part of a word
            const float x = x0 + static_cast<float>(cut);
            LineBox note = b;
            note.id += "_m";
            note.role = "margin";
            (right ? note.x0 : note.x1) = x;
            (right ? lines[i].x1 : lines[i].x0) = x;
            lines.push_back(std::move(note));
        }
    }
}

}  // namespace binnocr
