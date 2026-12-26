#include "structure/chart_read.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <tuple>

namespace binnocr {
namespace {

// All geometry is done for upright bars. Horizontal bars are turned: x' = y, y' = -x, so that values grow upwards.
struct Box { float x0, y0, x1, y1; float cx() const { return 0.5f * (x0 + x1); } float cy() const { return 0.5f * (y0 + y1); } };
struct Seg { Box b; uint32_t rgb; std::optional<double> value; bool printed = false; };
struct Column { float x0, x1; std::vector<Seg> segs; };
struct Number { double v; std::string pre, post; int decimals; };

float mid(std::vector<float> v) {
    if (v.empty()) return 0.f;
    std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

// The year of "1996", "'96" or "96"; 0 for other text.
int year_of(std::string s) {
    if (s.rfind("'", 0) == 0) s = s.substr(1); else if (s.rfind("\xE2\x80\x99", 0) == 0) s = s.substr(3);
    if ((s.size() != 4 && s.size() != 2) || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); })) return 0;
    const int v = std::atoi(s.c_str());
    return s.size() == 2 ? (v >= 50 ? 1900 + v : 2000 + v) : v >= 1000 && v < 3000 ? v : 0;
}
std::string like_year(int y, const std::string& form) {  // written as the other years are
    const std::string t = std::to_string(y);
    return form.size() >= 4 && std::isdigit(static_cast<unsigned char>(form[0])) ? t : form.substr(0, form.size() - 2) + t.substr(2);
}

// "1,250", "-3.5%", "$4.2bn", "(12)", "−0.75"
std::optional<Number> number(std::string s) {
    for (const char* minus : {"\xE2\x88\x92", "\xE2\x80\x93", "\xE2\x80\x90", "\xE2\x80\x91"})
        if (s.rfind(minus, 0) == 0) s = "-" + s.substr(std::strlen(minus));
    Number n{0, "", "", 0};
    bool neg = false;
    size_t i = 0;
    if (!s.empty() && s[0] == '(' && s.back() == ')') neg = true, s = s.substr(1, s.size() - 2);
    if (i < s.size() && (s[i] == '-' || s[i] == '+')) neg = neg || s[i] == '-', ++i;
    for (const char* c : {"US$", "$", "\xE2\x82\xAC", "\xC2\xA3", "\xC2\xA5", "\xE2\x82\xB9"})
        if (s.compare(i, std::strlen(c), c) == 0) { n.pre = c; i += std::strlen(c); break; }
    if (i < s.size() && s[i] == '-') neg = true, ++i;
    std::string d;
    bool dot = false;
    const size_t start = i;
    for (; i < s.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(s[i]))) { d += s[i]; n.decimals += dot; }
        else if (s[i] == '.' && !dot && i + 1 < s.size()) dot = true, d += '.';
        else if (s[i] == ',' && i > start && i + 3 < s.size() + 1 && std::isdigit(static_cast<unsigned char>(s[std::min(i + 1, s.size() - 1)])) && (s.size() - i == 4 || i + 4 <= s.size())) continue;
        else break;
    }
    if (d.empty() || d == ".") return std::nullopt;
    n.post = s.substr(i);
    static const std::set<std::string> units = {"", "%", "k", "K", "m", "M", "mn", "bn", "B", "b", "tn", "T", "x", "X", "pp", "bps", "GW", "MW", "Mt", "Gt"};
    if (!units.count(n.post)) return std::nullopt;
    n.v = std::strtod(d.c_str(), nullptr) * (neg ? -1 : 1);
    return n;
}

std::string print(double v, int decimals, const std::string& pre, const std::string& post) {
    char b[64];
    std::snprintf(b, sizeof b, "%.*f", decimals, std::abs(v) < 0.5 * std::pow(10.0, -decimals) ? 0.0 : v);
    std::string s = b;
    const bool neg = s[0] == '-';
    return (neg ? "-" : "") + pre + s.substr(neg) + post;
}

struct Axis { double a = 0, b = 0; double step = 0; std::string pre, post; int decimals = 0; std::vector<int> words; bool ok = false; float x = 0, y0 = 0, y1 = 0; bool log = false; double at(double y) const { return log ? std::pow(10.0, a + b * y) : a + b * y; } };  // value = a + b * y, or its power of ten

class Reader {
public:
    Reader(const std::vector<ChartFill>& f, const std::vector<ChartLine>& lines, const std::vector<TWord>& w, bool flat, const std::vector<ChartLabel>& slanted) : words_(w), slanted_(slanted), flat_(flat) {
        // Grid lines and tick marks: level strokes, also when drawn as thin boxes.
        auto level = [&](const Box& b) { if (b.y1 - b.y0 < 1.3f && b.x1 - b.x0 > 1.8f && b.x1 - b.x0 > 3 * (b.y1 - b.y0)) grid_.push_back({b.x0, b.cy(), b.x1, b.cy()}); else if (b.x1 - b.x0 < 1.3f && b.y1 - b.y0 > 1.2f && b.y1 - b.y0 > 3 * (b.x1 - b.x0)) upright_.push_back({b.cx(), b.y0, b.cx(), b.y1}); };
        for (const auto& l : lines) {
            if (l.p.size() > 40) continue;
            for (size_t k = 1; k < l.p.size(); ++k)
                level(turn({std::min(l.p[k - 1].first, l.p[k].first), std::min(l.p[k - 1].second, l.p[k].second), std::max(l.p[k - 1].first, l.p[k].first), std::max(l.p[k - 1].second, l.p[k].second)}));
        }
        for (const auto& q : f) if (q.box) level(turn({q.x0, q.y0, q.x1, q.y1}));
        for (const auto& q : w) box_.push_back(turn({q.x0, q.y0, q.x1, q.y1}));
        for (const auto& q : w) num_.push_back(number(q.text));
        for (size_t k = 0; k + 1 < w.size(); ++k) {  // "2 000": a space between the thousands
            const auto &a = w[k], &b = w[k + 1];
            const auto digits = [](const std::string& t) { return !t.empty() && std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c); }); };
            const float h = a.y1 - a.y0;
            if (!digits(b.text) || b.text.size() != 3 || !digits(a.text[0] == '-' ? a.text.substr(1) : a.text) || a.text.size() > 4 || std::abs(a.y0 - b.y0) > 0.1f * h || b.x0 < a.x1 || b.x0 - a.x1 > 0.4f * h) continue;
            num_[k] = number(a.text + b.text), num_[k + 1].reset();
            box_[k] = turn({a.x0, a.y0, b.x1, a.y1});
            ++k;
        }
        for (const auto& q : f) fills_.push_back({turn({q.x0, q.y0, q.x1, q.y1}), q.rgb, q.box});
        for (const auto& q : fills_) {
            const float bw = q.b.x1 - q.b.x0, bh = q.b.y1 - q.b.y0;
            if (std::min(bw, bh) > 1.4f && std::max(bw, bh) < 11.f && std::max(bw, bh) < 1.6f * std::min(bw, bh) && (!q.box || std::max(bw, bh) < 7.f)) marks_.push_back(q);
        }
        for (const auto& l : lines) {  // outlined marks
            if (l.p.size() < 4 || l.p.size() > 60) continue;
            Box b{1e9f, 1e9f, -1e9f, -1e9f};
            for (const auto& [x, y] : l.p) b = {std::min(b.x0, x), std::min(b.y0, y), std::max(b.x1, x), std::max(b.y1, y)};
            const float bw = b.x1 - b.x0, bh = b.y1 - b.y0;
            if (std::min(bw, bh) > 1.4f && std::max(bw, bh) < 11.f && std::max(bw, bh) < 1.6f * std::min(bw, bh) && std::hypot(l.p.front().first - l.p.back().first, l.p.front().second - l.p.back().second) < 0.4f * bw) marks_.push_back({turn(b), l.rgb, false});
        }
    }

    std::vector<ReadChart> run(float page_len) {
        std::vector<ReadChart> out;
        std::vector<Seg> bars;
        // Bars with round ends: four or more shapes of one width that stand on one line, some of them long.
        auto round_bar = [&](const Fill& f) {
            const float t = f.b.x1 - f.b.x0;
            if (t < 3.f || f.b.y1 - f.b.y0 < t) return false;
            int same = 0, tall = 0;
            for (const auto& o : fills_)
                if (!o.box && std::abs(o.b.x1 - o.b.x0 - t) < 0.15f + 0.01f * t && (std::abs(o.b.y1 - f.b.y1) < 0.5f || std::abs(o.b.y0 - f.b.y0) < 0.5f)) ++same, tall += o.b.y1 - o.b.y0 > std::max(30.f, 2.f * t);
            return same >= 4 && tall >= 2;
        };
        for (const auto& f : fills_) {
            const float t = f.b.x1 - f.b.x0, len = f.b.y1 - f.b.y0;
            if (t < 1.2f || t > 90.f || len > 0.8f * page_len || (!f.box && (fills_.size() > 3000 || !round_bar(f)))) continue;
            if (((f.rgb >> 16) & 255) > 250 && ((f.rgb >> 8) & 255) > 250 && (f.rgb & 255) > 250) continue;
            bool again = false;  // drawn twice, or filled anew
            for (size_t k = bars.size(); k-- > 0 && bars.size() - k < 400;) {
                Seg& o = bars[k];
                if (std::abs(o.b.x0 - f.b.x0) < 0.6f && std::abs(o.b.x1 - f.b.x1) < 0.6f && std::abs(o.b.y0 - f.b.y0) < 0.3f && std::abs(o.b.y1 - f.b.y1) < 0.3f) { o.rgb = f.rgb; again = true; break; }
            }
            if (!again) bars.push_back({f.b, f.rgb, {}, false});
        }
        if (bars.size() < 3 || bars.size() > 5000) return out;
        // A stack drawn as bars over each other that all begin at the base line: of each only the part that no later one covers is seen.
        {
            std::vector<Seg> seen;
            std::vector<char> done(bars.size(), 0);
            for (size_t k = 0; k < bars.size(); ++k) {
                if (done[k]) continue;
                std::vector<size_t> up, down;
                for (size_t q = k; q < bars.size(); ++q) {
                    if (done[q] || std::abs(bars[q].b.x0 - bars[k].b.x0) > 0.15f || std::abs(bars[q].b.x1 - bars[k].b.x1) > 0.15f) continue;
                    if (std::abs(bars[q].b.y1 - bars[k].b.y1) < 0.15f) up.push_back(q);
                    if (std::abs(bars[q].b.y0 - bars[k].b.y0) < 0.15f) down.push_back(q);
                }
                const bool rises = up.size() >= down.size();
                const auto& g = rises ? up : down;
                float cover = 0;
                for (size_t n = g.size(); n-- > 0;) {
                    Seg q = bars[g[n]];
                    done[g[n]] = 1;
                    const float len = q.b.y1 - q.b.y0;
                    if (len < cover + 0.3f && cover > 0) continue;
                    if (rises) q.b.y1 -= cover; else q.b.y0 += cover;
                    cover = len;
                    seen.push_back(q);
                }
            }
            bars = std::move(seen);
        }
        if (bars.size() < 3) return out;
        std::sort(bars.begin(), bars.end(), [](const Seg& a, const Seg& b) { return a.b.x1 - a.b.x0 < b.b.x1 - b.b.x0; });
        std::vector<std::pair<float, std::vector<Column>>> failed;
        for (size_t i = 0; i < bars.size();) {
            size_t j = i + 1;
            while (j < bars.size() && (bars[j].b.x1 - bars[j].b.x0) - (bars[j - 1].b.x1 - bars[j - 1].b.x0) < std::max(0.12f, 0.15f * (bars[i].b.x1 - bars[i].b.x0)) && (bars[j].b.x1 - bars[j].b.x0) < 1.16f * (bars[i].b.x1 - bars[i].b.x0) + 0.2f) ++j;
            std::vector<Seg> same(bars.begin() + static_cast<long>(i), bars.begin() + static_cast<long>(j));
            i = j;
            while (same.size() >= 3) {
                auto cols = columns(same);
                if (cols.size() < 3) break;
                auto parts = panels(cols);
                if (parts.size() > 1 && parts.size() * 3 <= cols.size() && !ticked_) {  // groups of bars over one axis?
                    auto whole = cols;
                    const auto labels = labels_;
                    const auto known = known_;
                    if (auto c = chart(whole); c && c->grouped) { out.push_back(std::move(*c)); continue; }
                    labels_ = labels, known_ = known;
                }
                for (auto& p : parts) {
                    const float base = base_;
                    if (auto c = chart(p)) out.push_back(std::move(*c)); else if (p.size() >= 4) failed.push_back({base, p});
                }
            }
        }
        // Panels that share the names of one that was read later.
        if (!labels_.empty()) for (auto& [base, p] : failed) { base_ = base; if (auto c = chart(p)) out.push_back(std::move(*c)); }
        return out;
    }

    // Charts of separate marks over a row of names: every kind of mark is a series.
    std::vector<ChartLine> dot_series(const std::vector<ChartLine>& lines, const std::vector<ReadChart>& have);

    // Lines over a common scale: new charts, or further series of the bar charts in `bars`.
    void pies(const std::vector<ChartArea>& areas, std::vector<ReadChart>& out);
    void multiples(std::vector<ReadChart>& out);
    void lines(const std::vector<ChartLine>& in, std::vector<ReadChart>& bars);

private:
    struct Fill { Box b; uint32_t rgb; bool box; };
    const std::vector<TWord>& words_;
    const std::vector<ChartLabel>& slanted_;
    bool flat_;
    std::vector<Box> box_;
    std::vector<std::optional<Number>> num_;
    std::vector<Fill> fills_, marks_, dots_;
    float base_ = 0;
    bool ticked_ = false;  // the last panels have scales of their own
    std::vector<Box> grid_, upright_;
    std::vector<std::pair<float, std::string>> labels_;  // categories of earlier panels
    std::vector<Axis> known_;  // axes of earlier panels, for panels that share one

    Box turn(const Box& b) const { return flat_ ? Box{b.y0, -b.x1, b.y1, -b.x0} : b; }
    Box back(const Box& b) const { return flat_ ? Box{-b.y1, b.x0, -b.y0, b.x1} : b; }

    // Names at an angle that end below `y`, one for each place in `at`; empty when they do not fit. They may all end a little
    // beside their places.
    std::vector<int> slanted_names(const std::vector<float>& at, float slot, float y0, float y1) const {
        std::vector<int> in, best;
        if (flat_ || at.size() < 2) return best;
        for (size_t k = 0; k < slanted_.size(); ++k) {
            const auto& q = slanted_[k];
            if (q.x > at.front() - 1.1f * slot && q.x < at.back() + 1.1f * slot && q.y > y0 && q.y < y1) in.push_back(static_cast<int>(k));
        }
        if (in.size() * 10 < at.size() * 7) return best;
        size_t most = 0;
        float least = 1e9f;
        for (float shift : {0.f, -0.2f, 0.2f, -0.4f, 0.4f}) {
            std::vector<int> got(at.size(), -1);
            std::vector<float> off(at.size(), 0.3f * slot + 0.5f);
            for (int k : in)
                for (size_t g = 0; g < at.size(); ++g)
                    if (const float d = std::abs(slanted_[static_cast<size_t>(k)].x + shift * slot - at[g]); d < off[g]) off[g] = d, got[g] = k;
            size_t n = 0;
            float sum = 0;
            for (size_t g = 0; g < at.size(); ++g) if (got[g] >= 0) ++n, sum += off[g];
            if (n > most || (n == most && sum < least)) most = n, least = sum, best = got;
        }
        if (most * 10 < at.size() * 7) best.clear();
        return best;
    }

    // Takes the columns that stand on the most frequent edge out of `s`. Boxes that touch are parts of a stack.
    std::vector<Column> columns(std::vector<Seg>& s) {
        std::vector<Column> out;
        std::vector<std::pair<float, float>> e;  // edge, x
        for (const auto& q : s) e.push_back({q.b.y1, q.b.x0}), e.push_back({q.b.y0, q.b.x0});
        std::sort(e.begin(), e.end());
        size_t best = 0;
        for (size_t i = 0; i < e.size(); ++i) {
            std::vector<float> xs;
            for (size_t j = i; j < e.size() && e[j].first - e[i].first < 0.7f; ++j) xs.push_back(e[j].second);
            std::sort(xs.begin(), xs.end());
            size_t n = !xs.empty();
            for (size_t k = 1; k < xs.size(); ++k) n += xs[k] - xs[k - 1] > 0.8f;
            if (n > best || (n == best && n > 0 && e[i].first > base_)) best = n, base_ = e[i].first + 0.35f;
        }
        if (best < 3) { s.clear(); return out; }
        std::vector<char> gone(s.size(), 0);
        for (size_t i = 0; i < s.size(); ++i) {
            if (gone[i] || (std::abs(s[i].b.y1 - base_) > 0.8f && std::abs(s[i].b.y0 - base_) > 0.8f)) continue;
            Column c{s[i].b.x0, s[i].b.x1, {s[i]}};
            gone[i] = 1;
            float top = s[i].b.y0, bottom = s[i].b.y1;
            for (bool more = true; more;) {
                more = false;
                for (size_t j = 0; j < s.size(); ++j) {
                    if (gone[j] || std::abs(s[j].b.x0 - c.x0) > 0.7f) continue;
                    if (std::abs(s[j].b.y1 - top) < 1.3f) top = s[j].b.y0;
                    else if (std::abs(s[j].b.y0 - bottom) < 1.3f) bottom = s[j].b.y1;
                    else continue;
                    c.segs.push_back(s[j]);
                    gone[j] = 1;
                    more = true;
                }
            }
            out.push_back(std::move(c));
        }
        std::vector<Seg> rest;
        for (size_t i = 0; i < s.size(); ++i) if (!gone[i]) rest.push_back(s[i]);
        s = std::move(rest);
        std::sort(out.begin(), out.end(), [](const Column& a, const Column& b) { return a.x0 < b.x0; });
        // Overlapping columns are not bars of one chart.
        size_t over = 0;
        for (size_t k = 1; k < out.size(); ++k) over += out[k].x0 < out[k - 1].x1 - 0.35f * (out[k].x1 - out[k].x0);
        if (over * 5 > out.size()) out.clear();
        return out;
    }

    // Charts side by side on one line: an axis or a wide gap stands between them.
    std::vector<std::vector<Column>> panels(const std::vector<Column>& c) {
        std::vector<float> gap;
        for (size_t k = 1; k < c.size(); ++k) gap.push_back(c[k].x0 - c[k - 1].x1);
        const float typ = mid(gap), t = c[0].x1 - c[0].x0;
        std::vector<float> wide = gap;
        std::sort(wide.begin(), wide.end());
        const float usual = std::max({typ, wide[wide.size() * 8 / 10], 0.5f * t});
        std::vector<std::vector<Column>> out(1);
        ticked_ = false;
        for (size_t k = 0; k < c.size(); ++k) {
            if (k > 0) {
                size_t ticks = 0;
                float lo = 1e9f, hi = -1e9f;
                for (const auto& q : c) for (const auto& s : q.segs) lo = std::min(lo, s.b.y0), hi = std::max(hi, s.b.y1);
                for (size_t w = 0; w < box_.size(); ++w)
                    ticks += num_[w] && box_[w].x0 > c[k - 1].x1 - 1 && box_[w].x1 < c[k].x0 + 1 && box_[w].cy() > lo - 30 && box_[w].cy() < hi + 6;
                ticked_ = ticked_ || ticks >= 3;
                if (ticks >= 3 || gap[k - 1] > 2.6f * usual + 6.f) out.emplace_back();
            }
            out.back().push_back(c[k]);
        }
        return out;
    }

    // Numbers in a line beside the plot whose positions and values fit one scale.
    Axis axis(float left, float right, float lo, float hi, float slack = 0.f, int only = 0, bool log = false) {
        const bool cover = slack > 150.f;
        Axis best;
        const float reach = flat_ ? 60.f : 130.f;
        std::vector<int> in;
        for (size_t w = 0; w < box_.size(); ++w) {
            const Box& b = box_[w];
            if (!num_[w] || b.cy() < lo - 0.8f * (hi - lo) - 25 - slack || b.cy() > hi + 0.5f * (hi - lo) + 12 + slack) continue;
            if ((only <= 0 && b.x1 < left + 3 && b.x1 > left - reach) || (only >= 0 && b.x0 > right - 3 && b.x0 < right + reach)) in.push_back(static_cast<int>(w));
        }
        for (int side = 0; side < 3; ++side) {
            auto at = [&](int w) {
                const Box& b = box_[static_cast<size_t>(w)];
                if (side == 0 && !flat_ && words_[static_cast<size_t>(w)].text.back() == ')') return b.x1 - 0.3f * (b.y1 - b.y0);  // the parenthesis of a negative number hangs out
                return side == 0 ? b.x1 : side == 1 ? b.x0 : b.cx();
            };
            std::sort(in.begin(), in.end(), [&](int a, int b) { return at(a) < at(b); });
            for (size_t i = 0; i < in.size();) {
                size_t j = i + 1;
                while (j < in.size() && at(in[j]) - at(in[j - 1]) < (side == 0 && words_[static_cast<size_t>(in[j])].text.back() == ')' ? 1.8f : 0.9f) && at(in[j]) - at(in[i]) < 3.f) ++j;
                std::vector<int> g(in.begin() + static_cast<long>(i), in.begin() + static_cast<long>(j));
                i = j;
                if (g.size() < 3) continue;
                std::sort(g.begin(), g.end(), [&](int a, int b) { return box_[static_cast<size_t>(a)].cy() < box_[static_cast<size_t>(b)].cy(); });
                Axis a = fit(g);
                // Best at the top: a scale that grows downwards, taken only when all of a longer row of numbers agrees.
                if (!a.ok && !flat_ && g.size() >= 5) if (Axis d = fit(g, true); d.ok && d.words.size() == g.size()) a = d;
                if (log && !a.ok) a = fit_log(g);
                if (a.ok) {
                    const float d = std::min(std::abs(a.x - left), std::abs(a.x - right)), bd = std::min(std::abs(best.x - left), std::abs(best.x - right));
                    if (cover) {
                        // Panels above each other have their numbers in one column: the run beside this line is the one that counts.
                        const auto beside = [&](const Axis& q) { const float t = (q.y1 - q.y0) / static_cast<float>(std::max<size_t>(1, q.words.size() - 1)); return q.y0 - 1.2f * t < lo && q.y1 + 1.2f * t > hi; };
                        std::vector<int> rest = g;
                        for (int more = 0; more < 12 && a.ok && !beside(a); ++more) {
                            std::erase_if(rest, [&](int w) { return std::find(a.words.begin(), a.words.end(), w) != a.words.end(); });
                            a = rest.size() >= 3 ? fit(rest) : Axis{};
                        }
                        if (!a.ok) continue;
                    }
                    if (!best.ok || a.words.size() > best.words.size() + 1 || (a.words.size() + 1 >= best.words.size() && d < bd)) best = a;
                }
            }
        }
        if (best.ok) { snap(best, left, right); known_.push_back(best); return best; }
        if (only) return best;
        for (const auto& k : known_) if (k.y0 < lo + 0.3f * (hi - lo) + 10 && k.y1 > base_ - 12) { best = k; best.words.clear(); }
        return best;
    }

    // Labels are rarely centred exactly on their grid lines: use the lines where they stand at a constant distance.
    void snap(Axis& a, float left, float right) const {
        const float dy = (a.y1 - a.y0) / static_cast<float>(a.words.size() - 1);
        std::vector<std::vector<float>> near(a.words.size());
        std::vector<float> all;
        for (size_t k = 0; k < a.words.size(); ++k) {
            const Box& w = box_[static_cast<size_t>(a.words[k])];
            for (const auto& g : grid_) {
                const float d = g.y0 - w.cy();
                if (std::abs(d) > 0.45f * dy || g.x1 < std::min(left, w.x0) - 12 || g.x0 > std::max(right, w.x1) + 12) continue;
                near[k].push_back(d);
                all.push_back(d);
            }
        }
        float best = 0;
        size_t n = 0;
        for (float d : all) {
            size_t c = 0;
            for (const auto& q : near) c += std::any_of(q.begin(), q.end(), [&](float e) { return std::abs(e - d) < 0.35f; });
            if (c > n || (c == n && std::abs(d) < std::abs(best))) n = c, best = d;
        }
        if (n * 10 < a.words.size() * 6 || n < 2) return;
        a.a -= a.b * best;
        a.y0 += best, a.y1 += best;
    }

    // A logarithmic scale: 100, 1000, 10000 or 1000, 2000, 5000, 10000. All numbers of the row have to agree.
    Axis fit_log(const std::vector<int>& g) const {
        Axis a;
        if (g.size() < 3) return a;
        double sy = 0, sv = 0, syy = 0, syv = 0;
        const double n = static_cast<double>(g.size());
        const auto Y = [&](int w) { return static_cast<double>(box_[static_cast<size_t>(w)].cy()); };
        const auto V = [&](int w) { return num_[static_cast<size_t>(w)]->v; };
        for (int w : g) { if (V(w) <= 0) return a; const double l = std::log10(V(w)); sy += Y(w), sv += l, syy += Y(w) * Y(w), syv += Y(w) * l; }
        const double det = n * syy - sy * sy;
        if (det <= 0) return a;
        a.b = (n * syv - sy * sv) / det, a.a = (sv - a.b * sy) / n;
        const double height = Y(g.back()) - Y(g.front());
        if (a.b >= 0 || height < 20 || -a.b * height < 0.9) return a;
        for (int w : g) if (std::abs(a.a + a.b * Y(w) - std::log10(V(w))) > 0.02 * -a.b * height) return a;
        a.log = a.ok = true, a.words = g, a.step = V(g[g.size() - 2]) - V(g.back());
        a.y0 = box_[static_cast<size_t>(g.front())].cy(), a.y1 = box_[static_cast<size_t>(g.back())].cy(), a.x = box_[static_cast<size_t>(g[0])].cx();
        for (int w : g) { const auto& q = *num_[static_cast<size_t>(w)]; if (!q.pre.empty()) a.pre = q.pre; if (!q.post.empty()) a.post = q.post; }
        return a;
    }

    Axis fit(const std::vector<int>& all, bool down = false) const {
        // The longest run of evenly spaced numbers.
        Axis best;
        for (size_t s = 0; s + 2 < all.size(); ++s) {
            std::vector<int> g = {all[s]};
            const auto Y = [&](int w) { return static_cast<double>(box_[static_cast<size_t>(w)].cy()); };
            const auto V = [&](int w) { return num_[static_cast<size_t>(w)]->v; };
            const double dy = Y(all[s + 1]) - Y(all[s]), dv = V(all[s + 1]) - V(all[s]);
            if (dy < 5 || (down ? dv <= 0 : dv >= 0)) continue;
            const double b = dv / dy;
            for (size_t k = s + 1; k < all.size(); ++k) if (std::abs(V(all[s]) + b * (Y(all[k]) - Y(all[s])) - V(all[k])) < 0.09 * std::abs(dv)) g.push_back(all[k]);
            if (g.size() < 3 || g.size() <= best.words.size()) continue;
            double sy = 0, sv = 0, syy = 0, syv = 0;
            const double n = static_cast<double>(g.size());
            for (int w : g) sy += Y(w), sv += V(w), syy += Y(w) * Y(w), syv += Y(w) * V(w);
            Axis a;
            a.b = (n * syv - sy * sv) / (n * syy - sy * sy);
            a.a = (sv - a.b * sy) / n;
            a.step = std::abs(dv);
            a.words = g;
            a.ok = true;
            a.y0 = box_[static_cast<size_t>(g.front())].cy(), a.y1 = box_[static_cast<size_t>(g.back())].cy(), a.x = box_[static_cast<size_t>(g[0])].cx();
            for (int w : g) {
                const auto& q = *num_[static_cast<size_t>(w)];
                if (!q.pre.empty()) a.pre = q.pre;
                if (!q.post.empty()) a.post = q.post;
                a.decimals = std::max(a.decimals, q.decimals);
            }
            best = a;
        }
        return best;
    }

    // Values printed in or at the end of the bars.
    // The numbers inside of the bars may belong to a line that crosses them: then the ones at the ends of the bars agree with the axis.
    size_t printed(std::vector<Column>& c, std::vector<int>& used, std::string& pre, std::string& post, int& decimals, const Axis& ax) {
        const auto before = c;
        const auto had = used;
        const size_t n = printed(c, used, pre, post, decimals, ax, false);
        if (!n || !ax.ok || ax.log || std::any_of(c.begin(), c.end(), [](const Column& q) { return q.segs.size() > 1; })) return n;
        auto agrees = [&](const std::vector<Column>& q) {
            std::vector<float> v;
            for (const auto& col : q) if (const Seg& s = col.segs[0]; s.printed && s.value && std::abs(s.b.y1 - s.b.y0) > 4) v.push_back(static_cast<float>(std::abs(*s.value) / std::max(1e-9, std::abs(ax.b * (s.b.y1 - s.b.y0)))));
            return v.size() >= 3 && mid(v) > 0.8f && mid(v) < 1.25f;
        };
        if (agrees(c)) return n;
        auto other = before;
        auto now = had;
        std::string a, z;
        int d = 0;
        const size_t m = printed(other, now, a, z, d, ax, true);
        if (m * 10 < n * 8 || !agrees(other)) return n;
        c = std::move(other), used = std::move(now), pre = a, post = z, decimals = d;
        return m;
    }

    size_t printed(std::vector<Column>& c, std::vector<int>& used, std::string& pre, std::string& post, int& decimals, const Axis& ax, bool outside) {
        struct Hit { float d; int w; Seg* s; };
        std::vector<Hit> hits;
        const std::set<int> ticks(ax.words.begin(), ax.words.end());
        for (auto& col : c) {
            float top = 1e9f, bottom = -1e9f;
            for (const auto& s : col.segs) top = std::min(top, s.b.y0), bottom = std::max(bottom, s.b.y1);
            for (size_t w = 0; w < box_.size(); ++w) {
                const Box& b = box_[w];
                const float half = 0.5f * (b.x1 - b.x0), hw = b.y1 - b.y0;
                if (!num_[w] || ticks.count(static_cast<int>(w)) || std::abs(b.cx() - 0.5f * (col.x0 + col.x1)) > std::max(0.45f * (col.x1 - col.x0) + 1.f, flat_ ? 0.f : 0.3f * half)) continue;
                for (auto& s : col.segs) {
                    const bool in = b.cy() > s.b.y0 - 0.5f && b.cy() < s.b.y1 + 0.5f;
                    if (in && outside) continue;
                    if (in) hits.push_back({0.1f * std::abs(b.cy() - s.b.cy()), static_cast<int>(w), &s});
                    else if (col.segs.size() == 1 || (s.b.y1 - s.b.y0 < hw)) {
                        const float d = s.b.y1 <= base_ + 1 ? std::min(std::abs(s.b.y0 - b.y1), 1e9f) : std::abs(b.y0 - s.b.y1);
                        if (d < std::max(10.f, 0.9f * std::min(hw, 12.f)) && (b.y1 < top + 3 || b.y0 > bottom - 3)) hits.push_back({20 + d, static_cast<int>(w), &s});
                    }
                }
            }
        }
        std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.d < b.d; });
        std::set<int> taken;
        std::vector<std::pair<Seg*, int>> got;
        for (const auto& h : hits) {
            if (h.s->printed || taken.count(h.w)) continue;
            h.s->printed = true;
            h.s->value = num_[static_cast<size_t>(h.w)]->v;
            taken.insert(h.w);
            got.push_back({h.s, h.w});
        }
        // Real values grow with the bars: in proportion, or in a line when the axis does not start at zero.
        std::vector<std::pair<double, double>> lv;  // length, value
        for (const auto& [s, w] : got) if (s->b.y1 - s->b.y0 > 4 && std::abs(*s->value) > 0) lv.push_back({s->b.y1 - s->b.y0, std::abs(*s->value)});
        size_t segs = 0;
        for (const auto& col : c) segs += col.segs.size();
        std::vector<float> r;
        for (const auto& [l, v] : lv) r.push_back(static_cast<float>(v / l));
        double slope = mid(r), offset = 0;
        auto count = [&](double b, double a) { size_t n = 0; for (const auto& [l, v] : lv) n += std::abs(a + b * l - v) < 0.12 * std::abs(v) + 1e-9; return n; };
        size_t good = count(slope, 0);
        double spread = 0;
        if (good * 10 < lv.size() * 7 && lv.size() >= 3) {
            double sl = 0, sv = 0, sll = 0, slv = 0, svv = 0;
            const double n = static_cast<double>(lv.size());
            for (const auto& [l, v] : lv) sl += l, sv += v, sll += l * l, slv += l * v, svv += v * v;
            const double dl = n * sll - sl * sl, dv = n * svv - sv * sv, cov = n * slv - sl * sv;
            if (dl > 0 && dv > 0 && cov > 0) {
                const double rho = cov / std::sqrt(dl * dv);
                if (rho > 0.97) slope = cov / dl, offset = (sv - slope * sl) / n, good = lv.size();
                else if (rho > 0.75 && got.size() * 10 >= segs * 9) good = lv.size(), spread = 1e9;  // not drawn to scale, but every bar has its number
            }
        }
        const bool fits = lv.size() >= 2 && good * 10 >= lv.size() * 7;
        for (const auto& [s, w] : got) {
            const double len = s->b.y1 - s->b.y0, want = offset + slope * len;
            if (!fits || std::abs(std::abs(*s->value) - want) > 0.25 * std::abs(want) + 2.5 * slope + spread) { s->printed = false; s->value.reset(); continue; }
            const auto& q = *num_[static_cast<size_t>(w)];
            used.push_back(w);
            if (!q.pre.empty()) pre = q.pre;
            if (!q.post.empty()) post = q.post;
            decimals = std::max(decimals, q.decimals);
            if (s->b.y0 >= base_ - 0.8f && s->b.y1 > base_ + 0.8f && *s->value > 0) *s->value = -*s->value;  // hangs down
        }
        if (!fits) return 0;
        size_t n = 0;
        for (auto& col : c) for (auto& s : col.segs) n += s.printed;
        if (n * 2 >= segs)
            for (auto& col : c)
                for (auto& s : col.segs) if (!s.printed) s.value = (s.b.y1 > base_ + 0.8f && s.b.y0 >= base_ - 0.8f ? -1.0 : 1.0) * (offset + slope * (s.b.y1 - s.b.y0));
        return n * 2 >= segs ? n : 0;
    }

    // Reading order of the words of one label.
    std::string label(std::vector<int> w) const {
        size_t tall = 0;
        for (int k : w) { const auto& q = words_[static_cast<size_t>(k)]; tall += q.text.size() >= 3 && q.y1 - q.y0 > 1.4f * (q.x1 - q.x0); }
        const bool up = tall * 2 > w.size() || (tall > 0 && !flat_);  // turned text runs upwards
        std::sort(w.begin(), w.end(), [&](int a, int b) {
            const auto &p = words_[static_cast<size_t>(a)], &q = words_[static_cast<size_t>(b)];
            if (up) return std::abs(p.x0 - q.x0) > 0.6f * std::min(p.x1 - p.x0, q.x1 - q.x0) ? p.x0 < q.x0 : p.y0 > q.y0;
            const float ov = std::min(p.y1, q.y1) - std::max(p.y0, q.y0);
            return ov > 0.5f * std::min(p.y1 - p.y0, q.y1 - q.y0) ? p.x0 < q.x0 : p.y0 < q.y0;
        });
        std::string t;
        for (int k : w) t += (t.empty() ? "" : " ") + words_[static_cast<size_t>(k)].text;
        return t;
    }

    // Categories in two levels: "Q1 Q2 Q3 Q4" above "2023", months above the names of countries. Every name in the second row is
    // centred below a run of the first. The runs are taken when names repeat without them, or when lines set them apart.
    bool two_levels(std::vector<std::string>& names, std::vector<std::vector<int>>& cat, const std::vector<float>& at, float slot, float base, const std::vector<int>& used, float low = 0) const {  // low: where names at an angle end
        const size_t n = names.size();
        if (flat_ || n < 4 || cat.size() != n) return false;
        std::vector<float> tops, ends;
        for (const auto& q : cat) for (int w : q) tops.push_back(box_[static_cast<size_t>(w)].y0);
        if (tops.size() * 10 < n * 7 && low <= 0) return false;
        const float first = low > 0 ? -1e9f : *std::min_element(tops.begin(), tops.end());
        float end = low > 0 ? low : -1e9f;
        for (const auto& q : cat) for (int w : q) if (const Box& b = box_[static_cast<size_t>(w)]; b.y0 <= first + 5) end = std::max(end, b.y1);
        // Turned names of different lengths may begin or end at one height.
        size_t turned = 0;
        for (const auto& q : cat) for (int w : q) { const Box& b = box_[static_cast<size_t>(w)]; turned += b.y1 - b.y0 > 1.3f * (b.x1 - b.x0) && words_[static_cast<size_t>(w)].text.size() >= 3; }
        if (turned * 2 > n) for (const auto& q : cat) for (int w : q) if (const Box& b = box_[static_cast<size_t>(w)]; b.y1 - b.y0 > 1.3f * (b.x1 - b.x0)) end = std::max(end, b.y1);
        std::vector<int> in;
        float top = 1e9f;
        const std::set<int> busy(used.begin(), used.end());
        auto free = [&](size_t w) { const Box& b = box_[w]; return !busy.count(static_cast<int>(w)) && b.y0 > end - 2.5f && b.y0 < end + 28 && b.cx() > at.front() - 0.8f * slot && b.cx() < at.back() + 0.8f * slot && b.y1 - b.y0 < 1.5f * std::max(b.x1 - b.x0, 6.f); };
        for (size_t w = 0; w < box_.size(); ++w) if (free(w)) top = std::min(top, box_[w].y0);
        for (size_t w = 0; w < box_.size(); ++w) if (free(w) && box_[w].y0 < top + 3.5f) in.push_back(static_cast<int>(w));
        std::sort(in.begin(), in.end(), [&](int a, int b) { return box_[static_cast<size_t>(a)].x0 < box_[static_cast<size_t>(b)].x0; });
        struct Name { std::vector<int> w; Box b; };
        std::vector<Name> g;
        for (int w : in) {
            const Box& b = box_[static_cast<size_t>(w)];
            if (!g.empty() && b.x0 - g.back().b.x1 < 0.45f * (b.y1 - b.y0)) g.back().w.push_back(w), g.back().b.x1 = std::max(g.back().b.x1, b.x1), g.back().b.y1 = std::max(g.back().b.y1, b.y1);
            else g.push_back({{w}, b});
        }
        const size_t m = g.size();
        if (m < 2 || m * 2 > n) return false;
        // A note below the chart is a line of running text: long pieces, or words that go on beyond the plot.
        for (const auto& q : g) if (q.w.size() > 4) return false;
        for (size_t w = 0; w < box_.size(); ++w)
            if (const Box& b = box_[w]; std::abs(b.y0 - top) < 3.5f && std::find(in.begin(), in.end(), static_cast<int>(w)) == in.end() &&
                ((b.x1 <= g.front().b.x0 + 1 && g.front().b.x0 - b.x1 < 0.7f * (b.y1 - b.y0)) || (b.x0 >= g.back().b.x1 - 1 && b.x0 - g.back().b.x1 < 0.7f * (b.y1 - b.y0)))) return false;
        for (size_t w = 0; w < box_.size(); ++w)  // "United / Kingdom"
            for (auto& q : g)
                if (const Box& b = box_[w]; !busy.count(static_cast<int>(w)) && std::find(q.w.begin(), q.w.end(), static_cast<int>(w)) == q.w.end() && b.y0 >= q.b.y1 - 2 && b.y0 < q.b.y1 + 0.25f * (b.y1 - b.y0) && std::abs(b.cx() - q.b.cx()) < 0.3f * slot + 2) { q.w.push_back(static_cast<int>(w)), q.b.y1 = b.y1; break; }
        // Runs whose middles are closest to the names.
        std::vector<std::vector<float>> cost(m + 1, std::vector<float>(n + 1, 1e9f));
        std::vector<std::vector<size_t>> from(m + 1, std::vector<size_t>(n + 1, 0));
        cost[0][0] = 0;
        for (size_t k = 1; k <= m; ++k)
            for (size_t j = k; j <= n; ++j)
                for (size_t i = k - 1; i < j; ++i)
                    if (const float off = std::abs(0.5f * (at[i] + at[j - 1]) - g[k - 1].b.cx()); off < 0.6f * slot + 1 && cost[k - 1][i] + off < cost[k][j]) cost[k][j] = cost[k - 1][i] + off, from[k][j] = i;
        if (cost[m][n] > 1e8f) return false;
        std::vector<size_t> cut(m + 1, n);
        for (size_t k = m; k > 0; --k) cut[k - 1] = from[k][cut[k]];
        size_t ruled = 0;
        for (size_t k = 1; k < m; ++k) {
            const float x = 0.5f * (at[cut[k] - 1] + at[cut[k]]);
            ruled += std::any_of(upright_.begin(), upright_.end(), [&](const Box& u) { return std::abs(u.x0 - x) < 0.35f * slot && u.y0 < end && u.y1 > end - 2 && u.y1 > base + 5; });
        }
        const std::set<std::string> before(names.begin(), names.end());
        if (before.size() == n && ruled + 1 < m) return false;
        std::vector<std::string> now(n);
        auto lower = cat;
        for (size_t k = 0; k < m; ++k)
            for (size_t i = cut[k]; i < cut[k + 1]; ++i) {
                std::erase_if(lower[i], [&](int w) { return std::any_of(g.begin(), g.end(), [&](const Name& q) { return std::find(q.w.begin(), q.w.end(), w) != q.w.end(); }); });
                now[i] = label(g[k].w) + (lower[i].empty() ? names[i].empty() ? "" : " " + names[i] : " " + label(lower[i]));
            }
        if (before.size() < n && std::set<std::string>(now.begin(), now.end()).size() <= before.size()) return false;
        names = std::move(now), cat = std::move(lower);
        for (const auto& q : g) cat[0].insert(cat[0].end(), q.w.begin(), q.w.end());
        return true;
    }

    std::optional<ReadChart> chart(std::vector<Column>& c) {
        if (c.size() < 2) return std::nullopt;
        const bool pair = c.size() == 2;
        float lo = 1e9f, hi = -1e9f, longest = 0;
        std::set<int> lens;
        std::map<uint32_t, size_t> colours;
        size_t segs = 0;
        for (const auto& q : c)
            for (const auto& s : q.segs) {
                lo = std::min(lo, s.b.y0), hi = std::max(hi, s.b.y1), longest = std::max(longest, s.b.y1 - s.b.y0);
                lens.insert(static_cast<int>(std::lround((s.b.y1 - s.b.y0) * 1.2f)));
                ++colours[s.rgb], ++segs;
            }
        if (lens.size() < (pair ? 2u : 3u) || longest < (pair ? 25.f : 12.f) || hi - lo < 15.f) return std::nullopt;  // cells of a table, or marks

        ReadChart out;
        std::string pre, post;
        int decimals = 0;
        Axis ax = axis(c.front().x0, c.back().x1, lo, hi, 0.f, flat_ ? 0 : -1);  // with two scales the bars mostly use the left one
        if (!ax.ok && !flat_) ax = axis(c.front().x0, c.back().x1, lo, hi);
        const size_t labelled = printed(c, out.used, pre, post, decimals, ax);
        if (!labelled) {
            if (!ax.ok) return std::nullopt;
            pre = ax.pre, post = ax.post;
            // A pixel is about a two-hundredth of a tick: more digits than that say nothing.
            decimals = std::clamp(static_cast<int>(std::ceil(-std::log10(ax.step * 0.02))), 0, 6);
            const double zero = ax.a + ax.b * base_;
            const double from = std::abs(zero) < 0.2 * ax.step ? zero : 0.0;  // small offset between the label and its grid line
            for (auto& q : c)
                for (auto& s : q.segs) {
                    if (q.segs.size() == 1) s.value = s.b.y1 > base_ + 0.8f && s.b.y0 >= base_ - 0.8f ? ax.a + ax.b * s.b.y1 - from : ax.a + ax.b * s.b.y0 - from;
                    else s.value = -ax.b * (s.b.y1 - s.b.y0) * (s.b.y1 > base_ + 0.8f && s.b.y0 >= base_ - 0.8f ? -1 : 1);
                }
        }
        if (pair && !ax.ok) return std::nullopt;  // two boxes with numbers in them are not enough
        out.used.insert(out.used.end(), ax.words.begin(), ax.words.end());

        // --- groups of columns that share a category
        const bool stacked = std::any_of(c.begin(), c.end(), [](const Column& q) { return q.segs.size() > 1; });
        std::vector<std::vector<size_t>> groups;
        std::vector<uint32_t> order;  // colours of the series
        if (!stacked && colours.size() > 1) {
            std::set<uint32_t> in;
            for (size_t k = 0; k < c.size(); ++k) {
                const uint32_t q = c[k].segs[0].rgb;
                const float gap = k ? c[k].x0 - c[k - 1].x1 : 0.f, t = c[k].x1 - c[k].x0;
                if (k == 0 || in.count(q) || gap > 1.3f * t + 1) groups.emplace_back(), in.clear();
                groups.back().push_back(k);
                in.insert(q);
            }
            size_t widest = 0;
            for (const auto& g : groups) widest = std::max(widest, g.size());
            size_t main = 0;
            for (const auto& [q, n] : colours) main += n * 4 >= groups.size();
            // One highlighted bar does not make a second series, and a highlighted group keeps the series of the others.
            if (widest < 2 || groups.size() < 2 || main < 2) groups.clear();
            else if (main < colours.size()) {
                std::vector<uint32_t> usual;
                for (const auto& g : groups) {
                    bool all = g.size() == main;
                    for (size_t k : g) all = all && colours[c[k].segs[0].rgb] * 4 >= groups.size();
                    if (all) { for (size_t k : g) usual.push_back(c[k].segs[0].rgb); break; }
                }
                if (!usual.empty()) for (const auto& g : groups) if (g.size() == main) for (size_t k = 0; k < main; ++k) if (colours[c[g[k]].segs[0].rgb] * 4 < groups.size()) c[g[k]].segs[0].rgb = usual[k];
            }
        }
        // Evenly spaced bars in several colours are one row of categories, coloured by class: a column for every class.
        bool classes = false;
        if (!groups.empty() && c.size() >= 6) {
            std::vector<float> gap;
            for (size_t k = 1; k < c.size(); ++k) gap.push_back(c[k].x0 - c[k - 1].x1);
            const auto [least, most] = std::minmax_element(gap.begin(), gap.end());
            std::set<std::vector<uint32_t>> kinds;  // real groups repeat their colours in one order
            for (const auto& g : groups) { std::vector<uint32_t> v; for (size_t k : g) v.push_back(c[k].segs[0].rgb); kinds.insert(v); }
            if (*most - *least < 0.35f * (c[0].x1 - c[0].x0) && *least > 0.08f * (c[0].x1 - c[0].x0) && kinds.size() * 2 > groups.size()) groups.clear(), classes = true;
        }
        const bool multi = !groups.empty();
        if (!multi) for (size_t k = 0; k < c.size(); ++k) groups.push_back({k});
        if (groups.size() < 2) return std::nullopt;
        if (multi || stacked || classes) {
            for (const auto& g : groups)
                for (size_t k : g) {
                    auto s = c[k].segs;
                    std::sort(s.begin(), s.end(), [](const Seg& a, const Seg& b) { return a.b.y0 > b.b.y0; });
                    for (const auto& q : s) if (std::find(order.begin(), order.end(), q.rgb) == order.end()) order.push_back(q.rgb);
                }
            if (order.size() > 12) return std::nullopt;
        }

        // --- category labels: the first words below the plot, or left of flat bars
        std::vector<float> at, edge;
        for (const auto& g : groups) at.push_back(0.5f * (c[g.front()].x0 + c[g.back()].x1));
        for (size_t k = 0; k + 1 < at.size(); ++k) edge.push_back(0.5f * (at[k] + at[k + 1]));
        const float slot = at.size() > 1 ? mid([&] { std::vector<float> d; for (size_t k = 1; k < at.size(); ++k) d.push_back(at[k] - at[k - 1]); return d; }()) : 30.f;
        const std::set<int> busy(out.used.begin(), out.used.end());
        std::vector<std::vector<int>> cat(groups.size());
        auto slot_of = [&](float x) { return static_cast<size_t>(std::upper_bound(edge.begin(), edge.end(), x) - edge.begin()); };
        std::vector<int> band;
        for (size_t w = 0; w < box_.size(); ++w) {
            const Box& b = box_[w];
            if (busy.count(static_cast<int>(w)) || b.cx() < at.front() - 0.6f * slot || b.cx() > at.back() + 0.6f * slot) continue;
            if (b.y0 > base_ - 2.f - 0.3f * (b.y1 - b.y0) && b.y0 < (flat_ ? hi + 260.f : std::max(hi + 70.f, ax.ok ? ax.y1 + 25.f : 0.f))) band.push_back(static_cast<int>(w));
        }
        const auto tilted = slanted_names(at, slot, std::min(base_, hi) - 4.f, hi + 70.f);
        if (tilted.empty()) for (float from : {hi - 1.5f, base_ - 1.5f}) {  // under the lowest bar; else at the base line
            for (auto& q : cat) q.clear();
            std::vector<int> b2;
            for (int w : band) if (box_[static_cast<size_t>(w)].cy() > from) b2.push_back(w);
            std::sort(b2.begin(), b2.end(), [&](int a, int b) { return box_[static_cast<size_t>(a)].y0 < box_[static_cast<size_t>(b)].y0; });
            std::vector<float> end(groups.size(), -1e9f);
            float first = b2.empty() ? 0 : box_[static_cast<size_t>(b2[0])].y0;
            const float far = flat_ ? 120.f : 16.f;  // names beside flat bars may all begin at the left
            for (int w : b2) {
                const Box& b = box_[static_cast<size_t>(w)];
                const size_t s = slot_of(b.cx());
                const float hw = std::min(b.y1 - b.y0, 14.f);
                if (cat[s].empty() ? b.y0 > first + far : b.y0 > end[s] + (flat_ ? 0.9f * std::min(b.x1 - b.x0, 14.f) : 0.45f * hw)) continue;
                cat[s].push_back(w);
                end[s] = std::max(end[s], b.y1);
            }
            size_t have = 0;
            for (const auto& q : cat) have += !q.empty();
            if (have * 10 >= groups.size() * 7) break;
        }
        std::vector<std::string> names(groups.size());
        size_t have = 0;
        for (size_t k = 0; k < cat.size(); ++k) {
            if (tilted.empty()) names[k] = label(cat[k]);
            else if (tilted[k] >= 0) names[k] = slanted_[static_cast<size_t>(tilted[k])].text, cat[k] = slanted_[static_cast<size_t>(tilted[k])].words;
            have += !names[k].empty();
        }
        if (have * 10 < groups.size() * 7 && !flat_ && groups.size() >= 6) {  // only every second, third or fifth year has a label
            // Years in one row that grow evenly with their place: every bar gets the year of its own place.
            std::map<int, std::vector<int>> rows;
            for (int w : band) {
                const std::string& t = words_[static_cast<size_t>(w)].text;
                if (year_of(t)) rows[static_cast<int>(std::lround(box_[static_cast<size_t>(w)].cy() / 2))].push_back(w);
            }
            for (auto it = rows.begin(); it != rows.end(); ++it) {
                std::vector<int> row = it->second;
                if (const auto next = std::next(it); next != rows.end() && next->first == it->first + 1) row.insert(row.end(), next->second.begin(), next->second.end());
                if (row.size() < 3) continue;
                double sx = 0, sy = 0, sxx = 0, sxy = 0;
                const double n = static_cast<double>(row.size());
                const auto X = [&](int w) { return static_cast<double>(box_[static_cast<size_t>(w)].cx()); };
                const auto V = [&](int w) { return static_cast<double>(year_of(words_[static_cast<size_t>(w)].text)); };
                for (int w : row) sx += X(w), sy += V(w), sxx += X(w) * X(w), sxy += X(w) * V(w);
                const double det = n * sxx - sx * sx;
                if (det <= 0) continue;
                const double per = (n * sxy - sx * sy) / det, zero = (sy - per * sx) / n;
                if (per <= 0 || !std::all_of(row.begin(), row.end(), [&](int w) { return std::abs(zero + per * X(w) - V(w)) < 0.35; })) continue;
                std::vector<double> year;
                float off = 0;
                for (float x : at) year.push_back(zero + per * x), off += static_cast<float>(year.back() - std::round(year.back()));
                off /= static_cast<float>(at.size());
                bool fits = std::abs(off) < 0.35f;
                for (size_t k = 0; k < year.size() && fits; ++k) {
                    fits = std::abs(year[k] - off - std::round(year[k] - off)) < 0.25 && (k == 0 || std::lround(year[k] - off) > std::lround(year[k - 1] - off));
                }
                if (!fits) continue;
                have = names.size();
                for (size_t k = 0; k < names.size(); ++k) names[k] = like_year(static_cast<int>(std::lround(year[k] - off)), words_[static_cast<size_t>(row[0])].text), cat[k].clear();
                cat[0] = row;
                break;
            }
        }
        if (have * 10 < groups.size() * 7 || have < 2) {  // panels in a row share the labels of the first one
            have = 0;
            for (size_t k = 0; k < names.size(); ++k) {
                cat[k].clear(), names[k].clear();
                for (const auto& [x, s] : labels_) if (std::abs(x - at[k]) < 0.25f * slot + 0.5f) { names[k] = s, ++have; break; }
            }
        } else for (size_t k = 0; k < names.size(); ++k) if (!names[k].empty()) labels_.push_back({at[k], names[k]});
        if (have * 10 < groups.size() * 7 || have < 2 || (pair && (names[0] == names[1] || cat[0].empty() || cat[1].empty()))) return std::nullopt;

        float low = 0;
        for (int k : tilted) if (k >= 0) low = std::max(low, slanted_[static_cast<size_t>(k)].end);
        if (tilted.empty() || low > 0) out.grouped = two_levels(names, cat, at, slot, base_, out.used, low);

        // --- legend
        const bool single = order.empty();
        if (single) order.push_back(std::max_element(colours.begin(), colours.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first);
        std::vector<std::string> series(order.size());
        if (!order.empty()) {
            for (size_t k = 0; k < order.size(); ++k) {
                float best = 1e9f;
                std::vector<int> bw;
                for (const auto& f : fills_) {
                    const Box r = back(f.b);
                    const float w = r.x1 - r.x0, h = r.y1 - r.y0;
                    if (f.rgb != order[k] || w > 34 || h > 16 || w < 1.5f || h < 0.8f) continue;
                    if (f.box && std::any_of(c.begin(), c.end(), [&](const Column& q) { return std::any_of(q.segs.begin(), q.segs.end(), [&](const Seg& s) { return std::abs(s.b.x0 - f.b.x0) < 0.4f && std::abs(s.b.y0 - f.b.y0) < 0.4f; }); })) continue;
                    std::vector<int> ws = right_of(r);
                    if (ws.empty()) continue;
                    const Box p = back({c.front().x0, ax.ok ? std::min(lo, ax.y0) : lo, c.back().x1, hi});
                    const float d = std::max({0.f, p.x0 - r.x1, r.x0 - p.x1}) + std::max({0.f, p.y0 - r.y1, r.y0 - p.y1});
                    if (d < best && d < 170) best = d, bw = ws;
                }
                if (bw.empty()) continue;
                for (int w : bw) series[k] += (series[k].empty() ? "" : " ") + words_[static_cast<size_t>(w)].text;
                out.used.insert(out.used.end(), bw.begin(), bw.end());
            }
        }
        for (const auto& q : cat) out.used.insert(out.used.end(), q.begin(), q.end());

        // --- the table
        out.rows.push_back({""});
        for (size_t k = 0; k < series.size(); ++k) out.rows[0].push_back(series[k].empty() ? (series.size() == 1 ? "Value" : "Series " + std::to_string(k + 1)) : series[k]);
        for (size_t g = 0; g < groups.size(); ++g) {
            if (names[g].empty()) continue;
            std::vector<std::string> row(1 + series.size());
            row[0] = names[g];
            for (size_t k : groups[g])
                for (const auto& s : c[k].segs) {
                    const size_t at_col = single ? 0 : static_cast<size_t>(std::find(order.begin(), order.end(), s.rgb) - order.begin());
                    if (s.value) row[1 + at_col] = print(*s.value, decimals, pre, post);
                }
            out.rows.push_back(std::move(row));
        }
        Box r{c.front().x0, lo, c.back().x1, hi};
        for (int w : out.used) { const Box& b = box_[static_cast<size_t>(w)]; r = {std::min(r.x0, b.x0), std::min(r.y0, b.y0), std::max(r.x1, b.x1), std::max(r.y1, b.y1)}; }
        r = back(r);
        out.x0 = r.x0, out.y0 = r.y0, out.x1 = r.x1, out.y1 = r.y1;
        for (size_t g = 0; g < groups.size(); ++g) if (!names[g].empty()) out.at.push_back(at[g]);
        out.base = base_, out.slot = slot;
        marks(out, {c.front().x0, lo, c.back().x1, hi}, colours);
        if (flat_) out.at.clear();
        return out;
    }

    // Further series drawn as marks over the bars: diamonds, triangles, dots, one of each kind per category.
    void marks(ReadChart& out, const Box& plot, const std::map<uint32_t, size_t>& bars) {
        struct Kind { uint32_t rgb; float w, h; std::vector<Box> b; };
        std::vector<Kind> kinds;
        for (const auto& f : marks_) {
            const float w = f.b.x1 - f.b.x0, h = f.b.y1 - f.b.y0;
            auto it = std::find_if(kinds.begin(), kinds.end(), [&](const Kind& k) { return k.rgb == f.rgb && std::abs(k.w - w) < 0.45f && std::abs(k.h - h) < 0.45f; });
            if (it == kinds.end()) kinds.push_back({f.rgb, w, h, {}}), it = kinds.end() - 1;
            if (std::none_of(it->b.begin(), it->b.end(), [&](const Box& o) { return std::abs(o.cx() - f.b.cx()) < 0.5f && std::abs(o.cy() - f.b.cy()) < 0.5f; })) it->b.push_back(f.b);
        }
        std::vector<Box> known;  // an outline and its filling are one mark
        const size_t n = out.at.size();
        // Marks with an entry in the legend first: the outline of a mark often has a colour of its own.
        auto entry = [&](const Kind& k, bool same_size, std::vector<int>& words) {
            float bd = 200.f;
            const Box p = back(plot), *found = nullptr;
            for (const auto& f : marks_) {
                const float w = f.b.x1 - f.b.x0, h = f.b.y1 - f.b.y0;
                if (f.rgb != k.rgb || (same_size && (std::abs(k.w - w) > 0.45f || std::abs(k.h - h) > 0.45f))) continue;
                const Box r = back(f.b);
                const float d = std::max({0.f, p.x0 - r.x1, r.x0 - p.x1}) + std::max({0.f, p.y0 - r.y1, r.y0 - p.y1});
                if (d >= bd) continue;
                auto q = right_of(r);
                if (q.empty() || num_[static_cast<size_t>(q[0])]) continue;
                bd = d, words = std::move(q), found = &f.b;
            }
            return found;
        };
        std::stable_sort(kinds.begin(), kinds.end(), [&](const Kind& a, const Kind& b) {
            std::vector<int> wa, wb;
            const bool na = a.b.size() * 2 >= n && (entry(a, true, wa) || entry(a, false, wa)), nb = b.b.size() * 2 >= n && (entry(b, true, wb) || entry(b, false, wb));
            return na > nb;
        });
        for (const auto& k : kinds) {
            std::vector<float> y(n, 1e9f);
            size_t got = 0, twice = 0, old = 0;
            for (const auto& b : k.b) {
                size_t best = n;
                float d = std::min(0.3f * out.slot + 0.3f, 8.f);
                for (size_t g = 0; g < n; ++g) if (std::abs(out.at[g] - b.cx()) < d) d = std::abs(out.at[g] - b.cx()), best = g;
                if (best == n || b.cy() < plot.y0 - 0.8f * (plot.y1 - plot.y0) - 20 || b.cy() > plot.y1 + 0.5f * (plot.y1 - plot.y0) + 10) continue;
                if (y[best] < 1e8f) { ++twice; continue; }
                y[best] = b.cy(), ++got;
                old += std::any_of(known.begin(), known.end(), [&](const Box& o) { return std::abs(o.cx() - b.cx()) < 0.8f && std::abs(o.cy() - b.cy()) < 0.8f; });
            }
            if (got < 3 || got * 10 < n * 6 || twice * 6 > got || old * 2 > got) continue;
            std::set<int> levels;
            for (float v : y) if (v < 1e8f) levels.insert(static_cast<int>(std::lround(v)));
            if (levels.size() < 3) continue;
            // Name: the same mark in the legend; a mark that touches the row of categories is taken for one of them.
            std::string name;
            std::vector<int> words;
            const Box* patch = entry(k, true, words);
            if (!patch) patch = entry(k, false, words);
            if (patch) for (size_t g = 0; g < n; ++g) if (std::abs(y[g] - patch->cy()) < 0.1f && std::abs(out.at[g] - patch->cx()) < 0.3f * out.slot + 0.3f) y[g] = 1e9f;
            for (int w : words) name += (name.empty() ? "" : " ") + words_[static_cast<size_t>(w)].text;
            const bool far = !flat_ && (name.find("right") != std::string::npos || name.find("Right") != std::string::npos || name.find("RHS") != std::string::npos || name.find("rhs") != std::string::npos);
            Axis ax = axis(plot.x0, plot.x1, plot.y0, plot.y1, far ? 40.f : 0.f, flat_ ? 0 : far ? 1 : -1);
            if (!ax.ok && !flat_) ax = axis(plot.x0, plot.x1, plot.y0, plot.y1);
            if (!ax.ok) continue;
            if (name.empty() && bars.count(k.rgb)) continue;
            const int dec = std::clamp(static_cast<int>(std::ceil(-std::log10(ax.step * 0.02))), 0, 6);
            out.rows[0].push_back(name.empty() ? "Series " + std::to_string(out.rows[0].size()) : name);
            for (size_t g = 0; g < n; ++g) out.rows[g + 1].push_back(y[g] > 1e8f ? "" : print(ax.a + ax.b * y[g], dec, ax.pre, ax.post));
            out.used.insert(out.used.end(), words.begin(), words.end());
            for (const auto& b : k.b) known.push_back(b);
        }
    }

    // Words of a legend entry on the right of its colour patch, in page coordinates.
    std::vector<int> right_of(const Box& r) const {
        std::vector<int> in;
        for (size_t w = 0; w < words_.size(); ++w) {
            const auto& q = words_[w];
            const float cy = 0.5f * (q.y0 + q.y1);
            if (q.x0 > r.x1 - 1 && q.x0 < r.x1 + 220 && std::abs(cy - r.cy()) < 0.45f * (q.y1 - q.y0)) in.push_back(static_cast<int>(w));
        }
        std::sort(in.begin(), in.end(), [&](int a, int b) { return words_[static_cast<size_t>(a)].x0 < words_[static_cast<size_t>(b)].x0; });
        std::vector<int> out;
        float end = r.x1;
        for (int w : in) {
            const auto& q = words_[static_cast<size_t>(w)];
            const float h = q.y1 - q.y0;
            if (q.x0 - end > (out.empty() ? std::max(14.f, 1.3f * h) : 0.55f * h)) break;
            bool patch = false;  // the next entry begins
            for (const auto& f : fills_) {
                const Box b = back(f.b);
                patch = patch || (!out.empty() && b.x1 - b.x0 < 34 && b.y1 - b.y0 < 16 && b.x0 > end - 1 && b.x1 < q.x0 + 1 && std::abs(b.cy() - r.cy()) < 0.5f * h);
            }
            if (patch) break;
            out.push_back(w);
            end = q.x1;
        }
        return out;
    }
};

// Strokes of one colour that go on where the last one ended are one line. Grid lines and frames are left out.
std::vector<ChartLine> joined(const std::vector<ChartLine>& in) {
    std::vector<ChartLine> out;
    for (const auto& l : in) {
        if (l.p.size() < 2) continue;
        bool done = false;
        for (size_t k = out.size(); k-- > 0 && out.size() - k < 60 && !done;) {
            auto& o = out[k];
            if (o.rgb != l.rgb || std::abs(o.width - l.width) > 0.05f) continue;
            const auto close = [](const std::pair<float, float>& a, const std::pair<float, float>& b) { return std::abs(a.first - b.first) < 0.35f && std::abs(a.second - b.second) < 0.35f; };
            if (close(o.p.back(), l.p.front())) o.p.insert(o.p.end(), l.p.begin() + 1, l.p.end()), done = true;
            else if (close(o.p.front(), l.p.back())) o.p.insert(o.p.begin(), l.p.begin(), l.p.end() - 1), done = true;
        }
        if (!done) out.push_back(l);
    }
    std::erase_if(out, [](ChartLine& l) {
        if (l.p.front().first > l.p.back().first) std::reverse(l.p.begin(), l.p.end());
        const auto pale = [](uint32_t c) { return ((c >> 16) & 255) > 244 && ((c >> 8) & 255) > 244 && (c & 255) > 244; };
        if (pale(l.rgb)) return true;
        // Two or three sides of a frame.
        bool frame = l.p.size() <= 5;
        for (size_t k = 1; k < l.p.size() && frame; ++k) frame = std::abs(l.p[k].first - l.p[k - 1].first) < 0.1f || std::abs(l.p[k].second - l.p[k - 1].second) < 0.1f;
        if (frame) return true;
        float lo = 1e9f, hi = -1e9f;
        size_t backwards = 0;
        for (size_t k = 0; k < l.p.size(); ++k) {
            lo = std::min(lo, l.p[k].second), hi = std::max(hi, l.p[k].second);
            backwards += k && l.p[k].first < l.p[k - 1].first - 0.6f;
        }
        return l.p.back().first - l.p.front().first < 40.f || backwards * 40 > l.p.size() || (l.p.size() < 3 && hi - lo < 0.5f) || (l.p.size() == 2) || hi - lo < 0.05f;
    });
    return out;
}

// Filled areas whose lower side is the base line or the upper side of the area below, as lines along their upper side.
float height_at(const ChartLine& l, float x, float slot);

// "Policy rate (RHS)": the name says that the scale is on the right.
bool right_scale(const std::string& name) {
    for (const char* s : {"right", "Right", "RHS", "rhs", "(RH", "R.H.S"}) if (name.find(s) != std::string::npos) return true;
    return false;
}

std::vector<ChartLine> area_bands(const std::vector<ChartArea>& areas) {
    struct Band { ChartLine l; std::vector<std::pair<float, float>> low; bool flat; };
    std::vector<Band> all;
    for (const auto& a : areas) {
        if (a.p.size() < 5 || a.p.size() > 4000 || a.curve) continue;
        if (((a.rgb >> 16) & 255) > 244 && ((a.rgb >> 8) & 255) > 244 && (a.rgb & 255) > 244) continue;
        float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
        for (const auto& [x, y] : a.p) x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
        if (x1 - x0 < 60 || y1 - y0 < 4) continue;
        std::vector<float> xs;
        for (const auto& q : a.p) xs.push_back(q.first);
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end(), [](float p, float q) { return q - p < 0.05f; }), xs.end());
        if (xs.size() < 4) continue;
        Band b{{a.rgb, 0.f, {}}, {}, true};  // its lowest place: the base line
        b.l.area = true;
        size_t odd = 0;
        for (float x : xs) {
            const float at = std::clamp(x, x0 + 0.02f, x1 - 0.02f);
            float top = 1e9f, bottom = -1e9f;
            int n = 0;
            for (size_t k = 0; k < a.p.size(); ++k) {
                const auto &p = a.p[k], &q = a.p[(k + 1) % a.p.size()];
                if ((p.first <= at) == (q.first <= at)) continue;
                const float y = p.second + (q.second - p.second) * (at - p.first) / (q.first - p.first);
                top = std::min(top, y), bottom = std::max(bottom, y), ++n;
            }
            if (n < 2) continue;
            odd += n > 2;
            b.l.p.push_back({x, top}), b.low.push_back({x, bottom});
        }
        if (b.l.p.size() < 4 || odd * 10 > xs.size()) continue;
        float lo = 1e9f, hi = -1e9f;
        for (const auto& q : b.low) lo = std::min(lo, q.second), hi = std::max(hi, q.second);
        b.flat = hi - lo < 1.5f;
        b.l.width = hi;
        all.push_back(std::move(b));
    }
    std::vector<ChartLine> out;
    std::vector<char> in(all.size(), 0);
    for (size_t i = 0; i < all.size(); ++i) if (all[i].flat) in[i] = 1;
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < all.size(); ++i) {
            if (in[i]) continue;
            for (size_t j = 0; j < all.size() && !in[i]; ++j) {
                if (!in[j]) continue;
                size_t same = 0;
                for (const auto& [x, y] : all[i].low) same += std::abs(height_at(all[j].l, x, 1.f) - y) < 1.2f;
                if (same * 10 >= all[i].low.size() * 8) in[i] = 1, more = true;
            }
        }
    }
    for (size_t i = 0; i < all.size(); ++i) if (in[i]) { if (!all[i].flat) all[i].l.low = std::move(all[i].low); out.push_back(std::move(all[i].l)); }
    return out;
}

float height_at(const ChartLine& l, float x, float slot) {
    float best = 1e9f, y = 0;
    for (const auto& [px, py] : l.p) if (std::abs(px - x) < best) best = std::abs(px - x), y = py;
    if (best < 0.12f * slot || best < 0.6f) return y;
    if (l.dots) return best < 0.3f * slot ? y : 1e9f;
    for (size_t k = 1; k < l.p.size(); ++k)
        if (l.p[k - 1].first <= x && l.p[k].first >= x && l.p[k].first > l.p[k - 1].first)
            return l.p[k - 1].second + (l.p[k].second - l.p[k - 1].second) * (x - l.p[k - 1].first) / (l.p[k].first - l.p[k - 1].first);
    return best < 0.45f * slot ? y : 1e9f;
}

// Several flat bar charts side by side that share the names of their rows, each below its own heading, with the values printed:
// a table with a column for every chart, or for every chart and colour.
void Reader::multiples(std::vector<ReadChart>& out) {
    std::vector<const Fill*> bars;
    for (const auto& f : fills_) {
        const float w = f.b.x1 - f.b.x0, h = f.b.y1 - f.b.y0;
        if (!f.box || h < 4 || h > 40 || w < 1.2f || w > 300 || (((f.rgb >> 16) & 255) > 244 && ((f.rgb >> 8) & 255) > 244 && (f.rgb & 255) > 244)) continue;
        if (std::none_of(bars.begin(), bars.end(), [&](const Fill* o) { return std::abs(o->b.x0 - f.b.x0) < 0.4f && std::abs(o->b.y0 - f.b.y0) < 0.4f && std::abs(o->b.y1 - f.b.y1) < 0.4f; })) bars.push_back(&f);
    }
    if (bars.size() < 8 || bars.size() > 1500) return;
    // Pieces of text on one line.
    struct Piece { std::vector<int> w; Box b; };
    std::vector<int> order(box_.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = static_cast<int>(k);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return box_[static_cast<size_t>(a)].x0 < box_[static_cast<size_t>(b)].x0; });
    std::vector<Piece> text;
    for (int w : order) {
        const Box& b = box_[static_cast<size_t>(w)];
        const float h = b.y1 - b.y0;
        Piece* to = nullptr;
        for (auto& q : text) if (std::abs(q.b.cy() - b.cy()) < 0.3f * h && b.x0 - q.b.x1 < 0.6f * h && b.x0 > q.b.x1 - 0.3f * h) to = &q;
        if (to) to->w.push_back(w), to->b = {to->b.x0, std::min(to->b.y0, b.y0), b.x1, std::max(to->b.y1, b.y1)};
        else text.push_back({{w}, b});
    }
    std::vector<char> gone(bars.size(), 0);
    for (size_t first = 0; first < bars.size(); ++first) {
        if (gone[first]) continue;
        const float t = bars[first]->b.y1 - bars[first]->b.y0;
        std::vector<const Fill*> same;
        for (size_t k = first; k < bars.size(); ++k) if (!gone[k] && std::abs(bars[k]->b.y1 - bars[k]->b.y0 - t) < 0.06f * t + 0.1f) same.push_back(bars[k]), gone[k] = 1;
        if (same.size() < 8) continue;
        std::sort(same.begin(), same.end(), [](const Fill* a, const Fill* b) { return a->b.cy() < b->b.cy(); });
        std::vector<float> ys;
        for (const Fill* f : same) if (ys.empty() || f->b.cy() - ys.back() > 0.3f * t) ys.push_back(f->b.cy());
        if (ys.size() < 3) continue;
        std::vector<float> gap;
        for (size_t k = 1; k < ys.size(); ++k) gap.push_back(ys[k] - ys[k - 1]);
        const float usual = mid(gap);
        for (size_t from = 0; from < ys.size();) {
            size_t to = from + 1;
            while (to < ys.size() && ys[to] - ys[to - 1] < 2.6f * std::max(usual, t)) ++to;
            const std::vector<float> row(ys.begin() + static_cast<long>(from), ys.begin() + static_cast<long>(to));
            from = to;
            if (row.size() < 3) continue;
            // Left edges with bars in several rows.
            std::vector<std::pair<float, std::vector<const Fill*>>> panel;
            std::vector<const Fill*> here;
            for (const Fill* f : same) if (f->b.cy() > row.front() - 1 && f->b.cy() < row.back() + 1) here.push_back(f);
            std::sort(here.begin(), here.end(), [](const Fill* a, const Fill* b) { return a->b.x0 < b->b.x0; });
            for (const Fill* f : here) if (!panel.empty() && f->b.x0 - panel.back().first < 0.6f) panel.back().second.push_back(f); else panel.push_back({f->b.x0, {f}});
            const size_t all = here.size();
            std::erase_if(panel, [&](const auto& q) { return q.second.size() < 2 || q.second.size() * 4 < row.size(); });
            size_t in = 0;
            for (const auto& q : panel) in += q.second.size();
            if (panel.size() < 2 || panel.size() > 12 || in * 10 < all * 9) continue;
            // Row names: the piece of text nearest to the first panel.
            const float left = panel[0].first;
            std::vector<const Piece*> name;
            for (const auto& q : text) {
                if (q.b.x1 > left - 1 || q.b.x1 < left - 200 || q.b.cy() < row.front() - 0.8f * t || q.b.cy() > row.back() + 0.8f * t) continue;
                if (std::any_of(text.begin(), text.end(), [&](const Piece& o) { return o.b.x0 >= q.b.x1 && o.b.x1 < left - 1 && std::min(o.b.y1, q.b.y1) - std::max(o.b.y0, q.b.y0) > 0.4f * (q.b.y1 - q.b.y0); })) continue;
                name.push_back(&q);
            }
            std::sort(name.begin(), name.end(), [](const Piece* a, const Piece* b) { return a->b.cy() < b->b.cy(); });
            // A paragraph may stand further left: the names are the pieces with one left (or right) edge that fit the rows.
            for (const bool by_left : {true, false}) {
                bool found = false;
                for (const Piece* lead : name) {
                    std::vector<const Piece*> some;
                    for (const Piece* q : name) if (std::abs(by_left ? q->b.x0 - lead->b.x0 : q->b.x1 - lead->b.x1) < 1.5f) some.push_back(q);
                    if (some.size() < 3 || some.size() == name.size() || row.size() % some.size() != 0) continue;
                    const size_t per = row.size() / some.size();
                    bool ok = true;
                    for (size_t k = 0; k < some.size(); ++k) ok = ok && std::abs(0.5f * (row[k * per] + row[k * per + per - 1]) - some[k]->b.cy()) < 0.45f * t;
                    if (ok) { name = some, found = true; break; }
                }
                if (found) break;
            }
            if (name.size() < 3 || row.size() % name.size() != 0) continue;
            const size_t m = row.size() / name.size();
            if (m > 4) continue;
            bool fits = true;
            for (size_t k = 0; k < name.size(); ++k) fits = fits && std::abs(0.5f * (row[k * m] + row[k * m + m - 1]) - name[k]->b.cy()) < 0.45f * t;
            // The colours of a group are its series.
            std::vector<uint32_t> colour(m, 0);
            if (m > 1)
                for (const auto& q : panel)
                    for (const Fill* f : q.second) {
                        const size_t k = static_cast<size_t>(std::min_element(row.begin(), row.end(), [&](float a, float b) { return std::abs(a - f->b.cy()) < std::abs(b - f->b.cy()); }) - row.begin()) % m;
                        if (colour[k] == 0) colour[k] = f->rgb; else fits = fits && colour[k] == f->rgb;
                    }
            if (!fits) continue;
            ReadChart c;
            c.x0 = left, c.y0 = row.front() - 0.5f * t, c.x1 = left, c.y1 = row.back() + 0.5f * t;
            // The one number in every row of every panel.
            std::vector<std::vector<std::string>> value(row.size(), std::vector<std::string>(panel.size()));
            size_t have = 0, twice = 0;
            float widest = 0;
            for (const auto& q : panel) for (const Fill* f : q.second) widest = std::max(widest, f->b.x1 - f->b.x0);
            for (size_t w = 0; w < box_.size(); ++w) {
                const Box& b = box_[w];
                if (!num_[w] || b.cx() < left - 1 || b.cx() > panel.back().first + widest + 30) continue;
                size_t i = 0, k = 0;
                while (i + 1 < panel.size() && b.cx() > panel[i + 1].first - 1) ++i;
                while (k < row.size() && std::abs(row[k] - b.cy()) > 0.5f * t) ++k;
                if (k == row.size()) continue;
                if (!value[k][i].empty()) ++twice; else ++have;
                value[k][i] = words_[w].text;
                c.used.push_back(static_cast<int>(w));
            }
            if (twice * 20 > have || have * 10 < row.size() * panel.size() * 8) continue;
            // Shaded cells of a table look the same, but the length of a bar goes with its number.
            std::vector<std::pair<float, float>> bar;  // number, length
            for (size_t i = 0; i < panel.size(); ++i)
                for (const Fill* f : panel[i].second)
                    for (size_t k = 0; k < row.size(); ++k)
                        if (std::abs(row[k] - f->b.cy()) < 0.4f * t)
                            if (const auto v = number(value[k][i]); v && v->v > 0) bar.push_back({static_cast<float>(v->v), f->b.x1 - f->b.x0});
            std::vector<float> per;
            for (const auto& [v, w] : bar) per.push_back(w / v);
            const float scale = mid(per);
            size_t right = 0;
            for (const auto& [v, w] : bar) right += std::abs(w - scale * v) < std::max(3.f, 0.15f * w);
            if (bar.size() < 6 || right * 10 < bar.size() * 8) continue;
            // Headings: the lines above a panel that follow each other closely.
            std::vector<std::string> head(panel.size());
            size_t headed = 0;
            for (size_t i = 0; i < panel.size(); ++i) {
                const float a = panel[i].first - 5, z = i + 1 < panel.size() ? panel[i + 1].first - 5 : panel[i].first + widest + 60;
                float low = row.front() - 0.5f * t;
                float edge = -1e9f;
                std::vector<int> ws;
                for (int line = 0; line < 3; ++line) {
                    const Piece* best = nullptr;
                    for (const auto& q : text) if (q.b.x0 > a && q.b.x0 < z && q.b.y1 < low + (line ? 0.4f * (q.b.y1 - q.b.y0) : 1.f) && q.b.cy() < low && q.b.y1 > low - (line ? (std::abs(q.b.x0 - edge) < 1.5f ? 0.95f : 0.5f) * (q.b.y1 - q.b.y0) : 34.f) && (!best || q.b.y1 > best->b.y1)) best = &q;
                    if (!best) break;
                    ws.insert(ws.end(), best->w.begin(), best->w.end()), low = best->b.y0, edge = best->b.x0;
                }
                if (ws.empty()) continue;
                head[i] = label(ws), ++headed, c.used.insert(c.used.end(), ws.begin(), ws.end());
            }
            if (headed < panel.size()) continue;
            std::vector<std::string> series(m);
            if (m > 1)
                for (size_t k = 0; k < m; ++k) {
                    float near = 200;
                    for (const auto& f : fills_) {
                        if (f.rgb != colour[k] || f.b.x1 - f.b.x0 > 30 || f.b.y1 - f.b.y0 > 16 || std::any_of(here.begin(), here.end(), [&](const Fill* o) { return o == &f; })) continue;
                        const float d = std::max({0.f, left - f.b.x1, f.b.x0 - panel.back().first - widest}) + std::max({0.f, row.front() - f.b.y1, f.b.y0 - row.back()});
                        if (d >= near) continue;
                        if (const auto w = right_of(f.b); !w.empty()) near = d, series[k] = label(w), c.used.insert(c.used.end(), w.begin(), w.end());
                    }
                }
            c.rows.push_back({""});
            for (const auto& h : head) for (const auto& q : series) c.rows[0].push_back(q.empty() ? h : h + " " + q);
            for (size_t k = 0; k < name.size(); ++k) {
                c.rows.push_back({label(name[k]->w)});
                c.used.insert(c.used.end(), name[k]->w.begin(), name[k]->w.end());
                for (size_t i = 0; i < panel.size(); ++i) for (size_t j = 0; j < m; ++j) c.rows.back().push_back(value[k * m + j][i]);
            }
            for (int w : c.used) { const Box& b = box_[static_cast<size_t>(w)]; c.x0 = std::min(c.x0, b.x0), c.y0 = std::min(c.y0, b.y0), c.x1 = std::max(c.x1, b.x1), c.y1 = std::max(c.y1, b.y1); }
            std::erase_if(out, [&](const ReadChart& o) {
                const float both = std::max(0.f, std::min(o.x1, c.x1) - std::max(o.x0, c.x0)) * std::max(0.f, std::min(o.y1, c.y1) - std::max(o.y0, c.y0));
                return both > 0.4f * (o.x1 - o.x0) * (o.y1 - o.y0);
            });
            out.push_back(std::move(c));
        }
    }
}

// Slices that fill a circle or a ring. The share of every slice is its area; printed values are taken where they agree with it.
void Reader::pies(const std::vector<ChartArea>& areas, std::vector<ReadChart>& out) {
    struct Slice { const ChartArea* a; Box b; float size = 0, cx = 0, cy = 0; std::string value, name; int word = -1; };
    std::vector<Slice> all;
    for (const auto& a : areas) {
        if (!a.curve || a.p.size() < 5 || (((a.rgb >> 16) & 255) > 250 && ((a.rgb >> 8) & 255) > 250 && (a.rgb & 255) > 250)) continue;
        Slice s{&a, {1e9f, 1e9f, -1e9f, -1e9f}, 0, 0, 0, {}, {}, -1};
        for (size_t k = 0; k < a.p.size(); ++k) {
            const auto &p = a.p[k], &q = a.p[(k + 1) % a.p.size()];
            s.b = {std::min(s.b.x0, p.first), std::min(s.b.y0, p.second), std::max(s.b.x1, p.first), std::max(s.b.y1, p.second)};
            const float c = p.first * q.second - q.first * p.second;
            s.size += 0.5f * c, s.cx += (p.first + q.first) * c / 6, s.cy += (p.second + q.second) * c / 6;
        }
        if (std::abs(s.size) < 2.f) continue;
        s.cx /= s.size, s.cy /= s.size, s.size = std::abs(s.size);
        if (std::max(s.b.x1 - s.b.x0, s.b.y1 - s.b.y0) > 600) continue;
        if (std::any_of(all.begin(), all.end(), [&](const Slice& o) { return o.a->rgb == a.rgb && std::abs(o.size - s.size) < 0.01f * s.size && std::abs(o.cx - s.cx) + std::abs(o.cy - s.cy) < 0.5f; })) continue;
        auto holds = [](const ChartArea& o, float x, float y) {
            bool in = false;
            for (size_t k = 0; k < o.p.size(); ++k) {
                const auto &p = o.p[k], &q = o.p[(k + 1) % o.p.size()];
                if ((p.second <= y) != (q.second <= y) && x < p.first + (q.first - p.first) * (y - p.second) / (q.second - p.second)) in = !in;
            }
            return in;
        };
        if (std::any_of(all.begin(), all.end(), [&](const Slice& o) { return o.a->rgb == a.rgb && o.size > s.size && holds(*o.a, s.cx, s.cy); })) continue;  // painted over a slice of its own colour
        all.push_back(std::move(s));
    }
    if (all.size() < 2 || all.size() > 400) return;
    // Slices that touch each other.
    std::vector<int> group(all.size());
    for (size_t i = 0; i < all.size(); ++i) group[i] = static_cast<int>(i);
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < all.size(); ++i)
            for (size_t j = 0; j < i; ++j) {
                const Box &p = all[i].b, &q = all[j].b;
                if (group[i] == group[j] || std::min(p.x1, q.x1) - std::max(p.x0, q.x0) < -3 || std::min(p.y1, q.y1) - std::max(p.y0, q.y0) < -3) continue;
                const int from = std::max(group[i], group[j]), to = std::min(group[i], group[j]);
                for (int& g : group) if (g == from) g = to;
                more = true;
            }
    }
    struct Pie { std::vector<Slice> s; Box b; float r; std::string title; std::vector<int> used; };
    std::vector<Pie> pies;
    for (int g = 0; g < static_cast<int>(all.size()); ++g) {
        Pie p{{}, {1e9f, 1e9f, -1e9f, -1e9f}, 0, {}, {}};
        for (size_t i = 0; i < all.size(); ++i) if (group[i] == g) p.s.push_back(all[i]), p.b = {std::min(p.b.x0, all[i].b.x0), std::min(p.b.y0, all[i].b.y0), std::max(p.b.x1, all[i].b.x1), std::max(p.b.y1, all[i].b.y1)};
        const float w = p.b.x1 - p.b.x0, h = p.b.y1 - p.b.y0;
        if (p.s.size() < 2 || p.s.size() > 24 || w < 28 || std::abs(w - h) > 0.12f * std::max(w, h)) continue;
        p.r = 0.25f * (w + h);
        const float X = p.b.cx(), Y = p.b.cy();
        float sum = 0;
        bool round = true;
        for (auto& s : p.s) {
            float far = 0;
            for (const auto& [x, y] : s.a->p) far = std::max(far, std::hypot(x - X, y - Y));
            round = round && far > 0.8f * p.r && far < 1.12f * p.r;
            sum += s.size;
        }
        // Together they fill the circle, or leave a hole in the middle.
        if (!round || sum > 1.05f * 3.1416f * p.r * p.r || sum < 0.2f * 3.1416f * p.r * p.r) continue;
        for (auto& s : p.s) s.size /= sum;
        // Clockwise from the top.
        auto turn_of = [&](const Slice& s) { const float t = std::atan2(s.cx - X, Y - s.cy); return t < 0 ? t + 6.2832f : t; };
        std::sort(p.s.begin(), p.s.end(), [&](const Slice& a, const Slice& b) { return turn_of(a) < turn_of(b); });
        // Values printed in or beside the slices: numbers that stand in the direction of a slice and are in proportion to it.
        struct Offer { size_t s; int w; double v; float off; };
        std::vector<Offer> offers;
        for (size_t w = 0; w < words_.size(); ++w) {
            if (!num_[w] || num_[w]->v <= 0) continue;
            const float dx = box_[w].cx() - X, dy = box_[w].cy() - Y, d = std::hypot(dx, dy);
            if (d < 0.2f * p.r || d > 1.9f * p.r) continue;
            for (size_t k = 0; k < p.s.size(); ++k) {
                float off = std::abs(std::atan2(dx, -dy) - std::atan2(p.s[k].cx - X, Y - p.s[k].cy));
                if (off > 3.1416f) off = 6.2832f - off;
                if (off < 3.1416f * p.s[k].size + (d > 0.9f * p.r ? 0.5f : 0.1f)) offers.push_back({k, static_cast<int>(w), num_[w]->v, off});
            }
        }
        double scale = 0;
        size_t most = 0;
        auto fits = [&](const Offer& o, double s) { const double share = o.v / s; return std::abs(share - p.s[o.s].size) < std::max(0.012, 0.06 * p.s[o.s].size); };
        for (const auto& o : offers)
            for (const double s : {100.0, o.v / p.s[o.s].size}) {
                std::set<size_t> hit;
                std::set<int> by;
                for (const auto& q : offers) if (fits(q, s) && by.insert(q.w).second) hit.insert(q.s);
                if (hit.size() > most) most = hit.size(), scale = s;
            }
        if (most * 10 < p.s.size() * 6 || most < 2) scale = 0;
        std::sort(offers.begin(), offers.end(), [](const Offer& a, const Offer& b) { return a.off < b.off; });
        std::string pre, post;
        int dec = 0;
        if (scale > 0)
            for (const auto& o : offers) {
                if (!fits(o, scale) || p.s[o.s].word >= 0 || std::any_of(p.s.begin(), p.s.end(), [&](const Slice& s) { return s.word == o.w; })) continue;
                p.s[o.s].word = o.w, p.s[o.s].value = words_[static_cast<size_t>(o.w)].text, p.used.push_back(o.w);
                pre = num_[static_cast<size_t>(o.w)]->pre, post = num_[static_cast<size_t>(o.w)]->post, dec = std::max(dec, num_[static_cast<size_t>(o.w)]->decimals);
            }
        for (auto& s : p.s) if (s.value.empty()) s.value = scale > 0 ? print(scale * s.size, dec, pre, post) : print(100.0 * s.size, 0, "", "%");
        // Names: a legend in the same colours, else the words next to the value.
        size_t named = 0;
        for (auto& s : p.s) {
            float near = 1e9f;
            std::vector<int> best;
            for (const auto& f : fills_) {
                if (f.rgb != s.a->rgb || f.b.x1 - f.b.x0 > 30 || f.b.y1 - f.b.y0 > 16) continue;
                const float d = std::max({0.f, p.b.x0 - f.b.x1, f.b.x0 - p.b.x1}) + std::max({0.f, p.b.y0 - f.b.y1, f.b.y0 - p.b.y1});
                if (d >= near) continue;
                if (auto w = right_of(f.b); !w.empty() && !(num_[static_cast<size_t>(w[0])] && w.size() == 1)) near = d, best = std::move(w);
            }
            if (best.empty() && s.word >= 0) {
                std::vector<int> in = {s.word};
                for (size_t k = 0; k < in.size() && in.size() < 14; ++k)
                    for (size_t w = 0; w < words_.size(); ++w) {
                        const Box &a = box_[static_cast<size_t>(in[k])], &b = box_[w];
                        const float h = std::min(a.y1 - a.y0, b.y1 - b.y0);
                        if (std::find(in.begin(), in.end(), static_cast<int>(w)) != in.end() || num_[w] || b.y1 - b.y0 > 1.6f * (a.y1 - a.y0)) continue;
                        const bool side = std::min(a.y1, b.y1) - std::max(a.y0, b.y0) > 0.5f * h && std::max(a.x0, b.x0) - std::min(a.x1, b.x1) < 0.6f * h;
                        const bool under = std::min(a.x1, b.x1) - std::max(a.x0, b.x0) > 0.2f * std::min(a.x1 - a.x0, b.x1 - b.x0) && std::max(a.y0, b.y0) - std::min(a.y1, b.y1) < 0.5f * h;
                        if (side || under) in.push_back(static_cast<int>(w));
                    }
                if (in.size() < 14) best.assign(in.begin() + 1, in.end());
                std::sort(best.begin(), best.end());
            }
            if (best.empty()) continue;
            s.name = label(best), ++named;
            p.used.insert(p.used.end(), best.begin(), best.end());
        }
        if (named * 10 < p.s.size() * 8) continue;
        std::set<std::string> names;
        for (const auto& s : p.s) names.insert(s.name);
        if (names.size() < named) continue;
        // Its title: the words in the hole, else the line above.
        std::vector<int> t;
        for (size_t w = 0; w < words_.size(); ++w) if (std::hypot(box_[w].cx() - X, box_[w].cy() - Y) < 0.4f * p.r && std::find(p.used.begin(), p.used.end(), static_cast<int>(w)) == p.used.end()) t.push_back(static_cast<int>(w));
        if (t.empty() || t.size() > 6) {
            t.clear();
            float low = -1e9f;
            for (size_t w = 0; w < words_.size(); ++w)
                if (box_[w].y1 < p.b.y0 + 0.05f * p.r && box_[w].y1 > p.b.y0 - 1.1f * p.r - 12 && std::abs(box_[w].cx() - X) < 0.5f * p.r && std::find(p.used.begin(), p.used.end(), static_cast<int>(w)) == p.used.end()) low = std::max(low, box_[w].y1);
            for (size_t w = 0; w < words_.size(); ++w) if (std::abs(box_[w].y1 - low) < 3 && std::abs(box_[w].cx() - X) < 1.6f * p.r && std::find(p.used.begin(), p.used.end(), static_cast<int>(w)) == p.used.end()) t.push_back(static_cast<int>(w));
            if (t.size() > 8) t.clear();
        }
        if (!t.empty()) p.title = label(t), p.used.insert(p.used.end(), t.begin(), t.end());
        pies.push_back(std::move(p));
    }
    // Pies with the same names are the columns of one table.
    std::sort(pies.begin(), pies.end(), [](const Pie& a, const Pie& b) { return std::abs(a.b.cy() - b.b.cy()) > 0.5f * a.r ? a.b.cy() < b.b.cy() : a.b.x0 < b.b.x0; });
    std::vector<char> done(pies.size(), 0);
    for (size_t i = 0; i < pies.size(); ++i) {
        if (done[i]) continue;
        ReadChart c;
        c.x0 = pies[i].b.x0, c.y0 = pies[i].b.y0, c.x1 = pies[i].b.x1, c.y1 = pies[i].b.y1;
        c.rows.push_back({""});
        for (const auto& s : pies[i].s) c.rows.push_back({s.name});
        for (size_t j = i; j < pies.size(); ++j) {
            const auto& p = pies[j];
            if (done[j] || p.s.size() != pies[i].s.size() || std::abs(p.b.cy() - pies[i].b.cy()) > std::max(p.r, pies[i].r)) continue;
            std::vector<std::string> v;
            for (const auto& s : pies[i].s) for (const auto& q : p.s) if (q.name == s.name) { v.push_back(q.value); break; }
            if (v.size() != p.s.size()) continue;
            done[j] = 1;
            c.rows[0].push_back(p.title.empty() ? "Value" : p.title);
            for (size_t k = 0; k < v.size(); ++k) c.rows[k + 1].push_back(v[k]);
            c.used.insert(c.used.end(), p.used.begin(), p.used.end());
            c.x0 = std::min(c.x0, p.b.x0), c.y0 = std::min(c.y0, p.b.y0), c.x1 = std::max(c.x1, p.b.x1), c.y1 = std::max(c.y1, p.b.y1);
        }
        for (int w : c.used) { const auto& b = words_[static_cast<size_t>(w)]; c.x0 = std::min(c.x0, b.x0), c.y0 = std::min(c.y0, b.y0), c.x1 = std::max(c.x1, b.x1), c.y1 = std::max(c.y1, b.y1); }
        out.push_back(std::move(c));
    }
}

std::vector<ChartLine> Reader::dot_series(const std::vector<ChartLine>& lines, const std::vector<ReadChart>& have) {
    std::vector<ChartLine> out;
    if (flat_ || marks_.size() > 4000) return out;
    const auto pale = [](uint32_t c) { return ((c >> 16) & 255) > 244 && ((c >> 8) & 255) > 244 && (c & 255) > 244; };
    dots_.clear();
    for (const auto& f : marks_) if (!pale(f.rgb)) dots_.push_back(f);
    for (const auto& f : fills_) if (f.box && !pale(f.rgb) && f.b.x1 - f.b.x0 > 3.f && f.b.x1 - f.b.x0 < 12.f && f.b.y1 - f.b.y0 < 1.8f && f.b.y1 - f.b.y0 > 0.4f) dots_.push_back(f);  // dashes
    for (const auto& l : lines)
        if (l.p.size() == 2 && !pale(l.rgb) && l.width > 0.6f && l.width < 3.f && std::abs(l.p[0].second - l.p[1].second) < 0.1f && std::abs(l.p[0].first - l.p[1].first) > 3.f && std::abs(l.p[0].first - l.p[1].first) < 12.f)
            dots_.push_back({{std::min(l.p[0].first, l.p[1].first), l.p[0].second - 0.5f, std::max(l.p[0].first, l.p[1].first), l.p[0].second + 0.5f}, l.rgb, false});
    // Every scale of the page with the marks beside it.
    struct Kind { uint32_t rgb; float w, h; std::vector<std::pair<float, float>> at; };
    std::vector<Axis> scales;
    for (const auto& f : dots_) {
        if (std::any_of(have.begin(), have.end(), [&](const ReadChart& c) { return f.b.cx() > c.x0 && f.b.cx() < c.x1 && f.b.cy() > c.y0 && f.b.cy() < c.y1; })) continue;
        if (std::any_of(scales.begin(), scales.end(), [&](const Axis& a) { return a.x < f.b.x0 && f.b.x0 - a.x < 600 && f.b.cy() > a.y0 - 4 && f.b.cy() < a.y1 + 4; })) continue;
        const auto keep = known_;
        if (const Axis a = axis(f.b.x0 - 1, f.b.x0 - 1, f.b.cy() - 1, f.b.cy() + 1, 600.f, -1); a.ok && a.x < f.b.x0 && std::none_of(scales.begin(), scales.end(), [&](const Axis& o) { return std::abs(o.x - a.x) < 2 && std::abs(o.y0 - a.y0) < 2; })) scales.push_back(a);
        known_ = keep;
        if (scales.size() > 40) return out;
    }
    for (const auto& a : scales) {
        // The marks over the bars of a chart are its series already.
        if (std::any_of(have.begin(), have.end(), [&](const ReadChart& c) { return c.x0 < a.x + 30 && c.x1 > a.x + 60 && std::min(c.y1, a.y1) - std::max(c.y0, a.y0) > 0.5f * (a.y1 - a.y0); })) continue;
        std::vector<Kind> kinds;
        for (const auto& f : dots_) {
            if (f.b.cy() < a.y0 - 4 || f.b.cy() > a.y1 + 4 || f.b.x0 < a.x || std::any_of(scales.begin(), scales.end(), [&](const Axis& o) { return o.x > a.x + 20 && o.x < f.b.x0 && f.b.cy() > o.y0 - 4 && f.b.cy() < o.y1 + 4; })) continue;
            const float w = f.b.x1 - f.b.x0, h = f.b.y1 - f.b.y0;
            auto it = std::find_if(kinds.begin(), kinds.end(), [&](const Kind& k) { return k.rgb == f.rgb && std::abs(k.w - w) < 0.5f && std::abs(k.h - h) < 0.5f; });
            if (it == kinds.end()) kinds.push_back({f.rgb, w, h, {}}), it = kinds.end() - 1;
            it->at.emplace_back(f.b.cx(), f.b.cy());
        }
        std::vector<Kind> good;
        for (auto& k : kinds) {
            std::sort(k.at.begin(), k.at.end());
            k.at.erase(std::unique(k.at.begin(), k.at.end(), [](const auto& p, const auto& q) { return std::abs(p.first - q.first) < 0.4f && std::abs(p.second - q.second) < 0.4f; }), k.at.end());
            if (k.at.size() < 5) continue;
            size_t twice = 0;  // one mark over each name; a scatter plot has them anywhere
            std::vector<float> gap;
            for (size_t i = 1; i < k.at.size(); ++i) { const float d = k.at[i].first - k.at[i - 1].first; if (d < 1.f) ++twice; else gap.push_back(d); }
            if (twice * 8 > k.at.size() || gap.size() < 4) continue;
            const float step = mid(gap);
            size_t even = 0;
            for (float d : gap) { const float m = d / step; even += std::abs(m - std::round(m)) < 0.12f && m > 0.5f; }
            if (even * 10 < gap.size() * 8 || step < 4.f) continue;
            good.push_back(k);
        }
        for (size_t i = 0; i < good.size(); ++i) {
            bool again = false;  // the outline of another kind
            for (size_t j = 0; j < i && !again; ++j) {
                size_t same = 0;
                for (const auto& p : good[i].at) same += std::any_of(good[j].at.begin(), good[j].at.end(), [&](const auto& q) { return std::abs(p.first - q.first) < 0.6f && std::abs(p.second - q.second) < 0.6f; });
                again = same * 10 > good[i].at.size() * 7;
            }
            if (again) continue;
            ChartLine l;
            l.rgb = good[i].rgb, l.width = good[i].w, l.dots = true;
            for (const auto& p : good[i].at) if (l.p.empty() || p.first - l.p.back().first > 1.f) l.p.push_back(p);
            out.push_back(std::move(l));
        }
    }
    return out;
}

void Reader::lines(const std::vector<ChartLine>& in, std::vector<ReadChart>& bars) {
    std::vector<ChartLine> strokes, bands;
    for (const auto& l : in) (l.area ? bands : strokes).push_back(l);
    auto ln = !in.empty() && in[0].dots ? in : joined(strokes);
    ln.insert(ln.end(), bands.begin(), bands.end());
    if (ln.empty() || ln.size() > 400) return;
    // Short strokes of a legend.
    auto name_of = [&](const ChartLine& l, const Box& plot, std::vector<int>& used) {
        std::vector<int> best;
        float bd = 170;
        auto offer = [&](const Box& r) {
            const float d = std::max({0.f, plot.x0 - r.x1, r.x0 - plot.x1}) + std::max({0.f, plot.y0 - r.y1, r.y0 - plot.y1});
            if (d >= bd) return;
            if (auto w = right_of(r); !w.empty() && !num_[static_cast<size_t>(w[0])]) best = w, bd = d;
        };
        for (const auto& q : in) {
            if (q.rgb != l.rgb || q.p.size() > 5) continue;
            Box r{1e9f, 1e9f, -1e9f, -1e9f};
            for (const auto& [x, y] : q.p) r = {std::min(r.x0, x), std::min(r.y0, y), std::max(r.x1, x), std::max(r.y1, y)};
            if (r.x1 - r.x0 > 3 && r.x1 - r.x0 < 45 && r.y1 - r.y0 < 1) offer(r);
        }
        if (l.dots) for (const auto& f : dots_) if (f.rgb == l.rgb && std::abs(f.b.x1 - f.b.x0 - l.width) < 0.5f) offer(f.b);
        if (l.dots && !best.empty()) { std::string s; for (int w : best) s += (s.empty() ? "" : " ") + words_[static_cast<size_t>(w)].text; used.insert(used.end(), best.begin(), best.end()); return s; }
        for (const auto& f : fills_) if (f.rgb == l.rgb && f.b.x1 - f.b.x0 < 45 && f.b.y1 - f.b.y0 < 14) offer(f.b);
        if (best.empty()) {  // written at the right end of the line
            const auto [x, y] = l.p.back();
            float near = 7.f;
            int first = -1;
            for (size_t w = 0; w < words_.size(); ++w) {
                const auto& q = words_[w];
                const float d = std::abs(0.5f * (q.y0 + q.y1) - y);
                if (q.x0 > x - 2 && q.x0 < x + 26 && d < near && !num_[w]) near = d, first = static_cast<int>(w);
            }
            if (first >= 0) best = right_of({x, 0.5f * (words_[static_cast<size_t>(first)].y0 + words_[static_cast<size_t>(first)].y1) - 1, x + 1, 0.5f * (words_[static_cast<size_t>(first)].y0 + words_[static_cast<size_t>(first)].y1) + 1});
        }
        std::string s;
        for (int w : best) s += (s.empty() ? "" : " ") + words_[static_cast<size_t>(w)].text;
        used.insert(used.end(), best.begin(), best.end());
        return s;
    };
    struct Item { const ChartLine* l; Axis ax; Box b; };
    std::vector<Item> items;
    for (const auto& l : ln) {
        Box b{l.p.front().first, 1e9f, l.p.back().first, -1e9f};
        for (const auto& [x, y] : l.p) b.y0 = std::min(b.y0, y), b.y1 = std::max(b.y1, y);
        if (l.area) b.y1 = std::max(b.y1, l.width);
        // Over bars?
        ReadChart* host = nullptr;
        for (auto& c : bars)
            if (!c.at.empty() && c.at.size() + 1 == c.rows.size() && b.x0 < c.at.front() + 0.6f * c.slot + 0.4f * (c.at.back() - c.at.front()) && b.x1 > c.at.back() - 0.6f * c.slot - 0.1f * (c.at.back() - c.at.front()) &&
                b.x0 > c.at.front() - 1.2f * c.slot && b.x1 < c.at.back() + 1.2f * c.slot && b.y0 > c.y0 - 60 && b.y1 < c.y1 + 5) host = &c;
        if (host) {
            const float left = host->at.front() - 0.5f * host->slot, right = host->at.back() + 0.5f * host->slot;
            // Values printed next to the points?
            std::vector<std::string> v(host->at.size());
            std::vector<int> lab;
            for (size_t k = 0; k < host->at.size(); ++k) {
                const float y = height_at(l, host->at[k], host->slot);
                if (y > 1e8f) continue;
                int best = -1;
                float bd = 15;
                for (size_t w = 0; w < words_.size(); ++w) {
                    if (!num_[w] || std::abs(box_[w].cx() - host->at[k]) > 0.45f * host->slot) continue;
                    const float d = std::abs(box_[w].cy() - y);
                    if (d < bd && std::find(host->used.begin(), host->used.end(), static_cast<int>(w)) == host->used.end()) bd = d, best = static_cast<int>(w);
                }
                if (best >= 0) v[k] = words_[static_cast<size_t>(best)].text, lab.push_back(best);
            }
            if (lab.size() * 10 < host->at.size() * 8) {
                Axis r = axis(left, right, std::min(b.y0, host->base - 40), host->base, 40.f, 1);
                if (!r.ok) r = axis(left, right, std::min(b.y0, host->base - 40), host->base, 40.f, -1);
                if (!r.ok) continue;
                lab = r.words;
                const int dec = std::clamp(static_cast<int>(std::ceil(-std::log10(r.step * 0.02))), 0, 6);
                for (size_t k = 0; k < host->at.size(); ++k) {
                    const float y = height_at(l, host->at[k], host->slot);
                    v[k] = y > 1e8f ? "" : print(r.a + r.b * y, dec, r.pre, r.post);
                }
            }
            float flo = 1e9f, fhi = -1e9f;
            for (float x : host->at) if (const float y = height_at(l, x, host->slot); y < 1e8f) flo = std::min(flo, y), fhi = std::max(fhi, y);
            std::string s = name_of(l, {left, host->y0, right, host->base}, host->used);
            if (s.empty() && fhi - flo < 0.8f) continue;  // a grid line or a frame
            host->used.insert(host->used.end(), lab.begin(), lab.end());
            host->rows[0].push_back(s.empty() ? "Line" : s);
            for (size_t k = 0; k < v.size(); ++k) host->rows[k + 1].push_back(v[k]);
            const size_t last = host->rows[0].size() - 1;  // drawn twice
            for (size_t k = 1; k < last; ++k)
                if (std::all_of(host->rows.begin(), host->rows.end(), [&](const auto& row) { return row.size() > last && row[k] == row[last]; })) { for (auto& row : host->rows) row.pop_back(); break; }
            continue;
        }
        Axis a = axis(b.x0, b.x1, b.y0, b.y1, 200.f, -1);
        if (!a.ok) a = axis(b.x0, b.x1, b.y0, b.y1, 200.f, 1);
        if (!a.ok) a = axis(b.x0, b.x1, b.y0, b.y1, 200.f, -1, true);
        const double tick = a.ok ? (a.y1 - a.y0) / static_cast<double>(std::max<size_t>(1, a.words.size() - 1)) : 0;
        std::vector<int> unused;
        if (b.y1 - b.y0 < 0.8f && name_of(l, b, unused).empty()) continue;
        if (a.ok && b.y0 > a.y0 - 1.2 * tick && b.y1 < a.y1 + 1.2 * tick) items.push_back({&l, a, b});
    }
    std::map<uint32_t, std::string> legend;  // panels far from the legend share the names of the others
    std::vector<std::tuple<size_t, size_t, uint32_t>> nameless;  // chart, column, colour
    std::vector<char> done(items.size(), 0);
    for (size_t i = 0; i < items.size(); ++i) {
        if (done[i]) continue;
        std::vector<const Item*> g;
        Box u = items[i].b;
        for (size_t j = i; j < items.size(); ++j) {
            const auto& q = items[j];
            if (done[j] || std::abs(q.ax.x - items[i].ax.x) > 6 || std::abs(q.ax.y1 - items[i].ax.y1) > 6) continue;
            if (std::min(q.b.x1, u.x1) - std::max(q.b.x0, u.x0) < 0.3f * std::min(q.b.x1 - q.b.x0, u.x1 - u.x0)) continue;
            u = {std::min(u.x0, q.b.x0), std::min(u.y0, q.b.y0), std::max(u.x1, q.b.x1), std::max(u.y1, q.b.y1)};
            g.push_back(&q);
            done[j] = 1;
        }
        if (g.size() > 14) continue;
        const Axis& ax = items[i].ax;
        // Labels of the horizontal axis: the first row of text below the plot, and a second one that is set tight to it.
        const float from = std::max(ax.y1, u.y1) - 1;
        std::vector<int> row;
        float first = 1e9f;
        auto beside = [&](const Box& b) { return b.x1 < u.x0 && b.y0 < from - 1; };  // the lowest number of the axis, set apart from the others
        for (size_t w = 0; w < box_.size(); ++w)
            if (!beside(box_[w]) && box_[w].cy() > from + 2 && box_[w].cy() < from + 45 && box_[w].cx() > u.x0 - 14 && box_[w].cx() < u.x1 + 14 && std::find(ax.words.begin(), ax.words.end(), static_cast<int>(w)) == ax.words.end()) first = std::min(first, box_[w].y0);
        size_t tall = 0;
        for (size_t w = 0; w < box_.size(); ++w) {
            const Box& b = box_[w];
            if (beside(b) || b.y0 > first + 4 || b.y0 < first - 0.1f || b.cx() < u.x0 - 14 || b.cx() > u.x1 + 14) continue;
            row.push_back(static_cast<int>(w));
            tall += b.y1 - b.y0 > 1.3f * (b.x1 - b.x0) && words_[w].text.size() >= 3;
        }
        std::vector<int> tilted;
        if (!flat_)
            for (size_t k = 0; k < slanted_.size(); ++k)
                if (const auto& q = slanted_[k]; q.x > u.x0 - 14 && q.x < u.x1 + 14 && q.y > from - 4 && q.y < from + 30) tilted.push_back(static_cast<int>(k));
        std::sort(tilted.begin(), tilted.end(), [&](int a, int b) { return slanted_[static_cast<size_t>(a)].x < slanted_[static_cast<size_t>(b)].x; });
        if (tilted.size() < 3) tilted.clear(); else row.clear();
        if (row.size() < 3 && tilted.empty()) continue;
        std::sort(row.begin(), row.end(), [&](int a, int b) { return box_[static_cast<size_t>(a)].x0 < box_[static_cast<size_t>(b)].x0; });
        struct Tick { std::vector<int> w; Box b; };
        std::vector<Tick> tk;
        const bool turned = tall * 2 > row.size();
        for (int w : row) {
            const Box& b = box_[static_cast<size_t>(w)];
            const float h = b.y1 - b.y0;
            if (!tk.empty() && (turned ? b.x0 < tk.back().b.x1 - 0.5f * (b.x1 - b.x0) : b.x0 - tk.back().b.x1 < 0.32f * h)) { tk.back().w.push_back(w); tk.back().b = {tk.back().b.x0, std::min(tk.back().b.y0, b.y0), std::max(tk.back().b.x1, b.x1), std::max(tk.back().b.y1, b.y1)}; }
            else tk.push_back({{w}, b});
        }
        for (int k : tilted) { const auto& q = slanted_[static_cast<size_t>(k)]; tk.push_back({q.words, {q.x - 1, q.y - 1, q.x + 1, q.y + 1}}); }
        if (tk.size() < 3) continue;
        if (tilted.empty()) for (size_t w = 0; w < box_.size(); ++w) {  // further words of the same labels
            const Box& b = box_[w];
            for (auto& q : tk)
                if (std::find(q.w.begin(), q.w.end(), static_cast<int>(w)) == q.w.end() && b.x0 > q.b.x0 - 5 && b.x1 < q.b.x1 + 5 && b.y0 >= q.b.y1 - 1.5f && b.y0 < q.b.y1 + (turned ? 5.f : 2.5f)) { q.w.push_back(static_cast<int>(w)); q.b.y1 = b.y1; break; }
        }
        std::vector<std::pair<std::string, float>> cat;
        std::vector<double> year;
        for (const auto& q : tk) {
            cat.push_back({tilted.empty() ? label(q.w) : slanted_[static_cast<size_t>(tilted[cat.size()])].text, q.b.cx()});
            const std::string& s = cat.back().first;
            if (const int y = year_of(s)) year.push_back(y);
        }
        float slot = (cat.back().second - cat.front().second) / static_cast<float>(cat.size() - 1);
        ReadChart out;
        for (const auto& q : tk) out.used.insert(out.used.end(), q.w.begin(), q.w.end());
        if (year.size() == cat.size() && year[1] - year[0] > 1.5 && year.back() - year[0] < 80) {  // every fifth year has a label, every year a value
            bool even = true;
            for (size_t k = 1; k < year.size(); ++k) even = even && std::abs((year[k] - year[k - 1]) - (year[1] - year[0])) < 0.1;
            if (even) {
                const double per = (cat.back().second - cat.front().second) / (year.back() - year.front());
                const auto x = [&](double y) { return static_cast<float>(cat.front().second + (y - year.front()) * per); };
                std::vector<std::pair<std::string, float>> all;
                for (int y = static_cast<int>(year.front()); ; ++y) { if (x(y) > u.x1 + 0.3 * per) break; all.push_back({like_year(y, cat[0].first), x(y)}); }
                if (all.size() >= cat.size()) cat = all, slot = static_cast<float>(per);
            }
        }
        if (!tilted.empty()) {  // names at an angle end a little beside their points: the corners of the lines, their marks, or the ticks show where
            size_t points = 0;
            for (const Item* q : g) points = std::max(points, q->l->p.size());
            std::vector<std::vector<float>> anchors(3);
            if (points < 3 * cat.size()) for (const Item* q : g) for (const auto& pt : q->l->p) anchors[0].push_back(pt.first);
            for (const auto& f : marks_) if (f.b.cx() > u.x0 - 3 && f.b.cx() < u.x1 + 3 && f.b.cy() > u.y0 - 3 && f.b.cy() < u.y1 + 3) anchors[1].push_back(f.b.cx());
            for (const auto& f : upright_) if (f.x0 > u.x0 - slot && f.x0 < u.x1 + slot && f.y1 > ax.y0 && f.y0 < ax.y1 + 12) anchors[2].push_back(f.x0);
            for (const auto& xs : anchors) {
                if (xs.size() < 3) continue;
                std::vector<float> off;
                for (const auto& [t, x] : cat) {
                    float best = 0.6f * slot;
                    for (float q : xs) if (std::abs(q - x) < std::abs(best)) best = q - x;
                    if (std::abs(best) < 0.55f * slot) off.push_back(best);
                }
                if (off.size() * 10 < cat.size() * 8) continue;
                const float m = mid(off);
                if (static_cast<size_t>(std::count_if(off.begin(), off.end(), [&](float d) { return std::abs(d - m) < 0.1f * slot; })) * 10 < off.size() * 8) continue;
                for (auto& q : cat) q.second += m;
                break;
            }
        }
        float low = 0;
        for (int k : tilted) low = std::max(low, slanted_[static_cast<size_t>(k)].end);
        if ((tilted.empty() || low > 0) && cat.size() == tk.size()) {
            std::vector<std::string> names;
            std::vector<std::vector<int>> of;
            std::vector<float> at;
            for (size_t k = 0; k < cat.size(); ++k) names.push_back(cat[k].first), of.push_back(tk[k].w), at.push_back(cat[k].second);
            if (two_levels(names, of, at, slot, from, ax.words, low)) for (size_t k = 0; k < cat.size(); ++k) cat[k].first = names[k], out.used.insert(out.used.end(), of[k].begin(), of[k].end());
        }
        out.rows.assign(cat.size() + 1, {});
        out.rows[0].push_back("");
        for (size_t k = 0; k < cat.size(); ++k) out.rows[k + 1].push_back(cat[k].first);
        size_t filled = 0;
        for (const Item* q : g) {
            const std::string s = name_of(*q->l, {u.x0, ax.y0, u.x1, ax.y1}, out.used);
            if (s.empty()) nameless.emplace_back(bars.size(), out.rows[0].size(), q->l->rgb); else legend.emplace(q->l->rgb, s);
            out.rows[0].push_back(s.empty() ? (g.size() == 1 ? "Value" : "Series " + std::to_string(out.rows[0].size())) : s);
            Axis own = ax;
            if (right_scale(s)) if (Axis r = axis(u.x0, u.x1, u.y0, u.y1, 200.f, 1); r.ok) own = r, out.used.insert(out.used.end(), r.words.begin(), r.words.end());
            const int digits = std::clamp(static_cast<int>(std::ceil(-std::log10(own.step * 0.02))), 0, 6);
            for (size_t k = 0; k < cat.size(); ++k) {
                const float y = height_at(*q->l, cat[k].second, slot);
                float under = 1e9f;
                if (!q->l->low.empty() && !own.log) under = height_at({0, 0, q->l->low}, cat[k].second, slot);
                out.rows[k + 1].push_back(y > 1e8f ? "" : under < 1e8f ? print(own.b * (y - under), digits, own.pre, own.post) : print(own.at(y), own.log ? std::clamp(2 - static_cast<int>(std::floor(std::log10(std::max(1e-9, own.at(y))))), 0, 6) : digits, own.pre, own.post));
                filled += y < 1e8f;
            }
            const size_t last = out.rows[0].size() - 1;  // drawn twice
            for (size_t k = 1; k < last; ++k)
                if (std::all_of(out.rows.begin(), out.rows.end(), [&](const auto& row) { return row[k] == row[last]; })) { for (auto& row : out.rows) row.pop_back(); break; }
        }
        if (filled * 2 < g.size() * cat.size()) {
            std::erase_if(nameless, [&](const auto& q) { return std::get<0>(q) == bars.size(); });
            continue;
        }
        out.used.insert(out.used.end(), ax.words.begin(), ax.words.end());
        out.x0 = u.x0, out.x1 = u.x1, out.y0 = std::min(u.y0, ax.y0), out.y1 = std::max(u.y1, ax.y1);
        for (int w : out.used) { const auto& b = words_[static_cast<size_t>(w)]; out.x0 = std::min(out.x0, b.x0), out.y0 = std::min(out.y0, b.y0), out.x1 = std::max(out.x1, b.x1), out.y1 = std::max(out.y1, b.y1); }
        bars.push_back(std::move(out));
    }
    for (const auto& [c, k, rgb] : nameless)
        if (const auto it = legend.find(rgb); it != legend.end() && k < bars[c].rows[0].size() && std::find(bars[c].rows[0].begin(), bars[c].rows[0].end(), it->second) == bars[c].rows[0].end()) bars[c].rows[0][k] = it->second;
}

}  // namespace

std::vector<ChartFill> painted_shapes(const std::vector<uint32_t>& px, int w, int h, float per) {
    std::vector<ChartFill> out;
    auto white = [](uint32_t c) { return ((c >> 16) & 255) > 244 && ((c >> 8) & 255) > 244 && (c & 255) > 244; };
    auto far = [](uint32_t a, uint32_t b) { int d = 0; for (int s : {0, 8, 16}) d = std::max(d, std::abs(static_cast<int>((a >> s) & 255) - static_cast<int>((b >> s) & 255))); return d; };
    std::vector<char> seen(px.size(), 0);
    std::vector<size_t> todo, mine;
    std::vector<uint32_t> palette;
    const auto W = static_cast<size_t>(w);
    for (size_t k = 0; k < px.size(); ++k) {
        if (seen[k] || white(px[k])) continue;
        int x0 = w, y0 = h, x1 = 0, y1 = 0;
        seen[k] = 1, todo.assign(1, k), mine.clear();
        while (!todo.empty()) {
            const size_t q = todo.back();
            todo.pop_back(), mine.push_back(q);
            const int x = static_cast<int>(q % W), y = static_cast<int>(q / W);
            x0 = std::min(x0, x), x1 = std::max(x1, x + 1), y0 = std::min(y0, y), y1 = std::max(y1, y + 1);
            auto go = [&](size_t to) { if (!seen[to] && !white(px[to]) && far(px[q], px[to]) <= 40) seen[to] = 1, todo.push_back(to); };
            if (x > 0) go(q - 1);
            if (x + 1 < w) go(q + 1);
            if (y > 0) go(q - W);
            if (y + 1 < h) go(q + W);
        }
        const size_t n = mine.size(), bw = static_cast<size_t>(x1 - x0), bh = static_cast<size_t>(y1 - y0);
        if (n < 6 || std::min(bw, bh) < 2 || bw * bh * 4 > px.size()) continue;
        // A bar is full, or at least has four straight sides around the number printed in it.
        bool box = n * 100 > bw * bh * 93;
        if (!box && n * 2 > bw * bh && bw > 4 && bh > 4) {
            size_t l = 0, r = 0, t = 0, b = 0;
            for (size_t q : mine) { const int x = static_cast<int>(q % W), y = static_cast<int>(q / W); l += x == x0 + 1, r += x == x1 - 2, t += y == y0 + 1, b += y == y1 - 2; }
            box = l * 10 > bh * 9 && r * 10 > bh * 9 && t * 10 > bw * 9 && b * 10 > bw * 9;
        }
        std::nth_element(mine.begin(), mine.begin() + static_cast<long>(n / 2), mine.end(), [&](size_t a, size_t b) { return px[a] < px[b]; });
        uint32_t c = px[mine[n / 2]];
        const auto known = std::find_if(palette.begin(), palette.end(), [&](uint32_t q) { return far(q, c) < 22; });
        if (known != palette.end()) c = *known; else palette.push_back(c);
        out.push_back({static_cast<float>(x0) / per, static_cast<float>(y0) / per, static_cast<float>(x1) / per, static_cast<float>(y1) / per, c, box});
    }
    return out;
}

std::vector<ReadChart> read_charts(const std::vector<ChartFill>& all, const std::vector<ChartLine>& lines, const std::vector<TWord>& words, float page_w, float page_h, const std::vector<ChartLabel>& slanted, const std::vector<ChartArea>& areas) {
    // Shaded bars are drawn as hundreds of thin strips next to each other: one box each, in the colour of the middle.
    std::vector<ChartFill> fills;
    if (all.size() > 20000 && page_w * page_h < 4e6f) {
        // Shading in tiles: painted on a grid of quarter points, connected areas of slowly changing colour are the shapes.
        const int w = static_cast<int>(page_w * 4), h = static_cast<int>(page_h * 4);
        std::vector<uint32_t> px(static_cast<size_t>(w) * static_cast<size_t>(h), 0xFFFFFF);
        for (const auto& q : all) {
            if ((q.x1 - q.x0) * (q.y1 - q.y0) > 0.2f * page_w * page_h) continue;
            const int x0 = std::clamp(static_cast<int>(q.x0 * 4 + 0.5f), 0, w), x1 = std::clamp(static_cast<int>(q.x1 * 4 + 0.5f), 0, w), y0 = std::clamp(static_cast<int>(q.y0 * 4 + 0.5f), 0, h), y1 = std::clamp(static_cast<int>(q.y1 * 4 + 0.5f), 0, h);
            for (int y = y0; y < y1; ++y) std::fill(px.begin() + static_cast<long>(y) * w + x0, px.begin() + static_cast<long>(y) * w + x1, q.rgb);
        }
        fills = painted_shapes(px, w, h, 4.f);
    } else if (all.size() < 3000) fills = all;
    else
        for (size_t i = 0; i < all.size();) {
            ChartFill u = all[i];
            size_t j = i + 1;
            for (; j < all.size(); ++j) {
                const auto& q = all[j];
                const bool stack = std::abs(q.x0 - u.x0) < 0.1f && std::abs(q.x1 - u.x1) < 0.1f && q.y0 < u.y1 + 0.2f && q.y1 > u.y0 - 0.2f;
                const bool side = std::abs(q.y0 - u.y0) < 0.1f && std::abs(q.y1 - u.y1) < 0.1f && q.x0 < u.x1 + 0.2f && q.x1 > u.x0 - 0.2f;
                if (!u.box || !q.box || (!stack && !side)) break;
                u = {std::min(u.x0, q.x0), std::min(u.y0, q.y0), std::max(u.x1, q.x1), std::max(u.y1, q.y1), u.rgb, true};
            }
            u.rgb = all[(i + j) / 2].rgb;
            fills.push_back(u);
            i = j;
        }
    for (const auto& l : lines) {  // bars drawn as thick strokes
        if (l.p.size() != 2 || l.width < 3.f || l.width > 60.f) continue;
        const auto [xa, ya] = l.p[0];
        const auto [xb, yb] = l.p[1];
        const float h = 0.5f * l.width;
        if (std::abs(xa - xb) < 0.05f && std::abs(ya - yb) > 1.f) fills.push_back({xa - h, std::min(ya, yb), xa + h, std::max(ya, yb), l.rgb, true});
        else if (std::abs(ya - yb) < 0.05f && std::abs(xa - xb) > 1.f) fills.push_back({std::min(xa, xb), ya - h, std::max(xa, xb), ya + h, l.rgb, true});
    }
    if (fills.size() > 20000 || lines.size() > 20000 || words.size() > 6000 || words.size() < 6) return {};
    Reader upright(fills, lines, words, false, slanted);
    auto out = upright.run(page_h);
    auto flat = Reader(fills, lines, words, true, slanted).run(page_w);
    // The same boxes can look like a chart both ways: the one with more numbers in it is right.
    for (auto& f : flat) {
        bool keep = true;
        for (size_t k = 0; k < out.size();) {
            const auto& o = out[k];
            const float in = std::max(0.f, std::min(o.x1, f.x1) - std::max(o.x0, f.x0)) * std::max(0.f, std::min(o.y1, f.y1) - std::max(o.y0, f.y0));
            if (in < 0.4f * std::min((o.x1 - o.x0) * (o.y1 - o.y0), (f.x1 - f.x0) * (f.y1 - f.y0))) { ++k; continue; }
            if (o.cells() >= f.cells()) { keep = false; break; }
            out.erase(out.begin() + static_cast<long>(k));
        }
        if (keep) out.push_back(std::move(f));
    }
    upright.pies(areas, out);
    upright.multiples(out);
    if (auto bands = area_bands(areas); bands.empty()) upright.lines(lines, out);
    else {
        // A stroke along the edge of an area says the same once more.
        for (const auto& l : lines) {
            const bool edge = std::any_of(bands.begin(), bands.end(), [&](const ChartLine& a) {
                return a.area && !l.p.empty() && std::all_of(l.p.begin(), l.p.end(), [&](const auto& q) {
                    const float u = height_at(a, q.first, 1.f);
                    return q.first < a.p.front().first + 1.5f || q.first > a.p.back().first - 1.5f || q.second > u - 1.6f;
                }) && std::count_if(l.p.begin(), l.p.end(), [&](const auto& q) { return std::abs(height_at(a, q.first, 1.f) - q.second) < 1.6f; }) * 10 >= static_cast<long>(l.p.size()) * 6;
            });
            if (!edge) bands.push_back(l);
        }
        upright.lines(bands, out);
    }
    if (const auto dots = upright.dot_series(lines, out); !dots.empty()) upright.lines(dots, out);
    // One series in two shades, for instance dark where a difference is certain: two columns of one name that never have a value in the same row.
    for (auto& c : out)
        for (size_t a = 1; a < c.rows[0].size(); ++a)
            for (size_t b = a + 1; b < c.rows[0].size();) {
                const bool one = c.rows[0][a] == c.rows[0][b] && std::all_of(c.rows.begin() + 1, c.rows.end(), [&](const auto& row) { return row.size() == c.rows[0].size() && (row[a].empty() || row[b].empty()); });
                if (!one) { ++b; continue; }
                for (auto& row : c.rows) { if (row[a].empty()) row[a] = row[b]; row.erase(row.begin() + static_cast<long>(b)); }
            }
    // Shaded cells of a table look like bars, but a chart leaves few numbers inside of it unexplained.
    std::erase_if(out, [&](const ReadChart& c) {
        size_t left = 0;
        std::vector<char> used(words.size(), 0);
        for (int w : c.used) used[static_cast<size_t>(w)] = 1;
        for (size_t w = 0; w < words.size(); ++w) {
            const float cx = 0.5f * (words[w].x0 + words[w].x1), cy = 0.5f * (words[w].y0 + words[w].y1);
            left += !used[w] && cx > c.x0 && cx < c.x1 && cy > c.y0 && cy < c.y1 && number(words[w].text);
        }
        return left >= 8 && left > (c.rows.size() - 1) * (c.rows[0].size() - 1);
    });
    std::sort(out.begin(), out.end(), [](const ReadChart& a, const ReadChart& b) { return a.y0 != b.y0 ? a.y0 < b.y0 : a.x0 < b.x0; });
    return out;
}

}  // namespace binnocr
