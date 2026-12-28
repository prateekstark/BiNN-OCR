#include <tuple>
#include "structure/rule_table.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <unordered_set>

namespace binnocr {
namespace {

struct Seg { float x0, x1; std::vector<int> w; };
struct Line { float y0, y1; std::vector<int> w; std::vector<Seg> segs; float cy() const { return 0.5f * (y0 + y1); } };

float median(std::vector<float> v, float def) {
    if (v.empty()) return def;
    std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
    return v[v.size() / 2];
}

bool horizontal(const TRule& r) { return r.x1 - r.x0 >= r.y1 - r.y0; }

// Joins collinear pieces of a rule. `h`: horizontal.
std::vector<TRule> merge_rules(const std::vector<TRule>& in, bool h) {
    std::vector<TRule> v;
    for (const auto& r : in) if (horizontal(r) == h) v.push_back(r);
    auto pos = [&](const TRule& r) { return h ? 0.5f * (r.y0 + r.y1) : 0.5f * (r.x0 + r.x1); };
    std::sort(v.begin(), v.end(), [&](const TRule& a, const TRule& b) { return pos(a) != pos(b) ? pos(a) < pos(b) : (h ? a.x0 < b.x0 : a.y0 < b.y0); });
    std::vector<TRule> out;
    for (bool more = true; more;) {
        more = false;
        out.clear();
        for (const auto& r : v) {
            bool done = false;
            for (size_t k = out.size(); k-- > 0 && pos(r) - pos(out[k]) <= 1.6f;) {
                TRule& o = out[k];
                const float gap = h ? std::max(r.x0 - o.x1, o.x0 - r.x1) : std::max(r.y0 - o.y1, o.y0 - r.y1);
                if (gap > 3.5f) continue;
                if (h) { o.x0 = std::min(o.x0, r.x0); o.x1 = std::max(o.x1, r.x1); }
                else { o.y0 = std::min(o.y0, r.y0); o.y1 = std::max(o.y1, r.y1); }
                done = more = true;
                break;
            }
            if (!done) out.push_back(r);
        }
        v = out;
    }
    return out;
}

std::vector<Line> text_lines(const std::vector<TWord>& words, std::vector<int> ids, float med_h) {
    std::sort(ids.begin(), ids.end(), [&](int a, int b) { return words[a].y0 + words[a].y1 < words[b].y0 + words[b].y1; });
    std::vector<Line> lines;
    for (int i : ids) {
        const auto& w = words[i];
        Line* best = nullptr;
        float bo = 0.f;
        for (size_t k = lines.size(); k-- > 0 && lines.size() - k <= 4;) {
            auto& l = lines[k];
            const float ov = std::min(l.y1, w.y1) - std::max(l.y0, w.y0), mh = std::min(l.y1 - l.y0, w.y1 - w.y0);
            if (ov > 0.55f * mh && ov > bo) { bo = ov; best = &l; }
        }
        if (best) {
            best->w.push_back(i);
            // Tall words (superscripts, formulas) must not make a line swallow its neighbours.
            if (w.y1 - w.y0 < 1.3f * med_h && best->w.size() < 4) { best->y0 = std::min(best->y0, w.y0); best->y1 = std::max(best->y1, w.y1); }
        } else lines.push_back({w.y0, w.y1, {i}, {}});
    }
    std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) { return a.cy() < b.cy(); });
    for (auto& l : lines) {
        std::sort(l.w.begin(), l.w.end(), [&](int a, int b) { return words[a].x0 < words[b].x0; });
        for (int i : l.w) {
            if (!l.segs.empty() && words[i].x0 - l.segs.back().x1 <= 0.5f * med_h) {
                l.segs.back().x1 = std::max(l.segs.back().x1, words[i].x1);
                l.segs.back().w.push_back(i);
            } else l.segs.push_back({words[i].x0, words[i].x1, {i}});
        }
    }
    return lines;
}

// Text runs separated by clearly more than a (possibly stretched) word space.
size_t wide_cells(const Line& l, float h) {
    size_t n = l.segs.empty() ? 0 : 1;
    for (size_t k = 1; k < l.segs.size(); ++k) n += l.segs[k].x0 - l.segs[k - 1].x1 > 0.8f * h;
    return n;
}

// Paragraph text: several lines whose runs are long.
bool running_text(const std::vector<Line>& lines, float h) {
    if (lines.size() < 4) return false;
    size_t cells = 0, wn = 0, streak = 0;
    for (const auto& l : lines) {
        const size_t c = wide_cells(l, h);
        cells += c; wn += l.w.size();
        streak = c == 1 && l.w.size() >= 7 ? streak + 1 : 0;
        if (streak >= 3) return true;
    }
    return wn * 10 > cells * 55;
}

bool numeric(const std::string& s) {
    int d = 0, a = 0;
    for (unsigned char c : s) { d += std::isdigit(c) != 0; a += std::isalpha(c) != 0; }
    return d > 0 && a <= 2 && a <= d;
}

// Column headings that count up in equal steps: 12, 24, 36, ... or 12-24, 24-36, ... or a run of years.
bool counts_up(const std::vector<std::string>& cells) {
    std::vector<long> v;
    for (const auto& c : cells) {
        if (c.empty() || !std::isdigit(static_cast<unsigned char>(c[0]))) { if (v.empty()) continue; break; }
        char* end = nullptr;
        const long n = std::strtol(c.c_str(), &end, 10);
        if (*end != 0 && *end != '-') return false;
        v.push_back(n);
    }
    if (v.size() < 4 || v[1] == v[0]) return false;
    for (size_t i = 2; i < v.size(); ++i) if (v[i] - v[i - 1] != v[1] - v[0]) return false;
    return true;
}

int word_count(const std::string& s) {
    int n = 0;
    bool in = false;
    for (unsigned char c : s) { const bool sp = std::isspace(c) != 0; if (!sp && !in) ++n; in = !sp; }
    return n;
}

void append_text(std::string& dst, const std::string& t) {
    if (t.empty()) return;
    if (!dst.empty() && !join_hyphen(dst, t) && dst.back() != ' ') dst += ' ';
    dst += t;
}

struct Cell { std::string text; int rs = 1, cs = 1; bool head = false, covered = false; };

bool year(const std::string& s) {
    size_t at = s.find("19");
    if (at == std::string::npos) at = s.find("20");
    return at != std::string::npos && at + 4 <= s.size() && std::isdigit(static_cast<unsigned char>(s[at + 2])) && std::isdigit(static_cast<unsigned char>(s[at + 3])) &&
           (at == 0 || !std::isdigit(static_cast<unsigned char>(s[at - 1]))) && s.find_first_of(",.%$") == std::string::npos;
}

}  // namespace

bool sentence_cells(const std::vector<std::vector<std::string>>& rows) {
    static const std::unordered_set<std::string> small = {"of", "the", "and", "in", "to", "for", "is", "was", "are", "with", "that", "by", "on", "as", "or", "from", "we",
                                                          "de", "la", "et", "les", "des", "und", "der", "die", "von", "el", "en", "los", "que", "del"};
    size_t spread = 0;
    for (const auto& r : rows) {
        size_t single = 0, func = 0;
        for (const auto& c : r) if (!c.empty()) single += word_count(c) == 1, func += small.count(c);
        spread += single >= 6 && func >= 2;
    }
    return spread > 0 && spread * 4 >= rows.size();
}

bool flowing_cells(const std::vector<std::vector<std::string>>& rows) {
    size_t cells = 0, wordsn = 0, nums = 0, pairs = 0, on = 0;
    for (size_t r = 0; r < rows.size(); ++r)
        for (size_t c = 0; c < rows[r].size(); ++c) {
            const std::string& x = rows[r][c];
            if (x.empty()) continue;
            const int k = word_count(x);
            ++cells;
            wordsn += static_cast<size_t>(k);
            nums += k <= 3 && std::any_of(x.begin(), x.end(), [](unsigned char ch) { return std::isdigit(ch); });
            if (!r || c >= rows[r - 1].size() || rows[r - 1][c].empty()) continue;
            ++pairs;
            on += std::islower(static_cast<unsigned char>(x[0])) && !std::strchr(".:;", rows[r - 1][c].back());
        }
    return on >= 4 && on * 10 >= pairs * 3 && wordsn * 2 >= cells * 5 && nums * 100 < cells * 35;
}

void tidy_table(DocBlock& t) {
    // As a grid of positions; covered positions belong to a cell on the left or above.
    const bool plain = t.table_cells.empty();
    if (plain)
        for (const auto& r : t.table_rows) {
            t.table_cells.emplace_back();
            for (const auto& c : r) t.table_cells.back().push_back({c, 1, 1, t.table_cells.size() == 1});
        }
    const size_t nr = t.table_cells.size();
    struct Pos { int cell = -1; bool origin = false; };  // index into the row of its origin
    std::vector<std::vector<Pos>> g(nr);
    size_t nc = 0;
    for (size_t r = 0; r < nr; ++r) {
        size_t c = 0;
        for (size_t k = 0; k < t.table_cells[r].size(); ++k) {
            const auto& x = t.table_cells[r][k];
            while (c < g[r].size() && g[r][c].cell >= 0) ++c;
            for (size_t i = r; i < std::min(nr, r + static_cast<size_t>(std::max(1, x.rowspan))); ++i) {
                if (g[i].size() < c + static_cast<size_t>(std::max(1, x.colspan))) g[i].resize(c + static_cast<size_t>(std::max(1, x.colspan)));
                for (size_t j = c; j < c + static_cast<size_t>(std::max(1, x.colspan)); ++j) g[i][j] = {static_cast<int>(k), i == r && j == c};
            }
            c += static_cast<size_t>(std::max(1, x.colspan));
        }
        nc = std::max(nc, g[r].size());
    }
    for (auto& r : g) r.resize(nc);
    auto cell = [&](size_t r, size_t c) -> TableCell* { return g[r][c].origin ? &t.table_cells[r][static_cast<size_t>(g[r][c].cell)] : nullptr; };

    for (auto& row : t.table_cells)
        for (size_t k = 0; k + 1 < row.size(); ++k) {
            std::string &a = row[k].text, &b = row[k + 1].text;
            if (b.empty() || !(std::isdigit(static_cast<unsigned char>(b[0])) || b[0] == '(' || b[0] == '-' || b[0] == '.')) continue;
            for (const char* sign : {"$", "\xE2\x82\xAC", "\xC2\xA3", "\xC2\xA5"}) {
                const size_t m = std::strlen(sign);
                if (a.size() < m || a.compare(a.size() - m, m, sign) != 0 || (a.size() > m && a[a.size() - m - 1] != ' ')) continue;
                if (a.size() > m && std::none_of(a.begin(), a.end(), [](unsigned char c) { return std::isdigit(c); })) continue;  // "Price in $"
                a.resize(a.size() - m);
                while (!a.empty() && a.back() == ' ') a.pop_back();
                b = std::string(sign) + " " + b;
                break;
            }
        }

    size_t nh = 0;
    while (nh < nr && !t.table_cells[nh].empty() && t.table_cells[nh][0].header) ++nh;
    std::vector<char> gone(nc, 0);
    size_t left = nc;
    if (nr >= nh + 3 && nh >= 1)
        for (size_t c = 0; c < nc && left > 2; ++c) {
            bool stray = true;
            for (size_t r = 0; r < nr && stray; ++r) {
                const TableCell* x = cell(r, c);
                if (g[r][c].cell < 0) continue;
                if (!x || x->colspan > 1) { stray = r < nh && !x && c > 0 && g[r][c].cell == g[r][c - 1].cell; continue; }  // inside a group heading
                stray = x->rowspan == 1 && (x->text.empty() || r + 1 < nh);
            }
            if (!stray) continue;
            for (size_t r = 0; r < nh; ++r) {
                TableCell* x = cell(r, c);
                if (!x) {  // a group heading that covers this column loses one
                    size_t k = c;
                    while (k > 0 && !g[r][k].origin) --k;
                    if (TableCell* y = cell(r, k); y && y->colspan > 1) --y->colspan;
                    continue;
                }
                if (x->text.empty()) continue;
                TableCell *l = nullptr, *q = nullptr;
                for (size_t k = c; k-- > 0;) if (!gone[k]) { l = cell(r, k); break; }
                if (c + 1 < nc) q = cell(r, c + 1);
                if (l && !l->text.empty()) l->text += " " + x->text;
                else if (q) q->text = x->text + (q->text.empty() ? "" : " " + q->text);
                else if (l) l->text = x->text;
            }
            gone[c] = 1;
            --left;
        }
    if (left < nc)
        for (size_t r = 0; r < nr; ++r) {
            std::vector<TableCell> keep;
            for (size_t c = 0; c < nc; ++c) {
                const TableCell* x = cell(r, c);
                if (x && !(gone[c] && x->colspan <= 1)) keep.push_back(*x);
            }
            t.table_cells[r] = std::move(keep);
        }

    // The plain grid again, for LaTeX and JSON.
    std::vector<std::vector<int>> busy(nr, std::vector<int>(left, 0));
    t.table_rows.assign(nr, std::vector<std::string>(left));
    for (size_t r = 0; r < nr; ++r) {
        size_t c = 0;
        for (const auto& x : t.table_cells[r]) {
            while (c < left && busy[r][c]) ++c;
            if (c >= left) break;
            t.table_rows[r][c] = x.text;
            for (size_t i = r; i < std::min(nr, r + static_cast<size_t>(std::max(1, x.rowspan))); ++i)
                for (size_t j = c; j < std::min(left, c + static_cast<size_t>(std::max(1, x.colspan))); ++j) busy[i][j] = 1;
        }
    }
    if (plain) t.table_cells.clear();
}

bool prose_like(const std::vector<std::vector<std::string>>& rows) {
    size_t cells = 0, words = 0, nums = 0, longc = 0, nc = 0;
    for (const auto& r : rows) {
        nc = std::max(nc, r.size());
        for (const auto& c : r) if (!c.empty()) { const int w = word_count(c); ++cells; words += static_cast<size_t>(w); nums += numeric(c); longc += w >= 6; }
    }
    if (cells == 0 || nc > 4) return false;
    return nums * 6 < cells && (words > cells * 5 || longc * 10 >= cells * 4);
}

bool build_table_region(const std::vector<TWord>& words, const std::vector<TRule>& rules, float X0, float Y0, float X1, float Y1, BuiltTable& out) {
    std::vector<int> ids;
    std::vector<float> hs;
    for (size_t i = 0; i < words.size(); ++i) {
        const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
        if (cx < X0 - 1 || cx > X1 + 1 || cy < Y0 - 1 || cy > Y1 + 1) continue;
        ids.push_back(static_cast<int>(i));
        hs.push_back(words[i].y1 - words[i].y0);
    }
    if (ids.size() < 4) return false;
    const float h = std::max(3.f, median(hs, 10.f));
    auto lines = text_lines(words, ids, h);
    if (lines.size() < 2) return false;

    std::vector<TRule> local;
    for (const auto& r : rules)
        if (r.x1 > X0 - 3 && r.x0 < X1 + 3 && r.y1 > Y0 - 3 && r.y0 < Y1 + 3) local.push_back(r);
    std::vector<TRule> H = merge_rules(local, true), V = merge_rules(local, false);
    std::erase_if(H, [&](const TRule& r) { return r.x1 - r.x0 < 0.8f * h; });
    std::erase_if(V, [&](const TRule& r) { return r.y1 - r.y0 < 0.7f * h; });
    const float W = X1 - X0, T = Y1 - Y0;

    // --- columns
    std::vector<float> cuts;
    {
        std::vector<std::pair<float, float>> vx;  // position, total length
        for (const auto& r : V) {
            const float x = 0.5f * (r.x0 + r.x1), len = r.y1 - r.y0;
            if (!vx.empty() && x - vx.back().first < 3.f) vx.back().second += len;
            else vx.push_back({x, len});
        }
        float left = 1e9f, right = -1e9f;
        for (int i : ids) { left = std::min(left, words[i].x0); right = std::max(right, words[i].x1); }
        for (auto& [x, len] : vx) if (len > 0.3f * T && x > left + 0.3f * h && x < right - 0.3f * h) cuts.push_back(x);
    }
    const bool lattice = !cuts.empty();

    float head_y = -1e9f;  // lower edge of the header according to the first inner full-width rule
    {
        std::vector<float> inner;
        for (const auto& r : H) {
            const float y = 0.5f * (r.y0 + r.y1);
            if (r.x1 - r.x0 > 0.6f * W && y > lines.front().cy() && y < lines.back().cy()) inner.push_back(y);
        }
        std::sort(inner.begin(), inner.end());
        if (!inner.empty() && inner[0] - Y0 < 0.75f * T) head_y = inner[0];
        // A header is short and made of words.
        size_t above = 0, cells = 0, nums = 0;
        for (const auto& l : lines) {
            if (l.cy() >= head_y) continue;
            ++above;
            std::vector<std::string> t;
            for (const auto& s : l.segs) { t.emplace_back(); for (int w : s.w) append_text(t.back(), words[static_cast<size_t>(w)].text); }
            cells += t.size();
            if (!counts_up(t)) for (const auto& x : t) nums += numeric(x);
        }
        if (above > 6 || nums * 3 > cells || (nums > 0 && head_y - Y0 > 0.45f * T)) head_y = -1e9f;
    }
    float leaf_y = -1e9f;  // last header line: its phrases belong to single columns
    for (const auto& l : lines) if (l.cy() < head_y) leaf_y = std::max(leaf_y, l.cy());
    // A triangle: headings that count up, above rows that get shorter and shorter.
    bool counting = std::any_of(lines.begin(), lines.end(), [&](const Line& l) {
        std::vector<std::string> t;
        for (const auto& s : l.segs) { t.emplace_back(); for (int w : s.w) append_text(t.back(), words[static_cast<size_t>(w)].text); }
        return counts_up(t);
    });
    if (counting) {
        size_t most = 0, shorter = 0, steps = 0, before = 0;
        for (const auto& l : lines) {
            if (l.cy() <= head_y || l.segs.size() < 2) { before = 0; continue; }
            if (before) ++steps, shorter += l.segs.size() < before;
            before = l.segs.size(), most = std::max(most, before);
        }
        counting = most >= 5 && steps >= 3 && shorter * 10 >= steps * 5;
    }
    auto stream_cuts = [&](float a, float b, bool strict) {
        std::vector<const Line*> use;
        size_t body = 0;
        for (const auto& l : lines) body += l.cy() > head_y;
        for (const auto& l : lines) {
            if (l.cy() <= head_y && body >= 2) continue;
            int n = 0;
            float widest = 0;
            for (const auto& s : l.segs) if (s.x1 > a && s.x0 < b) { ++n; widest = std::max(widest, s.x1 - s.x0); }
            if (n >= 2 || (strict && n == 1 && widest < 0.6f * (b - a))) use.push_back(&l);
        }
        std::vector<float> res;
        if (use.size() < 2) return res;
        // Lines with far fewer cells than usual (titles, group rows) say nothing about the columns.
        {
            std::vector<size_t> nc;
            for (const Line* l : use) nc.push_back(l->segs.size());
            std::nth_element(nc.begin(), nc.begin() + static_cast<long>(nc.size() / 2), nc.end());
            const size_t med = nc[nc.size() / 2];
            std::vector<const Line*> k;
            for (const Line* l : use) if (l->segs.size() * 2 >= med) k.push_back(l);
            if (k.size() >= 3) use = k;
        }
        std::vector<const Line*> heads;  // all lines, if only some of them count
        // Headings between the rows hang over the gaps of the numbers: with enough rows of numbers only those count.
        {
            std::vector<const Line*> k;
            for (const Line* l : use) {
                size_t nums = 0;
                for (const auto& s : l->segs) { std::string t; for (int w : s.w) append_text(t, words[static_cast<size_t>(w)].text); nums += numeric(t) || t == "-" || t == "\xE2\x80\x94"; }
                if (nums * 2 >= l->segs.size()) k.push_back(l);
            }
            if (k.size() >= 6 && k.size() * 10 >= use.size() * 6 && k.size() < use.size()) heads = use, use = k;
        }
        const int nb = std::max(1, static_cast<int>(std::ceil(b - a)));
        std::vector<int> cov(static_cast<size_t>(nb), 0);
        for (const Line* l : use)
            for (const auto& s : l->segs) {
                const int i0 = std::max(0, static_cast<int>(s.x0 - a)), i1 = std::min(nb - 1, static_cast<int>(s.x1 - a));
                for (int i = i0; i <= i1; ++i) ++cov[static_cast<size_t>(i)];
            }
        const int n = static_cast<int>(use.size());
        // In a triangle the last columns have one or two entries; there every row counts.
        const int thr = n < 8 || counting ? 0 : std::max(1, static_cast<int>(std::max(use.size(), heads.size())) * 13 / 100);
        const float gmin = strict ? (n >= 4 ? 0.6f * h : 1.0f * h) : (n >= 4 ? 0.42f * h : 0.75f * h);
        int i = 0;
        while (i < nb && cov[static_cast<size_t>(i)] <= thr) ++i;
        while (i < nb) {
            while (i < nb && cov[static_cast<size_t>(i)] > thr) ++i;
            const int s = i;
            while (i < nb && cov[static_cast<size_t>(i)] <= thr) ++i;
            if (i >= nb || static_cast<float>(i - s) < gmin) continue;
            float at = 0.5f * static_cast<float>(s + i);
            if (!heads.empty()) {  // inside the gap, where the headings leave room too
                std::vector<int> over(static_cast<size_t>(i - s) + 1, 0);
                for (const Line* l : heads) for (const auto& g : l->segs) for (int q = std::max(s, static_cast<int>(g.x0 - a)); q <= std::min(i, static_cast<int>(g.x1 - a)); ++q) ++over[static_cast<size_t>(q - s)];
                const int low = *std::min_element(over.begin(), over.end());
                // The widest such stretch: a narrow one is a space inside of a heading.
                for (int q = s, wide = 0; q <= i;) {
                    if (over[static_cast<size_t>(q - s)] != low) { ++q; continue; }
                    const int from = q;
                    while (q <= i && over[static_cast<size_t>(q - s)] == low) ++q;
                    if (q - from > wide) wide = q - from, at = 0.5f * static_cast<float>(from + q - 1);
                }
            }
            res.push_back(a + at);
        }
        return res;
    };
    if (!lattice) cuts = stream_cuts(X0, X1, false);
    else {
        // A ruled column may still hold several unruled ones.
        std::vector<float> edges = {X0};
        edges.insert(edges.end(), cuts.begin(), cuts.end());
        edges.push_back(X1);
        std::vector<float> extra;
        for (size_t k = 0; k + 1 < edges.size(); ++k) {
            size_t two = 0, any = 0;
            for (const auto& l : lines) { int c = 0; for (const auto& s : l.segs) c += s.x0 > edges[k] - 1 && s.x1 < edges[k + 1] + 1; two += c >= 2; any += c >= 1; }
            // In a triangle of numbers the lower rows leave the columns on the right empty: count the rows that reach this column.
            if (two >= 2 && (two * 10 >= lines.size() * 6 || (two >= 4 && two * 10 >= any * 6))) for (float c : stream_cuts(edges[k] + 1, edges[k + 1] - 1, true)) extra.push_back(c);
        }
        cuts.insert(cuts.end(), extra.begin(), extra.end());
        std::sort(cuts.begin(), cuts.end());
    }
    // Borders drawn cell by cell: where two horizontal pieces meet there is a column boundary, even without a
    // vertical rule.
    {
        std::vector<const TRule*> hs;
        for (const auto& r : local) if (horizontal(r) && r.x1 - r.x0 > 0.8f * h) hs.push_back(&r);
        std::vector<std::pair<float, int>> joints;
        for (const auto* a : hs)
            for (const auto* b : hs) {
                if (a == b || std::abs(a->y0 - b->y0) > 1.f || b->x0 < a->x1 - 1.f || b->x0 - a->x1 > 3.5f) continue;
                const float x = 0.5f * (a->x1 + b->x0);
                bool seen = false;
                for (auto& [jx, n] : joints) if (std::abs(jx - x) < 2.5f) { ++n; seen = true; break; }
                if (!seen) joints.push_back({x, 1});
            }
        for (const auto& [x, n] : joints) {
            size_t cross = 0, left = 0, right = 0;
            for (const auto& l : lines) {
                bool c = false, lf = false, rt = false;
                for (int w : l.w) { const auto& q = words[static_cast<size_t>(w)]; c = c || (q.x0 < x - 1.f && q.x1 > x + 1.f); lf = lf || q.x1 <= x + 1.f; rt = rt || q.x0 >= x - 1.f; }
                cross += c; left += lf; right += rt;
            }
            bool near = false;
            for (float c : cuts) near = near || std::abs(c - x) < 4.f;
            if (!near && cross * 10 <= lines.size() && left >= 2 && right >= 2) cuts.push_back(x);
        }
        std::sort(cuts.begin(), cuts.end());
        // Double rules leave slivers without text: keep one cut per sliver.
        for (size_t k = 0; k + 1 < cuts.size();) {
            bool any = false;
            for (int i : ids) { const float cx = 0.5f * (words[static_cast<size_t>(i)].x0 + words[static_cast<size_t>(i)].x1); any = any || (cx > cuts[k] && cx < cuts[k + 1]); }
            if (!any && cuts[k + 1] - cuts[k] < 1.2f * h) cuts.erase(cuts.begin() + static_cast<long>(k));
            else ++k;
        }
    }
    // "label 118": numbers set so close to long labels that no gutter is left. Their alignment gives them away.
    {
        std::vector<float> edges = {X0};
        edges.insert(edges.end(), cuts.begin(), cuts.end());
        edges.push_back(X1);
        std::vector<float> extra;
        for (size_t k = 0; k + 1 < edges.size(); ++k) {
            size_t have = 0, hit = 0, alpha = 0;
            float nx0 = 1e9f, r0 = 1e9f, r1 = -1e9f, c0 = 1e9f, c1 = -1e9f, p0 = 1e9f, p1 = -1e9f;
            for (const auto& l : lines) {
                if (l.cy() <= head_y) continue;
                std::vector<int> in;
                for (int w : l.w) { const float cx = 0.5f * (words[static_cast<size_t>(w)].x0 + words[static_cast<size_t>(w)].x1); if (cx > edges[k] && cx < edges[k + 1]) in.push_back(w); }
                if (in.empty()) continue;
                ++have;
                const auto& last = words[static_cast<size_t>(in.back())];
                if (in.size() < 2 || !numeric(last.text)) continue;
                ++hit;
                alpha += !numeric(words[static_cast<size_t>(in[in.size() - 2])].text);
                nx0 = std::min(nx0, last.x0);
                p0 = std::min(p0, words[static_cast<size_t>(in[in.size() - 2])].x1); p1 = std::max(p1, words[static_cast<size_t>(in[in.size() - 2])].x1);
                r0 = std::min(r0, last.x1); r1 = std::max(r1, last.x1);
                c0 = std::min(c0, 0.5f * (last.x0 + last.x1)); c1 = std::max(c1, 0.5f * (last.x0 + last.x1));
            }
            if (hit >= 4 && alpha * 3 >= hit && hit * 10 >= have * 7 && std::min(r1 - r0, c1 - c0) < 0.9f * h && p1 - p0 > h) extra.push_back(nx0 - 0.1f * h);
        }
        cuts.insert(cuts.end(), extra.begin(), extra.end());
        std::sort(cuts.begin(), cuts.end());
    }
    // A column that holds nothing but currency signs belongs to the numbers on its right; one of percent signs or
    // closing brackets to the numbers on its left.
    if (!cuts.empty() && cuts.size() <= 60) {
        std::vector<int> cur(cuts.size() + 1, 0), pct(cuts.size() + 1, 0), oth(cuts.size() + 1, 0);
        bool body = false;  // headings end where the first sign stands
        for (const auto& l : lines) {
            for (int w : l.w) { const std::string& t = words[static_cast<size_t>(w)].text; body = body || t == "$" || t == "%" || t == "\xE2\x82\xAC" || t == "\xC2\xA3" || t == ")"; }
            if (l.cy() < head_y || !body) continue;
            for (int w : l.w) {
                const auto& q = words[static_cast<size_t>(w)];
                const size_t c = static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), 0.5f * (q.x0 + q.x1)) - cuts.begin());
                static const std::vector<std::string> kCur = {"$", "\xE2\x82\xAC", "\xC2\xA3", "\xC2\xA5", "US$", "C$", "A$", "Rs.", "\xE2\x82\xB9", "RM", "CHF", "($"};
                if (std::find(kCur.begin(), kCur.end(), q.text) != kCur.end()) ++cur[c];
                else if (q.text == "%" || q.text == ")" || q.text == ")%" || q.text == "%)" || q.text == "x") ++pct[c];
                else ++oth[c];
            }
        }
        std::vector<float> keep;
        for (size_t k = 0; k < cuts.size(); ++k) {
            const bool left_sign = cur[k] > 0 && oth[k] == 0 && pct[k] == 0, right_sign = pct[k + 1] > 0 && oth[k + 1] == 0 && cur[k + 1] == 0;
            if (!left_sign && !right_sign) keep.push_back(cuts[k]);
        }
        cuts = std::move(keep);
    }
    // Labels that are partly centred and partly flush left leave a gap that no row fills on both sides: one column.
    if (cuts.size() >= 3 && std::none_of(V.begin(), V.end(), [&](const TRule& r) { return std::abs(0.5f * (r.x0 + r.x1) - cuts[0]) < 3.f; })) {
        size_t a = 0, b = 0, both = 0;
        float last_y = -1e9f;  // the line before, if it fills only one of the two
        int last = 0;
        for (const auto& l : lines) {
            bool p = false, q = false;
            for (int w : l.w) { const float cx = 0.5f * (words[static_cast<size_t>(w)].x0 + words[static_cast<size_t>(w)].x1); p = p || cx < cuts[0]; q = q || (cx > cuts[0] && cx < cuts[1]); }
            const bool across = std::any_of(l.segs.begin(), l.segs.end(), [&](const Seg& s) { return s.x0 < cuts[0] && s.x1 > cuts[0]; });
            const int now = p && !q ? 1 : q && !p ? 2 : 0;
            // A label centred between two rows stands on a line of its own, less than a line away from its row.
            both += (p && q && !across) || (now && last && now != last && l.cy() - last_y < 0.92f * h);
            a += now == 1, b += now == 2;
            last = now, last_y = l.cy();
        }
        if (both == 0 && a >= 2 && b >= 2) cuts.erase(cuts.begin());
    }
    if (cuts.empty() || cuts.size() > 80) return false;
    const size_t nc = cuts.size() + 1;
    auto col_of = [&](float x) { return static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), x) - cuts.begin()); };
    auto col_x0 = [&](size_t c) { return c == 0 ? X0 : cuts[c - 1]; };
    auto col_x1 = [&](size_t c) { return c + 1 == nc ? X1 : cuts[c]; };

    // --- per line: which columns hold text, and which runs cross a cut
    struct LCell { std::string text; size_t a, b; float x0, x1; };
    std::vector<std::vector<LCell>> lc(lines.size());
    size_t crossing = 0, long_cells = 0, all_cells = 0;
    for (size_t li = 0; li < lines.size(); ++li) {
        const auto& l = lines[li];
        size_t next_free = 0;  // first column to the right of the previous run
        for (size_t si = 0; si < l.segs.size(); ++si) {
            const auto& s = l.segs[si];
            auto first = [&](const Seg& q) { return col_of(q.x0 + std::min(0.3f * h, 0.3f * (q.x1 - q.x0))); };
            size_t a = first(s), b = col_of(s.x1 - std::min(0.3f * h, 0.3f * (s.x1 - s.x0)));
            // A heading wider than its column hangs over a cut; it does not span a column that has its own heading.
            const size_t mid = col_of(0.5f * (s.x0 + s.x1));
            if (si + 1 < l.segs.size()) while (b > a && b > mid && first(l.segs[si + 1]) == b) --b;
            while (a < b && a < mid && a < next_free) ++a;
            next_free = b + 1;
            bool ruled = false;
            for (size_t k = a; k < b; ++k)
                for (const auto& r : V) ruled = ruled || (std::abs(0.5f * (r.x0 + r.x1) - cuts[k]) < 3.f && r.y0 < l.cy() && r.y1 > l.cy());
            bool lone = l.segs.size() == 1 || (l.cy() <= head_y && l.cy() < leaf_y - 0.3f * h);
            if (!ruled && !lone && a != b) {
                // One phrase across a gutter ("DISTRICT 20 (WEST CENTRAL)") or two cells set close together?
                float gap = 0.f, typ = 0.f;
                bool num_right = false;
                for (size_t k = 1; k < s.w.size(); ++k) {
                    const auto &p = words[static_cast<size_t>(s.w[k - 1])], &q = words[static_cast<size_t>(s.w[k])];
                    const float d = q.x0 - p.x1;
                    if (col_of(0.5f * (p.x0 + p.x1)) != col_of(0.5f * (q.x0 + q.x1))) { gap = std::max(gap, d); num_right = num_right || numeric(q.text) || numeric(p.text); }
                    else typ = std::max(typ, d);
                }
                if (typ <= 0.f) typ = 0.25f * h;
                lone = l.cy() > head_y && !num_right && gap < 1.25f * typ;
            }
            if (lone && a != b && !ruled && s.w.size() > b - a + 1) {
                // Headings side by side: the spaces at the column borders are wider than the ones inside.
                float at_cut = 1e9f, inside = 0.f;
                size_t seen = 0;
                for (size_t k = 1; k < s.w.size(); ++k) {
                    const auto &p = words[static_cast<size_t>(s.w[k - 1])], &q = words[static_cast<size_t>(s.w[k])];
                    const float d = q.x0 - p.x1;
                    if (col_of(0.5f * (p.x0 + p.x1)) != col_of(0.5f * (q.x0 + q.x1))) at_cut = std::min(at_cut, d), ++seen;
                    else inside = std::max(inside, d);
                }
                if (seen == b - a && inside > 0.f && at_cut > 1.4f * inside) lone = false;
            }
            if (lone && s.w.size() == b - a + 1 && b - a >= 2) {  // one word per column: headings set close together
                bool each = true;
                for (size_t k = 0; k < s.w.size(); ++k) { const auto& q = words[static_cast<size_t>(s.w[k])]; each = each && col_of(0.5f * (q.x0 + q.x1)) == a + k; }
                lone = !each;
            }
            if (a == b || (!ruled && lone)) {
                LCell c{"", a, b, s.x0, s.x1};
                for (int w : s.w) append_text(c.text, words[w].text);
                lc[li].push_back(std::move(c));
                crossing += a != b;
            } else {
                for (int w : s.w) {  // split at the cuts
                    const size_t c = col_of(0.5f * (words[w].x0 + words[w].x1));
                    if (!lc[li].empty() && lc[li].back().a == c && lc[li].back().b == c && lc[li].back().x1 >= s.x0) { append_text(lc[li].back().text, words[w].text); lc[li].back().x1 = words[w].x1; }
                    else lc[li].push_back({words[w].text, c, c, words[w].x0, words[w].x1});
                }
            }
        }
        // A currency sign at the end of a cell belongs to the number in the next one.
        for (size_t k = 0; k + 1 < lc[li].size(); ++k) {
            std::string &t = lc[li][k].text, &n = lc[li][k + 1].text;
            for (const char* sign : {" $", " \xE2\x82\xAC", " \xC2\xA3", " \xC2\xA5"}) {
                const size_t m = std::strlen(sign);
                if (t == sign + 1 && !n.empty() && (std::isdigit(static_cast<unsigned char>(n[0])) || n[0] == '(')) {  // alone, in the label column
                    n = t + " " + n;
                    t.clear();
                    break;
                }
                if (t.size() <= m || t.compare(t.size() - m, m, sign) != 0 || n.empty() || !(std::isdigit(static_cast<unsigned char>(n[0])) || n[0] == '(' || n[0] == '-' || static_cast<unsigned char>(n[0]) == 0xE2)) continue;
                t.resize(t.size() - m);
                n = std::string(sign + 1) + " " + n;
            }
        }
        std::erase_if(lc[li], [](const LCell& c) { return c.text.empty(); });
        for (const auto& c : lc[li]) { ++all_cells; long_cells += word_count(c.text) >= 7; }
    }
    if (!lattice && crossing * 10 > lines.size() * 4) return false;
    if (!lattice && long_cells * 10 > all_cells * 5) return false;

    // Headings of several lines are often set flush with the last one. Each piece belongs to the column of the piece below it.
    size_t head_end = 0;  // last line before the first row with numbers
    {
        size_t li = 0;
        auto has_num = [&](size_t i) { for (const auto& c : lc[i]) if (c.a > 0 && numeric(c.text)) return true; return false; };
        while (li < lines.size() && li < 9 && !has_num(li)) ++li;
        if (li >= 2 && li < std::min<size_t>(9, lines.size())) head_end = li - 1;
        if (head_y > -1e8f) while (head_end > 0 && lines[head_end].cy() > head_y) --head_end;  // the rule below the heading
        else if (head_end > 4) head_end = 0;
        for (size_t k = head_end; k-- > 0;) {
            if (lines[k + 1].cy() - lines[k].cy() > 1.3f * h) continue;
            for (auto& c : lc[k]) {
                const LCell* one = nullptr;
                size_t n = 0;
                for (const auto& z : lc[k + 1]) if (std::min(c.x1, z.x1) > std::max(c.x0, z.x0)) ++n, one = &z;
                if (n == 1 && one->a == one->b && c.a <= one->a && c.b >= one->a) c.a = c.b = one->a;
            }
        }
    }

    // --- logical rows
    auto ruled_between = [&](size_t li, size_t c) {  // a rule below line li, above li + 1, covering column c
        const float ya = lines[li].cy(), yb = lines[li + 1].cy(), m = 0.5f * (std::max(col_x0(c), lines[li].segs.empty() ? X0 : X0) + col_x1(c));
        const float cw = col_x1(c) - col_x0(c);
        for (const auto& r : H) {
            const float y = 0.5f * (r.y0 + r.y1);
            if (y <= ya || y >= yb || r.x0 >= m || r.x1 <= m) continue;
            // In a drawn grid a border reaches from side to side; shorter lines underline or strike out words.
            if (lattice && std::min(r.x1, col_x1(c)) - std::max(r.x0, col_x0(c)) < 0.94f * cw - 2.f) continue;
            return true;
        }
        return false;
    };
    std::vector<int> nrul(lines.size(), 0);  // number of columns with a rule below the line
    size_t bounds = 0;
    for (size_t li = 0; li + 1 < lines.size(); ++li) {
        for (size_t c = 0; c < nc; ++c) nrul[li] += ruled_between(li, c);
        bounds += nrul[li] > 0;
    }
    auto filled = [&](size_t li) { std::vector<bool> f(nc, false); for (const auto& c : lc[li]) for (size_t k = c.a; k <= c.b; ++k) f[k] = true; return f; };
    std::vector<float> pitch;
    for (size_t li = 0; li + 1 < lines.size(); ++li) pitch.push_back(lines[li + 1].cy() - lines[li].cy());
    std::vector<float> sp = pitch;
    std::sort(sp.begin(), sp.end());
    const float pmin = sp[sp.size() / 10];
    // Fully ruled rows: every interval is one row unless its lines are clearly separate records.
    // In a drawn grid with wrapped text most lines fill a single column: its rows are what the rules enclose.
    size_t several = 0;
    for (const auto& c : lc) several += c.size() >= 2;
    const bool wrapped = lattice && lines.size() >= 5 && ((bounds >= 2 && several * 100 < lines.size() * 45) || (bounds >= 1 && several * 100 < lines.size() * 35));
    const bool ruled_rows = wrapped || (bounds >= 2 && (bounds + 1) * 2 >= std::min(lines.size(), static_cast<size_t>(200)) * (lattice ? 0.5 : 1.2));
    // Intervals between rules that hold several records: at least two columns with two or more numbers.
    std::vector<bool> records(lines.size(), false);
    for (size_t a = 0; a < lines.size();) {
        size_t b = a;
        while (b + 1 < lines.size() && nrul[b] == 0) ++b;
        std::vector<int> num(nc, 0);
        for (size_t li = a; li <= b; ++li) for (const auto& c : lc[li]) num[c.a] += numeric(c.text) || (c.text.size() < 40 && (std::isdigit(static_cast<unsigned char>(c.text[0])) || (c.text[0] == '$' && c.text.size() > 1)));  // also "12 months"
        bool rows = std::count_if(num.begin(), num.end(), [](int n) { return n >= 2; }) >= 2;
        if (!rows && b >= a + 2 && nc >= 4) {  // or lines of short entries that all fill the same columns
            size_t full = 0, cells = 0, ws = 0;
            for (size_t li = a; li <= b; ++li) {
                size_t in = 0;
                for (const auto& c : lc[li]) in += c.b - c.a + 1, ++cells, ws += static_cast<size_t>(word_count(c.text));
                full += in * 10 >= nc * 7;
            }
            rows = full * 10 >= (b - a + 1) * 9 && ws * 10 <= cells * 16;
        }
        if (rows) for (size_t li = a; li <= b; ++li) records[li] = true;
        a = b + 1;
    }
    std::vector<size_t> row_of(lines.size(), 0);
    size_t nr = 0;
    std::vector<bool> acc = filled(0);
    bool acc_num = false;
    auto cell_text = [&](size_t li, size_t c) -> std::string { for (const auto& k : lc[li]) if (k.a <= c && c <= k.b) return k.text; return ""; };
    auto any_num = [&](size_t li) { for (const auto& c : lc[li]) if (numeric(c.text)) return true; return false; };
    acc_num = any_num(0);
    size_t row_start = 0;
    for (size_t li = 1; li < lines.size(); ++li) {
        const auto f = filled(li);
        bool join = false;
        if (nrul[li - 1] == 0) {
            size_t nf = 0, na = 0;
            bool subset = true, overlap_num = false, disjoint = true;
            for (size_t c = 0; c < nc; ++c) {
                nf += f[c]; na += acc[c];
                if (f[c] && !acc[c]) subset = false;
                if (f[c] && acc[c]) disjoint = false;
                if (f[c] && acc[c] && numeric(cell_text(li, c))) overlap_num = true;
            }
            const std::string t0 = f[0] ? cell_text(li, 0) : "";
            // "Fibres | 1600 fibres" below "Spectrographs | R~5000": a label of its own beside a value of its own.
            if (!t0.empty() && (std::isupper(static_cast<unsigned char>(t0[0])) || t0[0] == '#') && acc[0])
                for (size_t c = 1; c < nc; ++c) {
                    const std::string x = f[c] && acc[c] ? cell_text(li, c) : "";
                    overlap_num = overlap_num || (x.size() < 40 && std::any_of(x.begin(), x.begin() + static_cast<long>(std::min<size_t>(3, x.size())), [](unsigned char q) { return std::isdigit(q); }));
                }
            const bool low0 = !t0.empty() && (std::islower(static_cast<unsigned char>(t0[0])) || t0[0] == '(' || t0[0] == '&');
            const bool tight = pitch[li - 1] <= 1.3f * pmin;
            // A label wrapped to two lines around its values: label / values / label.
            const bool around = li + 1 - row_start == 3 && nf == 1 && f[0] && !filled(li - 1)[0] && lines[li].cy() - lines[row_start].cy() <= 1.35f * h;
            const bool half = pitch[li - 1] <= (disjoint ? 0.92f : 0.78f) * h && (disjoint || around);  // vertically centred against a wrapped label
            const bool prev_label_only = na == 1 && acc[0];
            bool above_in = true, one_each = true;  // every heading so far has text below it
            for (size_t c = 0; c < nc; ++c) above_in = above_in && (!acc[c] || f[c]);
            for (size_t k = row_start; k <= li; ++k) for (const auto& c : lc[k]) one_each = one_each && c.a == c.b;
            if (li <= head_end && above_in && one_each && lines[li].cy() - lines[li - 1].cy() <= 1.3f * h) join = true;
            else if (ruled_rows && !records[li]) join = !(overlap_num && nf >= 2 && nf * 2 >= na && !low0) || half;
            else if (half) join = true;
            else if (tight && subset && !overlap_num && (!f[0] || low0) && nf < nc) join = true;
            else if (tight && prev_label_only && low0 && li - row_start == 1) join = true;
            else if (tight && lines[li].cy() < head_y && !any_num(li) && subset) join = true;
        }
        if (join) { for (size_t c = 0; c < nc; ++c) acc[c] = acc[c] || f[c]; }
        else { ++nr; acc = f; row_start = li; }
        row_of[li] = nr;
        acc_num = acc_num || any_num(li);
    }
    ++nr;
    if (nr < 2) return false;

    // --- rows that go on in the next one: a word broken at its hyphen, a list that ends in a comma, or units under headings
    for (size_t r = 0; r + 1 < nr; ++r) {
        std::vector<std::string> up(nc), lo(nc);
        float bottom = -1e9f, top = 1e9f;
        bool spans = false;
        size_t end = 0;
        for (size_t li = 0; li < lines.size(); ++li) {
            if (row_of[li] != r && row_of[li] != r + 1) continue;
            if (row_of[li] == r) bottom = std::max(bottom, lines[li].y1), end = li;
            else top = std::min(top, lines[li].y0);
            for (const auto& c : lc[li]) { spans = spans || c.a != c.b; append_text(row_of[li] == r ? up[c.a] : lo[c.a], c.text); }
        }
        if (spans || top - bottom > 0.6f * h) continue;
        bool ok = true, any = false, broken = false, list = false, units = true;
        for (size_t c = 0; c < nc; ++c) {
            ok = ok && !ruled_between(end, c);
            if (lo[c].empty()) continue;
            any = true;
            if (up[c].empty() || numeric(lo[c])) { ok = false; break; }
            const char e = up[c].back();
            const unsigned char f = static_cast<unsigned char>(lo[c][0]);
            broken = broken || (e == '-' && up[c].size() > 3 && std::islower(f));
            list = list || ((e == ',' || e == ';') && std::isalpha(f));
            units = units && f == '(' && lo[c].back() == ')' && lo[c].size() <= 12 && !numeric(up[c]) && std::none_of(lo[c].begin(), lo[c].end(), [](unsigned char x) { return std::isdigit(x); });
        }
        if (!ok || !any || !(broken || list || (units && r < 3))) continue;
        for (auto& x : row_of) if (x > r) --x;
        --nr;
        --r;  // the joined row may go on further (unsigned wrap-around is undone by the loop's ++r)
    }
    if (nr < 2) return false;

    // --- header rows
    std::vector<float> ry0(nr, 1e9f), ry1(nr, -1e9f);
    std::vector<size_t> last_line(nr, 0);
    for (size_t li = 0; li < lines.size(); ++li) {
        ry0[row_of[li]] = std::min(ry0[row_of[li]], lines[li].y0);
        ry1[row_of[li]] = std::max(ry1[row_of[li]], lines[li].y1);
        last_line[row_of[li]] = li;
    }
    size_t nh = 0;
    if (head_y > -1e8f) while (nh < nr && 0.5f * (ry0[nh] + ry1[nh]) < head_y) ++nh;
    auto row_numeric = [&](size_t r) { int n = 0, t = 0; for (size_t li = 0; li < lines.size(); ++li) if (row_of[li] == r) for (const auto& c : lc[li]) { ++t; n += numeric(c.text); } return t > 0 && n * 2 >= t; };
    if (nh == 0) { nh = 1; if (nr > 3 && lc[0].size() * 2 <= nc && !row_numeric(1) && lines[0].segs.size() >= 1) nh = 2; }
    if (nh >= nr) nh = nr - 1;

    // --- cells
    std::vector<std::vector<Cell>> g(nr, std::vector<Cell>(nc));
    for (size_t li = 0; li < lines.size(); ++li) {
        const size_t r = row_of[li];
        for (const auto& c : lc[li]) {
            size_t a = c.a, b = c.b;
            // Header text over a partial rule spans the columns under that rule.
            if (r + 1 < nr && r < std::max<size_t>(nh, 1) + 1) {
                const float cx = 0.5f * (c.x0 + c.x1);
                for (const auto& q : H) {
                    const float y = 0.5f * (q.y0 + q.y1);
                    size_t over = 0;  // several headings over one long rule keep their own columns
                    for (const auto& z : lc[li]) over += 0.5f * (z.x0 + z.x1) > q.x0 && 0.5f * (z.x0 + z.x1) < q.x1;
                    if (over != 1 || y < lines[li].cy() || y - lines[li].y1 > 0.9f * h || q.x1 - q.x0 > 0.92f * W || cx < q.x0 || cx > q.x1) continue;
                    size_t qa = nc, qb = 0;
                    for (size_t k = 0; k < nc; ++k) {
                        float cl = 1e9f, cr = -1e9f;  // text extent of the column
                        for (size_t m = 0; m < lines.size(); ++m) for (const auto& z : lc[m]) if (z.a == k && z.b == k && row_of[m] >= nh) { cl = std::min(cl, z.x0); cr = std::max(cr, z.x1); }
                        const float mid = cl < cr ? 0.5f * (cl + cr) : 0.5f * (col_x0(k) + col_x1(k));
                        if (mid > q.x0 - 1 && mid < q.x1 + 1) { qa = std::min(qa, k); qb = std::max(qb, k); }
                    }
                    if (qa < qb && qa <= a && qb >= b) { a = qa; b = qb; }
                }
            }
            Cell& cell = g[r][a];
            if (cell.covered) {  // part of a wider cell already placed
                size_t k = a;
                while (k > 0 && g[r][k].covered) --k;
                append_text(g[r][k].text, c.text);
                continue;
            }
            append_text(cell.text, c.text);
            if (b > a && cell.cs == 1) {
                bool free = true;
                for (size_t k = a + 1; k <= b; ++k) free = free && g[r][k].text.empty() && !g[r][k].covered;
                if (free) { cell.cs = static_cast<int>(b - a + 1); for (size_t k = a + 1; k <= b; ++k) g[r][k].covered = true; }
            }
        }
    }
    // Middle of the text that stands in one column of a row.
    auto text_mid = [&](size_t r, size_t c) {
        float a = 1e9f, b = -1e9f;
        for (size_t li = 0; li < lines.size(); ++li) if (row_of[li] == r) for (const auto& z : lc[li]) if (z.a == c) a = std::min(a, z.x0), b = std::max(b, z.x1);
        return 0.5f * (a + b);
    };
    // Missing vertical rules next to an empty neighbour: a cell merged across columns.
    if (lattice)
        for (size_t r = 0; r < nr; ++r) {
            // A heading beside others gets its columns below; a title alone in its row takes the whole row, unless it is centred on the values.
            size_t texts = 0, only = 0;
            for (size_t c = 0; c < nc; ++c) if (!g[r][c].text.empty()) ++texts, only = c;
            const bool title = texts == 1 && (only == 0 || std::abs(text_mid(r, only) - 0.5f * (X0 + X1)) <= std::abs(text_mid(r, only) - 0.5f * (cuts[0] + X1)));
            const bool heading = r < nh && !title;
            for (size_t c = 0; c < nc; ++c) {
                if (g[r][c].covered) continue;
                const float y = 0.5f * (ry0[r] + ry1[r]);
                size_t e = c + static_cast<size_t>(g[r][c].cs);
                while (e < nc && !g[r][e].covered) {
                    bool line = false, ever = false;
                    for (const auto& v : V) if (std::abs(0.5f * (v.x0 + v.x1) - cuts[e - 1]) < 3.f) { ever = true; line = line || (v.y0 < y + 1 && v.y1 > y - 1); }
                    if (!ever || line || (!g[r][c].text.empty() && !g[r][e].text.empty())) break;
                    if (heading && g[r][c].text.empty() && g[r][e].text.empty()) break;  // room for a centred heading
                    // A number in its own column stays there, next to a value that is missing.
                    if (const size_t t = g[r][c].text.empty() ? e : c; !g[r][t].text.empty() && (heading || (r >= nh && numeric(g[r][t].text) && g[r][t].cs == 1))) {
                        const float m = text_mid(r, t);
                        if (std::abs(m - 0.5f * (col_x0(t) + col_x1(t + static_cast<size_t>(g[r][t].cs) - 1))) < std::abs(m - 0.5f * (col_x0(c) + col_x1(std::max(e, t + static_cast<size_t>(g[r][t].cs) - 1))))) break;
                    }
                    if (g[r][c].text.empty()) std::swap(g[r][c].text, g[r][e].text);
                    g[r][e].covered = true;
                    ++g[r][c].cs;
                    ++e;
                }
            }
        }
    // Centred group headings without a rule below: grow over empty neighbours while that improves centring.
    auto no_rule = [&](size_t r, size_t cut) {  // no vertical rule through the row at this cut
        const float y = 0.5f * (ry0[r] + ry1[r]);
        return std::none_of(V.begin(), V.end(), [&](const TRule& v) { return std::abs(0.5f * (v.x0 + v.x1) - cuts[cut]) < 3.f && v.y0 < y + 1 && v.y1 > y - 1; });
    };
    {
        for (size_t r = 0; r + 1 < nr && r + 1 < nh + 1 && r < nh; ++r) {
            if (nh < 2 || r + 1 >= nh) break;
            for (size_t c = 1; c < nc; ++c) {
                if (g[r][c].text.empty() || g[r][c].covered) continue;
                const size_t ce = c + static_cast<size_t>(g[r][c].cs) - 1;  // last column it covers already
                float sx0 = 1e9f, sx1 = -1e9f;
                for (size_t li = 0; li < lines.size(); ++li) if (row_of[li] == r) for (const auto& z : lc[li]) if (z.a == c) { sx0 = std::min(sx0, z.x0); sx1 = std::max(sx1, z.x1); }
                const float mid = 0.5f * (sx0 + sx1);
                const float own = std::abs(0.5f * (col_x0(c) + col_x1(ce)) - mid), cw = (col_x1(ce) - col_x0(c)) / static_cast<float>(ce - c + 1);
                size_t others = 0;  // headings in this row besides the one of the labels
                for (size_t k = 1; k < nc; ++k) others += k != c && !g[r][k].text.empty();
                // Every range of free columns around it, as far as it is centred on the heading.
                std::vector<std::tuple<float, size_t, size_t>> range;
                for (size_t a = c + 1; a-- > 1;) {
                    if (a < c && (!g[r][a].text.empty() || g[r][a].covered || (lattice && !no_rule(r, a)))) break;
                    for (size_t b = ce; b < nc; ++b) {
                        if (b > ce && (!g[r][b].text.empty() || g[r][b].covered || (lattice && !no_rule(r, b - 1)))) break;
                        range.push_back({std::abs(0.5f * (col_x0(a) + col_x1(b)) - mid), a, b});
                    }
                }
                size_t ba = c, bb = ce;
                float best = own;
                for (const auto& [d, x, y] : range) best = std::min(best, d);
                if (best < own - 0.12f * cw || (others == 0 && g[r][0].text != g[r][c].text))
                    for (const auto& [d, x, y] : range) if (d <= best + 0.1f * cw && y - x > bb - ba) ba = x, bb = y;
                if (ba == c && bb == ce) continue;
                std::string t = g[r][c].text;
                g[r][c].text.clear();
                g[r][ba].text = t;
                g[r][ba].cs = static_cast<int>(bb - ba + 1);
                for (size_t k = ba + 1; k <= bb; ++k) g[r][k].covered = true;
            }
        }
    }
    // The heading of the label column runs on beside the other heading rows.
    if (nh >= 2 && nh < nr && !g[nh - 1][0].text.empty() && !g[nh - 1][0].covered && g[nh - 1][0].cs == 1) {
        size_t top = nh - 1;
        while (top > 0 && !g[top - 1][0].text.empty() && !g[top - 1][0].covered && g[top - 1][0].cs == 1 && !ruled_between(last_line[top - 1], 0)) --top;
        if (top + 1 < nh) {
            for (size_t r = top + 1; r < nh; ++r) append_text(g[top][0].text, g[r][0].text), g[r][0].text.clear(), g[r][0].covered = true;
            g[top][0].rs = static_cast<int>(nh - top);
        }
    }
    // Vertical merges: ruled tables where a column has no rule at a row boundary that other columns do have.
    if (lattice)
        for (size_t c = 0; c < nc; ++c)
            for (size_t r = 0; r + 1 < nr; ++r) {
                Cell& o = g[r][c];
                if (o.covered || o.cs > 1) continue;
                size_t e = r;
                auto open_below = [&](size_t q) { return q + 1 < nr && !g[q + 1][c].covered && g[q + 1][c].cs == 1 && nrul[last_line[q]] > 0 && !ruled_between(last_line[q], c); };
                // A label column without its own rules: three or more rows that all carry text are separate rows.
                size_t end = r, own = !o.text.empty();
                while (open_below(end)) own += !g[++end][c].text.empty();
                if (own >= 3 && own * 10 >= (end - r + 1) * 6) { r = end; continue; }
                // One number at the upper or lower end of three or more rows: the other rows have no value (triangles).
                if (own == 1 && end >= r + 2 && r >= nh && (numeric(o.text) || numeric(g[end][c].text))) { r = end; continue; }
                while (open_below(e)) {
                    append_text(o.text, g[e + 1][c].text);
                    g[e + 1][c].text.clear();
                    g[e + 1][c].covered = true;
                    ++o.rs;
                    ++e;
                }
                r = e;
            }

    // Labels in the first column that are centred on a group of rows; groups are set apart by extra space or rules.
    if (nr >= nh + 4) {
        std::vector<float> dist;
        for (size_t r = nh; r + 1 < nr; ++r) dist.push_back(0.5f * (ry0[r + 1] + ry1[r + 1]) - 0.5f * (ry0[r] + ry1[r]));
        std::vector<float> sd = dist;
        std::sort(sd.begin(), sd.end());
        const float typ = sd[sd.size() / 3];
        std::vector<std::pair<size_t, size_t>> groups;  // [first, last]
        size_t a = nh, labels = 0, inner = 0;
        for (size_t r = nh; r < nr; ++r) {
            labels += !g[r][0].text.empty();
            if (r + 1 == nr || dist[r - nh] > 1.22f * typ || ruled_between(last_line[r], 0)) { groups.push_back({a, r}); a = r + 1; }
        }
        bool ok = groups.size() >= 2 && labels * 10 < (nr - nh) * 6;
        for (const auto& [x, y] : groups) {
            size_t n = 0, at = x;
            for (size_t r = x; r <= y; ++r) {
                if (g[r][0].covered || g[r][0].cs > 1) ok = false;
                if (!g[r][0].text.empty()) { ++n; at = r; }
                ok = ok && (nc < 2 || !g[r][1].text.empty() || g[r][1].covered);
            }
            ok = ok && n == 1;
            inner += at != x;
        }
        if (ok && inner > 0)
            for (const auto& [x, y] : groups) {
                std::string t;
                for (size_t r = x; r <= y; ++r) if (!g[r][0].text.empty()) std::swap(t, g[r][0].text);
                g[x][0].text = t;
                g[x][0].rs = static_cast<int>(y - x + 1);
                for (size_t r = x + 1; r <= y; ++r) g[r][0].covered = true;
            }
    }

    // Names of single columns below a heading that spans several of them are headings too.
    if (nh + 1 < nr) {
        size_t names = 0, nums = 0, below = 0;
        bool spans = false;
        for (size_t c = 0; c < nc; ++c) {
            spans = spans || (g[nh - 1][c].cs > 1 && static_cast<size_t>(g[nh - 1][c].cs) < nc && !g[nh - 1][c].text.empty());
            names += !g[nh][c].text.empty() && g[nh][c].cs == 1, nums += numeric(g[nh][c].text), below += numeric(g[nh + 1][c].text);
        }
        if (spans && names >= 2 && nums == 0 && below >= 2) ++nh;
    }

    size_t full = 0, multi = 0;
    for (size_t r = 0; r < nr; ++r) {
        size_t k = 0;
        for (size_t c = 0; c < nc; ++c) k += !g[r][c].text.empty() || (c == 0 && g[r][c].covered);
        full += k;
        multi += k >= 2;
    }
    // One label per group of rows: every row fills the last column, and the labels fill the first.
    size_t last = 0;
    for (size_t r = 0; r < nr; ++r) last += !g[r][nc - 1].text.empty();
    const bool grouped = nc == 2 && multi >= 3 && last * 10 >= nr * 8;
    const bool blank_form = lattice && nc >= 4 && multi >= 3;  // a grid with a label in every row and few entries
    if ((multi < 2 && !(wrapped && nc >= 3 && multi == 1)) || (multi * 10 < nr * 4 && !grouped && !blank_form) || (!lattice && full * 10 < nr * nc * 3)) return false;

    // Rows set apart by rules across the whole width are cells even when they hold sentences.
    size_t across = 0;
    for (float y = -1e9f; const auto& q : H)
        if (q.y0 > y + 0.8f * h && q.y0 > Y0 + 0.5f * h && q.y1 < Y1 - 0.5f * h && q.x1 - q.x0 > 0.85f * (X1 - X0)) { ++across; y = q.y0; }
    if (!lattice && !(across >= 3 && multi == nr && nr <= across + 2)) {
        // Columns of running text line up as well; real cells are short or numeric.
        std::vector<std::vector<std::string>> lt(lines.size(), std::vector<std::string>(nc));
        for (size_t li = 0; li < lines.size(); ++li) for (const auto& c : lc[li]) append_text(lt[li][c.a], c.text);
        if (prose_like(lt)) return false;
    }

    const auto wide_rules = std::count_if(H.begin(), H.end(), [&](const TRule& r) { return r.x1 - r.x0 > 0.6f * W; });
    out = BuiltTable{X0, Y0, X1, Y1, cuts, wide_rules >= 3, {}, {}};
    for (size_t li = 0; li < lines.size(); ++li) if (li == 0 || row_of[li] != row_of[li - 1]) out.row_y.push_back(lines[li].cy());
    out.block.role = "table";
    for (size_t r = 0; r < nr; ++r) {
        std::vector<std::string> plain(nc);
        std::vector<TableCell> cells;
        for (size_t c = 0; c < nc; ++c) {
            if (g[r][c].covered) continue;
            plain[c] = g[r][c].text;
            cells.push_back({g[r][c].text, g[r][c].rs, g[r][c].cs, r < nh});
        }
        out.block.table_rows.push_back(std::move(plain));
        out.block.table_cells.push_back(std::move(cells));
    }
    for (const auto& l : lines) {
        DocLine d;
        d.role = "table"; d.x0 = l.segs.front().x0; d.x1 = l.segs.back().x1; d.y0 = l.y0; d.y1 = l.y1; d.lang = "en"; d.confidence = 1.f;
        for (int w : l.w) append_text(d.text, words[w].text);
        out.block.lines.push_back(std::move(d));
    }
    return true;
}

// Number of rules that run through the whole table from side to side, and from top to bottom.
std::pair<int, int> drawn_through(const BuiltTable& t, const std::vector<TRule>& rules, std::vector<float>* columns = nullptr) {
    // Rules as wide as the table, and columns ruled from top to bottom, are drawn for tables on purpose.
    // They are often drawn cell by cell, so pieces at one position count together.
    auto count = [&](bool hor) {
        std::vector<std::pair<float, std::pair<float, float>>> seg;  // position, extent
        const float lo = hor ? t.x0 : t.y0, hi = hor ? t.x1 : t.y1, a0 = (hor ? t.y0 : t.x0) - 6, a1 = (hor ? t.y1 : t.x1) + 6;
        for (const auto& q : rules) {
            if (horizontal(q) != hor) continue;
            const float at = hor ? 0.5f * (q.y0 + q.y1) : 0.5f * (q.x0 + q.x1), u = hor ? q.x0 : q.y0, v = hor ? q.x1 : q.y1;
            if (at < a0 || at > a1 || v < lo || u > hi || v - u > 1.15f * (hi - lo) + 8) continue;
            seg.push_back({at, {std::max(u, lo), std::min(v, hi)}});
        }
        std::sort(seg.begin(), seg.end());
        int n = 0;
        for (size_t i = 0; i < seg.size();) {
            size_t j = i;
            std::vector<std::pair<float, float>> e;
            while (j < seg.size() && seg[j].first - seg[i].first < 3.f) e.push_back(seg[j++].second);
            std::sort(e.begin(), e.end());
            float cover = 0, end = lo;
            for (const auto& [u, v] : e) { cover += std::max(0.f, v - std::max(u, end)); end = std::max(end, v); }
            n += cover > 0.88f * (hi - lo);
            if (cover > 0.88f * (hi - lo) && !hor && columns) columns->push_back(seg[i].first);
            i = j;
        }
        return n;
    };
    return {count(true), count(false)};
}

// Three inner columns ruled from the top to the bottom, or a closed frame with ruled columns: a grid, whatever its cells hold.
bool ruled_grid(const BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules) {
    std::vector<float> x;
    const auto [h, v] = drawn_through(t, rules, &x);
    if (v < 4 && !(v >= 3 && h >= 2)) return false;
    // Frames side by side, such as slides on a handout, have an empty strip between them.
    for (size_t k = 1; k < x.size(); ++k)
        if (std::none_of(words.begin(), words.end(), [&](const TWord& w) { const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1); return cx > x[k - 1] && cx < x[k] && cy > t.y0 && cy < t.y1; })) return false;
    return true;
}

// Evidence for and against a table. Cards, menus and diagrams on designed pages also line up in rows and columns, but
// mix font sizes, continue sentences from one row to the next, and leave most of the grid empty.
// Headings of several lines ("Number of Board / members"): the lines above the first row that a region missed.
void take_in_headings(std::vector<BuiltTable>& tables, const std::vector<TWord>& words) {
    for (auto& t : tables) {
        const size_t nc = t.cuts.size() + 1;
        if (t.block.table_cells.empty() || t.block.table_cells[0].size() != nc || nc < 3 || t.block.lines.empty()) continue;
        auto& head = t.block.table_cells[0];
        size_t named = 0, nums = 0;
        bool plain = true;
        for (size_t c = 0; c < nc; ++c) {
            plain = plain && head[c].colspan == 1;
            named += c > 0 && !head[c].text.empty();
            nums += c > 0 && numeric(head[c].text);
        }
        if (!plain || named < 2 || nums * 2 > named) continue;
        float top = t.block.lines[0].y0, low = t.block.lines[0].y1;
        for (int step = 0; step < 4; ++step) {
            const float h = low - top;
            std::vector<int> ids;
            bool beside = false;  // text that goes on outside of the table
            for (size_t k = 0; k < words.size(); ++k) {
                const auto& w = words[k];
                const float cy = 0.5f * (w.y0 + w.y1);
                if (cy >= top || cy < top - 0.75f * h || w.y1 - w.y0 > 1.25f * h) continue;
                if (w.x0 > t.x0 - 0.5f * h && w.x1 < t.x1 + 1.5f * h) ids.push_back(static_cast<int>(k));
                else beside = beside || (w.x1 > t.x0 - 1.5f * h && w.x0 < t.x1 + 1.5f * h);
            }
            if (ids.empty() || beside) break;
            const auto up = text_lines(words, ids, h);
            const Line& l = up.back();
            std::vector<std::string> add(nc);
            size_t over = 0;
            bool ok = true;
            for (const auto& s : l.segs) {
                size_t c = nc, wn = 0;
                for (int w : s.w) {
                    const auto& q = words[static_cast<size_t>(w)];
                    const size_t k = static_cast<size_t>(std::upper_bound(t.cuts.begin(), t.cuts.end(), 0.5f * (q.x0 + q.x1)) - t.cuts.begin());
                    if (c != k && !add[k].empty()) ok = false;
                    if (c != k) over += k > 0;
                    c = k;
                    append_text(add[k], q.text);
                    ++wn;
                }
                // A phrase over a border between columns is a group heading or a title.
                const size_t a = static_cast<size_t>(std::upper_bound(t.cuts.begin(), t.cuts.end(), s.x0 + 0.3f * h) - t.cuts.begin()), b = static_cast<size_t>(std::upper_bound(t.cuts.begin(), t.cuts.end(), s.x1 - 0.3f * h) - t.cuts.begin());
                ok = ok && a == b && wn <= 5;
            }
            for (size_t c = 0; c < nc; ++c) ok = ok && (add[c].empty() || (!numeric(add[c]) && !head[c].text.empty()));
            // In a table of three columns one heading of two lines is enough, if the lines stand close together.
            if (!ok || (over < 2 && !(over == 1 && nc == 3 && top - l.y1 < 0.3f * h)) || over * 3 < named) break;
            for (size_t c = 0; c < nc; ++c) {
                if (add[c].empty()) continue;
                append_text(add[c], head[c].text);
                head[c].text = add[c];
                if (c < t.block.table_rows[0].size()) t.block.table_rows[0][c] = add[c];
            }
            DocLine d;
            d.role = "table"; d.x0 = l.segs.front().x0; d.x1 = l.segs.back().x1; d.y0 = l.y0; d.y1 = l.y1; d.lang = "en"; d.confidence = 1.f;
            for (int w : l.w) append_text(d.text, words[static_cast<size_t>(w)].text);
            t.block.lines.insert(t.block.lines.begin(), std::move(d));
            t.y0 = std::min(t.y0, l.y0 - 0.5f);
            top = l.y0, low = l.y1;
        }
    }
}

int table_evidence(const BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules, bool ruled) {
    std::vector<float> hs;
    for (const auto& w : words) {
        const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
        if (cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) hs.push_back(w.y1 - w.y0);
    }
    const float m = median(hs, 10.f);
    const auto odd = std::count_if(hs.begin(), hs.end(), [&](float h) { return h > 1.25f * m || h < 0.8f * m; });
    const auto& R = t.block.table_rows;
    size_t cols = 0, cells = 0, full = 0, wordsn = 0, nums = 0, dense = 0, pairs = 0, runs_on = 0, lines = 0, lists = 0;
    for (const auto& r : R) cols = std::max(cols, r.size());
    for (size_t r = 0; r < R.size(); ++r) {
        size_t n = 0;
        for (size_t c = 0; c < R[r].size(); ++c) {
            const std::string& x = R[r][c];
            ++cells;
            if (x.empty()) continue;
            ++n;
            const int k = word_count(x);
            size_t marks = 0;  // items of a list in the cell
            for (const char* b : {"\xE2\x80\xA2", "\xE2\x96\xAA", "\xE2\x97\x8F", "+ ", "\xE2\x80\x93 "})
                for (size_t at = x.find(b); at != std::string::npos; at = x.find(b, at + 1)) marks += at == 0 || x[at - 1] == ' ';
            // A mark in a column of its own, with words beside it. A dash beside a number is an empty value.
            if (x.size() <= 3 && !std::isalnum(static_cast<unsigned char>(x[0])) && c + 1 < R[r].size() && R[r][c + 1].size() > 3 && std::isalpha(static_cast<unsigned char>(R[r][c + 1][0]))) marks += 1;
            lists += marks >= 1;
            wordsn += static_cast<size_t>(k);
            nums += k <= 3 && std::any_of(x.begin(), x.end(), [](unsigned char ch) { return std::isdigit(ch); });
            if (r && c < R[r - 1].size() && !R[r - 1][c].empty()) {
                ++pairs;
                runs_on += std::islower(static_cast<unsigned char>(x[0])) && !std::strchr(".:;!?", R[r - 1][c].back());
            }
        }
        full += n;
        dense += static_cast<float>(n) >= std::max(2.f, 0.6f * static_cast<float>(cols));
    }
    if (!full) return -9;
    for (const auto& q : rules) lines += horizontal(q) && q.x0 < t.x1 && q.x1 > t.x0 && q.y0 < t.y1 + 2 && q.y1 > t.y0 - 2;
    const float fill = static_cast<float>(full) / static_cast<float>(cells), rows = static_cast<float>(dense) / static_cast<float>(R.size());
    const float num = static_cast<float>(nums) / static_cast<float>(full), per = static_cast<float>(wordsn) / static_cast<float>(full);
    const bool mixed = static_cast<float>(odd) > 0.10f * static_cast<float>(hs.size()), text = pairs && runs_on * 4 >= pairs;
    const int bulleted = lists >= 5 && lists * 3 >= full ? 2 : 0;
    const auto [full_h, full_v] = drawn_through(t, rules);
    const int drawn = std::max((full_h >= 3) + (full_h >= 3 && full_v >= 3), ruled_grid(t, words, rules) ? 2 : 0);
    if (ruled) {
        const int sum = drawn + 1 + (num >= 0.3f) + (rows >= 0.75f) + (fill >= 0.75f) - text - mixed - (fill < 0.5f) - (rows < 0.35f) - (per > 4.5f) - bulleted;
        return full_v >= 4 && ruled_grid(t, words, rules) ? std::max(sum, 1) : sum;  // nobody rules three columns from top to bottom around anything else
    }
    // The same entry again and again in one column ("The Nasdaq Stock Market LLC"): prose does not do that.
    size_t again = 0;
    if (cols >= 3)
        for (size_t c = 1; c < cols; ++c)
            for (size_t r = 1, n = 1; r < R.size(); ++r) {
                n = c < R[r].size() && c < R[r - 1].size() && !R[r][c].empty() && R[r][c] == R[r - 1][c] ? n + 1 : 1;
                again = std::max(again, n);
            }
    return (again >= 4) + (lines >= 3) + (num >= 0.25f) + (num >= 0.45f) + (fill >= 0.9f && rows >= 0.9f) - text - mixed - (per > 3.5f) - (fill < 0.6f) - bulleted;
}

// Section headings above a table ("A. Historical Experience") and notes below it ("* Includes ...") are no rows of it.
void trim_outer_rows(BuiltTable& t) {
    auto& R = t.block.table_rows;
    auto& C = t.block.table_cells;
    auto& L = t.block.lines;
    auto only = [](const std::vector<std::string>& r) -> const std::string* {
        const std::string* one = nullptr;
        for (const auto& c : r) if (!c.empty()) { if (one) return nullptr; one = &c; }
        return one;
    };
    auto section = [](const std::string& x) {  // "A. Words", "II. Words"
        const size_t p = x.find(". ");
        return p != std::string::npos && p >= 1 && p <= 3 && std::all_of(x.begin(), x.begin() + static_cast<long>(p), [](unsigned char c) { return std::isupper(c); }) && word_count(x) >= 2 && word_count(x) <= 9 && !std::any_of(x.begin(), x.end(), [](unsigned char c) { return std::isdigit(c); });
    };
    auto plain = [&](size_t r) { return r < C.size() && std::all_of(C[r].begin(), C[r].end(), [](const TableCell& c) { return c.rowspan == 1; }); };
    while (R.size() > 3 && L.size() > 3 && plain(0)) {
        const auto* x = only(R.front());
        if (!x || !section(*x) || L.front().text != *x) break;
        R.erase(R.begin()), C.erase(C.begin()), L.erase(L.begin());
        t.y0 = std::max(t.y0, L.front().y0 - 1);
    }
    while (R.size() > 3 && L.size() > 3 && plain(R.size() - 1)) {
        const auto* x = only(R.back());
        if (!x || !(section(*x) || (x->size() > 8 && (*x)[0] == '*' && std::isalpha(static_cast<unsigned char>((*x)[(*x)[1] == ' ' ? 2 : 1])))) || L.back().text != *x) break;
        R.pop_back(), C.pop_back(), L.pop_back();
        t.y1 = std::min(t.y1, L.back().y1 + 1);
    }
}

std::vector<BuiltTable> build_aligned_tables(const std::vector<TWord>& words, const std::vector<TRule>& rules, float page_w, const std::vector<BuiltTable>& taken) {
    std::vector<BuiltTable> out;
    std::vector<int> free;
    std::vector<float> hs;
    for (size_t i = 0; i < words.size(); ++i) {
        const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
        bool in = false;
        for (const auto& t : taken) in = in || (cx > t.x0 - 2 && cx < t.x1 + 2 && cy > t.y0 - 2 && cy < t.y1 + 2);
        if (in) continue;
        free.push_back(static_cast<int>(i));
        hs.push_back(words[i].y1 - words[i].y0);
    }
    if (free.size() < 12) return out;
    const float h = std::max(3.f, median(hs, 10.f));

    // Prose columns: a gutter with long text runs on both sides on many lines. Tables are then searched per column.
    std::vector<std::vector<int>> parts;
    {
        const auto lines = text_lines(words, free, h);
        std::vector<int> cover(static_cast<size_t>(page_w) + 2, 0);
        int runs = 0;
        for (const auto& l : lines)
            for (const auto& s : l.segs) {
                if (s.w.size() < 4) continue;
                ++runs;
                for (int x = std::max(0, static_cast<int>(s.x0)); x <= std::min(static_cast<int>(page_w), static_cast<int>(s.x1)); ++x) ++cover[static_cast<size_t>(x)];
            }
        std::vector<float> gut;
        for (int x = static_cast<int>(0.2f * page_w); x < static_cast<int>(0.8f * page_w);) {
            if (cover[static_cast<size_t>(x)] * 12 > runs) { ++x; continue; }
            const int s = x;
            while (x < static_cast<int>(0.8f * page_w) && cover[static_cast<size_t>(x)] * 12 <= runs) ++x;
            int l = 0, r = 0;
            for (const auto& ln : lines) for (const auto& g : ln.segs) if (g.w.size() >= 4) { l += g.x1 < static_cast<float>(x) && g.x1 > static_cast<float>(s) - 0.35f * page_w; r += g.x0 > static_cast<float>(s) && g.x0 < static_cast<float>(x) + 0.35f * page_w; }
            if (l >= 10 && r >= 10) gut.push_back(0.5f * static_cast<float>(s + x));
        }
        parts.assign(gut.size() + 1, {});
        for (int i : free) parts[static_cast<size_t>(std::upper_bound(gut.begin(), gut.end(), 0.5f * (words[static_cast<size_t>(i)].x0 + words[static_cast<size_t>(i)].x1)) - gut.begin())].push_back(i);
    }
    for (const auto& ids : parts) {
        if (ids.size() < 8) continue;
        auto lines = text_lines(words, ids, h);
        auto cells = [&](const Line& l) { return wide_cells(l, h); };
        // Lines that cannot be a table row: a caption, or a sentence that runs across the columns of the row before it.
        auto stops = [&](const Line& l, const Line* row) {
            const std::string& w0 = words[static_cast<size_t>(l.w[0])].text;
            if (l.w.size() >= 3 && cells(l) == 1 && (w0 == "Table" || w0 == "TABLE" || w0 == "Figure" || w0 == "Fig.") &&
                std::isdigit(static_cast<unsigned char>(words[static_cast<size_t>(l.w[1])].text[0]))) return true;
            return row && cells(l) == 1 && l.w.size() >= 6 && row->segs.size() >= 2 && l.segs.front().x0 < row->segs.front().x1 && l.segs.back().x1 > row->segs[1].x0 + h;
        };
        for (size_t i = 0; i < lines.size();) {
            if (cells(lines[i]) < 2) { ++i; continue; }
            size_t e = i, single = 0;
            auto numbers = [&](const Line& l) { return std::count_if(l.segs.begin(), l.segs.end(), [&](const Seg& s) { return numeric(words[static_cast<size_t>(s.w.back())].text); }); };
            auto whole = [&](const Line& l) { std::string t; for (int w : l.w) append_text(t, words[static_cast<size_t>(w)].text); return t; };
            std::vector<float> pitch;
            size_t valued = 0;  // rows with numbers so far
            for (size_t j = i + 1; j < lines.size(); ++j) {
                // Column headings after a wide space begin the next table: the same ones again, or ones that leave the label column empty.
                const float step = lines[j].cy() - lines[j - 1].cy();
                valued += numbers(lines[j - 1]) >= 1;
                if (valued >= 3 && step > 1.6f * median(pitch, h) && numbers(lines[j - 1]) >= 1 && lines[j].segs.size() >= 2 && numbers(lines[j]) == 0 &&
                    (lines[j].segs.front().x0 > lines[j - 1].segs.front().x0 + 3 * h || whole(lines[j]) == whole(lines[i]) || whole(lines[j]) == whole(lines[i + 1]))) break;
                pitch.push_back(step);
                if (lines[j].y0 - lines[j - 1].y1 > 2.2f * h || stops(lines[j], &lines[e])) break;
                if (cells(lines[j]) >= 2) { e = j; single = 0; }
                else if (++single > 2) break;
            }
            const size_t s = i;
            i = e + 1;
            size_t multi = 0, segs = 0, wordsn = 0, nums = 0, three = 0, wide = 0;
            float x0 = 1e9f, x1 = -1e9f;
            for (size_t j = s; j <= e; ++j) {
                multi += cells(lines[j]) >= 2;
                three += cells(lines[j]) >= 3;
                wide += cells(lines[j]);
                for (const auto& g : lines[j].segs) {
                    ++segs;
                    std::string t;
                    for (int w : g.w) append_text(t, words[static_cast<size_t>(w)].text);
                    wordsn += static_cast<size_t>(word_count(t));
                    nums += numeric(t);
                    x0 = std::min(x0, g.x0); x1 = std::max(x1, g.x1);
                }
            }
            if (multi < 3 || multi * 2 < e - s + 1) continue;
            // Short cells, or mostly numbers; leader-dot lists and prose do not qualify.
            const bool shortc = wordsn * 10 <= wide * 42, numy = nums * 10 >= segs * 3;
            if (!shortc && !numy) continue;
            if (three * 2 < multi && !numy && multi < 4) continue;
            size_t eqs = 0;  // a stack of equations is not a table
            for (size_t j = s; j <= e; ++j) for (int w : lines[j].w) if (words[static_cast<size_t>(w)].text.find('=') != std::string::npos) { ++eqs; break; }
            if (eqs * 4 >= e - s + 1) continue;
            BuiltTable t;
            if (build_table_region(words, rules, x0 - 1, lines[s].y0 - 0.5f, x1 + 1, lines[e].y1 + 0.5f, t)) out.push_back(std::move(t));
        }
    }
    std::erase_if(out, [&](const BuiltTable& t) { return table_evidence(t, words, rules, false) < 1; });
    take_in_headings(out, words);
    for (auto& t : out) trim_outer_rows(t);
    return out;
}

std::vector<BuiltTable> build_ruled_tables(const std::vector<TWord>& words, const std::vector<TRule>& rules, float page_w, float page_h) {
    std::vector<BuiltTable> out;
    std::vector<float> hs;
    for (const auto& w : words) hs.push_back(w.y1 - w.y0);
    const float h = std::max(3.f, median(hs, 10.f));
    auto H = merge_rules(rules, true), V = merge_rules(rules, false);
    std::erase_if(H, [&](const TRule& r) { return r.x1 - r.x0 < 1.5f * h; });
    std::erase_if(V, [&](const TRule& r) { return r.y1 - r.y0 < 0.8f * h; });
    if (H.size() < 2 || H.size() + V.size() > 3000) return out;
    auto taken = [&](float x, float y) { for (const auto& t : out) if (x > t.x0 - 2 && x < t.x1 + 2 && y > t.y0 - 2 && y < t.y1 + 2) return true; return false; };

    // A. Grids: connected horizontal and vertical rules.
    const size_t nH = H.size(), n = nH + V.size();
    std::vector<size_t> p(n);
    std::iota(p.begin(), p.end(), 0);
    std::function<size_t(size_t)> find = [&](size_t a) { while (p[a] != a) a = p[a] = p[p[a]]; return a; };
    for (size_t i = 0; i < nH; ++i)
        for (size_t j = 0; j < V.size(); ++j) {
            const float y = 0.5f * (H[i].y0 + H[i].y1), x = 0.5f * (V[j].x0 + V[j].x1);
            if (x > H[i].x0 - 3 && x < H[i].x1 + 3 && y > V[j].y0 - 3 && y < V[j].y1 + 3) p[find(i)] = find(nH + j);
        }
    std::vector<std::vector<size_t>> comp(n);
    for (size_t i = 0; i < n; ++i) comp[find(i)].push_back(i);
    std::sort(comp.begin(), comp.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    for (const auto& c : comp) {
        size_t nh = 0, nv = 0;
        float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
        for (size_t i : c) {
            const TRule& r = i < nH ? H[i] : V[i - nH];
            (i < nH ? nh : nv)++;
            x0 = std::min(x0, r.x0); y0 = std::min(y0, r.y0); x1 = std::max(x1, r.x1); y1 = std::max(y1, r.y1);
        }
        if (nh < 2 || nv < 1 || (nv == 2 && nh == 2 && (x1 - x0) * (y1 - y0) > 0.5f * page_w * page_h)) continue;
        if (taken(0.5f * (x0 + x1), 0.5f * (y0 + y1))) continue;
        BuiltTable t;
        if (build_table_region(words, rules, x0, y0, x1, y1, t)) { out.push_back(std::move(t)); continue; }
        // A box with a single row: its headings may stand above it.
        if (nv < 3 || y1 - y0 > 6 * h) continue;
        std::vector<int> ids;
        for (size_t i = 0; i < words.size(); ++i)
            if (words[i].x0 > x0 - 2 && words[i].x1 < x1 + 2 && words[i].y1 > y0 - 2.2f * h && words[i].y1 < y0 + 1) ids.push_back(static_cast<int>(i));
        const auto above = text_lines(words, ids, h);
        if (above.size() == 1 && above[0].segs.size() + 1 >= nv && above[0].segs.size() >= 2 && build_table_region(words, rules, x0, above[0].y0 - 1, x1, y1, t)) out.push_back(std::move(t));
    }

    // B. Booktabs: stacks of horizontal rules with the same extent and tabular text between them.
    std::vector<TRule> L;
    for (const auto& r : H) if (r.x1 - r.x0 > 8 * h && !taken(0.5f * (r.x0 + r.x1), r.y0)) L.push_back(r);
    std::sort(L.begin(), L.end(), [](const TRule& a, const TRule& b) { return a.y0 < b.y0; });
    std::vector<bool> used(L.size(), false);
    auto tabular = [&](const TRule& a, const TRule& b) {
        std::vector<int> ids;
        for (size_t i = 0; i < words.size(); ++i) {
            const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
            if (cx > a.x0 - 2 && cx < a.x1 + 2 && cy > a.y1 && cy < b.y0) ids.push_back(static_cast<int>(i));
        }
        if (ids.empty()) return b.y0 - a.y1 < 1.2f * h;
        auto lines = text_lines(words, ids, h);
        size_t multi = 0, segs = 0, wn = 0;
        for (const auto& l : lines) {
            segs += l.segs.size(); wn += l.w.size();
            bool m = false;
            for (size_t k = 1; k < l.segs.size(); ++k) m = m || l.segs[k].x0 - l.segs[k - 1].x1 > 0.7f * h;
            multi += m;
        }
        if (running_text(lines, h)) return false;
        if (lines.size() >= 3) {
            // Columns whose entries sit on different lines (a label centred on its group) still leave an empty gutter.
            std::vector<std::pair<float, float>> col;
            for (const auto& l : lines) for (const auto& g : l.segs) col.push_back({g.x0, g.x1});
            std::sort(col.begin(), col.end());
            float right = col[0].second;
            for (size_t k = 1; k < col.size(); ++k) {
                if (col[k].first - right > 1.0f * h && k >= 2 && col.size() - k >= 3) return true;
                right = std::max(right, col[k].second);
            }
        }
        return lines.size() <= 1 || multi * 2 >= lines.size() || (lines.size() <= 3 && multi >= 1) || (multi >= 2 && wn <= segs * 5);
    };
    for (size_t i = 0; i < L.size(); ++i) {
        if (used[i]) continue;
        std::vector<size_t> chain = {i};
        for (size_t j = i + 1; j < L.size(); ++j) {
            if (used[j] || std::abs(L[j].x0 - L[i].x0) > 1.2f * h || std::abs(L[j].x1 - L[i].x1) > 1.2f * h) continue;
            if (!tabular(L[chain.back()], L[j])) break;
            chain.push_back(j);
        }
        // A caption between the first two rules is not part of the table.
        while (chain.size() > 2) {
            const TRule &a = L[chain[0]], &b = L[chain[1]];
            size_t segs = 0, rows = 0;
            std::vector<int> ids;
            for (size_t k = 0; k < words.size(); ++k) {
                const float cx = 0.5f * (words[k].x0 + words[k].x1), cy = 0.5f * (words[k].y0 + words[k].y1);
                if (cx > a.x0 - 2 && cx < a.x1 + 2 && cy > a.y1 && cy < b.y0) ids.push_back(static_cast<int>(k));
            }
            for (const auto& l : text_lines(words, ids, h)) { segs += l.segs.size(); ++rows; }
            if (!ids.empty() && segs > rows) break;
            chain.erase(chain.begin());
        }
        if (chain.size() < 2) continue;
        const TRule &a = L[chain.front()], &b = L[chain.back()];
        BuiltTable t;
        if (b.y0 - a.y1 > 2.f * h && build_table_region(words, rules, std::min(a.x0, b.x0), a.y0, std::max(a.x1, b.x1), b.y1, t)) {
            for (size_t j : chain) used[j] = true;
            out.push_back(std::move(t));
        }
    }
    // C. Statements often draw rules under their number columns only: take in the labels that stand on the same lines,
    // which also joins two such blocks side by side, and the heading right above.
    std::sort(out.begin(), out.end(), [](const BuiltTable& a, const BuiltTable& b) { return a.x1 > b.x1; });
    for (size_t i = 0; i < out.size(); ++i) {
        const BuiltTable& t = out[i];
        size_t rows = 0, bare = 0;  // rows, and those that begin with a number
        for (const auto& r : t.block.table_rows) {
            const auto f = std::find_if(r.begin(), r.end(), [](const std::string& c) { return !c.empty(); });
            if (f == r.end()) continue;
            ++rows;
            bare += numeric(*f) || std::none_of(f->begin(), f->end(), [](unsigned char c) { return std::isalnum(c); });
        }
        if (rows < 3 || bare * 10 < rows * 6) continue;
        std::vector<int> in, left, above;
        for (size_t k = 0; k < words.size(); ++k) {
            const auto& w = words[k];
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            if (cy > t.y0 && cy < t.y1) {
                if (cx > t.x0 && cx < t.x1) in.push_back(static_cast<int>(k));
                else if (w.x1 < t.x0 + 2) left.push_back(static_cast<int>(k));
            } else if (cy < t.y0 && cy > t.y0 - 1.6f * h && cx < t.x1) above.push_back(static_cast<int>(k));
        }
        if (left.size() < 3) continue;
        const auto li = text_lines(words, in, h), ll = text_lines(words, left, h);
        size_t match = 0, numbered = 0, wn = 0;
        float x0 = t.x0;
        for (const auto& l : li) {
            bool num = false;
            for (int w : l.w) num = num || numeric(words[static_cast<size_t>(w)].text);
            if (!num) continue;
            ++numbered;
            for (const auto& q : ll) if (std::abs(q.cy() - l.cy()) < 0.45f * h) { ++match; x0 = std::min(x0, q.segs.front().x0); wn += q.w.size(); break; }
        }
        if (numbered < 3 || match * 10 < numbered * 7 || wn > match * 14) continue;
        float y0 = t.y0;
        if (const auto la = text_lines(words, above, h); la.size() == 1 && la[0].segs.front().x0 > t.x0 - 0.45f * (t.x0 - x0) && la[0].w.size() <= 12) y0 = la[0].y0 - 1;
        BuiltTable u;
        if (!build_table_region(words, rules, x0 - 1, y0, t.x1, t.y1, u) && !build_table_region(words, rules, x0 - 1, t.y0, t.x1, t.y1, u)) continue;
        if (table_evidence(u, words, rules, true) < 1) continue;
        out[i] = std::move(u);
        const BuiltTable n = out[i];
        for (size_t k = out.size(); k-- > 0;) {
            if (k == i) continue;
            const float cx = 0.5f * (out[k].x0 + out[k].x1), cy = 0.5f * (out[k].y0 + out[k].y1);
            if (cx > n.x0 && cx < n.x1 && cy > n.y0 && cy < n.y1) { out.erase(out.begin() + static_cast<long>(k)); if (k < i) --i; }
        }
    }
    // D. Where rules only stand between rows, the first row lies above the first rule.
    for (auto& t : out)
        for (int step = 0; step < 3; ++step) {
            std::vector<int> ids;
            for (size_t k = 0; k < words.size(); ++k) {
                const auto& w = words[k];
                const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                if (cx > t.x0 - 2 && cx < t.x1 + 2 && cy < t.y0 && cy > t.y0 - 2.4f * h) ids.push_back(static_cast<int>(k));
            }
            if (ids.empty()) break;
            const auto la = text_lines(words, ids, h);
            const Line& a = la.back();
            size_t nc = 0;
            for (const auto& r : t.block.table_rows) nc = std::max(nc, r.size());
            if (wide_cells(a, h) < 2 || a.segs.size() > nc + 1 || a.w.size() > nc * 6 || a.segs.back().x1 < t.x1 - 4 * h || (nc == 2 && a.segs.front().x0 > t.x0 + 3 * h)) break;
            if (std::any_of(out.begin(), out.end(), [&](const BuiltTable& o) { return &o != &t && a.cy() > o.y0 && a.cy() < o.y1 && t.x0 < o.x1 && t.x1 > o.x0; })) break;
            BuiltTable u;
            if (!build_table_region(words, rules, t.x0, a.y0 - 1, t.x1, t.y1, u)) break;
            size_t un = 0;
            for (const auto& r : u.block.table_rows) un = std::max(un, r.size());
            // One column less is right when the first two were one label column.
            const bool label = un + 1 == nc && u.cuts.size() + 1 == t.cuts.size() && u.cuts.size() >= 2 && std::abs(u.cuts[0] - t.cuts[1]) < h && std::abs(u.cuts.back() - t.cuts.back()) < h;
            if ((un != nc && !label) || u.block.table_rows.size() <= t.block.table_rows.size()) break;
            t = std::move(u);
        }
    // Rules may enclose the headings only: rows of numbers that follow at the same pitch belong to the table.
    for (auto& t : out) {
        std::vector<int> ids;
        for (size_t k = 0; k < words.size(); ++k) {
            const auto& w = words[k];
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            if (cx < t.x1 + 2 && cy > t.y1) ids.push_back(static_cast<int>(k));
        }
        float y = t.y1, x0 = t.x0;
        size_t rows = 0, labels = 0, beside = 0;  // labels: rows that begin on the left of the headings
        for (const auto& l : text_lines(words, ids, h)) {
            size_t nums = 0, left = 0;
            size_t wn = 0;
            for (const auto& g : l.segs) if (g.x1 < t.x0) ++left, wn += g.w.size();
            if (left > 2) break;
            beside += wn > 6;  // running text next to the table
            for (const auto& g : l.segs) nums += numeric(words[static_cast<size_t>(g.w.back())].text);
            if (l.y0 - y > 1.7f * h || l.segs.size() < 2 || nums * 10 < l.segs.size() * 7 || l.segs.front().x0 > t.x0 + 0.3f * (t.x1 - t.x0)) break;
            if (std::any_of(out.begin(), out.end(), [&](const BuiltTable& o) { return &o != &t && l.cy() > o.y0 && l.cy() < o.y1 && t.x0 < o.x1 && t.x1 > o.x0; })) break;
            y = l.y1, ++rows;
            if (left) ++labels, x0 = std::min(x0, l.segs.front().x0 - 1);
        }
        size_t nc = 0, un = 0;
        for (const auto& r : t.block.table_rows) nc = std::max(nc, r.size());
        BuiltTable u;
        if (rows < 3 || nc < 3 || !build_table_region(words, rules, labels * 10 >= rows * 6 && beside * 4 <= rows ? x0 : t.x0, t.y0, t.x1, y + 0.5f, u)) continue;
        for (const auto& r : u.block.table_rows) un = std::max(un, r.size());
        if (un + 2 >= nc && u.block.table_rows.size() * 10 >= (t.block.table_rows.size() + rows) * 8) t = std::move(u);  // more rows show the columns better
    }
    // Totals often stand below the last rule.
    for (auto& t : out)
        for (int step = 0; step < 4; ++step) {
            std::vector<int> ids;
            for (size_t k = 0; k < words.size(); ++k) {
                const auto& w = words[k];
                const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                if (cx > t.x0 - 2 && cx < t.x1 + 2 && cy > t.y1 && cy < t.y1 + 1.7f * h) ids.push_back(static_cast<int>(k));
            }
            if (ids.empty()) break;
            const auto lb = text_lines(words, ids, h);
            const Line& a = lb.front();
            size_t nc = 0, nums = 0;
            for (const auto& r : t.block.table_rows) nc = std::max(nc, r.size());
            for (const auto& g : a.segs) nums += numeric(words[static_cast<size_t>(g.w.back())].text);
            if (nc < 3 || a.segs.size() * 10 < nc * 7 || a.segs.size() > nc + 1 || nums * 10 < a.segs.size() * 6 || a.segs.back().x1 < t.x1 - 3 * h) break;
            if (std::any_of(out.begin(), out.end(), [&](const BuiltTable& o) { return &o != &t && a.cy() > o.y0 && a.cy() < o.y1 && t.x0 < o.x1 && t.x1 > o.x0; })) break;
            BuiltTable u;
            if (!build_table_region(words, rules, t.x0, t.y0, t.x1, a.y1 + 1, u)) break;
            size_t un = 0;
            for (const auto& r : u.block.table_rows) un = std::max(un, r.size());
            // One column less is right when the first two were one label column.
            const bool label = un + 1 == nc && u.cuts.size() + 1 == t.cuts.size() && u.cuts.size() >= 2 && std::abs(u.cuts[0] - t.cuts[1]) < h && std::abs(u.cuts.back() - t.cuts.back()) < h;
            if ((un != nc && !label) || u.block.table_rows.size() <= t.block.table_rows.size()) break;
            t = std::move(u);
        }
    std::sort(out.begin(), out.end(), [](const BuiltTable& a, const BuiltTable& b) { return a.y0 < b.y0; });
    std::erase_if(out, [&](const BuiltTable& t) { return table_evidence(t, words, rules, true) < 1; });
    take_in_headings(out, words);
    // A table inside of another one. With the same columns it is a part of it; a drawn one with columns of its own shows that
    // the larger one took in too much.
    std::vector<char> gone(out.size(), 0);
    // A frame around a stack of tables that hold nearly all of its words.
    for (size_t k = 0; k < out.size(); ++k) {
        size_t parts = 0, all = 0, in = 0;
        std::vector<const BuiltTable*> sub;
        for (const auto& t : out) if (&t != &out[k] && t.drawn && t.x0 > out[k].x0 - 2 && t.x1 < out[k].x1 + 2 && t.y0 > out[k].y0 - 2 && t.y1 < out[k].y1 + 2) sub.push_back(&t), ++parts;
        if (parts < 2) continue;
        for (const auto& w : words) {
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            if (cx < out[k].x0 || cx > out[k].x1 || cy < out[k].y0 || cy > out[k].y1) continue;
            ++all;
            in += std::any_of(sub.begin(), sub.end(), [&](const BuiltTable* t) { return cx > t->x0 - 1 && cx < t->x1 + 1 && cy > t->y0 - 1 && cy < t->y1 + 1; });
        }
        if (in * 10 > all * 7) gone[k] = 1;
    }
    for (size_t i = 0; i < out.size(); ++i)
        for (size_t k = 0; k < out.size(); ++k) {
            const BuiltTable &t = out[i], &o = out[k];
            const float at = (t.x1 - t.x0) * (t.y1 - t.y0), ao = (o.x1 - o.x0) * (o.y1 - o.y0);
            const float in = std::max(0.f, std::min(t.x1, o.x1) - std::max(t.x0, o.x0)) * std::max(0.f, std::min(t.y1, o.y1) - std::max(t.y0, o.y0));
            if (i == k || gone[i] || gone[k] || ao < 1.05f * at || in < 0.9f * at) continue;
            float near = 30.f;  // a cut lies anywhere between two columns
            for (size_t c = 1; c < o.cuts.size(); ++c) near = std::min(near, std::max(6.f, 0.4f * (o.cuts[c] - o.cuts[c - 1])));
            const auto same = static_cast<size_t>(std::count_if(t.cuts.begin(), t.cuts.end(), [&](float x) { return std::any_of(o.cuts.begin(), o.cuts.end(), [&](float y) { return std::abs(x - y) < near; }); }));
            if (same * 10 >= t.cuts.size() * 7) {
                // Its lines outside of the smaller one are headings and rows, or just the running head of the page.
                std::vector<int> rest;
                for (size_t w = 0; w < words.size(); ++w) {
                    const float cx = 0.5f * (words[w].x0 + words[w].x1), cy = 0.5f * (words[w].y0 + words[w].y1);
                    if (cx > o.x0 && cx < o.x1 && cy > o.y0 && cy < o.y1 && !(cy > t.y0 && cy < t.y1)) rest.push_back(static_cast<int>(w));
                }
                const auto more = text_lines(words, rest, h);
                const bool rows = std::any_of(more.begin(), more.end(), [&](const Line& l) { return l.segs.size() * 10 >= std::max<size_t>(30, (t.cuts.size() + 1) * 6); });
                gone[rows || !t.drawn ? i : k] = 1;
            }
            else if (t.drawn && at > 0.05f * ao) gone[k] = 1;
        }
    for (size_t i = out.size(); i-- > 0;) if (gone[i]) out.erase(out.begin() + static_cast<long>(i));
    // Two tables below each other that share one frame: the heading of the label column comes again.
    for (size_t i = 0; i < out.size() && out.size() < 60; ++i) {
        std::vector<int> ids;
        for (size_t k = 0; k < words.size(); ++k) {
            const float cx = 0.5f * (words[k].x0 + words[k].x1), cy = 0.5f * (words[k].y0 + words[k].y1);
            if (cx > out[i].x0 - 1 && cx < out[i].x1 + 1 && cy > out[i].y0 - 1 && cy < out[i].y1 + 1) ids.push_back(static_cast<int>(k));
        }
        const auto ls = text_lines(words, ids, h);
        auto first = [&](size_t k) {
            std::string t;
            for (int w : ls[k].segs.front().w) append_text(t, words[static_cast<size_t>(w)].text);
            const bool wordy = word_count(t) >= 2 && std::none_of(t.begin(), t.end(), [](unsigned char c) { return std::isdigit(c); });
            return wordy && ls[k].segs.front().x0 < out[i].x0 + 0.25f * (out[i].x1 - out[i].x0) ? t : std::string();
        };
        for (size_t a = 0; a < std::min<size_t>(3, ls.size()); ++a) {
            const std::string t = first(a);
            auto values = [&](size_t k) {  // a row of the table, not a heading
                std::vector<std::string> c;
                for (const auto& s : ls[k].segs) { c.emplace_back(); for (int w : s.w) append_text(c.back(), words[static_cast<size_t>(w)].text); }
                return std::any_of(c.begin(), c.end(), numeric) && !counts_up(c);
            };
            if (t.empty() || values(a)) continue;
            size_t b = a + 4;
            while (b < ls.size() && first(b) != t) ++b;
            if (b < ls.size() && values(b)) continue;
            if (b + 2 >= ls.size() || ls[b].segs.front().x0 - ls[a].segs.front().x0 > h) continue;
            const float y = 0.5f * (ls[b - a - 1].y1 + ls[b - a].y0);
            std::vector<float> gaps;
            for (size_t k = 1; k < ls.size(); ++k) gaps.push_back(ls[k].cy() - ls[k - 1].cy());
            if (ls[b - a].cy() - ls[b - a - 1].cy() < 1.3f * median(gaps, h)) continue;  // no space between them
            BuiltTable u, v;
            if (!build_table_region(words, rules, out[i].x0, out[i].y0, out[i].x1, y, u) || !build_table_region(words, rules, out[i].x0, y, out[i].x1, out[i].y1, v)) break;
            out[i] = std::move(u);
            out.insert(out.begin() + static_cast<long>(i) + 1, std::move(v));
            break;
        }
    }
    for (auto& t : out) trim_outer_rows(t);
    return out;
}

// Cuts the grid of a table between two columns. False when a cell spans the cut (apart from the first row) or a part is no table.
static bool cut_grid(const BuiltTable& t, float x, BuiltTable& u, BuiltTable& v) {
    const size_t nc = t.cuts.size() + 1, at = static_cast<size_t>(std::upper_bound(t.cuts.begin(), t.cuts.end(), x) - t.cuts.begin());
    // The cut falls between the borders at-1 and at; words of either side tell which columns are left of it.
    struct Put { size_t row, col; TableCell cell; };
    std::vector<Put> puts;
    std::vector<std::vector<char>> busy(t.block.table_cells.size() + 1, std::vector<char>(nc, 0));
    for (size_t r = 0; r < t.block.table_cells.size(); ++r) {
        size_t c = 0;
        for (const auto& cell : t.block.table_cells[r]) {
            while (c < nc && busy[r][c]) ++c;
            if (c + static_cast<size_t>(cell.colspan) > nc) return false;
            for (size_t i = r; i < std::min(t.block.table_cells.size(), r + static_cast<size_t>(cell.rowspan)); ++i) for (size_t k = 0; k < static_cast<size_t>(cell.colspan); ++k) busy[i][c + k] = 1;
            puts.push_back({r, c, cell});
            c += static_cast<size_t>(cell.colspan);
        }
    }
    auto part = [&](size_t from, size_t to, BuiltTable& out) {  // columns from <= c < to
        while (from < to && std::none_of(puts.begin(), puts.end(), [&](const Put& p) { return p.col == from && !p.cell.text.empty(); })) ++from;
        while (to > from && std::none_of(puts.begin(), puts.end(), [&](const Put& p) { return p.col + static_cast<size_t>(p.cell.colspan) == to && !p.cell.text.empty(); })) --to;
        if (to - from < 2) return false;
        out = BuiltTable{};
        out.y0 = t.y0, out.y1 = t.y1, out.drawn = t.drawn, out.block.role = "table";
        out.cuts.assign(t.cuts.begin() + static_cast<long>(from), t.cuts.begin() + static_cast<long>(to) - 1);
        for (size_t r = 0; r < t.block.table_cells.size(); ++r) {
            std::vector<TableCell> cells;
            std::vector<std::string> plain(to - from);
            bool any = false;
            for (const auto& p : puts) {
                if (p.row != r || p.col < from || p.col >= to) continue;
                cells.push_back(p.cell);
                cells.back().colspan = std::min(cells.back().colspan, static_cast<int>(to - p.col));
                plain[p.col - from] = p.cell.text;
                any = any || !p.cell.text.empty() || p.cell.rowspan > 1;
            }
            const bool covered = std::any_of(puts.begin(), puts.end(), [&](const Put& p) { return p.row < r && p.row + static_cast<size_t>(p.cell.rowspan) > r && p.col >= from && p.col < to && !p.cell.text.empty(); });
            if (!any && !covered) {  // a row of the other part only
                if (std::any_of(puts.begin(), puts.end(), [&](const Put& p) { return p.row < r && p.row + static_cast<size_t>(p.cell.rowspan) > r && p.col >= from && p.col < to; })) return false;
                continue;
            }
            out.block.table_rows.push_back(std::move(plain)), out.block.table_cells.push_back(std::move(cells));
            if (r < t.row_y.size()) out.row_y.push_back(t.row_y[r]);
        }
        return out.block.table_rows.size() >= 3;
    };
    size_t best = nc;
    for (size_t c = at ? at - 1 : 0; c <= std::min(nc - 1, at + 1); ++c) {  // the border at the gutter, or the empty column in it
        if (c == 0) continue;
        if (std::any_of(puts.begin(), puts.end(), [&](const Put& p) { return p.row > 0 && p.col < c && p.col + static_cast<size_t>(p.cell.colspan) > c && !p.cell.text.empty(); })) continue;
        const float border = t.cuts[c - 1];
        if (best == nc || std::abs(border - x) < std::abs(t.cuts[best - 1] - x)) best = c;
    }
    if (best == nc || !part(0, best, u) || !part(best, nc, v)) return false;
    u.x0 = t.x0, u.x1 = x, v.x0 = x, v.x1 = t.x1;
    return true;
}

void part_tables(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules) {
    auto lettered = [](const std::string& t) { return std::count_if(t.begin(), t.end(), [](unsigned char c) { return std::isalpha(c) != 0; }) >= 2; };
    for (size_t i = 0; i < tables.size() && tables.size() < 60; ++i) {
        const BuiltTable t = tables[i];
        std::vector<int> ids;
        std::vector<float> hs;
        for (size_t k = 0; k < words.size(); ++k) {
            const float cx = 0.5f * (words[k].x0 + words[k].x1), cy = 0.5f * (words[k].y0 + words[k].y1);
            if (cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) ids.push_back(static_cast<int>(k)), hs.push_back(words[k].y1 - words[k].y0);
        }
        if (ids.size() < 16) continue;
        const float h = median(hs, 10.f);
        const auto ls = text_lines(words, ids, h);
        struct Entry { std::string t; float x0, x1; };
        std::vector<std::vector<Entry>> rows;
        for (const auto& l : ls) {
            rows.emplace_back();
            for (const auto& q : l.segs) { std::string text; for (int w : q.w) append_text(text, words[static_cast<size_t>(w)].text); rows.back().push_back({std::move(text), q.x0, q.x1}); }
        }
        // Same texts in the same order, first of all the first one.
        auto again = [&](const std::vector<Entry>& a, const std::vector<Entry>& b, float shift) {
            if (a.size() < 2 || b.size() < a.size() || a[0].t != b[0].t || !lettered(a[0].t)) return false;
            size_t same = 0;
            for (size_t k = 0; k < a.size(); ++k) same += a[k].t == b[k].t && (shift != 0 || std::abs(a[k].x0 - b[k].x0) < 2 * h);
            return same * 10 >= a.size() * 6;
        };
        auto split = [&](BuiltTable u, BuiltTable v) {
            tables[i] = std::move(u);
            tables.insert(tables.begin() + static_cast<long>(i) + 1, std::move(v));
            --i;  // the first part may hold more
        };
        // Beside each other: an empty strip from top to bottom, wider than any gap between the columns on its left.
        std::vector<std::pair<float, float>> text, strips;
        for (const auto& r : rows) for (const auto& e : r) text.push_back({e.x0, e.x1});
        std::sort(text.begin(), text.end());
        for (float end = text.front().second; const auto& [a, b] : text) { if (a > end + 0.8f * h) strips.push_back({end, a}); end = std::max(end, b); }
        bool done = false;
        for (float widest = 0; const auto& [a, b] : strips) {
            const float gap = b - a;
            std::vector<std::vector<Entry>> left(rows.size()), right(rows.size());
            size_t nl = 0, nr = 0;
            for (size_t k = 0; k < rows.size(); ++k) {
                for (const auto& e : rows[k]) (e.x1 <= a + 0.1f ? left[k] : right[k]).push_back(e);
                nl += !left[k].empty(), nr += !right[k].empty();
            }
            // The heading begins at the edge of its part, where most rows have their label.
            auto at_edge = [&](const std::vector<std::vector<Entry>>& part, size_t head, size_t count) {
                float x0 = 1e9f;
                for (const auto& q : part) if (!q.empty()) x0 = std::min(x0, q.front().x0);
                const Entry& first = part[head].front();
                const auto labels = std::count_if(part.begin(), part.end(), [&](const std::vector<Entry>& q) { return !q.empty() && q.front().x0 < first.x1 + 0.5f * h && q.front().x1 > first.x0 - h; });
                return first.x0 < x0 + 3 * h && static_cast<size_t>(labels) * 10 >= count * 7;
            };
            // One table folded into columns: the labels on the right count on from those on the left.
            auto folded = [&](size_t head) {
                float last = -1e9f, next = -1e9f;
                for (size_t k = head + 1; k < rows.size(); ++k) if (!left[k].empty() && numeric(left[k].front().t)) last = std::max(last, static_cast<float>(std::atof(left[k].front().t.c_str())));
                for (size_t k = head + 1; k < rows.size() && next < 0; ++k) if (!right[k].empty() && numeric(right[k].front().t)) next = static_cast<float>(std::atof(right[k].front().t.c_str()));
                return last > 0 && next > last;
            };
            if (gap > 1.2f * h && gap > 1.25f * widest && nl >= 4 && nr >= 4) {
                BuiltTable u, v;
                const float x = 0.5f * (a + b);
                for (size_t k = 0; k < std::min<size_t>(6, rows.size()) && !done; ++k)
                    if (again(left[k], right[k], 1.f) && at_edge(left, k, nl) && at_edge(right, k, nr) && !folded(k) && cut_grid(t, x, u, v)) split(std::move(u), std::move(v)), done = true;
                // Each part has a frame of its own: upright rules on both sides of the strip, and no rule across it.
                auto side = [&](float from, float to) {
                    float length = 0;
                    for (const auto& q : rules) if (!horizontal(q) && 0.5f * (q.x0 + q.x1) > from && 0.5f * (q.x0 + q.x1) < to) length += std::max(0.f, std::min(q.y1, t.y1) - std::max(q.y0, t.y0));
                    return length;
                };
                auto height = [&](const std::vector<std::vector<Entry>>& part) {
                    float y0 = 1e9f, y1 = -1e9f;
                    for (size_t k = 0; k < part.size(); ++k) if (part[k].size() >= 2) y0 = std::min(y0, ls[k].y0), y1 = std::max(y1, ls[k].y1);
                    return std::max(h, y1 - y0);
                };
                const bool crossed = std::any_of(rules.begin(), rules.end(), [&](const TRule& q) { return horizontal(q) && q.x0 < a && q.x1 > b && q.y0 > t.y0 + h && q.y1 < t.y1 - h; });
                if (!done && !crossed && side(a - 0.3f * h, x) > 0.7f * height(left) && side(x, b + 0.3f * h) > 0.7f * height(right) && build_table_region(words, rules, t.x0, t.y0, x, t.y1, u) &&
                    build_table_region(words, rules, x, t.y0, t.x1, t.y1, v) && u.block.table_rows.size() >= 3 && v.block.table_rows.size() >= 3)
                    split(std::move(u), std::move(v)), done = true;
                if (done) break;
            }
            widest = std::max(widest, gap);
        }
        if (done) continue;
        // Below each other: the heading row again, with the lines that stand above it in the first table.
        for (size_t a = 0; a < std::min<size_t>(4, rows.size()) && !done; ++a) {
            if (rows[a].size() < 3 || std::count_if(rows[a].begin(), rows[a].end(), [&](const Entry& e) { return lettered(e.t); }) < 2 || rows[a].front().x0 > t.x0 + 0.25f * (t.x1 - t.x0)) continue;
            // Rows of values that begin with the same names are no headings.
            if (std::count_if(rows[a].begin(), rows[a].end(), [](const Entry& e) { return numeric(e.t) && !year(e.t); }) * 4 > static_cast<long>(rows[a].size())) continue;
            for (size_t b = a + 4; b + 2 < rows.size(); ++b) {
                if (rows[b].size() != rows[a].size() || !again(rows[a], rows[b], 0.f)) continue;
                size_t top = b;  // first line of the second heading
                while (top > a + 2 && b - top < a && rows[top - 1].size() >= 2 && rows[top - 1].size() == rows[a - (b - top) - 1].size() && std::none_of(rows[top - 1].begin(), rows[top - 1].end(), [](const Entry& e) { return numeric(e.t); })) --top;
                size_t end = top;  // a title of its own belongs to neither
                if (end > a + 2 && rows[end - 1].size() == 1 && lettered(rows[end - 1][0].t)) --end;
                BuiltTable u, v;
                if (!build_table_region(words, rules, t.x0, t.y0, t.x1, 0.5f * (ls[end - 1].cy() + ls[end].cy()), u) || !build_table_region(words, rules, t.x0, 0.5f * (ls[top - 1].cy() + ls[top].cy()), t.x1, t.y1, v)) break;
                split(std::move(u), std::move(v));
                done = true;
                break;
            }
        }
    }
}

namespace {

// Group headings that stand over the middle of their columns only: "$100", "$250" over 10 %, 20 %, 30 %, 10 %, 20 %, 30 %.
void spread_groups(BuiltTable& t) {
    auto& C = t.block.table_cells;
    const size_t nc = t.cuts.size() + 1;
    if (C.size() < 4 || nc < 5) return;
    auto flat = [&](size_t r) { return C[r].size() == nc && std::all_of(C[r].begin(), C[r].end(), [](const TableCell& c) { return c.colspan == 1 && c.rowspan == 1; }); };
    if (!flat(0) || !flat(1) || !C[0][0].header) return;
    std::vector<size_t> at;
    for (size_t c = 1; c < nc; ++c) if (!C[0][c].text.empty()) at.push_back(c);
    const size_t k = at.size(), n = nc - 1;
    if (k < 2 || n % k || n / k < 2) return;
    const size_t m = n / k;
    for (size_t i = 0; i < k; ++i) {
        const size_t off = at[i] - 1;
        if (off / m != i || off % m != (at[0] - 1) % m || (m > 2 && off % m != m / 2 && off % m != (m - 1) / 2)) return;
    }
    // The names below come again in every group.
    for (size_t c = 1; c < nc; ++c) if (C[1][c].text.empty() || C[1][c].text != C[1][(c - 1) % m + 1].text) return;
    std::vector<TableCell> row{C[0][0]};
    for (size_t i = 0; i < k; ++i) row.push_back({C[0][at[i]].text, 1, static_cast<int>(m), true});
    for (size_t i = 0; i < k; ++i) for (size_t j = 0; j < m; ++j) t.block.table_rows[0][1 + i * m + j] = j ? std::string() : C[0][at[i]].text;
    C[0] = std::move(row);
    for (auto& c : C[1]) c.header = true;
}

}  // namespace

// Two numbers side by side in most cells of a column are two columns.
static void part_number_pairs(BuiltTable& t, const std::vector<TWord>& words) {
    auto& R = t.block.table_rows;
    auto& C = t.block.table_cells;
    auto value = [](const std::string& s) { return s == "-" || s == "\xE2\x80\x94" || s == "\xE2\x80\x93" || (numeric(s) && s.size() > 1) || (s.size() == 1 && std::isdigit(static_cast<unsigned char>(s[0]))); };
    auto split = [](const std::string& s) { std::vector<std::string> v; for (size_t a = 0; a < s.size();) { size_t b = s.find(' ', a); if (b == std::string::npos) b = s.size(); if (b > a) v.push_back(s.substr(a, b - a)); a = b + 1; } return v; };
    for (size_t c = 0; c < t.cuts.size() + 1; ++c) {
        size_t two = 0, some = 0, signs = 0;
        for (const auto& r : R) {
            if (c >= r.size() || r[c].empty()) continue;
            const auto v = split(r[c]);
            const bool all = std::all_of(v.begin(), v.end(), value);
            some += all || v.size() > 4, two += all && v.size() == 2;
            // "24 211" is one number with a space for the thousands.
            if (all && v.size() == 2 && !(v[0].size() <= 3 && v[1].size() == 3 && std::isdigit(static_cast<unsigned char>(v[0].back())) && std::all_of(v[1].begin(), v[1].end(), [](unsigned char x) { return std::isdigit(x) != 0; }))) signs += v[0].size() + v[1].size();
        }
        if (two < 3 || two * 10 < some * 7 || signs < two * 6) continue;  // "01 15" is one code
        const float x0 = c ? t.cuts[c - 1] : t.x0 - 1, x1 = c < t.cuts.size() ? t.cuts[c] : t.x1 + 1;
        std::vector<int> ids;
        std::vector<float> hs;
        for (size_t k = 0; k < words.size(); ++k) {
            const auto& w = words[k];
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            if (cx > x0 && cx < x1 && cy > t.y0 - 1 && cy < t.y1 + 1) ids.push_back(static_cast<int>(k)), hs.push_back(w.y1 - w.y0);
        }
        const float h = median(hs, 10.f);
        const auto lines = text_lines(words, ids, h);
        float left = -1e9f, right = 1e9f;  // the space between the two
        size_t pairs = 0;
        for (const auto& l : lines)
            if (l.w.size() == 2 && value(words[static_cast<size_t>(l.w[0])].text) && value(words[static_cast<size_t>(l.w[1])].text)) ++pairs, left = std::max(left, words[static_cast<size_t>(l.w[0])].x1), right = std::min(right, words[static_cast<size_t>(l.w[1])].x0);
        if (pairs < 3 || pairs * 10 < two * 8 || right - left < 0.25f * h) continue;
        const float cut = 0.5f * (left + right);
        // The words of every cell, in the order in which they were written into it.
        std::vector<const TWord*> seq;
        for (const auto& l : lines) for (int w : l.w) seq.push_back(&words[static_cast<size_t>(w)]);
        std::vector<std::pair<std::string, std::string>> parts(R.size());
        size_t at = 0;
        bool ok = true;
        for (size_t r = 0; r < R.size() && ok; ++r) {
            if (c >= R[r].size()) { ok = false; break; }
            for (const auto& x : split(R[r][c])) {
                size_t k = at;
                while (k < seq.size() && k < at + 4 && seq[k]->text != x) ++k;
                if (k >= seq.size() || seq[k]->text != x) { ok = false; break; }
                append_text(0.5f * (seq[k]->x0 + seq[k]->x1) < cut ? parts[r].first : parts[r].second, x);
                at = k + 1;
            }
        }
        if (!ok) continue;
        for (size_t r = 0; r < R.size(); ++r) {
            const bool whole = !parts[r].first.empty() && !parts[r].second.empty() && std::none_of(R[r][c].begin(), R[r][c].end(), [](char q) { return std::isdigit(static_cast<unsigned char>(q)); }) && r > 1;
            R[r].insert(R[r].begin() + static_cast<long>(c) + 1, whole ? std::string() : parts[r].second);
            if (!whole) R[r][c] = parts[r].first;
            if (r >= C.size()) continue;
            size_t k = 0;
            for (auto cell = C[r].begin(); cell != C[r].end(); ++cell) {
                const size_t e = k + static_cast<size_t>(cell->colspan);
                if (c >= k && c < e) {
                    if (cell->colspan > 1 || cell->rowspan > 1 || whole) ++cell->colspan;
                    else { TableCell q = *cell; cell->text = parts[r].first, q.text = parts[r].second; C[r].insert(cell + 1, q); }
                    break;
                }
                k = e;
            }
        }
        t.cuts.insert(t.cuts.begin() + static_cast<long>(c), cut);
        ++c;
    }
}

// Names above columns of numbers are headings, also in the second and third row.
static void mark_heading_rows(BuiltTable& t) {
    auto& R = t.block.table_rows;
    auto& C = t.block.table_cells;
    const size_t nc = t.cuts.size() + 1;
    if (R.size() < 5 || C.size() != R.size() || std::any_of(R.begin(), R.end(), [&](const auto& r) { return r.size() != nc; }) || !C[0].size() || !C[0][0].header) return;
    size_t head = 0;
    while (head < C.size() && !C[head].empty() && C[head][0].header) ++head;
    for (; head < 5 && head + 3 <= R.size(); ++head) {
        size_t names = 0, values = 0;
        for (size_t c = 1; c < nc; ++c) {
            size_t nums = 0, all = 0;
            for (size_t r = head + 1; r < R.size(); ++r) if (!R[r][c].empty()) ++all, nums += numeric(R[r][c]);
            if (all < 2 || nums * 10 < all * 6 || R[head][c].empty()) continue;
            const bool letters = std::any_of(R[head][c].begin(), R[head][c].end(), [](unsigned char x) { return std::isalpha(x) || x >= 0xC3; });
            ++(year(R[head][c]) || (letters && !numeric(R[head][c])) ? names : values);
        }
        if (names < 2 || values > 0) return;
        for (auto& c : C[head]) c.header = true;
    }
}

void join_beside(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules) {
    auto rows = [&](const BuiltTable& t, float& h) {  // the text lines of a table
        std::vector<int> ids;
        std::vector<float> hs;
        for (size_t k = 0; k < words.size(); ++k) {
            const auto& w = words[k];
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            if (cx > t.x0 - 1 && cx < t.x1 + 1 && cy > t.y0 - 1 && cy < t.y1 + 1) ids.push_back(static_cast<int>(k)), hs.push_back(w.y1 - w.y0);
        }
        h = std::max(3.f, median(hs, 10.f));
        return text_lines(words, ids, h);
    };
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < tables.size() && !more; ++i)
            for (size_t j = 0; j < tables.size() && !more; ++j) {
                const BuiltTable &a = tables[i], &b = tables[j];  // a on the left
                if (i == j || a.block.chart || b.block.chart || a.x1 > b.x0 + 2) continue;
                const float both = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
                if (both < 0.75f * std::max(a.y1 - a.y0, b.y1 - b.y0)) continue;
                float h = 10.f, g = 10.f;
                const auto la = rows(a, h), lb = rows(b, g);
                if (la.size() < 5 || lb.size() < 5 || b.x0 - a.x1 > 6 * h || std::abs(h - g) > 0.15f * h) continue;
                size_t same = 0, nums = 0;
                for (const auto& l : lb) {
                    same += std::any_of(la.begin(), la.end(), [&](const Line& k) { return std::abs(k.cy() - l.cy()) < 0.2f * h; });
                    std::string first;
                    for (int w : l.segs.front().w) append_text(first, words[static_cast<size_t>(w)].text);
                    nums += numeric(first) || first == "-" || first == "\xE2\x80\x94" || first == "\xE2\x80\x93";
                }
                // The right one has no names of its own for its rows.
                if (same * 10 < std::max(la.size(), lb.size()) * 8 || nums * 10 < lb.size() * 7) continue;
                if (std::any_of(tables.begin(), tables.end(), [&](const BuiltTable& o) { return &o != &a && &o != &b && o.x0 < b.x1 && o.x1 > a.x0 && o.y0 < std::max(a.y1, b.y1) - 1 && o.y1 > std::min(a.y0, b.y0) + 1 && o.x0 >= a.x1 - 2 && o.x1 <= b.x0 + 2; })) continue;
                BuiltTable u;
                if (!build_table_region(words, rules, a.x0, std::min(a.y0, b.y0), b.x1, std::max(a.y1, b.y1), u) || u.cuts.size() < a.cuts.size() + b.cuts.size()) continue;
                tables[std::min(i, j)] = std::move(u);
                tables.erase(tables.begin() + static_cast<long>(std::max(i, j)));
                more = true;
            }
    }
    // Names of the rows on the left of a table of numbers.
    for (auto& t : tables) {
        if (t.block.chart) continue;
        float h = 10.f;
        const auto own = rows(t, h);
        size_t body = 0, named = 0;
        float x0 = t.x0;
        bool ok = true;
        for (const auto& l : own) {
            std::string first;
            for (int w : l.segs.front().w) append_text(first, words[static_cast<size_t>(w)].text);
            const bool value = numeric(first) && !year(first);
            std::vector<const TWord*> left;
            for (const auto& w : words) if (0.5f * (w.x0 + w.x1) < t.x0 - 1 && std::abs(0.5f * (w.y0 + w.y1) - l.cy()) < 0.3f * h) left.push_back(&w);
            std::sort(left.begin(), left.end(), [](const TWord* a, const TWord* b) { return a->x0 > b->x0; });
            body += value;
            float x = l.segs.front().x0;
            size_t n = 0;
            for (const auto* w : left) {
                if (x - w->x1 > (n ? 1.f : 4.f) * h) { ok = ok && (n == 0 || x - w->x1 > 6 * h); break; }
                ok = ok && std::none_of(tables.begin(), tables.end(), [&](const BuiltTable& o) { return &o != &t && w->x1 > o.x0 && w->x0 < o.x1 && w->y1 > o.y0 && w->y0 < o.y1; });
                x = w->x0, ++n;
            }
            ok = ok && n <= 8;
            if (value && n) ++named, x0 = std::min(x0, x);
        }
        if (!ok || body < 1 || named * 10 < body * 9 || body * 2 < own.size()) continue;
        BuiltTable u;
        if (build_table_region(words, rules, x0 - 1, t.y0, t.x1, t.y1, u) && u.cuts.size() == t.cuts.size() + 1 && std::abs(u.cuts.back() - t.cuts.back()) < 2 * h) t = std::move(u);
    }
}

void join_below(std::vector<BuiltTable>& tables, const std::vector<TWord>& words) {
    // Names over numbers: a table begins here.
    auto own_heading = [](const BuiltTable& t) {
        const auto& R = t.block.table_rows;
        size_t names = 0, values = 0;
        for (size_t c = 0; c < R[0].size(); ++c) {
            if (R[0][c].empty()) continue;
            size_t nums = 0, all = 0;
            for (size_t r = 1; r < R.size(); ++r) if (c < R[r].size() && !R[r][c].empty()) ++all, nums += numeric(R[r][c]);
            const auto letters = std::count_if(R[0][c].begin(), R[0][c].end(), [](unsigned char x) { return std::isalpha(x) != 0; });
            const bool value = numeric(R[0][c]) && !year(R[0][c]) && letters < 2;
            values += value;
            names += c > 0 && !value && all > 0 && nums * 2 > all;
        }
        return names > 0 && values == 0;
    };
    std::sort(tables.begin(), tables.end(), [](const BuiltTable& a, const BuiltTable& b) { return a.y0 < b.y0; });
    for (size_t i = 0; i < tables.size(); ++i)
        for (bool more = true; more;) {
            more = false;
            for (size_t j = i + 1; j < tables.size() && !more; ++j) {
                BuiltTable &a = tables[i], &b = tables[j];
                const float wide = a.x1 - a.x0;
                const auto &A = a.block, &B = b.block;
                if (A.chart || B.chart || std::abs(a.x0 - b.x0) > 0.04f * wide || std::abs(a.x1 - b.x1) > 0.04f * wide) continue;
                const size_t na = a.cuts.size() + 1, nb = b.cuts.size() + 1;
                auto whole = [](const DocBlock& t, size_t n) { return !t.table_rows.empty() && t.table_cells.size() == t.table_rows.size() && std::all_of(t.table_rows.begin(), t.table_rows.end(), [&](const auto& r) { return r.size() == n; }); };
                if (!whole(A, na) || !whole(B, nb) || std::min(na, nb) < 2 || std::max(na, nb) < 3) continue;
                std::vector<float> hs;
                std::vector<const TWord*> between;
                for (const auto& w : words) {
                    const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                    if (cx < a.x0 - 1 || cx > a.x1 + 1 || cy < a.y0 || cy > b.y1) continue;
                    hs.push_back(w.y1 - w.y0);
                    if (cy >= a.y1 && cy <= b.y0) between.push_back(&w);
                }
                const float h = std::max(3.f, median(hs, 10.f)), gap = b.y0 - a.y1;
                if (gap < -0.5f * h || gap > (between.empty() ? 2.f : 3.2f) * h) continue;
                // One line in between is the name of a section when it begins at the left and is short.
                std::sort(between.begin(), between.end(), [](const TWord* l, const TWord* r) { return l->x0 < r->x0; });
                std::string section;
                bool ok = true;
                for (const auto* w : between) {
                    ok = ok && std::abs(w->y0 + w->y1 - between[0]->y0 - between[0]->y1) < 0.8f * h && w->x1 < a.x0 + 0.7f * wide;
                    append_text(section, w->text);
                }
                if (!ok || (!between.empty() && between[0]->x0 > a.x0 + 0.25f * wide)) continue;
                if (B.table_rows.size() > 1 && (own_heading(b) || B.table_rows[0] == A.table_rows[0] || (!B.table_rows[0][0].empty() && !numeric(B.table_rows[0][0]) && B.table_rows[0][0] == A.table_rows[0][0]))) continue;
                bool again = false;
                for (size_t r = 0; gap > 0.2f * h && r < std::min<size_t>(5, A.table_rows.size()) && !again; ++r) {
                    size_t same = 0, all = 0;
                    for (const auto& x : B.table_rows[0]) if (!x.empty() && !numeric(x)) ++all, same += std::find(A.table_rows[r].begin(), A.table_rows[r].end(), x) != A.table_rows[r].end();
                    again = all >= 2 && same * 2 > all && !A.table_cells[r].empty() && A.table_cells[r][0].header;
                }
                if (again) continue;
                // Every border of the piece with fewer columns is a border of the other one: no word of the piece lies between the two.
                const bool above = na >= nb;
                const auto &more_cuts = above ? a.cuts : b.cuts, &less = above ? b.cuts : a.cuts;
                const BuiltTable& small = above ? b : a;
                auto free = [&](float u, float v) {
                    if (u > v) std::swap(u, v);
                    return std::none_of(words.begin(), words.end(), [&](const TWord& w) {
                        const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                        return cx > u && cx < v && cy > small.y0 && cy < small.y1;
                    });
                };
                std::vector<size_t> at(1, 0);  // first column of the wider grid for every column of the other
                for (float x : less) {
                    size_t best = 0;
                    for (size_t k = at.back(); k < more_cuts.size(); ++k)
                        if ((std::abs(more_cuts[k] - x) < (between.empty() ? 0.5f : 1.2f) * h || (between.empty() && free(more_cuts[k], x))) && (best == 0 || std::abs(more_cuts[k] - x) < std::abs(more_cuts[best - 1] - x))) best = k + 1;
                    ok = ok && best > at.back();
                    at.push_back(best);
                }
                if (!ok) continue;
                const size_t nc = std::max(na, nb);
                at.push_back(nc);
                auto widen = [&](DocBlock& t) {
                    for (auto& r : t.table_rows) {
                        std::vector<std::string> q(nc);
                        for (size_t c = 0; c < r.size(); ++c) q[at[c]] = std::move(r[c]);
                        r = std::move(q);
                    }
                    std::vector<int> down(at.size(), 0);  // rows that a cell above still covers
                    for (auto& r : t.table_cells) {
                        size_t c = 0;
                        for (auto& cell : r) {
                            while (c + 1 < at.size() && down[c] > 0) ++c;
                            const size_t e = std::min(at.size() - 1, c + static_cast<size_t>(cell.colspan));
                            for (size_t k = c; k < e; ++k) down[k] = cell.rowspan;
                            if (e > c) cell.colspan = static_cast<int>(at[e] - at[c]);
                            c = e;
                        }
                        for (int& d : down) d = std::max(0, d - 1);
                    }
                };
                if (na != nb) widen(above ? b.block : a.block);
                if (!above) a.cuts = b.cuts;
                if (!section.empty()) {
                    std::vector<std::string> r(nc);
                    r[0] = section;
                    TableCell cell;
                    cell.text = section, cell.colspan = static_cast<int>(nc);
                    a.block.table_rows.push_back(std::move(r)), a.block.table_cells.push_back({cell});
                    a.row_y.push_back(0.5f * (between[0]->y0 + between[0]->y1));
                }
                for (auto& r : b.block.table_rows) a.block.table_rows.push_back(std::move(r));
                for (auto& r : b.block.table_cells) {
                    for (auto& cell : r) cell.header = false;
                    a.block.table_cells.push_back(std::move(r));
                }
                a.row_y.insert(a.row_y.end(), b.row_y.begin(), b.row_y.end());
                a.x0 = std::min(a.x0, b.x0), a.x1 = std::max(a.x1, b.x1), a.y1 = b.y1, a.drawn = a.drawn && b.drawn;
                tables.erase(tables.begin() + static_cast<long>(j));
                more = true;
            }
        }
}

void add_headings(std::vector<BuiltTable>& tables, const std::vector<TWord>& words, const std::vector<TRule>& rules, bool scan) {
    for (auto& t : tables) {
        if (t.block.chart || t.block.table_cells.empty()) continue;
        if (!scan) part_number_pairs(t, words);
        mark_heading_rows(t);
    }
    for (auto& t : tables) {
        const size_t nc = t.cuts.size() + 1;
        auto& R = t.block.table_rows;
        auto& C = t.block.table_cells;
        if (nc < 3 || t.block.chart || R.size() < 2 || C.size() != R.size() || std::any_of(R.begin(), R.end(), [&](const auto& r) { return r.size() != nc; })) continue;
        spread_groups(t);
        auto col = [&](float x) { return static_cast<size_t>(std::upper_bound(t.cuts.begin(), t.cuts.end(), x) - t.cuts.begin()); };
        std::vector<int> in;
        std::vector<float> hs;
        for (size_t i = 0; i < words.size(); ++i) {
            const float cx = 0.5f * (words[i].x0 + words[i].x1), cy = 0.5f * (words[i].y0 + words[i].y1);
            if (cx < t.x0 - 1 || cx > t.x1 + 1 || cy < t.y0 - 1 || cy > t.y1 + 1) continue;
            in.push_back(static_cast<int>(i)), hs.push_back(words[i].y1 - words[i].y0);
        }
        if (in.size() < 6) continue;
        const float h = std::max(3.f, median(hs, 10.f));
        const auto own = text_lines(words, in, h);
        // Where the ink of every column stands, from the full lines.
        std::vector<std::pair<float, float>> ink(nc, {1e9f, -1e9f});
        for (const auto& l : own)
            if (l.segs.size() * 2 >= nc)
                for (int w : l.w) { const auto& q = words[static_cast<size_t>(w)]; auto& k = ink[col(0.5f * (q.x0 + q.x1))]; k.first = std::min(k.first, q.x0), k.second = std::max(k.second, q.x1); }
        for (size_t c = 0; c < nc; ++c)
            if (ink[c].first > ink[c].second) ink[c] = {c ? t.cuts[c - 1] : t.x0, c + 1 < nc ? t.cuts[c] : t.x1};

        // How much of a phrase must lie over a column: on a scan the edges of both are estimates.
        auto touch = [&](float u, float v, size_t c) { return scan ? std::max(0.25f * h, 0.35f * std::min(v - u, ink[c].second - ink[c].first)) : 0.25f * h; };
        size_t named = 0, nums = 0;
        for (size_t c = 0; c < nc; ++c) if (!R[0][c].empty()) ++named, nums += numeric(R[0][c]) && !year(R[0][c]);
        // A first row with numbers where numbers stand below, and nowhere a name above numbers, is a row like the others.
        size_t names = 0, values = 0;
        for (size_t c = 0; c < nc; ++c) {
            size_t all = 0, number = 0;
            for (size_t r = 1; r < R.size(); ++r) if (!R[r][c].empty()) ++all, number += numeric(R[r][c]);
            if (R[0][c].empty() || all < 2 || number * 10 < all * 7) continue;
            ++(numeric(R[0][c]) && !year(R[0][c]) ? values : names);
        }
        const bool headed = C[0][0].header && nums * 3 <= named && named >= 2 && !(values > 0 && names == 0);

        struct Phrase { size_t a, b; std::string text; float x0, x1; };
        std::vector<std::vector<Phrase>> up;  // from the table upwards
        std::vector<Line> taken;
        std::vector<Phrase> below;  // one phrase right above the first row
        size_t good = 0;
        float top = own.front().y0;
        for (int step = 0; step < 8; ++step) {
            std::vector<int> ids;
            for (size_t k = 0; k < words.size(); ++k) {
                const auto& w = words[k];
                const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                if (cy < top && w.y1 > top - (!up.empty() ? 1.1f : headed ? 1.3f : 2.6f) * h && cx > t.x0 - 0.6f * h && cx < t.x1 + 0.6f * h) ids.push_back(static_cast<int>(k));
            }
            if (ids.empty()) break;
            const auto near = text_lines(words, ids, h);
            Line l = near.back();
            if (l.y1 - l.y0 > 1.45f * h || l.w.size() > nc * 5) break;
            // Headings of neighbouring columns may nearly touch: more than a word space at the border between two columns parts them.
            {
                auto over = [&](const TWord& q) {
                    size_t best = 0;
                    float d = 1e9f;
                    for (size_t c = 0; c < nc; ++c) if (const float e = std::abs(q.x0 + q.x1 - ink[c].first - ink[c].second); e < d) d = e, best = c;
                    return best;
                };
                std::vector<Seg> segs;
                for (const auto& g : l.segs) {
                    segs.push_back({g.x0, g.x1, {g.w[0]}});
                    std::vector<float> gaps;
                    for (size_t k = 1; k < g.w.size(); ++k) gaps.push_back(words[static_cast<size_t>(g.w[k])].x0 - words[static_cast<size_t>(g.w[k - 1])].x1);
                    std::sort(gaps.begin(), gaps.end());
                    const float space = gaps.empty() ? 0.f : gaps[(gaps.size() - 1) / 3];
                    for (size_t k = 1; k < g.w.size(); ++k) {
                        const auto &a = words[static_cast<size_t>(g.w[k - 1])], &b = words[static_cast<size_t>(g.w[k])];
                        if (b.x0 - a.x1 > std::max(0.3f * h, 1.5f * space) && over(a) != over(b)) segs.back().x1 = a.x1, segs.push_back({b.x0, g.x1, {}});
                        segs.back().w.push_back(g.w[k]);
                    }
                }
                // On a scan the places of the words within a phrase are not known: as many words as columns are names of one word each.
                if (scan) {
                    std::vector<Seg> each;
                    for (auto& g : segs) {
                        size_t a = nc, b = 0;
                        for (size_t c = 0; c < nc; ++c) if (std::min(g.x1, ink[c].second) - std::max(g.x0, ink[c].first) > touch(g.x0, g.x1, c)) a = std::min(a, c), b = std::max(b, c);
                        if (a < b && g.w.size() == b - a + 1 && segs.size() > 1)
                            for (size_t k = 0; k < g.w.size(); ++k) each.push_back({std::max(g.x0, ink[a + k].first), std::min(g.x1, ink[a + k].second), {g.w[k]}});
                        else each.push_back(std::move(g));
                    }
                    segs = std::move(each);
                }
                l.segs = std::move(segs);
            }
            // Text that goes on outside of the table.
            if (std::any_of(words.begin(), words.end(), [&](const TWord& w) {
                    const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
                    return cy > l.y0 && cy < l.y1 && ((cx <= t.x0 - 0.6f * h && w.x1 > l.segs.front().x0 - 1.2f * h) || (cx >= t.x1 + 0.6f * h && w.x0 < l.segs.back().x1 + 1.2f * h));
                })) break;
            if (std::any_of(tables.begin(), tables.end(), [&](const BuiltTable& o) { return &o != &t && l.cy() > o.y0 - 1 && l.cy() < o.y1 + 1 && t.x0 < o.x1 && t.x1 > o.x0; })) break;
            std::vector<Phrase> line;
            size_t values = 0, ruled = 0;
            bool ok = true;
            for (const auto& s : l.segs) {
                Phrase p{nc, 0, {}, s.x0, s.x1};
                bool drawn = false;
                for (int w : s.w) append_text(p.text, words[static_cast<size_t>(w)].text);
                float best = 1e9f;
                size_t next = 0;
                for (size_t c = 0; c < nc; ++c) {
                    if (std::min(s.x1, ink[c].second) - std::max(s.x0, ink[c].first) > touch(s.x0, s.x1, c)) p.a = std::min(p.a, c), p.b = std::max(p.b, c);
                    if (const float d = std::abs(s.x0 + s.x1 - ink[c].first - ink[c].second) + (scan ? 100.f * std::max({0.f, s.x0 - ink[c].second, ink[c].first - s.x1}) : 0.f); d < best) best = d, next = c;
                }
                if (p.a == nc) p.a = p.b = next;
                // A rule under a phrase shows how far it reaches.
                for (const auto& q : rules) {
                    if (!horizontal(q) || q.y0 < l.y1 - 0.25f * h || q.y0 > l.y1 + 0.7f * h || q.x0 > s.x0 + 2 || q.x1 < s.x1 - 2 || q.x0 < t.cuts[0] - h) continue;
                    if (std::any_of(l.segs.begin(), l.segs.end(), [&](const Seg& o) { return &o != &s && o.x1 > q.x0 && o.x0 < q.x1; })) continue;
                    for (size_t c = 0; c < nc; ++c) if (const float m = 0.5f * (ink[c].first + ink[c].second); m > q.x0 && m < q.x1) p.a = std::min(p.a, c), p.b = std::max(p.b, c), drawn = true;
                }
                size_t digits = 0, letters = 0;
                for (unsigned char c : p.text) digits += std::isdigit(c) != 0, letters += std::isalpha(c) != 0 || c >= 0xC3;
                values += letters == 0 && (digits == 0 || !(year(p.text) || p.text.find('(') != std::string::npos));
                ruled += drawn && p.b > p.a;
                ok = ok && s.w.size() <= 4 + 3 * (p.b - p.a + 1) && !(p.a == 0 && p.b > 0);
                line.push_back(std::move(p));
            }
            if (scan)  // words of one name with wide spaces between them
                for (size_t k = 1; k < line.size();) {
                    if (line[k].a != line[k - 1].a || line[k].b != line[k - 1].b) { ++k; continue; }
                    append_text(line[k - 1].text, line[k].text), line[k - 1].x1 = line[k].x1;
                    line.erase(line.begin() + static_cast<long>(k));
                }
            if (!ok || values * 3 > line.size()) break;
            for (size_t k = 1; k < line.size(); ++k) ok = ok && line[k].a > line[k - 1].b;
            if (!ok) break;
            const size_t data = static_cast<size_t>(std::count_if(line.begin(), line.end(), [](const Phrase& p) { return p.a > 0; }));
            // Names over the middle of equal groups of columns.
            if (data >= 2 && (headed || good) && (nc - 1) % data == 0 && (nc - 1) / data >= 2) {
                const size_t m = (nc - 1) / data;
                bool mid = true;
                size_t i = 0;
                for (const auto& p : line) {
                    if (p.a == 0) continue;
                    const float x0 = ink[1 + i * m].first, x1 = ink[i * m + m].second;
                    mid = mid && std::abs(p.x0 + p.x1 - x0 - x1) < 0.35f * (x1 - x0) / static_cast<float>(m) * 2 && p.x0 > x0 - h && p.x1 < x1 + h;
                    ++i;
                }
                i = 0;
                if (mid) for (auto& p : line) if (p.a > 0) p.a = 1 + i * m, p.b = i * m + m, ++i;
            }
            // Further away only a line with a name for most columns counts.
            if (up.empty() && top - l.y1 > 1.1f * h && (data < 2 || data * 2 < nc - 1 || values)) break;
            if (headed && up.empty() && top - l.y1 > 0.6f * h && (data < 2 || data * 3 < nc - 1 || values)) break;
            // One phrase over many columns is a title, unless a line is drawn under it, or it stands between the headings and the first row.
            if (line.size() == 1 && line[0].b > line[0].a && !ruled) {
                if (headed || !up.empty() || !below.empty()) break;
                below = line, taken.push_back(l), top = l.y0;
                continue;
            }
            const bool group = std::all_of(line.begin(), line.end(), [](const Phrase& p) { return p.a == 0 || p.b > p.a; });
            up.push_back(std::move(line)), taken.push_back(l);
            // A single name counts when it stands close above a column that has none yet.
            const bool lone = up.size() == 1 && data == 1 && top - l.y1 < 1.1f * h && [&] {
                const Phrase& p = up[0].back();
                return p.a == p.b && p.x1 - p.x0 < 12 * h && std::count(p.text.begin(), p.text.end(), ' ') < 3 && p.text.size() > 2 && (headed ? R[0][p.a].empty() : !values && R.size() >= 4) &&
                       std::abs(p.x0 + p.x1 - ink[p.a].first - ink[p.a].second) < std::max(3 * h, ink[p.a].second - ink[p.a].first);
            }();
            if (ruled || lone || (data >= 2 && (!headed || group || data * 3 >= nc - 1))) good = up.size();
            top = l.y0;
        }
        if (!good) continue;
        up.resize(good), taken.resize(good + !below.empty());

        std::vector<std::string> leaf(nc);
        std::vector<std::vector<Phrase>> level;
        auto before = [](std::string& a, const std::string& b) { std::string x = b; append_text(x, a); a = std::move(x); };
        for (const auto& line : up)
            for (const auto& p : line) {
                Phrase* over = nullptr;
                size_t to = 0;
                for (size_t k = 0; k < level.size(); ++k)
                    for (auto& q : level[k]) if (q.a <= p.b && q.b >= p.a) { to = k + 1; if (q.a <= p.a && q.b >= p.b) over = &q; else over = nullptr; }
                if (over && (p.a == p.b || (over->a == p.a && over->b == p.b))) before(over->text, p.text);
                else if (p.a == p.b && to == 0) before(leaf[p.a], p.text);
                else { if (level.size() <= to) level.resize(to + 1); level[to].push_back(p); }
            }
        std::vector<std::vector<std::string>> rows;
        std::vector<std::vector<TableCell>> cells;
        for (size_t k = level.size(); k-- > 0;) {
            std::sort(level[k].begin(), level[k].end(), [](const Phrase& a, const Phrase& b) { return a.a < b.a; });
            rows.emplace_back(nc), cells.emplace_back();
            size_t c = 0;
            for (const auto& p : level[k]) {
                for (; c < p.a; ++c) cells.back().push_back({"", 1, 1, true});
                cells.back().push_back({p.text, 1, static_cast<int>(p.b - p.a + 1), true});
                rows.back()[p.a] = p.text, c = p.b + 1;
            }
            for (; c < nc; ++c) cells.back().push_back({"", 1, 1, true});
        }
        const bool leaves = std::any_of(leaf.begin(), leaf.end(), [](const std::string& x) { return !x.empty(); });
        const bool flat = C[0].size() == nc && std::all_of(C[0].begin(), C[0].end(), [](const TableCell& c) { return c.colspan == 1 && c.rowspan == 1; });
        if (headed && flat) {
            for (size_t c = 0; c < nc; ++c) if (!leaf[c].empty()) before(R[0][c], leaf[c]), C[0][c].text = R[0][c];
        } else if (leaves) {
            rows.push_back(leaf), cells.emplace_back();
            for (const auto& x : leaf) cells.back().push_back({x, 1, 1, true});
        }
        if (!headed) for (auto& r : C) for (auto& c : r) c.header = false;
        if (!below.empty()) {
            const auto& p = below[0];
            rows.emplace_back(nc), cells.emplace_back();
            for (size_t c = 0; c < p.a; ++c) cells.back().push_back({"", 1, 1, true});
            cells.back().push_back({p.text, 1, static_cast<int>(p.b - p.a + 1), true}), rows.back()[p.a] = p.text;
            for (size_t c = p.b + 1; c < nc; ++c) cells.back().push_back({"", 1, 1, true});
        }
        R.insert(R.begin(), rows.begin(), rows.end()), C.insert(C.begin(), cells.begin(), cells.end());
        for (const auto& l : taken) {
            DocLine d;
            d.role = "table"; d.x0 = l.segs.front().x0; d.x1 = l.segs.back().x1; d.y0 = l.y0; d.y1 = l.y1; d.lang = "en"; d.confidence = 1.f;
            for (int w : l.w) append_text(d.text, words[static_cast<size_t>(w)].text);
            t.block.lines.insert(t.block.lines.begin(), std::move(d));
            t.x0 = std::min(t.x0, l.segs.front().x0 - 0.5f), t.x1 = std::max(t.x1, l.segs.back().x1 + 0.5f), t.y0 = std::min(t.y0, l.y0 - 0.5f);
        }
    }
}

}  // namespace binnocr
