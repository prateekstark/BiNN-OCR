#include "input/text_style.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>

namespace binnocr {
namespace {

int font_style(std::string n) {
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (const size_t p = n.find('+'); p == 6) n.erase(0, 7);  // subset tag
    auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    int s = 0;
    if (has("bold") || has("black") || has("heavy") || has("demi") || has("cmbx") || has("sfbx") || (n.size() > 3 && (n.ends_with("-bd") || n.ends_with("-hv") || n.ends_with("-blk") || n.ends_with("-sb") || n.ends_with(".b") || n.ends_with("-b")))) s |= kBold;
    if (has("italic") || has("oblique") || has("cmti") || has("slanted") || n.ends_with("-it") || n.ends_with(".i") || n.ends_with("-i")) s |= kItalic;
    return s;
}

}  // namespace

std::vector<StyleWord> style_words(const GlyphPage& pg, std::vector<StyleWord> words) {
    std::vector<int> fs;
    for (const auto& f : pg.fonts) fs.push_back(font_style(f));
    std::vector<const PdfGlyph*> g;
    for (const auto& q : pg.glyphs) if (q.uni > 32 && std::abs(q.dir_y) < 0.1f) g.push_back(&q);
    std::sort(g.begin(), g.end(), [](const PdfGlyph* a, const PdfGlyph* b) { return a->base < b->base; });
    std::vector<float> base(words.size(), 0.f);
    for (size_t i = 0; i < words.size(); ++i) {
        auto& w = words[i];
        std::map<int, int> style;
        std::vector<float> size, bs;
        auto it = std::lower_bound(g.begin(), g.end(), w.y0, [](const PdfGlyph* a, float y) { return a->base < y; });
        for (; it != g.end() && (*it)->base <= w.y1 + 1.f; ++it) {
            const float cx = (*it)->x + 0.5f * (*it)->adv;
            if (cx < w.x0 - 0.3f || cx > w.x1 + 0.3f) continue;
            const size_t f = static_cast<size_t>((*it)->font);
            ++style[f < fs.size() ? fs[f] : 0];
            size.push_back((*it)->size);
            bs.push_back((*it)->base);
        }
        if (size.empty()) continue;
        std::nth_element(size.begin(), size.begin() + static_cast<long>(size.size() / 2), size.end());
        std::nth_element(bs.begin(), bs.begin() + static_cast<long>(bs.size() / 2), bs.end());
        w.size = size[size.size() / 2];
        base[i] = bs[bs.size() / 2];
        w.style = std::max_element(style.begin(), style.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first;
    }
    for (const auto& r : pg.rules) {
        const float w = r.x1 - r.x0, y = 0.5f * (r.y0 + r.y1);
        if (r.y1 - r.y0 > 2.6f || w < 3.f) continue;
        for (const int kind : {kUnderline, kStrike}) {
            std::vector<size_t> hit;
            float lo = 1e9f, hi = -1e9f;
            for (size_t i = 0; i < words.size(); ++i) {
                const auto& q = words[i];
                if (q.size <= 0.f) continue;
                const float d = (y - base[i]) / q.size;  // font sizes below the baseline
                if (kind == kUnderline ? (d < 0.02f || d > 0.32f) : (d < -0.42f || d > -0.14f)) continue;
                if (std::min(q.x1, r.x1) - std::max(q.x0, r.x0) < 0.6f * (q.x1 - q.x0)) continue;
                hit.push_back(i);
                lo = std::min(lo, q.x0);
                hi = std::max(hi, q.x1);
            }
            // A rule that reaches beyond its words separates parts of the page.
            if (hit.empty() || r.x0 < lo - 4.f || r.x1 > hi + 4.f) continue;
            for (size_t i : hit) words[i].style |= kind;
        }
    }
    return words;
}

void style_line(DocLine& l, const std::vector<StyleWord>& words) {
    if (l.text.empty() || l.text.compare(0, 2, "$$") == 0) return;
    std::vector<const StyleWord*> in;
    for (const auto& w : words) {
        const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
        if (w.size > 0.f && cx > l.x0 - 1 && cx < l.x1 + 1 && cy > l.y0 - 1 && cy < l.y1 + 1) in.push_back(&w);
    }
    if (in.empty()) return;
    std::vector<float> size;
    for (const auto* w : in) size.push_back(w->size);
    std::nth_element(size.begin(), size.begin() + static_cast<long>(size.size() / 2), size.end());
    l.size = size[size.size() / 2];
    std::sort(in.begin(), in.end(), [](const StyleWord* a, const StyleWord* b) { return a->x0 < b->x0; });
    if (std::none_of(in.begin(), in.end(), [](const StyleWord* w) { return w->style != 0; })) return;

    std::vector<std::pair<std::string, int>> tok;
    size_t next = 0;
    bool math = false;
    for (size_t a = 0; a <= l.text.size();) {
        size_t b = l.text.find(' ', a);
        if (b == std::string::npos) b = l.text.size();
        std::string t = l.text.substr(a, b - a);
        int s = 0;
        const bool dollar = std::count(t.begin(), t.end(), '$') % 2 != 0;
        if (!math && t.find('$') == std::string::npos && !t.empty())
            for (size_t k = next; k < std::min(in.size(), next + 5); ++k)
                if (in[k]->text == t || (t.size() >= 3 && in[k]->text.compare(0, t.size(), t) == 0)) { s = in[k]->style; next = k + 1; break; }
        math = math != dollar;
        tok.emplace_back(std::move(t), s);
        a = b + 1;
    }
    std::string out;
    int open = 0;
    for (size_t i = 0; i < tok.size(); ++i) {
        const int s = tok[i].second;
        if (open && s != open) { out += style_close(open); open = 0; }
        if (i) out += ' ';
        if (s && s != open) { out += style_open(s); open = s; }
        out += tok[i].first;
    }
    if (open) out += style_close(open);
    l.text = std::move(out);
}

}  // namespace binnocr
