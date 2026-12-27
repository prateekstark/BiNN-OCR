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

// The word with marks around letters that are smaller and stand higher or lower than the others: x<sub>max</sub>, 1<sup>st</sup>.
// `g`: its letters from left to right. Empty when there are none, or when the letters do not spell the word.
std::string mark_scripts(const std::vector<const PdfGlyph*>& g, const std::string& word) {
    if (g.size() < 2 || g.size() > 40) return "";
    std::string all;
    float size = 0;
    for (const auto* q : g) all += q->text, size = std::max(size, q->size);
    if (all != word) return "";
    std::vector<float> base;
    for (const auto* q : g) if (q->size > 0.9f * size) base.push_back(q->base);
    std::nth_element(base.begin(), base.begin() + static_cast<long>(base.size() / 2), base.end());
    const float line = base[base.size() / 2];
    if (g.front()->size <= 0.9f * size && base.size() < 2) return "";  // a footnote mark before a word is read elsewhere
    std::string out;
    int open = 0;
    bool any = false;
    for (const auto* q : g) {
        const float d = (line - q->base) / size;  // raised by this share of the letter size
        int s = 0;
        if (q->size < 0.86f * size && q->size > 0.4f * size && std::abs(d) < 0.75f) s = d > 0.16f ? kSup : d < -0.07f ? kSub : 0;
        if (open && s != open) out += style_close(open), open = 0;
        if (s && s != open) out += style_open(s), open = s, any = true;
        out += q->text;
    }
    if (open) out += style_close(open);
    return any ? out : "";
}

// Raised and lowered digits that are written with signs of their own need no mark.
bool own_sign(const std::string& t) { return t.size() >= 2 && (t.compare(0, 2, "\xC2\xB2") == 0 || t.compare(0, 2, "\xC2\xB3") == 0 || t.compare(0, 2, "\xC2\xB9") == 0 || t.compare(0, 2, "\xE2\x81") == 0 || t.compare(0, 2, "\xE2\x82") == 0); }

}  // namespace

std::vector<StyleWord> style_words(const GlyphPage& pg, std::vector<StyleWord> words) {
    std::vector<int> fs;
    for (const auto& f : pg.fonts) fs.push_back(font_style(f));
    std::vector<const PdfGlyph*> g;
    for (const auto& q : pg.glyphs) if (q.uni > 32 && std::abs(q.dir_y) < 0.1f) g.push_back(&q);
    std::sort(g.begin(), g.end(), [](const PdfGlyph* a, const PdfGlyph* b) { return a->base < b->base; });
    // Type 3 fonts may tell sizes in units of their own: then the height of the words stands for the size.
    std::vector<float> all;
    for (const auto* q : g) all.push_back(q->size);
    if (!all.empty()) std::nth_element(all.begin(), all.begin() + static_cast<long>(all.size() / 2), all.end());
    const bool unscaled = all.empty() || all[all.size() / 2] < 2.f;
    std::vector<float> base(words.size(), 0.f);
    for (size_t i = 0; i < words.size(); ++i) {
        auto& w = words[i];
        std::map<int, int> style;
        std::vector<float> size, bs;
        std::vector<const PdfGlyph*> letters;
        auto it = std::lower_bound(g.begin(), g.end(), w.y0, [](const PdfGlyph* a, float y) { return a->base < y; });
        for (; it != g.end() && (*it)->base <= w.y1 + 1.f; ++it) {
            const float cx = (*it)->x + 0.5f * (*it)->adv;
            if (cx < w.x0 - 0.3f || cx > w.x1 + 0.3f) continue;
            const size_t f = static_cast<size_t>((*it)->font);
            ++style[f < fs.size() ? fs[f] : 0];
            size.push_back((*it)->size);
            bs.push_back((*it)->base);
            letters.push_back(*it);
        }
        if (size.empty()) {  // letters without a known character
            if (unscaled) w.size = 0.7f * (w.y1 - w.y0);
            continue;
        }
        std::nth_element(size.begin(), size.begin() + static_cast<long>(size.size() / 2), size.end());
        std::nth_element(bs.begin(), bs.begin() + static_cast<long>(bs.size() / 2), bs.end());
        w.size = size[size.size() / 2];
        std::sort(letters.begin(), letters.end(), [](const PdfGlyph* a, const PdfGlyph* b) { return a->x < b->x; });
        if (unscaled) w.size = 0.7f * (w.y1 - w.y0);
        else w.scripts = mark_scripts(letters, w.text);
        base[i] = w.base = bs[bs.size() / 2];
        w.style = std::max_element(style.begin(), style.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first;
    }
    for (const auto& r : pg.rules) {
        const float w = r.x1 - r.x0, y = 0.5f * (r.y0 + r.y1);
        if (r.y1 - r.y0 > 2.6f || w < 3.f) continue;
        // The lower side of a frame around a link or a citation underlines nothing.
        auto post = [&](float x) { return std::any_of(pg.rules.begin(), pg.rules.end(), [&](const PdfRule& q) { return q.y1 - q.y0 > 4.f && q.x1 - q.x0 < 2.6f && std::abs(0.5f * (q.x0 + q.x1) - x) < 1.5f && std::abs(q.y1 - y) < 2.f; }); };
        if (post(r.x0) && post(r.x1)) continue;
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
    // Several words that the line writes as one, such as a letter and its index.
    auto joined = [&](size_t k, const std::string& t, size_t& end) {
        std::string all;
        float main = 0, base = 0;
        for (end = k; end < in.size() && all.size() < t.size(); ++end) {
            all += in[end]->text;
            if (in[end]->size > main) main = in[end]->size, base = in[end]->base;
        }
        if (end < k + 2 || all != t || main > 1.3f * l.size) return std::string();
        std::string out;
        bool any = false;
        for (size_t i = k; i < end; ++i) {
            const auto* w = in[i];
            const float d = (base - w->base) / main;
            const int s = !own_sign(w->text) && w->size < 0.86f * main && w->size > 0.4f * main && std::abs(d) < 0.75f ? (d > 0.16f ? kSup : d < -0.07f ? kSub : 0) : 0;
            any = any || s || !w->scripts.empty();
            out += s ? style_open(s) + w->text + style_close(s) : w->scripts.empty() ? w->text : w->scripts;
        }
        return any ? out : std::string();
    };
    bool parts = false;  // some word is small and off the line of the others
    for (const auto* w : in) parts = parts || (w->size < 0.86f * l.size && std::any_of(in.begin(), in.end(), [&](const StyleWord* o) { return o->size > w->size && std::abs(o->base - w->base) > 0.07f * o->size && std::abs(o->x1 - w->x0) < 0.3f * o->size; }));
    // The first letter of a chapter is large; the rest of its word is no script.
    auto scripts = [&](const StyleWord* w) { return !w->scripts.empty() && w->size < 1.3f * l.size; };
    if (std::none_of(in.begin(), in.end(), [&](const StyleWord* w) { return w->style != 0 || scripts(w); }) && !parts) return;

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
            for (size_t k = next; k < std::min(in.size(), next + 5); ++k) {
                const StyleWord& w = *in[k];
                if (w.text == t || (t.size() >= 3 && w.text.compare(0, t.size(), t) == 0)) {
                    s = w.style, next = k + 1;
                    if (w.text == t && scripts(&w)) t = w.scripts;
                    break;
                }
                if (!parts || t.compare(0, w.text.size(), w.text) != 0) continue;
                size_t end = 0;
                if (std::string q = joined(k, t, end); !q.empty()) { s = w.style, next = end, t = std::move(q); break; }
            }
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
