#include "emit/emitters.h"

#include "text/unicode.h"

#include <string_view>
#include <vector>
#include <cstring>
#include <algorithm>
#include <iterator>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace binnocr {

namespace {
const std::unordered_set<std::string>& lexicon() {
    static const std::unordered_set<std::string> lex = [] {
        const auto words = english_words();
        return std::unordered_set<std::string>(words.begin(), words.end());
    }();
    return lex;
}
bool alpha(char c) { return std::isalpha(static_cast<unsigned char>(c)) != 0; }
std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
}  // namespace

bool join_hyphen(std::string& out, const std::string& next) {
    if (out.size() < 2 || out.back() != '-' || next.empty() || out[out.size() - 2] == '-' || out[out.size() - 2] == ' ') return false;
    const unsigned char p = static_cast<unsigned char>(out[out.size() - 2]), n = static_cast<unsigned char>(next[0]);
    if (n == ' ' || n == '$' || n == '|') return false;
    // The hyphen in a web address belongs to it.
    if (const size_t w = out.find_last_of(" \n(<") + 1; out.find("://", w) != std::string::npos || out.compare(w, 4, "www.") == 0) return std::isalnum(n);
    if (std::isdigit(p) || std::isdigit(n) || std::isupper(n)) return std::isalnum(p) && std::isalnum(n);  // keep the hyphen
    if (!(std::islower(p) || p >= 0x80 || std::isupper(p)) || !(std::islower(n) || n >= 0x80)) return false;
    size_t a = out.size() - 1, b = 0;
    while (a > 0 && alpha(out[a - 1])) --a;
    while (b < next.size() && alpha(next[b])) ++b;
    const std::string l = lower(out.substr(a, out.size() - 1 - a)), r = lower(next.substr(0, b));
    const auto& lex = lexicon();
    const bool compound = a > 0 && out[a - 1] == '-';  // "state-of-the-" + "art"
    static const std::unordered_set<std::string> suffix = {"ability", "able", "ably", "less", "ness", "ment", "ments", "ship", "ship", "wise", "ward", "wards",
        "like", "ally", "ation", "ing", "ings", "ion", "ions", "ity", "ive", "ous", "ance", "ence", "ful", "fully", "tion", "tions", "ate", "ated", "ates", "ant", "ent", "ers", "est", "ism", "ist", "ize", "ized"};
    const bool keep = compound || (!suffix.count(r) && (!lex.count(l + r) && l.size() >= 3 && r.size() >= 3 && lex.count(l) && lex.count(r)));
    if (!keep) out.pop_back();
    return true;
}

namespace {
// 1: bullet, 2: number or letter with a dot or bracket, 0: neither.
int marker_kind(const std::string& t) {
    static const char* kBullets[] = {"\xE2\x80\xA2", "\xE2\x97\x8F", "\xE2\x97\x8B", "\xE2\x96\xAA", "\xE2\x96\xA0", "\xE2\x97\xA6", "\xE2\x9E\xA2", "\xE2\x9C\x93", "\xE2\x9C\x94", "\xE2\x80\xA3", "\xE2\x96\xBA", "\xE2\x97\x86",
                                     "\xEF\x82\xB7", "\xEF\x82\xA7", "\xEF\x83\xBC", "\xEF\x83\x98", "\xEF\x80\xAD", "\xC2\xB7"};
    for (const char* b : kBullets) if (t == b) return 1;
    std::string u = t;
    if (!u.empty() && u[0] == '(') u.erase(0, 1);
    if (u.size() < 2 || u.size() > 5 || (u.back() != '.' && u.back() != ')')) return 0;
    u.pop_back();
    const bool num = std::all_of(u.begin(), u.end(), [](unsigned char c) { return std::isdigit(c); }) && u.size() <= 3;
    const bool roman = u.find_first_not_of("ivxIVX") == std::string::npos;
    return num || roman || (u.size() == 1 && std::isalpha(static_cast<unsigned char>(u[0]))) ? 2 : 0;
}
}  // namespace

// Font size of most of the text; 0 when the sizes are not known.
static float body_size(const std::vector<const DocLine*>& lines) {
    std::map<int, size_t> chars;  // in tenths of a point
    for (const auto* l : lines) if (l->size > 0.f && l->role != "header" && l->role != "pagenum") chars[static_cast<int>(std::lround(l->size * 10))] += l->text.size();
    if (chars.empty()) return 0.f;
    return 0.1f * static_cast<float>(std::max_element(chars.begin(), chars.end(), [](const auto& a, const auto& b) { return a.second < b.second; })->first);
}

std::vector<int> attach_list_markers(std::vector<DocLine>& lines) {
    std::vector<int> into(lines.size(), -1);
    std::vector<const DocLine*> every;
    for (const auto& l : lines) every.push_back(&l);
    const float body = body_size(every);
    auto dash = [](const std::string& t) { return t == "-" || t == "\xE2\x80\x93" || t == "\xE2\x80\x94" || t == "\xE2\x88\x92"; };
    // A dash begins an item when it stands alone before its line, or when several lines begin so at one place.
    std::vector<float> dashed;
    for (const auto& l : lines) {
        const std::string t = styles_removed(l.text);
        if (const size_t sp = t.find(' '); sp != std::string::npos && sp + 1 < t.size() && dash(t.substr(0, sp))) dashed.push_back(l.x0);
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        DocLine& m = lines[i];
        const std::string t = styles_removed(m.text);
        if (const size_t sp = t.find(' '); sp != std::string::npos && sp + 1 < t.size()) {
            const bool line_dash = dash(t.substr(0, sp)) && std::count_if(dashed.begin(), dashed.end(), [&](float x) { return std::abs(x - m.x0) < 2.f; }) >= 2;
            if (line_dash && m.text.compare(0, sp, t, 0, sp) == 0) m.text.replace(0, sp, "\xE2\x80\xA2");
            if (marker_kind(t.substr(0, sp)) || line_dash) m.item = line_dash || marker_kind(t.substr(0, sp)) == 1, m.item_x = m.x0;
            continue;
        }
        // "2.1" and its heading, set apart by a wide space.
        const bool number = !t.empty() && t.size() <= 8 && (std::isdigit(static_cast<unsigned char>(t[0])) || (std::isupper(static_cast<unsigned char>(t[0])) && t.size() >= 2 && t[1] == '.')) &&
                            t.find_first_not_of("0123456789.", 1) == std::string::npos && t.find("..") == std::string::npos;
        if (number && m.role != "header" && m.role != "pagenum") {
            const float h = std::max(1.f, m.y1 - m.y0);
            const auto bold = [](const DocLine& l) { return l.text.size() > 4 && l.text[0] == '\x01' && ((l.text[1] - '0') & kBold); };
            int best = -1;
            for (size_t j = 0; j < lines.size(); ++j) {
                const DocLine& l = lines[j];
                if (j == i || into[j] >= 0 || l.x0 < m.x1 || l.x0 - m.x1 > 4 * h || std::abs(l.y0 + l.y1 - m.y0 - m.y1) > 0.5f * h || std::abs(l.y1 - l.y0 - h) > 0.25f * h) continue;
                const std::string u = styles_removed(l.text);
                const bool title = (l.role == "heading" || (bold(l) && bold(m)) || (bold(l) && l.text.find('\x02') == l.text.size() - 2) || (body > 0 && l.size > 1.12f * body && m.size > 1.12f * body)) && u.size() >= 3 && u.size() < 100 && (std::isupper(static_cast<unsigned char>(u[0])) || static_cast<unsigned char>(u[0]) >= 0x80);
                if (title && (best < 0 || l.x0 < lines[static_cast<size_t>(best)].x0)) best = static_cast<int>(j);
            }
            if (best >= 0) {
                DocLine& l = lines[static_cast<size_t>(best)];
                l.text.insert(l.text[0] == '\x01' ? 2 : 0, t + " ");
                l.x0 = m.x0;
                m.text.clear();
                into[i] = best;
                continue;
            }
        }
        const int kind = dash(t) || t == "o" ? 1 : marker_kind(t);
        if (!kind || m.role == "header" || m.role == "pagenum") continue;
        const float h = std::max(1.f, m.y1 - m.y0), cy = 0.5f * (m.y0 + m.y1);
        int best = -1;
        for (size_t j = 0; j < lines.size(); ++j) {
            const DocLine& l = lines[j];
            if (j == i || into[j] >= 0 || l.text.empty() || l.role == "header" || l.role == "pagenum" || l.x0 < m.x1 - 1.f || l.x0 - m.x1 > 5.f * std::max(h, l.y1 - l.y0)) continue;
            if (cy < l.y0 - 0.1f * h || cy > l.y1 + 0.1f * h || marker_kind(styles_removed(l.text))) continue;
            if (best < 0 || l.x0 < lines[static_cast<size_t>(best)].x0) best = static_cast<int>(j);
        }
        if (best < 0) continue;
        DocLine& l = lines[static_cast<size_t>(best)];
        l.text = (kind == 1 ? std::string("\xE2\x80\xA2") : t) + " " + l.text;
        l.x0 = m.x0;
        l.item = true, l.item_x = m.x0;
        m.text.clear();
        into[i] = best;
    }
    return into;
}

namespace {
// Second opinion on a paragraph break that was found from the line positions alone. `b` follows `a` in reading order.
bool continues(const DocLine& a, const DocLine& b) {
    if (a.page_idx != b.page_idx || a.role != b.role || a.text.rfind("$$", 0) == 0 || b.text.rfind("$$", 0) == 0) return false;
    const std::string s = styles_removed(a.text), t = styles_removed(b.text);
    if (s.empty() || t.empty()) return false;
    const float ha = std::max(1.f, a.y1 - a.y0), hb = std::max(1.f, b.y1 - b.y0), h = std::max(ha, hb);
    const float gap = b.y0 - a.y1, overlap = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
    const bool same_size = a.size > 0.f && b.size > 0.f ? std::abs(a.size - b.size) < 0.6f : std::min(ha, hb) > 0.75f * h;
    if (!same_size) return false;
    const bool below = b.y0 > a.y0 + 0.5f * ha && gap < 0.9f * h && overlap > 0.f;
    const unsigned char first = static_cast<unsigned char>(t[0]);
    if (a.role == "heading") {
        // The lines of one heading share the size and the spacing; a number starts a new heading.
        return below && gap < 0.6f * h && !std::isdigit(first) && !std::strchr(".:;!?", s.back());
    }
    if (a.role != "text") return false;
    if (s.size() < 3 || std::strchr(".:;!?", s.back()) || !std::islower(first)) return false;
    if (t.size() > 1 && (t[1] == ')' || t[1] == '.')) return false;  // a), b.
    const bool next_column = b.y0 < a.y0 && b.x0 > a.x1 - 0.5f * h;
    return below || next_column;
}

bool one_heading(const DocLine& a, const DocLine& b) {
    if (a.page_idx != b.page_idx) return false;
    const std::string s = styles_removed(a.text), t = styles_removed(b.text);
    if (s.size() < 3 || t.size() < 3 || std::strchr(".:;!?", s.back()) || std::isdigit(static_cast<unsigned char>(t[0]))) return false;
    const float ha = std::max(1.f, a.y1 - a.y0), hb = std::max(1.f, b.y1 - b.y0), h = std::max(ha, hb), gap = b.y0 - a.y1;
    if (std::min(ha, hb) < 0.85f * h || (a.size > 0.f && b.size > 0.f && std::abs(a.size - b.size) > 0.6f)) return false;
    if (b.y0 < a.y0 + 0.5f * ha || gap > 0.6f * h) return false;
    const bool aligned = std::abs(a.x0 - b.x0) < 0.6f * h || std::abs(a.x0 + a.x1 - b.x0 - b.x1) < 1.2f * h;
    if (!aligned) return false;
    auto capitals = [](const std::string& x) {
        int up = 0;
        for (unsigned char c : x) { if (std::islower(c)) return false; up += std::isupper(c) != 0; }
        return up >= 5;
    };
    if (capitals(s) && capitals(t)) return true;
    if (std::islower(static_cast<unsigned char>(t[0]))) return true;
    static const char* open_end[] = {" of", " the", " and", " for", " in", " to", " a", " an", " on", " with", " de", " la", " et", " und", ",", " -"};
    for (const char* e : open_end) if (const size_t n = std::strlen(e); s.size() > n && s.compare(s.size() - n, n, e) == 0) return true;
    return false;
}
}  // namespace

// "Figure 3. ..." ends here: the next line stands further off than lines of one paragraph do, or begins a wider block.
static bool caption_ends(const std::vector<DocLine>& block, const DocLine& next) {
    if (block.empty() || block.size() > 6) return false;
    const std::string t = styles_removed(block[0].text);
    size_t n = 0;
    for (const char* w : {"Figure ", "Fig. ", "FIGURE ", "FIG. ", "Table ", "TABLE ", "Exhibit ", "Chart "}) if (t.compare(0, std::strlen(w), w) == 0) n = std::strlen(w);
    if (!n || n >= t.size() || !std::isalnum(static_cast<unsigned char>(t[n]))) return false;
    size_t e = n;
    while (e < t.size() && (std::isalnum(static_cast<unsigned char>(t[e])) || t[e] == '-' || (t[e] == '.' && e + 1 < t.size() && std::isdigit(static_cast<unsigned char>(t[e + 1]))))) ++e;
    if (e - n > 6 || e >= t.size() || (t[e] != '.' && t[e] != ':')) return false;  // "Table 2 shows ..." is a sentence
    const DocLine& last = block.back();
    const float h = std::max(1.f, std::min(last.y1 - last.y0, next.y1 - next.y0)), gap = next.y0 - last.y1;
    const float usual = block.size() > 1 ? block[1].y0 - block[0].y1 : 0.35f * h;
    if (gap > std::max(0.8f * h, usual + 0.4f * h)) return true;
    return gap > usual + 0.15f * h && next.x0 < last.x0 - 2 * h && next.x1 > last.x1 + 2 * h;
}

// Lists of references: every entry begins at the edge, its further lines are set in. The line finder takes the set-in lines for
// new paragraphs or runs all entries together; here every entry becomes one paragraph.
static void part_references(Document& doc) {
    for (size_t from = 0; from < doc.blocks.size(); ++from) {
        size_t to = from;
        auto plain = [&](const DocBlock& b) { return b.role == "text" && !b.lines.empty() && b.lines[0].item_x < 0 && b.lines[0].page_idx == doc.blocks[from].lines[0].page_idx && b.lines[0].text.compare(0, 2, "$$") != 0; };
        while (to < doc.blocks.size() && !doc.blocks[from].lines.empty() && plain(doc.blocks[to])) ++to;
        if (to == from) continue;
        std::vector<DocLine> all;
        std::vector<char> begin;
        for (size_t i = from; i < to; ++i) for (size_t k = 0; k < doc.blocks[i].lines.size(); ++k) all.push_back(doc.blocks[i].lines[k]), begin.push_back(k == 0);
        bool changed = false, before = false;  // before: the column before was such a list
        for (size_t a = 0, b; a < all.size(); a = b) {
            for (b = a + 1; b < all.size() && all[b].y0 > all[b - 1].y0 + 0.3f * (all[b - 1].y1 - all[b - 1].y0) && all[b].x0 < all[b - 1].x1 && all[b].x1 > all[b - 1].x0;) ++b;
            const size_t n = b - a;
            std::vector<float> hs, in;
            float x0 = 1e9f;
            for (size_t i = a; i < b; ++i) hs.push_back(all[i].y1 - all[i].y0), x0 = std::min(x0, all[i].x0);
            std::nth_element(hs.begin(), hs.begin() + static_cast<long>(n / 2), hs.end());
            const float h = std::max(1.f, hs[n / 2]);
            for (size_t i = a; i < b; ++i) if (all[i].x0 > x0 + 0.6f * h) in.push_back(all[i].x0);
            size_t edge = 0, set_in = 0, after_end = 0, starts = 0;
            float mid = 0;
            if (!in.empty()) { std::nth_element(in.begin(), in.begin() + static_cast<long>(in.size() / 2), in.end()); mid = in[in.size() / 2]; }
            auto at_edge = [&](size_t i) { return all[i].x0 < x0 + 0.4f * h; };
            for (size_t i = a; i < b; ++i) {
                if (at_edge(i)) {
                    ++edge;
                    const std::string t = styles_removed(all[i].text);
                    const unsigned char c = t.empty() ? 0 : static_cast<unsigned char>(t[0]);
                    starts += std::isupper(c) || std::isdigit(c) || c == '[' || c == '(' || c >= 0x80;
                    if (i > a) { const std::string p = styles_removed(all[i - 1].text); after_end += !p.empty() && (std::strchr(".)];/", p.back()) || std::isdigit(static_cast<unsigned char>(p.back()))); }
                } else set_in += std::abs(all[i].x0 - mid) < 0.6f * h;
            }
            const bool list = n >= 6 && edge >= 3 && set_in * 4 >= n && (edge + set_in) * 10 >= n * 9 && mid - x0 < 5 * h && starts * 100 >= edge * 85 && after_end * 100 >= (edge - 1) * 85;
            if (list) {
                for (size_t i = a; i < b; ++i) begin[i] = at_edge(i);
                if (!at_edge(a)) begin[a] = !before;  // an entry that began in the column before
                changed = true;
            }
            before = list;
        }
        if (changed) {
            std::vector<DocBlock> made;
            const DocBlock like = [&] { DocBlock b; b.role = "text", b.page_idx = doc.blocks[from].page_idx; return b; }();
            for (size_t i = 0; i < all.size(); ++i) {
                if (begin[i] || made.empty()) made.push_back(like);
                made.back().lines.push_back(std::move(all[i]));
            }
            doc.blocks.erase(doc.blocks.begin() + static_cast<long>(from), doc.blocks.begin() + static_cast<long>(to));
            doc.blocks.insert(doc.blocks.begin() + static_cast<long>(from), std::make_move_iterator(made.begin()), std::make_move_iterator(made.end()));
            to = from + made.size();
        }
        from = to - 1;
    }
}

// A line that stands under the text of a list item, not under its marker, and goes on where the line above has not ended.
static bool item_goes_on(const std::vector<DocLine>& block, const DocLine& next) {
    if (block.empty() || block[0].item_x < 0 || next.item_x >= 0 || next.role != "text" || next.page_idx != block[0].page_idx) return false;
    const DocLine& last = block.back();
    const std::string s = styles_removed(last.text);
    const float h = std::max(1.f, last.y1 - last.y0), gap = next.y0 - last.y1;
    if (s.empty() || std::strchr(".:;!?", s.back()) || gap < -0.4f * h || gap > 0.6f * h || std::abs(next.y1 - next.y0 - h) > 0.3f * h) return false;
    return next.x0 > block[0].item_x + 0.5f * h && (block.size() == 1 || std::abs(next.x0 - last.x0) < 0.5f * h) && next.x0 < block[0].item_x + 6 * h;
}

Document assemble_document(const std::vector<DocLine>& lines, const std::vector<FlowLink>& links,
                           int num_pages) {
    Document doc;
    doc.num_pages = num_pages;
    if (lines.empty()) return doc;

    std::unordered_map<std::string, size_t> id_to_idx;
    for (size_t i = 0; i < lines.size(); ++i) id_to_idx[lines[i].id] = i;

    std::unordered_map<size_t, std::pair<size_t, std::string>> succ;
    std::vector<bool> has_pred(lines.size(), false);
    for (const auto& l : links) {
        auto it1 = id_to_idx.find(l.from_id);
        auto it2 = id_to_idx.find(l.to_id);
        if (it1 == id_to_idx.end() || it2 == id_to_idx.end()) continue;
        succ[it1->second] = {it2->second, l.relation};
        has_pred[it2->second] = true;
    }

    // Walk every chain starting from nodes with no predecessor (ignoring header/pagenum furniture)
    std::vector<bool> visited(lines.size(), false);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (visited[i] || has_pred[i]) continue;
        const auto& role = lines[i].role;
        if (role == "header" || role == "pagenum") {
            visited[i] = true;
            continue;
        }
        size_t cur = i;
        DocBlock blk;
        blk.role = lines[cur].role;
        blk.page_idx = lines[cur].page_idx;
        while (!visited[cur]) {
            visited[cur] = true;
            blk.lines.push_back(lines[cur]);
            auto it = succ.find(cur);
            if (it == succ.end()) break;
            const size_t nxt = it->second.first;
            const std::string& rel = it->second.second;
            const bool joined = rel == "same" || continues(lines[cur], lines[nxt]) || item_goes_on(blk.lines, lines[nxt]);
            // Clearly larger type ends with its line: a heading above its paragraph.
            const float s0 = lines[cur].size, s1 = lines[nxt].size;
            const bool larger = s0 > 0 && s1 > 0 && s0 > 1.12f * s1 && blk.lines.size() <= 3 && lines[nxt].y0 > lines[cur].y0 + 0.5f * (lines[cur].y1 - lines[cur].y0) && lines[nxt].text.size() > 30;
            if (!joined || larger || lines[nxt].item || caption_ends(blk.lines, lines[nxt])) {
                doc.blocks.push_back(std::move(blk));
                blk = DocBlock{};
                blk.role = lines[nxt].role;
                blk.page_idx = lines[nxt].page_idx;
            }
            cur = nxt;
        }
        if (!blk.lines.empty()) doc.blocks.push_back(std::move(blk));
    }
    part_references(doc);
    // Short lines in larger type: a heading when they are much larger, or when they carry a section number or a usual name.
    {
        std::vector<const DocLine*> every;
        for (const auto& l : lines) every.push_back(&l);
        const float body = body_size(every);
        static const std::unordered_set<std::string> usual = {"abstract", "introduction", "references", "bibliography", "conclusion", "conclusions", "discussion", "results", "methods", "appendix", "acknowledgements", "acknowledgments", "summary", "contents", "background"};
        for (auto& b : doc.blocks) {
            if (body <= 0 || b.role != "text" || b.lines.empty() || b.lines.size() > 3 || b.lines[0].item) continue;
            float least = 1e9f;
            for (const auto& l : b.lines) least = std::min(least, l.size);
            const std::string t = styles_removed(b.joined_text());
            if (least < 1.12f * body || t.size() < 4 || t.size() > 95 || t.find('$') != std::string::npos || std::strchr(".,;:", t.back()) || t.find('@') != std::string::npos) continue;
            const auto words = 1 + std::count(t.begin(), t.end(), ' ');
            const size_t letters = static_cast<size_t>(std::count_if(t.begin(), t.end(), [](unsigned char c) { return std::isalpha(c) || c >= 0x80; }));
            const size_t sp = t.find(' ');
            const bool numbered = std::isdigit(static_cast<unsigned char>(t[0])) && sp != std::string::npos && sp <= 6 && t.find_first_not_of("0123456789.") == sp && sp + 1 < t.size() && std::isupper(static_cast<unsigned char>(t[sp + 1]));
            const bool starts = std::isupper(static_cast<unsigned char>(t[0])) || static_cast<unsigned char>(t[0]) >= 0x80;
            if (letters * 10 < t.size() * 6 || words > 16) continue;
            if (numbered || (starts && (least > 1.3f * body || usual.count(lower(t))))) b.role = "heading";
        }
    }
    // An item of a list is no heading, however large it is set.
    for (auto& b : doc.blocks) if (b.role == "heading" && !b.lines.empty() && b.lines[0].item) b.role = "text";
    // A short paragraph set entirely in bold is a heading, unless most of the page is bold.
    size_t bold = 0;
    auto all_bold = [](const DocBlock& b) {
        for (const auto& l : b.lines) {
            const std::string t = scripts_removed(l.text);
            if (t.size() < 5 || t[0] != '\x01' || !((t[1] - '0') & kBold) || t[t.size() - 2] != '\x02' || t.find('\x02') != t.size() - 2) return false;
        }
        return !b.lines.empty();
    };
    for (const auto& b : doc.blocks) bold += all_bold(b);
    if (bold * 2 <= doc.blocks.size())
        for (auto& b : doc.blocks) {
            if (b.role != "text" || b.lines.size() > 2 || b.lines[0].item || !all_bold(b)) continue;
            const std::string t = styles_removed(b.joined_text());
            const auto words = 1 + std::count(t.begin(), t.end(), ' ');
            const bool caption = t.rfind("Table", 0) == 0 || t.rfind("Fig", 0) == 0;
            if (words <= 14 && t.size() >= 4 && !caption && !std::strchr(".,;", t.back()) && std::any_of(t.begin(), t.end(), [](unsigned char c) { return std::isalpha(c) || c >= 0x80; })) b.role = "heading";
        }
    // Bold lines that make up one heading: set tight, and either all in capitals or clearly not finished.
    for (size_t i = 0; i + 1 < doc.blocks.size();) {
        auto &a = doc.blocks[i], &b = doc.blocks[i + 1];
        if (a.role != "heading" || b.role != "heading" || a.lines.empty() || b.lines.empty() || a.lines.size() + b.lines.size() > 4 || !one_heading(a.lines.back(), b.lines.front())) { ++i; continue; }
        for (auto& l : b.lines) a.lines.push_back(std::move(l));
        doc.blocks.erase(doc.blocks.begin() + static_cast<long>(i) + 1);
    }
    return doc;
}

void add_page_furniture(Document& page, const std::vector<DocLine>& lines) {
    std::vector<DocBlock> top, bottom;
    for (const auto& l : lines) {
        if ((l.role != "header" && l.role != "pagenum") || l.text.empty()) continue;
        DocBlock b;
        b.role = l.role;
        b.page_idx = l.page_idx;
        b.lines.push_back(l);
        (l.role == "header" ? top : bottom).push_back(std::move(b));
    }
    auto by_position = [](const DocBlock& a, const DocBlock& b) {
        const DocLine &p = a.lines[0], &q = b.lines[0];
        return std::abs(p.y0 - q.y0) > 0.5f * (p.y1 - p.y0) ? p.y0 < q.y0 : p.x0 < q.x0;
    };
    std::stable_sort(top.begin(), top.end(), by_position);
    std::stable_sort(bottom.begin(), bottom.end(), by_position);
    page.blocks.insert(page.blocks.begin(), std::make_move_iterator(top.begin()), std::make_move_iterator(top.end()));
    page.blocks.insert(page.blocks.end(), std::make_move_iterator(bottom.begin()), std::make_move_iterator(bottom.end()));
}

namespace {
template <class F>
std::string map_styles(const std::string& t, F&& mark) {
    std::string out;
    out.reserve(t.size() + 16);
    for (size_t i = 0; i < t.size(); ++i) {
        if ((t[i] == '\x01' || t[i] == '\x02') && i + 1 < t.size()) { out += mark(t[i] == '\x01', t[i + 1] - '0'); ++i; }
        else out.push_back(t[i]);
    }
    return out;
}
}  // namespace

std::string styles_removed(const std::string& t) { return map_styles(t, [](bool, int) { return ""; }); }

std::string scripts_removed(const std::string& t) {
    return map_styles(t, [](bool open, int s) { return s & (kSup | kSub) ? std::string() : std::string{open ? '\x01' : '\x02', static_cast<char>('0' + s)}; });
}

std::string styles_to_markdown(const std::string& t, int drop) {
    return map_styles(t, [&](bool open, int s) {
        s &= ~drop;
        std::string m;
        if (open) {
            if (s & kUnderline) m += "<u>";
            if (s & kStrike) m += "~~";
            if (s & kBold) m += "**";
            if (s & kItalic) m += "*";
            if (s & kSup) m += "<sup>";
            if (s & kSub) m += "<sub>";
        } else {
            if (s & kSub) m += "</sub>";
            if (s & kSup) m += "</sup>";
            if (s & kItalic) m += "*";
            if (s & kBold) m += "**";
            if (s & kStrike) m += "~~";
            if (s & kUnderline) m += "</u>";
        }
        return m;
    });
}

std::string styles_to_latex(const std::string& t) {
    return map_styles(t, [](bool open, int s) {
        std::string m;
        if (s & kUnderline) m += open ? "\\uline{" : "}";
        if (s & kStrike) m += open ? "\\sout{" : "}";
        if (s & kBold) m += open ? "\\textbf{" : "}";
        if (s & kItalic) m += open ? "\\textit{" : "}";
        if (s & kSup) m += open ? "\\textsuperscript{" : "}";
        if (s & kSub) m += open ? "\\textsubscript{" : "}";
        return m;
    });
}

std::string escape_latex(std::string_view utf8) {
    std::string out;
    out.reserve(utf8.size() + 16);
    for (char ch : utf8) {
        switch (ch) {
            case '\\': out += "\\textbackslash{}"; break;
            case '{':  out += "\\{"; break;
            case '}':  out += "\\}"; break;
            case '$':  out += "\\$"; break;
            case '&':  out += "\\&"; break;
            case '%':  out += "\\%"; break;
            case '#':  out += "\\#"; break;
            case '_':  out += "\\_"; break;
            case '^':  out += "\\textasciicircum{}"; break;
            case '~':  out += "\\textasciitilde{}"; break;
            default:   if (static_cast<unsigned char>(ch) >= 0x20 || ch == '\x01' || ch == '\x02' || ch == '\n') out.push_back(ch); break;
        }
    }
    return out;
}

namespace {
// Commands of amsmath and amssymb that take arguments; anything else that is unknown would stop the compiler.
bool known_math_command(const std::string& c) {
    static const std::unordered_set<std::string> k = [] {
        std::unordered_set<std::string> v;
        std::istringstream in(
            "frac dfrac tfrac cfrac sqrt left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr begin end text mathrm mathbf mathit mathsf mathtt mathcal "
            "mathbb mathfrak mathscr boldsymbol pmb operatorname overline underline overbrace underbrace overset underset stackrel substack binom dbinom tbinom hat widehat tilde widetilde "
            "bar vec dot ddot acute grave breve check mathring sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh coth log ln lg exp det dim ker hom arg deg gcd inf sup min max lim "
            "liminf limsup Pr sum prod coprod int iint iiint oint bigcup bigcap bigoplus bigotimes bigsqcup bigvee bigwedge biguplus bigodot limits nolimits displaystyle textstyle scriptstyle "
            "scriptscriptstyle alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa varkappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi chi "
            "psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega times div cdot cdots ldots dots dotsc dotsb dotsm vdots ddots pm mp ast star circ bullet cap cup uplus sqcap sqcup vee "
            "wedge setminus smallsetminus oplus ominus otimes oslash odot dagger ddagger amalg leq le geq ge neq ne ll gg equiv sim simeq approx cong propto subset supset subseteq supseteq subsetneq "
            "supsetneq in ni notin prec succ preceq succeq vdash dashv models perp mid nmid parallel nparallel leqslant geqslant lesssim gtrsim leqq geqq doteq asymp bowtie smile frown to "
            "leftarrow rightarrow leftrightarrow Leftarrow Rightarrow Leftrightarrow longleftarrow longrightarrow longleftrightarrow Longleftarrow Longrightarrow Longleftrightarrow mapsto "
            "longmapsto hookrightarrow hookleftarrow uparrow downarrow updownarrow Uparrow Downarrow nearrow searrow swarrow nwarrow rightharpoonup rightharpoondown leftharpoonup rightleftharpoons "
            "xrightarrow xleftarrow iff implies forall exists nexists neg lnot land lor emptyset varnothing infty partial nabla hbar hslash ell wp Re Im aleph angle measuredangle triangle "
            "triangleleft triangleright trianglelefteq trianglerighteq bigtriangleup bigtriangledown square Box blacksquare Diamond diamond lozenge clubsuit spadesuit heartsuit diamondsuit flat natural sharp prime backprime top bot "
            "therefore because langle rangle lfloor rfloor lceil rceil lvert rvert lVert rVert vert Vert lbrace rbrace lbrack rbrack backslash colon quad qquad thinspace enspace enskip not bmod pmod mod pod "
            "imath jmath tag notag nonumber phantom hphantom vphantom hline cline rm bf it cal sf tt boldmath mathop mathbin mathrel mathord mathopen mathclose surd S P dag ddag copyright pounds "
            "overrightarrow overleftarrow overleftrightarrow underrightarrow ltimes rtimes boxplus boxtimes boxminus boxdot circledast lhd rhd unlhd unrhd multimap Subset Supset vDash Vdash Vvdash "
            "eqsim gtrless lessgtr lessapprox gtrapprox twoheadrightarrow rightsquigarrow leadsto upharpoonright restriction complement eth mho Finv Game beth gimel daleth digamma textrm textbf textit textsf texttt mbox hbox hspace hfill arrowvert smash "
            "coloneqq iddots lnsim gnsim nleq ngeq nless ngtr nsubseteq nsupseteq subseteqq supseteqq sqsubset sqsupset sqsubseteq sqsupseteq varinjlim varprojlim injlim projlim intop genfrac");
        for (std::string w; in >> w;) v.insert(w);
        return v;
    }();
    return k.count(c) > 0;
}

// A formula that compiles, or an empty string when it cannot be repaired.
std::string safe_math(const std::string& m, bool display) {
    static const std::unordered_map<std::string, std::string> kSame = {
        {"Bbb", "mathbb"}, {"bold", "mathbf"}, {"frak", "mathfrak"}, {"mit", "mathit"}, {"Tilde", "widetilde"}, {"Bar", "bar"}, {"dotso", "dots"}, {"hdots", "ldots"}, {"textnormal", "text"},
        {"triangleq", "stackrel{\\triangle}{=}"}, {"real", "Re"}, {"Vec", "vec"}, {"Hat", "hat"}, {"cdotp", "cdot"}, {"slash", "/"}, {"land", "wedge"}, {"lor", "vee"}, {"bfseries", "bf"}, {"scr", "mathcal"}};
    std::string o;
    int depth = 0;
    std::vector<std::string> env;
    std::vector<int> left;   // brace depth at each open \left
    std::vector<int> env_depth;
    for (size_t i = 0; i < m.size();) {
        const char c = m[i];
        if (c == '\\' && i + 1 < m.size()) {
            size_t j = i + 1;
            while (j < m.size() && std::isalpha(static_cast<unsigned char>(m[j]))) ++j;
            if (j == i + 1) {  // a sign: \{ \, \\ and so on
                if (m[j] == '\\' && env.empty()) { o += "\\ "; i += 2; continue; }  // a line break needs an environment
                if (!std::strchr("{}\\,;:!|&%$#_ >", m[j])) { ++i; continue; }
                o.append(m, i, 2);
                i += 2;
                continue;
            }
            std::string name = m.substr(i + 1, j - i - 1);
            i = j;
            if (name == "begin" || name == "end") {
                const size_t e = m.find('}', i);
                if (i >= m.size() || m[i] != '{' || e == std::string::npos) return "";
                const std::string en = m.substr(i + 1, e - i - 1);
                static const std::unordered_set<std::string> kEnv = {"array", "matrix", "pmatrix", "bmatrix", "vmatrix", "Vmatrix", "Bmatrix", "smallmatrix", "cases", "aligned", "gathered", "split", "alignedat"};
                if (!kEnv.count(en)) return "";
                if (name == "begin") env.push_back(en), env_depth.push_back(depth);
                else {
                    if (env.empty() || env.back() != en || env_depth.back() != depth) return "";
                    env.pop_back(), env_depth.pop_back();
                }
                o += "\\" + name + "{" + en + "}";
                i = e + 1;
                continue;
            }
            if (name == "left" || name == "right") {
                while (i < m.size() && m[i] == ' ') ++i;
                if (i >= m.size()) return "";
                if (name == "left") left.push_back(depth);
                else {
                    if (left.empty() || left.back() != depth) return "";
                    left.pop_back();
                }
                // A delimiter must follow.
                std::string d;
                if (m[i] == '\\') {
                    size_t k = i + 1;
                    while (k < m.size() && std::isalpha(static_cast<unsigned char>(m[k]))) ++k;
                    if (k == i + 1) ++k;
                    d = m.substr(i, k - i);
                    static const std::unordered_set<std::string> kDel = {"\\{", "\\}", "\\|", "\\langle", "\\rangle", "\\lfloor", "\\rfloor", "\\lceil", "\\rceil", "\\vert", "\\Vert", "\\lvert", "\\rvert", "\\lVert", "\\rVert", "\\lbrace", "\\rbrace", "\\lbrack", "\\rbrack", "\\uparrow", "\\downarrow", "\\backslash"};
                    if (kDel.count(d)) i = k; else d = ".";
                } else if (std::strchr("()[]|/.<>", m[i])) d = m.substr(i++, 1);
                else d = ".";
                o += "\\" + name + d;
                if (std::isalpha(static_cast<unsigned char>(d.back()))) o += ' ';
                continue;
            }
            if (const auto it = kSame.find(name); it != kSame.end()) name = it->second;
            if (name == "/") { o += "/"; continue; }
            if (!known_math_command(name.substr(0, name.find('{')))) { o += "\\mathrm{" + name.substr(0, name.find('{')) + "}"; continue; }
            if (name == "tag" && !display) name = "text";
            o += "\\" + name;
            if (std::isalpha(static_cast<unsigned char>(name.back()))) o += ' ';
            continue;
        }
        if (c == '{') ++depth;
        if (c == '}' && --depth < 0) return "";
        if (c == '&' && env.empty()) { ++i; continue; }
        if (c == '$' || c == '#' || c == '%') { o += '\\'; o += c; ++i; continue; }
        if (static_cast<unsigned char>(c) < 0x20) { o += ' '; ++i; continue; }
        if ((c == '^' || c == '_')) {
            // Two scripts of one kind in a row, or a script without content, are errors.
            size_t k = i + 1;
            while (k < m.size() && m[k] == ' ') ++k;
            if (k >= m.size() || m[k] == '}' || m[k] == '&' || m[k] == '^' || m[k] == '_') { ++i; continue; }
        }
        o += c;
        ++i;
    }
    if (depth || !env.empty() || !left.empty()) return "";
    return o;
}

// Gives every array as many columns as its longest row, and keeps "[" after a line break from being read as an option.
std::string fix_arrays(std::string m) {
    static const std::string kB = "\\begin{array}", kE = "\\end{array}";
    for (size_t at = 0; (at = m.find(kB, at)) != std::string::npos; at += kB.size()) {
        size_t i = at + kB.size();
        while (i < m.size() && m[i] == ' ') ++i;
        std::string spec;
        size_t body = i;
        if (i < m.size() && m[i] == '{') {
            const size_t e = m.find('}', i);
            const std::string in = e == std::string::npos ? "" : m.substr(i + 1, e - i - 1);
            if (!in.empty() && in.find_first_not_of("lcr| ") == std::string::npos) spec = in, body = e + 1;
        }
        int depth = 0, cols = 1, most = 1, nest = 0;
        for (size_t k = body; k < m.size(); ++k) {
            if (m.compare(k, 7, "\\begin{") == 0) { ++nest; k += 6; ++depth; continue; }
            if (m.compare(k, 5, "\\end{") == 0) { if (nest-- == 0) break; k += 4; ++depth; continue; }
            if (m[k] == '\\') { if (k + 1 < m.size() && m[k + 1] == '\\' && !depth && !nest) cols = 1; ++k; continue; }
            if (m[k] == '{') ++depth;
            if (m[k] == '}') --depth;
            if (m[k] == '&' && !nest && depth <= 0) most = std::max(most, ++cols);
        }
        int have = static_cast<int>(std::count_if(spec.begin(), spec.end(), [](char c) { return c == 'l' || c == 'c' || c == 'r'; }));
        for (; have < most; ++have) spec += have ? spec[spec.find_last_of("lcr")] : 'c';
        m.replace(i, body - i, "{" + spec + "}");
    }
    for (size_t p = 0; (p = m.find("\\\\", p)) != std::string::npos; p += 2) {
        size_t k = p + 2;
        while (k < m.size() && m[k] == ' ') ++k;
        if (k < m.size() && (m[k] == '[' || m[k] == '*')) m.insert(k, "{}");
    }
    return m;
}

// Double scripts ("x^a^b", "x''^2") stop the compiler: the base is closed first.
std::string close_scripts(const std::string& m) {
    std::string o;
    struct State { bool sup = false, sub = false; };
    std::vector<State> st(1);
    for (size_t i = 0; i < m.size();) {
        const char c = m[i];
        auto group_end = [&](size_t k) {  // end of one argument
            while (k < m.size() && m[k] == ' ') ++k;
            if (k >= m.size()) return k;
            if (m[k] == '\\') { ++k; if (k < m.size() && std::isalpha(static_cast<unsigned char>(m[k]))) { while (k < m.size() && std::isalpha(static_cast<unsigned char>(m[k]))) ++k; } else ++k; return std::min(k, m.size()); }
            if (m[k] != '{') { ++k; while (k < m.size() && (static_cast<unsigned char>(m[k]) & 0xC0) == 0x80) ++k; return k; }
            int d = 0;
            for (; k < m.size(); ++k) {
                if (m[k] == '\\') { ++k; continue; }
                if (m[k] == '{') ++d;
                if (m[k] == '}' && --d == 0) return k + 1;
            }
            return k;
        };
        if (c == '^' || c == '_') {
            bool& used = c == '^' ? st.back().sup : st.back().sub;
            if (used) { o += "{}"; st.back() = State{}; }
            (c == '^' ? st.back().sup : st.back().sub) = true;
            size_t k = i + 1;
            while (k < m.size() && m[k] == ' ') ++k;
            const size_t e = group_end(k);
            std::string arg = m.substr(k, e - k);
            o += c;
            if (!arg.empty() && arg[0] == '{') o += "{" + close_scripts(arg.substr(1, arg.size() - 2)) + "}";
            else o += "{" + arg + (arg == "\\frac" || arg == "\\sqrt" || arg == "\\mathrm" || arg == "\\text" || arg == "\\mathbf" ? "{}{}" : "") + "}";
            i = e;
            continue;
        }
        if (c == '\'') { if (st.back().sup) { o += "{}"; st.back() = State{}; } st.back().sup = true; o += c; ++i; while (i < m.size() && m[i] == '\'') o += m[i++]; continue; }
        if (c == '{') { o += c; st.back() = State{}; st.push_back({}); ++i; continue; }
        if (c == '}') { o += c; if (st.size() > 1) st.pop_back(); ++i; continue; }
        if (c != ' ') st.back() = State{};
        if (c == '\\' && i + 1 < m.size()) { o += c; o += m[i + 1]; i += 2; continue; }
        o += c;
        ++i;
    }
    return o;
}

// Text with $...$ and $$...$$ formulas. A lone dollar sign, as in prices, is text.
std::string latex_text(const std::string& t, bool block = false) {
    std::string o;
    size_t i = 0;
    while (i < t.size()) {
        const size_t a = t.find('$', i);
        if (a == std::string::npos) break;
        const bool disp = a + 1 < t.size() && t[a + 1] == '$';
        const size_t from = a + (disp ? 2 : 1);
        const size_t b = t.find(disp ? "$$" : "$", from);
        const std::string m = b == std::string::npos ? "" : t.substr(from, b - from);
        const bool math = !m.empty() && (disp || (m.front() != ' ' && m.back() != ' ' && m.find_first_of("\x01\x02") == std::string::npos &&
                          (m.find_first_of("\\^_=<>+") != std::string::npos || (m.size() <= 3 && std::isalpha(static_cast<unsigned char>(m[0]))))));
        o += escape_latex(std::string_view(t).substr(i, a - i));
        if (!math) { o += "\\$"; i = a + 1; continue; }
        const std::string s = safe_math(m, disp);
        if (s.empty()) o += "\\texttt{" + escape_latex(m) + "}";
        else if (block && disp && o.empty() && b + 2 >= t.size()) o += "\\[" + fix_arrays(close_scripts(s)) + "\\]";
        else o += "$" + fix_arrays(close_scripts(safe_math(m, false))) + "$";
        i = b + (disp ? 2 : 1);
    }
    return o + escape_latex(std::string_view(t).substr(i));
}
}  // namespace

std::string emit_latex(const Document& doc) {
    // Detect dominant language for font selection
    std::unordered_map<std::string, size_t> lang_cnt;
    for (const auto& b : doc.blocks)
        for (const auto& l : b.lines)
            if (!l.lang.empty()) lang_cnt[l.lang] += l.text.size();

    std::string main_lang = "en";
    size_t best_n = 0;
    for (const auto& [lg, cnt] : lang_cnt) {
        if (cnt > best_n) { best_n = cnt; main_lang = lg; }
    }

    static const std::unordered_map<std::string, std::string> kFont = {
        {"en", "Noto Serif"},
        {"hi", "Noto Sans Devanagari"}, {"mr", "Noto Sans Devanagari"}, {"sa", "Noto Sans Devanagari"},
        {"bn", "Noto Sans Bengali"},    {"as", "Noto Sans Bengali"},
        {"gu", "Noto Sans Gujarati"},   {"pa", "Noto Sans Gurmukhi"},
        {"or", "Noto Sans Oriya"},      {"ta", "Noto Sans Tamil"},
        {"te", "Noto Sans Telugu"},     {"kn", "Noto Sans Kannada"},
        {"ml", "Noto Sans Malayalam"},
    };
    const auto it = kFont.find(main_lang);
    const std::string font = (it != kFont.end()) ? it->second : "Noto Serif";

    std::ostringstream os;
    os << "% Generated by BiNN-OCR (1-bit CPU document parser)\n"
       << "\\documentclass[11pt]{article}\n"
       << "\\usepackage{fontspec}\n"
       << "\\usepackage{amsmath,amssymb,mathrsfs}\n"
       << "\\usepackage{booktabs}\n"
       << "\\usepackage[normalem]{ulem}\n"
       << "\\usepackage[margin=1in]{geometry}\n"
       << "\\setmainfont{" << font << "}\n"
       << "\\begin{document}\n\n";

    for (const auto& blk : doc.blocks) {
        if (blk.role == "figure") continue;
        if (blk.role == "table" && !blk.table_rows.empty()) {
            size_t ncols = 0;
            for (const auto& r : blk.table_rows) ncols = std::max(ncols, r.size());
            if (ncols == 0) continue;
            os << "\\begin{table}[h]\n\\centering\\small\n\\begin{tabular}{l";
            for (size_t c = 1; c < ncols; ++c) os << "r";
            os << "}\n\\toprule\n";
            for (size_t ri = 0; ri < blk.table_rows.size(); ++ri) {
                const auto& r = blk.table_rows[ri];
                for (size_t c = 0; c < ncols; ++c) {
                    if (c > 0) os << " & ";
                    if (c < r.size()) { const std::string x = latex_text(r[c]); os << (c == 0 && !x.empty() && (x[0] == '[' || x[0] == '*') ? "{}" : "") << x; }
                }
                os << " \\\\\n";
                if (ri == 0) os << "\\midrule\n";
            }
            os << "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n";
            continue;
        }
        const std::string txt = styles_to_latex(latex_text(blk.joined_text(), blk.role == "text"));
        if (txt.empty()) continue;
        if (blk.role == "heading") {
            os << "\\section*{" << txt << "}\n\n";
        } else if (blk.role == "caption") {
            os << "\\begin{quote}\\small\\emph{" << txt << "}\\end{quote}\n\n";
        } else if (blk.role == "footnote") {
            os << "\\footnote{" << txt << "}\n\n";
        } else {
            os << txt << "\n\n";
        }
    }
    os << "\\end{document}\n";
    return os.str();
}

std::string emit_markdown(const Document& doc) {
    auto is_true_heading = [](const std::string& s) -> bool {
        if (s.size() < 4 || s.size() > 95) return false;
        unsigned char c0 = static_cast<unsigned char>(s.front());
        unsigned char ce = static_cast<unsigned char>(s.back());
        if (c0 == '"' || c0 == '\'' || c0 == '(' || c0 == '[' || c0 == '-' || (c0 >= 'a' && c0 <= 'z')) return false;
        if (ce == ',' || ce == ';' || ce == '-' || ce == '.') return false;
        // Reject dictionary/prose sentences that contain a period followed by a space (e.g. "PERTE. (1) ...")
        for (size_t p = s.find(". "); p != std::string::npos && !std::isdigit(c0); p = s.find(". ", p + 1)) if (p == 0 || s[p - 1] != '.') return false;  // "Cont... (part 2)" is no sentence
        return true;
    };
    // Heading levels follow the font sizes used for headings; without sizes every heading is level two.
    std::vector<float> sizes;
    for (const auto& b : doc.blocks) if (b.role == "heading" && !b.lines.empty() && b.lines[0].size > 0.f) sizes.push_back(b.lines[0].size);
    std::sort(sizes.begin(), sizes.end(), std::greater<>());
    std::vector<float> steps;
    for (float x : sizes) if (steps.empty() || x < steps.back() - 0.6f) steps.push_back(x);
    auto level_of = [&](const DocBlock& b) {
        if (steps.size() < 2 || b.lines[0].size <= 0.f) return 2;
        int k = 1;
        for (size_t i = 1; i < steps.size(); ++i) if (b.lines[0].size <= steps[i] + 0.3f) k = static_cast<int>(i) + 1;
        return std::min(k, 4);
    };
    std::string out;
    out.reserve(4096);
    // Open list levels: left edge of the markers, and how far the text of an item is indented.
    struct Level { float x; size_t indent; };
    std::vector<Level> levels;
    int list_page = -1;
    float list_y = 0;
    for (const auto& blk : doc.blocks) {
        // A bullet, or a number with a dot or bracket, of an item: the length of the marker in the text; 0 for other text.
        size_t marker = 0;
        bool bullet = false;
        const std::string first = blk.role == "text" && !blk.lines.empty() && blk.lines[0].item_x >= 0 ? blk.joined_text() : std::string();
        if (const size_t sp = first.find(' '); sp != std::string::npos && sp + 1 < first.size()) {
            const std::string m = styles_removed(first.substr(0, sp));
            const int kind = marker_kind(m);
            if (kind == 1 && first[0] != '\x01') marker = sp + 1, bullet = true;
            else if (kind == 2 && first[0] != '\x01' && m.size() <= 4 && std::isdigit(static_cast<unsigned char>(m[0]))) marker = sp + 1;
        }
        const bool goes_on = !levels.empty() && !blk.lines.empty() && blk.lines[0].page_idx == list_page;
        if (!marker) {
            if (!levels.empty()) out += "\n";
            levels.clear();
        } else {
            const auto& l = blk.lines[0];
            const float h = std::max(4.f, l.y1 - l.y0);
            // Another column or page: the levels cannot be compared, so the list starts afresh at its first level.
            if (!goes_on || l.y0 < list_y - h || std::abs(l.item_x - levels.front().x) > 14 * h)  levels.clear();
            while (!levels.empty() && l.item_x < levels.back().x - 0.4f * h) levels.pop_back();
            const size_t width = bullet ? 2 : marker;
            if (levels.empty()) levels.push_back({l.item_x, 0});
            else if (l.item_x > levels.back().x + 0.5f * h) levels.push_back({l.item_x, levels.back().indent});
            const size_t at = levels.size() >= 2 ? levels[levels.size() - 2].indent : 0;
            levels.back().indent = at + width;
            out += std::string(at, ' ') + (bullet ? "- " + styles_to_markdown(first.substr(marker)) : styles_to_markdown(first)) + "\n";
            list_page = l.page_idx, list_y = l.y0;
            continue;
        }
        if (blk.role == "table" && !blk.table_rows.empty()) {
            size_t ncols = 0;
            for (const auto& r : blk.table_rows) ncols = std::max(ncols, r.size());
            if (ncols == 0) continue;
            // Markdown cannot express merged cells or several header rows: use HTML for those tables.
            size_t heads = 0;
            bool spans = false;
            for (const auto& r : blk.table_cells) {
                heads += !r.empty() && r.front().header;
                for (const auto& c : r) spans = spans || c.rowspan > 1 || c.colspan > 1;
            }
            if (spans || heads > 1) {
                out += "<table>\n";
                for (const auto& r : blk.table_cells) {
                    out += "<tr>";
                    for (const auto& c : r) {
                        const char* tag = c.header ? "th" : "td";
                        out += std::string("<") + tag;
                        if (c.rowspan > 1) out += " rowspan=\"" + std::to_string(c.rowspan) + "\"";
                        if (c.colspan > 1) out += " colspan=\"" + std::to_string(c.colspan) + "\"";
                        out += ">";
                        for (char ch : c.text) { if (ch == '&') out += "&amp;"; else if (ch == '<') out += "&lt;"; else if (ch == '>') out += "&gt;"; else out += ch; }
                        out += std::string("</") + tag + ">";
                    }
                    out += "</tr>\n";
                }
                out += "</table>\n\n";
                continue;
            }
            auto esc_cell = [](std::string s) {
                std::string o;
                for (char c : s) o += (c == '|') ? "\\|" : std::string(1, c);
                return o;
            };
            std::ostringstream ts;
            for (size_t ri = 0; ri < blk.table_rows.size(); ++ri) {
                const auto& r = blk.table_rows[ri];
                ts << "|";
                for (size_t c = 0; c < ncols; ++c) ts << " " << (c < r.size() ? esc_cell(r[c]) : "") << " |";
                ts << "\n";
                if (ri == 0) {
                    ts << "|";
                    for (size_t c = 0; c < ncols; ++c) ts << (c == 0 ? " --- |" : " ---: |");
                    ts << "\n";
                }
            }
            ts << "\n";
            out += ts.str();
            continue;
        }
        const std::string raw = blk.joined_text();
        const std::string txt = styles_to_markdown(raw, blk.role == "heading" ? kBold : 0);
        const std::string plain = styles_removed(raw);
        if (plain.empty()) continue;
        // De-hyphenate words across block boundaries (e.g. "mean-\n\ning" -> "meaning")
        if (blk.role != "heading" && blk.role != "caption" && blk.role != "footnote" && out.size() >= 4 &&
            out.compare(out.size() - 3, 3, "-\n\n") == 0 && (std::islower(static_cast<unsigned char>(plain.front())) || (std::isdigit(static_cast<unsigned char>(plain.front())) && std::isdigit(static_cast<unsigned char>(out[out.size() - 4]))))) {
            std::string head = out.substr(0, out.size() - 2);
            if (join_hyphen(head, txt)) {
                out = head + txt + "\n\n";
                continue;
            }
        }
        if (blk.role == "heading" && txt.compare(0, 2, "$$") != 0 && is_true_heading(plain)) { out += std::string(static_cast<size_t>(level_of(blk)), '#') + " "; out += txt; out += "\n\n"; }
        else if (blk.role == "caption") { out += "*"; out += txt; out += "*\n\n"; }
        else if (blk.role == "footnote") { out += "> "; out += txt; out += "\n\n"; }
        else { out += txt; out += "\n\n"; }
    }
    if (!levels.empty()) out += "\n";
    return out;
}

namespace {
std::string escape_json(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}
}  // namespace

static float share(float v) { return std::round(std::clamp(v, 0.f, 1.f) * 1000.f) / 1000.f; }

// The recognizer's confidence as the share of characters that are right. Measured with eval/confidence.py on 4,000 lines of eight kinds
// for rec_retnet_13lang_d384_v19; to be measured again with every new recognizer.
static float share_right(float sure) {
    static constexpr float at[] = {0.f, 0.5f, 0.6f, 0.7f, 0.8f, 0.85f, 0.9f, 0.93f, 0.96f, 0.98f, 0.99f, 1.f};
    static constexpr float right[] = {0.024f, 0.397f, 0.529f, 0.635f, 0.744f, 0.885f, 0.912f, 0.95f, 0.982f, 0.993f, 0.994f, 1.f};
    size_t k = 1;
    while (k + 1 < std::size(at) && sure > at[k]) ++k;
    return right[k - 1] + (right[k] - right[k - 1]) * std::clamp((sure - at[k - 1]) / (at[k] - at[k - 1]), 0.f, 1.f);
}

void hide_illegible(Document& doc) {
    static const std::string note = std::string("\x01") + static_cast<char>('0' + kItalic) + "[illegible]" + "\x02" + static_cast<char>('0' + kItalic);
    std::map<int, std::pair<float, float>> page;  // sum of the shares, characters
    std::map<int, float> sure;                    // characters in lines that are read surely
    std::map<int, size_t> count;
    for (const auto& b : doc.blocks)
        for (const auto& l : b.lines) {
            if (l.confidence < 0) continue;
            auto& p = page[b.page_idx >= 0 ? b.page_idx : l.page_idx];
            const auto n = static_cast<float>(l.text.size());
            p.first += share_right(l.confidence) * n, p.second += n, ++count[b.page_idx >= 0 ? b.page_idx : l.page_idx];
            if (share_right(l.confidence) >= 0.9f && l.text.size() > 3) sure[b.page_idx >= 0 ? b.page_idx : l.page_idx] += n;
        }
    std::vector<DocBlock> out;
    bool noted = false;  // one note for all that is missing at a place
    int at = -1;
    for (auto& b : doc.blocks) {
        const int pi = b.page_idx >= 0 ? b.page_idx : b.lines.empty() ? -1 : b.lines[0].page_idx;
        if (pi != at) noted = false, at = pi;
        const auto p = page.find(pi);
        if (p == page.end() || count[pi] < 5 || p->second.first >= 0.7f * p->second.second || sure[pi] > 0.08f * p->second.second || (b.lines.empty() && b.read_words.empty())) { out.push_back(std::move(b)), noted = false; continue; }
        float sum = 0, n = 0;
        for (const auto& l : b.lines) if (l.confidence >= 0) sum += share_right(l.confidence) * static_cast<float>(l.text.size()), n += static_cast<float>(l.text.size());
        if (n == 0) for (const auto& [w, c] : b.read_words) sum += share_right(c) * static_cast<float>(w.size()), n += static_cast<float>(w.size());
        size_t signs = 0;
        for (const auto& l : b.lines) for (unsigned char c : styles_removed(l.text)) signs += std::isalnum(c) || c >= 0x80;
        // What is read surely on such a page stays, such as a printed heading; a letter or two in a stain do not.
        if (signs >= 5 && sum >= (b.role == "table" ? 0.7f : 0.9f) * n) { out.push_back(std::move(b)), noted = false; continue; }
        if (noted) continue;
        DocBlock q;
        q.role = "text", q.page_idx = pi;
        DocLine l;
        if (!b.lines.empty()) l = b.lines[0]; else l.x0 = b.x0, l.y0 = b.y0, l.x1 = b.x1, l.y1 = b.y1;
        l.page_idx = pi, l.role = "text", l.text = note, l.lang = "en";
        q.lines.push_back(std::move(l));
        out.push_back(std::move(q)), noted = true;
    }
    doc.blocks = std::move(out);
}

std::string emit_json(const Document& whole) {
    // A paragraph that goes on in the next column has one region per column; the later ones are marked as continued.
    Document doc;
    doc.num_pages = whole.num_pages;
    doc.page_sizes = whole.page_sizes;
    std::vector<char> continued;
    for (const auto& b : whole.blocks) {
        DocBlock part = b;
        part.lines.clear();
        bool later = false;
        for (const auto& l : b.lines) {
            if (!part.lines.empty() && b.role != "table") {
                const auto& p = part.lines.back();
                if (l.page_idx != p.page_idx || l.y1 < p.y0 - 0.5f * (p.y1 - p.y0)) {
                    doc.blocks.push_back(part);
                    continued.push_back(later);
                    part.lines.clear();
                    later = true;
                }
            }
            part.lines.push_back(l);
        }
        doc.blocks.push_back(std::move(part));
        continued.push_back(later);
    }
    std::ostringstream os;
    os << "{\n  \"num_pages\": " << doc.num_pages << ",\n  \"page_sizes\": [";
    for (size_t i = 0; i < doc.page_sizes.size(); ++i)
        os << (i ? ", " : "") << "[" << doc.page_sizes[i].first << "," << doc.page_sizes[i].second << "]";
    os << "],\n  \"blocks\": [\n";
    for (size_t bi = 0; bi < doc.blocks.size(); ++bi) {
        const auto& b = doc.blocks[bi];
        os << "    {\n"
           << "      \"role\": \"" << (b.chart ? "figure" : escape_json(b.role)) << "\",\n"
           << "      \"page\": " << b.page_idx << ",\n"
           << (continued[bi] ? "      \"continued\": true,\n" : "")
           << "      \"text\": \"" << escape_json(styles_removed(b.joined_text())) << "\",\n";
        float x0 = b.x0, y0 = b.y0, x1 = b.x1, y1 = b.y1;
        if (x1 <= x0 && !b.lines.empty()) {
            x0 = b.lines[0].x0, y0 = b.lines[0].y0, x1 = b.lines[0].x1, y1 = b.lines[0].y1;
            for (const auto& l : b.lines) x0 = std::min(x0, l.x0), y0 = std::min(y0, l.y0), x1 = std::max(x1, l.x1), y1 = std::max(y1, l.y1);
        }
        if (b.page_idx >= 0 && static_cast<size_t>(b.page_idx) < doc.page_sizes.size()) {  // nothing lies outside the page
            const auto [w, h] = doc.page_sizes[static_cast<size_t>(b.page_idx)];
            x0 = std::clamp(x0, 0.f, w), x1 = std::clamp(x1, 0.f, w), y0 = std::clamp(y0, 0.f, h), y1 = std::clamp(y1, 0.f, h);
        }
        os << "      \"box\": [" << x0 << "," << y0 << "," << x1 << "," << y1 << "],\n";
        // Confidence of the text: of its lines, or of the words of a table that was read from pixels. Text of the file itself is certain.
        std::vector<std::vector<float>> cells;
        float sum = 0, count = 0;
        if (!b.read_words.empty()) {
            std::unordered_multimap<std::string, float> left(b.read_words.begin(), b.read_words.end());
            for (const auto& row : b.table_rows) {
                cells.emplace_back();
                for (const auto& cell : row) {
                    std::istringstream words(styles_removed(cell));
                    float part = 0, n = 0;
                    for (std::string w; words >> w;) {
                        const auto at = left.find(w);
                        if (at == left.end()) continue;
                        part += share_right(at->second) * static_cast<float>(w.size()), n += static_cast<float>(w.size());
                        left.erase(at);
                    }
                    cells.back().push_back(n > 0 ? part / n : 1.f);
                    sum += part, count += n;
                }
            }
        } else {
            for (const auto& l : b.lines) if (l.confidence >= 0) sum += share_right(l.confidence) * static_cast<float>(l.text.size()), count += static_cast<float>(l.text.size());
        }
        if (count > 0) os << "      \"confidence\": " << share(sum / count) << ",\n";
        if (b.role == "table" && !b.chart && b.grid >= 0 && !b.table_rows.empty()) os << "      \"grid_confidence\": " << share(b.grid) << ",\n";
        if (!cells.empty()) {
            os << "      \"cell_confidence\": [";
            for (size_t ri = 0; ri < cells.size(); ++ri) {
                os << (ri ? ", " : "") << "[";
                for (size_t ci = 0; ci < cells[ri].size(); ++ci) os << (ci ? ", " : "") << share(cells[ri][ci]);
                os << "]";
            }
            os << "],\n";
        }
        if (b.role == "table" && !b.table_rows.empty()) {
            os << "      \"rows\": [";
            for (size_t ri = 0; ri < b.table_rows.size(); ++ri) {
                os << (ri ? ", " : "") << "[";
                for (size_t ci = 0; ci < b.table_rows[ri].size(); ++ci)
                    os << (ci ? ", " : "") << "\"" << escape_json(b.table_rows[ri][ci]) << "\"";
                os << "]";
            }
            os << "],\n";
        }
        os << "      \"lines\": [";
        for (size_t li = 0; li < b.lines.size(); ++li) {
            const auto& l = b.lines[li];
            os << (li ? ", " : "") << "{\"id\":\"" << escape_json(l.id)
               << "\",\"lang\":\"" << escape_json(l.lang)
               << "\"";
            if (l.confidence >= 0) os << ",\"conf\":" << share(share_right(l.confidence));
            os << ",\"box\":[" << l.x0 << "," << l.y0 << "," << l.x1 << "," << l.y1
               << "],\"text\":\"" << escape_json(styles_removed(l.text)) << "\"}";
        }
        os << "]\n    }" << (bi + 1 < doc.blocks.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

}  // namespace binnocr
