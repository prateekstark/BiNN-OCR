#include "input/pdf_bbox.h"
#include "text/unicode.h"

#include <map>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace binnocr {

namespace {

float attr_float(std::string_view tag, std::string_view name, float def = 0.f) {
    const std::string pat = std::string(name) + "=\"";
    auto p = tag.find(pat);
    if (p == std::string_view::npos) return def;
    p += pat.size();
    auto q = tag.find('"', p);
    if (q == std::string_view::npos) return def;
    return std::strtof(std::string(tag.substr(p, q - p)).c_str(), nullptr);
}

std::string xml_unescape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '&') {
            auto semi = s.find(';', i + 1);
            if (semi != std::string_view::npos && semi - i <= 10) {
                auto ent = s.substr(i + 1, semi - i - 1);
                if (ent == "amp") { out.push_back('&'); i = semi; continue; }
                if (ent == "lt") { out.push_back('<'); i = semi; continue; }
                if (ent == "gt") { out.push_back('>'); i = semi; continue; }
                if (ent == "quot") { out.push_back('"'); i = semi; continue; }
                if (ent == "apos") { out.push_back('\''); i = semi; continue; }
                if (!ent.empty() && ent[0] == '#') {
                    unsigned long cp = (ent.size() > 1 && (ent[1] == 'x' || ent[1] == 'X'))
                        ? std::strtoul(std::string(ent.substr(2)).c_str(), nullptr, 16)
                        : std::strtoul(std::string(ent.substr(1)).c_str(), nullptr, 10);
                    if (cp < 0x80) out.push_back(static_cast<char>(cp));
                    else if (cp < 0x800) {
                        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                    }
                    i = semi;
                    continue;
                }
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

struct WordBox {
    float x0, y0, x1, y1;
    std::string text;
    int block = -1; // pdftotext <block> index on the page
    int line = -1;  // pdftotext <line> index on the page (column-aware grouping), -1 = unknown
};

// Script candidates: short tokens, or up to 14 bytes of math-ish content (e.g. "N\\times 1", "t-M+1")
// with no prose run of >= 4 ASCII letters outside a LaTeX command.
bool script_len_ok(const std::string& t) {
    if (t.size() <= 5) return true;
    if (t.size() > 14) return false;
    int run = 0;
    bool in_cmd = false;
    for (unsigned char c : t) {
        if (c == '\\') { in_cmd = true; run = 0; continue; }
        if (std::isalpha(c)) {
            if (!in_cmd && ++run >= 4) return false;
        } else {
            in_cmd = false;
            run = 0;
        }
    }
    return true;
}

// pdftotext maps blackboard-bold (msbm) glyphs to plain ASCII capitals. Recover \\mathbb{R,C,Q,Z}
// only for a standalone capital in an unambiguous set-theoretic slot: right after \\in / \\subset /
// \\times / arrows / \\notin, or directly followed by "\\times" or a ^ superscript.
void recover_blackboard(std::string& t) {
    static const char* kPrev[] = {"\\in", "\\notin", "\\subset", "\\subseteq", "\\times",
                                  "\\rightarrow", "\\to", "\\mapsto", "\\cup", "\\cap"};
    std::string out;
    out.reserve(t.size() + 16);
    for (size_t i = 0; i < t.size(); ++i) {
        const char c = t[i];
        const bool cand = (c == 'R' || c == 'C' || c == 'Q' || c == 'Z') &&
                          (i == 0 || !(std::isalnum(static_cast<unsigned char>(t[i - 1])) || t[i - 1] == '\\' ||
                                       t[i - 1] == '{' || t[i - 1] == '_' || t[i - 1] == '^')) &&
                          (i + 1 >= t.size() || !std::isalnum(static_cast<unsigned char>(t[i + 1])));
        if (cand) {
            size_t p = out.size();
            while (p > 0 && out[p - 1] == ' ') --p;
            bool prev_ok = false;
            for (const char* pv : kPrev) {
                const size_t L = std::strlen(pv);
                if (p >= L && out.compare(p - L, L, pv) == 0) { prev_ok = true; break; }
            }
            size_t q = i + 1;
            while (q < t.size() && t[q] == ' ') ++q;
            const bool next_ok = (q < t.size() && t[q] == '^') || t.compare(q, 6, "\\times") == 0;
            if (prev_ok || next_ok) {
                out += "\\mathbb{";
                out.push_back(c);
                out.push_back('}');
                continue;
            }
        }
        out.push_back(c);
    }
    t = std::move(out);
}

}  // namespace

namespace {
// Presentation forms that the text layer keeps but no reader wants: ligatures, one-character ellipses, soft hyphens.
std::string clean_unicode(const std::string& s) {
    static const std::pair<const char*, const char*> kMap[] = {
        {"\xEF\xAC\x80", "ff"}, {"\xEF\xAC\x81", "fi"}, {"\xEF\xAC\x82", "fl"}, {"\xEF\xAC\x83", "ffi"}, {"\xEF\xAC\x84", "ffl"},
        {"\xEF\xAC\x85", "st"}, {"\xEF\xAC\x86", "st"}, {"\xE2\x80\xA6", "..."}, {"\xC2\xAD", "-"}, {"\xC2\xA0", " "}, {"\xC2\xB5", "\xCE\xBC"},
        // Private-use codes: old-style digits, and the unambiguous signs of the Symbol and Wingdings fonts.
        {"\xEF\x99\x83", "0"}, {"\xEF\x99\x84", "1"}, {"\xEF\x99\x85", "2"}, {"\xEF\x99\x86", "3"}, {"\xEF\x99\x87", "4"}, {"\xEF\x99\x88", "5"}, {"\xEF\x99\x89", "6"}, {"\xEF\x99\x8A", "7"}, {"\xEF\x99\x8B", "8"}, {"\xEF\x99\x8C", "9"},
        {"\xEF\x9C\xB0", "0"}, {"\xEF\x9C\xB1", "1"}, {"\xEF\x9C\xB2", "2"}, {"\xEF\x9C\xB3", "3"}, {"\xEF\x9C\xB4", "4"}, {"\xEF\x9C\xB5", "5"}, {"\xEF\x9C\xB6", "6"}, {"\xEF\x9C\xB7", "7"}, {"\xEF\x9C\xB8", "8"}, {"\xEF\x9C\xB9", "9"},
        {"\xEF\x80\xAB", "+"}, {"\xEF\x80\xAD", "-"}, {"\xEF\x80\xBD", "="}, {"\xEF\x80\xA8", "("}, {"\xEF\x80\xA9", ")"}, {"\xEE\x83\xBF", " "},
        {"\xEF\x82\xB7", "\xE2\x80\xA2"}, {"\xEF\x82\xA7", "\xE2\x80\xA2"}, {"\xEF\x83\x98", "\xE2\x80\xA2"}, {"\xEF\x81\xB6", "\xE2\x80\xA2"}, {"\xEF\x83\xBC", "\xE2\x9C\x93"}, {"\xEF\x82\xB1", "\xC2\xB1"}, {"\xEF\x82\xA3", "\xE2\x89\xA4"}, {"\xEF\x82\xB3", "\xE2\x89\xA5"}, {"\xEF\x82\xB4", "\xC3\x97"},
        {"\xC8\xB1", " "}, {"\xC8\xAD", "-"},  // space and hyphen of a common broken Type 1 encoding
        {"\xCA\xBC", "\xE2\x80\x99"}, {"\xCB\xAE", "\xE2\x80\x9D"},  // letters in the shape of an apostrophe and a quotation mark
        {"\xE2\x80\x90", "-"}, {"\xE2\x80\x8B", ""}, {"\xEF\xBB\xBF", ""}};
    bool any = false;
    for (unsigned char c : s) any = any || c >= 0x80;
    if (!any && std::none_of(s.begin(), s.end(), [](unsigned char c) { return c < 0x20 || c == 0x7F; })) return s;
    std::string o = s;
    std::erase_if(o, [](unsigned char c) { return c < 0x20 && c != '\t' && c != '\n'; });  // broken encodings
    for (size_t p = 0; p < o.size();) {
        const auto c = static_cast<unsigned char>(o[p]);
        if (c == 0x7F) o.erase(p, 1);
        else if (c == 0xC2 && p + 1 < o.size() && static_cast<unsigned char>(o[p + 1]) < 0xA0) o.erase(p, 2);
        else ++p;
    }
    // Fonts with a shifted encoding show "fi" and "fl" as a registered sign and a macron.
    for (const auto& [a, b] : {std::pair<const char*, const char*>{"\xC2\xAE", "fi"}, {"\xC2\xAF", "fl"}})
        for (size_t q = 1; (q = o.find(a, q)) != std::string::npos; ++q)
            if (q + 2 < o.size() && std::islower(static_cast<unsigned char>(o[q - 1])) && std::islower(static_cast<unsigned char>(o[q + 2]))) o.replace(q, 2, b);
    for (const auto& [a, b] : kMap)
        for (size_t p = 0, n = std::strlen(a), m = std::strlen(b); (p = o.find(a, p)) != std::string::npos; p += m) o.replace(p, n, b);
    return o;
}
}  // namespace

std::vector<PdfBboxPage> parse_pdftotext_bbox(const std::string& xml, bool legacy_math) {
    std::vector<PdfBboxPage> pages;
    size_t pos = 0;
    int pidx = 0;

    while (true) {
        auto pstart = xml.find("<page ", pos);
        if (pstart == std::string::npos) break;
        auto ptag_end = xml.find('>', pstart);
        auto pend = xml.find("</page>", ptag_end);
        if (ptag_end == std::string::npos || pend == std::string::npos) break;

        PdfBboxPage pg;
        pg.page_idx = pidx;
        std::string_view ptag(xml.data() + pstart, ptag_end - pstart + 1);
        pg.width = attr_float(ptag, "width", 612.f);
        pg.height = attr_float(ptag, "height", 792.f);

        // Extract all <word ...>...</word> elements on this page
        std::vector<WordBox> words;
        size_t cur = ptag_end + 1;
        int line_id = -1;
        size_t next_line = xml.find("<line ", cur);
        int block_id = -1;
        size_t next_block = xml.find("<block ", cur);
        while (cur < pend) {
            auto ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pend) break;
            while (next_line != std::string::npos && next_line < ws) {
                ++line_id;
                next_line = xml.find("<line ", next_line + 1);
            }
            while (next_block != std::string::npos && next_block < ws) {
                ++block_id;
                next_block = xml.find("<block ", next_block + 1);
            }
            auto wte = xml.find('>', ws);
            auto we = xml.find("</word>", wte);
            if (wte == std::string::npos || we == std::string::npos || we > pend) break;
            std::string_view wtag(xml.data() + ws, wte - ws + 1);
            WordBox wb;
            wb.x0 = attr_float(wtag, "xMin");
            wb.y0 = attr_float(wtag, "yMin");
            wb.x1 = attr_float(wtag, "xMax");
            wb.y1 = attr_float(wtag, "yMax");
            wb.text = xml_unescape(std::string_view(xml.data() + wte + 1, we - wte - 1));
            wb.line = line_id;
            wb.block = block_id;
            if (!wb.text.empty() && wb.x1 > wb.x0 && wb.y1 > wb.y0) words.push_back(std::move(wb));
            cur = we + 7;
        }

        if (!words.empty()) {
            // Estimate median word height
            std::vector<float> hs;
            hs.reserve(words.size());
            for (const auto& w : words) hs.push_back(w.y1 - w.y0);
            std::nth_element(hs.begin(), hs.begin() + hs.size() / 2, hs.end());
            const float med_h = std::max(4.f, hs[hs.size() / 2]);

            // Small capitals: "D IRECT" is one word whose first letter is larger. The letters touch.
            for (size_t k = 0; k + 1 < words.size(); ++k) {
                WordBox &c = words[k], &q = words[k + 1];
                const size_t last = c.text.find_last_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ");
                const std::string cap = last == std::string::npos ? c.text : c.text.substr(last + 1);
                if (cap.size() != 1 || c.line != q.line || q.text.size() < 2) continue;
                const float hc = c.y1 - c.y0, hq = q.y1 - q.y0, gap = q.x0 - c.x1;
                if (hq > 0.92f * hc || hq < 0.6f * hc || gap < -0.2f * hc || gap > 0.12f * hc) continue;
                if (!std::isupper(static_cast<unsigned char>(q.text[0])) || !std::isupper(static_cast<unsigned char>(q.text[1]))) continue;
                c.text += q.text;
                c.x1 = q.x1;
                words.erase(words.begin() + static_cast<long>(k) + 1);
            }

            // A drop cap belongs to the first word of the paragraph beside it.
            for (size_t k = 0; k < words.size(); ++k) {
                const WordBox c = words[k];
                if (c.text.size() != 1 || c.text[0] < 'A' || c.text[0] > 'Z' || c.y1 - c.y0 < 1.8f * med_h) continue;
                size_t best = words.size();
                int below = 0;
                for (size_t j = 0; j < words.size(); ++j) {
                    const WordBox& q = words[j];
                    const float h = q.y1 - q.y0, cy = 0.5f * (q.y0 + q.y1);
                    if (j == k || h > 1.4f * med_h || q.x0 < c.x1 - 0.4f * med_h || q.x0 > c.x1 + 1.2f * med_h || cy < c.y0 || cy > c.y1 + 0.3f * med_h) continue;
                    ++below;
                    if (best == words.size() || q.y0 < words[best].y0) best = j;
                }
                if (below < 2 || best == words.size()) continue;
                WordBox& q = words[best];
                const unsigned char f = static_cast<unsigned char>(q.text[0]);
                const bool own_word = (c.text == "A" || c.text == "I") && q.x0 - c.x1 > 0.35f * med_h;
                if (!std::isalpha(f)) continue;
                q.text = c.text + (own_word ? " " : "") + q.text;
                words.erase(words.begin() + static_cast<long>(k));
                --k;
            }

            // Group words on the same horizontal baseline into line segments (splitting on gaps > 1.8 * med_h
            // so multi-column lines and table cells stay cleanly separated!)
            std::sort(words.begin(), words.end(), [&](const WordBox& a, const WordBox& b) {
                const float ca = 0.5f * (a.y0 + a.y1), cb = 0.5f * (b.y0 + b.y1);
                if (std::abs(ca - cb) > 0.45f * med_h) return ca < cb;
                return a.x0 < b.x0;
            });

            // Typical inter-word space on this page (median positive gap between x-adjacent words on the
            // same baseline). Tiny-font / OCR text layers space words at ~0.8x word height, which the fixed
            // 0.72x med_h split would shatter into fragments (and the top ones get eaten as headers).
            float typ_space = 0.f;
            {
                std::vector<float> gaps;
                for (size_t k = 1; k < words.size(); ++k) {
                    const auto& p = words[k - 1];
                    const auto& q = words[k];
                    const float pcy = 0.5f * (p.y0 + p.y1), qcy = 0.5f * (q.y0 + q.y1);
                    if (std::abs(pcy - qcy) > 0.25f * med_h) continue;
                    const float g = q.x0 - p.x1;
                    if (g > 0.05f * med_h && g < 2.0f * med_h) gaps.push_back(g);
                }
                if (gaps.size() >= 20) {
                    std::nth_element(gaps.begin(), gaps.begin() + gaps.size() / 2, gaps.end());
                    typ_space = gaps[gaps.size() / 2];
                }
            }

            // Page-wide x coverage (words per 1pt column). A column gutter is a near-empty vertical strip;
            // relaxed word-gap merging must never bridge one.
            std::vector<int> x_cov(static_cast<size_t>(std::max(1.f, pg.width)) + 2, 0);
            for (const auto& w : words) {
                const int a0 = std::clamp(static_cast<int>(w.x0), 0, static_cast<int>(x_cov.size()) - 1);
                const int a1 = std::clamp(static_cast<int>(w.x1), 0, static_cast<int>(x_cov.size()) - 1);
                for (int x = a0; x <= a1; ++x) ++x_cov[x];
            }
            const int peak_cov = *std::max_element(x_cov.begin(), x_cov.end());
            auto gap_is_gutter = [&](float gx0, float gx1) -> bool {
                const int a0 = std::clamp(static_cast<int>(std::ceil(gx0)), 0, static_cast<int>(x_cov.size()) - 1);
                const int a1 = std::clamp(static_cast<int>(std::floor(gx1)), 0, static_cast<int>(x_cov.size()) - 1);
                int mn = peak_cov;
                for (int x = a0; x <= a1; ++x) mn = std::min(mn, x_cov[x]);
                return a0 <= a1 && mn * 12 <= peak_cov;
            };

            // Widest word gap of each justified line: its gaps are wide but even, and it ends where a normally
            // spaced line of the same block ends. Such a line is never cut into cells.
            std::map<int, float> justified;
            {
                struct Row { float x0 = 1e9f, x1 = -1e9f, lo = 1e9f, hi = 0.f, y = 0.f; int block = -1, n = 0; };
                std::map<int, std::vector<const WordBox*>> by_line;
                for (const auto& w : words) if (w.line >= 0) by_line[w.line].push_back(&w);
                std::map<int, Row> rows;
                std::map<int, std::vector<int>> blocks;
                for (auto& [id, ws] : by_line) {
                    std::sort(ws.begin(), ws.end(), [](const WordBox* a, const WordBox* b) { return a->x0 < b->x0; });
                    Row q;
                    q.x0 = ws.front()->x0;
                    q.x1 = ws.back()->x1;
                    q.y = ws.front()->y0;
                    q.block = ws.front()->block;
                    q.n = static_cast<int>(ws.size());
                    for (size_t k = 1; k < ws.size(); ++k) {
                        const float g = ws[k]->x0 - ws[k - 1]->x1;
                        q.lo = std::min(q.lo, g);
                        q.hi = std::max(q.hi, g);
                    }
                    rows[id] = q;
                    blocks[q.block].push_back(id);
                }
                for (const auto& [id, q] : rows) {
                    if (q.n < 3 || q.hi <= 0.6f * med_h || q.hi > 3.5f * med_h || q.lo <= 0.f || q.hi > 1.5f * q.lo + 0.15f * med_h) continue;
                    for (int o : blocks[q.block]) {
                        const Row& t = rows[o];
                        if (o == id || t.n < 4 || t.hi > 0.6f * med_h || std::abs(t.x1 - q.x1) > 0.5f * med_h || std::abs(t.x0 - q.x0) > 3.f * med_h) continue;
                        justified[id] = q.hi;
                        break;
                    }
                    // A paragraph of two lines has no such line of its own: then the paragraphs right above and below it in the column tell.
                    if (!justified.count(id) && q.n >= 4)
                        for (const auto& [o, t] : rows)
                            if (o != id && t.n >= 4 && t.hi <= 0.6f * med_h && std::abs(t.x1 - q.x1) < 0.2f * med_h && std::abs(t.x0 - q.x0) < 0.2f * med_h && std::abs(t.y - q.y) < 8.f * med_h) { justified[id] = q.hi; break; }
                }
            }

            struct SegTok {
                float x0, y0, x1, y1;
                size_t c0, c1;
                std::string text;
                // Base glyph box before any sub/superscript was attached (-1 = unset, use y0/y1)
                float by0 = -1.f, by1 = -1.f;
                // Last attached script group on this token: kind ('_'/'^'), start offset in seg text, right edge
                char script_kind = 0;
                size_t script_c = 0;
                float script_x1 = 0.f;
            };
            std::vector<WordBox> segs;
            std::vector<std::vector<SegTok>> seg_toks;
            std::vector<int> seg_block;
            std::vector<int> seg_line;  // pdftotext line of the last word appended to each segment
// Convert Unicode math & Greek symbols emitted by pdftotext into canonical LaTeX commands.
// Normal ASCII prose is untouched (zero risk to headers/tables/prose benchmarks).
            auto unicode_math_to_latex = [](const std::string& s) -> std::string {
    // Fast path: pure ASCII
    bool has_non_ascii = false;
    for (unsigned char c : s) {
        if (c >= 0x80) { has_non_ascii = true; break; }
    }
    if (!has_non_ascii) return s;

    std::string out;
    out.reserve(s.size() + 16);
    auto append_cmd = [&](const char* cmd) {
        out += cmd;
        out.push_back(' ');
    };
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        size_t len = 1;
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 2]) & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(s[i + 3]) & 0x3F);
            len = 4;
        }
        switch (cp) {
            // Lowercase Greek
            case 0x03B1: append_cmd("\\alpha"); break;
            case 0x03B2: append_cmd("\\beta"); break;
            case 0x03B3: append_cmd("\\gamma"); break;
            case 0x03B4: append_cmd("\\delta"); break;
            case 0x03B5: case 0x03F5: case 0x01EB: append_cmd("\\epsilon"); break;
            case 0x03B6: append_cmd("\\zeta"); break;
            case 0x03B7: append_cmd("\\eta"); break;
            case 0x03B8: case 0x03D1: append_cmd("\\theta"); break;
            case 0x03B9: append_cmd("\\iota"); break;
            case 0x03BA: append_cmd("\\kappa"); break;
            case 0x03BB: append_cmd("\\lambda"); break;
            case 0x03BC: append_cmd("\\mu"); break;
            case 0x03BD: append_cmd("\\nu"); break;
            case 0x03BE: append_cmd("\\xi"); break;
            case 0x03C0: append_cmd("\\pi"); break;
            case 0x03C1: case 0x03F1: append_cmd("\\rho"); break;
            case 0x03C3: append_cmd("\\sigma"); break;
            case 0x03C4: append_cmd("\\tau"); break;
            case 0x03C5: append_cmd("\\upsilon"); break;
            case 0x03C6: case 0x03D5: append_cmd("\\phi"); break;
            case 0x03C7: append_cmd("\\chi"); break;
            case 0x03C8: append_cmd("\\psi"); break;
            case 0x03C9: append_cmd("\\omega"); break;
            // Uppercase Greek
            case 0x0393: append_cmd("\\Gamma"); break;
            case 0x0394: case 0x2206: append_cmd("\\Delta"); break;
            case 0x0398: append_cmd("\\Theta"); break;
            case 0x039B: append_cmd("\\Lambda"); break;
            case 0x039E: append_cmd("\\Xi"); break;
            case 0x03A0: append_cmd("\\Pi"); break;
            case 0x03A3: append_cmd("\\Sigma"); break;
            case 0x03A6: append_cmd("\\Phi"); break;
            case 0x03A8: append_cmd("\\Psi"); break;
            case 0x03A9: append_cmd("\\Omega"); break;
            // Math operators, relations, arrows, blackboard bold
            case 0x2264: append_cmd("\\leq"); break;
            case 0x2265: append_cmd("\\geq"); break;
            case 0x2260: append_cmd("\\neq"); break;
            case 0x2248: append_cmd("\\approx"); break;
            case 0x223C: append_cmd("\\sim"); break;
            case 0x2243: append_cmd("\\simeq"); break;
            case 0x2261: append_cmd("\\equiv"); break;
            case 0x2208: append_cmd("\\in"); break;
            case 0x2209: append_cmd("\\notin"); break;
            case 0x2282: append_cmd("\\subset"); break;
            case 0x2286: append_cmd("\\subseteq"); break;
            case 0x222A: append_cmd("\\cup"); break;
            case 0x2229: append_cmd("\\cap"); break;
            case 0x00D7: append_cmd("\\times"); break;
            case 0x00B1: append_cmd("\\pm"); break;
            case 0x2213: append_cmd("\\mp"); break;
            case 0x22C5: case 0x00B7: append_cmd("\\cdot"); break;
            case 0x2192: out += "\xE2\x86\x92"; break;
            case 0x2190: out += "\xE2\x86\x90"; break;
            case 0x21D2: append_cmd("\\Rightarrow"); break;
            case 0x21D4: append_cmd("\\Leftrightarrow"); break;
            case 0x221E: append_cmd("\\infty"); break;
            case 0x2202: append_cmd("\\partial"); break;
            case 0x2207: append_cmd("\\nabla"); break;
            case 0x2200: append_cmd("\\forall"); break;
            case 0x2203: append_cmd("\\exists"); break;
            case 0x2211: append_cmd("\\sum"); break;
            case 0x220F: append_cmd("\\prod"); break;
            case 0x222B: append_cmd("\\int"); break;
            case 0x221A: append_cmd("\\sqrt"); break;
            case 0x211D: out += "\\mathbb{R}"; break;
            case 0x2102: out += "\\mathbb{C}"; break;
            case 0x2115: out += "\\mathbb{N}"; break;
            case 0x2124: out += "\\mathbb{Z}"; break;
            case 0x211A: out += "\\mathbb{Q}"; break;
            case 0x2119: out += "\\mathbb{P}"; break;
            case 0x1D53C: out += "\\mathbb{E}"; break;
            case 0x1D53D: out += "\\mathbb{F}"; break;
            case 0x2113: append_cmd("\\ell"); break;
            case 0x27E8: case 0x2329: case 0x3008: append_cmd("\\langle"); break;
            case 0x27E9: case 0x232A: case 0x3009: append_cmd("\\rangle"); break;
            case 0x2295: case 0x2A01: append_cmd("\\oplus"); break;
            case 0x2297: case 0x2A02: append_cmd("\\otimes"); break;
            case 0x2205: case 0x2300: append_cmd("\\emptyset"); break;
            case 0x22EF: append_cmd("\\cdots"); break;
            case 0x2225: append_cmd("\\|"); break;
            case 0x2212: out.push_back('-'); break;
            case 0x2026: append_cmd("\\ldots"); break;
            case 0x2032: out.push_back('\''); break;
            case 0x2283: append_cmd("\\supset"); break;
            case 0x2287: append_cmd("\\supseteq"); break;
            case 0x22A5: append_cmd("\\perp"); break;
            case 0x22A4: append_cmd("\\top"); break;
            case 0x21A6: append_cmd("\\mapsto"); break;
            case 0x221D: append_cmd("\\propto"); break;
            case 0x2218: append_cmd("\\circ"); break;
            case 0x2227: append_cmd("\\wedge"); break;
            case 0x2228: append_cmd("\\vee"); break;
            case 0x00AC: append_cmd("\\neg"); break;
            // Combining long solidus overlay (pdftotext emits it before the negated relation: "̸∈")
            case 0x0338: append_cmd("\\not"); break;
            // Combining math accents (wrap preceding ASCII letter when present)
            case 0x0302: case 0x0303: case 0x0304: case 0x0307: case 0x0308: case 0x20D7: {
                const char* acc = (cp == 0x0302) ? "\\hat" : (cp == 0x0303) ? "\\tilde" :
                                  (cp == 0x0304) ? "\\bar" : (cp == 0x0307) ? "\\dot" :
                                  (cp == 0x0308) ? "\\ddot" : "\\vec";
                if (!out.empty() && std::isalpha(static_cast<unsigned char>(out.back()))) {
                    char base = out.back();
                    out.pop_back();
                    out += std::string(acc) + "{" + base + "}";
                } else if (i + len < n && static_cast<unsigned char>(s[i + len]) < 0x80 &&
                           std::isalpha(static_cast<unsigned char>(s[i + len]))) {
                    char base = s[i + len];
                    out += std::string(acc) + "{" + base + "}";
                    i += 1;  // consumed following base char
                }
                break;
            }
            default:
                // Mathematical Alphanumeric Symbols (U+1D400..U+1D7FF)
                if (cp >= 0x1D400 && cp <= 0x1D419) { out += std::string("\\mathbf{") + char('A' + (cp - 0x1D400)) + "}"; }
                else if (cp >= 0x1D41A && cp <= 0x1D433) { out += std::string("\\mathbf{") + char('a' + (cp - 0x1D41A)) + "}"; }
                else if (cp >= 0x1D434 && cp <= 0x1D44D) { out.push_back(char('A' + (cp - 0x1D434))); }
                else if (cp >= 0x1D44E && cp <= 0x1D467) { out.push_back(char('a' + (cp - 0x1D44E))); }
                else if (cp >= 0x1D468 && cp <= 0x1D481) { out += std::string("\\boldsymbol{") + char('A' + (cp - 0x1D468)) + "}"; }
                else if (cp >= 0x1D482 && cp <= 0x1D49B) { out += std::string("\\boldsymbol{") + char('a' + (cp - 0x1D482)) + "}"; }
                else if (cp >= 0x1D49C && cp <= 0x1D4B5) { out += std::string("\\mathcal{") + char('A' + (cp - 0x1D49C)) + "}"; }
                else if (cp >= 0x1D538 && cp <= 0x1D551) { out += std::string("\\mathbb{") + char('A' + (cp - 0x1D538)) + "}"; }
                else out.append(s, i, len);
                break;
        }
        i += len;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
};

            for (const auto& w_raw : words) {
                WordBox w = w_raw;
                // $...$ and $$...$$ words come from glyph_math.cpp and are final.
                const bool is_math = w_raw.text.find('$') != std::string::npos && w_raw.text.size() > 2 && w_raw.text.front() == '$' && w_raw.text.back() == '$';
                const bool is_disp = is_math && w_raw.text.compare(0, 2, "$$") == 0;
                if (!is_math) w.text = legacy_math ? unicode_math_to_latex(w_raw.text) : rtl_word(clean_unicode(w_raw.text));
                if (w.text.empty()) continue;
                if (!legacy_math) pg.words.push_back({w.x0, w.y0, w.x1, w.y1, w.text});
                bool merged = false;
                const float wcy = 0.5f * (w.y0 + w.y1);
                const float wh = std::max(1.f, w.y1 - w.y0);
                for (int i = static_cast<int>(segs.size()) - 1; i >= std::max(0, static_cast<int>(segs.size()) - 6); --i) {
                    auto& s = segs[i];
                    if (is_disp || s.text.compare(0, 2, "$$") == 0) continue;  // display math stays on its own
                    const float scy = 0.5f * (s.y0 + s.y1);
                    const float sh = std::max(1.f, s.y1 - s.y0);
                    const float gap = w.x0 - s.x1;
                    // Subscript / superscript detection on tightly-adjacent short math tokens only
                    // Guard against turning function arguments like "(z)|" or "(z)," into superscripts!
                    const bool bad_script_tok =
                        w.text.empty() || is_math || w.text.find('|') != std::string::npos ||
                        w.text.back() == ',' || w.text.back() == '.' || w.text.back() == ';' ||
                        (w.text.front() == '(' && (w.text.back() != ')' || wh > 0.72f * sh));
                    auto is_single_latex_atom = [](const std::string& t) {
                        if (t.size() == 1) return true;
                        if (t.size() >= 2 && t[0] == '\\') {
                            for (size_t k = 1; k < t.size(); ++k)
                                if (!std::isalpha(static_cast<unsigned char>(t[k]))) return false;
                            return true;
                        }
                        return false;
                    };
                    // Sub/superscript attach, anchored on the base TOKEN the script trails (not the whole
                    // segment box, which earlier scripts/tall glyphs inflate). Words are sorted by baseline
                    // band, so a script that drops/rises past the band tolerance arrives after the whole base
                    // line was built: find the trailing token anywhere in the segment and splice in place.
                    if (!bad_script_tok && script_len_ok(w.text) && !seg_toks[i].empty()) {
                        auto& toks = seg_toks[i];
                        size_t best_k = toks.size();
                        float best_g = 1e9f;
                        for (size_t k = 0; k < toks.size(); ++k) {
                            const float g = w.x0 - toks[k].x1;
                            if (g >= -0.20f * med_h && g <= 0.16f * med_h && std::abs(g) < best_g) {
                                best_g = std::abs(g);
                                best_k = k;
                            }
                        }
                        if (best_k < toks.size()) {
                            auto& lt = toks[best_k];
                            const float b0 = lt.by0 >= 0.f ? lt.by0 : lt.y0;
                            const float b1 = lt.by1 >= 0.f ? lt.by1 : lt.y1;
                            const float th = std::max(1.f, b1 - b0);
                            const float tcy = 0.5f * (b0 + b1);
                            const char prev_ch = lt.c1 > 0 ? s.text[lt.c1 - 1] : ' ';
                            const bool base_ok = prev_ch != ' ' && prev_ch != '$' && prev_ch != '.' && prev_ch != ',' && prev_ch != ':';
                            const bool paren_ok = !(w.text.front() == '(' && (w.text.back() != ')' || wh > 0.72f * th));
                            const bool is_sub = wcy > tcy + 0.18f * th && wcy <= tcy + 0.75f * th;
                            const bool is_sup = wcy < tcy - 0.18f * th && wcy >= tcy - 0.75f * th;
                            if (base_ok && paren_ok && wh <= 0.84f * th && (is_sub || is_sup)) {
                                const char kind = is_sub ? '_' : '^';
                                const size_t at = lt.c1;
                                size_t sc = at;
                                std::string grp;
                                size_t old_len = 0;
                                if (!legacy_math) {
                                    // Plain text: x2, CO2, word3. Squared and cubed units keep their Unicode form.
                                    const bool unit = is_sup && at >= 1 && std::isalpha(static_cast<unsigned char>(s.text[at - 1])) &&
                                        (at < 3 || !std::isalpha(static_cast<unsigned char>(s.text[at - 2])) || !std::isalpha(static_cast<unsigned char>(s.text[at - 3])));
                                    grp = unit && w.text == "2" ? "\xC2\xB2" : unit && w.text == "3" ? "\xC2\xB3" : w.text;
                                } else if (lt.script_kind == kind && lt.script_c < at &&
                                    w.x0 - lt.script_x1 <= 0.16f * med_h) {
                                    // Extend the adjacent same-level group: x_{t-M} + "+1" -> x_{t-M+1}
                                    sc = lt.script_c;
                                    std::string body = s.text.substr(sc + 1, at - sc - 1);
                                    if (body.size() >= 2 && body.front() == '{' && body.back() == '}')
                                        body = body.substr(1, body.size() - 2);
                                    grp = std::string(1, kind) + "{" + body + w.text + "}";
                                    old_len = at - sc;
                                } else {
                                    grp = is_single_latex_atom(w.text) ? (std::string(1, kind) + w.text)
                                                                       : (std::string(1, kind) + "{" + w.text + "}");
                                }
                                s.text.replace(sc, old_len, grp);
                                const long delta = static_cast<long>(grp.size()) - static_cast<long>(old_len);
                                for (size_t k = 0; k < toks.size(); ++k) {
                                    if (k == best_k) continue;
                                    if (toks[k].c0 >= at) { toks[k].c0 += delta; toks[k].c1 += delta; }
                                }
                                if (lt.by0 < 0.f) { lt.by0 = lt.y0; lt.by1 = lt.y1; }
                                lt.c1 = static_cast<size_t>(static_cast<long>(at) + delta);
                                lt.text = s.text.substr(lt.c0, lt.c1 - lt.c0);
                                lt.x1 = std::max(lt.x1, w.x1);
                                lt.y0 = std::min(lt.y0, w.y0);
                                lt.y1 = std::max(lt.y1, w.y1);
                                lt.script_kind = kind;
                                lt.script_c = sc;
                                lt.script_x1 = w.x1;
                                s.x1 = std::max(s.x1, w.x1);
                                merged = true;
                                break;
                            }
                        }
                    }
                    auto has_digit = [](const std::string& str) {
                        for (unsigned char ch : str) if (ch >= '0' && ch <= '9') return true;
                        return false;
                    };
                    auto is_eq_tag = [](const std::string& str) -> bool {
                        if (str.size() < 3 || str.size() > 12) return false;
                        if (str.front() != '(' || str.back() != ')') return false;
                        bool has_dig = false;
                        for (size_t k = 1; k + 1 < str.size(); ++k) {
                            unsigned char ch = static_cast<unsigned char>(str[k]);
                            if (ch >= '0' && ch <= '9') has_dig = true;
                            else if (!std::isalpha(ch) && ch != '.' && ch != '-') return false;
                        }
                        return has_dig;
                    };
                    const bool eq_tag_separated = is_eq_tag(w.text) && gap > 0.25f * med_h;
                    const bool table_like_gap = has_digit(w.text) ||
                        (!seg_toks[i].empty() && has_digit(seg_toks[i].back().text)) ||
                        (s.text.size() <= 18 && w.text.size() <= 18);
                    // Relax to the page's measured word spacing only within one pdftotext line: its layout
                    // analysis already split columns, so a narrow gutter is never bridged.
                    const bool same_pdf_line = (w.line >= 0 && w.line == seg_line[i]) &&
                                               gap > 0.72f * med_h && !gap_is_gutter(s.x1, w.x0);
                    const float rel = same_pdf_line ? typ_space : 0.f;
                    // Large type has large spaces: within one text line the words' own height counts.
                    const float lh = w.line >= 0 && w.line == seg_line[i] ? std::max(med_h, std::min(s.y1 - s.y0, w.y1 - w.y0)) : med_h;
                    float max_gap = table_like_gap ? std::max({0.72f * med_h, 1.45f * rel, 0.5f * lh})
                                                   : std::max({0.95f * med_h, 1.75f * rel, 0.6f * lh});
                    if (w.line >= 0 && w.line == seg_line[i])
                        if (const auto j = justified.find(w.line); j != justified.end()) max_gap = std::max(max_gap, j->second + 0.05f * med_h);
                    // Different pdftotext lines and clearly more than a word space: another column.
                    const bool other_col = !legacy_math && typ_space > 0.f && w.line >= 0 && w.line != seg_line[i] && !is_math &&
                                           s.text.back() != '$' &&
                                           gap > (w.block != seg_block[i] ? 1.15f * typ_space : std::max(1.9f * typ_space, 0.45f * med_h));
                    // pdftotext joins two columns of text with a narrow gutter into one line where their baselines agree.
                    const bool gutter = !legacy_math && typ_space > 0.f && w.line >= 0 && w.line == seg_line[i] && !is_math && s.text.size() >= 12 &&
                                        gap > std::max(2.5f * typ_space, 0.6f * med_h) && gap_is_gutter(s.x1, w.x0) && !justified.count(w.line);
                    if (!other_col && !gutter && !eq_tag_separated && std::abs(wcy - scy) <= 0.45f * med_h && gap >= -0.5f * med_h && gap <= max_gap) {
                        s.x0 = std::min(s.x0, w.x0);
                        s.y0 = std::min(s.y0, w.y0);
                        s.x1 = std::max(s.x1, w.x1);
                        s.y1 = std::max(s.y1, w.y1);
                        const bool close_punct = (gap < 0.40f * med_h) &&
                            (w.text == ";" || w.text == "!" || w.text == "?" || w.text == "," ||
                             w.text == "." || w.text == ":");
                        const bool open_quote = !s.text.empty() && s.text.back() == '"' &&
                            (s.text.size() == 1 || s.text[s.text.size() - 2] == ' ');
                        // The raised letters of "15th" are a word of their own in the file.
                        bool ordinal = false;
                        if (!s.text.empty() && std::isdigit(static_cast<unsigned char>(s.text.back())) && gap < 0.15f * med_h)
                            for (const char* e : {"st", "nd", "rd", "th", "\xC2\xAA", "\xC2\xBA"})
                                ordinal = ordinal || (w.text.compare(0, 2, e) == 0 && (w.text.size() == 2 || !std::isalnum(static_cast<unsigned char>(w.text[2]))));
                        if (!s.text.empty() && s.text.back() != ' ' && !close_punct && !open_quote && !ordinal) {
                            s.text.push_back(' ');
                        }
                        const size_t c0 = s.text.size();
                        s.text += w.text;
                        seg_toks[i].push_back(SegTok{w.x0, w.y0, w.x1, w.y1, c0, s.text.size(), w.text});
                        seg_line[i] = w.line;
                        seg_block[i] = w.block;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    seg_toks.push_back({SegTok{w.x0, w.y0, w.x1, w.y1, 0, w.text.size(), w.text}});
                    seg_line.push_back(w.line);
                    seg_block.push_back(w.block);
                    segs.push_back(std::move(w));
                }
            }

            // Compute whether each segment in top/bottom margin belongs to a compact isolated
            // header/footer stack vs an attached body column (e.g. tight-margin 3-col forms).
            auto x_overlaps = [](const WordBox& a, const WordBox& b) -> bool {
                return std::min(a.x1, b.x1) > std::max(a.x0, b.x0);
            };
            auto is_page_num_or_short_hf = [](const std::string& t) -> bool {
                if (t.empty() || t.size() > 120) return false;
                bool has_digit = false;
                for (unsigned char c : t) if (c >= '0' && c <= '9') { has_digit = true; break; }
                return (t.size() <= 14 && has_digit) || t.rfind("Page ", 0) == 0 || t.rfind("page ", 0) == 0 ||
                       t.find("©") != std::string::npos || t.find("Copyright") != std::string::npos ||
                       t.find("http://") != std::string::npos || t.find("https://") != std::string::npos ||
                       t.find("www.") != std::string::npos;
            };
            // Trace same-column downward/upward tight continuation chains (gap <= 0.65 * med_h).
            // Only treated as body if the tight chain actually exits the margin zone into the page interior.
            auto attached_to_body_col = [&](size_t idx, bool downward, int* out_steps = nullptr) -> bool {
                size_t cur = idx;
                int steps = 0;
                for (int hop = 0; hop < 8; ++hop) {
                    const float cur_h = segs[cur].y1 - segs[cur].y0;
                    size_t best = segs.size();
                    float best_gap = 1e9f;
                    for (size_t j = 0; j < segs.size(); ++j) {
                        if (j == cur || !x_overlaps(segs[cur], segs[j])) continue;
                        const float gap = downward ? (segs[j].y0 - segs[cur].y1) : (segs[cur].y0 - segs[j].y1);
                        if (gap >= -0.35f * med_h && gap <= 0.65f * med_h && gap < best_gap) {
                            best_gap = gap;
                            best = j;
                        }
                    }
                    if (best == segs.size()) break;
                    const float nh = segs[best].y1 - segs[best].y0;
                    if (std::abs(nh - cur_h) > 0.40f * med_h && cur_h < 0.85f * med_h) break;
                    cur = best;
                    ++steps;
                    if (downward ? (segs[cur].y1 > 0.105f * pg.height && steps >= 2)
                                 : (segs[cur].y0 < 0.895f * pg.height && steps >= 2)) {
                        if (out_steps) *out_steps = steps;
                        return true;
                    }
                }
                if (out_steps) *out_steps = steps;
                return false;
            };

            // Running heads and feet: short clusters at the page edge that a clear gap separates from the body.
            std::vector<char> edge(segs.size(), 0);  // 1 = head, 2 = foot
            if (!legacy_math && segs.size() >= 10) {
                std::vector<size_t> by(segs.size());
                for (size_t i = 0; i < by.size(); ++i) by[i] = i;
                auto peel = [&](bool top) {
                    std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return top ? segs[a].y0 < segs[b].y0 : segs[a].y1 > segs[b].y1; });
                    size_t i = 0;
                    for (int round = 0; round < 2; ++round) {
                        size_t j = i, chars = 0;
                        float reach = 0.f, first = 0.f, hmax = 0.f, last_row = -1e9f;
                        int nrows = 0;
                        for (; j < by.size(); ++j) {
                            const auto& q = segs[by[j]];
                            const float near = top ? q.y0 : pg.height - q.y1, far = top ? q.y1 : pg.height - q.y0;
                            if (j > i && near - reach > 1.2f * med_h) break;
                            if (j == i) first = near;
                            if (near - last_row > 0.5f * med_h) { ++nrows; last_row = near; }
                            reach = std::max(reach, far);
                            hmax = std::max(hmax, q.y1 - q.y0);
                            chars += q.text.size();
                            if (nrows > 4) return;
                        }
                        if (j == i || j + 5 > by.size()) return;
                        bool formula = false;
                        for (size_t k = i; k < j; ++k) formula = formula || segs[by[k]].text.compare(0, 2, "$$") == 0;
                        const float lim = top ? 0.135f : 0.125f;
                        const bool size_ok = hmax <= 1.55f * med_h || (reach < 0.075f * pg.height && hmax <= 2.4f * med_h);
                        if (formula || !size_ok || nrows > 3 || chars > 240 || reach > lim * pg.height || (round && first > 0.085f * pg.height)) return;
                        for (size_t k = i; k < j; ++k) edge[by[k]] = top ? 1 : 2;
                        i = j;
                    }
                };
                peel(true);
                peel(false);
            }

            const size_t base = pg.lines.size();
            // Convert to LineBox + DocLine with header/footer role tagging
            for (size_t i = 0; i < segs.size(); ++i) {
                const auto& s = segs[i];
                const std::string id = "p" + std::to_string(pidx) + "_l" + std::to_string(i);
                std::string role = "text";
                const float h = s.y1 - s.y0;
                const bool not_title = (h <= 1.25f * med_h);
                const bool small_hf_font = (h <= 0.84f * med_h);
                int dsteps = 0, usteps = 0;
                const bool dbody = attached_to_body_col(i, true, &dsteps);
                const bool ubody = attached_to_body_col(i, false, &usteps);
                const bool disp_math = s.text.compare(0, 2, "$$") == 0;
                const bool has_math = s.text.find('$') != std::string::npos && s.text.find('\\') != std::string::npos;
                const bool near_top = not_title && !dbody && !disp_math && (
                    (s.y1 < 0.068f * pg.height) ||
                    (s.y1 < 0.145f * pg.height && !has_math &&
                     (small_hf_font || is_page_num_or_short_hf(s.text) || (s.y1 < 0.095f * pg.height && dsteps == 0))));
                const bool near_bot = not_title && !ubody && !disp_math && (
                    (s.y0 > 0.932f * pg.height) ||
                    (s.y0 > 0.855f * pg.height && !has_math &&
                     (small_hf_font || is_page_num_or_short_hf(s.text) || (s.y0 > 0.895f * pg.height && usteps == 0))));
                if (edge[i]) role = edge[i] == 1 ? "header" : "pagenum";
                else if (near_top && s.text.size() < 160) role = "header";
                else if (near_bot && s.text.size() < 160) role = "pagenum";
                else if (h > 1.45f * med_h && s.text.size() < 100 && !has_math && !disp_math) role = "heading";

                LineBox lb;
                lb.id = id; lb.page_id = "p" + std::to_string(pidx); lb.page_idx = pidx;
                lb.role = role; lb.x0 = s.x0; lb.y0 = s.y0; lb.x1 = s.x1; lb.y1 = s.y1;
                pg.boxes.push_back(lb);

                DocLine dl;
                dl.id = id; dl.page_idx = pidx; dl.role = role;
                dl.x0 = s.x0; dl.y0 = s.y0; dl.x1 = s.x1; dl.y1 = s.y1;
                dl.text = rtl_line(s.text); dl.lang = "en"; dl.confidence = 1.0f;
                // Collapse LaTeX pdftotext spaced ellipses: "\cdot \cdot \cdot" -> "\cdots", ". . ." -> "\ldots"
                auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
                    size_t p = 0;
                    while ((p = str.find(from, p)) != std::string::npos) {
                        str.replace(p, from.size(), to);
                        p += to.size();
                    }
                };
                if (legacy_math) {
                    replace_all(dl.text, "\\cdot \\cdot \\cdot", "\\cdots");
                    replace_all(dl.text, ", . . . ,", ", \\ldots ,");
                    replace_all(dl.text, ", . . .", ", \\ldots");
                    replace_all(dl.text, "+ . . . +", "+ \\ldots +");
                }
                // Standard LaTeX math function names & arrows on math-containing lines (preserve prose/dictionary "→")
                if (!legacy_math) {
                    // text is final
                } else if (dl.text.find('=') != std::string::npos || dl.text.find('\\') != std::string::npos ||
                    dl.text.find("_{") != std::string::npos || dl.text.find("^{") != std::string::npos) {
                    replace_all(dl.text, "\xE2\x86\x92", "\\rightarrow ");
                    replace_all(dl.text, "\xE2\x86\x90", "\\leftarrow ");
                    static const char* kMathFns[] = {"log", "ln", "sin", "cos", "tan", "exp", "det",
                                                     "max", "min", "sup", "inf", "lim", "dim", "ker",
                                                     "gcd", "deg", "arg"};
                    replace_all(dl.text, "\\not =", "\\neq ");
                    recover_blackboard(dl.text);
                    replace_all(dl.text, "_{max}", "_{\\max}");
                    replace_all(dl.text, "_{min}", "_{\\min}");
                    for (const char* fn : kMathFns) {
                        const std::string fns(fn);
                        size_t p = 0;
                        while ((p = dl.text.find(fns, p)) != std::string::npos) {
                            const bool left_ok = (p == 0 || (!std::isalpha(static_cast<unsigned char>(dl.text[p - 1])) && dl.text[p - 1] != '\\'));
                            const size_t q = p + fns.size();
                            const bool right_ok = (q < dl.text.size() && (dl.text[q] == '(' || dl.text[q] == '|' ||
                                dl.text[q] == '{' || dl.text[q] == '_' ||
                                (dl.text[q] == ' ' && q + 1 < dl.text.size() &&
                                 (dl.text[q + 1] == '(' || dl.text[q + 1] == '|' || dl.text[q + 1] == '\\' ||
                                  (std::isalpha(static_cast<unsigned char>(dl.text[q + 1])) &&
                                   (q + 2 >= dl.text.size() || !std::isalpha(static_cast<unsigned char>(dl.text[q + 2]))))))));
                            if (left_ok && right_ok) {
                                dl.text.insert(p, "\\");
                                p += fns.size() + 1;
                            } else {
                                p = q;
                            }
                        }
                    }
                }
                pg.lines.push_back(std::move(dl));

                // Extract inline math spans inside prose lines for optional BiMathNet v2 cropping
                if (legacy_math && role == "text" && i < seg_toks.size() && seg_toks[i].size() >= 3) {
                    const auto& toks = seg_toks[i];
                    auto is_stop_word = [](const std::string& t) {
                        static const char* kStop[] = {
                            "a","A","I","in","of","to","is","as","by","on","at","or","an",
                            "be","we","if","it","no","so","do","up","he","us","my","me","the",
                            "and","for","are","not","all","can","has","was","one","our","out"
                        };
                        for (const char* sw : kStop) if (t == sw) return true;
                        return false;
                    };
                    auto is_strong = [](const std::string& t) {
                        if (t.find("http") != std::string::npos || t.find('@') != std::string::npos) return false;
                        if (t.find('\\') != std::string::npos || t.find("_{") != std::string::npos ||
                            t.find("^{") != std::string::npos) return true;
                        for (char c : t) {
                            if (c == '=' || c == '<' || c == '>' || c == '+' || c == '|') return true;
                        }
                        return false;
                    };
                    auto is_weak = [&](const std::string& t) {
                        if (t.empty() || is_stop_word(t)) return false;
                        // Reject normal prose words (>= 3 consecutive ASCII letters) unless common math fn
                        int run_alpha = 0, max_alpha = 0;
                        for (unsigned char c : t) {
                            if (std::isalpha(c)) { ++run_alpha; max_alpha = std::max(max_alpha, run_alpha); }
                            else run_alpha = 0;
                        }
                        if (max_alpha >= 3) {
                            static const char* kFn[] = {"sin","cos","tan","log","exp","lim","max","min","det","dim","ker","inf","sup","arg","mod"};
                            for (const char* fn : kFn) if (t.find(fn) != std::string::npos && t.size() <= 6) return true;
                            return false;
                        }
                        return t.size() <= 8;
                    };
                    auto is_punct = [](const std::string& t) {
                        return t == "," || t == "." || t == ";" || t == ":" || t == ")" || t == "(";
                    };

                    size_t k = 0;
                    while (k < toks.size()) {
                        if (!is_strong(toks[k].text) && !is_weak(toks[k].text)) { ++k; continue; }
                        size_t st = k;
                        int strong_cnt = 0;
                        while (k < toks.size() && (is_strong(toks[k].text) || is_weak(toks[k].text))) {
                            if (is_strong(toks[k].text)) ++strong_cnt;
                            ++k;
                        }
                        size_t en = k;
                        // Trim leading/trailing plain punctuation
                        while (st < en && is_punct(toks[st].text)) ++st;
                        while (en > st && (toks[en - 1].text == "," || toks[en - 1].text == "." ||
                                           toks[en - 1].text == ";" || toks[en - 1].text == ":")) --en;
                        const size_t ntok = en - st;
                        if (strong_cnt == 0 || ntok == 0 || ntok >= toks.size()) continue;
                        if (ntok == 1) {
                            // Single-token inline math only if it has both LaTeX cmd and sub/superscript
                            const std::string& t0 = toks[st].text;
                            if (t0.find('\\') == std::string::npos ||
                                (t0.find("_{") == std::string::npos && t0.find("^{") == std::string::npos)) continue;
                        }
                        float sx0 = toks[st].x0, sy0 = toks[st].y0, sx1 = toks[st].x1, sy1 = toks[st].y1;
                        for (size_t j = st + 1; j < en; ++j) {
                            sx0 = std::min(sx0, toks[j].x0); sy0 = std::min(sy0, toks[j].y0);
                            sx1 = std::max(sx1, toks[j].x1); sy1 = std::max(sy1, toks[j].y1);
                        }
                        // Strip trailing sentence punctuation from the last token's char_end
                        size_t c1 = toks[en - 1].c1;
                        while (c1 > toks[st].c0 && (s.text[c1 - 1] == '.' || s.text[c1 - 1] == ',' ||
                                                    s.text[c1 - 1] == ';' || s.text[c1 - 1] == ':')) --c1;
                        const float sw = sx1 - sx0;
                        if (sw >= 12.f && sw <= 0.72f * pg.width && c1 > toks[st].c0) {
                            pg.inline_math.push_back(InlineMathSpan{i, sx0, sy0, sx1, sy1, toks[st].c0, c1});
                        }
                    }
                }
            }
            // A paragraph near the page edge, such as a legal notice, is text: three lines or more under each other, longer than
            // running heads and feet are.
            if (!legacy_math) {
                std::vector<size_t> by(segs.size());
                for (size_t i = 0; i < by.size(); ++i) by[i] = i;
                std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return segs[a].y0 < segs[b].y0; });
                std::vector<char> seen(segs.size(), 0);
                for (size_t a : by) {
                    if (seen[a] || segs[a].text.size() < 60) continue;
                    std::vector<size_t> group{a};
                    size_t chars = segs[a].text.size(), wide = 1;
                    for (bool more = true; more;) {
                        more = false;
                        const auto& u = segs[group.back()];
                        const float h = u.y1 - u.y0;
                        for (size_t i : by) {
                            const auto& s = segs[i];
                            const float gap = s.y0 - u.y1;
                            if (s.y0 <= u.y0 + 0.3f * h || gap < -0.4f * h || gap > 0.4f * h || std::abs(s.x0 - segs[a].x0) > 0.6f * h || s.x1 > segs[a].x1 + h || std::abs(s.y1 - s.y0 - h) > 0.12f * h) continue;
                            group.push_back(i), chars += s.text.size(), wide += s.text.size() >= 60, more = true;
                            break;
                        }
                    }
                    for (size_t i : group) seen[i] = 1;
                    if (group.size() < 3 || wide < 2 || chars < 240) continue;
                    for (size_t i : group) if (auto& role = pg.lines[base + i].role; role == "header" || role == "pagenum") role = pg.boxes[base + i].role = "text";
                }
            }
            // The last line of a paragraph near the page edge is no running head or foot: it goes on from the body line above.
            if (!legacy_math) {
                std::vector<size_t> by(segs.size());
                for (size_t i = 0; i < by.size(); ++i) by[i] = i;
                std::sort(by.begin(), by.end(), [&](size_t a, size_t b) { return segs[a].y0 < segs[b].y0; });
                for (size_t i : by) {
                    if (pg.lines[base + i].role != "header" && pg.lines[base + i].role != "pagenum") continue;
                    const auto& s = segs[i];
                    const float h = s.y1 - s.y0;
                    for (size_t j = 0; j < segs.size(); ++j) {
                        const auto& u = segs[j];
                        const float gap = s.y0 - u.y1, uh = u.y1 - u.y0;
                        if (pg.lines[base + j].role != "text" || u.text.size() < 30 || std::strchr(".:!?", u.text.back())) continue;
                        if (gap < -0.4f * h || gap > 0.5f * h || std::abs(s.x0 - u.x0) > 0.6f * h || s.x1 > u.x1 + h || std::abs(uh - h) > 0.12f * h) continue;
                        pg.lines[base + i].role = pg.boxes[base + i].role = "text";
                        break;
                    }
                }
            }
        }

        pages.push_back(std::move(pg));
        ++pidx;
        pos = pend + 7;
    }
    return pages;
}

}  // namespace binnocr
