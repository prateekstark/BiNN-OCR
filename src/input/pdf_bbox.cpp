#include "input/pdf_bbox.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
};

}  // namespace

std::vector<PdfBboxPage> parse_pdftotext_bbox(const std::string& xml) {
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
        while (cur < pend) {
            auto ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pend) break;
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

            // Group words on the same horizontal baseline into line segments (splitting on gaps > 1.8 * med_h
            // so multi-column lines and table cells stay cleanly separated!)
            std::sort(words.begin(), words.end(), [&](const WordBox& a, const WordBox& b) {
                const float ca = 0.5f * (a.y0 + a.y1), cb = 0.5f * (b.y0 + b.y1);
                if (std::abs(ca - cb) > 0.45f * med_h) return ca < cb;
                return a.x0 < b.x0;
            });

            struct SegTok {
                float x0, y0, x1, y1;
                size_t c0, c1;
                std::string text;
            };
            std::vector<WordBox> segs;
            std::vector<std::vector<SegTok>> seg_toks;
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
            case 0x2205: case 0x2300: append_cmd("\\varnothing"); break;
            case 0x22EF: append_cmd("\\cdots"); break;
            case 0x2225: append_cmd("\\|"); break;
            case 0x2212: out.push_back('-'); break;
            case 0x2026: append_cmd("\\ldots"); break;
            case 0x2032: append_cmd("\\prime"); break;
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
                w.text = unicode_math_to_latex(w_raw.text);
                bool merged = false;
                const float wcy = 0.5f * (w.y0 + w.y1);
                const float wh = std::max(1.f, w.y1 - w.y0);
                for (int i = static_cast<int>(segs.size()) - 1; i >= std::max(0, static_cast<int>(segs.size()) - 6); --i) {
                    auto& s = segs[i];
                    const float scy = 0.5f * (s.y0 + s.y1);
                    const float sh = std::max(1.f, s.y1 - s.y0);
                    const float gap = w.x0 - s.x1;
                    // Subscript / superscript detection on tightly-adjacent short math tokens only
                    // Guard against turning function arguments like "(z)|" or "(z)," into superscripts!
                    const bool bad_script_tok =
                        w.text.empty() || w.text.find('|') != std::string::npos ||
                        w.text.back() == ',' || w.text.back() == '.' || w.text.back() == ';' ||
                        (w.text.front() == '(' && (w.text.back() != ')' || wh > 0.72f * sh));
                    const bool small_tok = (!bad_script_tok && wh <= 0.84f * sh && w.text.size() <= 5 &&
                                            gap >= -0.20f * med_h && gap <= 0.16f * med_h &&
                                            !s.text.empty() && s.text.back() != ' ' &&
                                            s.text.back() != '.' && s.text.back() != ',' && s.text.back() != ':');
                    auto is_single_latex_atom = [](const std::string& t) {
                        if (t.size() == 1) return true;
                        if (t.size() >= 2 && t[0] == '\\') {
                            for (size_t k = 1; k < t.size(); ++k)
                                if (!std::isalpha(static_cast<unsigned char>(t[k]))) return false;
                            return true;
                        }
                        return false;
                    };
                    if (small_tok && wcy > scy + 0.18f * sh && wcy <= scy + 0.75f * sh) {
                        s.x1 = std::max(s.x1, w.x1);
                        const std::string sub = is_single_latex_atom(w.text) ? ("_" + w.text) : ("_{" + w.text + "}");
                        s.text += sub;
                        if (!seg_toks[i].empty()) {
                            auto& lt = seg_toks[i].back();
                            lt.x1 = std::max(lt.x1, w.x1);
                            lt.y0 = std::min(lt.y0, w.y0);
                            lt.y1 = std::max(lt.y1, w.y1);
                            lt.c1 = s.text.size();
                            lt.text += sub;
                        }
                        merged = true;
                        break;
                    }
                    if (small_tok && wcy < scy - 0.18f * sh && wcy >= scy - 0.75f * sh) {
                        s.x1 = std::max(s.x1, w.x1);
                        const std::string sup = is_single_latex_atom(w.text) ? ("^" + w.text) : ("^{" + w.text + "}");
                        s.text += sup;
                        if (!seg_toks[i].empty()) {
                            auto& lt = seg_toks[i].back();
                            lt.x1 = std::max(lt.x1, w.x1);
                            lt.y0 = std::min(lt.y0, w.y0);
                            lt.y1 = std::max(lt.y1, w.y1);
                            lt.c1 = s.text.size();
                            lt.text += sup;
                        }
                        merged = true;
                        break;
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
                    const float max_gap = table_like_gap ? (0.72f * med_h) : (0.95f * med_h);
                    if (!eq_tag_separated && std::abs(wcy - scy) <= 0.45f * med_h && gap >= -0.5f * med_h && gap <= max_gap) {
                        s.x0 = std::min(s.x0, w.x0);
                        s.y0 = std::min(s.y0, w.y0);
                        s.x1 = std::max(s.x1, w.x1);
                        s.y1 = std::max(s.y1, w.y1);
                        const bool close_punct = (gap < 0.40f * med_h) &&
                            (w.text == ";" || w.text == "!" || w.text == "?" || w.text == "," ||
                             w.text == "." || w.text == ":");
                        const bool open_quote = !s.text.empty() && s.text.back() == '"' &&
                            (s.text.size() == 1 || s.text[s.text.size() - 2] == ' ');
                        if (!s.text.empty() && s.text.back() != ' ' && !close_punct && !open_quote) {
                            s.text.push_back(' ');
                        }
                        const size_t c0 = s.text.size();
                        s.text += w.text;
                        seg_toks[i].push_back(SegTok{w.x0, w.y0, w.x1, w.y1, c0, s.text.size(), w.text});
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    seg_toks.push_back({SegTok{w.x0, w.y0, w.x1, w.y1, 0, w.text.size(), w.text}});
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
                const bool near_top = not_title && !dbody && (
                    (s.y1 < 0.068f * pg.height) ||
                    (s.y1 < 0.145f * pg.height &&
                     (small_hf_font || is_page_num_or_short_hf(s.text) || (s.y1 < 0.095f * pg.height && dsteps == 0))));
                const bool near_bot = not_title && !ubody && (
                    (s.y0 > 0.932f * pg.height) ||
                    (s.y0 > 0.855f * pg.height &&
                     (small_hf_font || is_page_num_or_short_hf(s.text) || (s.y0 > 0.895f * pg.height && usteps == 0))));
                if (near_top && s.text.size() < 160) role = "header";
                else if (near_bot && s.text.size() < 160) role = "pagenum";
                else if (h > 1.45f * med_h && s.text.size() < 100) role = "heading";

                LineBox lb;
                lb.id = id; lb.page_id = "p" + std::to_string(pidx); lb.page_idx = pidx;
                lb.role = role; lb.x0 = s.x0; lb.y0 = s.y0; lb.x1 = s.x1; lb.y1 = s.y1;
                pg.boxes.push_back(lb);

                DocLine dl;
                dl.id = id; dl.page_idx = pidx; dl.role = role;
                dl.x0 = s.x0; dl.y0 = s.y0; dl.x1 = s.x1; dl.y1 = s.y1;
                dl.text = s.text; dl.lang = "en"; dl.confidence = 1.0f;
                // Collapse LaTeX pdftotext spaced ellipses: "\cdot \cdot \cdot" -> "\cdots", ". . ." -> "\ldots"
                auto replace_all = [](std::string& str, const std::string& from, const std::string& to) {
                    size_t p = 0;
                    while ((p = str.find(from, p)) != std::string::npos) {
                        str.replace(p, from.size(), to);
                        p += to.size();
                    }
                };
                replace_all(dl.text, "\\cdot \\cdot \\cdot", "\\cdots");
                replace_all(dl.text, ", . . . ,", ", \\ldots ,");
                replace_all(dl.text, ", . . .", ", \\ldots");
                replace_all(dl.text, "+ . . . +", "+ \\ldots +");
                // Standard LaTeX math function names & arrows on math-containing lines (preserve prose/dictionary "→")
                if (dl.text.find('=') != std::string::npos || dl.text.find('\\') != std::string::npos ||
                    dl.text.find("_{") != std::string::npos || dl.text.find("^{") != std::string::npos) {
                    replace_all(dl.text, "\xE2\x86\x92", "\\rightarrow ");
                    replace_all(dl.text, "\xE2\x86\x90", "\\leftarrow ");
                    static const char* kMathFns[] = {"log", "ln", "sin", "cos", "tan", "exp", "det"};
                    for (const char* fn : kMathFns) {
                        const std::string fns(fn);
                        size_t p = 0;
                        while ((p = dl.text.find(fns, p)) != std::string::npos) {
                            const bool left_ok = (p == 0 || (!std::isalpha(static_cast<unsigned char>(dl.text[p - 1])) && dl.text[p - 1] != '\\'));
                            const size_t q = p + fns.size();
                            const bool right_ok = (q < dl.text.size() && (dl.text[q] == '(' || dl.text[q] == '|' ||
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
                if (role == "text" && i < seg_toks.size() && seg_toks[i].size() >= 3) {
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
        }

        pages.push_back(std::move(pg));
        ++pidx;
        pos = pend + 7;
    }
    return pages;
}

}  // namespace binnocr
