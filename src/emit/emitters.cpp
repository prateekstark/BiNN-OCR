#include "emit/emitters.h"

#include <algorithm>
#include <iterator>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace binnocr {

namespace {
const std::unordered_set<std::string>& lexicon() {
    static const std::unordered_set<std::string> lex = [] {
        std::unordered_set<std::string> s;
        for (const char* path : {"models/en_lexicon.txt", "../models/en_lexicon.txt"}) {
            std::ifstream f(path);
            for (std::string w; f && std::getline(f, w);) s.insert(w);
            if (!s.empty()) break;
        }
        return s;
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
            if (rel != "same") {
                doc.blocks.push_back(std::move(blk));
                blk = DocBlock{};
                blk.role = lines[nxt].role;
                blk.page_idx = lines[nxt].page_idx;
            }
            cur = nxt;
        }
        if (!blk.lines.empty()) doc.blocks.push_back(std::move(blk));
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
            default:   out.push_back(ch); break;
        }
    }
    return out;
}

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
       << "\\usepackage{booktabs}\n"
       << "\\usepackage[margin=1in]{geometry}\n"
       << "\\setmainfont{" << font << "}\n"
       << "\\begin{document}\n\n";

    for (const auto& blk : doc.blocks) {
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
                    if (c < r.size()) os << escape_latex(r[c]);
                }
                os << " \\\\\n";
                if (ri == 0) os << "\\midrule\n";
            }
            os << "\\bottomrule\n\\end{tabular}\n\\end{table}\n\n";
            continue;
        }
        const std::string txt = escape_latex(blk.joined_text());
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
        if (s.find(". ") != std::string::npos && !std::isdigit(c0)) return false;
        return true;
    };
    std::string out;
    out.reserve(4096);
    for (const auto& blk : doc.blocks) {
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
        const std::string txt = blk.joined_text();
        if (txt.empty()) continue;
        // De-hyphenate words across block boundaries (e.g. "mean-\n\ning" -> "meaning")
        if (blk.role != "heading" && blk.role != "caption" && blk.role != "footnote" && out.size() >= 4 &&
            out.compare(out.size() - 3, 3, "-\n\n") == 0 && (std::islower(static_cast<unsigned char>(txt.front())) || (std::isdigit(static_cast<unsigned char>(txt.front())) && std::isdigit(static_cast<unsigned char>(out[out.size() - 4]))))) {
            std::string head = out.substr(0, out.size() - 2);
            if (join_hyphen(head, txt)) {
                out = head + txt + "\n\n";
                continue;
            }
        }
        if (blk.role == "heading" && txt.compare(0, 2, "$$") != 0 && is_true_heading(txt)) { out += "## "; out += txt; out += "\n\n"; }
        else if (blk.role == "caption") { out += "*"; out += txt; out += "*\n\n"; }
        else if (blk.role == "footnote") { out += "> "; out += txt; out += "\n\n"; }
        else { out += txt; out += "\n\n"; }
    }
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

std::string emit_json(const Document& doc) {
    std::ostringstream os;
    os << "{\n  \"num_pages\": " << doc.num_pages << ",\n  \"page_sizes\": [";
    for (size_t i = 0; i < doc.page_sizes.size(); ++i)
        os << (i ? ", " : "") << "[" << doc.page_sizes[i].first << "," << doc.page_sizes[i].second << "]";
    os << "],\n  \"blocks\": [\n";
    for (size_t bi = 0; bi < doc.blocks.size(); ++bi) {
        const auto& b = doc.blocks[bi];
        os << "    {\n"
           << "      \"role\": \"" << escape_json(b.role) << "\",\n"
           << "      \"page\": " << b.page_idx << ",\n"
           << "      \"text\": \"" << escape_json(b.joined_text()) << "\",\n";
        float x0 = b.x0, y0 = b.y0, x1 = b.x1, y1 = b.y1;
        if (x1 <= x0 && !b.lines.empty()) {
            x0 = b.lines[0].x0, y0 = b.lines[0].y0, x1 = b.lines[0].x1, y1 = b.lines[0].y1;
            for (const auto& l : b.lines) x0 = std::min(x0, l.x0), y0 = std::min(y0, l.y0), x1 = std::max(x1, l.x1), y1 = std::max(y1, l.y1);
        }
        os << "      \"box\": [" << x0 << "," << y0 << "," << x1 << "," << y1 << "],\n";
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
               << "\",\"conf\":" << l.confidence
               << ",\"box\":[" << l.x0 << "," << l.y0 << "," << l.x1 << "," << l.y1
               << "],\"text\":\"" << escape_json(l.text) << "\"}";
        }
        os << "]\n    }" << (bi + 1 < doc.blocks.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

}  // namespace binnocr
