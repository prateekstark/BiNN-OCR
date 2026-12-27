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

std::vector<int> attach_list_markers(std::vector<DocLine>& lines) {
    std::vector<int> into(lines.size(), -1);
    for (size_t i = 0; i < lines.size(); ++i) {
        DocLine& m = lines[i];
        const std::string t = styles_removed(m.text);
        if (const size_t sp = t.find(' '); sp != std::string::npos && sp + 1 < t.size()) {
            if (marker_kind(t.substr(0, sp)) == 1) m.item = true;
            continue;
        }
        const int kind = marker_kind(t);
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
        l.item = true;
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
            const bool joined = rel == "same" || continues(lines[cur], lines[nxt]);
            if (!joined || lines[nxt].item) {
                doc.blocks.push_back(std::move(blk));
                blk = DocBlock{};
                blk.role = lines[nxt].role;
                blk.page_idx = lines[nxt].page_idx;
            }
            cur = nxt;
        }
        if (!blk.lines.empty()) doc.blocks.push_back(std::move(blk));
    }
    // A short paragraph set entirely in bold is a heading, unless most of the page is bold.
    size_t bold = 0;
    auto all_bold = [](const DocBlock& b) {
        for (const auto& l : b.lines) {
            const std::string& t = l.text;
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

std::string styles_to_markdown(const std::string& t, int drop) {
    return map_styles(t, [&](bool open, int s) {
        s &= ~drop;
        std::string m;
        if (open) {
            if (s & kUnderline) m += "<u>";
            if (s & kStrike) m += "~~";
            if (s & kBold) m += "**";
            if (s & kItalic) m += "*";
        } else {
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
        if (s.find(". ") != std::string::npos && !std::isdigit(c0)) return false;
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
            if (!part.lines.empty()) {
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
                        part += at->second * static_cast<float>(w.size()), n += static_cast<float>(w.size());
                        left.erase(at);
                    }
                    cells.back().push_back(n > 0 ? part / n : 1.f);
                    sum += part, count += n;
                }
            }
        } else {
            for (const auto& l : b.lines) sum += l.confidence * static_cast<float>(l.text.size()), count += static_cast<float>(l.text.size());
        }
        const auto share = [](float v) { return std::round(std::clamp(v, 0.f, 1.f) * 1000.f) / 1000.f; };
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
               << "\",\"conf\":" << l.confidence
               << ",\"box\":[" << l.x0 << "," << l.y0 << "," << l.x1 << "," << l.y1
               << "],\"text\":\"" << escape_json(styles_removed(l.text)) << "\"}";
        }
        os << "]\n    }" << (bi + 1 < doc.blocks.size() ? "," : "") << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
}

}  // namespace binnocr
