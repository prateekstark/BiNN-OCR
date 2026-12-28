#include "input/glyph_math.h"
#include "text/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace binnocr {
namespace {

// ------------------------------------------------------------------ fonts and symbols
enum class Fam { Text, Italic, Letters, Symbols, Ext, Ams, Bbb, Frak, Script, OtherMath };

struct FontInfo { Fam fam = Fam::Text; bool bold = false; bool math() const { return fam != Fam::Text && fam != Fam::Italic; } };

FontInfo classify_font(std::string n) {
    if (n.size() > 7 && n[6] == '+') n = n.substr(7);
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    auto starts = [&](const char* s) { return n.rfind(s, 0) == 0; };
    FontInfo f;
    f.bold = has("bold") || has("cmbx") || has("cmmib") || has("cmbsy") || has("sfbx") || has("medi") || has("rtxb") || has("bx1");
    if (starts("cmex") || has("mathextension") || has("txex") || has("pxex") || has("cmex") || starts("esint") || starts("mtex"))
        f.fam = Fam::Ext;
    else if (starts("cmsy") || starts("cmbsy") || has("mathsymbols") || starts("txsys") || starts("mtsy") ||
             (has("txsy") && !has("txsya") && !has("txsyb")) || (has("pxsy") && !has("pxsya") && !has("pxsyb")))
        f.fam = Fam::Symbols;
    else if (starts("cmmi") || has("mathitalic") || has("txmi") || has("pxmi") || has("pazomath-ital") || starts("mtmi") ||
             has("pazomathbolditalic") || has("fourier-math-letters"))
        f.fam = Fam::Letters;
    else if (has("msbm") || has("txsyb") || has("pxsyb") || has("bbold") || has("dsrom") || has("blackboard") || starts("bbm"))
        f.fam = Fam::Bbb;
    else if (has("msam") || has("txsya") || has("pxsya")) f.fam = Fam::Ams;
    else if (starts("eufm") || starts("eufb") || has("fraktur")) f.fam = Fam::Frak;
    else if (starts("rsfs") || starts("eusm") || starts("eusb") || has("calligra")) f.fam = Fam::Script;
    else if (starts("tex-math") || starts("symbol") || starts("standardsym") || has("mathpi") || has("pazomath") ||
             (has("math") && !has("mathtime")) || starts("wasy") || starts("stmary") || starts("lasy") || starts("mnsymbol"))
        f.fam = Fam::OtherMath;
    else if (has("ital") || has("cmti") || has("sfti") || has("obli") || has("slant") || has("cmsl") || has("sfsl"))
        f.fam = Fam::Italic;
    return f;
}

enum class K { Ord, Bin, Rel, Open, Close, Punct, Op, Int, Radical, Accent, Piece, Word };

struct Sym { const char* tex; K k; };

const std::unordered_map<std::string, Sym>& name_table() {
    static const std::unordered_map<std::string, Sym> t = {
        {"alpha", {"\\alpha", K::Ord}}, {"beta", {"\\beta", K::Ord}}, {"gamma", {"\\gamma", K::Ord}}, {"delta", {"\\delta", K::Ord}},
        {"epsilon1", {"\\epsilon", K::Ord}}, {"epsilon", {"\\varepsilon", K::Ord}}, {"zeta", {"\\zeta", K::Ord}}, {"eta", {"\\eta", K::Ord}},
        {"theta", {"\\theta", K::Ord}}, {"theta1", {"\\vartheta", K::Ord}}, {"iota", {"\\iota", K::Ord}}, {"kappa", {"\\kappa", K::Ord}},
        {"lambda", {"\\lambda", K::Ord}}, {"mu", {"\\mu", K::Ord}}, {"nu", {"\\nu", K::Ord}}, {"xi", {"\\xi", K::Ord}}, {"pi", {"\\pi", K::Ord}},
        {"pi1", {"\\varpi", K::Ord}}, {"rho", {"\\rho", K::Ord}}, {"rho1", {"\\varrho", K::Ord}}, {"sigma", {"\\sigma", K::Ord}},
        {"sigma1", {"\\varsigma", K::Ord}}, {"tau", {"\\tau", K::Ord}}, {"upsilon", {"\\upsilon", K::Ord}}, {"phi", {"\\phi", K::Ord}},
        {"phi1", {"\\varphi", K::Ord}}, {"chi", {"\\chi", K::Ord}}, {"psi", {"\\psi", K::Ord}}, {"omega", {"\\omega", K::Ord}},
        {"Gamma", {"\\Gamma", K::Ord}}, {"Delta", {"\\Delta", K::Ord}}, {"Theta", {"\\Theta", K::Ord}}, {"Lambda", {"\\Lambda", K::Ord}},
        {"Xi", {"\\Xi", K::Ord}}, {"Pi", {"\\Pi", K::Ord}}, {"Sigma", {"\\Sigma", K::Ord}}, {"Upsilon", {"\\Upsilon", K::Ord}},
        {"Phi", {"\\Phi", K::Ord}}, {"Psi", {"\\Psi", K::Ord}}, {"Omega", {"\\Omega", K::Ord}}, {"lscript", {"\\ell", K::Ord}},
        {"partialdiff", {"\\partial", K::Ord}}, {"infinity", {"\\infty", K::Ord}}, {"nabla", {"\\nabla", K::Ord}}, {"gradient", {"\\nabla", K::Ord}},
        {"universal", {"\\forall", K::Ord}}, {"existential", {"\\exists", K::Ord}}, {"logicalnot", {"\\neg", K::Ord}}, {"emptyset", {"\\emptyset", K::Ord}},
        {"Rfractur", {"\\Re", K::Ord}}, {"Ifractur", {"\\Im", K::Ord}}, {"aleph", {"\\aleph", K::Ord}}, {"weierstrass", {"\\wp", K::Ord}},
        {"latticetop", {"\\top", K::Ord}}, {"perpendicular", {"\\perp", K::Ord}}, {"dotlessi", {"\\imath", K::Ord}}, {"dotlessj", {"\\jmath", K::Ord}},
        {"prime", {"\\prime", K::Ord}}, {"minute", {"\\prime", K::Ord}}, {"planckover2pi", {"\\hbar", K::Ord}}, {"planckover2pi1", {"\\hbar", K::Ord}},
        {"square", {"\\square", K::Ord}}, {"squaresolid", {"\\blacksquare", K::Ord}}, {"angle", {"\\angle", K::Ord}}, {"triangle", {"\\triangle", K::Ord}},
        {"flat", {"\\flat", K::Ord}}, {"natural", {"\\natural", K::Ord}}, {"sharp", {"\\sharp", K::Ord}}, {"club", {"\\clubsuit", K::Ord}},
        {"diamondmath", {"\\diamond", K::Bin}}, {"triangleinv", {"\\bigtriangledown", K::Bin}}, {"dagger", {"\\dagger", K::Bin}},
        {"daggerdbl", {"\\ddagger", K::Bin}}, {"section", {"\\S", K::Ord}}, {"paragraph", {"\\P", K::Ord}},
        {"minus", {"-", K::Bin}}, {"plus", {"+", K::Bin}}, {"plusminus", {"\\pm", K::Bin}}, {"minusplus", {"\\mp", K::Bin}},
        {"multiply", {"\\times", K::Bin}}, {"divide", {"\\div", K::Bin}}, {"periodcentered", {"\\cdot", K::Bin}}, {"asteriskmath", {"*", K::Bin}},
        {"openbullet", {"\\circ", K::Bin}}, {"bullet", {"\\bullet", K::Bin}}, {"star", {"\\star", K::Bin}}, {"union", {"\\cup", K::Bin}},
        {"intersection", {"\\cap", K::Bin}}, {"logicaland", {"\\wedge", K::Bin}}, {"logicalor", {"\\vee", K::Bin}}, {"unionmulti", {"\\uplus", K::Bin}},
        {"unionsq", {"\\sqcup", K::Bin}}, {"intersectionsq", {"\\sqcap", K::Bin}}, {"circleplus", {"\\oplus", K::Bin}}, {"circleminus", {"\\ominus", K::Bin}},
        {"circlemultiply", {"\\otimes", K::Bin}}, {"circledivide", {"\\oslash", K::Bin}}, {"circledot", {"\\odot", K::Bin}}, {"backslash", {"\\setminus", K::Bin}},
        {"wreathproduct", {"\\wr", K::Bin}}, {"coproduct", {"\\amalg", K::Bin}}, {"multicloseleft", {"\\ltimes", K::Bin}}, {"multicloseright", {"\\rtimes", K::Bin}},
        {"squaremultiply", {"\\boxtimes", K::Bin}}, {"squareplus", {"\\boxplus", K::Bin}}, {"circleasterisk", {"\\circledast", K::Bin}},
        {"equal", {"=", K::Rel}}, {"less", {"<", K::Rel}}, {"greater", {">", K::Rel}}, {"lessequal", {"\\leq", K::Rel}}, {"greaterequal", {"\\geq", K::Rel}},
        {"lessorequalslant", {"\\leqslant", K::Rel}}, {"greaterorequalslant", {"\\geqslant", K::Rel}}, {"notequal", {"\\neq", K::Rel}},
        {"similar", {"\\sim", K::Rel}}, {"similarequal", {"\\simeq", K::Rel}}, {"approxequal", {"\\approx", K::Rel}}, {"equivalence", {"\\equiv", K::Rel}},
        {"equivasymptotic", {"\\asymp", K::Rel}}, {"proportional", {"\\propto", K::Rel}}, {"element", {"\\in", K::Rel}}, {"owner", {"\\ni", K::Rel}},
        {"notelement", {"\\notin", K::Rel}}, {"propersubset", {"\\subset", K::Rel}}, {"propersuperset", {"\\supset", K::Rel}},
        {"reflexsubset", {"\\subseteq", K::Rel}}, {"reflexsuperset", {"\\supseteq", K::Rel}}, {"subsetsqequal", {"\\sqsubseteq", K::Rel}},
        {"supersetsqequal", {"\\sqsupseteq", K::Rel}}, {"precedes", {"\\prec", K::Rel}}, {"follows", {"\\succ", K::Rel}},
        {"precedesequal", {"\\preceq", K::Rel}}, {"followsequal", {"\\succeq", K::Rel}}, {"lessmuch", {"\\ll", K::Rel}}, {"greatermuch", {"\\gg", K::Rel}},
        {"turnstileleft", {"\\vdash", K::Rel}}, {"turnstileright", {"\\dashv", K::Rel}}, {"arrowleft", {"\\leftarrow", K::Rel}},
        {"arrowright", {"\\to", K::Rel}}, {"arrowup", {"\\uparrow", K::Rel}}, {"arrowdown", {"\\downarrow", K::Rel}},
        {"arrowboth", {"\\leftrightarrow", K::Rel}}, {"arrowdblleft", {"\\Leftarrow", K::Rel}}, {"arrowdblright", {"\\Rightarrow", K::Rel}},
        {"arrowdblboth", {"\\Leftrightarrow", K::Rel}}, {"arrownortheast", {"\\nearrow", K::Rel}}, {"arrowsoutheast", {"\\searrow", K::Rel}},
        {"arrowtailright", {"\\rightarrowtail", K::Rel}}, {"arrowdblheadright", {"\\twoheadrightarrow", K::Rel}},
        {"lessorsimilar", {"\\lesssim", K::Rel}}, {"greaterorsimilar", {"\\gtrsim", K::Rel}}, {"trianglelefteq", {"\\trianglelefteq", K::Rel}},
        {"triangleleftequal", {"\\trianglelefteq", K::Rel}}, {"trianglerightequal", {"\\trianglerighteq", K::Rel}},
        {"colon", {":", K::Rel}}, {"shortrightarrow", {"\\to", K::Rel}}, {"intercal", {"\\intercal", K::Bin}}, {"congruent", {"\\cong", K::Rel}}, {"definequal", {"\\triangleq", K::Rel}}, {"harpoonrightup", {"\\rightharpoonup", K::Rel}},
        {"parenleft", {"(", K::Open}}, {"parenright", {")", K::Close}}, {"bracketleft", {"[", K::Open}}, {"bracketright", {"]", K::Close}},
        {"braceleft", {"\\{", K::Open}}, {"braceright", {"\\}", K::Close}}, {"angbracketleft", {"\\langle", K::Open}}, {"angbracketright", {"\\rangle", K::Close}},
        {"floorleft", {"\\lfloor", K::Open}}, {"floorright", {"\\rfloor", K::Close}}, {"ceilingleft", {"\\lceil", K::Open}}, {"ceilingright", {"\\rceil", K::Close}},
        {"bar", {"|", K::Ord}}, {"bardbl", {"\\|", K::Ord}}, {"slash", {"/", K::Ord}}, {"exclam", {"!", K::Close}}, {"question", {"?", K::Close}},
        {"comma", {",", K::Punct}}, {"semicolon", {";", K::Punct}}, {"period", {".", K::Punct}}, {"asterisk", {"*", K::Bin}}, {"percent", {"\\%", K::Ord}},
        {"ampersand", {"\\&", K::Ord}}, {"numbersign", {"\\#", K::Ord}}, {"dollar", {"\\$", K::Ord}},
        {"radical", {"\\sqrt", K::Radical}}, {"contintegral", {"\\oint", K::Int}}, {"integral", {"\\int", K::Int}},
        {"summation", {"\\sum", K::Op}}, {"product", {"\\prod", K::Op}},
        {"circumflex", {"\\hat", K::Accent}}, {"tilde", {"\\tilde", K::Accent}}, {"macron", {"\\bar", K::Accent}}, {"dotaccent", {"\\dot", K::Accent}},
        {"dieresis", {"\\ddot", K::Accent}}, {"vector", {"\\vec", K::Accent}}, {"caron", {"\\check", K::Accent}}, {"breve", {"\\breve", K::Accent}},
        {"acute", {"\\acute", K::Accent}}, {"grave", {"\\grave", K::Accent}}, {"ring", {"\\mathring", K::Accent}},
        {"hatwide", {"\\widehat", K::Accent}}, {"hatwider", {"\\widehat", K::Accent}}, {"hatwidest", {"\\widehat", K::Accent}},
        {"tildewide", {"\\widetilde", K::Accent}}, {"tildewider", {"\\widetilde", K::Accent}}, {"tildewidest", {"\\widetilde", K::Accent}},
    };
    return t;
}

const std::unordered_map<uint32_t, Sym>& uni_table() {
    static const std::unordered_map<uint32_t, Sym> t = {
        {0x3B1, {"\\alpha", K::Ord}}, {0x3B2, {"\\beta", K::Ord}}, {0x3B3, {"\\gamma", K::Ord}}, {0x3B4, {"\\delta", K::Ord}},
        {0x3B5, {"\\varepsilon", K::Ord}}, {0x3F5, {"\\epsilon", K::Ord}}, {0x3B6, {"\\zeta", K::Ord}}, {0x3B7, {"\\eta", K::Ord}}, {0x3B8, {"\\theta", K::Ord}},
        {0x3D1, {"\\vartheta", K::Ord}}, {0x3B9, {"\\iota", K::Ord}}, {0x3BA, {"\\kappa", K::Ord}}, {0x3BB, {"\\lambda", K::Ord}}, {0x3BC, {"\\mu", K::Ord}},
        {0xB5, {"\\mu", K::Ord}}, {0x3BD, {"\\nu", K::Ord}}, {0x3BE, {"\\xi", K::Ord}}, {0x3C0, {"\\pi", K::Ord}}, {0x3C1, {"\\rho", K::Ord}},
        {0x3F1, {"\\varrho", K::Ord}}, {0x3C3, {"\\sigma", K::Ord}}, {0x3C2, {"\\varsigma", K::Ord}}, {0x3C4, {"\\tau", K::Ord}}, {0x3C5, {"\\upsilon", K::Ord}},
        {0x3D5, {"\\phi", K::Ord}}, {0x3C6, {"\\varphi", K::Ord}}, {0x3C7, {"\\chi", K::Ord}}, {0x3C8, {"\\psi", K::Ord}}, {0x3C9, {"\\omega", K::Ord}},
        {0x393, {"\\Gamma", K::Ord}}, {0x394, {"\\Delta", K::Ord}}, {0x2206, {"\\Delta", K::Ord}}, {0x398, {"\\Theta", K::Ord}}, {0x39B, {"\\Lambda", K::Ord}},
        {0x39E, {"\\Xi", K::Ord}}, {0x3A0, {"\\Pi", K::Ord}}, {0x3A3, {"\\Sigma", K::Ord}}, {0x3A5, {"\\Upsilon", K::Ord}}, {0x3A6, {"\\Phi", K::Ord}},
        {0x3A8, {"\\Psi", K::Ord}}, {0x3A9, {"\\Omega", K::Ord}}, {0x2126, {"\\Omega", K::Ord}},
        {0x2113, {"\\ell", K::Ord}}, {0x2202, {"\\partial", K::Ord}}, {0x221E, {"\\infty", K::Ord}}, {0x2207, {"\\nabla", K::Ord}}, {0x2200, {"\\forall", K::Ord}},
        {0x2203, {"\\exists", K::Ord}}, {0xAC, {"\\neg", K::Ord}}, {0x2205, {"\\emptyset", K::Ord}}, {0x211C, {"\\Re", K::Ord}}, {0x2111, {"\\Im", K::Ord}},
        {0x2135, {"\\aleph", K::Ord}}, {0x22A4, {"\\top", K::Ord}}, {0x22A5, {"\\perp", K::Ord}}, {0x2032, {"\\prime", K::Ord}}, {0x210F, {"\\hbar", K::Ord}},
        {0x25A1, {"\\square", K::Ord}}, {0x2220, {"\\angle", K::Ord}}, {0x25B3, {"\\triangle", K::Ord}}, {0x2020, {"\\dagger", K::Bin}},
        {0x2212, {"-", K::Bin}}, {0xB1, {"\\pm", K::Bin}}, {0x2213, {"\\mp", K::Bin}}, {0xD7, {"\\times", K::Bin}}, {0xF7, {"\\div", K::Bin}},
        {0xB7, {"\\cdot", K::Bin}}, {0x22C5, {"\\cdot", K::Bin}}, {0x2217, {"*", K::Bin}}, {0x2218, {"\\circ", K::Bin}}, {0x25E6, {"\\circ", K::Bin}},
        {0x2022, {"\\bullet", K::Bin}}, {0x22C6, {"\\star", K::Bin}}, {0x222A, {"\\cup", K::Bin}}, {0x2229, {"\\cap", K::Bin}}, {0x2227, {"\\wedge", K::Bin}},
        {0x2228, {"\\vee", K::Bin}}, {0x2295, {"\\oplus", K::Bin}}, {0x2296, {"\\ominus", K::Bin}}, {0x2297, {"\\otimes", K::Bin}}, {0x2299, {"\\odot", K::Bin}},
        {0x2216, {"\\setminus", K::Bin}}, {0x22C9, {"\\ltimes", K::Bin}}, {0x22CA, {"\\rtimes", K::Bin}}, {0x22A0, {"\\boxtimes", K::Bin}}, {0x229B, {"\\circledast", K::Bin}},
        {0x2264, {"\\leq", K::Rel}}, {0x2265, {"\\geq", K::Rel}}, {0x2A7D, {"\\leqslant", K::Rel}}, {0x2A7E, {"\\geqslant", K::Rel}}, {0x2260, {"\\neq", K::Rel}},
        {0x223C, {"\\sim", K::Rel}}, {0x2243, {"\\simeq", K::Rel}}, {0x2245, {"\\cong", K::Rel}}, {0x2248, {"\\approx", K::Rel}}, {0x2261, {"\\equiv", K::Rel}},
        {0x221D, {"\\propto", K::Rel}}, {0x2208, {"\\in", K::Rel}}, {0x2209, {"\\notin", K::Rel}}, {0x220B, {"\\ni", K::Rel}}, {0x2282, {"\\subset", K::Rel}},
        {0x2283, {"\\supset", K::Rel}}, {0x2286, {"\\subseteq", K::Rel}}, {0x2287, {"\\supseteq", K::Rel}}, {0x228A, {"\\subsetneq", K::Rel}},
        {0x227A, {"\\prec", K::Rel}}, {0x227B, {"\\succ", K::Rel}}, {0x2AAF, {"\\preceq", K::Rel}}, {0x2AB0, {"\\succeq", K::Rel}}, {0x227C, {"\\preceq", K::Rel}},
        {0x227D, {"\\succeq", K::Rel}}, {0x226A, {"\\ll", K::Rel}}, {0x226B, {"\\gg", K::Rel}}, {0x2272, {"\\lesssim", K::Rel}}, {0x2273, {"\\gtrsim", K::Rel}},
        {0x22A2, {"\\vdash", K::Rel}}, {0x22A8, {"\\models", K::Rel}}, {0x2190, {"\\leftarrow", K::Rel}}, {0x2192, {"\\to", K::Rel}}, {0x2191, {"\\uparrow", K::Rel}},
        {0x2193, {"\\downarrow", K::Rel}}, {0x2194, {"\\leftrightarrow", K::Rel}}, {0x21D0, {"\\Leftarrow", K::Rel}}, {0x21D2, {"\\Rightarrow", K::Rel}},
        {0x21D4, {"\\Leftrightarrow", K::Rel}}, {0x21A6, {"\\mapsto", K::Rel}}, {0x21AA, {"\\hookrightarrow", K::Rel}}, {0x27F6, {"\\longrightarrow", K::Rel}},
        {0x21A3, {"\\rightarrowtail", K::Rel}}, {0x21A0, {"\\twoheadrightarrow", K::Rel}}, {0x225C, {"\\triangleq", K::Rel}}, {0x2254, {":=", K::Rel}},
        {0x22B4, {"\\trianglelefteq", K::Rel}}, {0x2223, {"|", K::Ord}}, {0x2225, {"\\|", K::Ord}}, {0x2016, {"\\|", K::Ord}},
        {0x27E8, {"\\langle", K::Open}}, {0x27E9, {"\\rangle", K::Close}}, {0x2329, {"\\langle", K::Open}}, {0x232A, {"\\rangle", K::Close}},
        {0x230A, {"\\lfloor", K::Open}}, {0x230B, {"\\rfloor", K::Close}}, {0x2308, {"\\lceil", K::Open}}, {0x2309, {"\\rceil", K::Close}},
        {0x2211, {"\\sum", K::Op}}, {0x220F, {"\\prod", K::Op}}, {0x2210, {"\\coprod", K::Op}}, {0x22C3, {"\\bigcup", K::Op}}, {0x22C2, {"\\bigcap", K::Op}},
        {0x2A01, {"\\bigoplus", K::Op}}, {0x2A02, {"\\bigotimes", K::Op}}, {0x22C0, {"\\bigwedge", K::Op}}, {0x22C1, {"\\bigvee", K::Op}},
        {0x222B, {"\\int", K::Int}}, {0x222C, {"\\iint", K::Int}}, {0x222D, {"\\iiint", K::Int}}, {0x222E, {"\\oint", K::Int}}, {0x221A, {"\\sqrt", K::Radical}},
        {0x2026, {"\\ldots", K::Ord}}, {0x22EF, {"\\cdots", K::Ord}}, {0x22EE, {"\\vdots", K::Ord}}, {0x22F1, {"\\ddots", K::Ord}},
        {0x302, {"\\hat", K::Accent}}, {0x2C6, {"\\hat", K::Accent}}, {0x303, {"\\tilde", K::Accent}}, {0x2DC, {"\\tilde", K::Accent}}, {0x304, {"\\bar", K::Accent}},
        {0xAF, {"\\bar", K::Accent}}, {0x2C9, {"\\bar", K::Accent}}, {0x307, {"\\dot", K::Accent}}, {0x2D9, {"\\dot", K::Accent}}, {0x308, {"\\ddot", K::Accent}},
        {0xA8, {"\\ddot", K::Accent}}, {0x20D7, {"\\vec", K::Accent}}, {0x30C, {"\\check", K::Accent}}, {0x2C7, {"\\check", K::Accent}},
        {'=', {"=", K::Rel}}, {'<', {"<", K::Rel}}, {'>', {">", K::Rel}}, {'+', {"+", K::Bin}}, {'-', {"-", K::Bin}}, {'*', {"*", K::Bin}}, {'/', {"/", K::Ord}},
        {'(', {"(", K::Open}}, {')', {")", K::Close}}, {'[', {"[", K::Open}}, {']', {"]", K::Close}}, {'{', {"\\{", K::Open}}, {'}', {"\\}", K::Close}},
        {'|', {"|", K::Ord}}, {',', {",", K::Punct}}, {';', {";", K::Punct}}, {':', {":", K::Rel}}, {'.', {".", K::Punct}}, {'!', {"!", K::Close}}, {'?', {"?", K::Close}},
        {'%', {"\\%", K::Ord}}, {'&', {"\\&", K::Ord}}, {'#', {"\\#", K::Ord}}, {'$', {"\\$", K::Ord}},
    };
    return t;
}

// Big delimiters and operators of the TeX extension font: base name + size suffix. `h` is the total height in em.
struct ExtGlyph { const char* tex; K k; float h; const char* piece; };

bool ext_glyph(const std::string& n, ExtGlyph& out) {
    static const std::vector<std::pair<std::string, std::pair<const char*, K>>> delims = {
        {"parenleft", {"(", K::Open}}, {"parenright", {")", K::Close}}, {"bracketleft", {"[", K::Open}}, {"bracketright", {"]", K::Close}},
        {"braceleft", {"\\{", K::Open}}, {"braceright", {"\\}", K::Close}}, {"angbracketleft", {"\\langle", K::Open}}, {"angbracketright", {"\\rangle", K::Close}},
        {"floorleft", {"\\lfloor", K::Open}}, {"floorright", {"\\rfloor", K::Close}}, {"ceilingleft", {"\\lceil", K::Open}}, {"ceilingright", {"\\rceil", K::Close}},
        {"slash", {"/", K::Ord}}, {"backslash", {"\\backslash", K::Ord}}, {"radical", {"\\sqrt", K::Radical}}, {"vextendsingle", {"|", K::Ord}}, {"vextenddouble", {"\\|", K::Ord}},
    };
    for (const auto& [base, d] : delims) {
        if (n.rfind(base, 0) != 0) continue;
        const std::string suf = n.substr(base.size());
        out.tex = d.first; out.k = d.second; out.piece = "";
        if (suf == "big") out.h = 1.2f;
        else if (suf == "Big") out.h = 1.8f;
        else if (suf == "bigg") out.h = 2.4f;
        else if (suf == "Bigg") out.h = 3.0f;
        else if (suf.empty() && base[0] == 'v') { out.h = 0.6f; out.k = K::Piece; out.piece = "v"; }
        else if (suf == "tp" || suf == "bt") { out.h = base.rfind("brace", 0) == 0 ? 0.9f : 1.8f; out.k = K::Piece; out.piece = suf == "tp" ? "t" : "b"; }
        else if (suf == "mid") { out.h = 1.8f; out.k = K::Piece; out.piece = "m"; }
        else if (suf == "ex") { out.h = 0.6f; out.k = K::Piece; out.piece = "e"; }
        else return false;
        return true;
    }
    if (n == "braceex") { out = {"", K::Piece, 0.3f, "e"}; return true; }
    static const std::vector<std::pair<std::string, std::pair<const char*, K>>> ops = {
        {"summation", {"\\sum", K::Op}}, {"product", {"\\prod", K::Op}}, {"coproduct", {"\\coprod", K::Op}}, {"integral", {"\\int", K::Int}},
        {"contintegral", {"\\oint", K::Int}}, {"union", {"\\bigcup", K::Op}}, {"intersection", {"\\bigcap", K::Op}}, {"unionmulti", {"\\biguplus", K::Op}},
        {"logicaland", {"\\bigwedge", K::Op}}, {"logicalor", {"\\bigvee", K::Op}}, {"circleplus", {"\\bigoplus", K::Op}},
        {"circlemultiply", {"\\bigotimes", K::Op}}, {"circledot", {"\\bigodot", K::Op}}, {"unionsq", {"\\bigsqcup", K::Op}},
    };
    for (const auto& [base, d] : ops) {
        const bool txt = n == base + "text", dis = n == base + "display";
        if (!txt && !dis) continue;
        out.tex = d.first; out.k = d.second; out.piece = "";
        out.h = d.second == K::Int ? (dis ? 2.22f : 1.11f) : (dis ? 1.4f : 1.0f);
        return true;
    }
    return false;
}

const std::unordered_set<std::string>& func_names() {
    static const std::unordered_set<std::string> f = {
        "sin", "cos", "tan", "cot", "sec", "csc", "sinh", "cosh", "tanh", "coth", "arcsin", "arccos", "arctan", "log", "ln", "lg", "exp",
        "lim", "limsup", "liminf", "max", "min", "sup", "inf", "det", "dim", "ker", "deg", "gcd", "hom", "arg", "Pr"};
    return f;
}
bool limit_func(const std::string& w) {
    static const std::unordered_set<std::string> f = {"lim", "limsup", "liminf", "max", "min", "sup", "inf", "det", "gcd", "Pr", "argmax", "argmin", "maximize", "minimize", "subjectto"};
    return f.count(w) > 0;
}

// ------------------------------------------------------------------ layout elements
struct El {
    float x0 = 0, x1 = 0, top = 0, bot = 0, base = 0, size = 0;  // y grows downwards
    K k = K::Ord;
    std::string tex;
    std::string raw;            // plain letters (roman words, function names)
    bool strong = false;        // set in a math font or composite: proves math mode
    bool weak = false;          // may belong to math (digits, parentheses, operators in a text font)
    bool letter = false;        // text-font letter
    bool italic = false;
    bool bold = false;
    bool tall = false;          // big delimiter / big operator: centred on the axis, baseline is derived
    bool scripts = false;       // has sub/superscripts attached
    bool word_base = false;     // was a text-font letter or word before scripts were attached (raw is kept)
    float axis = -1e9f;         // fraction bar position, if any
    float closer_h = 0;         // same, once scripts have been attached to the delimiter
    float delim_h = 0;          // height of a big delimiter in em, 0 for everything else
    bool moved = false;         // continued from the next text line
    std::string piece;
    std::vector<int> g;         // glyph indices
    float cx() const { return 0.5f * (x0 + x1); }
    float cy() const { return 0.5f * (top + bot); }
    float h() const { return bot - top; }
};

std::string utf8(uint32_t c) {
    std::string s;
    if (c < 0x80) s += static_cast<char>(c);
    else if (c < 0x800) { s += static_cast<char>(0xC0 | (c >> 6)); s += static_cast<char>(0x80 | (c & 63)); }
    else if (c < 0x10000) { s += static_cast<char>(0xE0 | (c >> 12)); s += static_cast<char>(0x80 | ((c >> 6) & 63)); s += static_cast<char>(0x80 | (c & 63)); }
    else { s += static_cast<char>(0xF0 | (c >> 18)); s += static_cast<char>(0x80 | ((c >> 12) & 63)); s += static_cast<char>(0x80 | ((c >> 6) & 63)); s += static_cast<char>(0x80 | (c & 63)); }
    return s;
}

// Largest distance between a fraction bar and the glyphs above / below it (TeX: text style is tighter).
float bar_gap(const El& e, float body, bool above) { return e.size < 0.85f * body ? 0.5f * e.size : (above ? 0.56f : 0.5f) * e.size; }

bool ascii_alpha(uint32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

// Mathematical Alphanumeric Symbols -> ASCII letter/digit + style command.
bool math_alnum(uint32_t c, uint32_t& base, const char*& style) {
    switch (c) {
        case 0x210E: base = 'h'; style = ""; return true;
        case 0x2102: base = 'C'; style = "\\mathbb"; return true;
        case 0x210D: base = 'H'; style = "\\mathbb"; return true;
        case 0x2115: base = 'N'; style = "\\mathbb"; return true;
        case 0x2119: base = 'P'; style = "\\mathbb"; return true;
        case 0x211A: base = 'Q'; style = "\\mathbb"; return true;
        case 0x211D: base = 'R'; style = "\\mathbb"; return true;
        case 0x2124: base = 'Z'; style = "\\mathbb"; return true;
        case 0x210B: base = 'H'; style = "\\mathcal"; return true;
        case 0x2112: base = 'L'; style = "\\mathcal"; return true;
        case 0x211B: base = 'R'; style = "\\mathcal"; return true;
        case 0x2130: base = 'E'; style = "\\mathcal"; return true;
        case 0x2131: base = 'F'; style = "\\mathcal"; return true;
        case 0x2133: base = 'M'; style = "\\mathcal"; return true;
        case 0x212C: base = 'B'; style = "\\mathcal"; return true;
        case 0x2110: base = 'I'; style = "\\mathcal"; return true;
        default: break;
    }
    if (c < 0x1D400 || c > 0x1D7FF) return false;
    static const char* st[] = {"\\mathbf", "", "\\boldsymbol", "\\mathcal", "\\mathcal", "\\mathfrak", "\\mathbb", "\\mathfrak",
                               "\\mathsf", "\\mathsf", "\\mathsf", "\\mathsf", "\\mathtt"};
    if (c < 0x1D6A4) {
        const uint32_t k = c - 0x1D400, i = k % 52;
        base = i < 26 ? 'A' + i : 'a' + i - 26;
        style = st[k / 52];
        return true;
    }
    if (c >= 0x1D6A8 && c < 0x1D7CB) {
        const uint32_t k = c - 0x1D6A8, i = k % 58;
        style = "";
        if (i < 25) base = 0x391 + i;
        else if (i == 25) base = 0x2207;
        else if (i < 51) base = 0x3B1 + i - 26;
        else { static const uint32_t v[] = {0x2202, 0x3F5, 0x3D1, 0x3BA, 0x3D5, 0x3F1, 0x3C0}; base = v[i - 51]; }
        return true;
    }
    if (c >= 0x1D7CE) { base = '0' + (c - 0x1D7CE) % 10; style = c < 0x1D7D8 ? "\\mathbf" : ""; return true; }
    return false;
}

El make_el(const PdfGlyph& g, int idx, const FontInfo& f) {
    El e;
    e.x0 = g.x; e.x1 = g.x + g.adv; e.base = g.base; e.size = g.size;
    e.g = {idx};
    e.bold = f.bold;
    e.italic = f.fam == Fam::Italic;
    float up = 0.70f, dn = 0.f;
    uint32_t c = g.uni;
    ExtGlyph x;
    if ((f.fam == Fam::Ext || f.fam == Fam::OtherMath) && ext_glyph(g.name, x)) {
        e.tex = x.tex; e.k = x.k; e.piece = x.piece; e.strong = true; e.tall = true;
        e.top = g.base; e.bot = g.base + x.h * g.size;  // TeX extension glyphs hang from their origin
        e.base = e.cy() + 0.25f * g.size;
        if (e.k == K::Open || e.k == K::Close || (e.k == K::Ord && x.h > 1)) e.delim_h = x.h;
        return e;
    }
    uint32_t mb = 0;
    const char* style = "";
    if (math_alnum(c, mb, style)) {
        e.strong = true;
        c = mb;
        if (ascii_alpha(c) || (c >= '0' && c <= '9')) {
            e.tex = *style ? std::string(style) + "{" + utf8(c) + "}" : utf8(c);
            e.top = g.base - 0.7f * g.size; e.bot = g.base;
            return e;
        }
    }
    if (!f.math() && g.text.size() > 1 && ascii_alpha(static_cast<unsigned char>(g.text[0])) && ascii_alpha(static_cast<unsigned char>(g.text[1]))) {
        e.tex = e.raw = g.text;  // fi, fl, ffi
        e.letter = true;
        e.k = K::Word;
        e.top = g.base - 0.7f * g.size; e.bot = g.base;
        return e;
    }
    const bool single = g.name.size() == 1 && ascii_alpha(static_cast<unsigned char>(g.name[0]));
    if (single) c = static_cast<unsigned char>(g.name[0]);
    const Sym* s = nullptr;
    if (!single && !g.name.empty()) {
        auto it = name_table().find(g.name);
        if (it != name_table().end()) s = &it->second;
    }
    if (!s && !single) {
        auto it = uni_table().find(c);
        if (it != uni_table().end()) s = &it->second;
    }
    if (f.fam == Fam::Bbb && g.name == "hatwide") s = &name_table().at("hatwide");
    if (g.name == "negationslash" || c == 0x338) { e.tex = "\\not"; e.k = K::Rel; e.strong = true; e.x1 = std::max(e.x1, e.x0 + 0.1f); }
    else if (g.name == "mapsto") { e.tex = "\\mapstochar"; e.k = K::Rel; e.strong = true; }
    else if (g.name == "arrowhookleft") { e.tex = "\\lhook"; e.k = K::Rel; e.strong = true; }
    else if (s) {
        e.tex = s->tex; e.k = s->k;
        const bool plain_text = !f.math() && c < 0x80;
        e.strong = !plain_text && !(e.k == K::Accent && !f.math());
        e.weak = plain_text;
        if (!f.math() && (c == 0xB7 || c == 0x2022 || c == 0x2020 || c == 0xAC || c == 0x2026 || g.name == "section" || g.name == "paragraph" ||
                          g.name == "bullet" || g.name == "dagger" || g.name == "daggerdbl")) { e.strong = false; e.weak = c == 0x2026; }
        if (f.fam == Fam::Symbols && (g.name == "bullet" || g.name == "section" || g.name == "paragraph" || g.name == "dagger")) { e.strong = false; e.weak = true; }
        if (e.k == K::Open || e.k == K::Close || e.tex == "|" || e.tex == "\\|" || e.tex == "/") { up = 0.75f; dn = 0.25f; }
        else if (e.k == K::Rel || e.k == K::Bin) { up = 0.55f; dn = 0.05f; }
        else if (e.k == K::Punct) { up = 0.12f; dn = 0.15f; }
        else if (e.k == K::Radical) {  // cmsy radical hangs from its origin like the extension font
            e.top = g.base - 0.04f * g.size; e.bot = g.base + 0.96f * g.size; e.tall = true; e.base = e.cy() + 0.25f * g.size;
            return e;
        } else if (e.k == K::Accent) { up = 0.75f; dn = -0.5f; }
        else if (e.k == K::Op || e.k == K::Int) { up = 0.75f; dn = 0.25f; }
        else if (e.tex == "\\prime") { up = 0.55f; dn = 0.f; }
    } else if (ascii_alpha(c)) {
        const std::string ch = utf8(c);
        const bool upper = c < 'a';
        switch (f.fam) {
            case Fam::Letters: e.tex = f.bold ? "\\boldsymbol{" + ch + "}" : ch; e.strong = true; break;
            case Fam::Symbols: e.tex = "\\mathcal{" + ch + "}"; e.strong = true; break;
            case Fam::Bbb: e.tex = "\\mathbb{" + ch + "}"; e.strong = true; break;
            case Fam::Frak: e.tex = "\\mathfrak{" + ch + "}"; e.strong = true; break;
            case Fam::Script: e.tex = upper ? "\\mathscr{" + ch + "}" : "\\mathcal{" + ch + "}"; e.strong = true; break;
            case Fam::OtherMath: e.tex = ch; e.strong = true; break;
            default: e.tex = ch; e.raw = ch; e.letter = true; break;
        }
        const bool desc = std::strchr("gjpqy", static_cast<int>(c)) != nullptr;
        up = upper || std::strchr("bdfhklt", static_cast<int>(c)) ? 0.7f : 0.45f;
        dn = desc ? 0.2f : 0.f;
    } else if (c >= '0' && c <= '9') {
        e.tex = f.bold && !f.math() ? "\\mathbf{" + utf8(c) + "}" : utf8(c);
        e.weak = !f.math();
        e.strong = f.math();
        up = 0.65f;
    } else {
        e.tex = g.text;
        e.raw = g.text;
        e.letter = true;  // ligatures, accented letters, unknown symbols
        e.strong = false;
    }
    e.top = g.base - up * g.size;
    e.bot = g.base + dn * g.size;
    return e;
}

El merge_box(const std::vector<El>& v) {
    El r = v.front();
    for (const auto& e : v) {
        r.x0 = std::min(r.x0, e.x0); r.x1 = std::max(r.x1, e.x1);
        r.top = std::min(r.top, e.top); r.bot = std::max(r.bot, e.bot);
        r.size = std::max(r.size, e.size);
        if (&e != &v.front()) r.g.insert(r.g.end(), e.g.begin(), e.g.end());
    }
    r.axis = -1e9f; r.delim_h = r.closer_h = 0; r.k = K::Ord; r.raw.clear(); r.piece.clear(); r.letter = r.weak = r.italic = r.tall = r.scripts = false; r.strong = true;
    return r;
}

bool ends_with_cmd(const std::string& s) {
    size_t i = s.size();
    while (i > 0 && std::isalpha(static_cast<unsigned char>(s[i - 1]))) --i;
    return i < s.size() && i > 0 && s[i - 1] == '\\';
}

void append_tex(std::string& out, const std::string& t) {
    if (!out.empty() && !t.empty() && std::isalpha(static_cast<unsigned char>(t[0])) && ends_with_cmd(out)) out += ' ';
    out += t;
}

El parse_row(std::vector<El> v);
std::string word_tex(const El& e);

// ------------------------------------------------------------------ pre-passes (whole component)
void merge_pieces(std::vector<El>& v) {
    std::vector<El> out, pcs;
    for (auto& e : v) (e.k == K::Piece ? pcs : out).push_back(std::move(e));
    std::sort(pcs.begin(), pcs.end(), [](const El& a, const El& b) { return a.top < b.top; });
    std::vector<bool> used(pcs.size(), false);
    for (size_t i = 0; i < pcs.size(); ++i) {
        if (used[i]) continue;
        El m = pcs[i];
        used[i] = true;
        for (size_t j = i + 1; j < pcs.size(); ++j) {
            if (used[j] || std::abs(pcs[j].x0 - m.x0) > 0.25f * m.size || pcs[j].top - m.bot > 0.45f * m.size) continue;
            used[j] = true;
            m.bot = std::max(m.bot, pcs[j].bot);
            if (m.tex.empty()) m.tex = pcs[j].tex;
            m.g.insert(m.g.end(), pcs[j].g.begin(), pcs[j].g.end());
        }
        static const std::map<std::string, K> kinds = {{"(", K::Open}, {"[", K::Open}, {"\\{", K::Open}, {"\\lfloor", K::Open}, {"\\lceil", K::Open},
                                                       {")", K::Close}, {"]", K::Close}, {"\\}", K::Close}, {"\\rfloor", K::Close}, {"\\rceil", K::Close}};
        auto it = kinds.find(m.tex);
        m.k = it == kinds.end() ? K::Ord : it->second;
        m.piece.clear();
        m.delim_h = m.h() / m.size;
        if (m.delim_h < 1.05f) m.delim_h = 0;
        m.base = m.cy() + 0.25f * m.size;
        out.push_back(std::move(m));
    }
    v = std::move(out);
}

// \cong is typeset as a tilde stacked on an equals sign.
void apply_cong(std::vector<El>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].tex != "\\sim") continue;
        for (size_t j = 0; j < v.size(); ++j) {
            if (v[j].tex != "=" || std::abs(v[j].cx() - v[i].cx()) > 0.15f * v[i].size) continue;
            const float d = v[j].base - v[i].base;
            if (d < 0.05f * v[i].size || d > 0.6f * v[i].size) continue;
            v[j].tex = "\\cong"; v[j].strong = true; v[j].weak = false; v[j].top = v[i].top;
            v[j].g.insert(v[j].g.end(), v[i].g.begin(), v[i].g.end());
            v.erase(v.begin() + static_cast<long>(i));
            --i;
            break;
        }
    }
}

void apply_accents(std::vector<El>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (v[i].k != K::Accent) continue;
        const El a = v[i];
        const bool wide = a.tex == "\\widehat" || a.tex == "\\widetilde";
        // Ink of narrow accents sits in the middle of the advance; wide ones span it.
        std::vector<size_t> under;
        size_t best = v.size();
        float bd = 1e9f;
        for (size_t j = 0; j < v.size(); ++j) {
            if (j == i || v[j].k == K::Accent || v[j].k == K::Punct) continue;
            const El& b = v[j];
            if (b.base < a.base - 0.12f * a.size || b.base > a.base + 0.75f * a.size) continue;
            if (wide ? (b.cx() > a.x0 - 0.1f * a.size && b.cx() < a.x1 + 0.1f * a.size) : (a.cx() > b.x0 - 0.15f * a.size && a.cx() < b.x1 + 0.35f * a.size)) {
                if (wide) under.push_back(j);
                const float d = std::abs(b.cx() - a.cx());
                if (d < bd) { bd = d; best = j; }
            }
        }
        if (!wide && best < v.size()) under = {best};
        if (under.empty()) { v[i].k = K::Ord; if (!v[i].strong) v[i].letter = true; else v[i].tex = "\\" "hat{}"; continue; }
        const El& b0 = v[under[0]];
        const bool bold_math = b0.letter && b0.bold && b0.raw.size() == 1 &&
            std::none_of(v.begin(), v.end(), [&](const El& o) { return &o != &b0 && o.letter && std::abs(o.base - b0.base) < 0.05f * b0.size && (std::abs(o.x0 - b0.x1) < 0.13f * b0.size || std::abs(b0.x0 - o.x1) < 0.13f * b0.size); });
        if (!a.strong && !b0.strong && !bold_math) { v[i].k = K::Ord; v[i].letter = true; continue; }
        std::vector<El> in;
        for (size_t j : under) in.push_back(v[j]);
        El c = in.size() == 1 ? in[0] : parse_row(in);
        const float base = in[0].base;
        const K kind = in.size() == 1 ? in[0].k : K::Ord;
        c.tex = a.tex + "{" + word_tex(c) + "}";
        c.delim_h = 0;
        c.k = kind == K::Accent ? K::Ord : kind;
        c.raw.clear(); c.letter = false; c.weak = false;
        c.strong = true;
        c.base = base;
        c.top = std::min(c.top, base - 0.95f * c.size);
        c.g.push_back(a.g[0]);
        std::vector<El> nv;
        for (size_t j = 0; j < v.size(); ++j)
            if (j != i && std::find(under.begin(), under.end(), j) == under.end()) nv.push_back(std::move(v[j]));
        nv.push_back(std::move(c));
        v = std::move(nv);
        i = static_cast<size_t>(-1);
    }
}

// Fractions, radicals, over- and underlines. Rules are visited from narrow to wide, so nested ones are done first.
void apply_rules(std::vector<El>& v, std::vector<PdfRule> rules, float body) {
    std::vector<size_t> ord(rules.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rules[a].x1 - rules[a].x0 < rules[b].x1 - rules[b].x0; });
    for (size_t ri : ord) {
        const PdfRule r = rules[ri];
        const float ry = 0.5f * (r.y0 + r.y1);
        if (r.x1 - r.x0 < 2 * (r.y1 - r.y0)) continue;
        // Radical: its hook ends where the rule starts.
        size_t rad = v.size();
        for (size_t j = 0; j < v.size(); ++j)
            if (v[j].k == K::Radical && std::abs(v[j].x1 - r.x0) < 0.25f * v[j].size && std::abs(v[j].top - ry) < 0.35f * v[j].size) rad = j;
        std::vector<size_t> up, dn;
        auto inside = [&](const El& e) { return e.cx() > r.x0 - 0.5f && e.cx() < r.x1 + 0.5f && e.x0 > r.x0 - 0.35f * e.size && e.x1 < r.x1 + 0.45f * e.size; };
        if (rad < v.size()) {
            for (size_t j = 0; j < v.size(); ++j)
                if (j != rad && inside(v[j]) && v[j].cy() > ry && v[j].cy() < v[rad].bot + 0.35f * v[rad].size) dn.push_back(j);
            if (dn.empty()) continue;
        } else {
            auto grow = [&](bool above, std::vector<size_t>& out) {
                // Start from what touches the rule, then add everything overlapping vertically.
                float lo = ry, hi = ry;
                bool first = true;
                std::vector<bool> in(v.size(), false);
                for (bool more = true; more;) {
                    more = false;
                    for (size_t j = 0; j < v.size(); ++j) {
                        const El& e = v[j];
                        if (in[j] || !inside(e)) continue;
                        if (above ? e.cy() >= ry : e.cy() <= ry) continue;
                        const float gap = first ? (above ? ry - e.bot : e.top - ry) : (above ? lo - e.bot : e.top - hi);
                        if (gap > (first ? 0.62f : 0.12f) * e.size) continue;
                        in[j] = true;
                        out.push_back(j);
                        more = true;
                    }
                    if (more) {
                        first = false;
                        for (size_t j : out) { lo = std::min(lo, v[j].top); hi = std::max(hi, v[j].bot); }
                    }
                }
            };
            grow(true, up);
            grow(false, dn);
        }
        if (up.empty() && dn.empty()) continue;
        auto row_of = [&](const std::vector<size_t>& ids) {
            std::vector<El> x;
            for (size_t j : ids) x.push_back(v[j]);
            return parse_row(std::move(x));
        };
        // A long rule with prose around it is a table or footnote rule, not a fraction bar.
        int prose = 0;
        for (const auto* s : {&up, &dn}) for (size_t j : *s) prose += v[j].letter;
        if (rad >= v.size() && prose > 14) continue;
        El c;
        if (rad < v.size()) {
            El in = row_of(dn);
            c = merge_box({v[rad], in});
            c.tex = "\\sqrt{" + in.tex + "}";
            c.base = in.base;
            c.size = in.size;
            // Root index: small glyphs tucked into the hook.
            for (size_t j = 0; j < v.size(); ++j)
                if (j != rad && std::find(dn.begin(), dn.end(), j) == dn.end() && v[j].size < 0.75f * in.size && v[j].cx() > v[rad].x0 - 0.3f * in.size &&
                    v[j].cx() < v[rad].x1 - 0.2f * in.size && v[j].cy() > v[rad].top - 0.2f * in.size && v[j].cy() < v[rad].cy()) {
                    c.tex = "\\sqrt[" + v[j].tex + "]{" + in.tex + "}";
                    c.g.insert(c.g.end(), v[j].g.begin(), v[j].g.end());
                    dn.push_back(j);
                    break;
                }
            dn.push_back(rad);
        } else if (!up.empty() && !dn.empty()) {
            El a = row_of(up), b = row_of(dn);
            // Table rules: contents much wider spread than a formula, or nothing math-like at all.
            if (!a.strong && !b.strong && (prose > 4 || r.x1 - r.x0 > 4 * std::max(a.size, b.size))) continue;
            c = merge_box({a, b});
            const float fs = std::max(a.size, b.size) / body;
            c.tex = std::string(fs > 0.85f ? "\\dfrac{" : fs > 0.6f ? "\\tfrac{" : "\\frac{") + a.tex + "}{" + b.tex + "}";
            c.size = std::max(a.size, b.size);
            c.base = ry + 0.25f * c.size;
            c.axis = ry;
            c.x0 = std::min(c.x0, r.x0); c.x1 = std::max(c.x1, r.x1);
        } else {
            const bool over = up.empty();
            const auto& ids = over ? dn : up;
            float w0 = 1e9f, w1 = -1e9f, sz = 0;
            bool strong = false;
            for (size_t j : ids) { w0 = std::min(w0, v[j].x0); w1 = std::max(w1, v[j].x1); sz = std::max(sz, v[j].size); strong |= v[j].strong; }
            if (!strong || r.x1 - r.x0 > (w1 - w0) + 0.6f * sz) continue;
            float near = 1e9f;
            for (size_t j : ids) near = std::min(near, over ? v[j].top - ry : ry - v[j].bot);
            if (near > (over ? 0.36f : 0.28f) * sz) continue;
            El a = row_of(ids);
            c = a;
            c.tex = std::string(over ? (ids.size() == 1 && r.x1 - r.x0 < 0.9f * sz ? "\\bar" : "\\overline") : "\\underline") + "{" + a.tex + "}";
            c.k = K::Ord; c.raw.clear(); c.letter = c.weak = false; c.strong = true; c.tall = false;
            (over ? c.top : c.bot) = ry;
        }
        std::vector<bool> kill(v.size(), false);
        for (size_t j : up) kill[j] = true;
        for (size_t j : dn) kill[j] = true;
        c.strong = true;
        std::vector<El> nv;
        for (size_t j = 0; j < v.size(); ++j) if (!kill[j]) nv.push_back(std::move(v[j]));
        nv.push_back(std::move(c));
        v = std::move(nv);
    }
}

// Joins adjacent letters of a text font into words, and spaced dots into \ldots / \cdots.
std::vector<El> join_words(std::vector<El> v) {
    std::sort(v.begin(), v.end(), [](const El& a, const El& b) { return a.x0 < b.x0; });
    std::vector<El> out;
    for (auto& e : v) {
        // Glyphs of other rows (limits, scripts) may be interleaved in x order: look back a little.
        size_t pi = out.size();
        if (e.letter)
            for (size_t k = out.size(), c = 0; k-- > 0 && c < 6; ++c)
                if (std::abs(out[k].base - e.base) < 0.06f * e.size && std::abs(out[k].size - e.size) < 0.08f * e.size) { pi = k; break; }
        if (pi < out.size() && pi + 1 != out.size() && !(e.letter && out[pi].letter && !out[pi].scripts)) pi = out.size() - 1;
        if (!out.empty()) {
            El& p = pi < out.size() ? out[pi] : out.back();
            const bool same = std::abs(p.base - e.base) < 0.06f * e.size && std::abs(p.size - e.size) < 0.08f * e.size;
            const float gap = e.x0 - p.x1;
            if (same && e.letter && p.letter && !p.scripts && gap < 0.13f * e.size && gap > -0.3f * e.size) {
                p.raw += e.raw; p.tex += e.tex; p.x1 = std::max(p.x1, e.x1); p.top = std::min(p.top, e.top); p.bot = std::max(p.bot, e.bot);
                p.k = K::Word;
                p.italic = p.italic && e.italic;
                p.g.insert(p.g.end(), e.g.begin(), e.g.end());
                continue;
            }
            const bool dot = e.tex == "." || e.tex == "\\cdot";
            if (same && dot && out.size() >= 2 && p.tex == e.tex && out[out.size() - 2].tex == e.tex && gap < 0.35f * e.size &&
                p.x0 - out[out.size() - 2].x1 < 0.35f * e.size && std::abs(out[out.size() - 2].base - e.base) < 0.06f * e.size) {
                El& q = out[out.size() - 2];
                q.g.insert(q.g.end(), p.g.begin(), p.g.end());
                q.g.insert(q.g.end(), e.g.begin(), e.g.end());
                q.x1 = e.x1;
                q.tex = e.tex == "." ? "\\ldots" : "\\cdots";
                q.k = K::Ord;
                q.strong = q.strong || e.strong;
                out.pop_back();
                continue;
            }
        }
        out.push_back(std::move(e));
    }
    return out;
}

std::string word_tex(const El& e) {
    if (e.delim_h > 0) {
        const char* sz = e.delim_h < 1.5f ? "\\big" : e.delim_h < 2.1f ? "\\Big" : e.delim_h < 2.7f ? "\\bigg" : "\\Bigg";
        return sz + e.tex;
    }
    if (!e.letter) return e.tex;
    if (e.raw == "argmax" || e.raw == "argmin") return "\\operatorname*{arg\\," + e.raw.substr(3) + "}";
    if (func_names().count(e.raw)) return "\\" + e.raw;
    if (e.raw.size() == 1) {
        if (e.italic) return e.raw;
        return (e.bold ? "\\mathbf{" : "\\mathrm{") + e.raw + "}";
    }
    std::string s;
    for (char c : e.raw) { if (std::strchr("#$%&_{}", c)) s += '\\'; if (c != '\\' && c != '^' && c != '~') s += c; }
    return (e.bold ? "\\textbf{" : "\\text{") + s + "}";
}

// Large matched delimiters become a left/right pair; everything else keeps its explicit size.
void pair_delims(std::vector<El>& v) {
    std::vector<size_t> st;
    for (size_t i = 0; i < v.size(); ++i) {
        El& e = v[i];
        if (e.delim_h <= 0 && e.closer_h <= 0) continue;
        const bool bar = e.tex == "|" || e.tex == "\\|" || (e.closer_h > 0 && e.tex.find('|') < 8);
        const bool bar_close = bar && !st.empty() && (v[st.back()].tex == "|" || v[st.back()].tex == "\\|");
        if (e.k != K::Close && !bar_close) { if (e.delim_h > 0) st.push_back(i); continue; }
        if (st.empty()) continue;
        El& o = v[st.back()];
        st.pop_back();
        if (std::abs(o.delim_h - std::max(e.delim_h, e.closer_h)) > 0.35f || (o.delim_h < 1.7f && !bar)) continue;
        o.tex = "\\left" + o.tex;
        o.delim_h = 0;
        if (e.closer_h > 0) {  // scripts are attached already: replace the \\big, \\Big, \\bigg or \\Bigg prefix
            size_t k = 4;
            if (e.tex.size() > 4 && e.tex[4] == 'g') ++k;
            e.tex = "\\right" + e.tex.substr(k);
        } else {
            e.tex = "\\right" + e.tex;
            e.delim_h = 0;
        }
    }
}

// Digits run together ("1","2" -> "12") only matter for readability; TeX does not care, so plain concatenation is used.
std::string concat(std::vector<El> v) {
    pair_delims(v);
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) {
        const El& e = v[i];
        std::string t = word_tex(e);
        if (i > 0) {
            const El& p = v[i - 1];
            const float gap = e.x0 - p.x1, sz = std::max(e.size, p.size);
            if (gap > 1.6f * sz) out += "\\qquad ";
            else if (gap > 0.75f * sz) out += "\\quad ";
            else if (e.k == K::Word && p.k == K::Word && gap > 0.13f * sz && t.rfind("\\text{", 0) == 0 && !out.empty() && out.back() == '}') {
                out.pop_back();
                out += " " + t.substr(6);
                continue;
            } else if (gap > 0.2f * sz && (t.rfind("\\text{", 0) == 0 || (p.k == K::Word && p.letter && !func_names().count(p.raw)))) out += "\\ ";
        }
        append_tex(out, t);
    }
    return out;
}

void combine_overlays(std::vector<El>& v) {
    std::vector<El> out;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i + 1 < v.size()) {
            const El& a = v[i];
            const El& b = v[i + 1];
            std::string t;
            if (b.tex == "\\not" && b.x0 < a.x1 - 0.2f * a.size && a.k == K::Rel) {
                std::swap(v[i], v[i + 1]);
                --i;
                continue;
            }
            if (a.tex == "\\not" && b.x0 - a.x1 < 0.3f * b.size) {
                if (b.tex == "=") t = "\\neq";
                else t = "\\not" + b.tex;
            } else if (((a.tex == "/" && b.tex == "\\in") || (a.tex == "\\in" && b.tex == "/")) && std::min(a.x1, b.x1) - std::max(a.x0, b.x0) > 0.2f * a.size) t = "\\notin";
            else if (a.tex == "\\mapstochar" && b.tex == "\\to") t = "\\mapsto";
            else if (a.tex == "\\mapstochar" && b.tex == "-") { v[i + 1].tex = "\\mapstochar"; v[i + 1].g.insert(v[i + 1].g.end(), a.g.begin(), a.g.end()); continue; }
            else if (a.tex == "\\lhook" && b.tex == "\\to") t = "\\hookrightarrow";
            else if (a.tex == "\\lhook" && b.tex == "-") { v[i + 1].tex = "\\lhook"; v[i + 1].g.insert(v[i + 1].g.end(), a.g.begin(), a.g.end()); continue; }
            else if (b.x0 < a.x1 - 0.05f * b.size && a.tex == "-" && b.tex == "\\to") t = "\\longrightarrow";
            else if (b.x0 < a.x1 - 0.05f * b.size && a.tex == "=" && b.tex == "\\Rightarrow") t = "\\Longrightarrow";
            else if (b.x0 < a.x1 - 0.05f * b.size && a.tex == "\\leftarrow" && b.tex == "-") t = "\\longleftarrow";
            else if (b.x0 < a.x1 - 0.05f * b.size && a.tex == "\\leftarrow" && b.tex == "\\to") t = "\\longleftrightarrow";
            else if (b.x0 < a.x1 - 0.05f * b.size && a.tex == "\\Leftarrow" && b.tex == "\\Rightarrow") t = "\\Longleftrightarrow";
            if (!t.empty()) {
                El m = b;
                m.tex = t; m.k = K::Rel; m.strong = true; m.x0 = std::min(a.x0, b.x0);
                m.g.insert(m.g.end(), a.g.begin(), a.g.end());
                v[i + 1] = std::move(m);
                continue;
            }
        }
        out.push_back(std::move(v[i]));
    }
    v = std::move(out);
}

// Stacks of full-size rows between tall delimiters (or after a tall left brace) are matrices or cases.
bool stacked_rows(const std::vector<El>& v, std::vector<std::vector<El>>& rows) {
    float sz = 0;
    for (const auto& e : v) if (!e.tall) sz = std::max(sz, e.size);
    if (sz <= 0) return false;
    std::vector<float> b;
    auto row_y = [&](const El& e) { return e.axis > -1e8f ? e.axis + 0.25f * sz : e.size > 0.9f * sz && !e.tall ? e.base : e.cy() + 0.25f * sz; };
    for (const auto& e : v) if ((e.size > 0.9f * sz || e.axis > -1e8f) && e.k != K::Punct) b.push_back(row_y(e));
    std::sort(b.begin(), b.end());
    std::vector<std::pair<float, int>> cl;
    for (float y : b) {
        if (cl.empty() || y - cl.back().first > 0.55f * sz) cl.push_back({y, 1});
        else { cl.back().first = (cl.back().first * cl.back().second + y) / (cl.back().second + 1); ++cl.back().second; }
    }
    if (cl.size() < 2) return false;
    for (size_t i = 1; i < cl.size(); ++i) if (cl[i].first - cl[i - 1].first < 0.8f * sz) return false;
    rows.assign(cl.size(), {});
    for (const auto& e : v) {
        size_t bi = 0;
        float bd = 1e9f;
        const float y = row_y(e);
        for (size_t i = 0; i < cl.size(); ++i) if (std::abs(cl[i].first - y) < bd) { bd = std::abs(cl[i].first - y); bi = i; }
        rows[bi].push_back(e);
    }
    return true;
}

std::string grid_tex(std::vector<std::vector<El>>& rows, float sz) {
    // Column cuts: x intervals not covered by any row, at least 0.5 em wide.
    std::vector<std::pair<float, float>> iv;
    for (auto& r : rows) for (auto& e : r) iv.push_back({e.x0, e.x1});
    std::sort(iv.begin(), iv.end());
    std::vector<float> cuts;
    float reach = iv.empty() ? 0 : iv[0].second;
    for (auto& [a, b] : iv) {
        if (a - reach > 0.55f * sz) cuts.push_back(0.5f * (a + reach));
        reach = std::max(reach, b);
    }
    std::string out;
    for (size_t r = 0; r < rows.size(); ++r) {
        std::vector<std::vector<El>> cells(cuts.size() + 1);
        for (auto& e : rows[r]) cells[static_cast<size_t>(std::upper_bound(cuts.begin(), cuts.end(), e.cx()) - cuts.begin())].push_back(std::move(e));
        for (size_t c = 0; c < cells.size(); ++c) {
            if (c) out += " & ";
            if (!cells[c].empty()) out += parse_row(std::move(cells[c])).tex;
        }
        if (r + 1 < rows.size()) out += " \\\\ ";
    }
    return out;
}

void apply_delim_stacks(std::vector<El>& v) {
    for (int guard = 0; guard < 24; ++guard) {
        // Innermost tall pair first: a tall opener followed by the nearest tall closer with no tall opener between.
        std::sort(v.begin(), v.end(), [](const El& a, const El& b) { return a.x0 < b.x0; });
        size_t open = v.size(), close = v.size();
        for (size_t i = 0; i < v.size() && close == v.size(); ++i) {
            if (!v[i].tall || v[i].h() < 1.7f * v[i].size || v[i].scripts) continue;
            const bool bar = v[i].tex == "|" || v[i].tex == "\\|";
            if (v[i].k == K::Open || (bar && open == v.size())) open = i;
            else if ((v[i].k == K::Close || bar) && open < v.size()) close = i;
        }
        if (open == v.size()) return;
        const bool cases = close == v.size();
        if (cases && v[open].tex != "\\{") return;
        const El o = v[open];
        const El c = cases ? El{} : v[close];
        std::vector<El> in;
        std::vector<bool> kill(v.size(), false);
        for (size_t i = 0; i < v.size(); ++i) {
            if (i == open || i == close || v[i].cx() < o.x1 - 0.1f * o.size || (!cases && v[i].cx() > c.x0 + 0.1f * o.size)) continue;
            if (v[i].cy() < o.top - 0.35f * o.size || v[i].cy() > o.bot + 0.35f * o.size) continue;
            in.push_back(v[i]);
            kill[i] = true;
        }
        std::vector<std::vector<El>> rows;
        if (in.empty() || !stacked_rows(in, rows)) {
            // Plain \left( ... \right): neutralise so that the next pair can be examined.
            v[open].tall = false;
            if (!cases) v[close].tall = false;
            continue;
        }
        float sz = 0;
        for (auto& e : in) sz = std::max(sz, e.size);
        std::vector<El> all = in;
        all.push_back(o);
        if (!cases) all.push_back(c);
        El m = merge_box(all);
        const std::string body = grid_tex(rows, sz);
        if (cases) m.tex = "\\begin{cases}" + body + "\\end{cases}";
        else {
            const std::string p = o.tex + c.tex;
            const char* env = p == "()" ? "pmatrix" : p == "[]" ? "bmatrix" : p == "||" ? "vmatrix" : p == "\\{\\}" ? "Bmatrix" : p == "\\|\\|" ? "Vmatrix" : nullptr;
            m.tex = env ? "\\begin{" + std::string(env) + "}" + body + "\\end{" + env + "}"
                        : "\\left" + o.tex + "\\begin{matrix}" + body + "\\end{matrix}\\right" + c.tex;
        }
        m.size = sz;
        m.base = o.cy() + 0.25f * sz;
        kill[open] = true;
        if (!cases) kill[close] = true;
        std::vector<El> nv;
        for (size_t i = 0; i < v.size(); ++i) if (!kill[i]) nv.push_back(std::move(v[i]));
        nv.push_back(std::move(m));
        v = std::move(nv);
    }
}

// Limits set above and below big operators, lim/max/..., and stacked relations.
void apply_limits(std::vector<El>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        const bool op = v[i].k == K::Op;
        const bool fn = v[i].letter && limit_func(v[i].raw);
        const bool rel = v[i].k == K::Rel && v[i].strong;
        if ((!op && !fn && !rel) || v[i].scripts) continue;
        const float sz = v[i].size;
        std::vector<bool> kill(v.size(), false);
        std::string parts[2];
        El all = v[i];
        for (int side = 0; side < 2; ++side) {  // 0 = below, 1 = above
            std::vector<size_t> ids;
            float lo = 0, hi = 0;
            for (size_t j = 0; j < v.size(); ++j) {
                const El& e = v[j];
                if (j == i || kill[j] || e.size > 0.85f * sz || e.k == K::Op) continue;
                if (e.cx() < v[i].x0 - (rel ? 0.05f : 0.25f) * sz || e.cx() > v[i].x1 + (rel ? 0.05f : 0.25f) * sz) continue;
                const float gap = side ? v[i].top - e.bot : e.top - v[i].bot;
                if (gap < -0.12f * sz || gap > 0.55f * sz) continue;
                ids.push_back(j);
                kill[j] = true;
                if (ids.size() == 1) { lo = e.x0; hi = e.x1; } else { lo = std::min(lo, e.x0); hi = std::max(hi, e.x1); }
            }
            if (ids.empty()) continue;
            for (bool more = true; more;) {  // the limit may be wider than the operator
                more = false;
                for (size_t j = 0; j < v.size(); ++j) {
                    const El& e = v[j];
                    if (j == i || kill[j] || e.size > 0.85f * sz) continue;
                    const float gap = side ? v[i].top - e.bot : e.top - v[i].bot;
                    if (gap < -0.2f * sz || gap > 1.1f * sz || e.x0 - hi > 0.32f * sz || lo - e.x1 > 0.32f * sz) continue;
                    ids.push_back(j);
                    kill[j] = true;
                    more = true;
                    lo = std::min(lo, e.x0); hi = std::max(hi, e.x1);
                }
            }
            std::vector<El> x;
            for (size_t j : ids) x.push_back(v[j]);
            std::vector<std::vector<El>> rows;
            El sub = merge_box(x);
            if (stacked_rows(x, rows)) {
                parts[side] = "\\substack{";
                for (size_t r = 0; r < rows.size(); ++r) parts[side] += (r ? " \\\\ " : "") + parse_row(rows[r]).tex;
                parts[side] += "}";
            } else parts[side] = parse_row(x).tex;
            all.x0 = std::min(all.x0, sub.x0); all.x1 = std::max(all.x1, sub.x1);
            all.top = std::min(all.top, sub.top); all.bot = std::max(all.bot, sub.bot);
            all.g.insert(all.g.end(), sub.g.begin(), sub.g.end());
        }
        if (parts[0].empty() && parts[1].empty()) continue;
        if (rel) {
            if (!parts[1].empty()) all.tex = "\\overset{" + parts[1] + "}{" + all.tex + "}";
            if (!parts[0].empty()) all.tex = "\\underset{" + parts[0] + "}{" + all.tex + "}";
        } else {
            all.tex = word_tex(all);
            if (fn && all.tex[0] == '\\' && !func_names().count(all.raw)) all.tex = "\\operatorname*{" + all.raw + "}";
            if (!parts[0].empty()) all.tex += "_{" + parts[0] + "}";
            if (!parts[1].empty()) all.tex += "^{" + parts[1] + "}";
        }
        all.letter = false; all.raw.clear(); all.strong = true; all.scripts = true;
        if (fn) all.k = K::Op;
        kill[i] = true;
        std::vector<El> nv;
        for (size_t j = 0; j < v.size(); ++j) if (!kill[j]) nv.push_back(std::move(v[j]));
        nv.push_back(std::move(all));
        v = std::move(nv);
        i = static_cast<size_t>(-1);
    }
}

float main_baseline(const std::vector<El>& v, float& size) {
    float mx = 0;
    for (const auto& e : v) if (!e.tall) mx = std::max(mx, e.size);
    if (mx == 0) for (const auto& e : v) mx = std::max(mx, e.size);
    // Weighted mode of baselines among the largest glyphs.
    float best = v.front().base, bw = -1;
    for (const auto& a : v) {
        if (a.size < 0.88f * mx) continue;
        float w = 0;
        for (const auto& b : v) if (b.size >= 0.88f * mx && std::abs(a.base - b.base) < 0.08f * mx) w += (b.tall ? 0.3f : 1.f) * std::max(0.2f, (b.x1 - b.x0) / mx);
        if (w > bw + 1e-4f) { bw = w; best = a.base; }
    }
    size = mx;
    return best;
}

// Attaches scripts to the atoms on the main baseline. Returns the atoms in reading order.
std::vector<El> attach_scripts(std::vector<El> v, float B, float sz) {
    std::sort(v.begin(), v.end(), [](const El& a, const El& b) { return a.x0 < b.x0; });
    std::vector<El> out;
    std::vector<El> sup, sub;
    auto flush = [&]() {
        if (sup.empty() && sub.empty()) return;
        std::string sp, sb;
        std::vector<El> all;
        if (!sub.empty()) { El s = parse_row(sub); sb = s.tex; all.push_back(s); }
        if (!sup.empty()) {
            bool primes = true;
            for (const auto& e : sup) primes = primes && e.tex == "\\prime";
            El s = parse_row(sup);
            sp = primes ? std::string(sup.size(), '\'') : "^{" + s.tex + "}";
            all.push_back(s);
        }
        const std::string scr = (sb.empty() ? "" : "_{" + sb + "}");
        if (out.empty()) {
            El e = merge_box(all);
            e.tex = "{}" + scr + sp;
            e.base = B; e.size = sz; e.scripts = true;
            out.push_back(std::move(e));
        } else {
            El& p = out.back();
            p.tex = word_tex(p);
            p.closer_h = p.delim_h;
            p.delim_h = 0;
            p.word_base = p.letter;
            p.letter = false;
            if (p.letter && p.k == K::Word && !func_names().count(p.raw)) { /* keep \text{...} */ }
            p.tex += sp[0] == '\'' ? sp + scr : scr + sp;
            p.scripts = true;
            for (const auto& s : all) {
                p.x1 = std::max(p.x1, s.x1); p.top = std::min(p.top, s.top); p.bot = std::max(p.bot, s.bot);
                p.g.insert(p.g.end(), s.g.begin(), s.g.end());
            }
        }
        sup.clear(); sub.clear();
    };
    El lastp[3];
    bool have[3] = {false, false, false};  // 1 = sup, 2 = sub
    for (auto& e : v) {
        const float off = e.base - B;  // > 0: lower
        const bool big = e.size > 0.88f * sz;
        const float tol = e.tall ? 0.45f * sz : big ? 0.17f * sz : 0.07f * sz;
        bool on = std::abs(off) <= tol || (e.tall && e.top < B - 0.25f * sz && e.bot > B - 0.25f * sz && e.h() > 0.9f * sz);
        if (e.axis > -1e8f) on = std::abs(e.axis - (B - 0.25f * sz)) < 0.14f * sz;
        int side = on ? 0 : (e.axis > -1e8f ? e.axis - (B - 0.25f * sz) : off) < 0 ? 1 : 2;
        // A script of a script can land on the main baseline or cross it; its size gives it away.
        if (e.size < 0.62f * sz) {
            float bd = 1e9f;
            for (int k = 1; k <= 2; ++k) {
                if (!have[k] || e.size > 0.88f * lastp[k].size || e.x0 - lastp[k].x1 > 0.12f * sz) continue;
                const float d = (lastp[k].base - e.base) / lastp[k].size;  // raised
                if (d < -0.5f || d > 0.75f) continue;
                const float pen = std::min(std::abs(d - 0.36f), std::abs(d + 0.2f)) + 0.5f * std::max(0.f, e.x0 - lastp[k].x1) / sz;
                if (pen < bd) { bd = pen; side = k; }
            }
        }
        if (side == 0) {
            flush();
            have[1] = have[2] = false;
            out.push_back(std::move(e));
        } else {
            if (e.size >= 0.62f * sz || !have[side]) lastp[side] = e;
            else lastp[side].x1 = std::max(lastp[side].x1, e.x1);
            have[side] = true;
            (side == 1 ? sup : sub).push_back(std::move(e));
        }
    }
    flush();
    return out;
}

// "lim sup", "lim inf", "arg max", "arg min" act as one operator with a common condition underneath.
void join_operators(std::vector<El>& v) {
    for (size_t i = 0; i < v.size(); ++i) {
        if (!v[i].letter || (v[i].raw != "lim" && v[i].raw != "arg")) continue;
        for (size_t j = 0; j < v.size(); ++j) {
            if (i == j || !v[j].letter || std::abs(v[j].base - v[i].base) > 0.05f * v[i].size) continue;
            const float gap = v[j].x0 - v[i].x1;
            const bool ok = v[i].raw == "lim" ? (v[j].raw == "sup" || v[j].raw == "inf") : (v[j].raw == "max" || v[j].raw == "min");
            if (!ok || gap < -0.1f * v[i].size || gap > 0.45f * v[i].size) continue;
            v[i].raw += v[j].raw; v[i].tex = v[i].raw; v[i].k = K::Word;
            v[i].x1 = v[j].x1; v[i].bot = std::max(v[i].bot, v[j].bot);
            v[i].g.insert(v[i].g.end(), v[j].g.begin(), v[j].g.end());
            v.erase(v.begin() + static_cast<long>(j));
            break;
        }
    }
}

// Three periods on a diagonal or in a column.
void apply_dots(std::vector<El>& v) {
    std::vector<size_t> d;
    for (size_t i = 0; i < v.size(); ++i) if (v[i].tex == ".") d.push_back(i);
    std::vector<bool> kill(v.size(), false);
    for (size_t a : d) for (size_t b : d) for (size_t c : d) {
        if (kill[a] || kill[b] || kill[c] || a == b || b == c || a == c) continue;
        const float sz = v[a].size, dy1 = v[b].base - v[a].base, dy2 = v[c].base - v[b].base, dx1 = v[b].x0 - v[a].x0, dx2 = v[c].x0 - v[b].x0;
        if (dy1 < 0.2f * sz || dy1 > 0.55f * sz || std::abs(dy1 - dy2) > 0.06f * sz || std::abs(dx1 - dx2) > 0.06f * sz || std::abs(dx1) > 0.6f * sz) continue;
        El m = merge_box({v[a], v[b], v[c]});
        m.tex = std::abs(dx1) < 0.05f * sz ? "\\vdots" : dx1 > 0 ? "\\ddots" : "\\iddots";
        if (dx1 < -0.05f * sz) continue;
        m.base = v[c].base; m.size = sz;
        v[a] = m;
        v[a].k = K::Ord;
        kill[b] = kill[c] = true;
    }
    std::vector<El> out;
    for (size_t i = 0; i < v.size(); ++i) if (!kill[i]) out.push_back(std::move(v[i]));
    v = std::move(out);
}

std::vector<El> row_atoms(std::vector<El> v) {
    v = join_words(std::move(v));
    join_operators(v);
    apply_delim_stacks(v);
    apply_limits(v);
    float sz = 0;
    const float B = main_baseline(v, sz);
    auto atoms = attach_scripts(std::move(v), B, sz);
    combine_overlays(atoms);
    return atoms;
}

El parse_row(std::vector<El> v) {
    if (v.empty()) return {};
    if (v.size() == 1) { El e = v[0]; e.tex = word_tex(e); e.raw.clear(); e.letter = false; return e; }
    float sz = 0;
    const float B = main_baseline(v, sz);
    El box = merge_box(v);
    bool strong = false;
    for (const auto& e : v) strong = strong || e.strong;
    auto atoms = row_atoms(std::move(v));
    box.tex = concat(atoms);
    box.base = B;
    box.size = sz;
    box.strong = strong;
    return box;
}

// ------------------------------------------------------------------ page level
// The most common font size on the page.
float body_size(const std::vector<El>& els) {
    std::map<int, int> hist;
    for (const auto& e : els) ++hist[static_cast<int>(std::lround(e.size * 2))];
    float body = 10.f;
    int bc = 0;
    for (auto& [k, c] : hist) if (c > bc) { bc = c; body = 0.5f * static_cast<float>(k); }
    return body;
}

struct DSU {
    std::vector<int> p;
    explicit DSU(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0); }
    int find(int a) { while (p[a] != a) a = p[a] = p[p[a]]; return a; }
    void join(int a, int b) { p[find(a)] = find(b); }
};

bool balanced(const std::string& s) {
    int d = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\') { ++i; continue; }
        if (s[i] == '{') ++d;
        if (s[i] == '}' && --d < 0) return false;
    }
    return d == 0;
}

std::string replace_all(std::string s, const std::string& a, const std::string& b) {
    for (size_t p = 0; (p = s.find(a, p)) != std::string::npos; p += b.size()) s.replace(p, a.size(), b);
    return s;
}

// A plain fraction command already means the full-size form in display math and the small one inline.
std::string plain_fracs(const std::string& t, bool display) {
    if (!display) return replace_all(t, "\\tfrac", "\\frac");
    return t.find("\\begin{") == std::string::npos ? replace_all(t, "\\dfrac", "\\frac") : t;
}

bool is_prose_word(const El& e) {
    if (!e.letter || e.raw.size() < 3 || func_names().count(e.raw) || limit_func(e.raw)) return false;
    static const std::unordered_set<std::string> ok = {"for", "and", "all", "with", "where", "otherwise", "subject", "such", "that", "mod", "rank", "diag", "span",
                                                       "Var", "Cov", "sgn", "sign", "supp", "const", "else", "some", "any", "Tr", "tr", "Hom", "End", "Aut", "Spec", "Gal"};
    return !ok.count(e.raw);
}

}  // namespace

namespace {
// Pi fonts of many journals: the PDF maps their signs to unrelated letters, but the glyph names ("H11006") are fixed.
void correct_pi_fonts(std::vector<GlyphPage>& pages) {
    static const std::unordered_map<std::string, uint32_t> kPi = {
        {"H20849", '('}, {"H20850", ')'}, {"H20851", '{'}, {"H20852", '}'}, {"H20853", '['}, {"H20854", ']'}, {"H11001", '+'}, {"H11002", 0x2212}, {"H11003", 0xD7}, {"H11005", '='},
        {"H11006", 0xB1}, {"H11007", 0x2213}, {"H11008", 0x2248}, {"H11011", 0x223C}, {"H11021", '<'}, {"H11022", '>'}, {"H11032", 0x2032}, {"H11349", 0x2264}, {"H11350", 0x2265},
        {"H9004", 0x394}, {"H9251", 0x3B1}, {"H9252", 0x3B2}, {"H9253", 0x3B3}, {"H9254", 0x3B4}, {"H9255", 0x3B5}, {"H9257", 0x3B7}, {"H9258", 0x3B8}, {"H9260", 0x3BA}, {"H9261", 0x3BB},
        {"H9262", 0x3BC}, {"H9263", 0x3BD}, {"H9266", 0x3C0}, {"H9267", 0x3C1}, {"H9268", 0x3C3}, {"H9270", 0x3C4}, {"H9272", 0x3C6}, {"H9273", 0x3C7}, {"H9274", 0x3C8}, {"H9275", 0x3C9}};
    // Picture fonts without a Unicode table: check marks, boxes and dots come out as letters.
    static const std::unordered_map<uint32_t, uint32_t> kZapf = {{'3', 0x2713}, {'4', 0x2714}, {'5', 0x2715}, {'6', 0x2716}, {'7', 0x2717}, {'8', 0x2718}, {'l', 0x25CF}, {'n', 0x25A0}, {'o', 0x274F}, {'q', 0x2751}, {'s', 0x25B2}, {'t', 0x25BC}, {'u', 0x25C6}},
        kWing = {{'l', 0x25CF}, {'n', 0x25A0}, {'o', 0x25A1}, {'q', 0x2751}, {'u', 0x25C6}, {0xA1, 0x25CB}, {0xA8, 0x25FB}, {0xFB, 0x2717}, {0xFC, 0x2713}, {0xFD, 0x2612}, {0xFE, 0x2611}},
        kWing2 = {{'O', 0x2717}, {'P', 0x2713}, {'Q', 0x2612}, {'R', 0x2611}, {'S', 0x2612}, {'T', 0x2612}, {'U', 0x2297}, {0xA3, 0x2610}}, kWeb = {{'a', 0x2714}, {'c', 0x2610}, {'g', 0x25A0}, {'n', 0x25CF}, {'r', 0x2716}};
    // The name of a glyph is right where its code table makes a sign of a letter: "f_t" shown as "!", "Ccaron" as "#".
    auto letters_of = [](std::string n) {
        std::string out;
        if (const size_t dot = n.find('.'); dot != std::string::npos && dot > 0) n.resize(dot);
        static const std::unordered_set<std::string> pairs = {"ff", "fi", "fl", "ffi", "ffl", "ft", "tt"};
        if (pairs.count(n)) return n;
        if (n.find('_') != std::string::npos) {
            for (size_t i = 0; i < n.size(); ++i) {
                if (i % 2 ? n[i] != '_' : !ascii_alpha(static_cast<unsigned char>(n[i]))) return std::string();
                if (i % 2 == 0) out += n[i];
            }
            return n.size() % 2 ? out : std::string();
        }
        static const std::unordered_map<std::string, uint32_t> kMark = {{"grave", 0x300}, {"acute", 0x301}, {"circumflex", 0x302}, {"tilde", 0x303}, {"macron", 0x304}, {"breve", 0x306}, {"dotaccent", 0x307},
            {"dieresis", 0x308}, {"ring", 0x30A}, {"hungarumlaut", 0x30B}, {"caron", 0x30C}, {"cedilla", 0x327}, {"ogonek", 0x328}};
        if (n.size() > 4 && ascii_alpha(static_cast<unsigned char>(n[0])))
            if (const auto it = kMark.find(n.substr(1)); it != kMark.end()) return encode_utf8(nfc(std::u32string{static_cast<char32_t>(n[0]), static_cast<char32_t>(it->second)}));
        return out;
    };
    for (auto& pg : pages) {
        for (auto& g : pg.glyphs) {
            if (g.name.size() < 2 || g.uni >= 0x80 || std::isalpha(static_cast<int>(g.uni))) continue;
            if (std::string t = letters_of(g.name); !t.empty() && t != g.text) g.uni = decode_utf8(t)[0], g.text = std::move(t), g.flags |= 2;
        }
        std::vector<char> small;
        std::vector<const std::unordered_map<uint32_t, uint32_t>*> pictures;
        for (std::string f : pg.fonts) {
            if (f.size() > 7 && f[6] == '+') f.erase(0, 7);
            const bool sc = f.size() > 4 && (f.ends_with("SC") || f.find("SC-") != std::string::npos || f.find("-SC") != std::string::npos || f.find("SmallCap") != std::string::npos || f.find("Smallcap") != std::string::npos);
            std::string low;
            for (char c : f) if (c != ' ' && c != '-') low += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            pictures.push_back(low.find("wingdings2") != std::string::npos ? &kWing2 : low.find("wingdings3") != std::string::npos ? nullptr : low.find("wingdings") != std::string::npos ? &kWing : low.find("webdings") != std::string::npos ? &kWeb : low.find("dingbats") != std::string::npos ? &kZapf : nullptr);
            small.push_back(sc && f.find("NotoS") == std::string::npos && f.find("Hans") == std::string::npos);  // "SC" also stands for Simplified Chinese
        }
        // A font whose only glyph is "six", used several times, holds the plus-minus sign.
        std::unordered_map<int, std::pair<int, int>> six;  // font: glyphs, of them "six"
        for (const auto& g : pg.glyphs) { auto& n = six[g.font]; ++n.first; n.second += g.uni == '6'; }
        for (auto& g : pg.glyphs) {
            uint32_t to = 0;
            if (const auto* pic = static_cast<size_t>(g.font) < pictures.size() ? pictures[static_cast<size_t>(g.font)] : nullptr) {
                const uint32_t c = g.uni >= 0xF000 && g.uni <= 0xF0FF ? g.uni - 0xF000 : g.uni;
                if (const auto it = pic->find(c); it != pic->end() && (c != g.uni || c < 0x100)) {
                    g.uni = it->second, g.text = utf8(it->second), g.flags |= 2;
                    continue;
                }
            }
            // Small-capital fonts draw capitals but call them by the small letters.
            if (static_cast<size_t>(g.font) < small.size() && small[static_cast<size_t>(g.font)] && g.text.size() <= 2 && ((g.uni >= 'a' && g.uni <= 'z') || (g.uni >= 0xE0 && g.uni <= 0xFE && g.uni != 0xF7))) to = g.uni - 32;
            else if (const auto it = kPi.find(g.name); it != kPi.end()) to = it->second;
            else if (g.uni == '6' && six.size() > 1 && six[g.font].first >= 3 && six[g.font].first == six[g.font].second) to = 0xB1;
            if (!to || to == g.uni) continue;
            g.uni = to;
            g.text = utf8(to);
            g.flags |= 2;
        }
    }
}
}  // namespace

std::vector<GlyphPage> parse_glyph_dump(const std::string& d) {
    std::vector<GlyphPage> pages;
    std::map<int, std::string> fonts;
    size_t pos = 0;
    // Composite fonts with several "spaces": all but the narrowest are letters whose names are wrong.
    std::map<std::string, std::map<std::string, float>> blanks;  // font, code, width
    std::map<int, std::pair<int, int>> shifted;                  // letters whose code is their number in ASCII less 29, the glyph order of most TrueType fonts; all letters
    while (pos < d.size()) {
        size_t nl = d.find('\n', pos);
        if (nl == std::string::npos) nl = d.size();
        std::vector<std::string> f;
        for (size_t a = pos; a <= nl;) {
            size_t b = d.find('\t', a);
            if (b == std::string::npos || b > nl) b = nl;
            f.emplace_back(d, a, b - a);
            a = b + 1;
        }
        pos = nl + 1;
        if (f[0] == "P" && f.size() >= 4) {
            GlyphPage p;
            p.page_idx = std::atoi(f[1].c_str());
            p.width = std::strtof(f[2].c_str(), nullptr);
            p.height = std::strtof(f[3].c_str(), nullptr);
            pages.push_back(std::move(p));
        } else if (f[0] == "F" && f.size() >= 3) {
            fonts[std::atoi(f[1].c_str())] = f[2];
        } else if ((f[0] == "R" || f[0] == "I") && f.size() >= 5 && !pages.empty()) {
            PdfRule r{std::strtof(f[1].c_str(), nullptr), std::strtof(f[2].c_str(), nullptr), std::strtof(f[3].c_str(), nullptr), std::strtof(f[4].c_str(), nullptr)};
            const float rw = r.x1 - r.x0, rh = r.y1 - r.y0;  // some producers draw bars as one-pixel-high images
            const bool thin = (rh <= 1.6f && rw > 2 * rh && rw > 1.5f) || (rw <= 1.6f && rh > 2 * rw && rh > 1.5f);
            if (f[0] == "R" || thin) pages.back().rules.push_back(r);
            else pages.back().images.push_back({r, f.size() > 5 && f[5] == "p"});
        } else if (f[0] == "Q" && !pages.empty()) {
            pages.back().profiled = true;
        } else if (f[0] == "V" && f.size() >= 6 && !pages.empty()) {
            PdfRule r{std::strtof(f[1].c_str(), nullptr), std::strtof(f[2].c_str(), nullptr), std::strtof(f[3].c_str(), nullptr), std::strtof(f[4].c_str(), nullptr)};
            (f[5] == "b" ? pages.back().boxes : pages.back().shapes).push_back(r);
        } else if ((f[0] == "L" || f[0] == "O") && f.size() >= 4 && !pages.empty()) {
            PdfLine q{static_cast<uint32_t>(std::strtoul(f[1].c_str(), nullptr, 16)), std::strtof(f[2].c_str(), nullptr), {}};
            for (const char* c = f[3].c_str(); *c;) {
                char* e = nullptr;
                const float x = std::strtof(c, &e);
                if (e == c || *e != ',') break;
                const float y = std::strtof(e + 1, &e);
                q.p.push_back({x, y});
                c = *e == ';' ? e + 1 : e;
            }
            if (f[0] == "L") pages.back().lines.push_back(std::move(q));
            else pages.back().areas.push_back({q.rgb, f[2] == "c", std::move(q.p)});
        } else if (f[0] == "B" && f.size() >= 7 && !pages.empty()) {
            pages.back().fills.push_back({std::strtof(f[1].c_str(), nullptr), std::strtof(f[2].c_str(), nullptr), std::strtof(f[3].c_str(), nullptr), std::strtof(f[4].c_str(), nullptr),
                                          static_cast<uint32_t>(std::strtoul(f[5].c_str(), nullptr, 16)), f[6] == "b"});
        } else if (f[0] == "C" && f.size() >= 11 && !pages.empty()) {
            PdfGlyph g;
            g.x = std::strtof(f[1].c_str(), nullptr); g.base = std::strtof(f[2].c_str(), nullptr);
            g.adv = std::strtof(f[3].c_str(), nullptr); g.size = std::strtof(f[4].c_str(), nullptr);
            g.font = std::atoi(f[5].c_str());
            const float dx = std::strtof(f[6].c_str(), nullptr);
            g.dir_x = dx, g.dir_y = std::strtof(f[7].c_str(), nullptr);
            g.flags = std::atoi(f[8].c_str());
            if (f[9] != "-") g.name = f[9];
            if (f[10] != "-") {
                for (size_t a = 0; a < f[10].size();) {
                    char* e = nullptr;
                    const uint32_t c = static_cast<uint32_t>(std::strtoul(f[10].c_str() + a, &e, 16));
                    if (!g.uni) g.uni = c;
                    if (c >= 0x20) g.text += utf8(c);
                    a = static_cast<size_t>(e - f[10].c_str()) + 1;
                }
            }
            if (g.size < 1.f) continue;
            if (f.size() >= 12 && g.uni > 0x20 && g.uni < 0x7F) {
                auto& [same, all] = shifted[g.font];
                ++all, same += static_cast<uint32_t>(std::strtoul(f[11].c_str(), nullptr, 16)) + 29 == g.uni;
            }
            if (f.size() >= 12 && g.uni == 0x20) {
                auto& b = blanks[f[5]];
                const float w = g.adv / g.size;
                if (auto it = b.find(f[11]); it == b.end()) b[f[11]] = w; else it->second = std::min(it->second, w);
                g.flags |= 4;
                g.name = f[11];
            }
            if (dx < 0.98f) {
                if (dx < 0.9f && !g.text.empty()) pages.back().rotated.push_back(std::move(g));
                continue;
            }
            {
                auto& pg = pages.back();
                if ((g.uni == 0x20 || g.uni == 0xA0 || g.name == "space") && !(g.flags & 4)) { ++pg.spaces; if (!pg.seats.empty()) pg.seats.back().space = true; }
                else pg.seats.push_back({g.x, g.x + g.adv, g.base, g.size, false}), pg.seat_code.push_back(g.flags & 4 ? f[5] + " " + g.name : std::string());
            }
            if (g.flags & 1) { ++pages.back().hidden; continue; }
            if ((g.uni == 0x20 || g.uni == 0xA0 || g.name == "space") && g.name != "suppress" && !(g.flags & 4)) continue;
            pages.back().glyphs.push_back(std::move(g));
        }
    }
    for (auto& p : pages) {
        auto settle = [&](std::vector<PdfGlyph>& v, bool keep) {
            std::erase_if(v, [&](PdfGlyph& g) {
                if (!(g.flags & 4)) return false;
                const auto& b = blanks[std::to_string(g.font)];
                const auto narrow = std::min_element(b.begin(), b.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
                const bool letter = b.size() > 1 && g.name != narrow->first && b.at(g.name) > 1.15f * narrow->second;
                const uint32_t code = static_cast<uint32_t>(std::strtoul(g.name.c_str(), nullptr, 16)) + 29;
                g.name.clear();
                if (letter) {
                    const auto [same, all] = shifted[g.font];
                    const bool known = all >= 5 && same * 10 >= all * 9 && code > 0x20 && code < 0x7F;
                    g.uni = known ? code : 0xFFFD, g.text = utf8(g.uni), ++p.lost;
                    return false;
                }
                g.flags &= ~4;
                return !keep;
            });
        };
        settle(p.glyphs, false);
        settle(p.rotated, true);
        // Of the letters in writing order, the real spaces leave.
        std::vector<GlyphPage::Seat> seats;
        for (size_t k = 0; k < p.seats.size(); ++k) {
            const std::string& c = p.seat_code[k];
            if (!c.empty()) {
                const auto& b = blanks[c.substr(0, c.find(' '))];
                const std::string code = c.substr(c.find(' ') + 1);
                const auto narrow = std::min_element(b.begin(), b.end(), [](const auto& x, const auto& y) { return x.second < y.second; });
                if (b.size() < 2 || code == narrow->first || b.at(code) <= 1.15f * narrow->second) { ++p.spaces; if (!seats.empty()) seats.back().space = true; continue; }
            }
            seats.push_back(p.seats[k]);
        }
        p.seats = std::move(seats);
        p.seat_code.clear();
    }
    const int nf = fonts.empty() ? 0 : fonts.rbegin()->first + 1;
    for (auto& p : pages) {
        p.fonts.resize(static_cast<size_t>(nf));
        for (auto& [i, n] : fonts) p.fonts[static_cast<size_t>(i)] = n;
    }
    correct_pi_fonts(pages);
    return pages;
}

bool is_scanned_page(const GlyphPage& pg) {
    if (pg.hidden > 20 && pg.hidden > 2 * pg.glyphs.size()) return true;
    for (const auto& r : pg.images)
        if ((std::min(r.x1, pg.width) - std::max(r.x0, 0.f)) * (std::min(r.y1, pg.height) - std::max(r.y0, 0.f)) > 0.7f * pg.width * pg.height) return true;
    return false;
}

std::vector<MathSpan> extract_glyph_math(const GlyphPage& pg) {
    std::vector<MathSpan> spans;
    if (pg.glyphs.empty()) return spans;
    std::vector<FontInfo> fi;
    for (const auto& n : pg.fonts) fi.push_back(classify_font(n));
    size_t n_math = 0;
    std::vector<El> els;
    els.reserve(pg.glyphs.size());
    for (size_t i = 0; i < pg.glyphs.size(); ++i) {
        const auto& g = pg.glyphs[i];
        els.push_back(make_el(g, static_cast<int>(i), fi[static_cast<size_t>(g.font)]));
        n_math += els.back().strong;
    }
    if (n_math < 2) return spans;
    // Arrows of diagrams and exact sequences are drawn: a thin line with a small bent or slanted head at one end.
    std::vector<PdfRule> shafts;
    {
        const float em = body_size(els);
        struct Arrow { PdfRule r; bool right; };
        std::vector<Arrow> arrows;
        for (const auto& r : pg.rules) {
            const float y = 0.5f * (r.y0 + r.y1), len = r.x1 - r.x0;
            if (r.y1 - r.y0 > 1.2f || len < 0.8f * em || len > 9 * em) continue;
            int right = 0, left = 0;
            for (const auto& l : pg.lines) {
                if (l.p.size() < 3) continue;
                float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f;
                for (const auto& q : l.p) x0 = std::min(x0, q.first), x1 = std::max(x1, q.first), y0 = std::min(y0, q.second), y1 = std::max(y1, q.second);
                if (y1 - y0 > 0.9f * em || y1 - y0 < 0.15f * em || x1 - x0 > 0.6f * em || std::abs(y0 + y1 - 2 * y) > 0.12f * em) continue;
                right += std::abs(x1 - r.x1) < 0.12f * em, left += std::abs(x0 - r.x0) < 0.12f * em;
            }
            if (right || left) arrows.push_back({r, right >= left});
        }
        std::vector<char> used(arrows.size(), 0);
        for (size_t i = 0; i < arrows.size(); ++i) {
            if (used[i]) continue;
            const PdfRule& r = arrows[i].r;
            float y = 0.5f * (r.y0 + r.y1);
            std::string t = arrows[i].right ? "\\to" : "\\leftarrow";
            for (size_t j = i + 1; j < arrows.size(); ++j) {  // two arrows on top of each other
                const PdfRule& q = arrows[j].r;
                if (used[j] || std::abs(q.x0 - r.x0) > 0.3f * em || std::abs(q.x1 - r.x1) > 0.3f * em || std::abs(q.y0 - r.y0) > 0.7f * em) continue;
                used[j] = 1, shafts.push_back(q);
                t = arrows[i].right == arrows[j].right ? arrows[i].right ? "\\rightrightarrows" : "\\leftleftarrows" : "\\rightleftarrows";
                y = 0.25f * (r.y0 + r.y1 + q.y0 + q.y1);
                break;
            }
            // Something stands on its line on both sides.
            bool l = false, e = false;
            for (const auto& g : els) {
                if (std::abs(g.base - 0.25f * em - y) > 0.2f * em || g.size < 0.8f * em) continue;
                l = l || (g.x1 < r.x0 + 1 && r.x0 - g.x1 < 1.6f * em), e = e || (g.x0 > r.x1 - 1 && g.x0 - r.x1 < 1.6f * em);
            }
            if (!l || !e) continue;
            shafts.push_back(r);
            El a;
            a.x0 = r.x0, a.x1 = r.x1, a.base = y + 0.25f * em, a.size = em, a.top = a.base - 0.55f * em, a.bot = a.base + 0.05f * em;
            a.k = K::Rel, a.tex = t, a.strong = true;
            // The neighbours stand further away than in a formula of letters.
            a.x0 -= 0.5f * em, a.x1 += 0.5f * em;
            els.push_back(a);
        }
    }
    // Publisher PDFs without TeX or OpenType math fonts use Symbol-like fonts for stray characters in prose
    // ("200 um", "p < 0.05"). There only structured formulas count as math.
    size_t n_tex = 0;
    for (const auto& g : pg.glyphs) {
        const Fam f = fi[static_cast<size_t>(g.font)].fam;
        n_tex += (f != Fam::Text && f != Fam::Italic && f != Fam::OtherMath) || (g.uni >= 0x1D400 && g.uni <= 0x1D7FF);
    }
    const bool tex_math = n_tex >= 3;
    auto keep_as_text = [&](const std::string& t) {
        const bool structured = t.find("frac") != std::string::npos || t.find("\\sum") != std::string::npos || t.find("\\int") != std::string::npos ||
                                t.find("\\sqrt") != std::string::npos || t.find("\\begin") != std::string::npos;
        if (!tex_math) return !(structured || (t.find('=') != std::string::npos && (t.find('_') != std::string::npos || t.find('^') != std::string::npos)));
        // Plain numbers with an uncertainty or sign ("0.36 \\pm 0.14") read better as text.
        std::string u = replace_all(replace_all(t, "\\pm", ""), "\\%", "");
        return u.find_first_not_of("0123456789.,+-() ") == std::string::npos;
    };

    // 1. Visual components: glyphs that sit side by side, plus fraction bars, operators and their limits.
    std::vector<PdfRule> bars;
    for (const auto& r : pg.rules)
        if (r.x1 - r.x0 > 2 * (r.y1 - r.y0) && r.x1 - r.x0 < 0.75f * pg.width &&
            std::none_of(shafts.begin(), shafts.end(), [&](const PdfRule& q) { return q.x0 == r.x0 && q.x1 == r.x1 && q.y0 == r.y0; })) bars.push_back(r);
    const int n = static_cast<int>(els.size());
    DSU dsu(els.size() + bars.size());
    std::vector<int> byx(els.size());
    std::iota(byx.begin(), byx.end(), 0);
    std::sort(byx.begin(), byx.end(), [&](int a, int b) { return els[a].x0 < els[b].x0; });
    const float body = body_size(els);
    float max_w = 0, max_sz = 0;
    for (const auto& e : els) { max_w = std::max(max_w, e.x1 - e.x0); max_sz = std::max(max_sz, e.size); }
    max_sz = std::min(max_sz, 40.f);
    // Glyphs of lim, max, sup, ...: only these text words take a condition underneath.
    std::vector<bool> lim_glyph(els.size(), false);
    {
        std::map<int, std::vector<int>> rows;
        for (int i : byx) if (els[i].letter) rows[static_cast<int>(std::lround(els[i].base * 4))].push_back(i);
        for (auto& [y, ids] : rows)
            for (size_t i = 0; i < ids.size();) {
                size_t j = i + 1;
                std::string w = els[ids[i]].raw;
                while (j < ids.size() && els[ids[j]].x0 - els[ids[j - 1]].x1 < 0.13f * els[ids[j]].size) w += els[ids[j++]].raw;
                if (limit_func(w)) for (size_t k = i; k < j; ++k) lim_glyph[static_cast<size_t>(ids[k])] = true;
                i = j;
            }
    }
    // The measures in reading order, close together in memory: most pairs of a page are only looked at to be passed over.
    struct Extent { float x0, x1, top, bot, base, size; };
    std::vector<Extent> ext;
    ext.reserve(els.size());
    for (int i : byx) { const El& e = els[static_cast<size_t>(i)]; ext.push_back({e.x0, e.x1, e.top, e.bot, e.base, e.size}); }
    for (int a = 0; a < n; ++a) {
        const El& p = els[byx[a]];
        const Extent& pe = ext[static_cast<size_t>(a)];
        for (int b = a + 1; b < n; ++b) {
            const Extent& qe = ext[static_cast<size_t>(b)];
            if (qe.x0 - pe.x1 > 1.1f * max_sz && qe.x0 > pe.x0 + max_w) break;
            const float sz = std::max(pe.size, qe.size);
            // No rule below reaches further than one size up or down, neither between the boxes nor between the baselines.
            if (std::abs(pe.base - qe.base) > sz && std::max(pe.top, qe.top) - std::min(pe.bot, qe.bot) > sz) continue;
            const El& q = els[byx[b]];
            const float gap = q.x0 - p.x1;
            const float ov = std::min(p.bot, q.bot) - std::max(p.top, q.top);
            const float dbase = std::abs(p.base - q.base);
            const float ratio = std::min(p.size, q.size) / sz;
            const bool xover = std::max(p.x0, q.x0) < std::min(p.x1, q.x1);
            bool link = false;
            auto script_of = [&](const El& s, const El& o) {  // s is a sub- or superscript size glyph next to o
                const float d = (o.base - s.base) / o.size;   // > 0: raised
                return (d > 0.18f && d < 0.58f) || (d < -0.06f && d > -0.42f);
            };
            if (p.k == K::Accent || q.k == K::Accent) {
                const El& ac = p.k == K::Accent ? p : q;
                const El& o = p.k == K::Accent ? q : p;
                const float d = o.base - ac.base;
                link = ac.x0 < o.x1 + 0.3f * sz && o.x0 < ac.x1 + 0.3f * sz && d > -0.12f * sz && d < 0.6f * sz && std::abs(ac.size - o.size) < 0.35f * sz;
            } else if (p.tall || q.tall) {
                const El& t = p.tall ? p : q;
                const El& o = p.tall ? q : p;
                const float m = o.tall ? 0.f : (o.size < 0.85f * t.size && gap < 0.25f * sz) ? 0.3f * t.size : 0.05f * t.size;
                link = gap < 0.85f * sz && o.cy() > t.top - m && o.cy() < t.bot + m;
            } else if (ratio > 0.85f) {
                link = gap < 0.85f * sz && dbase < 0.07f * sz;
                const bool cong = (p.tex == "\\sim" && q.tex == "=") || (q.tex == "\\sim" && p.tex == "=");  // the tilde and the equals sign come from different fonts
                if (!link && xover && ((p.strong && q.strong) || cong) && dbase < 0.5f * sz && std::abs(p.cx() - q.cx()) < 0.15f * sz) link = true;  // stacked relation
            } else if (gap >= 0.3f * sz && gap < 0.85f * sz && p.size < q.size) {
                link = script_of(p, q);
            } else if (gap < 0.3f * sz && gap > -0.4f * sz) {
                const El& sm = p.size < q.size ? p : q;
                const El& bg = p.size < q.size ? q : p;
                const float d = (bg.base - sm.base) / bg.size;
                link = script_of(sm, bg) || (ratio < 0.62f && d > -0.55f && d < 0.82f) || (dbase < 0.06f * sz && gap < 0.2f * sz);
            }
            (void)ov;
            if (!link && (p.k == K::Op || q.k == K::Op)) {
                const El& o = p.k == K::Op ? p : q;
                const El& s = p.k == K::Op ? q : p;
                if (s.size < 0.85f * o.size && s.cx() > o.x0 - 0.4f * o.size && s.cx() < o.x1 + 0.4f * o.size && std::max(s.top - o.bot, o.top - s.bot) < 0.55f * o.size) link = true;
            }
            if (!link && p.k == K::Piece && q.k == K::Piece && std::abs(p.x0 - q.x0) < 1.f && ov > -0.4f * sz) link = true;
            // lim / max / sup with a condition underneath
            if (!link && ov <= 0 && std::max(p.x0, q.x0) < std::min(p.x1, q.x1)) {
                const El& u = p.top < q.top ? p : q;
                const El& l = p.top < q.top ? q : p;
                const size_t ui = static_cast<size_t>(p.top < q.top ? byx[a] : byx[b]);
                if (lim_glyph[ui] && l.size < 0.8f * u.size && l.top - u.bot < 0.45f * u.size && l.top - u.base < 0.6f * u.size) link = true;
            }
            if (link) dsu.join(byx[a], byx[b]);
        }
    }
    // True when the glyphs next to a rule continue past its ends on the same baseline: then they belong to a
    // neighbouring text line, not to a numerator or denominator.
    auto runs_past = [&](const PdfRule& r, const El& e) {
        for (int i = 0; i < n; ++i) {
            const El& o = els[i];
            if (std::abs(o.base - e.base) > 0.05f * e.size || std::abs(o.size - e.size) > 0.1f * e.size) continue;
            if (o.x1 < r.x0 - 0.05f * e.size && r.x0 - o.x1 < 0.45f * e.size) return true;
            if (o.x0 > r.x1 + 0.05f * e.size && o.x0 - r.x1 < 0.45f * e.size) return true;
            if ((o.x0 < r.x0 - 0.3f * e.size && o.x1 > r.x0) || (o.x1 > r.x1 + 0.3f * e.size && o.x0 < r.x1)) return true;
        }
        return false;
    };
    for (size_t r = 0; r < bars.size(); ++r) {
        const float ry = 0.5f * (bars[r].y0 + bars[r].y1);
        bool up = false, dn = false, rad = false;
        for (const auto& e : els) rad = rad || (e.k == K::Radical && std::abs(e.x1 - bars[r].x0) < 0.3f * e.size && std::abs(e.top - ry) < 0.4f * e.size);
        std::vector<int> touch;
        for (int i = 0; i < n; ++i) {
            const El& e = els[i];
            const bool in = e.cx() > bars[r].x0 - 0.5f && e.cx() < bars[r].x1 + 0.5f;
            if (in && e.cy() < ry && ry - e.bot < bar_gap(e, body, true)) { if (!rad && !runs_past(bars[r], e)) { up = true; touch.push_back(i); } }
            else if (in && e.cy() > ry && e.top - ry < (rad ? 0.62f * e.size : bar_gap(e, body, false)) && (rad || e.top - ry < 0.3f * e.size || !runs_past(bars[r], e))) { dn = true; touch.push_back(i); }
            else if (!in && std::abs(e.base - 0.25f * e.size - ry) < 0.2f * e.size && std::max(e.x0 - bars[r].x1, bars[r].x0 - e.x1) < 0.5f * e.size) touch.push_back(i);
            else if (e.k == K::Radical && std::abs(e.x1 - bars[r].x0) < 0.3f * e.size && std::abs(e.top - ry) < 0.4f * e.size) touch.push_back(i);
        }
        int letters = 0, strong = 0;
        for (int i : touch) { letters += els[i].letter; strong += els[i].strong; }
        const bool narrow = letters <= 4 && up && dn && bars[r].x1 - bars[r].x0 < 4 * body;
        if ((up || dn) && (strong > 0 || narrow) && letters <= 14 + 2 * strong)
            for (int i : touch) dsu.join(i, n + static_cast<int>(r));
    }
    std::map<int, std::vector<int>> comp;
    for (int i = 0; i < n; ++i) comp[dsu.find(i)].push_back(i);

    // Isolated entries (matrix zeros, case conditions) belong to the delimiters that enclose them.
    {
        std::vector<std::pair<int, El>> encl;
        for (auto& [root, ids] : comp) {
            std::vector<El> v;
            for (int i : ids) v.push_back(els[i]);
            merge_pieces(v);
            const El box = merge_box(v);
            for (size_t i = 0; i < v.size(); ++i) {
                if (!v[i].tall || v[i].h() < 2.2f * v[i].size || (v[i].k != K::Open && v[i].tex != "|" && v[i].tex != "\\|")) continue;
                El r = v[i];
                r.x1 = v[i].x1;
                bool closed = false;
                // The closing delimiter may live in another component.
                for (const auto& e : els)
                    if (e.tall && e.k != K::Op && e.x0 > v[i].x1 && std::abs(e.top - v[i].top) < 0.3f * v[i].size && e.tex != v[i].tex) { r.x1 = closed ? std::min(r.x1, e.x1) : e.x1; closed = true; }
                if (!closed) r.x1 = std::max(box.x1, v[i].x1 + 1.5f * v[i].size);
                encl.push_back({root, r});
            }
        }
        for (auto& [root, r] : encl)
            for (auto& [o, ids] : comp) {
                if (dsu.find(o) == dsu.find(root) || ids.size() > 60) continue;
                std::vector<El> v;
                for (int i : ids) v.push_back(els[i]);
                const El b = merge_box(v);
                if (b.x0 > r.x0 - 0.1f * r.size && b.cx() < r.x1 && b.cy() > r.top - 0.1f * r.size && b.cy() < r.bot + 0.1f * r.size) dsu.join(o, root);
            }
        comp.clear();
        for (int i = 0; i < n; ++i) comp[dsu.find(i)].push_back(i);
    }

    // 2. Reduce every component; classify as display or as a text line with inline math.
    struct Line {
        std::vector<El> at;
        std::vector<int> cls;
        float base, size, y0, y1;
        bool taken;
        float x0() const { return at.empty() ? 1e9f : at.front().x0; }
    };
    std::vector<Line> lines;
    struct Disp { std::vector<El> el; std::vector<PdfRule> rules; El box; };
    std::vector<Disp> disp;
    for (auto& [root, ids] : comp) {
        size_t strong = 0;
        for (int i : ids) strong += els[i].strong;
        std::vector<El> v;
        for (int i : ids) v.push_back(els[i]);
        std::vector<PdfRule> rs;
        for (size_t r = 0; r < bars.size(); ++r) if (dsu.find(n + static_cast<int>(r)) == dsu.find(root)) rs.push_back(bars[r]);
        if (strong == 0) {
            // "= 0 (12)" style tails without math fonts are only useful next to a display formula.
            if (ids.size() <= 24) {
                auto w = join_words(v);
                bool prose = false, any = false;
                for (auto& e : w) { prose = prose || (e.letter && e.raw.size() > 1 && !func_names().count(e.raw)); any = any || e.k == K::Rel || e.k == K::Bin; }
                if (!prose && any) disp.push_back({v, rs, merge_box(v)});
            }
            continue;
        }
        auto w = join_words(v);
        int prose = 0, tall = 0;
        for (auto& e : w) { prose += is_prose_word(e); tall += e.tall && e.h() > 2.3f * e.size; }
        if (prose == 0 || (tall > 0 && prose <= 6)) {
            disp.push_back({v, rs, merge_box(v)});
            continue;
        }

        // Inline: reduce in two dimensions, then cut the atom sequence into math runs.
        merge_pieces(v);
        apply_dots(v);
        apply_cong(v);
        apply_accents(v);
        apply_rules(v, rs, body);
        auto at = row_atoms(std::move(v));
        float ly0 = 1e9f, ly1 = -1e9f;
        for (auto& e : at) if (e.letter) { ly0 = std::min(ly0, e.base - 0.75f * e.size); ly1 = std::max(ly1, e.base + 0.25f * e.size); }
        const size_t m = at.size();
        auto lone_italic = [&](size_t i) {
            const El& e = at[i];
            return e.letter && e.italic && e.raw.size() == 1 && ascii_alpha(static_cast<unsigned char>(e.raw[0])) && e.raw != "a" && e.raw != "I" && e.raw != "A" &&
                   !(i > 0 && at[i - 1].letter && at[i - 1].italic) && !(i + 1 < m && at[i + 1].letter && at[i + 1].italic);
        };
        std::vector<int> cls(m, 0);  // 0 text, 1 weak, 2 strong
        for (size_t i = 0; i < m; ++i) {
            const El& e = at[i];
            const bool lone_bold = e.letter && e.bold && e.raw.size() == 1 && ascii_alpha(static_cast<unsigned char>(e.raw[0])) &&
                !(i > 0 && at[i - 1].letter && at[i - 1].bold) && !(i + 1 < m && at[i + 1].letter && at[i + 1].bold);
            if (e.strong || lone_italic(i) || lone_bold) cls[i] = 2;
            else if (e.word_base && e.scripts) cls[i] = e.raw.size() <= 2 || func_names().count(e.raw) ? 2 : 0;
            else if (e.letter && (func_names().count(e.raw) || limit_func(e.raw))) cls[i] = 1;
            else if (e.letter && e.raw.size() == 1 && e.raw != "a" && e.raw != "I" && !e.italic) cls[i] = 1;
            else if (e.weak) cls[i] = e.scripts ? 2 : 1;
        }
        // Roman operator names: "Fix(Q)", "Cov(X)". Prose always has a space before a parenthesis.
        for (size_t i = 0; i + 2 < m; ++i)
            if (cls[i] == 0 && at[i].k == K::Word && !at[i].italic && at[i].raw.size() >= 2 && at[i].raw.size() <= 6 && at[i + 1].k == K::Open && !at[i + 1].scripts &&
                at[i + 1].x0 - at[i].x1 < 0.1f * at[i].size && cls[i + 2] == 2) {
                cls[i] = 1;
                at[i].tex = "\\operatorname{" + at[i].raw + "}";
                at[i].letter = false;
            }
        std::vector<int> depth(m, 0);
        for (size_t i = 0, d = 0; i < m; ++i) {
            if (at[i].k == K::Open && cls[i] && (i + 1 < m && cls[i + 1] == 2)) ++d;
            else if (cls[i] == 0 && at[i].letter && at[i].raw.size() > 2) d = 0;
            depth[i] = static_cast<int>(d);
            if (at[i].k == K::Close && d > 0) --d;
        }
        for (size_t i = 0; i < m; ++i) {
            // Semicolons and colons have no math-font variant, so inside parentheses they are math.
            if (cls[i] == 1 && depth[i] > 0 && (at[i].tex == ";" || at[i].tex == ":")) continue;
            // Text-font comma, period, colon and semicolon followed by a word space end a formula.
            if (cls[i] == 1 && at[i].k == K::Punct) {
                const float gap = i + 1 < m ? at[i + 1].x0 - at[i].x1 : 1e9f;
                if (gap > 0.13f * at[i].size) cls[i] = 0;
            }
            if (cls[i] == 1 && at[i].tex == ":" && i + 1 < m && at[i + 1].x0 - at[i].x1 > 0.2f * at[i].size && i > 0 && at[i].x0 - at[i - 1].x1 < 0.12f * at[i].size) cls[i] = 0;
            if (cls[i] == 1 && at[i].letter && at[i].raw.size() == 1) {  // roman capital: needs a math neighbour
                const bool l = i > 0 && at[i].x0 - at[i - 1].x1 < 0.12f * at[i].size && cls[i - 1] == 2;
                const bool r = i + 1 < m && at[i + 1].x0 - at[i].x1 < 0.12f * at[i].size && cls[i + 1] == 2;
                if (!l && !r) cls[i] = 0;
            }
            if (cls[i] == 1 && at[i].tex == "-" && at[i].x1 - at[i].x0 < 0.5f * at[i].size) cls[i] = 0;  // hyphen
        }
        float base = 0, bsz = 0;
        for (auto& e : at) if (e.letter) { base = e.base; bsz = std::max(bsz, e.size); }
        lines.push_back({std::move(at), std::move(cls), base, bsz, ly0, ly1, false});
    }
    std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) { return a.base < b.base; });
    auto op = [](const El& e) { return (e.k == K::Rel || e.k == K::Bin) && !e.letter; };
    // Index of the first atom of the trailing math run, or size() when the line ends in text.
    auto tail_run = [](const Line& l) { size_t a = l.at.size(); while (a > 0 && l.cls[a - 1]) --a; return a; };
    for (size_t i = 0; i < lines.size(); ++i) {
        for (size_t li = i, hops = 0; hops < 4; ++hops) {
            Line& L = lines[i];
            const size_t a = tail_run(L);
            if (a == L.at.size()) break;
            int open = 0;
            bool strong = false;
            for (size_t k = a; k < L.at.size(); ++k) { open += L.at[k].k == K::Open; open -= L.at[k].k == K::Close && L.at[k].tex[0] != '!'; strong = strong || L.cls[k] == 2; }
            // Next line of the same column.
            const Line& P = lines[li];
            size_t nx = lines.size();
            for (size_t j = 0; j < lines.size(); ++j) {
                const Line& N = lines[j];
                const float d = N.base - P.base;
                if (j == li || N.at.empty() || d < 0.7f * P.size || d > 2.1f * P.size) continue;
                if (N.x0() > P.x0() + 2.5f * P.size || N.x0() < P.x0() - 2.5f * P.size) continue;
                if (nx == lines.size() || N.base < lines[nx].base) nx = j;
            }
            if (nx == lines.size() || lines[nx].taken || !lines[nx].cls[0]) break;
            Line& N = lines[nx];
            size_t b = 0;
            while (b < N.at.size() && N.cls[b]) ++b;
            bool ns = strong;
            for (size_t k = 0; k < b; ++k) ns = ns || N.cls[k] == 2;
            const bool join = ns && (op(L.at.back()) || (op(N.at[0]) && N.at[0].tex != "-") || open > 0);
            if (!join) break;
            const float shift = L.at.back().x1 + 0.25f * L.size - N.at[0].x0;
            const bool all = b == N.at.size();
            for (size_t k = 0; k < b; ++k) {
                El e = N.at[k];
                e.x0 += shift; e.x1 += shift;
                e.moved = true;
                L.at.push_back(std::move(e));
                L.cls.push_back(N.cls[k]);
            }
            N.at.erase(N.at.begin(), N.at.begin() + static_cast<long>(b));
            N.cls.erase(N.cls.begin(), N.cls.begin() + static_cast<long>(b));
            if (!all) break;
            N.taken = true;
            li = nx;
        }
    }
    for (auto& L : lines) {
        auto& at = L.at;
        auto& cls = L.cls;
        const size_t m = at.size();
        const float ly0 = L.y0, ly1 = L.y1;
        for (size_t i = 0; i < m;) {
            if (!cls[i]) { ++i; continue; }
            size_t j = i;
            while (j < m && cls[j]) ++j;
            size_t a = i, b = j;
            i = j;
            auto trim = [&]() {
                for (bool more = true; more && a < b;) {
                    more = false;
                    int depth = 0, first_bad = -1;
                    std::vector<size_t> st;
                    for (size_t k = a; k < b; ++k) {
                        if (at[k].k == K::Open) st.push_back(k);
                        if (at[k].k == K::Close && at[k].tex[0] != '!' && at[k].tex[0] != '?') { if (st.empty()) { first_bad = static_cast<int>(k); break; } st.pop_back(); }
                    }
                    (void)depth;
                    if (first_bad >= 0 && cls[static_cast<size_t>(first_bad)] == 1) {
                        if (static_cast<size_t>(first_bad) == b - 1) { --b; more = true; continue; }
                    }
                    if (!st.empty() && st.front() == a && cls[a] == 1) { ++a; more = true; continue; }
                    const El& l = at[a];
                    const El& r = at[b - 1];
                    if (cls[a] == 1 && (l.k == K::Punct || l.k == K::Close || l.tex == ":")) { ++a; more = true; continue; }
                    if (cls[b - 1] == 1 && (r.k == K::Punct || r.k == K::Open || r.tex == ":" || r.tex == "/")) { --b; more = true; continue; }
                    if (cls[b - 1] == 2 && r.k == K::Punct) { --b; more = true; continue; }
                    // Numbers separated from the formula by a word space and no operator ("Lemma 3 x").
                    if (b - a >= 2 && cls[a] == 1 && at[a].k == K::Ord && at[a + 1].k == K::Ord && at[a + 1].x0 - at[a].x1 > 0.16f * at[a].size) { ++a; more = true; continue; }
                }
            };
            trim();
            if (a >= b) continue;
            bool any = false, rel = false, digit = false;
            for (size_t k = a; k < b; ++k) {
                any = any || cls[k] == 2;
                rel = rel || at[k].tex == "=" || at[k].tex == "<" || at[k].tex == ">" || at[k].tex == "+";
                digit = digit || (at[k].tex.size() == 1 && std::isdigit(static_cast<unsigned char>(at[k].tex[0])));
            }
            if (!any && !(rel && digit && b - a >= 3)) continue;
            std::vector<El> run(at.begin() + static_cast<long>(a), at.begin() + static_cast<long>(b));
            MathSpan s;
            const El box = merge_box(run);
            std::vector<El> here;
            for (const auto& e : run) if (!e.moved) here.push_back(e);
            const El hb = here.empty() ? box : merge_box(here);
            s.x0 = hb.x0; s.x1 = hb.x1; s.y0 = hb.top; s.y1 = hb.bot;
            s.line_y0 = ly0; s.line_y1 = ly1;
            s.latex = plain_fracs(concat(run), false);
            s.glyphs = box.g;
            if (!s.latex.empty() && balanced(s.latex) && !keep_as_text(s.latex)) spans.push_back(std::move(s));
        }
    }

    // 3. Display formulas: join parts on the same row, drop equation numbers, convert.
    std::sort(disp.begin(), disp.end(), [](const Disp& a, const Disp& b) { return a.box.x0 < b.box.x0; });
    auto eq_number = [&](const Disp& d) {
        std::string t;
        for (const auto& e : d.el) t += e.tex;
        return t.size() >= 3 && t.size() <= 9 && t[0] == '(' && t.back() == ')' && d.box.x1 - d.box.x0 < 60 &&
               std::none_of(t.begin() + 1, t.end() - 1, [](char c) { return !(std::isalnum(static_cast<unsigned char>(c)) || c == '.' || c == '\''); });
    };
    std::vector<bool> gone(disp.size(), false);
    for (bool more = true; more;) {
        more = false;
        for (size_t i = 0; i < disp.size(); ++i) {
            if (gone[i] || eq_number(disp[i])) continue;
            for (size_t j = 0; j < disp.size(); ++j) {
                if (i == j || gone[j] || eq_number(disp[j])) continue;
                const El &a = disp[i].box, &b = disp[j].box;
                const float gap = std::max(b.x0 - a.x1, a.x0 - b.x1);
                const float ov = std::min(a.bot, b.bot) - std::max(a.top, b.top);
                if (gap > 2.6f * std::max(a.size, b.size) || ov < 0.45f * std::min(a.h(), b.h())) continue;
                disp[i].el.insert(disp[i].el.end(), disp[j].el.begin(), disp[j].el.end());
                disp[i].rules.insert(disp[i].rules.end(), disp[j].rules.begin(), disp[j].rules.end());
                disp[i].box = merge_box({a, b});
                gone[j] = true;
                more = true;
            }
        }
    }
    for (size_t i = 0; i < disp.size(); ++i) {
        if (gone[i]) continue;
        auto& d = disp[i];
        size_t strong = 0;
        for (const auto& e : d.el) strong += e.strong;
        if (strong == 0) continue;
        const El box = merge_box(d.el);
        merge_pieces(d.el);
        apply_dots(d.el);
        apply_cong(d.el);
        apply_accents(d.el);
        apply_rules(d.el, d.rules, body);
        auto at = row_atoms(std::move(d.el));
        if (at.empty()) continue;
        MathSpan s;
        s.x0 = box.x0; s.x1 = box.x1; s.y0 = s.line_y0 = box.top; s.y1 = s.line_y1 = box.bot;
        s.latex = plain_fracs(concat(at), true);
        s.display = s.latex != "\\square" && s.latex != "\\blacksquare";  // the sign at the end of a proof is no formula
        s.glyphs = box.g;
        if (!s.latex.empty() && balanced(s.latex) && !keep_as_text(s.latex)) spans.push_back(std::move(s));
    }
    return spans;
}

namespace {
float xml_attr(const std::string& s, size_t a, size_t b, const char* name) {
    const std::string pat = std::string(name) + "=\"";
    const size_t p = s.find(pat, a);
    return p == std::string::npos || p > b ? 0.f : std::strtof(s.c_str() + p + pat.size(), nullptr);
}
std::string xml_escape(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '&') o += "&amp;"; else if (c == '<') o += "&lt;"; else if (c == '>') o += "&gt;"; else o += c; }
    return o;
}
std::string word_xml(float x0, float y0, float x1, float y1, const std::string& t) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "<word xMin=\"%.3f\" yMin=\"%.3f\" xMax=\"%.3f\" yMax=\"%.3f\">", x0, y0, x1, y1);
    return buf + xml_escape(t) + "</word>\n";
}
}  // namespace

void correct_page_frames(std::string& xml, const std::vector<GlyphPage>& pages) {
    std::string out;
    out.reserve(xml.size());
    size_t pos = 0;
    for (const auto& pg : pages) {
        const size_t ps = xml.find("<page ", pos);
        if (ps == std::string::npos) break;
        const size_t te = xml.find('>', ps);
        size_t pe = xml.find("</page>", ps);
        if (te == std::string::npos) break;
        if (pe == std::string::npos) pe = xml.size();
        out.append(xml, pos, ps - pos);
        char buf[96];
        std::snprintf(buf, sizeof buf, "<page width=\"%.3f\" height=\"%.3f\">", pg.width, pg.height);
        out += buf;
        size_t cur = te + 1;
        while (true) {
            const size_t ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pe) break;
            const size_t e = xml.find('>', ws);
            size_t we = xml.find("</word>", e);
            if (we == std::string::npos) break;
            we += 7;
            const float cx = 0.5f * (xml_attr(xml, ws, e, "xMin") + xml_attr(xml, ws, e, "xMax")), cy = 0.5f * (xml_attr(xml, ws, e, "yMin") + xml_attr(xml, ws, e, "yMax"));
            const bool seen = cx > 0 && cy > 0 && cx < pg.width && cy < pg.height;
            out.append(xml, cur, (seen ? we : ws) - cur);
            cur = we;
        }
        out.append(xml, cur, pe - cur);
        pos = pe;
    }
    out.append(xml, pos, std::string::npos);
    xml = std::move(out);
}

void restore_lost_letters(std::string& xml, const std::vector<GlyphPage>& pages) {
    size_t pos = 0;
    for (const auto& pg : pages) {
        const size_t ps = xml.find("<page ", pos);
        if (ps == std::string::npos) return;
        size_t pe = xml.find("</page>", ps);
        if (pe == std::string::npos) pe = xml.size();
        pos = pe;
        if (!pg.lost) continue;
        struct Word { size_t a, b; float x0, y0, x1, y1; std::string text; bool changed; };
        std::vector<Word> v;
        for (size_t cur = ps;;) {
            const size_t ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pe) break;
            const size_t te = xml.find('>', ws), we = xml.find("</word>", te);
            if (we == std::string::npos) break;
            v.push_back({ws, we + 7, xml_attr(xml, ws, te, "xMin"), xml_attr(xml, ws, te, "yMin"), xml_attr(xml, ws, te, "xMax"), xml_attr(xml, ws, te, "yMax"), xml.substr(te + 1, we - te - 1), false});
            cur = we + 7;
        }
        for (const auto& g : pg.glyphs) {
            if (!(g.flags & 4) || g.uni == 0xFFFD) continue;
            Word* best = nullptr;
            float near = 0.12f * g.size;
            bool before = false;
            for (auto& w : v) {
                if (g.base < w.y0 || g.base > w.y1 + 0.1f * g.size) continue;
                if (const float d = std::abs(g.x - w.x1); d < near) near = d, best = &w, before = false;
                if (const float d = std::abs(g.x + g.adv - w.x0); d < near) near = d, best = &w, before = true;
            }
            if (!best) continue;
            const std::string t = g.uni == '<' ? "&lt;" : g.uni == '>' ? "&gt;" : g.uni == '&' ? "&amp;" : g.text;
            if (before) best->text = t + best->text, best->x0 = g.x; else best->text += t, best->x1 = g.x + g.adv;
            best->changed = true;
        }
        std::string out;
        size_t cur = ps;
        for (const auto& w : v) {
            if (!w.changed) continue;
            char buf[160];
            std::snprintf(buf, sizeof buf, "<word xMin=\"%.3f\" yMin=\"%.3f\" xMax=\"%.3f\" yMax=\"%.3f\">", w.x0, w.y0, w.x1, w.y1);
            out.append(xml, cur, w.a - cur);
            out += buf + w.text + "</word>";
            cur = w.b;
        }
        if (cur == ps) continue;
        out.append(xml, cur, pe - cur);
        xml.replace(ps, pe - ps, out);
        pos = ps + out.size();
    }
}

void drop_double_words(std::string& xml) {
    struct Seen { float x0, y0, x1, y1; };
    std::unordered_multimap<std::string, Seen> seen;
    std::vector<std::pair<size_t, size_t>> gone;
    for (size_t p = 0;;) {
        const size_t ws = xml.find("<word ", p), page = xml.find("<page ", p);
        if (ws == std::string::npos) break;
        if (page != std::string::npos && page < ws) { seen.clear(); p = page + 6; continue; }
        const size_t te = xml.find('>', ws), we = te == std::string::npos ? te : xml.find("</word>", te);
        if (we == std::string::npos) break;
        const Seen w{xml_attr(xml, ws, te, "xMin"), xml_attr(xml, ws, te, "yMin"), xml_attr(xml, ws, te, "xMax"), xml_attr(xml, ws, te, "yMax")};
        const std::string text = xml.substr(te + 1, we - te - 1);
        const float h = w.y1 - w.y0, width = w.x1 - w.x0;
        bool twice = false;
        for (auto [a, b] = seen.equal_range(text); a != b && !twice; ++a) {
            const Seen& q = a->second;
            twice = std::abs(q.y0 - w.y0) < 0.25f * h && std::abs(q.y1 - w.y1) < 0.25f * h && std::abs(q.x1 - q.x0 - width) < 0.1f * h && std::min(q.x1, w.x1) - std::max(q.x0, w.x0) > 0.25f * width;  // words of a line never overlap
        }
        if (twice) gone.push_back({ws, we + 7});
        else seen.emplace(text, w);
        p = we + 7;
    }
    for (size_t k = gone.size(); k-- > 0;) xml.erase(gone[k].first, gone[k].second - gone[k].first);
}

// "Vect" with "op" above and "k" below at the same place is written as one formula, so that the text line stays whole.
void set_stacked_scripts(std::string& xml) {
    struct W { size_t at, te, end; float x0, y0, x1, y1; };
    std::vector<W> w;
    std::string out;
    size_t done = 0;
    auto text = [&](const W& q) { return xml.substr(q.te + 1, q.end - q.te - 1); };
    auto plain = [](const std::string& t) { return !t.empty() && t.size() <= 6 && std::all_of(t.begin(), t.end(), [](unsigned char c) { return std::isalnum(c) || c == '*' || c == '+' || c == ','; }); };
    auto settle = [&] {
        std::map<size_t, std::string> put;  // word -> what stands there instead
        for (size_t i = 0; i < w.size(); ++i)
            for (size_t j = i > 6 ? i - 6 : 0; j < w.size() && j <= i + 6; ++j) {
                const W &a = w[i], &b = w[j];  // a above b
                const float ha = a.y1 - a.y0, hb = b.y1 - b.y0;
                if (i == j || std::abs(a.x0 - b.x0) > 0.12f * ha || b.y0 < a.y0 + 0.6f * ha || b.y0 > a.y1 + 0.6f * ha || std::min(ha, hb) < 0.75f * std::max(ha, hb)) continue;
                const std::string ta = text(a), tb = text(b);
                if (!plain(ta) || !plain(tb) || put.count(i) || put.count(j)) continue;
                for (size_t k = i > 6 ? i - 6 : 0; k < std::min(w.size(), i + 6); ++k) {
                    const W& h = w[k];
                    const float hh = h.y1 - h.y0;
                    if (put.count(k) || std::max(ha, hb) >= 0.8f * hh || std::abs(h.x1 - a.x0) >= 0.12f * hh || a.y0 >= h.y0 + 0.1f * hh || a.y1 <= h.y0 + 0.2f * hh || b.y1 <= h.y1 - 0.1f * hh || b.y0 >= h.y1 - 0.15f * hh) continue;
                    const std::string t = text(h);
                    size_t from = t.size();
                    while (from > 0 && std::isalpha(static_cast<unsigned char>(t[from - 1]))) --from;
                    if (t.size() - from < 2 || t.find('$') != std::string::npos) continue;
                    const float x = h.x0 + (h.x1 - h.x0) * static_cast<float>(from) / static_cast<float>(t.size());
                    std::string s;
                    if (from) s = "<word xMin=\"" + std::to_string(h.x0) + "\" yMin=\"" + std::to_string(h.y0) + "\" xMax=\"" + std::to_string(x) + "\" yMax=\"" + std::to_string(h.y1) + "\">" + t.substr(0, from) + "</word>\n";
                    put[k] = s + word_xml(x, h.y0, std::max(a.x1, b.x1), h.y1, "$\\mathrm{" + t.substr(from) + "}^{" + ta + "}_{" + tb + "}$");
                    put[i] = put[j] = "";
                    break;
                }
            }
        for (const auto& [k, s] : put) {
            out.append(xml, done, w[k].at - done);
            out += s;
            done = w[k].end + 7;
            while (done < xml.size() && xml[done] == '\n') ++done;
        }
        w.clear();
    };
    for (size_t p = 0; p < xml.size();) {
        const size_t ws = xml.find("<word ", p), pg = xml.find("<page ", p);
        if (pg < ws) { settle(); p = pg + 6; continue; }
        if (ws == std::string::npos) break;
        const size_t te = xml.find('>', ws), we = xml.find("</word>", te);
        if (we == std::string::npos) break;
        w.push_back({ws, te, we, xml_attr(xml, ws, te, "xMin"), xml_attr(xml, ws, te, "yMin"), xml_attr(xml, ws, te, "xMax"), xml_attr(xml, ws, te, "yMax")});
        p = we + 7;
    }
    settle();
    if (!done) return;
    out.append(xml, done, std::string::npos);
    xml = std::move(out);
}

void join_split_words(std::string& xml, const std::vector<GlyphPage>& pages) {
    std::string out;
    size_t pos = 0;
    for (const auto& pg : pages) {
        const size_t ps = xml.find("<page ", pos);
        if (ps == std::string::npos) break;
        size_t pe = xml.find("</page>", ps);
        if (pe == std::string::npos) pe = xml.size();
        out.append(xml, pos, ps - pos);
        pos = pe;
        // Many files have no typed spaces at all, or only some.
        if (pg.spaces * 12 < pg.seats.size() || pg.seats.size() > 20000) { out.append(xml, ps, pe - ps); continue; }
        // The layer of a scan is trusted only when its typed spaces leave no overlong words.
        bool complete = pg.hidden > 100;
        if (complete) {
            size_t run = 0, in_long = 0;
            for (size_t i = 0; i < pg.seats.size(); ++i) {
                ++run;
                if (pg.seats[i].space || i + 1 == pg.seats.size() || std::abs(pg.seats[i + 1].base - pg.seats[i].base) > 0.5f * pg.seats[i].size) in_long += run > 18 ? run : 0, run = 0;
            }
            complete = in_long * 25 < pg.seats.size();
        }
        std::vector<size_t> order(pg.seats.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return pg.seats[a].base < pg.seats[b].base; });
        size_t singles = 0;  // letters of a spaced-out word joined so far
        size_t cur = ps, last = pg.seats.size(), open = 0;  // last: final letter of the word before; open: where its closing tag begins in `out`
        size_t tag = 0;                                       // where its opening tag begins in `out`
        while (true) {
            const size_t ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pe) break;
            const size_t te = xml.find('>', ws), we = xml.find("</word>", te);
            if (we == std::string::npos) break;
            const float x0 = xml_attr(xml, ws, te, "xMin"), x1 = xml_attr(xml, ws, te, "xMax"), y0 = xml_attr(xml, ws, te, "yMin"), y1 = xml_attr(xml, ws, te, "yMax");
            size_t a = pg.seats.size(), b = 0;
            for (auto it = std::lower_bound(order.begin(), order.end(), y0, [&](size_t k, float y) { return pg.seats[k].base < y; }); it != order.end() && pg.seats[*it].base < y1 + 1.f; ++it) {
                const auto& q = pg.seats[*it];
                const float cx = 0.5f * (q.x0 + q.x1);
                if (cx > x0 - 0.1f && cx < x1 + 0.1f) a = std::min(a, *it), b = std::max(b, *it);
            }
            const bool between = xml.compare(cur, ws - cur, std::string(ws - cur, ' ')) != 0 && xml.substr(cur, ws - cur).find('<') != std::string::npos;
            bool join = last < pg.seats.size() && a < pg.seats.size() && a == last + 1 && !between;
            if (join) {
                const auto &p = pg.seats[last], &q = pg.seats[a];
                const float gap = q.x0 - p.x1;
                const size_t n = b - a + 1;
                const bool spaced = singles >= (n == 1 ? 1u : 3u) && n <= 2;
                join = !p.space && std::min(p.size, q.size) > (complete ? 0.f : n == 1 ? 0.8f : 0.6f) * std::max(p.size, q.size) && std::abs(p.base - q.base) < 0.2f * p.size && gap > -0.8f * p.size && gap < (complete ? 0.9f : spaced ? 0.35f : 0.1f) * p.size;
                singles = join ? singles + n : 0;
            }
            if (join) {
                const std::string text = out.substr(out.find('>', tag) + 1, open - out.find('>', tag) - 1) + xml.substr(te + 1, we - te - 1);
                const float px0 = xml_attr(out, tag, open, "xMin"), py0 = xml_attr(out, tag, open, "yMin"), py1 = xml_attr(out, tag, open, "yMax");
                char buf[160];
                std::snprintf(buf, sizeof buf, "<word xMin=\"%.3f\" yMin=\"%.3f\" xMax=\"%.3f\" yMax=\"%.3f\">", std::min(px0, x0), std::min(py0, y0), x1, std::max(py1, y1));
                out.resize(tag);
                out += buf + text;
            } else {
                out.append(xml, cur, ws - cur);
                tag = out.size();
                out.append(xml, ws, we - ws);
            }
            open = out.size();
            out += "</word>";
            cur = we + 7;
            last = a < pg.seats.size() ? b : pg.seats.size();
            if (!join) singles = a < pg.seats.size() && a == b && std::isalnum(static_cast<unsigned char>(xml[te + 1])) ? 1 : 0;
        }
        out.append(xml, cur, pe - cur);
    }
    out.append(xml, pos, std::string::npos);
    xml = std::move(out);
}

void rotate_sideways_pages(std::string& xml, std::vector<GlyphPage>& pages) {
    size_t pos = 0;
    for (auto& pg : pages) {
        const size_t ps = xml.find("<page ", pos);
        if (ps == std::string::npos) return;
        size_t pe = xml.find("</page>", ps);
        if (pe == std::string::npos) pe = xml.size();
        pos = pe;
        // The upright text of a scan is its hidden OCR layer; a visible sideways line on it is a margin stamp.
        if (pg.rotated.size() < 40 || pg.rotated.size() < 2 * (pg.glyphs.size() + pg.hidden)) continue;
        size_t up = 0, down = 0, over = 0;  // over: the page lies upside down
        for (const auto& g : pg.rotated) { up += g.dir_y < -0.9f; down += g.dir_y > 0.9f; over += g.dir_x < -0.9f; }
        const bool ccw = up > down;  // text runs upwards
        const bool half = over > std::max(up, down);
        if (std::max({up, down, over}) * 10 < pg.rotated.size() * 8) continue;
        const float W = pg.width, HH = pg.height;
        auto map = [&](float x0, float y0, float x1, float y1) { return half ? PdfRule{W - x1, HH - y1, W - x0, HH - y0} : ccw ? PdfRule{HH - y1, x0, HH - y0, x1} : PdfRule{y0, W - x1, y1, W - x0}; };
        std::string body;
        size_t cur = ps;
        while (cur < pe) {
            const size_t a = xml.find('<', cur);
            if (a == std::string::npos || a >= pe) { body.append(xml, cur, pe - cur); break; }
            const size_t b = xml.find('>', a);
            body.append(xml, cur, a - cur);
            const std::string tag = xml.substr(a, b - a + 1);
            const size_t sp = tag.find(' ');
            if (tag.rfind("<page ", 0) == 0) body += "<page width=\"" + std::to_string(half ? W : HH) + "\" height=\"" + std::to_string(half ? HH : W) + "\">";
            else if (sp != std::string::npos && tag.find("xMin=\"") != std::string::npos) {
                const PdfRule r = map(xml_attr(tag, 0, tag.size(), "xMin"), xml_attr(tag, 0, tag.size(), "yMin"), xml_attr(tag, 0, tag.size(), "xMax"), xml_attr(tag, 0, tag.size(), "yMax"));
                char buf[160];
                std::snprintf(buf, sizeof buf, " xMin=\"%.3f\" yMin=\"%.3f\" xMax=\"%.3f\" yMax=\"%.3f\">", r.x0, r.y0, r.x1, r.y1);
                body += tag.substr(0, sp) + buf;
            } else body += tag;
            cur = b + 1;
        }
        xml.replace(ps, pe - ps, body);
        pos = ps + body.size();
        for (auto& r : pg.rules) r = map(r.x0, r.y0, r.x1, r.y1);
        for (auto& r : pg.images) static_cast<PdfRule&>(r) = map(r.x0, r.y0, r.x1, r.y1);
        for (auto* v : {&pg.shapes, &pg.boxes}) for (auto& r : *v) r = map(r.x0, r.y0, r.x1, r.y1);
        for (auto& f : pg.fills) { const PdfRule r = map(f.x0, f.y0, f.x1, f.y1); f.x0 = r.x0, f.y0 = r.y0, f.x1 = r.x1, f.y1 = r.y1; }
        for (auto& l : pg.lines) for (auto& [x, y] : l.p) { const PdfRule r = map(x, y, x, y); x = r.x0, y = r.y0; }
        for (auto& g : pg.rotated) {
            g.dir_x = 1, g.dir_y = 0;
            const float x = g.x, y = g.base;
            g.x = half ? W - x : ccw ? HH - y : y;
            g.base = half ? HH - y : ccw ? x : W - x;
        }
        if (!half) std::swap(pg.width, pg.height);
        pg.glyphs = std::move(pg.rotated);
        pg.rotated.clear();
    }
}

std::vector<SlantedText> slanted_text(const GlyphPage& pg, bool upright, bool sideways) {
    struct Run { std::string text; float x, y, dx, dy, size, px, py; std::vector<std::pair<float, float>> at; bool lost; };  // start; direction; pen
    std::vector<Run> runs;
    auto add = [&](const PdfGlyph& g) {
        if (g.text.empty()) return;
        const bool blank = g.text == " " || g.text == "\xC2\xA0";
        const float mx = g.x + g.dir_x * 0.5f * g.adv + g.dir_y * 0.35f * g.size, my = g.base + g.dir_y * 0.5f * g.adv - g.dir_x * 0.35f * g.size;
        bool on = false;
        for (size_t k = runs.size(); k-- > 0 && runs.size() - k < 4 && !on;) {
            Run& r = runs[k];
            if (std::abs(r.dx - g.dir_x) > 0.02f || std::abs(r.dy - g.dir_y) > 0.02f) continue;
            const float ex = g.x - r.px, ey = g.base - r.py, along = ex * g.dir_x + ey * g.dir_y, off = std::abs(ex * g.dir_y - ey * g.dir_x);
            if (off > 0.45f * g.size || along < -0.6f * g.size || along > 0.9f * g.size) continue;
            if (blank || along > 0.18f * g.size) { if (r.text.back() != ' ') r.text += ' '; }
            if (!blank) r.text += g.text, r.at.push_back({mx, my}), r.lost = r.lost || (g.flags & 4);
            r.px = g.x + g.dir_x * g.adv, r.py = g.base + g.dir_y * g.adv;
            on = true;
        }
        if (!on && !blank) runs.push_back({g.text, g.x, g.base, g.dir_x, g.dir_y, g.size, g.x + g.dir_x * g.adv, g.base + g.dir_y * g.adv, {{mx, my}}, (g.flags & 4) != 0});
    };
    for (const auto& g : pg.rotated) if (g.dir_x > 0.15f || (sideways && g.dir_x > -0.15f)) if (std::abs(g.dir_y) > 0.15f) add(g);
    if (upright) for (const auto& g : pg.glyphs) add(g);
    std::vector<SlantedText> out;
    for (auto& r : runs) {
        while (!r.text.empty() && r.text.back() == ' ') r.text.pop_back();
        const bool up = r.dy < 0;  // rises to the right: its last letter is at the axis
        const float ex = up ? r.px : r.x, ey = up ? r.py : r.y;
        // From the baseline to the middle of the letters.
        out.push_back({ex + 0.35f * r.size * r.dy, ey - 0.35f * r.size * r.dx, std::move(r.text), std::move(r.at), r.dx, r.dy, r.size, r.lost});
    }
    return out;
}

MarginNotice margin_notice(const GlyphPage& pg) {
    MarginNotice n;
    std::map<int, std::vector<const PdfGlyph*>> lines;  // by the position of the baseline across the page, up and down apart
    for (const auto& g : pg.rotated) {
        if (std::abs(g.dir_y) < 0.9f || g.text.empty() || g.text == " ") continue;
        const int k = static_cast<int>(std::lround(g.x / 1.5f));
        lines[g.dir_y < 0 ? k : 100000 - k].push_back(&g);
    }
    size_t all = 0, longest = 0;
    n.x0 = n.y0 = 1e9f, n.x1 = n.y1 = -1e9f;
    for (auto& [k, v] : lines) {
        const float way = v[0]->dir_y;
        std::sort(v.begin(), v.end(), [&](const PdfGlyph* a, const PdfGlyph* b) { return a->base * way < b->base * way; });
        if (!n.text.empty()) n.text += ' ';
        for (size_t i = 0; i < v.size(); ++i) {
            if (i && (v[i]->base - v[i - 1]->base) * way - v[i - 1]->adv > 0.15f * v[i]->size) n.text += ' ';
            n.text += v[i]->text;
            n.x0 = std::min(n.x0, v[i]->x - v[i]->size), n.x1 = std::max(n.x1, v[i]->x + 0.3f * v[i]->size);
            n.y0 = std::min(n.y0, v[i]->base - v[i]->adv), n.y1 = std::max(n.y1, v[i]->base + v[i]->adv);
        }
        all += v.size(), longest = std::max(longest, v.size());
    }
    if (all < 150 || longest < 60 || n.x1 - n.x0 > 0.15f * pg.width) n.text.clear();
    return n;
}

// Footnote marks and exponents: small digits that stand higher than the letter before them.
std::vector<char> raised_digits(const GlyphPage& pg) {
    const auto& v = pg.glyphs;
    std::vector<char> up(v.size(), 0);
    auto digit = [&](size_t k) { return v[k].uni >= '0' && v[k].uni <= '9'; };
    auto small = [&](size_t k, const PdfGlyph& p) { return v[k].size < 0.82f * p.size && p.base - v[k].base > 0.18f * p.size && p.base - v[k].base < 0.75f * p.size; };
    for (size_t k = 1; k < v.size(); ++k) {
        if (up[k] || !digit(k)) continue;
        const auto& p = v[k - 1];
        const float gap = v[k].x - p.x - p.adv;
        if (!small(k, p) || gap < -0.25f * p.size || gap > 0.35f * p.size || p.text.empty()) continue;
        const uint32_t c = p.uni;
        if (!(c >= 0x80 || std::isalnum(static_cast<int>(c)) || c == '.' || c == ',' || c == ')' || c == '"' || c == '\'' || c == '%' || c == ':' || c == ';')) continue;
        size_t e = k;  // the whole mark: "12", "1,2", "1-3"
        while (e < v.size() && small(e, p) && v[e].x - v[e - 1].x - v[e - 1].adv < 0.35f * p.size && v[e].x > v[e - 1].x && (digit(e) || (e + 1 < v.size() && digit(e + 1) && small(e + 1, p) && (v[e].uni == ',' || v[e].uni == '-' || v[e].uni == 0x2013)))) ++e;
        if (e < v.size() && v[e].x > v[e - 1].x && v[e].x - v[e - 1].x - v[e - 1].adv < 0.3f * p.size && std::abs(v[e].base - p.base) < 0.8f * p.size) {
            const uint32_t n = v[e].uni;
            if (n == '/' || n == 0x2044 || n == 0x2215 || (small(e, p) && n < 0x80 && std::isalpha(static_cast<int>(n)))) continue;  // a fraction, or "1st" with a raised tail
        }
        // Prices with raised cents.
        size_t a = k - 1;
        while (a > 0 && std::abs(v[a - 1].base - p.base) < 0.1f * p.size && v[a].x - v[a - 1].x - v[a - 1].adv < 0.15f * p.size && v[a].x > v[a - 1].x && (digit(a) || v[a].uni == '.' || v[a].uni == ',')) --a;
        if (v[a].uni == '$' || v[a].uni == 0x20AC || v[a].uni == 0xA3) continue;
        // Lists of references ("2-4", "11,13") are commonly written out as plain numbers; only a mark after a digit would change it.
        const bool plain = std::isdigit(static_cast<int>(std::min<uint32_t>(c, 127))) == 0;
        if (plain && !std::all_of(v.begin() + static_cast<long>(k), v.begin() + static_cast<long>(e), [](const PdfGlyph& g) { return g.uni >= '0' && g.uni <= '9'; })) { k = e - 1; continue; }
        for (size_t q = k; q < e; ++q) up[q] = 1;
    }
    return up;
}

std::string splice_glyph_math(const std::string& xml, const std::vector<GlyphPage>& pages) {
    std::string out;
    out.reserve(xml.size() + 4096);
    size_t pos = 0;
    for (const auto& pg : pages) {
        const size_t ps = xml.find("<page ", pos);
        if (ps == std::string::npos) break;
        size_t pe = xml.find("</page>", ps);
        if (pe == std::string::npos) pe = xml.size();
        const auto spans = extract_glyph_math(pg);
        // A few sideways words on an upright page are margin stamps ("arXiv:...", "Downloaded from ...").
        const bool drop_rotated = !pg.rotated.empty() && pg.rotated.size() * (margin_notice(pg).text.empty() ? 5 : 3) < pg.glyphs.size() + pg.hidden;
        const auto up = raised_digits(pg);
        const bool fixed = std::any_of(pg.glyphs.begin(), pg.glyphs.end(), [](const PdfGlyph& q) { return q.flags & 2; }) || std::any_of(up.begin(), up.end(), [](char q) { return q != 0; });
        if (spans.empty() && !drop_rotated && !fixed) { out.append(xml, pos, pe - pos); pos = pe; continue; }
        std::vector<int> owner(pg.glyphs.size(), -1);
        for (size_t s = 0; s < spans.size(); ++s) for (int g : spans[s].glyphs) owner[static_cast<size_t>(g)] = static_cast<int>(s);
        // Letters by baseline, so that a word only looks at its own line.
        std::vector<std::pair<float, int>> by_base;
        by_base.reserve(pg.glyphs.size());
        float tallest = 0.f;
        for (size_t g = 0; g < pg.glyphs.size(); ++g) by_base.emplace_back(pg.glyphs[g].base, static_cast<int>(g)), tallest = std::max(tallest, pg.glyphs[g].size);
        std::sort(by_base.begin(), by_base.end());
        std::vector<bool> emitted(spans.size(), false);
        auto emit_span = [&](size_t s) {
            if (emitted[s]) return;
            emitted[s] = true;
            const auto& m = spans[s];
            const std::string d = m.display ? "$$" : "$";
            out += word_xml(m.x0, m.line_y0, m.x1, m.line_y1, d + m.latex + d);
        };
        size_t cur = pos;
        while (true) {
            const size_t ws = xml.find("<word ", cur);
            if (ws == std::string::npos || ws >= pe) break;
            const size_t te = xml.find('>', ws);
            size_t we = xml.find("</word>", te);
            if (we == std::string::npos) break;
            we += 7;
            const float x0 = xml_attr(xml, ws, te, "xMin"), x1 = xml_attr(xml, ws, te, "xMax");
            const float y0 = xml_attr(xml, ws, te, "yMin"), y1 = xml_attr(xml, ws, te, "yMax");
            std::vector<int> in;
            bool hit = false;
            for (auto it = std::lower_bound(by_base.begin(), by_base.end(), std::pair<float, int>(y0, -1)); it != by_base.end() && it->first <= y1 + 0.3f * tallest + 0.01f; ++it) {
                const auto g = static_cast<size_t>(it->second);
                const auto& q = pg.glyphs[g];
                const float cx = q.x + 0.5f * q.adv;
                if (cx < x0 - 0.1f || cx > x1 + 0.1f || q.base < y0 || q.base - 0.3f * q.size > y1) continue;
                in.push_back(it->second);
                hit = hit || owner[g] >= 0 || (q.flags & 2) || up[g];
            }
            std::sort(in.begin(), in.end());
            // Large signs hang from a point high above them, which may lie in a word of the line before. A word that its other letters spell in full is left whole.
            if (hit) {
                std::vector<int> own;
                for (int g : in) if (owner[static_cast<size_t>(g)] < 0) own.push_back(g);
                if (!own.empty() && own.size() < in.size()) {
                    std::sort(own.begin(), own.end(), [&](int l, int r) { return pg.glyphs[static_cast<size_t>(l)].x < pg.glyphs[static_cast<size_t>(r)].x; });
                    std::string t;
                    for (int g : own) t += pg.glyphs[static_cast<size_t>(g)].text;
                    if (xml_escape(t) == xml.substr(te + 1, we - 7 - te - 1)) {
                        in = own;
                        hit = std::any_of(in.begin(), in.end(), [&](int g) { return (pg.glyphs[static_cast<size_t>(g)].flags & 2) || up[static_cast<size_t>(g)]; });
                    }
                }
            }
            out.append(xml, cur, ws - cur);
            bool sideways = false;
            if (drop_rotated && in.empty())
                for (const auto& q : pg.rotated) sideways = sideways || (q.x > x0 - 1 && q.x < x1 + 1 && q.base > y0 - 1 && q.base < y1 + 1);
            if (sideways) { /* dropped */ }
            else if (!hit) out.append(xml, ws, we - ws);
            else {
                std::sort(in.begin(), in.end(), [&](int a, int b) { return pg.glyphs[a].x < pg.glyphs[b].x; });
                std::string t;
                float tx0 = 0, tx1 = 0;
                auto flush = [&]() { if (!t.empty()) out += word_xml(tx0, y0, tx1, y1, t); t.clear(); };
                for (int g : in) {
                    if (owner[static_cast<size_t>(g)] >= 0) { flush(); emit_span(static_cast<size_t>(owner[static_cast<size_t>(g)])); continue; }
                    const auto& q = pg.glyphs[static_cast<size_t>(g)];
                    if (t.empty()) tx0 = q.x;
                    if (up[static_cast<size_t>(g)]) {
                        static const char* const kUp[] = {"\xE2\x81\xB0", "\xC2\xB9", "\xC2\xB2", "\xC2\xB3", "\xE2\x81\xB4", "\xE2\x81\xB5", "\xE2\x81\xB6", "\xE2\x81\xB7", "\xE2\x81\xB8", "\xE2\x81\xB9"};
                        t += q.uni >= '0' && q.uni <= '9' ? kUp[q.uni - '0'] : q.uni == '-' || q.uni == 0x2013 ? "\xE2\x81\xBB" : q.text;
                    } else t += q.text;
                    tx1 = q.x + q.adv;
                }
                flush();
            }
            cur = we;
            while (cur < xml.size() && xml[cur] == '\n') ++cur;
        }
        for (size_t s = 0; s < spans.size(); ++s) emit_span(s);
        out.append(xml, cur, pe - cur);
        pos = pe;
    }
    out.append(xml, pos, std::string::npos);
    return out;
}

// Bars: filled boxes of one thickness that start on a common line and differ in length. Shaded table cells do not differ.
std::vector<PdfRule> find_bar_charts(const std::vector<PdfRule>& boxes, const std::vector<PdfRule>& words, float W, float H, bool both_sides) {
    std::vector<PdfRule> out;
    if (boxes.size() < 4 || boxes.size() > 4000) return out;
    for (int way = 0; way < (both_sides ? 4 : 2); ++way) {
        const bool upright = way & 1, far = way & 2;  // far: the bars hang from the top or end at the right
        // thickness, length, common edge, position across
        struct Bar { float t, len, edge, at; const PdfRule* r; };
        std::vector<Bar> b;
        for (const auto& r : boxes) {
            const float w = r.x1 - r.x0, h = r.y1 - r.y0, t = upright ? w : h, len = upright ? h : w;
            if (t < 2.f || t > 60.f || len < 1.f || len > 0.8f * (upright ? H : W)) continue;
            b.push_back({t, len, upright != far ? (upright ? r.y1 : r.x1) : (upright ? r.y0 : r.x0), upright ? r.x0 : r.y0, &r});
        }
        std::sort(b.begin(), b.end(), [](const Bar& p, const Bar& q) { return p.edge != q.edge ? p.edge < q.edge : p.at < q.at; });
        for (size_t i = 0; i < b.size();) {
            size_t j = i + 1;
            while (j < b.size() && b[j].edge - b[j - 1].edge < 0.4f) ++j;
            std::vector<char> done(j - i, 0);
            for (size_t k = i; k < j; ++k) {
                if (done[k - i]) continue;
                std::vector<const Bar*> g;
                for (size_t m = k; m < j; ++m) if (!done[m - i] && std::abs(b[m].t - b[k].t) < 0.06f * b[k].t + 0.1f) g.push_back(&b[m]), done[m - i] = 1;
                if (g.size() < 4) continue;
                std::sort(g.begin(), g.end(), [](const Bar* p, const Bar* q) { return p->at < q->at; });
                // Several charts can share a common edge: they are cut where the bars stand much farther apart than usual.
                std::vector<float> gap;
                for (size_t m = 1; m < g.size(); ++m) gap.push_back(g[m]->at - g[m - 1]->at);
                std::nth_element(gap.begin(), gap.begin() + static_cast<long>(gap.size() / 2), gap.end());
                const float usual = gap[gap.size() / 2];
                for (size_t from = 0, to = 0; from < g.size(); from = to) {
                    for (to = from + 1; to < g.size(); ++to) {
                        const float d = g[to]->at - g[to - 1]->at;
                        if (d > 12.f * g[to]->t || (d > 2.2f * usual && to - from >= 4 && g.size() - to >= 4)) break;
                    }
                    if (to - from < 4) continue;
                    std::vector<float> len;
                    bool apart = true;
                    for (size_t m = from; m < to; ++m) {
                        len.push_back(g[m]->len);
                        apart = apart && (m == from || g[m]->at - g[m - 1]->at > 0.98f * g[m]->t);
                    }
                    std::sort(len.begin(), len.end());
                    size_t kinds = 1;
                    for (size_t m = 1; m < len.size(); ++m) kinds += len[m] - len[m - 1] > 0.8f;
                    if (!apart || kinds < 3 || len.back() < 1.5f * b[k].t || len.back() < 20.f) continue;
                    PdfRule r = *g[from]->r;
                    for (size_t m = from; m < to; ++m) { const PdfRule* q = g[m]->r; r = {std::min(r.x0, q->x0), std::min(r.y0, q->y0), std::max(r.x1, q->x1), std::max(r.y1, q->y1)}; }
                    out.push_back(r);
                }
            }
            i = j;
        }
    }
    for (bool again = true; again;) {  // several series of one chart
        again = false;
        for (size_t i = 0; i < out.size(); ++i)
            for (size_t j = i + 1; j < out.size();) {
                PdfRule &a = out[i], &c = out[j];
                if (c.x0 > a.x1 + 3 || a.x0 > c.x1 + 3 || c.y0 > a.y1 + 3 || a.y0 > c.y1 + 3) { ++j; continue; }
                a = {std::min(a.x0, c.x0), std::min(a.y0, c.y0), std::max(a.x1, c.x1), std::max(a.y1, c.y1)};
                c = out.back(), out.pop_back();
                again = true;
            }
    }
    // Axis labels and values stand right next to the bars.
    for (auto& r : out) {
        PdfRule g = r;
        for (const auto& w : words) {
            const float dx = std::max({0.f, r.x0 - w.x1, w.x0 - r.x1}), dy = std::max({0.f, r.y0 - w.y1, w.y0 - r.y1});
            if (dx < 14.f && dy < 14.f && w.x1 - w.x0 < 70.f) g = {std::min(g.x0, w.x0), std::min(g.y0, w.y0), std::max(g.x1, w.x1), std::max(g.y1, w.y1)};
        }
        r = g;
    }
    return out;
}

std::vector<PdfRule> find_figures(const GlyphPage& pg, const std::vector<PdfRule>& words) {
    const float W = pg.width, H = pg.height;
    struct Part { PdfRule r; bool image; int n; };
    std::vector<Part> p;
    auto words_on = [&](const PdfRule& r) {
        int n = 0;
        for (const auto& w : words) {
            const float cx = 0.5f * (w.x0 + w.x1), cy = 0.5f * (w.y0 + w.y1);
            n += cx > r.x0 && cx < r.x1 && cy > r.y0 && cy < r.y1;
        }
        return n;
    };
    // A coloured or textured background of text. It must not tie the pictures that lie on it together.
    auto background = [&](const PdfRule& r) { return static_cast<float>(words_on(r)) > 12.f + (r.x1 - r.x0) * (r.y1 - r.y0) / 1200.f; };
    std::vector<PdfRule> photos;
    for (const auto& im : pg.images) {
        PdfRule r = im;
        r = {std::max(r.x0, 0.f), std::max(r.y0, 0.f), std::min(r.x1, W), std::min(r.y1, H)};
        const float w = r.x1 - r.x0, h = r.y1 - r.y0;
        if (w < 4 || h < 4 || w * h > 0.85f * W * H) continue;
        if (w * h > 0.03f * W * H && background(r)) continue;
        p.push_back({r, true, 1});
        if (std::min(w, h) >= 24.f) photos.push_back(r);
    }
    if (pg.shapes.size() < 60000)
        for (auto r : pg.shapes) {
            r = {std::max(r.x0, 0.f), std::max(r.y0, 0.f), std::min(r.x1, W), std::min(r.y1, H)};
            const float w = r.x1 - r.x0, h = r.y1 - r.y0;
            if (w <= 0 || h <= 0 || w * h > 0.5f * W * H || (w * h > 0.03f * W * H && background(r))) continue;
            p.push_back({r, false, 1});
        }
    // A long bent line is a curve of a chart, however few strokes the drawing has.
    std::vector<PdfRule> curves;
    for (const auto& l : pg.lines) {
        if (l.p.size() < 12) continue;
        PdfRule r{1e9f, 1e9f, -1e9f, -1e9f};
        int turns = 0;
        for (size_t k = 0; k < l.p.size(); ++k) {
            const auto [x, y] = l.p[k];
            r = {std::min(r.x0, x), std::min(r.y0, y), std::max(r.x1, x), std::max(r.y1, y)};
            turns += k > 1 && (l.p[k].second - l.p[k - 1].second) * (l.p[k - 1].second - l.p[k - 2].second) < 0;
        }
        r = {std::max(r.x0, 0.f), std::max(r.y0, 0.f), std::min(r.x1, W), std::min(r.y1, H)};
        if (r.x1 - r.x0 < 50.f || r.y1 - r.y0 < 8.f || turns < 3 || (r.x1 - r.x0) * (r.y1 - r.y0) > 0.5f * W * H) continue;
        curves.push_back(r);
        p.push_back({r, false, 3});
    }
    // Merge what touches: image tiles, and the strokes of one drawing. Strokes are first joined on a grid of 6 points,
    // so that the exact pass below only sees a few regions.
    {
        const int gw = static_cast<int>(W / 6.f) + 2, gh = static_cast<int>(H / 6.f) + 2;
        std::vector<int> owner(static_cast<size_t>(gw) * static_cast<size_t>(gh), -1), par(p.size());
        std::iota(par.begin(), par.end(), 0);
        auto root = [&](int v) { while (par[static_cast<size_t>(v)] != v) v = par[static_cast<size_t>(v)] = par[static_cast<size_t>(par[static_cast<size_t>(v)])]; return v; };
        for (size_t i = 0; i < p.size(); ++i) {
            if (p[i].image) continue;
            const auto& r = p[i].r;
            const int x0 = static_cast<int>(r.x0 / 6), x1 = static_cast<int>(r.x1 / 6), y0 = static_cast<int>(r.y0 / 6), y1 = static_cast<int>(r.y1 / 6);
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    int& o = owner[static_cast<size_t>(y) * static_cast<size_t>(gw) + static_cast<size_t>(x)];
                    if (o < 0) o = static_cast<int>(i);
                    else par[static_cast<size_t>(root(static_cast<int>(i)))] = root(o);
                }
        }
        std::vector<int> slot(p.size(), -1);
        std::vector<Part> q;
        for (size_t i = 0; i < p.size(); ++i) {
            const auto k = static_cast<size_t>(root(static_cast<int>(i)));
            if (slot[k] < 0) { slot[k] = static_cast<int>(q.size()); q.push_back(p[i]); continue; }
            Part& a = q[static_cast<size_t>(slot[k])];
            a.r = {std::min(a.r.x0, p[i].r.x0), std::min(a.r.y0, p[i].r.y0), std::max(a.r.x1, p[i].r.x1), std::max(a.r.y1, p[i].r.y1)};
            a.n += p[i].n;
        }
        p = std::move(q);
    }
    if (p.size() > 1500) return {};
    for (bool again = true; again;) {
        again = false;
        for (size_t i = 0; i < p.size(); ++i)
            for (size_t j = i + 1; j < p.size();) {
                Part &a = p[i], &b = p[j];
                const float g = a.image && b.image ? 1.f : 3.f;
                if (b.r.x0 > a.r.x1 + g || a.r.x0 > b.r.x1 + g || b.r.y0 > a.r.y1 + g || a.r.y0 > b.r.y1 + g) { ++j; continue; }
                a.r = {std::min(a.r.x0, b.r.x0), std::min(a.r.y0, b.r.y0), std::max(a.r.x1, b.r.x1), std::max(a.r.y1, b.r.y1)};
                a.image = a.image || b.image;
                a.n += b.n;
                b = p.back();
                p.pop_back();
                again = true;
            }
    }
    std::vector<PdfRule> out;
    for (const auto& q : p) {
        const float w = q.r.x1 - q.r.x0, h = q.r.y1 - q.r.y0;
        if (std::min(w, h) < 12.f || std::max(w, h) < 18.f || w * h > 0.85f * W * H) continue;
        if (!q.image && (q.n < 3 || std::min(w, h) < 16.f)) continue;
        if (background(q.r)) continue;
        out.push_back(q.r);
    }
    // Photos that were lost with a rejected group stand for themselves.
    {
        auto inside = [](const PdfRule& a, const PdfRule& b) { return std::max(0.f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0)) * std::max(0.f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0)) / ((a.x1 - a.x0) * (a.y1 - a.y0)); };
        std::sort(photos.begin(), photos.end(), [](const PdfRule& a, const PdfRule& b) { return (a.x1 - a.x0) * (a.y1 - a.y0) > (b.x1 - b.x0) * (b.y1 - b.y0); });
        for (const auto& r : photos)
            if (std::none_of(out.begin(), out.end(), [&](const PdfRule& o) { return inside(r, o) > 0.5f; })) out.push_back(r);
    }
    // The axis labels belong to a chart of curves.
    for (auto& o : out) {
        if (std::none_of(curves.begin(), curves.end(), [&](const PdfRule& c) { return c.x0 > o.x0 - 1 && c.x1 < o.x1 + 1 && c.y0 > o.y0 - 1 && c.y1 < o.y1 + 1; })) continue;
        PdfRule g = o;
        for (const auto& w : words) {
            const float dx = std::max({0.f, o.x0 - w.x1, w.x0 - o.x1}), dy = std::max({0.f, o.y0 - w.y1, w.y0 - o.y1});
            if (dx < 14.f && dy < 14.f && w.x1 - w.x0 < 40.f) g = {std::min(g.x0, w.x0), std::min(g.y0, w.y0), std::max(g.x1, w.x1), std::max(g.y1, w.y1)};
        }
        o = g;
    }
    std::vector<PdfRule> bars;  // thin ones too, which the drawn shapes leave out
    for (const auto& f : pg.fills) if (f.box && f.rgb != 0xFFFFFF && f.x1 - f.x0 > 1.f && f.y1 - f.y0 > 0.5f) bars.push_back({f.x0, f.y0, f.x1, f.y1});
    for (const auto& r : find_bar_charts(bars.size() > pg.boxes.size() ? bars : pg.boxes, words, W, H, true)) {
        const bool known = std::any_of(out.begin(), out.end(), [&](const PdfRule& o) { return std::min(o.x1, r.x1) - std::max(o.x0, r.x0) > 0.5f * (r.x1 - r.x0) && std::min(o.y1, r.y1) - std::max(o.y0, r.y0) > 0.5f * (r.y1 - r.y0); });
        if (!known) out.push_back(r);
    }
    return out;
}

}  // namespace binnocr
