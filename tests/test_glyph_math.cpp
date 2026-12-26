// Glyph-geometry math and rule-based tables on small hand-made layouts.
#include <cstdio>
#include <cstdlib>
#include <string>

#include "input/glyph_math.h"
#include "structure/rule_table.h"
#include "emit/ir.h"

using namespace binnocr;

static int fails = 0;
static void expect(const std::string& got, const std::string& want, const char* what) {
    if (got == want) return;
    std::printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
    ++fails;
}

struct Dump {
    std::string s = "P\t0\t600\t800\nF\t0\tCMMI10\nF\t1\tCMR10\nF\t2\tCMSY10\nF\t3\tCMEX10\nF\t4\tMSBM10\n";
    void g(float x, float y, float adv, float size, int font, const char* name, unsigned uni) {
        char b[200];
        std::snprintf(b, sizeof b, "C\t%.2f\t%.2f\t%.2f\t%.2f\t%d\t1.00\t0.00\t0\t%s\t%x\n", x, y, adv, size, font, name, uni);
        s += b;
    }
    void r(float x0, float y0, float x1, float y1) {
        char b[120];
        std::snprintf(b, sizeof b, "R\t%.2f\t%.2f\t%.2f\t%.2f\n", x0, y0, x1, y1);
        s += b;
    }
    std::string tex() const {
        std::string o;
        for (const auto& p : parse_glyph_dump(s)) for (const auto& m : extract_glyph_math(p)) o += (o.empty() ? "" : " ; ") + m.latex;
        return o;
    }
};

int main() {
    {   // x_i^2 = y
        Dump d;
        d.g(100, 100, 5.7f, 10, 0, "x", 'x'); d.g(105.7f, 95.9f, 4, 7, 1, "two", '2'); d.g(105.7f, 102.5f, 3, 7, 0, "i", 'i');
        d.g(113, 100, 7.8f, 10, 1, "equal", '='); d.g(123.6f, 100, 5, 10, 0, "y", 'y');
        expect(d.tex(), "x_{i}^{2}=y", "scripts");
    }
    {   // display fraction a/b with a vector rule
        Dump d;
        d.g(100, 100, 5.7f, 10, 0, "x", 'x'); d.g(108.5f, 100, 7.8f, 10, 1, "equal", '=');
        d.g(121, 93.2f, 5.3f, 10, 0, "a", 'a'); d.g(121.3f, 106.9f, 4.3f, 10, 0, "b", 'b'); d.r(120.3f, 97.3f, 127, 97.7f);
        expect(d.tex(), "x=\\frac{a}{b}", "fraction");
    }
    {   // \not and \in are separate glyphs at the same origin
        Dump d;
        d.g(100, 100, 5.7f, 10, 0, "x", 'x'); d.g(108.5f, 100, 0, 10, 2, "negationslash", 0x338); d.g(108.5f, 100, 6.6f, 10, 2, "element", 0x2208);
        d.g(118, 100, 7.2f, 10, 4, "R", 'R');
        expect(d.tex(), "x\\not\\in\\mathbb{R}", "negation and blackboard bold");
    }
    {   // two tightly set text lines must not merge through a superscript
        Dump d;
        const char* w = "words";
        for (int l = 0; l < 2; ++l) for (int i = 0; i < 5; ++i) d.g(60 + 5.f * i, 100 + 11.f * l, 5, 10, 1, std::string(1, w[i]).c_str(), static_cast<unsigned>(w[i]));
        d.g(90, 111, 5.7f, 10, 0, "x", 'x'); d.g(95.7f, 106.9f, 4, 7, 0, "n", 'n'); d.g(90, 100, 5.7f, 10, 0, "y", 'y');
        expect(d.tex(), "y ; x^{n}", "line separation");
    }
    {   // booktabs table with a spanning head
        std::vector<TWord> w = {{160, 102, 200, 112, "Group"}, {60, 118, 90, 128, "Item"}, {130, 118, 150, 128, "Min"}, {210, 118, 232, 128, "Max"},
                                {60, 134, 90, 144, "alpha"}, {130, 134, 150, 144, "1.5"}, {210, 134, 232, 144, "2.5"},
                                {60, 148, 90, 158, "beta"}, {130, 148, 150, 158, "3.5"}, {210, 148, 232, 158, "4.5"},
                                {60, 162, 90, 172, "gamma"}, {130, 162, 150, 172, "5.5"}, {210, 162, 232, 172, "6.5"}};
        std::vector<TRule> r = {{55, 100, 240, 100.5f}, {125, 114.5f, 240, 115}, {55, 130.5f, 240, 131}, {55, 175, 240, 175.5f}};
        auto t = build_ruled_tables(w, r, 600, 800);
        expect(std::to_string(t.size()), "1", "one table");
        if (t.size() == 1) {
            const auto& c = t[0].block.table_cells;
            expect(std::to_string(c.size()), "5", "rows");
            expect(t[0].block.table_rows[2][1] + "|" + t[0].block.table_rows[4][2], "1.5|6.5", "cells");
            expect(std::to_string(c[0].back().colspan), "2", "header span");
        }
    }
    {   // running text in two columns is not a table
        std::vector<TWord> w;
        for (int l = 0; l < 12; ++l) for (int c = 0; c < 2; ++c) for (int i = 0; i < 8; ++i)
            w.push_back({50.f + 270 * c + 30 * i, 100.f + 12 * l, 77.f + 270 * c + 30 * i, 110.f + 12 * l, "words"});
        expect(std::to_string(build_aligned_tables(w, {}, 600, {}).size()), "0", "prose columns");
    }
    {
        auto j = [](std::string a, const std::string& b) { join_hyphen(a, b); return a + b; };
        expect(j("1726-", "1728"), "1726-1728", "number range");
    }
    std::printf(fails ? "%d failures\n" : "glyph math and table checks passed\n", fails);
    return fails ? 1 : 0;
}
