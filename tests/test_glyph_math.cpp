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
    // Tables of numbers with one or the other fault of their region.
    auto table = [](const std::vector<TWord>& w, float x0, float y0, float x1, float y1) { BuiltTable t; build_table_region(w, {}, x0, y0, x1, y1, t); return t; };
    auto row = [](const BuiltTable& t, size_t r) { std::string o; for (const auto& c : t.block.table_rows.at(r)) o += (o.empty() ? "" : "|") + (c.empty() ? "." : c); return o; };
    {   // headings in two lines above the table belong to it, the title above them does not
        std::vector<TWord> w = {{150, 60, 190, 70, "Results"}, {195, 60, 205, 70, "of"}, {210, 60, 260, 70, "2024"},
                                {130, 88, 160, 98, "Written"}, {210, 88, 240, 98, "Earned"}, {290, 88, 320, 98, "Paid"},
                                {130, 100, 165, 110, "Premium"}, {210, 100, 245, 110, "Premium"}, {290, 100, 320, 110, "Losses"}};
        const char* n[4] = {"alpha", "beta", "gamma", "delta"};
        for (int r = 0; r < 4; ++r) {
            const float y = 114.f + 14 * r;
            w.push_back({60, y, 90, y + 10, n[r]});
            for (int c = 0; c < 3; ++c) w.push_back({130.f + 80 * c, y, 160.f + 80 * c, y + 10, std::to_string(100 * (r + 1) + c) + ".5"});
        }
        std::vector<BuiltTable> t = {table(w, 58, 113, 322, 168)};
        expect(row(t[0], 0), "alpha|100.5|101.5|102.5", "table without headings");
        add_headings(t, w, {});
        expect(row(t[0], 0), ".|Written Premium|Earned Premium|Paid Losses", "headings taken in");
        expect(row(t[0], 1), "alpha|100.5|101.5|102.5", "first row stays");
        expect(std::string(t[0].block.table_cells[0][0].header ? "head" : "body") + (t[0].block.table_cells[1][0].header ? " head" : " body"), "head body", "header rows");
    }
    {   // two halves whose rows line up are one table; row names beside a table of numbers belong to it
        std::vector<TWord> w;
        const char* n[6] = {"alpha", "beta", "gamma", "delta", "kappa", "omega"};
        for (int r = 0; r < 6; ++r) {
            const float y = 114.f + 14 * r;
            w.push_back({60, y, 90, y + 10, n[r]});
            for (int c = 0; c < 4; ++c) w.push_back({130.f + 60 * c, y, 160.f + 60 * c, y + 10, std::to_string(100 * (r + 1) + c) + ".5"});
        }
        std::vector<BuiltTable> t = {table(w, 58, 113, 222, 196), table(w, 248, 113, 342, 196)};
        join_beside(t, w, {});
        expect(std::to_string(t.size()) + " " + row(t[0], 5), "1 omega|600.5|601.5|602.5|603.5", "halves joined");
        t = {table(w, 128, 113, 342, 196)};
        join_beside(t, w, {});
        expect(row(t[0], 0), "alpha|100.5|101.5|102.5|103.5", "row names taken in");
    }
    {   // pieces below each other with the name of a section between them are one table, a piece with its own heading is not
        auto piece = [&](float y0, int rows, bool head) {
            std::vector<TWord> w;
            const char* names[4] = {"Item", "First", "Second", "Third"};
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < 4; ++c)
                    w.push_back({60.f + 70 * c, y0 + 14 * r, 90.f + 70 * c, y0 + 14 * r + 10, head && r == 0 ? names[c] : c == 0 ? std::string(1, static_cast<char>('a' + r)) + "name" : std::to_string(100 * r + c) + ".5"});
            return w;
        };
        std::vector<TWord> w = piece(100, 5, true), low = piece(188, 4, false);
        w.push_back({60, 172, 100, 182, "Section"});
        w.insert(w.end(), low.begin(), low.end());
        std::vector<BuiltTable> t = {table(w, 58, 99, 302, 168), table(w, 58, 187, 302, 242)};
        join_below(t, w);
        expect(std::to_string(t.size()) + " " + std::to_string(t[0].block.table_rows.size()) + " " + row(t[0], 5), "1 10 Section|.|.|.", "stacked pieces joined");
        w = piece(100, 5, true), low = piece(178, 5, true);
        w.insert(w.end(), low.begin(), low.end());
        t = {table(w, 58, 99, 302, 168), table(w, 58, 177, 302, 246)};
        join_below(t, w);
        expect(std::to_string(t.size()), "2", "a piece with a heading stays apart");
    }
    {   // rows of values that begin with the same names are no heading that comes again
        std::vector<TWord> w;
        for (int r = 0; r < 12; ++r) {
            const float y = 100.f + 14 * r;
            const std::string c[5] = {r ? "Car" : "Group", r ? "Fire" : "Cover", r ? std::to_string(r) + "1.5" : "Rate", r ? std::to_string(r) + "2.5" : "Loss", r ? std::to_string(r) + "3.5" : "Sum"};
            for (int k = 0; k < 5; ++k) w.push_back({60.f + 70 * k, y, 90.f + 70 * k, y + 10, c[k]});
        }
        std::vector<BuiltTable> t = {table(w, 58, 99, 372, 266)};
        part_tables(t, w, {});
        expect(std::to_string(t.size()), "1", "values cut no table");
    }
    {   // an arrow between two terms is a drawn line with a head
        Dump d;
        d.g(100, 100, 9.7f, 10, 0, "M", 'M'); d.g(143, 100, 8, 10, 0, "N", 'N'); d.g(153, 100, 7.8f, 10, 2, "circleplus", 0x2295); d.g(163, 100, 6.4f, 10, 0, "P", 'P');
        d.r(114.7f, 97.3f, 138, 97.7f);
        d.s += "L\t000000\t0.40\t136.10,95.10;136.90,96.70;138.20,97.50;136.90,98.30;136.10,99.90\n";
        expect(d.tex(), "M\\to N\\oplus P", "drawn arrow");
    }
    {   // a sum of the next line hangs from a point inside this word
        Dump d;
        const char* w = "words";
        for (int i = 0; i < 5; ++i) d.g(100 + 5.f * i, 100, 5, 10, 1, std::string(1, w[i]).c_str(), static_cast<unsigned>(w[i]));
        d.g(107, 101, 10.5f, 10, 3, "summationtext", 0x2211); d.g(119, 109, 5.7f, 10, 0, "x", 'x'); d.g(127, 109, 7.8f, 10, 2, "circleplus", 0x2295); d.g(137, 109, 5, 10, 0, "y", 'y');
        const std::string x = splice_glyph_math("<page width=\"600\" height=\"800\">\n<word xMin=\"100\" yMin=\"92\" xMax=\"125\" yMax=\"102\">words</word>\n</page>", parse_glyph_dump(d.s));
        expect(x.find(">words<") != std::string::npos && x.find("\\sum") != std::string::npos ? "yes" : x, "yes", "word above a sum");
    }
    {   // "op" above "k" behind a word
        std::string x = "<page width=\"600\" height=\"800\">\n<word xMin=\"60\" yMin=\"100\" xMax=\"100\" yMax=\"110\">(Vect</word>\n<word xMin=\"100.1\" yMin=\"97.4\" xMax=\"108.4\" yMax=\"104.4\">op</word>\n"
                        "<word xMin=\"100.1\" yMin=\"105.5\" xMax=\"104.3\" yMax=\"112\">k</word>\n</page>";
        set_stacked_scripts(x);
        expect(x.find("$\\mathrm{Vect}^{op}_{k}$") != std::string::npos && x.find(">k<") == std::string::npos ? "yes" : x, "yes", "stacked scripts");
    }
    {
        auto j = [](std::string a, const std::string& b) { join_hyphen(a, b); return a + b; };
        expect(j("1726-", "1728"), "1726-1728", "number range");
    }
    std::printf(fails ? "%d failures\n" : "glyph math and table checks passed\n", fails);
    return fails ? 1 : 0;
}
