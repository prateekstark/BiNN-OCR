// Unit tests for reading order, Document IR assembly, and strict LaTeX/MD/JSON emitters.
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

#include "emit/emitters.h"
#include "emit/ir.h"
#include "structure/reading_order.h"
#include "structure/table_detect.h"
#include "structure/table_net.h"

using namespace binnocr;

int main() {
    // 1. Strict LaTeX escaping security test: untrusted OCR text can never inject a LaTeX command
    {
        const std::string attack = "\\input{/etc/passwd} $x^2$ 100% & #_~";
        const std::string esc = escape_latex(attack);
        assert(esc.find("\\input") == std::string::npos);
        assert(esc.find("\\textbackslash{}") != std::string::npos);
        assert(esc.find("\\{") != std::string::npos);
        assert(esc.find("\\$") != std::string::npos);
        assert(esc.find("\\%") != std::string::npos);
        assert(esc.find("\\&") != std::string::npos);
        assert(esc.find("\\#") != std::string::npos);
        assert(esc.find("\\_") != std::string::npos);
    }

    // 2. Two-column reading order + paragraph assembly + LaTeX/MD/JSON emission
    {
        std::vector<LineBox> boxes = {
            {"l0", "p0", 0, "heading", 100, 100, 900, 140, 0.f},  // spanning title
            {"l1", "p0", 0, "text",    100, 200, 450, 224, 0.f},  // col 1 line 1
            {"l2", "p0", 0, "text",    100, 232, 445, 256, 0.f},  // col 1 line 2 (same para)
            {"l3", "p0", 0, "text",    550, 200, 900, 224, 0.f},  // col 2 line 1 (continues col 1!)
            {"l4", "p0", 0, "text",    575, 250, 880, 274, 0.f},  // col 2 line 2 (new indented para)
        };
        auto links = flow_link_order(boxes);
        assert(links.size() == 4);
        assert(links[0].from_id == "l0" && links[0].to_id == "l1" && links[0].relation == "next");
        assert(links[1].from_id == "l1" && links[1].to_id == "l2" && links[1].relation == "same");
        assert(links[2].from_id == "l2" && links[2].to_id == "l3" && links[2].relation == "same");
        assert(links[3].from_id == "l3" && links[3].to_id == "l4" && links[3].relation == "next");

        std::vector<DocLine> dlines;
        const char* texts[5] = {"Title", "Hello", "world", "across columns.", "Second paragraph."};
        for (int i = 0; i < 5; ++i) {
            DocLine dl;
            dl.id = boxes[i].id; dl.page_idx = 0; dl.role = boxes[i].role;
            dl.x0 = boxes[i].x0; dl.y0 = boxes[i].y0; dl.x1 = boxes[i].x1; dl.y1 = boxes[i].y1;
            dl.text = texts[i]; dl.lang = "en"; dl.confidence = 0.99f;
            dlines.push_back(std::move(dl));
        }
        Document doc = assemble_document(dlines, links, 1);
        assert(doc.blocks.size() == 3);
        assert(doc.blocks[0].role == "heading");
        assert(doc.blocks[1].joined_text() == "Hello world across columns.");
        assert(doc.blocks[2].joined_text() == "Second paragraph.");

        const std::string tex = emit_latex(doc);
        assert(tex.find("\\section*{Title}") != std::string::npos);
        assert(tex.find("Hello world across columns.") != std::string::npos);
        const std::string md = emit_markdown(doc);
        assert(md.find("## Title") != std::string::npos);
        const std::string js = emit_json(doc);
        assert(js.find("\"num_pages\": 1") != std::string::npos);
        assert(js.find("\"conf\":0.994") != std::string::npos);  // measured share of right characters at 0.99
        dlines[0].confidence = 1.f;  // text of the file itself stays certain
        assert(emit_json(assemble_document(dlines, links, 1)).find("\"conf\":1,") != std::string::npos);
    }

    // 3. Financial table structure detection + Markdown & LaTeX tabular emission
    {
        const std::string layout =
            "Key Figures\n\n"
            "Metric                 Unit      2023      2024      2025\n"
            "Revenue                EURm    81,758    84,186    82,855\n"
            "EBIT                   EURm     6,343     5,886     6,103\n"
            "Return on sales           %       7.8       7.0       7.4\n";
        int lc = 0;
        auto blocks = parse_layout_text_page(layout, 0, lc);
        assert(blocks.size() == 2);
        assert(blocks[0].role == "text");
        assert(blocks[1].role == "table");
        assert(blocks[1].table_rows.size() == 4);
        assert(blocks[1].table_rows[1].size() == 5);
        assert(blocks[1].table_rows[1][0] == "Revenue");
        assert(blocks[1].table_rows[1][4] == "82,855");

        Document doc;
        doc.num_pages = 1;
        doc.blocks = std::move(blocks);
        const std::string md = emit_markdown(doc);
        assert(md.find("| Revenue | EURm | 81,758 | 84,186 | 82,855 |") != std::string::npos);
        const std::string tex = emit_latex(doc);
        assert(tex.find("\\begin{tabular}") != std::string::npos);
        assert(tex.find("Revenue & EURm & 81,758 & 84,186 & 82,855") != std::string::npos);
    }

    // 4. Page furniture goes around the body in page order; JSON carries the page size and one box per block
    {
        auto line = [](const char* id, const char* role, float x0, float y0, const char* text) {
            DocLine l;
            l.id = id, l.role = role, l.x0 = x0, l.y0 = y0, l.x1 = x0 + 50, l.y1 = y0 + 10, l.text = text;
            return l;
        };
        std::vector<DocLine> ls = {line("n", "pagenum", 300, 780, "7"), line("b", "text", 50, 100, "Body."),
                                   line("h2", "header", 400, 20, "Right"), line("h1", "header", 50, 21, "Left")};
        Document doc = assemble_document(ls, {}, 1);
        assert(doc.blocks.size() == 1);
        add_page_furniture(doc, ls);
        doc.page_sizes.emplace_back(612.f, 792.f);
        assert(emit_markdown(doc) == "Left\n\nRight\n\nBody.\n\n7\n\n");
        const std::string js = emit_json(doc);
        assert(js.find("\"page_sizes\": [[612,792]]") != std::string::npos);
        assert(js.find("\"box\": [50,100,100,110]") != std::string::npos);
    }

    // A page of handwriting: what is read surely stays, the rest becomes one note; a page that is read well stays as it is.
    for (float sure : {0.55f, 0.97f}) {
        Document d;
        d.num_pages = 1;
        for (int i = 0; i < 24; ++i) {
            DocBlock b;
            b.page_idx = 0;
            DocLine l;
            l.page_idx = 0, l.text = i ? "tee hat on" : "PUBLIC SCHOOLS", l.confidence = i ? sure : 0.99f, l.y0 = 20.f * i, l.y1 = l.y0 + 10, l.x1 = 100;
            b.lines.push_back(l);
            d.blocks.push_back(b);
        }
        hide_illegible(d);
        const std::string md = emit_markdown(d);
        assert(md.find("PUBLIC SCHOOLS") != std::string::npos);
        assert((md.find("tee hat") == std::string::npos) == (sure < 0.9f) && (md.find("[illegible]") != std::string::npos) == (sure < 0.9f));
        assert(d.blocks.size() == (sure < 0.9f ? 2u : 24u));
    }

    // Table model: a damaged file is refused; with the shipped file a plain table keeps its rows and columns.
    {
        TableNet none;
        assert(!none.load("/dev/null") && !none.ok());
        std::vector<TWord> words;
        const char* text[5][4] = {{"Item", "2023", "2024", "Total"}, {"Revenue", "1,250", "1,310", "2,560"}, {"Costs", "830", "865", "1,695"}, {"Taxes", "120", "131", "251"}, {"Profit", "300", "314", "614"}};
        for (int r = 0; r < 5; ++r) for (int c = 0; c < 4; ++c) words.push_back({50.f + 90 * c, 100.f + 16 * r, 50.f + 90 * c + 40, 110.f + 16 * r, text[r][c]});
        BuiltTable t;
        t.x0 = 48, t.y0 = 98, t.x1 = 362, t.y1 = 176;
        const BuiltTable before = t;
        assert(!none.rebuild(t, words, {}) && t.block.table_rows.empty());
        TableNet net;
        for (const char* path : {"models/table_1bit.bin", "../models/table_1bit.bin"}) if (net.load(path)) break;
        if (net.ok()) {
            assert(net.rebuild(t, words, {}));
            assert(t.block.table_rows.size() == 5 && t.cuts.size() == 3);
            for (size_t r = 0; r < 5; ++r) for (size_t c = 0; c < 4; ++c) assert(t.block.table_rows[r][c] == text[r][c]);
            assert(t.block.grid > 0.5f && t.block.grid <= 1.f && before.block.grid < 0);
            BuiltTable small = before;
            assert(!net.rebuild(small, {words[0], words[1]}, {}));  // too few words
        }
    }

    std::cout << "test_parser: all assertions passed\n";
    return 0;
}
