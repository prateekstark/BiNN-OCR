// Pure Document IR (M6): pages -> blocks -> lines, with boxes, roles, languages, and confidences.
#pragma once
#include <string>
#include <vector>

#include "structure/reading_order.h"

namespace binnocr {

// End-of-line hyphenation. Returns true when `next` continues the last word of `out` without a space; a soft
// hyphen is removed ("coordi-" + "nation"), a real one is kept ("fun-" + "filled", "1726-" + "1728").
bool join_hyphen(std::string& out, const std::string& next);

struct DocLine {
    std::string id;
    int page_idx = 0;
    std::string role = "text";  // text, heading, caption, footnote, header, pagenum
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::string text;           // NFC-normalized UTF-8
    std::string lang;
    float confidence = 0.f;
};

struct TableCell {
    std::string text;
    int rowspan = 1, colspan = 1;
    bool header = false;
};

struct DocBlock {
    std::string role = "text";  // text, heading, caption, footnote, table
    int page_idx = 0;
    std::vector<DocLine> lines;
    std::vector<std::vector<std::string>> table_rows;  // populated when role == "table"
    std::vector<std::vector<TableCell>> table_cells;   // optional: same table with spans and header rows

    std::string joined_text() const {
        std::string out;
        for (size_t i = 0; i < lines.size(); ++i) {
            const std::string& t = lines[i].text;
            if (t.empty()) continue;
            if (!out.empty()) {
                if (join_hyphen(out, t)) {
                    // the hyphen was resolved: no space
                } else if (out.back() != ' ') {
                    out.push_back(' ');
                }
            }
            out += t;
        }
        return out;
    }
};

struct Document {
    std::string title;
    int num_pages = 0;
    std::vector<DocBlock> blocks;
};

// Assemble recognized lines + reading-order flow links into ordered Document blocks.
Document assemble_document(const std::vector<DocLine>& lines, const std::vector<FlowLink>& links,
                           int num_pages = 1);

}  // namespace binnocr
