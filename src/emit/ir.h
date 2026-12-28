// Pure Document IR (M6): pages -> blocks -> lines, with boxes, roles, languages, and confidences.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "structure/reading_order.h"

namespace binnocr {

// End-of-line hyphenation. Returns true when `next` continues the last word of `out` without a space; a soft
// hyphen is removed ("coordi-" + "nation"), a real one is kept ("fun-" + "filled", "1726-" + "1728").
bool join_hyphen(std::string& out, const std::string& next);

// Text styles are stored in DocLine::text as two-byte marks, so that lines can be joined and cut before the output
// format is known: 0x01 + ('0' + style) opens a run and 0x02 + ('0' + style) closes it. Runs do not nest.
enum TextStyle { kBold = 1, kItalic = 2, kUnderline = 4, kStrike = 8, kSup = 16, kSub = 32 };  // kSup and kSub also stand inside of words
inline std::string style_open(int s) { return {'\x01', static_cast<char>('0' + s)}; }
inline std::string style_close(int s) { return {'\x02', static_cast<char>('0' + s)}; }
std::string styles_removed(const std::string& text);
std::string scripts_removed(const std::string& text);  // only the marks of raised and lowered letters
// Markdown with HTML <u>. `drop` holds styles that the context already implies, such as bold in a heading.
std::string styles_to_markdown(const std::string& text, int drop = 0);
std::string styles_to_latex(const std::string& escaped);

struct DocLine {
    std::string id;
    int page_idx = 0;
    std::string role = "text";  // text, heading, caption, footnote, header, pagenum
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    std::string text;           // NFC-normalized UTF-8
    std::string lang;
    float confidence = 0.f;
    float size = 0.f;           // font size, 0 when unknown
    bool item = false;          // starts a list item
    float item_x = -1.f;        // left edge of its marker, which tells the level
};

struct TableCell {
    std::string text;
    int rowspan = 1, colspan = 1;
    bool header = false;
};

struct DocBlock {
    std::string role = "text";  // text, heading, caption, footnote, table, figure (region only, no text)
    int page_idx = 0;
    std::vector<DocLine> lines;
    std::vector<std::vector<std::string>> table_rows;  // populated when role == "table"
    std::vector<std::vector<TableCell>> table_cells;   // optional: same table with spans and header rows
    bool chart = false;                                // a table that was read from a chart: JSON reports it as a figure
    std::vector<std::pair<std::string, float>> read_words;  // words of a table that were read from pixels, with the confidence of their reading
    float grid = -1.f;                                 // probability that all rows and columns of a table are right; -1: not known
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;              // region of a table rebuilt from words; else use the lines

    std::string joined_text() const {
        std::string out;
        for (size_t i = 0; i < lines.size(); ++i) {
            std::string t = lines[i].text;
            if (t.empty()) continue;
            // A style that goes on in the next line is one run.
            if (out.size() > 2 && t.size() > 2 && out[out.size() - 2] == '\x02' && t[0] == '\x01' && out.back() == t[1]) {
                out.resize(out.size() - 2);
                t.erase(0, 2);
            }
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
    std::vector<std::pair<float, float>> page_sizes;  // width, height in the unit of the boxes
    std::vector<DocBlock> blocks;
};

// Bullets and numbers that stand in a box of their own are put in front of the text beside them. Returns, for every
// line, the index of the line it was merged into, or -1; merged lines are left empty.
std::vector<int> attach_list_markers(std::vector<DocLine>& lines);

// Assemble recognized lines + reading-order flow links into ordered Document blocks.
Document assemble_document(const std::vector<DocLine>& lines, const std::vector<FlowLink>& links,
                           int num_pages = 1);

// Adds the running headers and page numbers, which assemble_document leaves out, around the blocks of one page.
void add_page_furniture(Document& page, const std::vector<DocLine>& lines);

}  // namespace binnocr
