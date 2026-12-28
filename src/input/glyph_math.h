// Exact LaTeX reconstruction for born-digital PDFs from glyph names, baselines and rule lines
// (output of tools/pdf_glyphs.cpp). Purely geometric: no neural network is involved.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace binnocr {

struct PdfGlyph {
    float x = 0, base = 0, adv = 0, size = 0;  // origin, baseline (y down), advance, font size in points
    int font = 0;
    float dir_x = 1, dir_y = 0;      // writing direction; (1, 0) for upright text
    int flags = 0;        // 1 = invisible (OCR layer), 2 = character corrected from the glyph name, 4 = a letter the file calls a space
    std::string name;     // PostScript glyph name, empty if unknown
    uint32_t uni = 0;     // first Unicode codepoint, 0 if unknown
    std::string text;     // full UTF-8 text of the glyph
};

struct PdfRule { float x0, y0, x1, y1; };
struct PdfImage : PdfRule { bool photo = false; };
struct PdfFill { float x0, y0, x1, y1; uint32_t rgb; bool box; };  // filled shape; box: an upright rectangle
struct PdfLine { uint32_t rgb; float width; std::vector<std::pair<float, float>> p; };       // stroked line
struct PdfArea { uint32_t rgb; bool curve; std::vector<std::pair<float, float>> p; };        // outline of a filled shape that is no box

struct GlyphPage {
    int page_idx = 0;
    float width = 0, height = 0;
    std::vector<PdfGlyph> glyphs;  // horizontal, visible glyphs only
    std::vector<PdfGlyph> rotated;  // text that does not run left to right (margin stamps, sideways tables)
    bool profiled = false;          // holds a large picture with a colour profile
    size_t hidden = 0;              // invisible glyphs: the OCR layer of a scanned page
    std::vector<PdfRule> rules;
    std::vector<PdfImage> images;
    std::vector<PdfRule> shapes, boxes;  // drawn shapes with curves or slanted lines; filled boxes
    std::vector<PdfFill> fills;  // every filled shape with its colour, in drawing order
    std::vector<PdfLine> lines;
    std::vector<PdfArea> areas;
    std::vector<std::string> fonts;
    struct Seat { float x0, x1, base, size; bool space; };
    std::vector<Seat> seats;        // every upright letter in writing order, hidden ones too; space: a typed space follows
    std::vector<std::string> seat_code;  // while reading
    size_t spaces = 0;              // typed spaces
    size_t lost = 0;                // letters that the file calls spaces
};

// True when the page is a picture of text: a hidden OCR layer, or an image that covers most of the page.
bool is_scanned_page(const GlyphPage& page);

struct MathSpan {
    float x0, y0, x1, y1;      // extent on the page
    float line_y0, line_y1;    // extent of the surrounding text line (equals y0/y1 for display math)
    std::string latex;         // without delimiters
    bool display = false;
    std::vector<int> glyphs;   // indices into GlyphPage::glyphs
};

std::vector<GlyphPage> parse_glyph_dump(const std::string& dump);

// Regions of pictures and drawings. `words` are the boxes of the page's words: a picture behind text is a background.
std::vector<PdfRule> find_figures(const GlyphPage& page, const std::vector<PdfRule>& words);

// Bar charts drawn as filled boxes, with the labels next to the bars. both_sides: also bars that hang down or end at the right.
std::vector<PdfRule> find_bar_charts(const std::vector<PdfRule>& boxes, const std::vector<PdfRule>& words, float W, float H, bool both_sides = false);

// Text at an angle, such as the names under the bars of a chart, read in its own direction. x, y: the end that touches the axis
// (the upper one); at: middle of every letter.
struct SlantedText { float x, y; std::string text; std::vector<std::pair<float, float>> at; float dx = 1, dy = 0, size = 0; bool lost = false; };
// upright, sideways: also runs in these directions; lost: some letters have no name.
std::vector<SlantedText> slanted_text(const GlyphPage& page, bool upright = false, bool sideways = false);

// Running text printed sideways in the margin ("This preliminary statement is subject to completion ..."), read in its own
// direction; empty for short stamps.
struct MarginNotice { std::string text; float x0 = 0, y0 = 0, x1 = 0, y1 = 0; };
MarginNotice margin_notice(const GlyphPage& page);

// pdftotext reports the size of rotated pages before the rotation, and also words outside the visible page. Corrects the
// sizes and removes those words.
// Puts letters that the file calls spaces, and whose names could be found, back into their words.
void restore_lost_letters(std::string& bbox_xml, const std::vector<GlyphPage>& pages);

// Words that a file draws twice, a little apart, as a shadow or to look bold: the second one goes.
void drop_double_words(std::string& xml);

// Joins word pieces that pdftotext took apart although the page has typed spaces and none stands between the two.
void join_split_words(std::string& bbox_xml, const std::vector<GlyphPage>& pages);
// A word with a superscript right above a subscript becomes one formula, so that the text line stays whole.
void set_stacked_scripts(std::string& bbox_xml);

void correct_page_frames(std::string& bbox_xml, const std::vector<GlyphPage>& pages);

// Turns pages whose text runs sideways (landscape tables) upright, in the XML and in the glyph data.
void rotate_sideways_pages(std::string& bbox_xml, std::vector<GlyphPage>& pages);

// Finds and converts all math on the page. Returns an empty vector for pages without math fonts.
std::vector<MathSpan> extract_glyph_math(const GlyphPage& page);

// Rewrites `pdftotext -bbox-layout` XML: words covered by math are replaced with $...$ / $$...$$ words.
std::string splice_glyph_math(const std::string& bbox_xml, const std::vector<GlyphPage>& pages);

}  // namespace binnocr
