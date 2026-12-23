// Parser for `pdftotext -bbox-layout` XML -> exact LineBox/DocLine + table/header/column structure.
#pragma once
#include <string>
#include <vector>

#include "emit/ir.h"
#include "structure/reading_order.h"

namespace binnocr {

struct InlineMathSpan {
    size_t line_idx = 0;       // index into PdfBboxPage::lines
    float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;
    size_t char_start = 0;     // byte offset in lines[line_idx].text
    size_t char_end = 0;       // exclusive byte offset in lines[line_idx].text
};

struct PdfBboxPage {
    int page_idx = 0;
    float width = 612.f, height = 792.f;
    struct Word { float x0, y0, x1, y1; std::string text; };
    std::vector<Word> words;           // cleaned words, before they are grouped into lines
    std::vector<LineBox> boxes;
    std::vector<DocLine> lines;
    std::vector<InlineMathSpan> inline_math;
};

// Parse `pdftotext -bbox-layout` HTML/XML output into pages with exact line bounding boxes and roles.
// `legacy_math`: no glyph-level math is available, so approximate formulas from word boxes (bare LaTeX commands,
// ^{..} and _{..}). Otherwise text stays plain Unicode and only $...$ words carry LaTeX.
std::vector<PdfBboxPage> parse_pdftotext_bbox(const std::string& xml, bool legacy_math = true);

}  // namespace binnocr
