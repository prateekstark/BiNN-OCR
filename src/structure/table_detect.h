// Table structure detection & grid assembly (M7) for both OCR bounding boxes and layout text.
#pragma once
#include <string>
#include <vector>

#include "emit/ir.h"

namespace binnocr {

struct PageTableSplit {
    std::vector<DocBlock> tables;     // detected table blocks (with table_rows populated)
    std::vector<DocLine> non_table;   // remaining prose/heading/footnote lines
    std::vector<float> table_y0;      // vertical anchor of each table for reading-order interleaving
};

// Detect tables among a single page's recognized lines and separate them from prose lines.
PageTableSplit extract_page_tables(const std::vector<DocLine>& page_lines, int page_idx);

// Parse a page of `pdftotext -layout` text into structured blocks (auto-detecting aligned tables).
std::vector<DocBlock> parse_layout_text_page(const std::string& page_text, int page_idx, int& line_counter);

}  // namespace binnocr
