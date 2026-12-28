// Pure-function Document IR emitters: LaTeX (strictly escaped), Markdown, and JSON.
#pragma once
#include <string>
#include <string_view>

#include "emit/ir.h"

namespace binnocr {

// Strict LaTeX escaping: untrusted OCR text can never become a LaTeX command.
std::string escape_latex(std::string_view utf8);

// Emit compilable XeLaTeX/LuaLaTeX with fontspec for English + Indic scripts.
std::string emit_latex(const Document& doc);

// Emit clean Markdown (for human inspection and ParseBench/olmOCR-bench).
std::string emit_markdown(const Document& doc);

// On pages where most letters would be wrong (handwriting, stains) the text that is not read surely is replaced by a note.
// For documents that people read; emit_json keeps every line with its confidence.
void hide_illegible(Document& doc);

// Emit structured JSON with blocks, lines, bounding boxes, languages, and confidences (the share of characters expected to be right).
std::string emit_json(const Document& doc);

}  // namespace binnocr
