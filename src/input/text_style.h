// Bold, italic, underline and strikeout of born-digital text, from font names and thin horizontal rules.
#pragma once
#include <string>
#include <vector>

#include "emit/ir.h"
#include "input/glyph_math.h"

namespace binnocr {

struct StyleWord { float x0, y0, x1, y1; std::string text; int style = 0; float size = 0, base = 0; std::string scripts = {}; };  // scripts: the text with marks around raised and lowered letters, if any

// Styles of the given words (their boxes and text come from the text layer).
std::vector<StyleWord> style_words(const GlyphPage& page, std::vector<StyleWord> words);

// Puts style marks (see emit/ir.h) around the styled words of a line and sets its font size.
void style_line(DocLine& line, const std::vector<StyleWord>& words);

}  // namespace binnocr
