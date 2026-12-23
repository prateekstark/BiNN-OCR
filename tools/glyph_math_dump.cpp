// Debug aid: prints the math found in a glyph dump (stdin), one $...$ or $$...$$ per line.
#include <iostream>
#include <iterator>
#include "input/glyph_math.h"
int main() {
    const std::string d((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    for (const auto& p : binnocr::parse_glyph_dump(d))
        for (const auto& s : binnocr::extract_glyph_math(p)) std::cout << (s.display ? "$$" : "$") << s.latex << (s.display ? "$$" : "$") << "\n";
}
