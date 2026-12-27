#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace binnocr {

// Invalid UTF-8 bytes decode to U+FFFD, one per byte, so malformed input is never dropped silently.
std::u32string decode_utf8(std::string_view s);
std::string encode_utf8(std::u32string_view s);

// Canonical composition. Full for code points below U+3000; others (and Hangul) pass through unchanged.
std::u32string nfc(std::u32string_view s);

// The letter without its accents: é, è, ě give e; ı gives i.
char32_t base_letter(char32_t c);

// Trim, and collapse runs of whitespace to one space.
std::u32string squeeze_space(std::u32string_view s);

// Orthographic clusters (aksharas): base + marks, joined across virama and ZWJ/ZWNJ.
std::vector<std::u32string> clusters(std::u32string_view s);

// Hebrew, Arabic and related text comes out of a PDF in the order in which it is seen, left to right. These turn a word,
// and a line of such words, into reading order; text in other scripts is returned unchanged.
std::string rtl_word(const std::string& seen);
std::string rtl_line(const std::string& words);

// The English word list en_lexicon.txt: from the folder of the loaded models, else from models/ beside the working folder.
void set_word_list_folder(const std::string& folder);
std::vector<std::string> english_words();

}  // namespace binnocr
