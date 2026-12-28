// Letter models of the Indic scripts: how likely a letter is after the last three letters of its word. Made by
// train/export_letter_lm.py. Digits and punctuation are not part of them.
#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace binnocr {

class LetterLM {
public:
    static constexpr uint32_t kEdge = 0x64;                                // begin and end of a word
    static constexpr uint32_t kStart = kEdge << 14 | kEdge << 7 | kEdge;  // the last three letters at the begin of a word

    struct Script {
        uint32_t base = 0;
        float unseen = 0;
        struct Table { std::vector<uint32_t> key; std::vector<uint8_t> lp, bow; };
        std::array<Table, 4> t;  // groups of one to four letters
        float lp(uint32_t last, uint32_t letter) const;  // log-probability; last: three codes of 7 bits
    };

    bool load(const std::string& path);
    const Script* find(char32_t cp) const;  // the model of the script of this letter
    static bool letter(char32_t cp) { return cp >= 0x900 && cp < 0xD80 && ((cp & 0x7F) < 0x64 || (cp & 0x7F) > 0x6F); }

private:
    std::vector<Script> scripts_;
};

}  // namespace binnocr
