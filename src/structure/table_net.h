// Small model for the structure of one table: from the words and their places it says where the columns are, which line
// begins a new row, and which columns every word belongs to. It never changes text. Its large layers have 1-bit weights and take 8-bit values.
// Training: research/table_net.py --w1a8; file: train/export_table_net.py.
#pragma once
#include <string>
#include <vector>

#include "core/kernels.h"
#include "structure/rule_table.h"

namespace binnocr {

class TableNet {
public:
    bool load(const std::string& path);
    bool ok() const { return !layers_.empty(); }

    struct Answer {
        std::vector<int> words;                 // the given words that count, without leader dots
        std::vector<std::vector<int>> lines;    // text lines: positions in `words`
        std::vector<float> col, start;          // share for "gap between columns" at each place, "begins a row" for each line
        std::vector<float> left, right, up;     // for every word: shares of the places of its first and last column, and of the first line of its row
        float x0 = 0, x1 = 0;
    };
    // False when the table is too small or too large for the model.
    bool ask(const std::vector<TWord>& words, const std::vector<int>& ids, const std::vector<TRule>& rules, Answer& a) const;

    // Sets the grid of a table that was found by the rules anew. False, and no change, when the model has no clear answer:
    // the mean doubt about the columns and about the row of a word is limited. Fitted to the shipped weights on half of
    // ParseBench-2 and on olmOCR tables, checked on the other half; other weights need limits of their own (docs/PLAN-2.md, 26).
    static constexpr float kDoubt = 0.15f, kAstray = 0.14f;
    // Borders and rows of the rules count when the model gives them at least this share.
    static constexpr float kMaybe = 0.15f;
    bool rebuild(BuiltTable& t, const std::vector<TWord>& words, const std::vector<TRule>& rules) const;

private:
    struct Linear { int in = 0, out = 0; std::vector<float> w, b; };
    struct Bits { BytePanels w; BitPanels wide; std::vector<float> sum, scale, bias; void run(const float* x, int rows, float* y) const; };  // 1-bit weights, 8-bit input
    struct Layer { Bits qkv, proj, up, down; std::vector<float> n[4], b[4]; };
    int d_ = 0, heads_ = 4;
    Linear word_, bin_, line_, wave_, col_, new_, ask_, at_, upq_, top_;
    std::vector<float> emb_, pos_, kind_, norm_, normb_;
    std::vector<Layer> layers_;
};

}  // namespace binnocr
