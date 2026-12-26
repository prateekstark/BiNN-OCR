// Bar and line charts that are drawn as vector shapes, read back into tables: the length of every bar and the height of
// every point are exact, and the scale comes from the axis labels or from the values printed next to them.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "structure/rule_table.h"

namespace binnocr {

struct ChartFill { float x0, y0, x1, y1; uint32_t rgb; bool box; };  // filled shape; box: an upright rectangle
struct ChartLine { uint32_t rgb; float width; std::vector<std::pair<float, float>> p; bool dots = false;  // separate marks: nothing between them
};

struct ChartLabel { float x, y; std::string text; std::vector<int> words; };  // name at an angle, by its end at the axis; words: what is under it

struct ReadChart {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;        // bars with their labels
    std::vector<std::vector<std::string>> rows;  // heading row, then one row per category
    std::vector<int> used;                       // words that are now in the table, or that label an axis
    std::vector<float> at;                       // upright bars: middle of every category, for lines drawn over the bars
    float base = 0, slot = 0;
    size_t cells() const { return rows.empty() ? 0 : rows.size() * rows[0].size(); }
};

// Areas of even or slowly changing colour in a picture of w x h pixels (0xRRGGBB), in units of `per` pixels.
std::vector<ChartFill> painted_shapes(const std::vector<uint32_t>& px, int w, int h, float per);

std::vector<ReadChart> read_charts(const std::vector<ChartFill>& fills, const std::vector<ChartLine>& lines, const std::vector<TWord>& words,
                                   float page_w, float page_h, const std::vector<ChartLabel>& slanted = {});

}  // namespace binnocr
