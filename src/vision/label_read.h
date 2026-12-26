// Text that a drawing carries as shapes instead of letters, as in many exported charts: groups of letter-sized shapes, level or at
// an angle, are cut out of the page image, turned level and read.
#pragma once
#include <string>
#include <vector>

#include "vision/line_detect.h"
#include "vision/recognizer.h"

namespace binnocr {

struct LetterShape { float x0, y0, x1, y1; uint32_t rgb; bool box; };  // page units; box: upright rectangle

struct ReadLabel {
    float x0, y0, x1, y1;  // level text: its box
    float x, y;            // text at an angle: middle of its upper end
    bool level;
    std::string text;
    float confidence;
};

// `img`: the page, `scale` pixels per page unit.
std::vector<ReadLabel> read_drawn_labels(const std::vector<LetterShape>& shapes, const GrayImage& img, float scale, const Recognizer& rec, int threads);

// Dark letters of a picture as shapes, in units of `scale` pixels.
std::vector<LetterShape> letter_shapes(const GrayImage& img, float scale);

}  // namespace binnocr
