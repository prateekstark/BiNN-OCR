#include "vision/orient.h"

#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

namespace binnocr {
namespace {

// Mean confidence of the longest lines; short readings count less, because noise reads as one or two sure characters.
float reading_score(const GrayImage& img, const Recognizer& rec, std::vector<LineBox> boxes) {
    if (boxes.empty()) return 0.f;
    std::sort(boxes.begin(), boxes.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
    const int k = std::min<int>(6, static_cast<int>(boxes.size()));
    float sum = 0.f;
    for (int i = 0; i < k; ++i) {
        const GrayImage c = crop_line(img, boxes[i], 3);
        const RecResult r = rec.recognize(c.px.data(), c.w, c.h);
        sum += r.confidence * std::min(1.f, static_cast<float>(r.text.size()) / 12.f);
    }
    return sum / static_cast<float>(k);
}

// Either line finder may be the one that can follow the lines of this page.
float reading_score(const GrayImage& img, const Recognizer& rec) {
    return std::max(reading_score(img, rec, detect_text_lines(img, 0, "rot")), reading_score(img, rec, detect_printed_lines(img, 0, "rot")));
}

}  // namespace

int orient_page(GrayImage& img, const Recognizer& rec) {
    if (!is_page_rotated_90(img)) return 0;
    GrayImage left = rotate_90(img, false), right = rotate_90(img, true);
    const float l = reading_score(left, rec), r = reading_score(right, rec);
    const float as_is = reading_score(img, rec);
    std::fprintf(stderr, "[orient] left %.3f right %.3f as it is %.3f\n", l, r, as_is);
    if (std::max(l, r) < as_is + 0.05f) return 0;
    img = l >= r ? std::move(left) : std::move(right);
    return l >= r ? -1 : 1;
}

}  // namespace binnocr
