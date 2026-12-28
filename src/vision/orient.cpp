#include "vision/orient.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <utility>
#include <vector>

#include "core/parallel.h"

namespace binnocr {
namespace {

// Mean confidence of the longest lines; short readings count less, because noise reads as one or two sure characters.
float reading_score(const GrayImage& img, const Recognizer& rec, std::vector<LineBox> boxes, int threads) {
    if (boxes.empty()) return 0.f;
    std::sort(boxes.begin(), boxes.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
    const int k = std::min<int>(6, static_cast<int>(boxes.size()));
    std::array<float, 6> part{};
    parallel_for(k, threads, [&](int i) {
        const GrayImage c = crop_line(img, boxes[static_cast<size_t>(i)], 3);
        const RecResult r = rec.recognize(c.px.data(), c.w, c.h);
        part[static_cast<size_t>(i)] = r.confidence * std::min(1.f, static_cast<float>(r.text.size()) / 12.f);
    });
    float sum = 0.f;
    for (int i = 0; i < k; ++i) sum += part[static_cast<size_t>(i)];
    return sum / static_cast<float>(k);
}

}  // namespace

int orient_page(GrayImage& img, const Recognizer& rec, int threads) {
    if (!is_page_rotated_90(img)) return 0;
    GrayImage left = rotate_90(img, false), right = rotate_90(img, true);
    // Either line finder may be the one that can follow the lines of this page.
    const std::array<const GrayImage*, 3> ways = {&left, &right, &img};
    std::array<float, 6> score{};
    parallel_for(6, threads, [&](int i) {
        const GrayImage& g = *ways[static_cast<size_t>(i / 2)];
        score[static_cast<size_t>(i)] = reading_score(g, rec, i % 2 ? detect_printed_lines(g, 0, "rot") : detect_text_lines(g, 0, "rot"), threads);
    });
    const float l = std::max(score[0], score[1]), r = std::max(score[2], score[3]), as_is = std::max(score[4], score[5]);
    std::fprintf(stderr, "[orient] left %.3f right %.3f as it is %.3f\n", l, r, as_is);
    if (std::max(l, r) < as_is + 0.05f) return 0;
    img = l >= r ? std::move(left) : std::move(right);
    return l >= r ? -1 : 1;
}

}  // namespace binnocr
