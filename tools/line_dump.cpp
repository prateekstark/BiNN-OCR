// Finds and crops the lines of page images exactly as the server does, for making training data.
//   line_dump MODEL.binn OUT.bin < list of image files (one path per line)
// OUT.bin holds one record per page: [u32 path_len][path][u32 n_lines], then per line
// [4 x f32 box][u32 w][w * 32 gray bytes, row-major].
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vision/image_rules.h"
#include "vision/line_detect.h"
#include "vision/orient.h"
#include "vision/recognizer.h"

using namespace binnocr;

int main(int argc, char** argv) {
    if (argc != 3) return std::cerr << "usage: line_dump MODEL.binn OUT.bin < LIST\n", 2;
    Recognizer rec;
    std::string err, path;
    if (!rec.load(argv[1], &err)) return std::cerr << "load failed: " << err << "\n", 2;
    std::ofstream out(argv[2], std::ios::binary);
    auto u32 = [&](size_t v) { const uint32_t x = static_cast<uint32_t>(v); out.write(reinterpret_cast<const char*>(&x), 4); };
    while (std::getline(std::cin, path)) {
        GrayImage img;
        std::vector<LineBox> best;
        if (load_gray_image(path, img, &err)) {
            orient_page(img, rec);
            deskew_image(img);
            float top = -1.f;
            std::vector<std::vector<LineBox>> sets = {detect_text_lines(img), detect_printed_lines(img)};
            for (size_t k = 0; k < sets.size(); ++k) {  // the finder with the more confident readings wins
                const auto set = sets[k];
                std::vector<LineBox> s = set;
                std::sort(s.begin(), s.end(), [](const LineBox& a, const LineBox& b) { return a.x1 - a.x0 > b.x1 - b.x0; });
                if (s.size() > 40) s.resize(std::max<size_t>(40, s.size() / 2));
                float conf = 0.f, len = 1e-3f;
                for (size_t i = 0; i < s.size(); i += std::max<size_t>(1, s.size() / 14)) {
                    const GrayImage c = crop_line(img, s[i], 3);
                    const RecResult r = rec.recognize(c.px.data(), c.w, c.h);
                    const float n = static_cast<float>(std::min<size_t>(r.text.size(), 60));
                    conf += r.confidence * n;
                    len += n;
                }
                // Handwriting is read badly whatever the lines are, so there its own finder only has to be nearly as good.
                if (conf / len > top - (k == 2 ? 0.05f : 0.f) && (best.empty() || set.size() >= 4)) top = conf / len, best = set;
                if (k == 1 && top < 0.82f) sets.push_back(detect_hand_lines(img));
            }
        }
        u32(path.size());
        out << path;
        u32(best.size());
        for (const LineBox& b : best) {
            const GrayImage c = crop_line(img, b, 3);
            const std::vector<uint8_t> px = line_input(c.px.data(), c.w, c.h);
            for (float v : {b.x0, b.y0, b.x1, b.y1}) out.write(reinterpret_cast<const char*>(&v), 4);
            u32(px.size() / 32);
            out.write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size()));
        }
    }
    return out.good() ? 0 : 1;
}
