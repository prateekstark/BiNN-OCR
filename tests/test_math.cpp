#include <chrono>
#include <cstdio>
#include <iostream>
#include "vision/line_detect.h"
#include "vision/math_rec.h"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <math_1bit.binn> <eq1.png> [eq2.png ...]\n", argv[0]);
        return 2;
    }
    binnocr::MathRecognizer mr;
    mr.load(argv[1]);
    std::printf("Loaded %s (V=%d, D=%d)\n", argv[1], mr.vocab_size(), mr.hidden_dim());
    for (int i = 2; i < argc; ++i) {
        binnocr::GrayImage img;
        std::string err;
        if (!binnocr::load_gray_image(argv[i], img, &err)) {
            std::fprintf(stderr, "Failed to load %s: %s\n", argv[i], err.c_str());
            continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        auto r = mr.recognize(img.px.data(), img.w, img.h);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("[%s] (%dx%d, %d toks, conf=%.2f, %.1f ms)\n  %s\n",
                    argv[i], img.w, img.h, r.tokens, r.avg_conf, ms, r.latex.c_str());
    }
    return 0;
}
