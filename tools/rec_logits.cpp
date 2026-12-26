// Raw recognizer output for tests/test_train.py. Input file: [u32 width][32 * width uint8, row-major]. Writes float32 logits.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "vision/recognizer.h"

int main(int argc, char** argv) {
    binnocr::Recognizer rec;
    std::FILE* f = argc == 3 && rec.load(argv[1]) ? std::fopen(argv[2], "rb") : nullptr;
    uint32_t w = 0;
    if (!f || std::fread(&w, 4, 1, f) != 1 || w == 0 || w > 100000) return 2;
    std::vector<uint8_t> px(size_t(32) * w);
    if (std::fread(px.data(), 1, px.size(), f) != px.size()) return 2;
    std::fclose(f);
    std::vector<float> logits, script;
    rec.forward_logits(px.data(), static_cast<int>(w), logits, script);
    return std::fwrite(logits.data(), 4, logits.size(), stdout) == logits.size() ? 0 : 1;
}
