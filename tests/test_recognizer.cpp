// Parity, safety, and latency test for ModelFile + Recognizer.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>

#include "core/model_file.h"
#include "vision/recognizer.h"

using namespace binnocr;

int main(int argc, char** argv) {
    // 1. ModelFile corruption / truncation tests
    {
        ModelFile mf;
        std::string err;
        if (mf.load_bytes({0, 1, 2, 3}, &err)) {
            std::cerr << "FAIL: accepted truncated buffer\n";
            return 1;
        }
        std::vector<uint8_t> bad(64, 0);
        bad[0] = 'B'; bad[1] = 'I'; bad[2] = 'N'; bad[3] = 'N';
        if (mf.load_bytes(bad, &err)) {
            std::cerr << "FAIL: accepted bad version/crc\n";
            return 1;
        }
    }

    if (argc < 2) {
        std::cout << "ModelFile safety tests OK (no model path passed)\n";
        return 0;
    }

    Recognizer rec;
    std::string err;
    if (!rec.load(argv[1], &err)) {
        std::cerr << "FAIL: load model: " << err << "\n";
        return 1;
    }
    std::printf("Loaded %s: %.1f KB, mixer=%s, abits=%d, classes=%d, langs=%d\n",
                argv[1], rec.model_bytes() / 1024.0, rec.mixer().c_str(), rec.abits(),
                rec.n_cls(), rec.n_lang());

    // 2. Parity test against PyTorch fixture if provided
    if (argc >= 3) {
        std::ifstream f(argv[2], std::ios::binary);
        if (!f) { std::cerr << "cannot open fixture " << argv[2] << "\n"; return 1; }
        uint32_t H = 0, W = 0, T = 0, C = 0, NL = 0;
        f.read(reinterpret_cast<char*>(&H), 4);
        f.read(reinterpret_cast<char*>(&W), 4);
        f.read(reinterpret_cast<char*>(&T), 4);
        f.read(reinterpret_cast<char*>(&C), 4);
        f.read(reinterpret_cast<char*>(&NL), 4);
        std::vector<uint8_t> img(static_cast<size_t>(H) * W);
        std::vector<float> ref_logits(static_cast<size_t>(T) * C);
        std::vector<float> ref_sc(NL);
        f.read(reinterpret_cast<char*>(img.data()), img.size());
        f.read(reinterpret_cast<char*>(ref_logits.data()), ref_logits.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(ref_sc.data()), ref_sc.size() * sizeof(float));

        std::vector<float> got_logits, got_sc;
        rec.forward_logits(img.data(), static_cast<int>(W), got_logits, got_sc);
        if (got_logits.size() != ref_logits.size() || got_sc.size() != ref_sc.size()) {
            std::cerr << "FAIL: shape mismatch\n";
            return 1;
        }
        float max_diff = 0.f, mean_diff = 0.f;
        int argmax_agree = 0;
        for (uint32_t t = 0; t < T; ++t) {
            int rb = 0, gb = 0;
            for (uint32_t c = 0; c < C; ++c) {
                const float r = ref_logits[t * C + c], g = got_logits[t * C + c];
                const float d = std::abs(r - g);
                max_diff = std::max(max_diff, d);
                mean_diff += d;
                if (r > ref_logits[t * C + rb]) rb = static_cast<int>(c);
                if (g > got_logits[t * C + gb]) gb = static_cast<int>(c);
            }
            if (rb == gb) ++argmax_agree;
        }
        mean_diff /= static_cast<float>(ref_logits.size());
        float sc_max = 0.f;
        for (uint32_t i = 0; i < NL; ++i) sc_max = std::max(sc_max, std::abs(ref_sc[i] - got_sc[i]));
        std::printf("Parity: logits mean_abs=%.4f max_abs=%.4f argmax=%d/%u script_max_abs=%.4f\n",
                    mean_diff, max_diff, argmax_agree, T, sc_max);
        if (mean_diff > 0.15f) {
            std::cerr << "FAIL: mean_diff too large\n";
            return 1;
        }
    }

    // 3. Single-core latency benchmark (32x256 line)
    std::vector<uint8_t> bench_img(32 * 256, 200);
    for (int i = 0; i < 32 * 256; i += 7) bench_img[i] = 20;
    rec.recognize(bench_img.data(), 256, 32);  // warmup
    constexpr int kReps = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) rec.recognize(bench_img.data(), 256, 32);
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps;
    std::printf("Latency (32x256, 1 thread): %.2f ms/line\n", ms);
    return 0;
}
