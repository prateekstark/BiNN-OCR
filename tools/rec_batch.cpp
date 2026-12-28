// Batch C++ Recognizer runner for fast benchmarking.
// Reads binary stream from input file: repeated [u32 id_len][id bytes][u32 h][u32 w][h*w uint8 gray]
// Writes TSV to stdout: line_id <TAB> text <TAB> lang <TAB> ms <TAB> confidence
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "vision/recognizer.h"

using namespace binnocr;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: rec_batch MODEL.binn CROPS.bin\n";
        return 2;
    }
    Recognizer rec;
    std::string err;
    if (!rec.load(argv[1], &err)) {
        std::cerr << "load failed: " << err << "\n";
        return 2;
    }
    std::ifstream in(argv[2], std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << argv[2] << "\n";
        return 2;
    }

    size_t count = 0;
    double total_ms = 0.0;
    while (true) {
        uint32_t id_len = 0, h = 0, w = 0;
        if (!in.read(reinterpret_cast<char*>(&id_len), 4)) break;
        std::string id(id_len, '\0');
        if (!in.read(id.data(), id_len)) break;
        if (!in.read(reinterpret_cast<char*>(&h), 4)) break;
        if (!in.read(reinterpret_cast<char*>(&w), 4)) break;
        std::vector<uint8_t> buf(static_cast<size_t>(h) * w);
        if (!in.read(reinterpret_cast<char*>(buf.data()), buf.size())) break;

        auto t0 = std::chrono::steady_clock::now();
        RecResult r = rec.recognize_twice(buf.data(), static_cast<int>(w), static_cast<int>(h));
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        total_ms += ms;
        ++count;
        // Strip any stray tabs/newlines from recognized text for valid TSV
        for (char& c : r.text) if (c == '\t' || c == '\n' || c == '\r') c = ' ';
        std::cout << id << '\t' << r.text << '\t' << r.lang << '\t' << ms << '\t' << r.confidence << '\n';
    }
    std::fprintf(stderr, "rec_batch: %zu lines, %.1f ms total (%.2f ms/line)\n",
                 count, total_ms, count ? total_ms / count : 0.0);
    return 0;
}
