// BiNN-OCR CLI: ultra-efficient 1-bit CPU multilingual document parser.
// Usage: binnocr --model MODEL.binn [--format latex|md|json] [--threads N] [-o FILE] PAGE1.png ...
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "emit/emitters.h"
#include "emit/ir.h"
#include "structure/reading_order.h"
#include "vision/line_detect.h"
#include "vision/page_net.h"
#include "vision/recognizer.h"

using namespace binnocr;

int main(int argc, char** argv) {
    std::string model_path;
    std::string pagenet_path;
    std::string format = "md";
    std::string out_path;
    int threads = static_cast<int>(std::min(4u, std::max(1u, std::thread::hardware_concurrency())));
    std::vector<std::string> pages;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--pagenet" && i + 1 < argc) pagenet_path = argv[++i];
        else if (arg == "--format" && i + 1 < argc) format = argv[++i];
        else if ((arg == "-o" || arg == "--out") && i + 1 < argc) out_path = argv[++i];
        else if ((arg == "-j" || arg == "--threads") && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: binnocr --model MODEL.binn [--pagenet PAGENET.binn] [--format latex|md|json] [--threads N] [-o OUT] PAGE1.png ...\n";
            return 0;
        } else {
            pages.push_back(arg);
        }
    }
    if (model_path.empty() || pages.empty()) {
        std::cerr << "Usage: binnocr --model MODEL.binn [--pagenet PAGENET.binn] [--format latex|md|json] [--threads N] [-o OUT] PAGE1.png ...\n";
        return 2;
    }

    auto t_start = std::chrono::steady_clock::now();
    Recognizer rec;
    std::string err;
    if (!rec.load(model_path, &err)) {
        std::cerr << "binnocr: failed to load model: " << err << "\n";
        return 2;
    }
    PageNet pnet;
    if (!pagenet_path.empty() && !pnet.load(pagenet_path, &err)) {
        std::cerr << "binnocr: failed to load pagenet: " << err << "\n";
        return 2;
    }

    std::vector<LineBox> all_boxes;
    std::vector<GrayImage> all_crops;
    double det_ms = 0.0;

    for (size_t pi = 0; pi < pages.size(); ++pi) {
        GrayImage img;
        if (!load_gray_image(pages[pi], img, &err)) {
            std::cerr << "binnocr: failed to load image " << pages[pi] << ": " << err << "\n";
            return 2;
        }
        auto td0 = std::chrono::steady_clock::now();
        deskew_image(img);
        auto boxes = pnet.loaded()
            ? pnet.detect(img, static_cast<int>(pi), "p" + std::to_string(pi), threads)
            : detect_text_lines(img, static_cast<int>(pi), "p" + std::to_string(pi));
        auto td1 = std::chrono::steady_clock::now();
        det_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        for (auto& b : boxes) {
            all_crops.push_back(crop_line(img, b, 3));
            all_boxes.push_back(std::move(b));
        }
    }

    auto tr0 = std::chrono::steady_clock::now();
    const size_t n_lines = all_boxes.size();
    std::vector<DocLine> all_lines(n_lines);
    const int n_workers = std::min(threads, static_cast<int>(std::max<size_t>(1, n_lines)));
    std::atomic<size_t> next_idx{0};

    auto worker = [&]() {
        while (true) {
            const size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_lines) break;
            const auto& b = all_boxes[i];
            const auto& crop = all_crops[i];
            RecResult r = rec.recognize(crop.px.data(), crop.w, crop.h);
            DocLine& dl = all_lines[i];
            dl.id = b.id;
            dl.page_idx = b.page_idx;
            dl.role = b.role;
            dl.x0 = b.x0; dl.y0 = b.y0; dl.x1 = b.x1; dl.y1 = b.y1;
            dl.text = std::move(r.text);
            dl.lang = std::move(r.lang);
            dl.confidence = r.confidence;
        }
    };

    if (n_workers <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(n_workers);
        for (int t = 0; t < n_workers; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
    }
    auto tr1 = std::chrono::steady_clock::now();
    double rec_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();

    auto to0 = std::chrono::steady_clock::now();
    auto links = flow_link_order(all_boxes);
    Document doc = assemble_document(all_lines, links, static_cast<int>(pages.size()));
    std::string output;
    if (format == "latex" || format == "tex") output = emit_latex(doc);
    else if (format == "json") output = emit_json(doc);
    else output = emit_markdown(doc);
    auto to1 = std::chrono::steady_clock::now();
    double ord_ms = std::chrono::duration<double, std::milli>(to1 - to0).count();
    double total_ms = std::chrono::duration<double, std::milli>(to1 - t_start).count();

    if (out_path.empty()) {
        std::cout << output;
    } else {
        std::ofstream f(out_path, std::ios::binary);
        if (!f) { std::cerr << "binnocr: cannot write " << out_path << "\n"; return 2; }
        f << output;
    }

    std::fprintf(stderr,
                 "[binnocr] %zu pages, %zu lines, %zu blocks (%d threads) | det %.1fms, rec %.1fms, order+emit %.1fms, total %.1fms (model %.1f KB)\n",
                 pages.size(), all_lines.size(), doc.blocks.size(), n_workers, det_ms, rec_ms, ord_ms,
                 total_ms, rec.model_bytes() / 1024.0);
    return 0;
}
