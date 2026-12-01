// Run reading-order algorithm (xycut | flow) on a boxes.tsv and emit links TSV for binnocr-eval.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "structure/reading_order.h"

using namespace binnocr;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: eval_order xycut|flow BOXES.tsv OUT_LINKS.tsv\n";
        return 2;
    }
    const std::string mode = argv[1];
    std::ifstream in(argv[2]);
    if (!in) { std::cerr << "cannot open " << argv[2] << "\n"; return 2; }

    // Group boxes by doc_id (page_id without trailing _pN)
    std::map<std::string, std::vector<LineBox>> docs;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        std::vector<std::string> c;
        std::stringstream ss(line);
        for (std::string tok; std::getline(ss, tok, '\t');) c.push_back(tok);
        if (c.size() < 12) continue;
        LineBox b;
        b.id = c[0];
        b.page_id = c[1];
        b.role = c[2];
        const auto pos = b.page_id.rfind("_p");
        const std::string doc_id = (pos == std::string::npos) ? b.page_id : b.page_id.substr(0, pos);
        b.page_idx = (pos == std::string::npos) ? 0 : std::atoi(b.page_id.c_str() + pos + 2);
        // 4-point quad: x0,y0, x1,y1, x2,y2, x3,y3
        float xs[4] = {std::stof(c[4]), std::stof(c[6]), std::stof(c[8]), std::stof(c[10])};
        float ys[4] = {std::stof(c[5]), std::stof(c[7]), std::stof(c[9]), std::stof(c[11])};
        b.angle = std::atan2(ys[1] - ys[0], xs[1] - xs[0]);
        b.x0 = *std::min_element(xs, xs + 4);
        b.x1 = *std::max_element(xs, xs + 4);
        b.y0 = *std::min_element(ys, ys + 4);
        b.y1 = *std::max_element(ys, ys + 4);
        docs[doc_id].push_back(std::move(b));
    }

    std::ofstream out(argv[3]);
    size_t n_links = 0;
    for (const auto& [doc_id, boxes] : docs) {
        auto links = (mode == "xycut") ? xy_cut_order(boxes) : flow_link_order(boxes);
        for (const auto& l : links) {
            out << l.from_id << '\t' << l.to_id << '\t' << l.relation << '\n';
            ++n_links;
        }
    }
    std::fprintf(stderr, "eval_order(%s): %zu docs, %zu links -> %s\n", mode.c_str(), docs.size(), n_links, argv[3]);
    return 0;
}
