// Reading-order recovery: XY-cut baseline and flow-aware multi-column / cross-page linker (M2/G1).
#pragma once
#include <string>
#include <vector>

namespace binnocr {

struct LineBox {
    std::string id;
    std::string page_id;
    int page_idx = 0;
    std::string role = "text";  // text, heading, caption, footnote, header, pagenum
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    float angle = 0.f;          // baseline skew angle in radians (0 if axis-aligned)

    float cx() const { return 0.5f * (x0 + x1); }
    float cy() const { return 0.5f * (y0 + y1); }
    float w() const { return x1 - x0; }
    float h() const { return y1 - y0; }
    // Baseline shape inside the box: dy(x) = slope * (x - xref) + curve * (x - xref)^2 (scanned pages only).
    float xref = 0.f, slope = 0.f, curve = 0.f;
    float grown_up = 0.f, grown_down = 0.f;  // by how much signs made the box taller
    bool whole = false;             // the crop keeps rows with little ink: signs above and below the letters
};

struct FlowLink {
    std::string from_id;
    std::string to_id;
    std::string relation;  // "same" (same paragraph) or "next" (next block)
};

// Classic recursive XY-cut baseline on a document's lines (grouped by page).
std::vector<FlowLink> xy_cut_order(const std::vector<LineBox>& doc_lines);

// Flow-aware multi-column / wrapped-figure / cross-page reading-order linker.
std::vector<FlowLink> flow_link_order(const std::vector<LineBox>& doc_lines);

}  // namespace binnocr
