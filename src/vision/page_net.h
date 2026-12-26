// C++20 AVX2 1-bit BiPageUNet inference (~65 KB) for neural text-line & heading detection (M5).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "structure/reading_order.h"
#include "vision/line_detect.h"

namespace binnocr {

struct PageMasks {
    int w = 0, h = 0, n_ch = 0;
    // Flat [n_ch * h * w] binary masks (0/1). For 8-head BiPageUNet-Multi:
    // 0:core, 1:line, 2:head, 3:hf, 4:tbl, 5:tgrid, 6:math, 7:gutter
    std::vector<uint8_t> masks;

    // Fraction of pixels in full-res box [x0..x1, y0..y1] (on page img_w x img_h) active in channel `ch`.
    float box_coverage(int ch, float x0, float y0, float x1, float y1, int img_w, int img_h) const;
};

class PageNet {
public:
    PageNet();
    ~PageNet();
    PageNet(PageNet&&) noexcept;
    PageNet& operator=(PageNet&&) noexcept;

    bool load(const std::string& model_path, std::string* err = nullptr);
    bool loaded() const;
    size_t model_bytes() const;
    int num_channels() const;

    // Run 1-bit BiPageUNet-Multi forward pass once -> returns all semantic masks (H/2 x W/2).
    // `threads <= 0` uses available CPU cores (capped at 8).
    PageMasks predict_masks(const GrayImage& img, int threads = 0) const;

    // Extract full-res bounding boxes of connected components in channel `ch` (e.g. ch=6 for display_math).
    std::vector<LineBox> extract_channel_boxes(const PageMasks& pm, int ch, int img_w, int img_h,
                                               int page_idx, const std::string& prefix,
                                               const std::string& role) const;

    // Detect text line boxes (with neural heading/header/math/table classification) directly on a grayscale page image.
    std::vector<LineBox> detect(const GrayImage& img, int page_idx = 0,
                                const std::string& page_id = "p0", int threads = 0) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace binnocr
