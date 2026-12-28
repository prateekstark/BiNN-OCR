// Grayscale image loader (PNG/PGM) and fast CPU text-line detector (fallback until M5 1-bit PageNet).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "structure/reading_order.h"

namespace binnocr {

struct GrayImage {
    int w = 0, h = 0;
    std::vector<uint8_t> px;  // row-major, 0 = black ink, 255 = white paper
};

// Load a PNG or JPEG (turned upright by its EXIF tag) or a binary PGM (P5) image as 8-bit grayscale.
bool load_gray_image(const std::string& path, GrayImage& out, std::string* err = nullptr);

// Fast projection-variance check: returns true if a scanned page is rotated 90/270 degrees (vertical text lines).
bool is_page_rotated_90(const GrayImage& img);

// Rotate a grayscale image 90 degrees clockwise (cw=true) or counter-clockwise (cw=false).
GrayImage rotate_90(const GrayImage& img, bool cw);

// Estimate skew angle (-3.5..+3.5 deg) and deskew the page image in-place if |angle| > 0.25 deg. A photo may lean further
// (max_deg); an angle beyond 3.5 deg must show clearly.
float deskew_image(GrayImage& img, int threads = 1, float max_deg = 3.5f);

// Detect text line boxes on a grayscale page image.
std::vector<LineBox> detect_text_lines(const GrayImage& img, int page_idx = 0,
                                       const std::string& page_id = "p0", float letter = 0.f);  // letter: height of the letters when known (cut-out images)

// Line detector for printed scans: links connected components at full resolution and follows sloped or curved
// baselines, so tightly set lines are not merged. Not meant for cursive writing.
std::vector<LineBox> detect_printed_lines(const GrayImage& img, int page_idx = 0, const std::string& page_id = "p0");

// Indian scripts put vowel signs above the letters and half letters below them. The line finders often leave those outside
// the line or take them for lines of their own. Gives every such piece back to the line it belongs to.
void gather_signs(const GrayImage& img, std::vector<LineBox>& lines);

// Lines several times larger than the ones already found (newspaper headlines). Pictures give false ones, so their reading must be checked.
std::vector<LineBox> detect_headlines(const GrayImage& img, const std::vector<LineBox>& lines, int page_idx = 0, const std::string& page_id = "p0");

// Line finder for handwritten pages: whole lines at an even pitch, also on two pages side by side.
std::vector<LineBox> detect_hand_lines(const GrayImage& img, int page_idx = 0, const std::string& page_id = "p0");

// High-resolution (ds=1, tight inter-cell gap) line/cell detector inside a table ROI.
std::vector<LineBox> detect_text_lines_table_roi(const GrayImage& img, const LineBox& roi,
                                                 int page_idx = 0, const std::string& page_id = "p0_t");

// Extract a grayscale crop for a LineBox (clamped to image bounds).
GrayImage crop_line(const GrayImage& img, const LineBox& box, int pad = 2);

}  // namespace binnocr
