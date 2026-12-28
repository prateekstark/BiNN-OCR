// Turns a page that was scanned sideways.
#pragma once
#include "vision/line_detect.h"
#include "vision/recognizer.h"

namespace binnocr {

// The projection profile only raises the suspicion: ruled notebooks, tables and dark book covers look sideways too.
// The recognizer then reads the longest lines of the page as it is, turned left and turned right, and the page is
// turned only if that reads clearly better. Returns -1 (left), 0 or 1 (right).
int orient_page(GrayImage& img, const Recognizer& rec, int threads = 1);

}  // namespace binnocr
