// Photographed pages: finds the sheet on its background, undoes slant and curl, and evens out the light.
#pragma once
#include "vision/line_detect.h"
#include "vision/recognizer.h"

namespace binnocr {

// Straightens the sheet of a photo when its edges stand out from a darker background. Returns false, and leaves the image
// alone, when no such sheet is there (a normal scan or rendering).
bool straighten_sheet(GrayImage& img, int threads = 1);

// Divides by the brightness of the paper when that varies over the page (shadow, light from one side).
bool even_light(GrayImage& img, int threads = 1);

// White letters on dark ground (slides, banners, table headings): turns such areas into dark on white where the recognizer
// then reads lines, so photographs stay as they are. Returns the number of areas.
int turn_dark_areas(GrayImage& img, const Recognizer& rec, int threads = 1);

// A cut-out (a line, a heading, a paragraph) has letters that are large for its size and hardly a margin, which the line
// finders take for rules and edges. It gets margins like a page. `letter` is the usual height of its letters.
struct Cutout { float letter = 0; int left = 0, top = 0; };
Cutout set_on_page(GrayImage& img);  // letter is 0 and the image unchanged when it is a page already

}  // namespace binnocr
