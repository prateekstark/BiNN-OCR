// A sheet drawn slanted, curled and half in shadow on a dark desk must come back flat; a normal page must stay as it is.
#include <cmath>
#include <cstdio>

#include "vision/margin_notes.h"
#include "vision/photo.h"

using namespace binnocr;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
}

// Paper with a grid of dark bars; u, v from 0 to 1 over the sheet.
static int paper(float u, float v) {
    const bool bar = u > 0.12f && u < 0.88f && v > 0.08f && v < 0.92f && std::fmod(v * 40.f, 1.f) < 0.4f;
    return bar ? 40 : 235;
}

int main() {
    constexpr int W = 1200, H = 1600;
    GrayImage img;
    img.w = W, img.h = H, img.px.assign(static_cast<size_t>(W) * H, 0);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float v0 = (static_cast<float>(y) - 150.f) / 1300.f, left = 130.f + 40.f * v0, right = 1080.f - 30.f * v0;
            const float u = (static_cast<float>(x) - left) / (right - left);
            const float v = (static_cast<float>(y) - 150.f - 30.f * u - 60.f * u * (1.f - u)) / 1300.f;  // slant and curl
            float p = 60.f + static_cast<float>((x * 7 + y * 13) % 17);
            if (u >= 0.f && u <= 1.f && v >= 0.f && v <= 1.f) p = static_cast<float>(paper(u, v)) * (x < 600 ? 0.55f : 1.f);
            img.px[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>(p);
        }
    GrayImage photo = img;
    check(straighten_sheet(photo, 2), "sheet found");
    check(std::abs(photo.w - 930) < 30 && std::abs(photo.h - 1300) < 40, "size of the sheet");
    check(even_light(photo, 2), "shadow found");
    // Every row looks the same at the left, in the middle and at the right.
    int same_row = 0, dark = 0, rows = 0;
    auto ink = [&](float u, int y) { return photo.px[static_cast<size_t>(y) * photo.w + static_cast<size_t>(u * static_cast<float>(photo.w))] < 128; };
    for (int y = photo.h / 10; y < photo.h * 9 / 10; ++y) ++rows, dark += ink(0.5f, y), same_row += ink(0.17f, y) == ink(0.4f, y) && ink(0.4f, y) == ink(0.65f, y) && ink(0.65f, y) == ink(0.85f, y);
    check(same_row > rows * 85 / 100, "lines are flat");
    check(dark > rows * 35 / 100 && dark < rows * 45 / 100, "dark on white, also in the shadow");

    GrayImage page;  // a normal scan, with a frame around its text
    page.w = W, page.h = H, page.px.assign(static_cast<size_t>(W) * H, 250);
    for (int y = 60; y < H - 60; ++y)
        for (int x = 60; x < W - 60; ++x) {
            const bool frame = y < 66 || y >= H - 66 || x < 66 || x >= W - 66;
            page.px[static_cast<size_t>(y) * W + x] = static_cast<uint8_t>(frame ? 20 : paper(static_cast<float>(x) / W, static_cast<float>(y) / H));
        }
    GrayImage same = page;
    check(!straighten_sheet(same, 2) && !even_light(same, 2) && same.px == page.px, "a normal page is left alone");

    // Small print with a headline fourteen times its size: the usual finder misses it, the second one does not.
    GrayImage paperwork;
    paperwork.w = W, paperwork.h = H, paperwork.px.assign(static_cast<size_t>(W) * H, 250);
    auto letter = [&](int x0, int y0, int w, int h) { for (int y = y0; y < y0 + h; ++y) for (int x = x0; x < x0 + w; ++x) paperwork.px[static_cast<size_t>(y) * W + x] = 20; };
    for (int row = 0; row < 30; ++row) for (int i = 0; i < 80; ++i) if (i % 6 != 5) letter(100 + 12 * i, 700 + 24 * row, 8, 10);
    for (int i = 0; i < 9; ++i) letter(100 + 105 * i, 300, 80, 140);
    const auto usual = detect_printed_lines(paperwork);
    const auto large = detect_headlines(paperwork, usual);
    check(usual.size() >= 25, "small print found");
    check(large.size() == 1 && large[0].x0 < 110.f && large[0].x1 > 1010.f && large[0].y0 <= 304.f && large[0].y1 >= 436.f, "headline found whole");

    // Words of an Indian script: bodies on two lines, vowel signs above and half letters below, some found as lines of their own.
    GrayImage signs;
    signs.w = 900, signs.h = 400, signs.px.assign(900u * 400u, 250);
    auto block = [&](int x0, int y0, int w, int h) { for (int y = y0; y < y0 + h; ++y) for (int x = x0; x < x0 + w; ++x) signs.px[static_cast<size_t>(y) * 900 + static_cast<size_t>(x)] = 20; };
    for (int row = 0; row < 2; ++row) for (int i = 0; i < 6; ++i) block(60 + 130 * i, 100 + 120 * row, 110, 40);
    block(80, 86, 24, 10), block(340, 86, 30, 10), block(210, 144, 20, 18), block(600, 206, 24, 10);
    auto box = [](float x0, float y0, float x1, float y1) { LineBox b; b.x0 = x0, b.y0 = y0, b.x1 = x1, b.y1 = y1; return b; };
    std::vector<LineBox> found = {box(80, 86, 104, 96), box(60, 100, 820, 140), box(210, 144, 230, 162), box(600, 206, 624, 216), box(60, 220, 820, 260)};
    gather_signs(signs, found);
    check(found.size() == 2, "signs are no lines");
    check(found.size() == 2 && found[0].y0 <= 87 && found[0].y1 >= 161 && found[1].y0 <= 207 && found[1].y1 <= 262, "every sign at its line");

    GrayImage whole = page;
    check(set_on_page(whole).letter == 0.f && whole.px == page.px, "a page gets no margins");
    GrayImage line;  // one line of large letters, cut out tightly
    line.w = 600, line.h = 60, line.px.assign(600u * 60u, 240);
    for (int i = 0; i < 12; ++i) for (int y = 8; y < 52; ++y) for (int x = 10 + 48 * i; x < 35 + 48 * i; ++x) line.px[static_cast<size_t>(y) * 600 + static_cast<size_t>(x)] = 20;
    const Cutout cut = set_on_page(line);
    check(cut.letter > 40.f && cut.letter < 48.f && line.w == 600 + 2 * cut.left && line.h == 60 + 2 * cut.top && cut.left > 60, "a cut-out gets margins");
    check(detect_text_lines(line, 0, "c", cut.letter).size() == 1, "its line is found");

    // A pale receipt on a scanner: only its few dark letters and the black ground beside it count as ink.
    GrayImage slip;
    slip.w = 800, slip.h = 1800, slip.px.assign(800u * 1800u, 235);
    for (int y = 0; y < 1800; ++y) for (int x = 0; x < 200; ++x) slip.px[static_cast<size_t>(y) * 800 + static_cast<size_t>(x)] = 2;
    for (int i = 0; i < 5; ++i) for (int y = 300; y < 318; ++y) for (int x = 400 + 14 * i; x < 410 + 14 * i; ++x) slip.px[static_cast<size_t>(y) * 800 + static_cast<size_t>(x)] = 60;
    check(set_on_page(slip).letter == 0.f && slip.w == 800 && slip.h == 1800, "the ground beside a receipt is no letter");

    // A page of a law report: names in the margin, one of them joined to a line of the text.
    {
        GrayImage sheet;
        sheet.w = 1100, sheet.h = 1600, sheet.px.assign(1100u * 1600u, 245);
        auto words = [&](int x0, int x1, int y) { for (int x = x0; x < x1; ++x) if ((x - x0) % 70 < 60) for (int r = y + 4; r < y + 22; ++r) sheet.px[static_cast<size_t>(r) * 1100 + static_cast<size_t>(x)] = 20; };
        auto at = [&](int x0, int x1, int y) { words(x0, x1, y); return box(static_cast<float>(x0), static_cast<float>(y), static_cast<float>(x1), static_cast<float>(y) + 26.f); };
        std::vector<LineBox> text;
        for (int i = 0; i < 20; ++i) if (i != 3) text.push_back(at(250 - i, 1000 - i, 200 + 40 * i));
        words(60, 200, 320), words(247, 997, 320);
        text.push_back(box(60, 320, 997, 346));
        text.push_back(at(80, 200, 280)), text.push_back(at(90, 190, 365));
        std::vector<LineBox> quote = text;
        mark_margin_notes(sheet, text);
        size_t notes = 0;
        bool cut = false, whole_text = true;
        for (const auto& b : text) {
            notes += b.role == "margin";
            if (b.role == "margin" && b.y0 == 320.f) cut = b.x1 > 199.f && b.x1 < 248.f;
            if (b.role != "margin" && b.x1 - b.x0 < 740.f) whole_text = false;
        }
        check(notes == 3 && cut && whole_text && text.size() == 23, "margin notes are cut off");
        // Half of the page is a quotation, set in: the other lines still belong to the text.
        quote.clear();
        for (int i = 0; i < 24; ++i) quote.push_back(at(i % 24 < 14 ? 250 : 180, 1000, 100 + 40 * i));
        const TextEdges e = find_text_edges(quote, 1100.f);
        check(e.found && std::abs(e.left(500.f) - 180.f) < 12.f && std::abs(e.right(500.f) - 1000.f) < 12.f, "a quotation is not the edge of the text");
        mark_margin_notes(sheet, quote);
        check(quote.size() == 24, "lines beside a quotation stay whole");
        // Two columns have no common edges.
        std::vector<LineBox> columns;
        for (int i = 0; i < 20; ++i) columns.push_back(at(80, 520, 100 + 40 * i)), columns.push_back(at(580, 1020, 100 + 40 * i));
        check(!find_text_edges(columns, 1100.f).found, "two columns are left alone");
        for (auto& b : columns) if (b.x0 > 500.f) b.x0 = 545.f;  // hardly wider apart than words
        check(!find_text_edges(columns, 1100.f).found, "two columns close together are left alone");
    }

    std::printf("%s\n", fails ? "photo: FAILED" : "photo: ok");
    return fails != 0;
}
