// A sheet drawn slanted, curled and half in shadow on a dark desk must come back flat; a normal page must stay as it is.
#include <cmath>
#include <cstdio>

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
    std::printf("%s\n", fails ? "photo: FAILED" : "photo: ok");
    return fails != 0;
}
