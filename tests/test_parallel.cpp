// The shared pool: every index runs exactly once, nested and concurrent loops finish, exceptions reach the caller.
// Also: deskewing gives the same pixels for any number of threads and for the vector and scalar code.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/parallel.h"
#include "vision/line_detect.h"
using namespace binnocr;

static int bad = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAILED: %s\n", what); ++bad; }
}

int main() {
    for (int n : {0, 1, 2, 7, 1000})
        for (int workers : {0, 1, 2, 8, 64}) {
            std::vector<std::atomic<int>> hits(n);
            parallel_for(n, workers, [&](int i) { hits[i]++; });
            bool once = true;
            for (auto& h : hits) once = once && h == 1;
            check(once, "each index runs once");

            std::vector<std::atomic<int>> cover(n);
            parallel_ranges(n, workers, [&](int a, int b) { for (int i = a; i < b; ++i) cover[i]++; });
            once = true;
            for (auto& h : cover) once = once && h == 1;
            check(once, "ranges cover everything once");
        }

    // More nesting and more callers than pool threads: must not deadlock.
    std::atomic<int> total{0};
    std::vector<std::thread> callers;
    for (int c = 0; c < 6; ++c)
        callers.emplace_back([&] {
            for (int r = 0; r < 20; ++r)
                parallel_for(16, 16, [&](int) { parallel_for(16, 16, [&](int) { total++; }); });
        });
    for (auto& t : callers) t.join();
    check(total == 6 * 20 * 256, "nested loops from several callers");

    std::atomic<int> ran{0};
    bool caught = false;
    try {
        parallel_for(100, 8, [&](int i) { ran++; if (i == 37) throw std::runtime_error("x"); });
    } catch (const std::runtime_error&) {
        caught = true;
    }
    check(caught && ran == 100, "an exception reaches the caller after the loop has finished");

    // A page of slanted lines. Width 1003 leaves a scalar tail after the eight-pixel blocks.
    GrayImage page;
    page.w = 1003, page.h = 1400;
    page.px.assign(static_cast<size_t>(page.w) * page.h, 250);
    for (int x = 60; x < page.w - 60; ++x)
        for (int line = 0; line < 30; ++line)
            for (int t = 0; t < 12; ++t) {
                const int y = 100 + line * 40 + t + static_cast<int>(std::lround(0.03 * x));
                if ((x / 9) % 3 && y < page.h) page.px[static_cast<size_t>(y) * page.w + x] = static_cast<uint8_t>(20 + (x * 7 + y) % 60);
            }
    GrayImage one = page, many = page;
    const float a = deskew_image(one, 1), b = deskew_image(many, 8);
    check(std::fabs(a) > 0.01f, "the slant is found");
    check(a == b && one.px == many.px, "deskew does not depend on the number of threads");
    // Reference in plain arithmetic, same formula.
    const float cs = std::cos(a), sn = std::sin(a), cx = 0.5f * page.w, cy = 0.5f * page.h;
    int diff = 0;
    for (int y = 0; y < page.h; ++y)
        for (int x = 0; x < page.w; ++x) {
            const float dx = x - cx, dy = y - cy, sx = dx * cs - dy * sn + cx, sy = dx * sn + dy * cs + cy;
            const int x0 = static_cast<int>(std::floor(sx)), y0 = static_cast<int>(std::floor(sy));
            int want = 255;
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < page.w && y0 + 1 < page.h) {
                const float wx = sx - x0, wy = sy - y0;
                const uint8_t* p = page.px.data() + static_cast<size_t>(y0) * page.w + x0;
                want = static_cast<int>((1 - wy) * ((1 - wx) * p[0] + wx * p[1]) + wy * ((1 - wx) * p[page.w] + wx * p[page.w + 1]) + 0.5f);
            }
            diff += want != one.px[static_cast<size_t>(y) * page.w + x];
        }
    check(diff == 0, "vector deskew equals the plain formula");

    std::printf(bad ? "test_parallel: %d failed\n" : "test_parallel: all passed\n", bad);
    return bad != 0;
}
