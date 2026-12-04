#include "vision/line_detect.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <png.h>

namespace binnocr {

namespace {

bool load_pgm(const std::string& path, GrayImage& out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    std::string magic;
    f >> magic;
    if (magic != "P5") { if (err) *err = "not a P5 PGM"; return false; }
    auto skip_ws = [&]() {
        while (f && (std::isspace(f.peek()) || f.peek() == '#')) {
            if (f.peek() == '#') { std::string dummy; std::getline(f, dummy); }
            else f.get();
        }
    };
    int w = 0, h = 0, maxv = 0;
    skip_ws(); f >> w;
    skip_ws(); f >> h;
    skip_ws(); f >> maxv;
    f.get();  // single whitespace byte
    if (w <= 0 || h <= 0 || maxv != 255) { if (err) *err = "unsupported PGM header"; return false; }
    out.w = w; out.h = h;
    out.px.resize(static_cast<size_t>(w) * h);
    f.read(reinterpret_cast<char*>(out.px.data()), out.px.size());
    return static_cast<bool>(f);
}

bool load_png(const std::string& path, GrayImage& out, std::string* err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) { if (err) *err = "cannot open " + path; return false; }
    uint8_t sig[8];
    if (std::fread(sig, 1, 8, fp) != 8 || png_sig_cmp(sig, 0, 8) != 0) {
        std::fclose(fp);
        if (err) *err = "not a PNG file";
        return false;
    }
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info) {
        if (png) png_destroy_read_struct(&png, &info, nullptr);
        std::fclose(fp);
        if (err) *err = "libpng init failed";
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_read_struct(&png, &info, nullptr);
        std::fclose(fp);
        if (err) *err = "libpng decode error";
        return false;
    }
    png_init_io(png, fp);
    png_set_sig_bytes(png, 8);
    png_read_info(png, info);

    const int w = static_cast<int>(png_get_image_width(png, info));
    const int h = static_cast<int>(png_get_image_height(png, info));
    const int color_type = png_get_color_type(png, info);
    const int bit_depth = png_get_bit_depth(png, info);

    if (bit_depth == 16) png_set_strip_16(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8) png_set_expand_gray_1_2_4_to_8(png);
    if (png_get_valid(png, info, PNG_INFO_tRNS)) png_set_tRNS_to_alpha(png);
    if (color_type & PNG_COLOR_MASK_ALPHA) png_set_strip_alpha(png);
    if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_RGB_ALPHA ||
        color_type == PNG_COLOR_TYPE_PALETTE) {
        png_set_rgb_to_gray_fixed(png, 1, -1, -1);
    }
    png_read_update_info(png, info);

    out.w = w;
    out.h = h;
    out.px.resize(static_cast<size_t>(w) * h);
    std::vector<png_bytep> rows(h);
    for (int y = 0; y < h; ++y) rows[y] = out.px.data() + static_cast<size_t>(y) * w;
    png_read_image(png, rows.data());
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    return true;
}

float median_f(std::vector<float> v) {
    if (v.empty()) return 0.f;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

}  // namespace

bool load_gray_image(const std::string& path, GrayImage& out, std::string* err) {
    if (path.size() >= 4 && path.substr(path.size() - 4) == ".pgm") return load_pgm(path, out, err);
    if (load_png(path, out, err)) return true;
    return load_pgm(path, out, err);
}

GrayImage crop_line(const GrayImage& img, const LineBox& box, int pad) {
    const int x0 = std::clamp(static_cast<int>(std::floor(box.x0)) - pad, 0, img.w - 1);
    const int y0 = std::clamp(static_cast<int>(std::floor(box.y0)) - pad, 0, img.h - 1);
    const int x1 = std::clamp(static_cast<int>(std::ceil(box.x1)) + pad, x0 + 1, img.w);
    const int y1 = std::clamp(static_cast<int>(std::ceil(box.y1)) + pad, y0 + 1, img.h);
    GrayImage crop;
    crop.w = x1 - x0;
    crop.h = y1 - y0;
    crop.px.resize(static_cast<size_t>(crop.w) * crop.h);
    for (int y = 0; y < crop.h; ++y) {
        std::memcpy(crop.px.data() + static_cast<size_t>(y) * crop.w,
                    img.px.data() + static_cast<size_t>(y0 + y) * img.w + x0,
                    crop.w);
    }
    // Local horizontal illumination normalization + gentle contrast stretch:
    // Flattens phone-camera shadow gradients (e.g. gray 105 -> 165 across a line)
    // and suppresses faint reverse-page show-through without clipping thin serif strokes.
    if (crop.w >= 16 && crop.h >= 8) {
        std::vector<float> col_bg(crop.w, 255.f);
        std::vector<uint8_t> col_vals(crop.h);
        for (int x = 0; x < crop.w; ++x) {
            for (int y = 0; y < crop.h; ++y) col_vals[y] = crop.px[static_cast<size_t>(y) * crop.w + x];
            auto mid = col_vals.begin() + (crop.h * 82) / 100;
            std::nth_element(col_vals.begin(), mid, col_vals.end());
            col_bg[x] = std::max(40.f, static_cast<float>(*mid));
        }
        // Smooth column background over +-32 px window
        const int win = std::min(32, std::max(4, crop.w / 8));
        std::vector<float> smooth_bg(crop.w, 255.f);
        double run = 0.0;
        int cnt = 0;
        for (int x = 0; x < std::min(crop.w, win); ++x) { run += col_bg[x]; ++cnt; }
        for (int x = 0; x < crop.w; ++x) {
            if (x + win < crop.w) { run += col_bg[x + win]; ++cnt; }
            if (x - win - 1 >= 0) { run -= col_bg[x - win - 1]; --cnt; }
            smooth_bg[x] = std::max(40.f, static_cast<float>(run / std::max(1, cnt)));
        }
        // Only apply illumination division if the background is actually dark or uneven
        float min_bg = *std::min_element(smooth_bg.begin(), smooth_bg.end());
        float max_bg = *std::max_element(smooth_bg.begin(), smooth_bg.end());
        if (min_bg < 230.f || (max_bg - min_bg) > 18.f) {
            for (int y = 0; y < crop.h; ++y) {
                uint8_t* row = crop.px.data() + static_cast<size_t>(y) * crop.w;
                for (int x = 0; x < crop.w; ++x) {
                    float v = (static_cast<float>(row[x]) / smooth_bg[x]) * 255.f;
                    row[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
                }
            }
        }
        // Gentle [fg .. fg + 0.85*(bg - fg)] stretch to snap normalized paper to pure 255 white
        std::array<int, 256> hist{};
        for (uint8_t v : crop.px) ++hist[v];
        const int total = static_cast<int>(crop.px.size());
        int acc = 0, fg = 0, bg = 255;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if (acc >= total / 25) { fg = i; break; }
        }
        acc = 0;
        for (int i = 0; i < 256; ++i) {
            acc += hist[i];
            if (acc >= (total * 4) / 5) { bg = i; break; }
        }
        if (bg - fg > 24 && (fg > 15 || bg < 248)) {
            const float lo = static_cast<float>(fg);
            const float hi = lo + 0.85f * static_cast<float>(bg - fg);
            const float inv = 255.0f / std::max(1.0f, hi - lo);
            for (uint8_t& v : crop.px) {
                float u = (static_cast<float>(v) - lo) * inv;
                v = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(u)), 0, 255));
            }
        }
        // Trim vertical whitespace caused by tall left-margin checkmarks/annotations:
        // measure row ink over the middle 70% of line width so margin marks cannot vertically squish text.
        if (crop.w >= 4 * crop.h && crop.h >= 16) {
            const int mx0 = crop.w / 7;
            const int mx1 = crop.w - crop.w / 7;
            int ty0 = crop.h, ty1 = 0;
            const int min_row_ink = std::max(2, (mx1 - mx0) / 160);
            for (int y = 0; y < crop.h; ++y) {
                const uint8_t* row = crop.px.data() + static_cast<size_t>(y) * crop.w;
                int ink_cnt = 0;
                for (int x = mx0; x < mx1; ++x) if (row[x] < 200) ++ink_cnt;
                if (ink_cnt >= min_row_ink) {
                    if (y < ty0) ty0 = y;
                    if (y + 1 > ty1) ty1 = y + 1;
                }
            }
            if (ty1 > ty0 + 8 && (ty1 - ty0) * 10 < crop.h * 75 / 10) {
                const int ny0 = std::max(0, ty0 - 2);
                const int ny1 = std::min(crop.h, ty1 + 2);
                const int nh = ny1 - ny0;
                if (nh >= 10 && nh < crop.h) {
                    std::vector<uint8_t> trimmed(static_cast<size_t>(crop.w) * nh);
                    std::memcpy(trimmed.data(),
                                crop.px.data() + static_cast<size_t>(ny0) * crop.w,
                                static_cast<size_t>(crop.w) * nh);
                    crop.h = nh;
                    crop.px.swap(trimmed);
                }
            }
        }
    }
    return crop;
}

bool is_page_rotated_90(const GrayImage& img) {
    if (img.w < 128 || img.h < 128) return false;
    const int ds = (std::max(img.w, img.h) >= 1000) ? 4 : 2;
    const int sw = img.w / ds, sh = img.h / ds;
    const int mx = std::max(2, sw / 16), my = std::max(2, sh / 16);
    std::vector<int> row_p(sh, 0), col_p(sw, 0);
    int total_ink = 0;
    for (int y = my; y < sh - my; ++y) {
        int sum_row = 0, cnt_row = 0;
        for (int x = mx; x < sw - mx; x += 4) { sum_row += img.px[(y * ds) * img.w + (x * ds)]; ++cnt_row; }
        const int row_bg = cnt_row > 0 ? sum_row / cnt_row : 200;
        const int thr = std::max(14, row_bg / 8);
        for (int x = mx; x < sw - mx; ++x) {
            if (img.px[(y * ds) * img.w + (x * ds)] + thr < row_bg) {
                ++row_p[y];
                ++col_p[x];
                ++total_ink;
            }
        }
    }
    if (total_ink < 150) return false;
    double mean_r = static_cast<double>(total_ink) / std::max(1, sh - 2 * my);
    double mean_c = static_cast<double>(total_ink) / std::max(1, sw - 2 * mx);
    double var_r = 0.0, var_c = 0.0;
    for (int y = my; y < sh - my; ++y) { double d = row_p[y] - mean_r; var_r += d * d; }
    for (int x = mx; x < sw - mx; ++x) { double d = col_p[x] - mean_c; var_c += d * d; }
    // Normalized projection variance: text lines along horizontal rows have high var_r;
    // text lines along vertical columns (90/270 deg rotated) have much higher var_c.
    double norm_r = var_r / (std::max(1.0, mean_r * mean_r) * std::max(1, sh - 2 * my));
    double norm_c = var_c / (std::max(1.0, mean_c * mean_c) * std::max(1, sw - 2 * mx));
    return norm_c > 2.2 * norm_r && norm_c > 0.35;
}

GrayImage rotate_90(const GrayImage& img, bool cw) {
    GrayImage out;
    out.w = img.h;
    out.h = img.w;
    out.px.resize(static_cast<size_t>(out.w) * out.h);
    if (cw) {
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x)
                out.px[static_cast<size_t>(x) * out.w + (img.h - 1 - y)] = img.px[static_cast<size_t>(y) * img.w + x];
    } else {
        for (int y = 0; y < img.h; ++y)
            for (int x = 0; x < img.w; ++x)
                out.px[static_cast<size_t>(img.w - 1 - x) * out.w + y] = img.px[static_cast<size_t>(y) * img.w + x];
    }
    return out;
}

float deskew_image(GrayImage& img) {
    if (img.w < 64 || img.h < 64) return 0.f;
    // 4x downsampled ink points for <3ms skew search
    const int ds = (img.w >= 1000) ? 4 : 2;
    const int sw = img.w / ds, sh = img.h / ds;
    std::vector<std::pair<int, int>> pts;
    pts.reserve(4096);
    const int mx = std::max(2, sw / 16), my = std::max(2, sh / 16);
    for (int y = my; y < sh - my; ++y) {
        // Estimate local row background from inner region so shadowed gray paper isn't treated as ink
        int sum_row = 0, cnt_row = 0;
        for (int x = mx; x < sw - mx; x += 4) { sum_row += img.px[(y * ds) * img.w + (x * ds)]; ++cnt_row; }
        const int row_bg = cnt_row > 0 ? sum_row / cnt_row : 200;
        const int thr = std::max(14, row_bg / 8);
        for (int x = mx; x < sw - mx; ++x) {
            const int v = img.px[(y * ds) * img.w + (x * ds)];
            if (v + thr < row_bg) pts.emplace_back(x - sw / 2, y - sh / 2);
        }
    }
    if (pts.size() < 80) return 0.f;
    const size_t step = std::max<size_t>(1, pts.size() / 4000);
    double best_score = -1.0;
    float best_deg = 0.f;
    std::vector<int> hist(sh + 64, 0);
    for (int deg_q = -14; deg_q <= 14; ++deg_q) {
        const float deg = deg_q * 0.25f;
        const float rad = deg * 3.14159265f / 180.f;
        const float sn = std::sin(-rad), cs = std::cos(-rad);
        std::fill(hist.begin(), hist.end(), 0);
        for (size_t i = 0; i < pts.size(); i += step) {
            const int ny = static_cast<int>(std::lround(pts[i].first * sn + pts[i].second * cs)) + sh / 2 + 32;
            if (ny >= 0 && ny < static_cast<int>(hist.size())) ++hist[ny];
        }
        double score = 0.0;
        for (int c : hist) score += static_cast<double>(c) * c;
        if (score > best_score) { best_score = score; best_deg = deg; }
    }
    if (std::abs(best_deg) < 0.25f) return 0.f;

    // Rotate image by -best_deg around center (white background = 255)
    const float rad = best_deg * 3.14159265f / 180.f;
    const float cs = std::cos(rad), sn = std::sin(rad);
    const float cx = 0.5f * img.w, cy = 0.5f * img.h;
    std::vector<uint8_t> dst(img.px.size(), 255);
    for (int y = 0; y < img.h; ++y) {
        const float dy = y - cy;
        for (int x = 0; x < img.w; ++x) {
            const float dx = x - cx;
            const float sx = dx * cs - dy * sn + cx;
            const float sy = dx * sn + dy * cs + cy;
            const int x0 = static_cast<int>(std::floor(sx));
            const int y0 = static_cast<int>(std::floor(sy));
            if (x0 < 0 || y0 < 0 || x0 + 1 >= img.w || y0 + 1 >= img.h) continue;
            const float wx = sx - x0, wy = sy - y0;
            const float v = (1 - wy) * ((1 - wx) * img.px[y0 * img.w + x0] + wx * img.px[y0 * img.w + x0 + 1]) +
                            wy * ((1 - wx) * img.px[(y0 + 1) * img.w + x0] + wx * img.px[(y0 + 1) * img.w + x0 + 1]);
            dst[static_cast<size_t>(y) * img.w + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
        }
    }
    img.px.swap(dst);
    return rad;
}

namespace {

std::vector<LineBox> detect_lines_impl(const GrayImage& img, int rx0, int ry0, int rx1, int ry1,
                                       int ds, float max_merge_mult, bool table_mode,
                                       int page_idx, const std::string& page_id) {
    std::vector<LineBox> result;
    rx0 = std::clamp(rx0, 0, img.w);
    ry0 = std::clamp(ry0, 0, img.h);
    rx1 = std::clamp(rx1, rx0, img.w);
    ry1 = std::clamp(ry1, ry0, img.h);
    const int rw = rx1 - rx0, rh = ry1 - ry0;
    if (rw < 16 || rh < 16) return result;

    // 1. Sample/downsample ROI into working buffer `small`
    ds = std::max(1, ds);
    const int W = rw / ds, H = rh / ds;
    if (W < 8 || H < 8) return result;
    std::vector<uint8_t> small(static_cast<size_t>(W) * H);
    for (int y = 0; y < H; ++y) {
        const int sy = ry0 + y * ds;
        for (int x = 0; x < W; ++x) {
            const int sx = rx0 + x * ds;
            if (ds > 1) {
                uint8_t m = 255;
                for (int dy = 0; dy < ds; ++dy) {
                    const uint8_t* prow = img.px.data() + static_cast<size_t>(sy + dy) * img.w + sx;
                    for (int dx = 0; dx < ds; ++dx) m = std::min(m, prow[dx]);
                }
                small[y * W + x] = m;
            } else {
                small[y * W + x] = img.px[sy * img.w + sx];
            }
        }
    }

    // 2. Integral image for fast local adaptive thresholding (handles uneven scan lighting)
    std::vector<int64_t> integ(static_cast<size_t>(W + 1) * (H + 1), 0);
    for (int y = 0; y < H; ++y) {
        int64_t row_sum = 0;
        for (int x = 0; x < W; ++x) {
            row_sum += small[y * W + x];
            integ[(y + 1) * (W + 1) + (x + 1)] = integ[y * (W + 1) + (x + 1)] + row_sum;
        }
    }
    const int rad = std::clamp(W / 32, 8, 24);
    std::vector<uint8_t> ink(static_cast<size_t>(W) * H, 0);
    for (int y = 0; y < H; ++y) {
        const int y0 = std::max(0, y - rad), y1 = std::min(H, y + rad + 1);
        for (int x = 0; x < W; ++x) {
            const int x0 = std::max(0, x - rad), x1 = std::min(W, x + rad + 1);
            const int64_t sum = integ[y1 * (W + 1) + x1] - integ[y0 * (W + 1) + x1] -
                                integ[y1 * (W + 1) + x0] + integ[y0 * (W + 1) + x0];
            const int area = (y1 - y0) * (x1 - x0);
            const int mean = static_cast<int>(sum / area);
            const int thr = std::max(14, mean / 9);
            if (small[y * W + x] + thr < mean && small[y * W + x] < 200) ink[y * W + x] = 1;
        }
    }

    // 2b. Erase tall vertical rules / paper edges / book-spine shadows and record vertical barriers
    //     so adjacent table cells separated by an erased rule are never re-merged in step 5b.
    std::vector<std::vector<std::pair<int, int>>> vrule_spans(W);
    {
        const int min_vrun = table_mode ? std::max(28, H / 16) : std::max(32, H / 14);
        for (int x = 0; x < W; ++x) {
            int y = 0;
            while (y < H) {
                if (!ink[y * W + x]) { ++y; continue; }
                int y0 = y, gap = 0, last_on = y;
                while (y < H) {
                    if (ink[y * W + x]) { last_on = y; gap = 0; }
                    else { ++gap; if (gap > 3) break; }
                    ++y;
                }
                if (last_on - y0 + 1 >= min_vrun) {
                    vrule_spans[x].emplace_back(y0, last_on + 1);
                    for (int ry = y0; ry <= last_on; ++ry) {
                        ink[ry * W + x] = 0;
                        if (x > 0) ink[ry * W + x - 1] = 0;
                        if (x + 1 < W) ink[ry * W + x + 1] = 0;
                    }
                }
            }
        }
    }

    // 2c. Erase long thin horizontal table/header rules (>= max(56, W/5), local vertical span <= 4 px)
    //     while keeping vertical crossings with real glyph stems/descenders intact.
    {
        const int min_hrun = table_mode ? std::max(40, W / 6) : std::max(56, W / 5);
        std::vector<uint8_t> h_del(static_cast<size_t>(W) * H, 0);
        for (int y = 0; y < H; ++y) {
            int x = 0;
            while (x < W) {
                if (!ink[y * W + x]) { ++x; continue; }
                int x0 = x, gap = 0, last_on = x;
                while (x < W) {
                    if (ink[y * W + x]) { last_on = x; gap = 0; }
                    else { ++gap; if (gap > 2) break; }
                    ++x;
                }
                const int rlen = last_on - x0 + 1;
                if (rlen >= min_hrun) {
                    int thin_cols = 0;
                    for (int rx = x0; rx <= last_on; ++rx) {
                        int up = 0, dn = 0;
                        while (y - up - 1 >= 0 && up < 5 && ink[(y - up - 1) * W + rx]) ++up;
                        while (y + dn + 1 < H && dn < 5 && ink[(y + dn + 1) * W + rx]) ++dn;
                        if (up + 1 + dn <= 4) ++thin_cols;
                    }
                    if (thin_cols * 10 >= rlen * 8) {
                        for (int rx = x0; rx <= last_on; ++rx) {
                            int up = 0, dn = 0;
                            while (y - up - 1 >= 0 && up < 5 && ink[(y - up - 1) * W + rx]) ++up;
                            while (y + dn + 1 < H && dn < 5 && ink[(y + dn + 1) * W + rx]) ++dn;
                            if (up + 1 + dn <= 4) {
                                for (int ry = y - up; ry <= y + dn; ++ry) h_del[ry * W + rx] = 1;
                            }
                        }
                    }
                }
            }
        }
        for (size_t k = 0; k < ink.size(); ++k) if (h_del[k]) ink[k] = 0;
    }

    // 3. Horizontal RLSA smearing (tighter inside table ROIs so distinct columns stay separate)
    const int smear_x = table_mode ? std::clamp(W / 100, 4, 11) : std::clamp(W / 60, 7, 18);
    std::vector<uint8_t> smeared = ink;
    for (int y = 0; y < H; ++y) {
        uint8_t* row = smeared.data() + static_cast<size_t>(y) * W;
        int last_ink = -10000;
        for (int x = 0; x < W; ++x) {
            if (row[x]) {
                if (x - last_ink <= smear_x) {
                    for (int k = last_ink + 1; k < x; ++k) row[k] = 1;
                }
                last_ink = x;
            }
        }
    }

    // 4. Connected components (iterative BFS)
    struct RawBox { int x0, y0, x1, y1, ink_px; };
    std::vector<RawBox> raw;
    std::vector<uint8_t> vis(static_cast<size_t>(W) * H, 0);
    std::vector<int> q;
    q.reserve(4096);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int idx0 = y * W + x;
            if (!smeared[idx0] || vis[idx0]) continue;
            vis[idx0] = 1;
            q.clear();
            q.push_back(idx0);
            int x0 = x, x1 = x, y0 = y, y1 = y, ink_px = 0;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                const int cur = q[qi];
                const int cy = cur / W, cx = cur % W;
                if (ink[cur]) ++ink_px;
                if (cx < x0) x0 = cx;
                if (cx > x1) x1 = cx;
                if (cy < y0) y0 = cy;
                if (cy > y1) y1 = cy;
                const int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = cx + dx[d], ny = cy + dy[d];
                    if (nx >= 0 && nx < W && ny >= 0 && ny < H) {
                        const int ni = ny * W + nx;
                        if (smeared[ni] && !vis[ni]) { vis[ni] = 1; q.push_back(ni); }
                    }
                }
            }
            const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
            if (!table_mode) {
                const bool on_lr_border = (x0 <= W * 0.02f || x1 >= W * 0.98f);
                const bool on_tb_border = (y0 <= H * 0.02f || y1 >= H * 0.98f);
                if ((on_lr_border || on_tb_border) &&
                    (ink_px > 0.50f * bw * bh || (on_tb_border && bw > W * 0.65f) || bh < 8)) continue;
            }
            const int min_bw = table_mode ? 4 : 8;
            const int min_ink = table_mode ? 8 : 12;
            if (bw >= min_bw && bh >= 5 && bh <= H / 2 && ink_px >= min_ink) {
                raw.push_back({x0, y0, x1 + 1, y1 + 1, ink_px});
            }
        }
    }
    if (raw.empty()) return result;

    // 5. Estimate median line height and split vertically merged boxes via row projection valleys
    std::vector<float> hs;
    for (const auto& b : raw) hs.push_back(static_cast<float>(b.y1 - b.y0));
    const float med_h = std::max(6.f, median_f(hs));

    std::vector<RawBox> split_boxes;
    for (const auto& b : raw) {
        const int bh = b.y1 - b.y0;
        if (bh <= static_cast<int>((table_mode ? 1.45f : 1.85f) * med_h)) {
            split_boxes.push_back(b);
            continue;
        }
        const int bw = b.x1 - b.x0;
        const int px0 = (!table_mode && bw >= static_cast<int>(6.f * med_h)) ? (b.x0 + bw / 8) : b.x0;
        std::vector<int> proj(bh, 0);
        int max_p = 1;
        for (int y = b.y0; y < b.y1; ++y) {
            int cnt = 0;
            for (int x = px0; x < b.x1; ++x) cnt += ink[y * W + x];
            proj[y - b.y0] = cnt;
            if (cnt > max_p) max_p = cnt;
        }
        int seg_start = -1;
        const float active_frac = table_mode ? 0.14f : ((bh * ds > 180) ? 0.05f : 0.10f);
        const float row_thr = max_p * active_frac;
        for (int r = 0; r <= bh; ++r) {
            const bool active = (r < bh) && (proj[r] > row_thr);
            if (active && seg_start < 0) seg_start = r;
            else if (!active && seg_start >= 0) {
                if (r - seg_start >= 5) {
                    int tx0 = b.x1, tx1 = b.x0;
                    for (int y = b.y0 + seg_start; y < b.y0 + r; ++y)
                        for (int x = b.x0; x < b.x1; ++x)
                            if (ink[y * W + x]) { tx0 = std::min(tx0, x); tx1 = std::max(tx1, x + 1); }
                    if (tx1 > tx0 + (table_mode ? 3 : 6)) split_boxes.push_back({tx0, b.y0 + seg_start, tx1, b.y0 + r, b.ink_px});
                }
                seg_start = -1;
            }
        }
    }

    // 5b. Merge fragments on the same baseline unless separated by a vertical gutter or erased vertical rule
    std::vector<int> col_ink(W, 0);
    for (int y = H / 14; y < (H * 13) / 14; ++y)
        for (int x = 0; x < W; ++x) col_ink[x] += ink[y * W + x];
    std::vector<uint8_t> is_gutter(W, 0);
    if (!table_mode) {
        const int min_gw = std::max(6, static_cast<int>(0.85f * med_h));
        int gs = -1;
        for (int x = 0; x <= W; ++x) {
            const bool empty = (x < W) && (col_ink[x] <= 3);
            if (empty) { if (gs < 0) gs = x; }
            else if (gs >= 0) {
                if (x - gs >= min_gw && gs > W * 0.15f && x < W * 0.85f) {
                    for (int k = gs; k < x; ++k) is_gutter[k] = 1;
                }
                gs = -1;
            }
        }
    }

    auto can_merge_h = [&](const RawBox& a, const RawBox& b) -> bool {
        const float acy = 0.5f * (a.y0 + a.y1), bcy = 0.5f * (b.y0 + b.y1);
        const float y_ov = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
        if (std::abs(acy - bcy) >= 0.52f * med_h || y_ov <= 0.20f * std::min(a.y1 - a.y0, b.y1 - b.y0)) return false;
        const int gap = std::max(0, std::max(b.x0 - a.x1, a.x0 - b.x1));
        if (gap > static_cast<int>(max_merge_mult * med_h)) return false;
        const int gx0 = std::max(0, std::min(a.x1, b.x1));
        const int gx1 = std::min(W, std::max(a.x0, b.x0));
        const int uy0 = std::min(a.y0, b.y0), uy1 = std::max(a.y1, b.y1);
        for (int x = gx0; x < gx1; ++x) {
            if (is_gutter[x]) return false;
            if (table_mode) {
                for (const auto& [vy0, vy1] : vrule_spans[x]) {
                    if (std::min(uy1, vy1) > std::max(uy0, vy0)) return false;
                }
            }
        }
        return true;
    };

    std::sort(split_boxes.begin(), split_boxes.end(), [](const RawBox& a, const RawBox& b) {
        const int ca = (a.y0 + a.y1) / 2, cb = (b.y0 + b.y1) / 2;
        if (std::abs(ca - cb) > 4) return ca < cb;
        return a.x0 < b.x0;
    });
    std::vector<RawBox> merged;
    for (const auto& b : split_boxes) {
        bool did_merge = false;
        for (auto& m : merged) {
            if (can_merge_h(m, b)) {
                m.x0 = std::min(m.x0, b.x0); m.y0 = std::min(m.y0, b.y0);
                m.x1 = std::max(m.x1, b.x1); m.y1 = std::max(m.y1, b.y1);
                m.ink_px += b.ink_px;
                did_merge = true;
                break;
            }
        }
        if (!did_merge) merged.push_back(b);
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 0; i < merged.size() && !changed; ++i) {
            for (size_t j = i + 1; j < merged.size(); ++j) {
                if (can_merge_h(merged[i], merged[j])) {
                    merged[i].x0 = std::min(merged[i].x0, merged[j].x0);
                    merged[i].y0 = std::min(merged[i].y0, merged[j].y0);
                    merged[i].x1 = std::max(merged[i].x1, merged[j].x1);
                    merged[i].y1 = std::max(merged[i].y1, merged[j].y1);
                    merged[i].ink_px += merged[j].ink_px;
                    merged.erase(merged.begin() + static_cast<ptrdiff_t>(j));
                    changed = true;
                    break;
                }
            }
        }
    }
    split_boxes.swap(merged);

    // 6. Convert back to full-page pixel coordinates
    std::sort(split_boxes.begin(), split_boxes.end(), [](const RawBox& a, const RawBox& b) {
        if (std::abs(a.y0 - b.y0) > 6) return a.y0 < b.y0;
        return a.x0 < b.x0;
    });
    for (size_t i = 0; i < split_boxes.size(); ++i) {
        const auto& b = split_boxes[i];
        LineBox lb;
        char idbuf[64];
        std::snprintf(idbuf, sizeof(idbuf), "%s_l%03zu", page_id.c_str(), i);
        lb.id = idbuf;
        lb.page_id = page_id;
        lb.page_idx = page_idx;
        lb.x0 = static_cast<float>(rx0 + b.x0 * ds);
        lb.y0 = static_cast<float>(ry0 + b.y0 * ds);
        lb.x1 = static_cast<float>(rx0 + b.x1 * ds);
        lb.y1 = static_cast<float>(ry0 + b.y1 * ds);
        lb.angle = 0.f;
        const float h_ds = static_cast<float>(b.y1 - b.y0);
        const float w_ds = static_cast<float>(b.x1 - b.x0);
        if (table_mode) {
            lb.role = "text";
        } else if (b.y0 < H * 0.06f && w_ds < W * 0.45f) {
            lb.role = "header";
        } else if (b.y1 > H * 0.93f && w_ds < W * 0.12f) {
            lb.role = "pagenum";
        } else if (h_ds > 1.55f * med_h && w_ds < W * 0.7f) {
            lb.role = "heading";
        } else {
            lb.role = "text";
        }
        result.push_back(std::move(lb));
    }
    return result;
}

}  // namespace

std::vector<LineBox> detect_text_lines(const GrayImage& img, int page_idx, const std::string& page_id) {
    // Keep effective detection width near ~900-1400 px for huge >=3200 px archival scans
    // while preserving exact ds=2 behavior on standard scans (<3200 px).
    const int ds = (img.w < 1000) ? 1 : ((img.w >= 3200) ? std::max(2, (img.w + 400) / 1100) : 2);
    return detect_lines_impl(img, 0, 0, img.w, img.h, ds, 4.2f, false, page_idx, page_id);
}

std::vector<LineBox> detect_text_lines_table_roi(const GrayImage& img, const LineBox& roi,
                                                 int page_idx, const std::string& page_id) {
    const int rx0 = std::max(0, static_cast<int>(std::floor(roi.x0)) - 6);
    const int ry0 = std::max(0, static_cast<int>(std::floor(roi.y0)) - 6);
    const int rx1 = std::min(img.w, static_cast<int>(std::ceil(roi.x1)) + 6);
    const int ry1 = std::min(img.h, static_cast<int>(std::ceil(roi.y1)) + 6);
    const int tds = (img.w < 1800) ? 1 : std::max(1, img.w / 1400);
    return detect_lines_impl(img, rx0, ry0, rx1, ry1, tds, 1.28f, true, page_idx, page_id);
}

}  // namespace binnocr
