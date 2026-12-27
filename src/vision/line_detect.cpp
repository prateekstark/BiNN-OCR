#include "vision/line_detect.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <png.h>
#ifdef BINNOCR_JPEG
#include <csetjmp>
#include <cstdio>
#include <jpeglib.h>
#endif

#include "core/parallel.h"

namespace binnocr {

namespace {

bool load_pgm(const std::string& path, GrayImage& out, std::string* err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { if (err) *err = "cannot open " + path; return false; }
    std::string magic;
    f >> magic;
    if (magic != "P5" && magic != "P6") { if (err) *err = "not a P5 or P6 file"; return false; }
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
    if (magic == "P5") {
        f.read(reinterpret_cast<char*>(out.px.data()), static_cast<std::streamsize>(out.px.size()));
        return static_cast<bool>(f);
    }
    std::vector<uint8_t> rgb(out.px.size() * 3);
    f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    for (size_t i = 0; i < out.px.size(); ++i) out.px[i] = static_cast<uint8_t>((77 * rgb[3 * i] + 151 * rgb[3 * i + 1] + 28 * rgb[3 * i + 2] + 128) >> 8);
    return static_cast<bool>(f);
}

// EXIF orientation (1 to 8) from a TIFF block, 1 when absent.
int exif_orientation(const unsigned char* t, unsigned len) {
    if (len < 14) return 1;
    const bool le = t[0] == 'I';
    auto u16 = [&](unsigned o) -> unsigned { return o + 2 > len ? 0u : le ? t[o] | t[o + 1] << 8 : t[o] << 8 | t[o + 1]; };
    auto u32 = [&](unsigned o) -> unsigned { return o + 4 > len ? 0u : le ? u16(o) | u16(o + 2) << 16 : u16(o) << 16 | u16(o + 2); };
    const unsigned ifd = u32(4);
    if (ifd > len) return 1;
    const unsigned count = std::min(u16(ifd), 64u);
    for (unsigned i = 0; i < count; ++i) {
        const unsigned e = ifd + 2 + 12 * i;
        if (e + 12 > len) break;
        if (u16(e) == 0x0112) return std::clamp(static_cast<int>(u16(e + 8)), 1, 8);
    }
    return 1;
}

// Turns an image upright by its EXIF tag.
void turn_upright(GrayImage& img, int turn) {
    if (turn == 3 || turn == 4) img = rotate_90(rotate_90(img, true), true);
    else if (turn == 6 || turn == 5) img = rotate_90(img, true);
    else if (turn == 8 || turn == 7) img = rotate_90(img, false);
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
    int turn = 1;
#ifdef PNG_eXIf_SUPPORTED
    png_read_end(png, info);  // the tag may follow the picture
    png_uint_32 n = 0;
    png_bytep exif = nullptr;
    if (png_get_eXIf_1(png, info, &n, &exif) && exif) turn = exif_orientation(exif, n);
#endif
    png_destroy_read_struct(&png, &info, nullptr);
    std::fclose(fp);
    turn_upright(out, turn);
    return true;
}

#ifdef BINNOCR_JPEG
struct JpegError {
    jpeg_error_mgr base;
    std::jmp_buf jump;
};

bool load_jpeg(const std::string& path, GrayImage& out, std::string* err) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    unsigned char sig[3] = {};
    if (std::fread(sig, 1, 3, fp) != 3 || sig[0] != 0xFF || sig[1] != 0xD8 || sig[2] != 0xFF) { std::fclose(fp); return false; }
    std::rewind(fp);
    jpeg_decompress_struct c{};
    JpegError e{};
    c.err = jpeg_std_error(&e.base);
    e.base.error_exit = [](j_common_ptr p) { std::longjmp(reinterpret_cast<JpegError*>(p->err)->jump, 1); };
    e.base.output_message = [](j_common_ptr) {};
    if (setjmp(e.jump)) {
        jpeg_destroy_decompress(&c);
        std::fclose(fp);
        if (err) *err = "libjpeg decode error";
        return false;
    }
    jpeg_create_decompress(&c);
    jpeg_stdio_src(&c, fp);
    jpeg_save_markers(&c, JPEG_APP0 + 1, 0xFFFF);
    jpeg_read_header(&c, TRUE);
    int turn = 1;
    for (auto* m = c.marker_list; m; m = m->next) if (m->marker == JPEG_APP0 + 1 && turn == 1 && m->data_length > 6 && std::memcmp(m->data, "Exif\0\0", 6) == 0) turn = exif_orientation(m->data + 6, m->data_length - 6);
    c.out_color_space = JCS_GRAYSCALE;
    // Phone photos have far more pixels than the text needs.
    while (std::max(c.image_width, c.image_height) / (c.scale_denom * 2) >= 2400 && c.scale_denom < 8) c.scale_denom *= 2;
    jpeg_start_decompress(&c);
    out.w = static_cast<int>(c.output_width);
    out.h = static_cast<int>(c.output_height);
    out.px.resize(static_cast<size_t>(out.w) * out.h);
    while (c.output_scanline < c.output_height) {
        JSAMPROW row = out.px.data() + static_cast<size_t>(c.output_scanline) * out.w;
        jpeg_read_scanlines(&c, &row, 1);
    }
    jpeg_finish_decompress(&c);
    jpeg_destroy_decompress(&c);
    std::fclose(fp);
    turn_upright(out, turn);
    return true;
}
#endif

float median_f(std::vector<float> v) {
    if (v.empty()) return 0.f;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

}  // namespace

bool load_gray_image(const std::string& path, GrayImage& out, std::string* err) {
    if (path.size() >= 4 && (path.substr(path.size() - 4) == ".pgm" || path.substr(path.size() - 4) == ".ppm")) return load_pgm(path, out, err);
    if (load_png(path, out, err)) return true;
#ifdef BINNOCR_JPEG
    if (load_jpeg(path, out, err)) return true;
#endif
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
    if (box.slope != 0.f || box.curve != 0.f) {
        // Follow the baseline: every column is shifted by its offset from the reference line.
        for (int x = 0; x < crop.w; ++x) {
            const float u = static_cast<float>(x0 + x) - box.xref;
            const float dy = box.slope * u + box.curve * u * u;
            const int di = static_cast<int>(std::floor(dy));
            const float f = dy - static_cast<float>(di);
            for (int y = 0; y < crop.h; ++y) {
                const int a = std::clamp(y0 + y + di, 0, img.h - 1), b = std::min(a + 1, img.h - 1);
                const float v = (1.f - f) * img.px[static_cast<size_t>(a) * img.w + x0 + x] + f * img.px[static_cast<size_t>(b) * img.w + x0 + x];
                crop.px[static_cast<size_t>(y) * crop.w + x] = static_cast<uint8_t>(v + 0.5f);
            }
        }
    } else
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
                    row[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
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
                v = static_cast<uint8_t>(u <= 0.f ? 0 : (u >= 255.f ? 255 : static_cast<int>(u + 0.5f)));
            }
        }
        // Trim vertical whitespace caused by tall left-margin checkmarks/annotations:
        // measure row ink over the middle 70% of line width so margin marks cannot vertically squish text.
        if (!box.whole && crop.w >= 4 * crop.h && crop.h >= 16) {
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

namespace {

// One output row of a bilinear rotation about (cx, cy); pixels that map outside the page keep their value.
void rotate_span(const GrayImage& img, int y, int x_beg, int x_end, float cs, float sn, float cx, float cy, uint8_t* out) {
    const float dy = y - cy;
    for (int x = x_beg; x < x_end; ++x) {
        const float dx = x - cx;
        const float sx = dx * cs - dy * sn + cx;
        const float sy = dx * sn + dy * cs + cy;
        const int x0 = static_cast<int>(std::floor(sx));
        const int y0 = static_cast<int>(std::floor(sy));
        if (x0 < 0 || y0 < 0 || x0 + 1 >= img.w || y0 + 1 >= img.h) continue;
        const float wx = sx - x0, wy = sy - y0;
        const uint8_t* p = img.px.data() + static_cast<size_t>(y0) * img.w + x0;
        const float v = (1 - wy) * ((1 - wx) * p[0] + wx * p[1]) + wy * ((1 - wx) * p[img.w] + wx * p[img.w + 1]);
        out[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
    }
}

#if defined(__x86_64__)
// Same operations in the same order as rotate_span, eight pixels at a time. No FMA, so results are identical.
__attribute__((target("avx2"))) int rotate_row_avx2(const GrayImage& img, int y, float cs, float sn, float cx, float cy, uint8_t* out) {
    const float dy = y - cy;
    const __m256 vcs = _mm256_set1_ps(cs), vsn = _mm256_set1_ps(sn), vcx = _mm256_set1_ps(cx), vcy = _mm256_set1_ps(cy);
    const __m256 dysn = _mm256_set1_ps(dy * sn), dycs = _mm256_set1_ps(dy * cs), one = _mm256_set1_ps(1.f), half = _mm256_set1_ps(0.5f);
    const __m256i step = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), byte = _mm256_set1_epi32(255), zero = _mm256_setzero_si256();
    const __m256i vw = _mm256_set1_epi32(img.w), wm1 = _mm256_set1_epi32(img.w - 1), hm1 = _mm256_set1_epi32(img.h - 1);
    const long long last = static_cast<long long>(img.px.size()) - 4;  // a gather reads four bytes
    int x = 0;
    for (; x + 8 <= img.w; x += 8) {
        const __m256 dx = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_set1_epi32(x), step)), vcx);
        const __m256 sx = _mm256_add_ps(_mm256_sub_ps(_mm256_mul_ps(dx, vcs), dysn), vcx);
        const __m256 sy = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, vsn), dycs), vcy);
        const __m256 fx = _mm256_floor_ps(sx), fy = _mm256_floor_ps(sy);
        const __m256i x0 = _mm256_cvttps_epi32(fx), y0 = _mm256_cvttps_epi32(fy);
        const __m256i outside = _mm256_or_si256(_mm256_or_si256(_mm256_cmpgt_epi32(zero, x0), _mm256_cmpgt_epi32(zero, y0)),
            _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_add_epi32(x0, _mm256_set1_epi32(1)), wm1), _mm256_cmpgt_epi32(_mm256_add_epi32(y0, _mm256_set1_epi32(1)), hm1)));
        const int out_bits = _mm256_movemask_ps(_mm256_castsi256_ps(outside));
        if (out_bits == 255) continue;
        const __m256i i0 = _mm256_add_epi32(_mm256_mullo_epi32(y0, vw), x0);
        alignas(32) int idx[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(idx), i0);
        if (out_bits || static_cast<long long>(*std::max_element(idx, idx + 8)) + img.w > last) {
            rotate_span(img, y, x, x + 8, cs, sn, cx, cy, out);
            continue;
        }
        const __m256i top = _mm256_i32gather_epi32(reinterpret_cast<const int*>(img.px.data()), i0, 1);
        const __m256i bot = _mm256_i32gather_epi32(reinterpret_cast<const int*>(img.px.data() + img.w), i0, 1);
        auto px = [&](__m256i v) __attribute__((target("avx2"))) { return _mm256_cvtepi32_ps(_mm256_and_si256(v, byte)); };
        const __m256 wx = _mm256_sub_ps(sx, fx), wy = _mm256_sub_ps(sy, fy);
        const __m256 ux = _mm256_sub_ps(one, wx), uy = _mm256_sub_ps(one, wy);
        const __m256 a = _mm256_add_ps(_mm256_mul_ps(ux, px(top)), _mm256_mul_ps(wx, px(_mm256_srli_epi32(top, 8))));
        const __m256 b = _mm256_add_ps(_mm256_mul_ps(ux, px(bot)), _mm256_mul_ps(wx, px(_mm256_srli_epi32(bot, 8))));
        const __m256 v = _mm256_add_ps(_mm256_mul_ps(uy, a), _mm256_mul_ps(wy, b));
        const __m256i q = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(_mm256_add_ps(v, half)), zero), byte);
        const __m128i w16 = _mm_packus_epi32(_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + x), _mm_packus_epi16(w16, w16));
    }
    return x;
}
#endif

void rotate_row(const GrayImage& img, int y, float cs, float sn, float cx, float cy, uint8_t* out) {
    int x = 0;
#if defined(__x86_64__)
    static const bool avx2 = __builtin_cpu_supports("avx2");
    if (avx2) x = rotate_row_avx2(img, y, cs, sn, cx, cy, out);
#endif
    rotate_span(img, y, x, img.w, cs, sn, cx, cy, out);
}

}  // namespace

float deskew_image(GrayImage& img, int threads, float max_deg) {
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
    const int most = static_cast<int>(max_deg * 4.f);
    double near_score = 1.0;  // the best up to 3.5 deg
    for (int step_q = 0; step_q <= 2 * most; ++step_q) {
        const int deg_q = step_q <= 28 ? step_q - 14 : step_q <= most + 14 ? step_q - 14 : most - step_q;  // the small angles first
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
        if (std::abs(deg_q) <= 14) near_score = std::max(near_score, score);
        else if (score < 1.25 * near_score) continue;
        if (score > best_score) { best_score = score; best_deg = deg; }
    }
    if (std::abs(best_deg) < 0.25f) return 0.f;

    // Rotate image by -best_deg around center (white background = 255)
    const float rad = best_deg * 3.14159265f / 180.f;
    const float cs = std::cos(rad), sn = std::sin(rad);
    const float cx = 0.5f * img.w, cy = 0.5f * img.h;
    std::vector<uint8_t> dst(img.px.size(), 255);
    parallel_ranges(img.h, threads, [&](int y_beg, int y_end) {
        for (int y = y_beg; y < y_end; ++y) rotate_row(img, y, cs, sn, cx, cy, dst.data() + static_cast<size_t>(y) * img.w);
    });
    img.px.swap(dst);
    return rad;
}

namespace {

std::vector<LineBox> detect_lines_impl(const GrayImage& img, int rx0, int ry0, int rx1, int ry1,
                                       int ds, float max_merge_mult, bool table_mode,
                                       int page_idx, const std::string& page_id, float letter = 0.f) {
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
    float med_h = std::max(6.f, median_f(hs));
    if (letter > 0.f) med_h = std::clamp(med_h, 0.8f * letter / static_cast<float>(ds), 1.7f * letter / static_cast<float>(ds));  // tight lines stick together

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

namespace {
struct Comp { int x0, y0, x1, y1, area; float cx() const { return 0.5f * static_cast<float>(x0 + x1); } int w() const { return x1 - x0; } int h() const { return y1 - y0; } };

// Ink components of the locally thresholded page (x1, y1 exclusive).
std::vector<Comp> ink_components(const GrayImage& img) {
    const int W = img.w, H = img.h, r = std::max(12, std::min(W, H) / 60);
    std::vector<uint32_t> integ(static_cast<size_t>(W + 1) * (H + 1), 0);
    for (int y = 0; y < H; ++y) {
        uint32_t run = 0;
        for (int x = 0; x < W; ++x) {
            run += img.px[static_cast<size_t>(y) * W + x];
            integ[static_cast<size_t>(y + 1) * (W + 1) + x + 1] = integ[static_cast<size_t>(y) * (W + 1) + x + 1] + run;
        }
    }
    struct Run { int x0, x1, id; };
    std::vector<int> parent;
    std::vector<Comp> box;
    auto find = [&](int a) { while (parent[a] != a) a = parent[a] = parent[parent[a]]; return a; };
    std::vector<Run> prev, cur;
    for (int y = 0; y < H; ++y) {
        cur.clear();
        const int ya = std::max(0, y - r), yb = std::min(H, y + r + 1);
        const uint32_t* A = integ.data() + static_cast<size_t>(ya) * (W + 1);
        const uint32_t* B = integ.data() + static_cast<size_t>(yb) * (W + 1);
        const uint8_t* row = img.px.data() + static_cast<size_t>(y) * W;
        size_t p = 0;
        for (int x = 0; x < W;) {
            auto ink = [&](int q) {
                const int xa = std::max(0, q - r), xb = std::min(W, q + r + 1);
                const float mean = static_cast<float>(B[xb] - B[xa] - A[xb] + A[xa]) / static_cast<float>((xb - xa) * (yb - ya));
                return static_cast<float>(row[q]) < mean - std::max(14.f, 0.16f * mean);
            };
            if (!ink(x)) { ++x; continue; }
            const int s = x;
            while (x < W && ink(x)) ++x;
            int id = -1;
            while (p < prev.size() && prev[p].x1 < s) ++p;
            for (size_t q = p; q < prev.size() && prev[q].x0 <= x; ++q) {
                const int o = find(prev[q].id);
                if (id < 0) id = o;
                else if (o != id) {
                    parent[o] = id;
                    Comp &a = box[id], &b = box[o];
                    a.x0 = std::min(a.x0, b.x0); a.y0 = std::min(a.y0, b.y0); a.x1 = std::max(a.x1, b.x1); a.y1 = std::max(a.y1, b.y1); a.area += b.area;
                }
            }
            if (id < 0) { id = static_cast<int>(parent.size()); parent.push_back(id); box.push_back({s, y, x, y + 1, 0}); }
            Comp& c = box[id];
            c.x0 = std::min(c.x0, s); c.x1 = std::max(c.x1, x); c.y1 = y + 1; c.area += x - s;
            cur.push_back({s, x, id});
        }
        prev.swap(cur);
    }
    std::vector<Comp> out;
    for (size_t i = 0; i < parent.size(); ++i) if (parent[i] == static_cast<int>(i) && box[i].area >= 4) out.push_back(box[i]);
    return out;
}

std::vector<LineBox> printed_lines(const GrayImage& img, int page_idx, const std::string& page_id, size_t least, int tall) {  // least: components a page must have; tall: smallest height that counts
    std::vector<LineBox> out;
    if (img.w < 60 || img.h < 60) return out;
    auto comps = ink_components(img);
    if (tall) std::erase_if(comps, [&](const Comp& c) { return c.h() < tall; });
    std::vector<float> hs;
    for (const auto& c : comps) if (c.h() >= 5 && c.w() >= 2 && c.h() < img.h / (tall ? 6 : 15) && c.w() < 8 * c.h()) hs.push_back(static_cast<float>(c.h()));
    if (hs.size() < least) return out;
    const float hm = median_f(hs);  // close to the x-height

    // Two passes: body text, then display sizes made of components too large for the first.
    std::vector<char> used(comps.size(), 0);
    struct Ln { std::vector<int> c; float a = 0, b = 0, q = 0, xr = 0, x0 = 0, x1 = 0, sz = 0; float at(float x) const { const float u = x - xr; return a + b * u + q * u * u; } };
    std::vector<Ln> lines;
    for (int pass = 0; pass < 2; ++pass) {
        const float S = pass == 0 ? hm : 3.f * hm;
        std::vector<int> id;
        for (size_t i = 0; i < comps.size(); ++i) {
            const auto& c = comps[i];
            if (used[i]) continue;
            const float h = static_cast<float>(c.h()), w = static_cast<float>(c.w());
            if (h < 0.45f * S || h > 3.1f * S || w > 14.f * S || (w > 6.f * h && h < 0.6f * S) || c.area < 0.06f * h * w) continue;
            id.push_back(static_cast<int>(i));
        }
        std::sort(id.begin(), id.end(), [&](int a, int b) { return comps[a].x0 < comps[b].x0; });
        const size_t n = id.size();
        std::vector<int> right(n, -1), left(n, -1);
        std::vector<float> lg(n, 1e9f);
        const float reach = 1.7f * S;
        for (size_t i = 0; i < n; ++i) {
            const auto& a = comps[id[i]];
            float best = 1e9f;
            for (size_t j = i + 1; j < n; ++j) {
                const auto& b = comps[id[j]];
                if (static_cast<float>(b.x0 - a.x1) > reach && b.x0 > a.x0 + 14.f * S + reach) break;
                if (b.x0 > a.x1 + reach || b.cx() <= a.cx()) continue;
                const float ov = static_cast<float>(std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
                const float mh = static_cast<float>(std::min(a.h(), b.h()));
                if (ov < 0.5f * mh) continue;
                // Prefer the neighbour with the same bottom or the same middle: skips over ascenders of the next line.
                const float gap = std::max(0.f, static_cast<float>(b.x0 - a.x1));
                const float mis = std::min(std::abs(static_cast<float>(a.y1 - b.y1)), 0.5f * std::abs(static_cast<float>(a.y0 + a.y1 - b.y0 - b.y1)));
                const float cost = gap + 0.8f * mis;
                if (cost < best) { best = cost; right[i] = static_cast<int>(j); }
            }
            if (right[i] >= 0 && best < lg[static_cast<size_t>(right[i])]) { lg[static_cast<size_t>(right[i])] = best; left[static_cast<size_t>(right[i])] = static_cast<int>(i); }
        }
        std::vector<Ln> frag;
        for (size_t i = 0; i < n; ++i) {
            if (left[i] >= 0) continue;
            Ln l;
            int k = static_cast<int>(i);
            while (true) {
                l.c.push_back(id[static_cast<size_t>(k)]);
                const int r = right[static_cast<size_t>(k)];
                if (r < 0 || left[static_cast<size_t>(r)] != k) break;
                k = r;
            }
            frag.push_back(std::move(l));
        }
        auto fit = [&](Ln& l) {
            // Bottoms of the components are the baseline, except for descenders: fit, drop low outliers, refit.
            l.x0 = 1e9f; l.x1 = -1e9f;
            for (int c : l.c) { l.x0 = std::min(l.x0, static_cast<float>(comps[c].x0)); l.x1 = std::max(l.x1, static_cast<float>(comps[c].x1)); }
            l.xr = 0.5f * (l.x0 + l.x1);
            std::vector<std::pair<float, float>> p;
            for (int c : l.c) p.push_back({comps[c].cx() - l.xr, static_cast<float>(comps[c].y1)});
            std::vector<float> ys;
            for (auto& [x, y] : p) ys.push_back(y);
            l.a = median_f(ys); l.b = 0.f; l.q = 0.f;
            for (int it = 0; it < 4 && p.size() >= 4 && l.x1 - l.x0 > 5.f * S; ++it) {
                const bool quad = it >= 2 && p.size() >= 14 && l.x1 - l.x0 > 18.f * S;
                const float tol = (it == 0 ? 0.9f : 0.35f) * S, scale = 0.5f * (l.x1 - l.x0);
                double m[3][4] = {};
                int cnt = 0;
                for (auto& [x, y] : p) {
                    if (std::abs(y - (l.a + l.b * x + l.q * x * x)) > tol) continue;
                    const double u = x / scale, f[3] = {1, u, u * u};
                    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) m[r][c] += f[r] * f[c]; m[r][3] += f[r] * y; }
                    ++cnt;
                }
                if (cnt < 4) break;
                const int d = quad ? 3 : 2;
                for (int r = 0; r < d; ++r) m[r][r] += 1e-3 * cnt;
                double v[3] = {};
                for (int c = 0; c < d; ++c)
                    for (int r = c + 1; r < d; ++r) { const double f = m[r][c] / m[c][c]; for (int k = c; k < 4; ++k) if (k < d || k == 3) m[r][k] -= f * m[c][k]; }
                for (int r = d; r-- > 0;) { double t = m[r][3]; for (int k = r + 1; k < d; ++k) t -= m[r][k] * v[k]; v[r] = t / m[r][r]; }
                const float nb = static_cast<float>(v[1]) / scale, nq = static_cast<float>(v[2]) / (scale * scale);
                if (std::abs(nb) > 0.12f || std::abs(nq) * scale * scale > 2.5f * S) break;
                l.a = static_cast<float>(v[0]); l.b = nb; l.q = nq;
            }
        };
        for (auto& f : frag) fit(f);
        // Join fragments that continue each other within a word space.
        std::sort(frag.begin(), frag.end(), [](const Ln& a, const Ln& b) { return a.c.size() > b.c.size(); });
        std::vector<char> dead(frag.size(), 0);
        for (bool more = true; more;) {
            more = false;
            for (size_t i = 0; i < frag.size(); ++i) {
                if (dead[i]) continue;
                for (size_t j = 0; j < frag.size(); ++j) {
                    if (i == j || dead[j] || dead[i] || frag[j].c.size() > frag[i].c.size()) continue;
                    Ln &A = frag[i], &B = frag[j];
                    const float gap = std::max(B.x0 - A.x1, A.x0 - B.x1);
                    if (gap > reach) continue;
                    const float mid = std::clamp(0.5f * (B.x0 + B.x1), A.x0, A.x1);
                    const float x = gap > 0 ? (B.x0 > A.x1 ? 0.5f * (A.x1 + B.x0) : 0.5f * (A.x0 + B.x1)) : mid;
                    float top = 1e9f, bot = -1e9f;
                    for (int c : B.c) { top = std::min(top, static_cast<float>(comps[c].y0)); bot = std::max(bot, static_cast<float>(comps[c].y1)); }
                    const float ya = A.at(x), dy = B.at(x) - ya;
                    // Same baseline, or a small piece lying inside the letter band.
                    const bool same = std::abs(dy) < 0.4f * S;
                    const bool in_band = B.c.size() <= 3 && B.x1 - B.x0 < 3.f * S && bot < ya + 0.55f * S && top > ya - 1.9f * S && dy < 0.55f * S && dy > -1.2f * S;
                    if (!same && !in_band) continue;
                    if (gap < -0.8f * S && B.c.size() > 3 && !same) continue;
                    A.c.insert(A.c.end(), B.c.begin(), B.c.end());
                    dead[j] = 1;
                    fit(A);
                    more = true;
                }
            }
        }
        std::vector<Ln> row;
        for (size_t i = 0; i < frag.size(); ++i) if (!dead[i]) row.push_back(std::move(frag[i])), row.back().sz = S;
        // Justified lines have wide word spaces. Unlike a gutter between columns, such a gap is not repeated by the rows
        // above and below.
        {
            std::vector<char> gone(row.size(), 0);
            auto by_x = [](const Ln& a, const Ln& b) { return a.x0 < b.x0; };
            std::sort(row.begin(), row.end(), by_x);
            auto is_word_space = [&](const Ln& A, const Ln& B) {
                const float xm = 0.5f * (A.x1 + B.x0), y0 = A.at(A.x1);
                std::vector<std::pair<float, int>> rows;  // distance, 1 = text at the gap, 0 = text on both sides only
                for (size_t k = 0; k < row.size(); ++k) {
                    const Ln& l = row[k];
                    if (gone[k] || &l == &A || &l == &B || l.x1 - l.x0 < 3.f * l.sz) continue;
                    const float y = l.at(std::clamp(xm, l.x0, l.x1)) - y0;
                    if (std::abs(y) < 0.8f * A.sz || std::abs(y) > 14.f * A.sz) continue;
                    const int side = l.x0 < A.x1 && l.x1 > B.x0 ? 3 : l.x1 <= B.x0 ? 1 : 2;
                    bool found = false;
                    for (auto& [d, s] : rows) if (std::abs(d - y) < 0.6f * A.sz) { s |= side == 3 ? 7 : side; found = true; break; }
                    if (!found) rows.push_back({y, side == 3 ? 7 : side});
                }
                int text = 0, gap = 0;
                for (const auto& [d, s] : rows) text += s == 7, gap += s == 3;
                return text >= 2 && text >= 3 * gap;
            };
            for (size_t i = 0; i < row.size(); ++i) {
                if (gone[i]) continue;
                for (bool more = true; more;) {
                    more = false;
                    size_t next = row.size();
                    for (size_t j = 0; j < row.size(); ++j) {
                        if (j == i || gone[j] || row[j].sz != row[i].sz) continue;
                        const Ln &A = row[i], &B = row[j];
                        const float gap = B.x0 - A.x1;
                        if (gap < 0.f || gap > 5.f * A.sz || std::abs(B.at(B.x0) - A.at(A.x1)) > 0.4f * A.sz) continue;
                        if (next == row.size() || B.x0 < row[next].x0) next = j;
                    }
                    if (next == row.size() || !is_word_space(row[i], row[next])) continue;
                    Ln &A = row[i], &B = row[next];
                    A.c.insert(A.c.end(), B.c.begin(), B.c.end());
                    fit(A);
                    gone[next] = 1;
                    more = true;
                }
            }
            std::vector<Ln> keep;
            for (size_t i = 0; i < row.size(); ++i) if (!gone[i]) keep.push_back(std::move(row[i]));
            row = std::move(keep);
        }
        frag = std::move(row);
        dead.assign(frag.size(), 0);
        for (size_t i = 0; i < frag.size(); ++i) {
            if (dead[i]) continue;
            if (frag[i].c.size() < 2 && frag[i].x1 - frag[i].x0 < 1.6f * S && pass == 1) continue;
            for (int c : frag[i].c) used[static_cast<size_t>(c)] = 1;
            frag[i].sz = S;
            lines.push_back(std::move(frag[i]));
        }
    }
    // Dots, commas, accents and dashes.
    for (size_t i = 0; i < comps.size(); ++i) {
        if (used[i]) continue;
        const auto& c = comps[i];
        if (static_cast<float>(c.h()) > 1.2f * hm || static_cast<float>(c.w()) > 3.f * hm) continue;
        Ln* best = nullptr;
        float bd = 1e9f;
        for (auto& l : lines) {
            if (l.c.size() < 2 || c.cx() < l.x0 - 1.0f * hm || c.cx() > l.x1 + 1.0f * hm) continue;
            const float d = 0.5f * static_cast<float>(c.y0 + c.y1) - l.at(c.cx());
            if (d > 0.45f * l.sz || d < -1.9f * l.sz) continue;
            const float m = std::abs(d + 0.5f * l.sz);
            if (m < bd) { bd = m; best = &l; }
        }
        if (best) { best->x0 = std::min(best->x0, static_cast<float>(c.x0)); best->x1 = std::max(best->x1, static_cast<float>(c.x1)); used[i] = 1; }
    }
    for (auto& l : lines) {
        if (l.c.size() < 2 && l.x1 - l.x0 < 1.2f * hm) {
            // Single glyphs matter when they are numbers or list marks, noise specks do not.
            if (comps[static_cast<size_t>(l.c[0])].h() < 0.8f * hm) continue;
        }
        std::vector<float> up, dn;
        for (int c : l.c) { const float y = l.at(comps[c].cx()); up.push_back(y - static_cast<float>(comps[c].y0)); dn.push_back(static_cast<float>(comps[c].y1) - y); }
        std::sort(up.begin(), up.end());
        std::sort(dn.begin(), dn.end());
        const float top = std::clamp(up[(up.size() - 1) * 97 / 100], 1.0f * l.sz, (tall ? 3.3f : 2.3f) * l.sz), bot = std::clamp(dn[(dn.size() - 1) * 97 / 100], 0.15f * l.sz, 0.75f * l.sz);
        LineBox b;
        b.id = page_id + "_l" + std::to_string(out.size());
        b.page_id = page_id; b.page_idx = page_idx; b.role = l.sz > 1.5f * hm ? "heading" : "text";
        b.x0 = std::max(0.f, l.x0); b.x1 = std::min(static_cast<float>(img.w), l.x1);
        b.y0 = std::max(0.f, l.a - top); b.y1 = std::min(static_cast<float>(img.h), l.a + bot);
        b.xref = l.xr; b.slope = l.b; b.curve = l.q;
        if (b.x1 - b.x0 >= 4.f && b.y1 - b.y0 >= 5.f) out.push_back(std::move(b));
    }
    std::sort(out.begin(), out.end(), [](const LineBox& a, const LineBox& b) { return a.y0 < b.y0; });
    return out;
}
}  // namespace

std::vector<LineBox> detect_printed_lines(const GrayImage& img, int page_idx, const std::string& page_id) { return printed_lines(img, page_idx, page_id, 20, 0); }

void gather_signs(const GrayImage& img, std::vector<LineBox>& lines) {
    if (lines.empty()) return;
    // Usual height of a line, by width: rows of signs are low and mostly short.
    std::vector<std::pair<float, float>> hw;
    float total = 0, half = 0, usual = 0;
    for (const auto& l : lines) hw.emplace_back(l.y1 - l.y0, l.x1 - l.x0), total += l.x1 - l.x0;
    std::sort(hw.begin(), hw.end());
    for (const auto& [h, w] : hw) if (half += w; half * 2.f >= total) { usual = h; break; }
    const std::vector<Comp> comps = ink_components(img);
    // A low box is a row of signs, unless it is packed like small print.
    std::vector<char> body(lines.size(), 1);
    for (size_t i = 0; i < lines.size(); ++i) {
        const LineBox& l = lines[i];
        const float h = l.y1 - l.y0, w = l.x1 - l.x0;
        if (h >= 0.6f * usual) continue;
        float inked = 0;
        for (const Comp& c : comps) {
            const float cy = 0.5f * static_cast<float>(c.y0 + c.y1);
            if (c.cx() > l.x0 && c.cx() < l.x1 && cy > l.y0 && cy < l.y1) inked += static_cast<float>(c.w());
        }
        body[i] = w > 5.f * h && inked > 0.65f * w;
    }
    std::vector<float> up(lines.size(), 0.f), down(lines.size(), 0.f);
    for (const Comp& c : comps) {
        if (c.h() < 2 || c.w() < 2) continue;
        size_t best = lines.size();
        float nearest = 1e9f, over = 0, under = 0;
        for (size_t i = 0; i < lines.size(); ++i) {
            const LineBox& l = lines[i];
            const float h = l.y1 - l.y0;
            if (!body[i] || c.cx() < l.x0 - 0.3f * h || c.cx() > l.x1 + 0.3f * h) continue;
            const float u = c.cx() - l.xref, dy = l.slope * u + l.curve * u * u;
            const float y0 = static_cast<float>(c.y0) - dy, y1 = static_cast<float>(c.y1) - dy;
            const float gap = std::max({0.f, l.y0 - y1, y0 - l.y1});  // 0: it touches the line
            const float share = std::max(0.f, std::min(y1, l.y1) - std::max(y0, l.y0)) / static_cast<float>(c.h());
            const float far = gap > 0.f ? gap : -share * h;
            if (far < nearest) nearest = far, best = i, over = l.y0 - y0, under = y1 - l.y1;
        }
        if (best == lines.size()) continue;
        const float h = lines[best].y1 - lines[best].y0;
        if (nearest > 0.25f * h || static_cast<float>(c.h()) > 1.8f * h) continue;
        if (over > 0.f && over < 0.7f * h) up[best] = std::max(up[best], over);
        if (under > 0.f && under < 0.9f * h) down[best] = std::max(down[best], under);
    }
    std::vector<LineBox> out;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (!body[i]) continue;
        lines[i].y0 = std::max(0.f, lines[i].y0 - up[i]), lines[i].y1 = std::min(static_cast<float>(img.h), lines[i].y1 + down[i]);
        lines[i].whole = true, lines[i].grown_up = up[i], lines[i].grown_down = down[i];
        out.push_back(lines[i]);
    }
    const size_t kept = out.size();
    for (size_t i = 0; i < lines.size(); ++i) {
        if (body[i]) continue;
        const LineBox& s = lines[i];
        const bool taken = std::any_of(out.begin(), out.begin() + static_cast<long>(kept), [&](const LineBox& l) {
            const float u = 0.5f * (s.x0 + s.x1) - l.xref, dy = l.slope * u + l.curve * u * u;
            const float in = std::max(0.f, std::min(s.x1, l.x1 + 0.3f * usual) - std::max(s.x0, l.x0 - 0.3f * usual)) * std::max(0.f, std::min(s.y1, l.y1 + dy) - std::max(s.y0, l.y0 + dy));
            return in > 0.5f * (s.x1 - s.x0) * (s.y1 - s.y0);
        });
        if (!taken) out.push_back(s);
    }
    std::stable_sort(out.begin(), out.end(), [](const LineBox& a, const LineBox& b) { return a.y0 < b.y0; });
    lines = std::move(out);
}

std::vector<LineBox> detect_headlines(const GrayImage& img, const std::vector<LineBox>& lines, int page_idx, const std::string& page_id) {
    constexpr int k = 4;
    std::vector<LineBox> out;
    if (lines.size() < 8 || img.w < 100 * k || img.h < 100 * k) return out;
    std::vector<float> hs;
    for (const auto& l : lines) hs.push_back(l.y1 - l.y0);
    const float usual = median_f(hs);
    GrayImage small;
    small.w = img.w / k, small.h = img.h / k;
    small.px.resize(static_cast<size_t>(small.w) * small.h);
    for (int y = 0; y < small.h; ++y)
        for (int x = 0; x < small.w; ++x) {
            int sum = 0;
            for (int j = 0; j < k; ++j) for (int i = 0; i < k; ++i) sum += img.px[static_cast<size_t>(y * k + j) * img.w + static_cast<size_t>(x * k + i)];
            small.px[static_cast<size_t>(y) * small.w + x] = static_cast<uint8_t>(sum / (k * k));
        }
    for (auto b : printed_lines(small, page_idx, page_id + "_h", 3, std::max(6, static_cast<int>(1.4f * usual / k)))) {
        b.x0 *= k, b.x1 *= k, b.y0 *= k, b.y1 *= k, b.xref *= k, b.curve /= k;
        const float h = b.y1 - b.y0;
        if (h < 2.f * usual || b.x1 - b.x0 < 1.5f * h) continue;
        const bool known = std::any_of(lines.begin(), lines.end(), [&](const LineBox& l) {
            return l.y1 - l.y0 > 0.6f * h && std::min(l.x1, b.x1) - std::max(l.x0, b.x0) > 0.6f * (b.x1 - b.x0) && std::min(l.y1, b.y1) - std::max(l.y0, b.y0) > 0.5f * h;
        });
        if (known) continue;
        b.role = "heading";
        out.push_back(std::move(b));
    }
    return out;
}

std::vector<LineBox> detect_text_lines(const GrayImage& img, int page_idx, const std::string& page_id, float letter) {
    if (letter > 0.f) return detect_lines_impl(img, 0, 0, img.w, img.h, std::max(1, static_cast<int>(letter / 14.f)), 4.2f, false, page_idx, page_id, letter);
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
