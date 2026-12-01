#include "vision/page_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "core/kernels.h"
#include "core/model_file.h"

namespace binnocr {

namespace {

int json_int_p(std::string_view s, std::string_view key, int def = 0) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return def;
    return std::atoi(std::string(s.substr(p + pat.size(), 16)).c_str());
}

std::vector<float> copy_f32_p(const ModelFile& mf, const std::string& name) {
    const auto& tv = mf.require(name, DType::F32);
    std::vector<float> v(tv.numel());
    std::memcpy(v.data(), tv.data, v.size() * sizeof(float));
    return v;
}

struct BiBlock2d {
    int ic = 0, oc = 0, stride = 1;
    BytePanels panels;
    std::vector<float> w_sum, scale, bias, prelu;

    void load(const ModelFile& mf, const std::string& p, int in_c, int out_c, int st) {
        ic = in_c; oc = out_c; stride = st;
        const auto& tv = mf.require(p + ".w", DType::BIT1);
        const int m = static_cast<int>(tv.shape[0]);
        const int n = static_cast<int>(tv.shape[1]);
        const size_t row_bytes = (static_cast<size_t>(n) + 7) / 8;
        std::vector<int8_t> unpacked(static_cast<size_t>(m) * n);
        w_sum.assign(m, 0.f);
        for (int o = 0; o < m; ++o) {
            const uint8_t* row = tv.data + o * row_bytes;
            int sum = 0;
            for (int i = 0; i < n; ++i) {
                int8_t val = (row[i >> 3] & (1u << (i & 7))) ? 1 : -1;
                unpacked[static_cast<size_t>(o) * n + i] = val;
                sum += val;
            }
            w_sum[o] = static_cast<float>(sum);
        }
        panels = pack_bytes(unpacked.data(), m, n);
        scale = copy_f32_p(mf, p + ".scale");
        bias = copy_f32_p(mf, p + ".bias");
        prelu = copy_f32_p(mf, p + ".prelu");
    }

    // x: NCHW [ic, H, W] -> y: NCHW [oc, H/stride, W/stride]
    void run(const float* x, int H, int W, std::vector<float>& y) const {
        const int OH = H / stride, OW = W / stride;
        const int P = OH * OW;
        const int K = ic * 9;
        const size_t bstride = byte_stride(K);

        std::vector<uint8_t> qx(static_cast<size_t>(P) * bstride, 0);
        std::vector<float> xmins(P), scales(P);
        std::vector<float> patch(K);

        for (int oh = 0; oh < OH; ++oh) {
            const int ih0 = oh * stride - 1;
            for (int ow = 0; ow < OW; ++ow) {
                const int iw0 = ow * stride - 1;
                const int p = oh * OW + ow;
                std::fill(patch.begin(), patch.end(), 0.f);
                for (int c = 0; c < ic; ++c) {
                    const float* xc = x + static_cast<size_t>(c) * H * W;
                    float* dc = patch.data() + c * 9;
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = ih0 + kh;
                        if (ih < 0 || ih >= H) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            const int iw = iw0 + kw;
                            if (iw >= 0 && iw < W) dc[kh * 3 + kw] = xc[ih * W + iw];
                        }
                    }
                }
                float lo = patch[0], hi = patch[0];
                for (int i = 1; i < K; ++i) {
                    if (patch[i] < lo) lo = patch[i];
                    if (patch[i] > hi) hi = patch[i];
                }
                const float rng = std::max(hi - lo, 1e-8f);
                const float s = rng / 255.0f, inv_s = 255.0f / rng;
                xmins[p] = lo; scales[p] = s;
                uint8_t* qp = qx.data() + static_cast<size_t>(p) * bstride;
                for (int i = 0; i < K; ++i) {
                    int q = static_cast<int>(std::lround((patch[i] - lo) * inv_s));
                    qp[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
                }
            }
        }

        std::vector<int32_t> yi(static_cast<size_t>(P) * oc);
        w1a8(panels, qx.data(), bstride, P, yi.data());

        y.resize(static_cast<size_t>(oc) * OH * OW);
        const float inv_area = 1.0f / static_cast<float>(stride * stride);
        for (int c = 0; c < oc; ++c) {
            const int sc = c % ic;
            const float* xc = x + static_cast<size_t>(sc) * H * W;
            const float sc_f = scale[c], bi_f = bias[c], ws_f = w_sum[c], pr = prelu[c];
            float* yc = y.data() + static_cast<size_t>(c) * OH * OW;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    const int p = oh * OW + ow;
                    float h = 0.f;
                    if (stride == 1) {
                        h = xc[oh * W + ow];
                    } else {
                        for (int dh = 0; dh < stride; ++dh)
                            for (int dw = 0; dw < stride; ++dw)
                                h += xc[(oh * stride + dh) * W + (ow * stride + dw)];
                        h *= inv_area;
                    }
                    float v = (xmins[p] * ws_f + scales[p] * static_cast<float>(yi[static_cast<size_t>(p) * oc + c])) * sc_f + bi_f + h;
                    yc[p] = v >= 0.f ? v : v * pr;
                }
            }
        }
    }
};

std::vector<float> upsample_concat(const std::vector<float>& low, int c_low, int hl, int wl,
                                   const std::vector<float>& skip, int c_skip, int hs, int ws) {
    std::vector<float> out(static_cast<size_t>(c_low + c_skip) * hs * ws);
    const float sy = static_cast<float>(hl) / static_cast<float>(hs);
    const float sx = static_cast<float>(wl) / static_cast<float>(ws);
    for (int c = 0; c < c_low; ++c) {
        const float* src = low.data() + static_cast<size_t>(c) * hl * wl;
        float* dst = out.data() + static_cast<size_t>(c) * hs * ws;
        for (int y = 0; y < hs; ++y) {
            const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(hl - 1));
            const int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, hl - 1);
            const float wy = fy - y0;
            for (int x = 0; x < ws; ++x) {
                const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(wl - 1));
                const int x0 = static_cast<int>(fx), x1 = std::min(x0 + 1, wl - 1);
                const float wx = fx - x0;
                dst[y * ws + x] = (1 - wy) * ((1 - wx) * src[y0 * wl + x0] + wx * src[y0 * wl + x1]) +
                                  wy * ((1 - wx) * src[y1 * wl + x0] + wx * src[y1 * wl + x1]);
            }
        }
    }
    std::memcpy(out.data() + static_cast<size_t>(c_low) * hs * ws,
                skip.data(), static_cast<size_t>(c_skip) * hs * ws * sizeof(float));
    return out;
}

}  // namespace

struct PageNet::Impl {
    bool ok = false;
    size_t file_bytes = 0;
    int base = 24, in_w = 512, in_h = 704, n_ch = 3;
    std::vector<float> stem_w, stem_b, stem_prelu;
    BiBlock2d e1[2], e2[2], e3[2], e4[2];
    BiBlock2d u3, u2, u1;
    std::vector<float> head_w, head_b;
};

float PageMasks::box_coverage(int ch, float x0, float y0, float x1, float y1, int img_w, int img_h) const {
    if (ch < 0 || ch >= n_ch || w <= 0 || h <= 0 || img_w <= 0 || img_h <= 0) return 0.f;
    const int mx0 = std::clamp(static_cast<int>(std::floor(x0 * w / img_w)), 0, w - 1);
    const int my0 = std::clamp(static_cast<int>(std::floor(y0 * h / img_h)), 0, h - 1);
    const int mx1 = std::clamp(static_cast<int>(std::ceil(x1 * w / img_w)), mx0 + 1, w);
    const int my1 = std::clamp(static_cast<int>(std::ceil(y1 * h / img_h)), my0 + 1, h);
    const uint8_t* m = masks.data() + static_cast<size_t>(ch) * w * h;
    int hit = 0, tot = (mx1 - mx0) * (my1 - my0);
    for (int y = my0; y < my1; ++y) {
        const uint8_t* row = m + static_cast<size_t>(y) * w;
        for (int x = mx0; x < mx1; ++x) hit += row[x];
    }
    return tot > 0 ? static_cast<float>(hit) / static_cast<float>(tot) : 0.f;
}

PageNet::PageNet() : impl_(std::make_unique<Impl>()) {}
PageNet::~PageNet() = default;
PageNet::PageNet(PageNet&&) noexcept = default;
PageNet& PageNet::operator=(PageNet&&) noexcept = default;

bool PageNet::load(const std::string& model_path, std::string* err) {
    ModelFile mf;
    if (!mf.load_file(model_path, err)) return false;
    try {
        auto im = std::make_unique<Impl>();
        im->file_bytes = mf.file_bytes();
        auto meta = mf.require("meta.json", DType::UTF8).as_utf8();
        im->base = json_int_p(meta, "base", 24);
        im->in_w = json_int_p(meta, "in_w", 512);
        im->in_h = json_int_p(meta, "in_h", 704);
        im->n_ch = json_int_p(meta, "n_ch", 3);
        const int c1 = im->base, c2 = c1 * 2, c3 = c1 * 4, c4 = c1 * 6;

        im->stem_w = copy_f32_p(mf, "stem.w");
        im->stem_b = copy_f32_p(mf, "stem.b");
        im->stem_prelu = copy_f32_p(mf, "stem.prelu");

        im->e1[0].load(mf, "e1.0", c1, c1, 1); im->e1[1].load(mf, "e1.1", c1, c1, 1);
        im->e2[0].load(mf, "e2.0", c1, c2, 2); im->e2[1].load(mf, "e2.1", c2, c2, 1);
        im->e3[0].load(mf, "e3.0", c2, c3, 2); im->e3[1].load(mf, "e3.1", c3, c3, 1);
        im->e4[0].load(mf, "e4.0", c3, c4, 2); im->e4[1].load(mf, "e4.1", c4, c4, 1);

        im->u3.load(mf, "u3", c4 + c3, c3, 1);
        im->u2.load(mf, "u2", c3 + c2, c2, 1);
        im->u1.load(mf, "u1", c2 + c1, c1, 1);

        im->head_w = copy_f32_p(mf, "head.w");
        im->head_b = copy_f32_p(mf, "head.b");
        if (im->n_ch <= 0) im->n_ch = static_cast<int>(im->head_b.size());
        im->ok = true;
        impl_ = std::move(im);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool PageNet::loaded() const { return impl_ && impl_->ok; }
size_t PageNet::model_bytes() const { return impl_->file_bytes; }
int PageNet::num_channels() const { return impl_ ? impl_->n_ch : 0; }

PageMasks PageNet::predict_masks(const GrayImage& img) const {
    PageMasks pm;
    if (!loaded() || img.w < 16 || img.h < 16) return pm;

    const int W = impl_->in_w, H = impl_->in_h;
    const int c1 = impl_->base, c2 = c1 * 2, c3 = c1 * 4, c4 = c1 * 6;
    const int n_ch = impl_->n_ch;

    // 1. Bilinear resize input to (W, H) and normalize 1 - px/255
    std::vector<float> inp(static_cast<size_t>(W) * H);
    const float sx = static_cast<float>(img.w) / static_cast<float>(W);
    const float sy = static_cast<float>(img.h) / static_cast<float>(H);
    for (int y = 0; y < H; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(img.h - 1));
        const int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, img.h - 1);
        const float wy = fy - y0;
        for (int x = 0; x < W; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(img.w - 1));
            const int x0 = static_cast<int>(fx), x1 = std::min(x0 + 1, img.w - 1);
            const float wx = fx - x0;
            float v = (1 - wy) * ((1 - wx) * img.px[y0 * img.w + x0] + wx * img.px[y0 * img.w + x1]) +
                      wy * ((1 - wx) * img.px[y1 * img.w + x0] + wx * img.px[y1 * img.w + x1]);
            inp[y * W + x] = 1.0f - v / 255.0f;
        }
    }

    // 2. Stem: Conv2d(1, c1, 3, stride=2, pad=1) -> [c1, H/2, W/2]
    const int H1 = H / 2, W1 = W / 2;
    std::vector<float> s0(static_cast<size_t>(c1) * H1 * W1);
    for (int oc = 0; oc < c1; ++oc) {
        const float* kw = impl_->stem_w.data() + oc * 9;
        const float b = impl_->stem_b[oc], pr = impl_->stem_prelu[oc];
        float* dst = s0.data() + static_cast<size_t>(oc) * H1 * W1;
        for (int oh = 0; oh < H1; ++oh) {
            const int ih0 = oh * 2 - 1;
            for (int ow = 0; ow < W1; ++ow) {
                const int iw0 = ow * 2 - 1;
                float acc = b;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = ih0 + kh;
                    if (ih < 0 || ih >= H) continue;
                    for (int kwi = 0; kwi < 3; ++kwi) {
                        const int iw = iw0 + kwi;
                        if (iw >= 0 && iw < W) acc += kw[kh * 3 + kwi] * inp[ih * W + iw];
                    }
                }
                dst[oh * W1 + ow] = acc >= 0.f ? acc : acc * pr;
            }
        }
    }

    // 3. Encoder
    std::vector<float> t, s1, s2, s3, s4;
    impl_->e1[0].run(s0.data(), H1, W1, t); impl_->e1[1].run(t.data(), H1, W1, s1);
    impl_->e2[0].run(s1.data(), H1, W1, t); impl_->e2[1].run(t.data(), H1 / 2, W1 / 2, s2);
    impl_->e3[0].run(s2.data(), H1 / 2, W1 / 2, t); impl_->e3[1].run(t.data(), H1 / 4, W1 / 4, s3);
    impl_->e4[0].run(s3.data(), H1 / 4, W1 / 4, t); impl_->e4[1].run(t.data(), H1 / 8, W1 / 8, s4);

    // 4. Decoder
    std::vector<float> d3, d2, d1;
    t = upsample_concat(s4, c4, H1 / 8, W1 / 8, s3, c3, H1 / 4, W1 / 4);
    impl_->u3.run(t.data(), H1 / 4, W1 / 4, d3);
    t = upsample_concat(d3, c3, H1 / 4, W1 / 4, s2, c2, H1 / 2, W1 / 2);
    impl_->u2.run(t.data(), H1 / 2, W1 / 2, d2);
    t = upsample_concat(d2, c2, H1 / 2, W1 / 2, s1, c1, H1, W1);
    impl_->u1.run(t.data(), H1, W1, d1);

    // 5. Multi-output 1x1 head -> n_ch binary masks at (H1, W1)
    const int HW = H1 * W1;
    pm.w = W1; pm.h = H1; pm.n_ch = n_ch;
    pm.masks.assign(static_cast<size_t>(n_ch) * HW, 0);
    for (int k = 0; k < n_ch; ++k) {
        const float b = impl_->head_b[k];
        const float* kw = impl_->head_w.data() + k * c1;
        uint8_t* dst = pm.masks.data() + static_cast<size_t>(k) * HW;
        for (int p = 0; p < HW; ++p) {
            float acc = b;
            for (int c = 0; c < c1; ++c) acc += kw[c] * d1[static_cast<size_t>(c) * HW + p];
            if (acc > 0.0f) dst[p] = 1;
        }
    }
    return pm;
}

std::vector<LineBox> PageNet::extract_channel_boxes(const PageMasks& pm, int ch, int img_w, int img_h,
                                                    int page_idx, const std::string& prefix,
                                                    const std::string& role) const {
    std::vector<LineBox> out;
    if (ch < 0 || ch >= pm.n_ch || pm.w <= 0 || pm.h <= 0) return out;
    const int W1 = pm.w, H1 = pm.h, HW = W1 * H1;
    const uint8_t* m = pm.masks.data() + static_cast<size_t>(ch) * HW;
    std::vector<uint8_t> vis(HW, 0);
    std::vector<int> q;
    const float ox = static_cast<float>(img_w) / static_cast<float>(W1);
    const float oy = static_cast<float>(img_h) / static_cast<float>(H1);
    for (int y = 0; y < H1; ++y) {
        for (int x = 0; x < W1; ++x) {
            const int idx0 = y * W1 + x;
            if (!m[idx0] || vis[idx0]) continue;
            vis[idx0] = 1;
            q.clear();
            q.push_back(idx0);
            int x0 = x, x1 = x, y0 = y, y1 = y;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                const int cur = q[qi], cy = cur / W1, cx = cur % W1;
                if (cx < x0) x0 = cx;
                if (cx > x1) x1 = cx;
                if (cy < y0) y0 = cy;
                if (cy > y1) y1 = cy;
                const int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = cx + dx[d], ny = cy + dy[d];
                    if (nx >= 0 && nx < W1 && ny >= 0 && ny < H1) {
                        const int ni = ny * W1 + nx;
                        if (m[ni] && !vis[ni]) { vis[ni] = 1; q.push_back(ni); }
                    }
                }
            }
            if ((x1 - x0 + 1) < 4 || q.size() < 8) continue;
            LineBox b;
            b.id = prefix + "_" + std::to_string(out.size());
            b.page_idx = page_idx;
            b.role = role;
            b.x0 = std::max(0.f, x0 * ox);
            b.y0 = std::max(0.f, y0 * oy);
            b.x1 = std::min(static_cast<float>(img_w), (x1 + 1) * ox);
            b.y1 = std::min(static_cast<float>(img_h), (y1 + 1) * oy);
            out.push_back(std::move(b));
        }
    }
    return out;
}

std::vector<LineBox> PageNet::detect(const GrayImage& img, int page_idx, const std::string& page_id) const {
    std::vector<LineBox> result;
    PageMasks pm = predict_masks(img);
    if (pm.n_ch < 3 || pm.w <= 0 || pm.h <= 0) return result;
    const int W1 = pm.w, H1 = pm.h, HW = W1 * H1;
    const uint8_t* core_mask = pm.masks.data() + 0 * HW;
    const uint8_t* line_mask = pm.masks.data() + 1 * HW;
    const uint8_t* reg_mask  = pm.masks.data() + 2 * HW;

    // 6. Extract connected components on shrunk core_mask, expand using line_mask,
    //    then snap tightly to real foreground ink pixels in the full-res image!
    std::vector<uint8_t> vis(HW, 0);
    std::vector<int> q;
    q.reserve(1024);
    const float ox = static_cast<float>(img.w) / static_cast<float>(W1);
    const float oy = static_cast<float>(img.h) / static_cast<float>(H1);

    for (int y = 0; y < H1; ++y) {
        for (int x = 0; x < W1; ++x) {
            const int idx0 = y * W1 + x;
            if (!core_mask[idx0] || vis[idx0]) continue;
            vis[idx0] = 1;
            q.clear();
            q.push_back(idx0);
            int x0 = x, x1 = x, y0 = y, y1 = y, reg_cnt = 0;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                const int cur = q[qi];
                const int cy = cur / W1, cx = cur % W1;
                if (reg_mask[cur]) ++reg_cnt;
                if (cx < x0) x0 = cx;
                if (cx > x1) x1 = cx;
                if (cy < y0) y0 = cy;
                if (cy > y1) y1 = cy;
                const int dx[4] = {-1, 1, 0, 0}, dy[4] = {0, 0, -1, 1};
                for (int d = 0; d < 4; ++d) {
                    const int nx = cx + dx[d], ny = cy + dy[d];
                    if (nx >= 0 && nx < W1 && ny >= 0 && ny < H1) {
                        const int ni = ny * W1 + nx;
                        if (core_mask[ni] && !vis[ni]) { vis[ni] = 1; q.push_back(ni); }
                    }
                }
            }
            const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
            if (bw < 3 || q.size() < 4) continue;

            // Expand vertically using line_mask support around the core component
            int ly0 = y0, ly1 = y1;
            while (ly0 > 0 && (y0 - ly0) < 4) {
                int hit = 0;
                for (int xx = x0; xx <= x1; ++xx) hit += line_mask[(ly0 - 1) * W1 + xx];
                if (hit * 3 < bw) break;
                --ly0;
            }
            while (ly1 + 1 < H1 && (ly1 - y1) < 4) {
                int hit = 0;
                for (int xx = x0; xx <= x1; ++xx) hit += line_mask[(ly1 + 1) * W1 + xx];
                if (hit * 3 < bw) break;
                ++ly1;
            }

            // Map to full-res coordinates with a small search halo, then snap tightly to real ink
            int rx0 = std::max(0, static_cast<int>(std::floor(x0 * ox)) - 8);
            int rx1 = std::min(img.w, static_cast<int>(std::ceil((x1 + 1) * ox)) + 8);
            int ry0 = std::max(0, static_cast<int>(std::floor(ly0 * oy)) - 4);
            int ry1 = std::min(img.h, static_cast<int>(std::ceil((ly1 + 1) * oy)) + 4);
            // Snap horizontally and vertically to dark ink pixels (< 165)
            int tx0 = rx1, tx1 = rx0, ty0 = ry1, ty1 = ry0;
            for (int yy = ry0; yy < ry1; ++yy) {
                const uint8_t* row = img.px.data() + static_cast<size_t>(yy) * img.w;
                for (int xx = rx0; xx < rx1; ++xx) {
                    if (row[xx] < 165) {
                        if (xx < tx0) tx0 = xx;
                        if (xx >= tx1) tx1 = xx + 1;
                        if (yy < ty0) ty0 = yy;
                        if (yy >= ty1) ty1 = yy + 1;
                    }
                }
            }
            if (tx1 <= tx0 + 6 || ty1 <= ty0 + 6) continue;

            LineBox lb;
            char idbuf[64];
            std::snprintf(idbuf, sizeof(idbuf), "%s_l%03zu", page_id.c_str(), result.size());
            lb.id = idbuf; lb.page_id = page_id; lb.page_idx = page_idx;
            lb.x0 = static_cast<float>(tx0);
            lb.x1 = static_cast<float>(tx1);
            lb.y0 = static_cast<float>(ty0);
            lb.y1 = static_cast<float>(ty1);
            lb.role = (reg_cnt * 2 > static_cast<int>(q.size())) ? "heading" : "text";
            result.push_back(std::move(lb));
        }
    }
    return result;
}

}  // namespace binnocr
