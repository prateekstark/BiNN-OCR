#include "vision/page_net.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "core/kernels.h"
#include "core/model_file.h"

namespace binnocr {

namespace {

int resolve_threads(int threads) {
    if (threads > 0) return threads;
    unsigned hc = std::thread::hardware_concurrency();
    return static_cast<int>(std::clamp(hc ? hc : 4u, 1u, 8u));
}

template <typename Fn>
void parallel_rows(int total, int threads, Fn&& fn) {
    const int nw = std::min(std::max(1, threads), total);
    if (nw <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(nw - 1);
    for (int t = 1; t < nw; ++t) {
        const int r0 = (t * total) / nw;
        const int r1 = ((t + 1) * total) / nw;
        pool.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, total / nw);
    for (auto& th : pool) th.join();
}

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
        // Permute weights from [ic, kh, kw] -> [kh, kw, ic] so runtime tensors stay NHWC
        // and each 3x3 patch gather is 3 contiguous memcpy calls (zero TLB/L2 strided misses!).
        std::vector<int8_t> unpacked(static_cast<size_t>(m) * n);
        w_sum.assign(m, 0.f);
        for (int o = 0; o < m; ++o) {
            const uint8_t* row = tv.data + o * row_bytes;
            int sum = 0;
            int8_t* dst_o = unpacked.data() + static_cast<size_t>(o) * n;
            for (int c = 0; c < ic; ++c) {
                for (int k = 0; k < 9; ++k) {
                    const int src_i = c * 9 + k;
                    const int dst_i = k * ic + c;
                    int8_t val = (row[src_i >> 3] & (1u << (src_i & 7))) ? 1 : -1;
                    dst_o[dst_i] = val;
                    sum += val;
                }
            }
            w_sum[o] = static_cast<float>(sum);
        }
        panels = pack_bytes(unpacked.data(), m, n);
        scale = copy_f32_p(mf, p + ".scale");
        bias = copy_f32_p(mf, p + ".bias");
        prelu = copy_f32_p(mf, p + ".prelu");
    }

    // x: NHWC [H, W, ic] -> y: NHWC [H/stride, W/stride, oc]
    // Cache-tiled by row strips & parallelized across threads so qx/yi stay L2-resident.
    void run(const float* x, int H, int W, std::vector<float>& y, int threads) const {
        const int OH = H / stride, OW = W / stride;
        const int K = ic * 9;
        const size_t bstride = byte_stride(K);
        const size_t pad_bytes = bstride - static_cast<size_t>(K);
        const size_t row_floats = static_cast<size_t>(W) * ic;
        const float inv_area = 1.0f / static_cast<float>(stride * stride);

        y.resize(static_cast<size_t>(OH) * OW * oc);

        const int kTileW = std::min(OW, 64);
        const float* ws_p = w_sum.data();
        const float* sc_p = scale.data();
        const float* bi_p = bias.data();
        const float* pr_p = prelu.data();

        parallel_rows(OH, threads, [&](int oh_beg, int oh_end) {
            std::vector<uint8_t> qx(static_cast<size_t>(kTileW) * bstride, 0);
            std::vector<float> xmins(kTileW), scales(kTileW);
            std::vector<float> patch(K);
            std::vector<int32_t> yi(static_cast<size_t>(kTileW) * oc);

            for (int oh = oh_beg; oh < oh_end; ++oh) {
                const int ih0 = oh * stride - 1;
                const bool y_inside = (ih0 >= 0 && ih0 + 2 < H);
                for (int ow0 = 0; ow0 < OW; ow0 += kTileW) {
                    const int tw = std::min(kTileW, OW - ow0);
                    for (int lp = 0; lp < tw; ++lp) {
                        const int ow = ow0 + lp;
                        const int iw0 = ow * stride - 1;
                        if (y_inside && iw0 >= 0 && iw0 + 2 < W) {
                            // 3 contiguous row copies of 3*ic floats!
                            const float* r0 = x + static_cast<size_t>(ih0) * row_floats + static_cast<size_t>(iw0) * ic;
                            const size_t nbytes = static_cast<size_t>(3 * ic) * sizeof(float);
                            std::memcpy(patch.data(), r0, nbytes);
                            std::memcpy(patch.data() + 3 * ic, r0 + row_floats, nbytes);
                            std::memcpy(patch.data() + 6 * ic, r0 + 2 * row_floats, nbytes);
                        } else {
                            std::memset(patch.data(), 0, static_cast<size_t>(K) * sizeof(float));
                            for (int kh = 0; kh < 3; ++kh) {
                                const int ih = ih0 + kh;
                                if (ih < 0 || ih >= H) continue;
                                const float* xr = x + static_cast<size_t>(ih) * row_floats;
                                for (int kw = 0; kw < 3; ++kw) {
                                    const int iw = iw0 + kw;
                                    if (iw >= 0 && iw < W) {
                                        std::memcpy(patch.data() + static_cast<size_t>(kh * 3 + kw) * ic,
                                                    xr + static_cast<size_t>(iw) * ic,
                                                    static_cast<size_t>(ic) * sizeof(float));
                                    }
                                }
                            }
                        }
                        uint8_t* qp = qx.data() + static_cast<size_t>(lp) * bstride;
                        quantize_row_minmax_u8(patch.data(), K, qp, xmins[lp], scales[lp]);
                        if (pad_bytes) std::memset(qp + K, 0, pad_bytes);
                    }

                    w1a8(panels, qx.data(), bstride, tw, yi.data());

                    // Contiguous NHWC dequant + shortcut + PReLU (auto-vectorizes to AVX2 FMA!)
                    float* y_tile = y.data() + (static_cast<size_t>(oh) * OW + ow0) * oc;
                    if (stride == 1) {
                        const float* x_tile = x + (static_cast<size_t>(oh) * W + ow0) * ic;
                        for (int lp = 0; lp < tw; ++lp) {
                            const int32_t* yr = yi.data() + static_cast<size_t>(lp) * oc;
                            float* yo = y_tile + static_cast<size_t>(lp) * oc;
                            const float* xp = x_tile + static_cast<size_t>(lp) * ic;
                            const float lo = xmins[lp], sc = scales[lp];
                            if (oc == ic) {
                                for (int c = 0; c < oc; ++c) {
                                    float v = (lo * ws_p[c] + sc * static_cast<float>(yr[c])) * sc_p[c] + bi_p[c] + xp[c];
                                    yo[c] = v >= 0.f ? v : v * pr_p[c];
                                }
                            } else {
                                for (int c = 0; c < oc; ++c) {
                                    float v = (lo * ws_p[c] + sc * static_cast<float>(yr[c])) * sc_p[c] + bi_p[c] + xp[c % ic];
                                    yo[c] = v >= 0.f ? v : v * pr_p[c];
                                }
                            }
                        }
                    } else {
                        const float* xr0 = x + static_cast<size_t>(oh * stride) * row_floats;
                        const float* xr1 = xr0 + row_floats;
                        for (int lp = 0; lp < tw; ++lp) {
                            const int32_t* yr = yi.data() + static_cast<size_t>(lp) * oc;
                            float* yo = y_tile + static_cast<size_t>(lp) * oc;
                            const int iw = (ow0 + lp) * stride;
                            const float lo = xmins[lp], sc = scales[lp];
                            if (stride == 2 && oc == 2 * ic) {
                                const float* a0 = xr0 + static_cast<size_t>(iw) * ic;
                                const float* a1 = a0 + ic;
                                const float* b0 = xr1 + static_cast<size_t>(iw) * ic;
                                const float* b1 = b0 + ic;
                                for (int c = 0; c < ic; ++c) {
                                    const float h = (a0[c] + a1[c] + b0[c] + b1[c]) * 0.25f;
                                    float v0 = (lo * ws_p[c] + sc * static_cast<float>(yr[c])) * sc_p[c] + bi_p[c] + h;
                                    yo[c] = v0 >= 0.f ? v0 : v0 * pr_p[c];
                                    const int c2 = c + ic;
                                    float v1 = (lo * ws_p[c2] + sc * static_cast<float>(yr[c2])) * sc_p[c2] + bi_p[c2] + h;
                                    yo[c2] = v1 >= 0.f ? v1 : v1 * pr_p[c2];
                                }
                            } else {
                                for (int c = 0; c < oc; ++c) {
                                    const int sc_c = c % ic;
                                    float h = 0.f;
                                    for (int dh = 0; dh < stride; ++dh) {
                                        const float* xr = x + static_cast<size_t>(oh * stride + dh) * row_floats;
                                        for (int dw = 0; dw < stride; ++dw)
                                            h += xr[static_cast<size_t>(iw + dw) * ic + sc_c];
                                    }
                                    h *= inv_area;
                                    float v = (lo * ws_p[c] + sc * static_cast<float>(yr[c])) * sc_p[c] + bi_p[c] + h;
                                    yo[c] = v >= 0.f ? v : v * pr_p[c];
                                }
                            }
                        }
                    }
                }
            }
        });
    }
};

// NHWC upsample_concat: low [hl, wl, c_low] + skip [hs, ws, c_skip] -> [hs, ws, c_low + c_skip]
std::vector<float> upsample_concat(const std::vector<float>& low, int c_low, int hl, int wl,
                                   const std::vector<float>& skip, int c_skip, int hs, int ws,
                                   int threads) {
    const int c_out = c_low + c_skip;
    std::vector<float> out(static_cast<size_t>(hs) * ws * c_out);
    const float sy = static_cast<float>(hl) / static_cast<float>(hs);
    const float sx = static_cast<float>(wl) / static_cast<float>(ws);
    std::vector<int> x0s(ws), x1s(ws);
    std::vector<float> wxs(ws);
    for (int x = 0; x < ws; ++x) {
        const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(wl - 1));
        x0s[x] = static_cast<int>(fx);
        x1s[x] = std::min(x0s[x] + 1, wl - 1);
        wxs[x] = fx - x0s[x];
    }
    parallel_rows(hs, threads, [&](int y_beg, int y_end) {
        for (int y = y_beg; y < y_end; ++y) {
            const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(hl - 1));
            const int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, hl - 1);
            const float wy = fy - y0, omwy = 1.f - wy;
            const float* row0 = low.data() + static_cast<size_t>(y0) * wl * c_low;
            const float* row1 = low.data() + static_cast<size_t>(y1) * wl * c_low;
            const float* sk_row = skip.data() + static_cast<size_t>(y) * ws * c_skip;
            float* dst_row = out.data() + static_cast<size_t>(y) * ws * c_out;
            for (int x = 0; x < ws; ++x) {
                const float* p00 = row0 + static_cast<size_t>(x0s[x]) * c_low;
                const float* p01 = row0 + static_cast<size_t>(x1s[x]) * c_low;
                const float* p10 = row1 + static_cast<size_t>(x0s[x]) * c_low;
                const float* p11 = row1 + static_cast<size_t>(x1s[x]) * c_low;
                const float wx = wxs[x];
                const float w00 = omwy * (1.f - wx), w01 = omwy * wx;
                const float w10 = wy * (1.f - wx),   w11 = wy * wx;
                float* d = dst_row + static_cast<size_t>(x) * c_out;
                for (int c = 0; c < c_low; ++c)
                    d[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                std::memcpy(d + c_low, sk_row + static_cast<size_t>(x) * c_skip,
                            static_cast<size_t>(c_skip) * sizeof(float));
            }
        }
    });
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

PageMasks PageNet::predict_masks(const GrayImage& img, int threads) const {
    PageMasks pm;
    if (!loaded() || img.w < 16 || img.h < 16) return pm;
    const int nth = resolve_threads(threads);

    const int W = impl_->in_w, H = impl_->in_h;
    const int c1 = impl_->base, c2 = c1 * 2, c3 = c1 * 4, c4 = c1 * 6;
    const int n_ch = impl_->n_ch;

    // 1. Bilinear resize input to (W, H) and normalize 1 - px/255
    std::vector<float> inp(static_cast<size_t>(W) * H);
    const float sx = static_cast<float>(img.w) / static_cast<float>(W);
    const float sy = static_cast<float>(img.h) / static_cast<float>(H);
    std::vector<int> rx0(W), rx1(W);
    std::vector<float> rwx(W);
    for (int x = 0; x < W; ++x) {
        const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(img.w - 1));
        rx0[x] = static_cast<int>(fx);
        rx1[x] = std::min(rx0[x] + 1, img.w - 1);
        rwx[x] = fx - rx0[x];
    }
    for (int y = 0; y < H; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(img.h - 1));
        const int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, img.h - 1);
        const float wy = fy - y0, omwy = 1.f - wy;
        const uint8_t* p0 = img.px.data() + static_cast<size_t>(y0) * img.w;
        const uint8_t* p1 = img.px.data() + static_cast<size_t>(y1) * img.w;
        float* dst = inp.data() + static_cast<size_t>(y) * W;
        for (int x = 0; x < W; ++x) {
            const int x0 = rx0[x], x1 = rx1[x];
            const float wx = rwx[x];
            const float v0 = p0[x0] + wx * (p0[x1] - p0[x0]);
            const float v1 = p1[x0] + wx * (p1[x1] - p1[x0]);
            dst[x] = 1.0f - (omwy * v0 + wy * v1) * (1.0f / 255.0f);
        }
    }

    // 2. Stem: Conv2d(1, c1, 3, stride=2, pad=1) -> NHWC [H/2, W/2, c1]
    const int H1 = H / 2, W1 = W / 2;
    std::vector<float> s0(static_cast<size_t>(H1) * W1 * c1);
    parallel_rows(H1, nth, [&](int oh_beg, int oh_end) {
        for (int oh = oh_beg; oh < oh_end; ++oh) {
            const int ih0 = oh * 2 - 1;
            const bool y_in = (ih0 >= 0 && ih0 + 2 < H);
            for (int ow = 0; ow < W1; ++ow) {
                const int iw0 = ow * 2 - 1;
                float p9[9] = {};
                if (y_in && iw0 >= 0 && iw0 + 2 < W) {
                    const float* r0 = inp.data() + static_cast<size_t>(ih0) * W + iw0;
                    const float* r1 = r0 + W;
                    const float* r2 = r1 + W;
                    p9[0] = r0[0]; p9[1] = r0[1]; p9[2] = r0[2];
                    p9[3] = r1[0]; p9[4] = r1[1]; p9[5] = r1[2];
                    p9[6] = r2[0]; p9[7] = r2[1]; p9[8] = r2[2];
                } else {
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = ih0 + kh;
                        if (ih < 0 || ih >= H) continue;
                        for (int kwi = 0; kwi < 3; ++kwi) {
                            const int iw = iw0 + kwi;
                            if (iw >= 0 && iw < W) p9[kh * 3 + kwi] = inp[static_cast<size_t>(ih) * W + iw];
                        }
                    }
                }
                float* dst = s0.data() + (static_cast<size_t>(oh) * W1 + ow) * c1;
                for (int oc = 0; oc < c1; ++oc) {
                    const float* kw = impl_->stem_w.data() + oc * 9;
                    float acc = impl_->stem_b[oc]
                              + kw[0] * p9[0] + kw[1] * p9[1] + kw[2] * p9[2]
                              + kw[3] * p9[3] + kw[4] * p9[4] + kw[5] * p9[5]
                              + kw[6] * p9[6] + kw[7] * p9[7] + kw[8] * p9[8];
                    dst[oc] = acc >= 0.f ? acc : acc * impl_->stem_prelu[oc];
                }
            }
        }
    });

    // 3. Encoder (NHWC)
    std::vector<float> t, s1, s2, s3, s4;
    impl_->e1[0].run(s0.data(), H1, W1, t, nth); impl_->e1[1].run(t.data(), H1, W1, s1, nth);
    impl_->e2[0].run(s1.data(), H1, W1, t, nth); impl_->e2[1].run(t.data(), H1 / 2, W1 / 2, s2, nth);
    impl_->e3[0].run(s2.data(), H1 / 2, W1 / 2, t, nth); impl_->e3[1].run(t.data(), H1 / 4, W1 / 4, s3, nth);
    impl_->e4[0].run(s3.data(), H1 / 4, W1 / 4, t, nth); impl_->e4[1].run(t.data(), H1 / 8, W1 / 8, s4, nth);

    // 4. Decoder (NHWC)
    std::vector<float> d3, d2, d1;
    t = upsample_concat(s4, c4, H1 / 8, W1 / 8, s3, c3, H1 / 4, W1 / 4, nth);
    impl_->u3.run(t.data(), H1 / 4, W1 / 4, d3, nth);
    t = upsample_concat(d3, c3, H1 / 4, W1 / 4, s2, c2, H1 / 2, W1 / 2, nth);
    impl_->u2.run(t.data(), H1 / 2, W1 / 2, d2, nth);
    t = upsample_concat(d2, c2, H1 / 2, W1 / 2, s1, c1, H1, W1, nth);
    impl_->u1.run(t.data(), H1, W1, d1, nth);

    // 5. Multi-output 1x1 head on NHWC d1 [H1*W1, c1] -> n_ch binary masks [n_ch, H1*W1]
    const int HW = H1 * W1;
    pm.w = W1; pm.h = H1; pm.n_ch = n_ch;
    pm.masks.assign(static_cast<size_t>(n_ch) * HW, 0);
    parallel_rows(HW, nth, [&](int p_beg, int p_end) {
        for (int p = p_beg; p < p_end; ++p) {
            const float* dp = d1.data() + static_cast<size_t>(p) * c1;
            for (int k = 0; k < n_ch; ++k) {
                const float* kw = impl_->head_w.data() + k * c1;
                float acc = impl_->head_b[k];
                for (int c = 0; c < c1; ++c) acc += kw[c] * dp[c];
                if (acc > 0.0f) pm.masks[static_cast<size_t>(k) * HW + p] = 1;
            }
        }
    });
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

std::vector<LineBox> PageNet::detect(const GrayImage& img, int page_idx, const std::string& page_id, int threads) const {
    std::vector<LineBox> result;
    PageMasks pm = predict_masks(img, threads);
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
            const int bw = x1 - x0 + 1;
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
