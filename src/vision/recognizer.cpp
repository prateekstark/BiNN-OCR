#include "vision/recognizer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_set>

#include "core/kernels.h"
#include "core/model_file.h"
#include "text/unicode.h"

namespace binnocr {

namespace {

const std::unordered_set<std::string>& en_lexicon() {
    static const std::unordered_set<std::string> lex = []() {
        std::unordered_set<std::string> s;
        for (const char* path : {"models/en_lexicon.txt", "../models/en_lexicon.txt"}) {
            std::ifstream in(path);
            if (!in) continue;
            s.reserve(40000);
            std::string w;
            while (std::getline(in, w)) {
                if (!w.empty() && w.back() == '\r') w.pop_back();
                if (w.size() >= 3) s.insert(std::move(w));
            }
            if (!s.empty()) break;
        }
        return s;
    }();
    return lex;
}

// Minimal JSON field extractors for meta.json (trusted model metadata, simple flat dict).
int json_int(std::string_view s, std::string_view key, int def = 0) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return def;
    p += pat.size();
    return std::atoi(std::string(s.substr(p, 16)).c_str());
}

bool json_bool(std::string_view s, std::string_view key, bool def = false) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return def;
    p += pat.size();
    return s.substr(p, 4) == "true";
}

std::string json_str(std::string_view s, std::string_view key) {
    const std::string pat = "\"" + std::string(key) + "\":\"";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return "";
    p += pat.size();
    auto q = s.find('"', p);
    return q == std::string_view::npos ? "" : std::string(s.substr(p, q - p));
}

std::vector<std::string> json_str_list(std::string_view s, std::string_view key) {
    std::vector<std::string> out;
    const std::string pat = "\"" + std::string(key) + "\":[";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return out;
    p += pat.size();
    auto end = s.find(']', p);
    if (end == std::string_view::npos) return out;
    while (p < end) {
        auto q1 = s.find('"', p);
        if (q1 == std::string_view::npos || q1 >= end) break;
        auto q2 = s.find('"', q1 + 1);
        if (q2 == std::string_view::npos || q2 >= end) break;
        out.emplace_back(s.substr(q1 + 1, q2 - q1 - 1));
        p = q2 + 1;
    }
    return out;
}

std::vector<float> copy_f32(const ModelFile& mf, const std::string& name) {
    const auto& tv = mf.require(name, DType::F32);
    std::vector<float> v(tv.numel());
    std::memcpy(v.data(), tv.data, v.size() * sizeof(float));
    return v;
}

// Binary linear / conv weight matrix backed by either BitPanels (W1A1) or BytePanels (W1A8).
struct BinMat {
    int m = 0, n = 0;
    int abits = 8;
    BitPanels bits;
    BytePanels bytes;
    std::vector<float> w_sum;  // sum of binary weights per output row (for W1A8 zero-point correction)
    std::vector<float> scale;  // per-output scale (alpha or fused alpha*BN)
    std::vector<float> bias;   // optional per-output bias (fused BN)

    void init(const ModelFile& mf, const std::string& w_name, int ab,
              std::vector<float> sc, std::vector<float> bi = {}) {
        abits = ab;
        const auto& tv = mf.require(w_name, DType::BIT1);
        m = static_cast<int>(tv.shape[0]);
        n = static_cast<int>(tv.shape[1]);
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
        if (abits == 1) {
            bits = pack_bits(unpacked.data(), m, n);
        } else {
            bytes = pack_bytes(unpacked.data(), m, n);
        }
        scale = std::move(sc);
        bias = std::move(bi);
    }

    // W1A8 forward: x is [P, n] float, y is [P, m] float.
    void run_w1a8(const float* x, int P, float* y) const {
        const size_t stride = byte_stride(n);
        std::vector<uint8_t> qx(static_cast<size_t>(P) * stride, 0);
        std::vector<float> xmins(P), scales(P);
        for (int p = 0; p < P; ++p) {
            const float* xp = x + static_cast<size_t>(p) * n;
            float lo = xp[0], hi = xp[0];
            for (int i = 1; i < n; ++i) {
                if (xp[i] < lo) lo = xp[i];
                if (xp[i] > hi) hi = xp[i];
            }
            const float rng = std::max(hi - lo, 1e-8f);
            const float s = rng / 255.0f;
            const float inv_s = 255.0f / rng;
            xmins[p] = lo;
            scales[p] = s;
            uint8_t* qp = qx.data() + static_cast<size_t>(p) * stride;
            for (int i = 0; i < n; ++i) {
                int q = static_cast<int>(std::lround((xp[i] - lo) * inv_s));
                qp[i] = static_cast<uint8_t>(std::clamp(q, 0, 255));
            }
        }
        std::vector<int32_t> yi(static_cast<size_t>(P) * m);
        w1a8(bytes, qx.data(), stride, P, yi.data());
        const bool has_bias = !bias.empty();
        for (int p = 0; p < P; ++p) {
            const float lo = xmins[p], s = scales[p];
            const int32_t* yip = yi.data() + static_cast<size_t>(p) * m;
            float* yp = y + static_cast<size_t>(p) * m;
            for (int o = 0; o < m; ++o) {
                float v = (lo * w_sum[o] + s * static_cast<float>(yip[o])) * scale[o];
                if (has_bias) v += bias[o];
                yp[o] = v;
            }
        }
    }

    // W1A1 forward: x_bits is [P, bit_stride(n)] packed bits, y is [P, m] float.
    void run_w1a1(const uint8_t* x_bits, size_t stride, int P, float* y) const {
        std::vector<int32_t> yi(static_cast<size_t>(P) * m);
        w1a1(bits, x_bits, stride, P, yi.data());
        const bool has_bias = !bias.empty();
        for (int p = 0; p < P; ++p) {
            const int32_t* yip = yi.data() + static_cast<size_t>(p) * m;
            float* yp = y + static_cast<size_t>(p) * m;
            for (int o = 0; o < m; ++o) {
                float v = static_cast<float>(yip[o]) * scale[o];
                if (has_bias) v += bias[o];
                yp[o] = v;
            }
        }
    }

    // Convenience for 1D linear layers: handles both abits == 8 and abits == 1 (with optional shift).
    void run_linear(const float* x, int P, float* y, const std::vector<float>* shift = nullptr) const {
        if (abits == 8) {
            run_w1a8(x, P, y);
        } else {
            const size_t stride = bit_stride(n);
            std::vector<uint8_t> xb(static_cast<size_t>(P) * stride, 0);
            for (int p = 0; p < P; ++p) {
                const float* xp = x + static_cast<size_t>(p) * n;
                uint8_t* bp = xb.data() + static_cast<size_t>(p) * stride;
                for (int i = 0; i < n; ++i) {
                    float v = shift ? (xp[i] - (*shift)[i]) : xp[i];
                    if (v >= 0.0f) bp[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
                }
            }
            run_w1a1(xb.data(), stride, P, y);
        }
    }
};

struct LayerNormW {
    std::vector<float> w, b;
    void load(const ModelFile& mf, const std::string& p) {
        w = copy_f32(mf, p + ".w");
        b = copy_f32(mf, p + ".b");
    }
    void run(const float* x, int T, int D, float* y) const {
        for (int t = 0; t < T; ++t) {
            const float* xp = x + static_cast<size_t>(t) * D;
            float* yp = y + static_cast<size_t>(t) * D;
            float mean = 0.f;
            for (int d = 0; d < D; ++d) mean += xp[d];
            mean /= static_cast<float>(D);
            float var = 0.f;
            for (int d = 0; d < D; ++d) {
                float u = xp[d] - mean;
                var += u * u;
            }
            const float inv = 1.0f / std::sqrt(var / static_cast<float>(D) + 1e-5f);
            for (int d = 0; d < D; ++d) yp[d] = (xp[d] - mean) * inv * w[d] + b[d];
        }
    }
};

struct Block2dW {
    int in_c = 0, out_c = 0, sh = 1, sw = 1;
    std::vector<float> act_shift;
    BinMat mat;
    std::vector<float> prelu;

    void load(const ModelFile& mf, const std::string& p, int ic, int oc, int s_h, int s_w, int abits) {
        in_c = ic; out_c = oc; sh = s_h; sw = s_w;
        if (abits == 1) act_shift = copy_f32(mf, p + ".act_shift");
        mat.init(mf, p + ".w", abits, copy_f32(mf, p + ".scale"), copy_f32(mf, p + ".bias"));
        prelu = copy_f32(mf, p + ".prelu");
    }

    // Input x: NCHW [in_c, H, W], output y: NCHW [out_c, H/sh, W/sw].
    void run(const float* x, int H, int W, std::vector<float>& y) const {
        const int OH = H / sh, OW = W / sw;
        const int P = OH * OW;
        const int K = in_c * 9;
        std::vector<float> conv_out(static_cast<size_t>(P) * out_c);

        if (mat.abits == 8) {
            std::vector<float> cols(static_cast<size_t>(P) * K, 0.f);
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float* dst = cols.data() + static_cast<size_t>(oh * OW + ow) * K;
                    const int ih0 = oh * sh - 1, iw0 = ow * sw - 1;
                    for (int c = 0; c < in_c; ++c) {
                        const float* xc = x + static_cast<size_t>(c) * H * W;
                        float* dc = dst + c * 9;
                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = ih0 + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = iw0 + kw;
                                if (iw >= 0 && iw < W) dc[kh * 3 + kw] = xc[ih * W + iw];
                            }
                        }
                    }
                }
            }
            mat.run_w1a8(cols.data(), P, conv_out.data());
        } else {
            // W1A1: binarize(x - shift), pad with -1 (bit 0).
            const size_t stride = bit_stride(K);
            std::vector<uint8_t> cols(static_cast<size_t>(P) * stride, 0);
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    uint8_t* dst = cols.data() + static_cast<size_t>(oh * OW + ow) * stride;
                    const int ih0 = oh * sh - 1, iw0 = ow * sw - 1;
                    for (int c = 0; c < in_c; ++c) {
                        const float* xc = x + static_cast<size_t>(c) * H * W;
                        const float shf = act_shift[c];
                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = ih0 + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = iw0 + kw;
                                if (iw >= 0 && iw < W && (xc[ih * W + iw] - shf) >= 0.f) {
                                    const int idx = c * 9 + kh * 3 + kw;
                                    dst[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
                                }
                            }
                        }
                    }
                }
            }
            mat.run_w1a1(cols.data(), stride, P, conv_out.data());
        }

        // Shortcut (avg_pool2d + channel repeat) + PReLU, stored NCHW [out_c, OH, OW].
        y.resize(static_cast<size_t>(out_c) * OH * OW);
        const float inv_area = 1.0f / static_cast<float>(sh * sw);
        for (int oc = 0; oc < out_c; ++oc) {
            const int ic = oc % in_c;
            const float* xc = x + static_cast<size_t>(ic) * H * W;
            const float pr = prelu[oc];
            float* yc = y.data() + static_cast<size_t>(oc) * OH * OW;
            for (int oh = 0; oh < OH; ++oh) {
                for (int ow = 0; ow < OW; ++ow) {
                    float h = 0.f;
                    if (sh == 1 && sw == 1) {
                        h = xc[oh * W + ow];
                    } else {
                        for (int dh = 0; dh < sh; ++dh)
                            for (int dw = 0; dw < sw; ++dw)
                                h += xc[(oh * sh + dh) * W + (ow * sw + dw)];
                        h *= inv_area;
                    }
                    float v = conv_out[static_cast<size_t>(oh * OW + ow) * out_c + oc] + h;
                    yc[oh * OW + ow] = v >= 0.f ? v : v * pr;
                }
            }
        }
    }
};

struct RetNetBlockW {
    LayerNormW n1, n2, n3, n4;
    std::vector<float> ai, ao, af, ag;
    BinMat qkv, o, f1, f2;
    int D = 0, heads = 4, abits = 8;
    std::vector<float> gam;

    void load(const ModelFile& mf, const std::string& p, int d, int h, int ab) {
        D = d; heads = h; abits = ab;
        n1.load(mf, p + ".n1");
        n2.load(mf, p + ".n2");
        n3.load(mf, p + ".n3");
        if (abits == 1) {
            ai = copy_f32(mf, p + ".ai.shift");
            ao = copy_f32(mf, p + ".ao.shift");
            af = copy_f32(mf, p + ".af.shift");
            ag = copy_f32(mf, p + ".ag.shift");
            n4.load(mf, p + ".n4");
        }
        qkv.init(mf, p + ".qkv.w", abits, copy_f32(mf, p + ".qkv.alpha"));
        o.init(mf, p + ".o.w", abits, copy_f32(mf, p + ".o.alpha"));
        f1.init(mf, p + ".f1.w", abits, copy_f32(mf, p + ".f1.alpha"));
        f2.init(mf, p + ".f2.w", abits, copy_f32(mf, p + ".f2.alpha"));
        gam.resize(heads / 2);
        for (int i = 0; i < heads / 2; ++i) gam[i] = 1.0f - std::pow(2.0f, -2.0f - i);
    }

    // In-place update of x: [T, D].
    void run(std::vector<float>& x, int T) const {
        const int hd = D / heads;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hd));
        std::vector<float> tmp(static_cast<size_t>(T) * D);
        std::vector<float> qkv_out(static_cast<size_t>(T) * 3 * D);

        n1.run(x.data(), T, D, tmp.data());
        qkv.run_linear(tmp.data(), T, qkv_out.data(), abits == 1 ? &ai : nullptr);

        // Precompute RoPE cos/sin for (t, j)
        std::vector<float> freqs(hd / 2);
        for (int j = 0; j < hd / 2; ++j)
            freqs[j] = 1.0f / std::pow(100.0f, static_cast<float>(2 * j) / static_cast<float>(hd));

        // Exact O(T) bidirectional RetNet retention:
        // First heads/2 heads are causal (forward scan), second heads/2 are anti-causal (backward scan).
        std::vector<float> attn_out(static_cast<size_t>(T) * D, 0.f);
        std::vector<float> S(static_cast<size_t>(hd) * hd);
        std::vector<float> qr(hd), kr(hd);

        auto apply_rope = [&](const float* in, int t, float* out) {
            for (int j = 0; j < hd / 2; ++j) {
                const float ang = static_cast<float>(t) * freqs[j];
                const float cs = std::cos(ang), sn = std::sin(ang);
                const float u = in[2 * j], v = in[2 * j + 1];
                out[2 * j] = u * cs - v * sn;
                out[2 * j + 1] = u * sn + v * cs;
            }
        };

        for (int h = 0; h < heads; ++h) {
            const bool causal = h < heads / 2;
            const float g = gam[causal ? h : (h - heads / 2)];
            std::fill(S.begin(), S.end(), 0.f);
            for (int step = 0; step < T; ++step) {
                const int t = causal ? step : (T - 1 - step);
                const float* row = qkv_out.data() + static_cast<size_t>(t) * 3 * D;
                const float* q_raw = row + h * hd;
                const float* k_raw = row + D + h * hd;
                const float* v_raw = row + 2 * D + h * hd;
                apply_rope(q_raw, t, qr.data());
                apply_rope(k_raw, t, kr.data());

                // S = g * S + outer(kr, v_raw)
                for (int r = 0; r < hd; ++r) {
                    float* Sr = S.data() + r * hd;
                    const float krr = kr[r];
                    for (int c = 0; c < hd; ++c) Sr[c] = g * Sr[c] + krr * v_raw[c];
                }
                // y[t, h, :] = (qr @ S) * inv_sqrt_d
                float* yt = attn_out.data() + static_cast<size_t>(t) * D + h * hd;
                for (int c = 0; c < hd; ++c) {
                    float acc = 0.f;
                    for (int r = 0; r < hd; ++r) acc += qr[r] * S[r * hd + c];
                    yt[c] = acc * inv_sqrt_d;
                }
            }
        }

        // Output projection + residual
        n3.run(attn_out.data(), T, D, tmp.data());
        std::vector<float> proj(static_cast<size_t>(T) * D);
        o.run_linear(tmp.data(), T, proj.data(), abits == 1 ? &ao : nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

        // FFN + residual
        n2.run(x.data(), T, D, tmp.data());
        std::vector<float> ff(static_cast<size_t>(T) * 2 * D);
        f1.run_linear(tmp.data(), T, ff.data(), abits == 1 ? &af : nullptr);
        if (abits == 8) {
            for (float& v : ff) if (v < 0.f) v = 0.f;
        } else {
            std::vector<float> ff_n(ff.size());
            n4.run(ff.data(), T, 2 * D, ff_n.data());
            ff.swap(ff_n);
        }
        f2.run_linear(ff.data(), T, proj.data(), abits == 1 ? &ag : nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
    }
};

struct Conv1BlockW {
    int D = 0, k = 5, dil = 1, abits = 8;
    std::vector<float> act_shift;
    BinMat mat;
    std::vector<float> prelu;

    void load(const ModelFile& mf, const std::string& p, int d, int kern, int i, int ab) {
        D = d; k = kern; dil = 1 << (i % 3); abits = ab;
        if (abits == 1) act_shift = copy_f32(mf, p + ".act_shift");
        mat.init(mf, p + ".w", abits, copy_f32(mf, p + ".scale"), copy_f32(mf, p + ".bias"));
        prelu = copy_f32(mf, p + ".prelu");
    }

    void run(std::vector<float>& x, int T) const {
        const int pad = dil * (k - 1) / 2;
        const int K = D * k;
        std::vector<float> conv_out(static_cast<size_t>(T) * D);
        if (abits == 8) {
            std::vector<float> cols(static_cast<size_t>(T) * K, 0.f);
            for (int t = 0; t < T; ++t) {
                float* dst = cols.data() + static_cast<size_t>(t) * K;
                for (int c = 0; c < D; ++c) {
                    for (int j = 0; j < k; ++j) {
                        const int src_t = t + j * dil - pad;
                        if (src_t >= 0 && src_t < T) dst[c * k + j] = x[static_cast<size_t>(src_t) * D + c];
                    }
                }
            }
            mat.run_w1a8(cols.data(), T, conv_out.data());
        } else {
            const size_t stride = bit_stride(K);
            std::vector<uint8_t> cols(static_cast<size_t>(T) * stride, 0);
            for (int t = 0; t < T; ++t) {
                uint8_t* dst = cols.data() + static_cast<size_t>(t) * stride;
                for (int c = 0; c < D; ++c) {
                    const float shf = act_shift[c];
                    for (int j = 0; j < k; ++j) {
                        const int src_t = t + j * dil - pad;
                        if (src_t >= 0 && src_t < T && (x[static_cast<size_t>(src_t) * D + c] - shf) >= 0.f) {
                            const int idx = c * k + j;
                            dst[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
                        }
                    }
                }
            }
            mat.run_w1a1(cols.data(), stride, T, conv_out.data());
        }
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < D; ++c) {
                float v = x[static_cast<size_t>(t) * D + c] + conv_out[static_cast<size_t>(t) * D + c];
                x[static_cast<size_t>(t) * D + c] = v >= 0.f ? v : v * prelu[c];
            }
        }
    }
};

// Bilinear resize of grayscale image from (w, h) to (nw, 32).
std::vector<uint8_t> resize_to_32(const uint8_t* src, int w, int h, int& nw) {
    nw = std::max(8, static_cast<int>(std::lround(double(w) * 32.0 / std::max(1, h))));
    if (h == 32 && nw == w) return std::vector<uint8_t>(src, src + static_cast<size_t>(w) * h);
    std::vector<uint8_t> dst(static_cast<size_t>(nw) * 32);
    const float sx = static_cast<float>(w) / static_cast<float>(nw);
    const float sy = static_cast<float>(h) / 32.0f;
    for (int y = 0; y < 32; ++y) {
        const float fy = std::clamp((y + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(h - 1));
        const int y0 = static_cast<int>(fy), y1 = std::min(y0 + 1, h - 1);
        const float wy = fy - y0;
        for (int x = 0; x < nw; ++x) {
            const float fx = std::clamp((x + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(w - 1));
            const int x0 = static_cast<int>(fx), x1 = std::min(x0 + 1, w - 1);
            const float wx = fx - x0;
            const float v = (1 - wy) * ((1 - wx) * src[y0 * w + x0] + wx * src[y0 * w + x1]) +
                            wy * ((1 - wx) * src[y1 * w + x0] + wx * src[y1 * w + x1]);
            dst[y * nw + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
        }
    }
    return dst;
}

}  // namespace

struct Recognizer::Impl {
    bool ok = false;
    size_t file_bytes = 0;
    std::string mixer;
    int C2 = 48, C3 = 96, D = 112, L = 4, k = 5, abits = 8, heads = 4;
    int n_cls = 0, n_lang = 0;
    bool head_i8 = true;
    std::vector<std::string> langs;
    std::u32string vocab;

    // Stem: 32 x 1 x 3 x 3
    std::vector<float> stem_w, stem_b, stem_prelu;
    std::vector<Block2dW> b2, b3;
    std::vector<float> down_shift;
    BinMat down;
    std::vector<float> script_w, script_b;
    std::vector<RetNetBlockW> mix_retnet;
    std::vector<Conv1BlockW> mix_conv;
    LayerNormW norm;
    std::vector<float> head_w_f32;
    std::vector<int8_t> head_w_i8;
    std::vector<float> head_scale, head_b;

    void forward(const uint8_t* gray, int w, std::vector<float>& logits, std::vector<float>& sc_out) const {
        const int W = ((w + 3) / 4) * 4;
        // 1. Input normalization: 1 - px / 255, padded right with white (0.0)
        std::vector<float> inp(static_cast<size_t>(32) * W, 0.f);
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < w; ++c) inp[r * W + c] = 1.0f - static_cast<float>(gray[r * w + c]) / 255.0f;
        }

        // 2. Stem: Conv2d(1, 32, 3, stride=2, pad=1) + fused BN + PReLU -> [32, 16, W/2]
        const int H1 = 16, W1 = W / 2;
        std::vector<float> cur(static_cast<size_t>(32) * H1 * W1);
        for (int oc = 0; oc < 32; ++oc) {
            const float* kw = stem_w.data() + oc * 9;
            const float b = stem_b[oc], pr = stem_prelu[oc];
            float* dst = cur.data() + static_cast<size_t>(oc) * H1 * W1;
            for (int oh = 0; oh < H1; ++oh) {
                const int ih0 = oh * 2 - 1;
                for (int ow = 0; ow < W1; ++ow) {
                    const int iw0 = ow * 2 - 1;
                    float acc = b;
                    for (int kh = 0; kh < 3; ++kh) {
                        const int ih = ih0 + kh;
                        if (ih < 0 || ih >= 32) continue;
                        for (int kw_i = 0; kw_i < 3; ++kw_i) {
                            const int iw = iw0 + kw_i;
                            if (iw >= 0 && iw < W) acc += kw[kh * 3 + kw_i] * inp[ih * W + iw];
                        }
                    }
                    dst[oh * W1 + ow] = acc >= 0.f ? acc : acc * pr;
                }
            }
        }

        // 3. b2: [32, 16, W/2] -> [C2, 8, W/4]
        std::vector<float> nxt;
        int H = H1, CW = W1;
        for (const auto& blk : b2) {
            blk.run(cur.data(), H, CW, nxt);
            H /= blk.sh; CW /= blk.sw;
            cur.swap(nxt);
        }

        // 4. b3: [C2, 8, W/4] -> [C3, 4, W/4]
        for (const auto& blk : b3) {
            blk.run(cur.data(), H, CW, nxt);
            H /= blk.sh; CW /= blk.sw;
            cur.swap(nxt);
        }

        // 5. down: Conv2d(C3, D, kernel=(4, 1)) -> [T, D], where T = W / 4
        const int T = CW;
        const int Kdown = C3 * 4;
        std::vector<float> h(static_cast<size_t>(T) * D);
        if (abits == 8) {
            std::vector<float> cols(static_cast<size_t>(T) * Kdown);
            for (int t = 0; t < T; ++t) {
                float* dst = cols.data() + static_cast<size_t>(t) * Kdown;
                for (int c = 0; c < C3; ++c) {
                    const float* xc = cur.data() + static_cast<size_t>(c) * 4 * T;
                    for (int r = 0; r < 4; ++r) dst[c * 4 + r] = xc[r * T + t];
                }
            }
            down.run_w1a8(cols.data(), T, h.data());
        } else {
            const size_t stride = bit_stride(Kdown);
            std::vector<uint8_t> cols(static_cast<size_t>(T) * stride, 0);
            for (int t = 0; t < T; ++t) {
                uint8_t* dst = cols.data() + static_cast<size_t>(t) * stride;
                for (int c = 0; c < C3; ++c) {
                    const float* xc = cur.data() + static_cast<size_t>(c) * 4 * T;
                    const float shf = down_shift[c];
                    for (int r = 0; r < 4; ++r) {
                        if (xc[r * T + t] - shf >= 0.f) {
                            const int idx = c * 4 + r;
                            dst[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
                        }
                    }
                }
            }
            down.run_w1a1(cols.data(), stride, T, h.data());
        }

        // Mask frames past w // 4
        const int valid_T = std::min(T, w / 4);
        if (valid_T < T) {
            std::fill(h.begin() + static_cast<size_t>(valid_T) * D, h.end(), 0.f);
        }

        // 6. Script head on mean-pooled h[:valid_T]
        std::vector<float> mean(D, 0.f);
        if (valid_T > 0) {
            for (int t = 0; t < valid_T; ++t)
                for (int d = 0; d < D; ++d) mean[d] += h[static_cast<size_t>(t) * D + d];
            const float inv = 1.0f / static_cast<float>(valid_T);
            for (float& v : mean) v *= inv;
        }
        sc_out.resize(n_lang);
        for (int l = 0; l < n_lang; ++l) {
            float acc = script_b[l];
            const float* sw = script_w.data() + static_cast<size_t>(l) * D;
            for (int d = 0; d < D; ++d) acc += sw[d] * mean[d];
            sc_out[l] = acc;
        }

        // 7. Sequence mixer over valid_T frames
        if (valid_T < T) h.resize(static_cast<size_t>(valid_T) * D);
        if (mixer == "retnet") {
            for (const auto& blk : mix_retnet) blk.run(h, valid_T);
        } else {
            for (const auto& blk : mix_conv) blk.run(h, valid_T);
        }

        // 8. Final norm + CTC head
        std::vector<float> hn(static_cast<size_t>(valid_T) * D);
        norm.run(h.data(), valid_T, D, hn.data());
        logits.resize(static_cast<size_t>(valid_T) * n_cls);
        for (int t = 0; t < valid_T; ++t) {
            const float* hp = hn.data() + static_cast<size_t>(t) * D;
            float* lp = logits.data() + static_cast<size_t>(t) * n_cls;
            if (head_i8) {
                for (int c = 0; c < n_cls; ++c) {
                    const int8_t* hw = head_w_i8.data() + static_cast<size_t>(c) * D;
                    float acc = 0.f;
                    for (int d = 0; d < D; ++d) acc += static_cast<float>(hw[d]) * hp[d];
                    lp[c] = acc * head_scale[c] + head_b[c];
                }
            } else {
                for (int c = 0; c < n_cls; ++c) {
                    const float* hw = head_w_f32.data() + static_cast<size_t>(c) * D;
                    float acc = head_b[c];
                    for (int d = 0; d < D; ++d) acc += hw[d] * hp[d];
                    lp[c] = acc;
                }
            }
        }
    }
};

Recognizer::Recognizer() : impl_(std::make_unique<Impl>()) {}
Recognizer::~Recognizer() = default;
Recognizer::Recognizer(Recognizer&&) noexcept = default;
Recognizer& Recognizer::operator=(Recognizer&&) noexcept = default;

bool Recognizer::load(const std::string& model_path, std::string* err) {
    ModelFile mf;
    if (!mf.load_file(model_path, err)) return false;
    try {
        auto im = std::make_unique<Impl>();
        im->file_bytes = mf.file_bytes();
        const std::string_view meta = mf.require("meta.json", DType::UTF8).as_utf8();
        im->mixer = json_str(meta, "mixer");
        if (im->mixer != "retnet" && im->mixer != "conv") {
            if (err) *err = "unsupported mixer: " + im->mixer;
            return false;
        }
        im->C2 = json_int(meta, "C2", 48);
        im->C3 = json_int(meta, "C3", 96);
        im->D = json_int(meta, "D", 112);
        im->L = json_int(meta, "L", 4);
        im->k = json_int(meta, "k", 5);
        im->abits = json_int(meta, "abits", 8);
        im->heads = json_int(meta, "heads", 4);
        im->n_cls = json_int(meta, "n_cls", 0);
        im->n_lang = json_int(meta, "n_lang", 0);
        im->head_i8 = json_bool(meta, "head_i8", true);
        im->langs = json_str_list(meta, "langs");
        im->vocab = decode_utf8(mf.require("vocab.utf8", DType::UTF8).as_utf8());
        if (static_cast<int>(im->vocab.size()) + 1 != im->n_cls) {
            if (err) *err = "vocab size does not match n_cls";
            return false;
        }

        im->stem_w = copy_f32(mf, "stem.w");
        im->stem_b = copy_f32(mf, "stem.b");
        im->stem_prelu = copy_f32(mf, "stem.prelu");

        im->b2.resize(3);
        im->b2[0].load(mf, "b2.0", 32, im->C2, 2, 2, im->abits);
        im->b2[1].load(mf, "b2.1", im->C2, im->C2, 1, 1, im->abits);
        im->b2[2].load(mf, "b2.2", im->C2, im->C2, 1, 1, im->abits);

        im->b3.resize(3);
        im->b3[0].load(mf, "b3.0", im->C2, im->C3, 2, 1, im->abits);
        im->b3[1].load(mf, "b3.1", im->C3, im->C3, 1, 1, im->abits);
        im->b3[2].load(mf, "b3.2", im->C3, im->C3, 1, 1, im->abits);

        if (im->abits == 1) im->down_shift = copy_f32(mf, "down.act_shift");
        im->down.init(mf, "down.w", im->abits, copy_f32(mf, "down.scale"), copy_f32(mf, "down.bias"));

        im->script_w = copy_f32(mf, "script.w");
        im->script_b = copy_f32(mf, "script.b");

        if (im->mixer == "retnet") {
            im->mix_retnet.resize(im->L);
            for (int i = 0; i < im->L; ++i)
                im->mix_retnet[i].load(mf, "mix." + std::to_string(i), im->D, im->heads, im->abits);
        } else {
            im->mix_conv.resize(im->L);
            for (int i = 0; i < im->L; ++i)
                im->mix_conv[i].load(mf, "mix." + std::to_string(i), im->D, im->k, i, im->abits);
        }

        im->norm.load(mf, "norm");
        im->head_b = copy_f32(mf, "head.b");
        if (im->head_i8) {
            const auto& tv = mf.require("head.w", DType::I8);
            im->head_w_i8.assign(tv.as_i8(), tv.as_i8() + tv.numel());
            im->head_scale = copy_f32(mf, "head.scale");
        } else {
            im->head_w_f32 = copy_f32(mf, "head.w");
        }
        im->ok = true;
        impl_ = std::move(im);
        return true;
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return false;
    }
}

bool Recognizer::loaded() const { return impl_ && impl_->ok; }
int Recognizer::n_cls() const { return impl_->n_cls; }
int Recognizer::n_lang() const { return impl_->n_lang; }
const std::vector<std::string>& Recognizer::langs() const { return impl_->langs; }
std::string Recognizer::mixer() const { return impl_->mixer; }
int Recognizer::abits() const { return impl_->abits; }
size_t Recognizer::model_bytes() const { return impl_->file_bytes; }

void Recognizer::forward_logits(const uint8_t* gray, int w, std::vector<float>& logits,
                                std::vector<float>& script_logits) const {
    impl_->forward(gray, w, logits, script_logits);
}

// Script-guided CTC allowance: keep ASCII/punctuation/Greek/math symbols + the predicted script's Unicode block.
bool char_allowed_for_lang(char32_t cp, const std::string& lang) {
    // Latin, digits, punctuation, Greek (< 0x0900), general punctuation (0x2000..0x206F),
    // letterlike/arrows/math operators (0x2100..0x22FF)
    if (cp < 0x0900 || (cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x2100 && cp <= 0x22FF)) return true;
    if (lang == "hi" || lang == "mr" || lang == "sa") return cp >= 0x0900 && cp <= 0x097F;
    if (lang == "bn" || lang == "as") return cp >= 0x0980 && cp <= 0x09FF;
    if (lang == "pa") return cp >= 0x0A00 && cp <= 0x0A7F;
    if (lang == "gu") return cp >= 0x0A80 && cp <= 0x0AFF;
    if (lang == "or") return cp >= 0x0B00 && cp <= 0x0B7F;
    if (lang == "ta") return cp >= 0x0B80 && cp <= 0x0BFF;
    if (lang == "te") return cp >= 0x0C00 && cp <= 0x0C7F;
    if (lang == "kn") return cp >= 0x0C80 && cp <= 0x0CFF;
    if (lang == "ml") return cp >= 0x0D00 && cp <= 0x0D7F;
    if (lang == "en") return false;  // block Indic scripts when line is confidently English
    return true;
}

RecResult Recognizer::recognize(const uint8_t* gray, int w, int h, const std::string& force_lang) const {
    RecResult res;
    if (!loaded() || w <= 0 || h <= 0) return res;
    int nw = w;
    std::vector<uint8_t> resized = resize_to_32(gray, w, h, nw);

    // Helper to run forward + script-guided greedy CTC on a single horizontal slice [x0, x1).
    auto run_slice = [&](int x0, int x1, std::vector<float>& sc_accum, float& conf_sum, int& conf_cnt) -> std::u32string {
        const int sw = x1 - x0;
        if (sw < 4) return {};
        std::vector<uint8_t> sub(static_cast<size_t>(32) * sw);
        for (int r = 0; r < 32; ++r) {
            std::memcpy(sub.data() + static_cast<size_t>(r) * sw,
                        resized.data() + static_cast<size_t>(r) * nw + x0, sw);
        }
        std::vector<float> logits, sc;
        impl_->forward(sub.data(), sw, logits, sc);
        for (int l = 0; l < impl_->n_lang; ++l) sc_accum[l] += sc[l];

        // Check if script head is confident (> 0.50 softmax prob) on this slice, or honor force_lang
        std::string slice_lang;
        bool use_mask = false;
        if (!force_lang.empty()) {
            slice_lang = force_lang;
            use_mask = true;
        } else if (impl_->n_lang > 1 && !impl_->langs.empty()) {
            int bl = 0;
            for (int l = 1; l < impl_->n_lang; ++l) if (sc[l] > sc[bl]) bl = l;
            float z = 0.f;
            for (int l = 0; l < impl_->n_lang; ++l) z += std::exp(sc[l] - sc[bl]);
            if (1.0f / z > 0.50f && bl < static_cast<int>(impl_->langs.size())) {
                slice_lang = impl_->langs[bl];
                use_mask = true;
            }
        }

        const int T = static_cast<int>(logits.size()) / impl_->n_cls;
        struct Emit { char32_t cp; int t; float max_v; };
        auto decode_greedy = [&](bool mask, const std::string& lang, float& c_sum, int& c_cnt) -> std::vector<Emit> {
            std::vector<Emit> out;
            c_sum = 0.f; c_cnt = 0;
            int prev = 0;
            for (int t = 0; t < T; ++t) {
                const float* lp = logits.data() + static_cast<size_t>(t) * impl_->n_cls;
                int best_c = 0;
                float max_v = lp[0];
                for (int c = 1; c < impl_->n_cls; ++c) {
                    if (mask && !char_allowed_for_lang(impl_->vocab[c - 1], lang)) continue;
                    if (lp[c] > max_v) { max_v = lp[c]; best_c = c; }
                }
                if (best_c != 0 && best_c != prev) {
                    out.push_back({impl_->vocab[best_c - 1], t, max_v});
                    float z = 0.f;
                    for (int c = 0; c < impl_->n_cls; ++c) z += std::exp(lp[c] - max_v);
                    c_sum += 1.0f / z;
                    ++c_cnt;
                }
                prev = best_c;
            }
            return out;
        };

        float c_sum = 0.f; int c_cnt = 0;
        std::vector<Emit> emits = decode_greedy(use_mask, slice_lang, c_sum, c_cnt);

        // Majority-Latin fallback: if script head was uncertain (<0.50) yet the slice is >=80% Latin
        // with stray Indic glyph leaks, re-decode cleanly with English script mask.
        int n_latin = 0, n_indic = 0;
        for (const auto& e : emits) {
            if ((e.cp >= U'A' && e.cp <= U'Z') || (e.cp >= U'a' && e.cp <= U'z')) ++n_latin;
            else if (e.cp >= 0x0900 && e.cp <= 0x0D7F) ++n_indic;
        }
        if (!use_mask && n_latin >= 4 && n_indic > 0 && n_latin >= 4 * n_indic) {
            slice_lang = "en";
            use_mask = true;
            emits = decode_greedy(true, slice_lang, c_sum, c_cnt);
            n_indic = 0;
        }
        conf_sum += c_sum;
        conf_cnt += c_cnt;

        // Logit-guided CTC context disambiguation for noisy Latin/English prose (e.g., 1910s typewriter scans):
        // resolves ambiguous digit-in-word (shou1d->should, thi8->this, wi11->will) and mid-word case flips
        // ONLY when the neural network's own runner-up ASCII letter logit is within a tight margin.
        bool is_prose_en = (slice_lang == "en" || (n_latin >= 4 && n_indic == 0));
        if (is_prose_en) {
            for (const auto& e : emits) {
                if (e.cp == U'=' || e.cp == 0x2211 || e.cp == 0x222B) { is_prose_en = false; break; }
            }
        }
        if (is_prose_en && emits.size() >= 3) {
            auto is_lo = [](char32_t c) { return c >= U'a' && c <= U'z'; };
            auto is_hi = [](char32_t c) { return c >= U'A' && c <= U'Z'; };
            auto is_dg = [](char32_t c) { return c >= U'0' && c <= U'9'; };
            auto is_sep = [](char32_t c) { return c == 0 || c == U' ' || c == U'.' || c == U',' || c == U';' || c == U':' || c == U'?' || c == U'!'; };
            for (size_t k = 0; k < emits.size(); ++k) {
                char32_t cp = emits[k].cp;
                char32_t pv = (k > 0) ? emits[k - 1].cp : 0;
                char32_t pv2 = (k > 1) ? emits[k - 2].cp : 0;
                char32_t nx = (k + 1 < emits.size()) ? emits[k + 1].cp : 0;
                char32_t nx2 = (k + 2 < emits.size()) ? emits[k + 2].cp : 0;
                const float* lp = logits.data() + static_cast<size_t>(emits[k].t) * impl_->n_cls;

                if (is_dg(cp)) {
                    bool embedded = (is_lo(pv) && is_lo(nx)) ||
                                    (is_lo(pv) && is_lo(pv2) && (is_sep(nx) || is_dg(nx))) ||
                                    (is_sep(pv) && is_lo(nx) && is_lo(nx2)) ||
                                    (is_hi(pv) && is_lo(nx) && is_lo(nx2));
                    if (embedded) {
                        int best_lc = -1;
                        float best_lv = -1e30f;
                        for (int c = 1; c < impl_->n_cls; ++c) {
                            char32_t vc = impl_->vocab[c - 1];
                            if (is_lo(vc) && lp[c] > best_lv) { best_lv = lp[c]; best_lc = c; }
                        }
                        if (best_lc > 0 && (emits[k].max_v - best_lv) <= 2.5f) {
                            emits[k].cp = impl_->vocab[best_lc - 1];
                        }
                    }
                } else if (is_hi(cp) && is_lo(pv) && is_lo(nx)) {
                    char32_t target_lo = cp + 32;
                    for (int c = 1; c < impl_->n_cls; ++c) {
                        if (impl_->vocab[c - 1] == target_lo) {
                            if ((emits[k].max_v - lp[c]) <= 1.8f) emits[k].cp = target_lo;
                            break;
                        }
                    }
                }
            }

            // Logit-guided English word rescorer: for out-of-vocabulary lowercase/Title-case words (len >= 3),
            // check if 1-char (delta <= 2.6) or 2-char (each <= 1.8, sum <= 3.0) runner-up CTC letters form a valid word.
            const auto& lex = en_lexicon();
            if (!lex.empty()) {
                // Precompute ASCII letter class indices once per slice
                int lo_idx[26], hi_idx[26];
                for (int a = 0; a < 26; ++a) { lo_idx[a] = -1; hi_idx[a] = -1; }
                for (int c = 1; c < impl_->n_cls; ++c) {
                    char32_t vc = impl_->vocab[c - 1];
                    if (vc >= U'a' && vc <= U'z') lo_idx[vc - U'a'] = c;
                    else if (vc >= U'A' && vc <= U'Z') hi_idx[vc - U'A'] = c;
                }
                size_t pos = 0;
                while (pos < emits.size()) {
                    if (!is_lo(emits[pos].cp) && !is_hi(emits[pos].cp)) { ++pos; continue; }
                    size_t end = pos;
                    while (end < emits.size() && (is_lo(emits[end].cp) || is_hi(emits[end].cp))) ++end;
                    const size_t wlen = end - pos;
                    // Only touch lowercase, Title-case, or mostly-lowercase words (skip ALL-CAPS acronyms & words adjacent to digits)
                    int n_hi = 0;
                    for (size_t j = pos; j < end; ++j) if (is_hi(emits[j].cp)) ++n_hi;
                    const bool mostly_lo = (n_hi <= 1) || (n_hi == 2 && is_hi(emits[pos].cp) && wlen >= 4);
                    const bool adj_digit = (pos > 0 && is_dg(emits[pos - 1].cp)) || (end < emits.size() && is_dg(emits[end].cp));
                    if (wlen >= 3 && wlen <= 18 && mostly_lo && !adj_digit) {
                        const bool first_cap = is_hi(emits[pos].cp);
                        std::string word(wlen, ' ');
                        for (size_t j = 0; j < wlen; ++j) {
                            char32_t ch = emits[pos + j].cp;
                            word[j] = static_cast<char>(is_hi(ch) ? (ch + 32) : ch);
                        }
                        if (lex.find(word) == lex.end()) {
                            // Collect close runner-up letters at each position
                            struct Cand { size_t j; char ch; float cost; };
                            std::vector<Cand> cands;
                            for (size_t j = 0; j < wlen; ++j) {
                                const float* lp = logits.data() + static_cast<size_t>(emits[pos + j].t) * impl_->n_cls;
                                const float mv = emits[pos + j].max_v;
                                for (int a = 0; a < 26; ++a) {
                                    char ch = static_cast<char>('a' + a);
                                    if (ch == word[j]) continue;
                                    int ci = (j == 0 && first_cap) ? hi_idx[a] : lo_idx[a];
                                    if (ci <= 0) continue;
                                    float cost = mv - lp[ci];
                                    if (cost <= 3.5f) cands.push_back({j, ch, cost});
                                }
                            }
                            float best_cost = 1e9f;
                            std::string best_w;
                            // 1-char substitutions
                            for (const auto& cd : cands) {
                                std::string tw = word;
                                tw[cd.j] = cd.ch;
                                if (lex.find(tw) != lex.end() && cd.cost < best_cost) {
                                    best_cost = cd.cost;
                                    best_w = std::move(tw);
                                }
                            }
                            // 2-char substitutions (strictly bounded, only if no 1-char match)
                            if (best_w.empty() && wlen >= 4) {
                                for (size_t a = 0; a < cands.size(); ++a) {
                                    if (cands[a].cost > 1.8f) continue;
                                    for (size_t b = a + 1; b < cands.size(); ++b) {
                                        if (cands[b].j == cands[a].j || cands[b].cost > 1.8f) continue;
                                        float tot = cands[a].cost + cands[b].cost;
                                        if (tot > 3.0f || tot >= best_cost) continue;
                                        std::string tw = word;
                                        tw[cands[a].j] = cands[a].ch;
                                        tw[cands[b].j] = cands[b].ch;
                                        if (lex.find(tw) != lex.end()) {
                                            best_cost = tot;
                                            best_w = std::move(tw);
                                        }
                                    }
                                }
                            }
                            if (!best_w.empty()) {
                                for (size_t j = 0; j < wlen; ++j) {
                                    char ch = best_w[j];
                                    if (j == 0 && first_cap) ch = static_cast<char>(ch - 32);
                                    emits[pos + j].cp = static_cast<char32_t>(ch);
                                }
                            }
                        }
                    }
                    pos = end;
                }
            }
        }

        std::u32string raw;
        raw.reserve(emits.size());
        for (const auto& e : emits) raw.push_back(e.cp);
        return raw;
    };

    std::vector<float> sc_accum(impl_->n_lang, 0.f);
    float conf_sum = 0.f;
    int conf_cnt = 0;
    std::u32string full_raw;

    // RetNet was trained up to MAXW=512 (T<=128). For wider lines (e.g. dense 1-column CVs/books),
    // split cleanly at the whitest inter-word space within [pos+240, pos+480] so RoPE stays in-distribution.
    constexpr int kMaxChunk = 480;
    if (nw <= kMaxChunk) {
        full_raw = run_slice(0, nw, sc_accum, conf_sum, conf_cnt);
    } else {
        std::vector<int> col_ink(nw, 0);
        for (int x = 0; x < nw; ++x) {
            int s = 0;
            for (int r = 0; r < 32; ++r) s += (255 - resized[r * nw + x]);
            col_ink[x] = s;
        }
        int pos = 0;
        while (pos < nw) {
            int end = nw;
            if (nw - pos > kMaxChunk) {
                const int lo = pos + 240;
                const int hi = pos + kMaxChunk;
                int best_x = hi;
                int best_ink = col_ink[hi];
                // Prefer the widest/whitest inter-word gap using a 3-column window sum
                for (int x = hi - 1; x >= lo; --x) {
                    int w_ink = col_ink[x - 1] + col_ink[x] + col_ink[x + 1];
                    if (w_ink < best_ink) { best_ink = w_ink; best_x = x; }
                }
                end = best_x;
            }
            std::u32string part = run_slice(pos, end, sc_accum, conf_sum, conf_cnt);
            if (!part.empty()) {
                if (!full_raw.empty() && full_raw.back() != U' ' && part.front() != U' ')
                    full_raw.push_back(U' ');
                full_raw += part;
            }
            pos = end;
        }
    }

    int best_l = 0;
    for (int l = 1; l < impl_->n_lang; ++l)
        if (sc_accum[l] > sc_accum[best_l]) best_l = l;
    res.lang_id = best_l;
    if (best_l < static_cast<int>(impl_->langs.size())) res.lang = impl_->langs[best_l];

    res.text = encode_utf8(nfc(full_raw));
    res.confidence = conf_cnt ? (conf_sum / static_cast<float>(conf_cnt)) : 0.f;
    return res;
}

}  // namespace binnocr
