#include "vision/recognizer.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "core/kernels.h"
#include "core/model_file.h"
#include "text/letter_lm.h"
#include "text/unicode.h"

namespace binnocr {

namespace {

// Compact English Prefix Trie + Character 3-Gram Language Model (built once from models/en_lexicon.txt)
struct EnLexModel {
    static constexpr int kAlpha = 28;  // 0 = word boundary/BOS, 1..26 = 'a'..'z', 27 = word EOS
    std::vector<std::array<int32_t, 26>> trie;
    std::vector<uint8_t> is_word;
    std::array<float, kAlpha * kAlpha * kAlpha> tri_lp{};

    static int trigram_idx(int c1, int c2, int c3) {
        return (c1 * kAlpha + c2) * kAlpha + c3;
    }

    float char_lp(int c1, int c2, int c3) const {
        return tri_lp[trigram_idx(c1, c2, c3)];
    }

    void insert_word(const std::string& w) {
        int32_t node = 0;
        for (char ch : w) {
            if (ch < 'a' || ch > 'z') return;
            int idx = ch - 'a';
            int32_t nxt = trie[node][idx];
            if (nxt < 0) {
                nxt = static_cast<int32_t>(trie.size());
                trie[node][idx] = nxt;
                trie.push_back({});
                trie.back().fill(-1);
                is_word.push_back(0);
            }
            node = nxt;
        }
        is_word[node] = 1;
    }
};

const EnLexModel& en_lex_model() {
    static const EnLexModel model = []() {
        EnLexModel m;
        m.trie.push_back({});
        m.trie.back().fill(-1);
        m.is_word.push_back(0);

        std::array<double, EnLexModel::kAlpha * EnLexModel::kAlpha * EnLexModel::kAlpha> cnt{};
        cnt.fill(0.25);  // Laplace smoothing

        auto add_word = [&](const std::string& w) {
            for (unsigned char uc : w) {
                if (uc < 'a' || uc > 'z') return;
            }
            if (w.size() >= 2) m.insert_word(w);
            int c1 = 0, c2 = 0;
            for (char ch : w) {
                int c3 = (ch - 'a') + 1;
                cnt[EnLexModel::trigram_idx(c1, c2, c3)] += 1.0;
                c1 = c2;
                c2 = c3;
            }
            cnt[EnLexModel::trigram_idx(c1, c2, 27)] += 1.0;
        };

        static const char* kCore2[] = {
            "of","to","in","is","it","as","by","at","on","be","or","we","he","an","my","so","up","if","no","do","go","me","us","am"
        };
        for (const char* w : kCore2) add_word(w);

        m.trie.reserve(130000);
        m.is_word.reserve(130000);
        for (const std::string& w : english_words()) if (w.size() >= 3) add_word(w);

        for (int c1 = 0; c1 < EnLexModel::kAlpha; ++c1) {
            for (int c2 = 0; c2 < EnLexModel::kAlpha; ++c2) {
                double sum = 0.0;
                const int base = EnLexModel::trigram_idx(c1, c2, 0);
                for (int c3 = 0; c3 < EnLexModel::kAlpha; ++c3) sum += cnt[base + c3];
                const double log_sum = std::log(sum);
                for (int c3 = 0; c3 < EnLexModel::kAlpha; ++c3) {
                    m.tri_lp[base + c3] = static_cast<float>(std::log(cnt[base + c3]) - log_sum);
                }
            }
        }
        return m;
    }();
    return model;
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

// Thread-local reusable scratch buffers so per-line inference performs zero hot heap allocations.
struct RecScratch {
    std::vector<uint8_t> qx;
    std::vector<float> xmins, scales;
    std::vector<int32_t> yi;
    std::vector<float> patch;
    std::vector<float> tmp, qkv_out, attn_out, proj, ff;
    std::vector<float> rope_cos, rope_sin;
};
RecScratch& rec_scratch() {
    thread_local RecScratch s;
    return s;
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
              std::vector<float> sc, std::vector<float> bi = {}, int nhwc_kernel = 0) {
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
        if (nhwc_kernel > 0) {
            // Files store inputs as [channel][position]. Reorder to [position][channel], so that a patch of a
            // channels-last feature map is a few contiguous copies. The integer dot product does not change.
            const int nc = n / nhwc_kernel;
            std::vector<int8_t> row(n);
            for (int o = 0; o < m; ++o) {
                int8_t* w = unpacked.data() + static_cast<size_t>(o) * n;
                for (int c = 0; c < nc; ++c)
                    for (int k = 0; k < nhwc_kernel; ++k) row[k * nc + c] = w[c * nhwc_kernel + k];
                std::copy(row.begin(), row.end(), w);
            }
        }
        if (abits == 1) {
            bits = pack_bits(unpacked.data(), m, n);
        } else {
            // Wide layers go by table lookup, which saves a tenth under full load; both kernels give the same integers.
            if (m >= 384 && n <= 1024) bits = pack_bits(unpacked.data(), m, n);
            else bytes = pack_bytes(unpacked.data(), m, n);
        }
        scale = std::move(sc);
        bias = std::move(bi);
    }

    // W1A8 forward: x is [P, n] float, y is [P, m] float.
    void run_w1a8(const float* x, int P, float* y) const {
        auto& sc = rec_scratch();
        const size_t stride = byte_stride(n);
        sc.qx.resize(static_cast<size_t>(P) * stride);
        sc.xmins.resize(P);
        sc.scales.resize(P);
        quantize_minmax_u8(x, P, n, stride, sc.qx.data(), sc.xmins.data(), sc.scales.data());
        sc.yi.resize(static_cast<size_t>(P) * m);
        if (bits.n) w1a8_lut(bits, sc.qx.data(), stride, P, sc.yi.data());
        else w1a8(bytes, sc.qx.data(), stride, P, sc.yi.data());
        const bool has_bias = !bias.empty();
        const float* ws_p = w_sum.data();
        const float* sc_p = scale.data();
        const float* bi_p = has_bias ? bias.data() : nullptr;
        for (int p = 0; p < P; ++p) {
            const float lo = sc.xmins[p], s = sc.scales[p];
            const int32_t* yip = sc.yi.data() + static_cast<size_t>(p) * m;
            float* yp = y + static_cast<size_t>(p) * m;
            if (bi_p) {
                for (int o = 0; o < m; ++o)
                    yp[o] = (lo * ws_p[o] + s * static_cast<float>(yip[o])) * sc_p[o] + bi_p[o];
            } else {
                for (int o = 0; o < m; ++o)
                    yp[o] = (lo * ws_p[o] + s * static_cast<float>(yip[o])) * sc_p[o];
            }
        }
    }

    // W1A1 forward: x_bits is [P, bit_stride(n)] packed bits, y is [P, m] float.
    void run_w1a1(const uint8_t* x_bits, size_t stride, int P, float* y) const {
        auto& sc = rec_scratch();
        sc.yi.resize(static_cast<size_t>(P) * m);
        w1a1(bits, x_bits, stride, P, sc.yi.data());
        const bool has_bias = !bias.empty();
        const float* sc_p = scale.data();
        const float* bi_p = has_bias ? bias.data() : nullptr;
        for (int p = 0; p < P; ++p) {
            const int32_t* yip = sc.yi.data() + static_cast<size_t>(p) * m;
            float* yp = y + static_cast<size_t>(p) * m;
            if (bi_p) {
                for (int o = 0; o < m; ++o) yp[o] = static_cast<float>(yip[o]) * sc_p[o] + bi_p[o];
            } else {
                for (int o = 0; o < m; ++o) yp[o] = static_cast<float>(yip[o]) * sc_p[o];
            }
        }
    }

    // Convenience for 1D linear layers: handles both abits == 8 and abits == 1 (with optional shift).
    void run_linear(const float* x, int P, float* y, const std::vector<float>* shift = nullptr) const {
        if (abits == 8) {
            run_w1a8(x, P, y);
        } else {
            const size_t stride = bit_stride(n);
            auto& sc = rec_scratch();
            sc.qx.assign(static_cast<size_t>(P) * stride, 0);
            for (int p = 0; p < P; ++p) {
                const float* xp = x + static_cast<size_t>(p) * n;
                uint8_t* bp = sc.qx.data() + static_cast<size_t>(p) * stride;
                for (int i = 0; i < n; ++i) {
                    float v = shift ? (xp[i] - (*shift)[i]) : xp[i];
                    if (v >= 0.0f) bp[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
                }
            }
            run_w1a1(sc.qx.data(), stride, P, y);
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
        mat.init(mf, p + ".w", abits, copy_f32(mf, p + ".scale"), copy_f32(mf, p + ".bias"), abits == 8 ? 9 : 0);
        prelu = copy_f32(mf, p + ".prelu");
    }

    // W1A8, channels last: x is [H, W, in_c], y is [H/sh, W/sw, out_c]. Works row by row to stay in cache.
    void run_w1a8(const float* x, int H, int W, std::vector<float>& y) const {
        const int OH = H / sh, OW = W / sw, K = in_c * 9;
        const size_t row = static_cast<size_t>(W) * in_c, stride = byte_stride(K);
        const float inv_area = 1.0f / static_cast<float>(sh * sw);
        auto& sc = rec_scratch();
        y.resize(static_cast<size_t>(OH) * OW * out_c);
        sc.qx.resize(static_cast<size_t>(std::min(OW, patch_tile(stride))) * stride);
        sc.xmins.resize(OW);
        sc.scales.resize(OW);
        sc.yi.resize(static_cast<size_t>(OW) * out_c);
        sc.tmp.resize(in_c);
        const float *ws = mat.w_sum.data(), *al = mat.scale.data(), *bi = mat.bias.data(), *pr = prelu.data();
        const int tile = patch_tile(stride);
        sc.patch.resize(2 * static_cast<size_t>(H) * W);  // smallest and largest value of every pixel
        float *lo_px = sc.patch.data(), *hi_px = lo_px + static_cast<size_t>(H) * W;
        pixel_ranges(x, H * W, in_c, lo_px, hi_px);
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ow += tile) {
                const int n = std::min(tile, OW - ow);
                quantize_patches3x3(x, H, W, in_c, lo_px, hi_px, oh * sh - 1, ow * sw - 1, sw, n, sc.qx.data(), stride, sc.xmins.data() + ow, sc.scales.data() + ow);
                w1a8(mat.bytes, sc.qx.data(), stride, n, sc.yi.data() + static_cast<size_t>(ow) * out_c);
            }
            for (int ow = 0; ow < OW; ++ow) {
                const int32_t* __restrict yi = sc.yi.data() + static_cast<size_t>(ow) * out_c;
                float* __restrict yo = y.data() + (static_cast<size_t>(oh) * OW + ow) * out_c;
                const float lo = sc.xmins[ow], st = sc.scales[ow];
                // Shortcut: average over the stride window, repeated when the block widens.
                const float* h = x + static_cast<size_t>(oh * sh) * row + static_cast<size_t>(ow * sw) * in_c;
                if (sh * sw > 1) {
                    float* __restrict t = sc.tmp.data();
                    std::fill_n(t, in_c, 0.f);
                    for (int dh = 0; dh < sh; ++dh)
                        for (int dw = 0; dw < sw; ++dw) {
                            const float* __restrict src = h + dh * row + static_cast<size_t>(dw) * in_c;
                            for (int c = 0; c < in_c; ++c) t[c] += src[c];
                        }
                    for (int c = 0; c < in_c; ++c) t[c] *= inv_area;
                    h = t;
                }
                for (int c0 = 0; c0 < out_c; c0 += in_c)
                    finish_w1a8(yi + c0, lo, st, ws + c0, al + c0, bi + c0, h, pr + c0, std::min(in_c, out_c - c0), yo + c0);
            }
        }
    }

    // W1A1. Input x: NCHW [in_c, H, W], output y: NCHW [out_c, H/sh, W/sw].
    void run(const float* x, int H, int W, std::vector<float>& y) const {
        const int OH = H / sh, OW = W / sw;
        const int P = OH * OW;
        const int K = in_c * 9;
        const size_t in_plane = static_cast<size_t>(H) * W;
        const size_t out_plane = static_cast<size_t>(OH) * OW;
        const float inv_area = 1.0f / static_cast<float>(sh * sw);
        y.resize(static_cast<size_t>(out_c) * out_plane);

        // W1A1 path: binarize(x - shift), pad with -1 (bit 0).
        std::vector<float> conv_out(static_cast<size_t>(P) * out_c);
        {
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

        for (int oc = 0; oc < out_c; ++oc) {
            const int ic = oc % in_c;
            const float* xc = x + static_cast<size_t>(ic) * in_plane;
            const float pr = prelu[oc];
            float* yc = y.data() + static_cast<size_t>(oc) * out_plane;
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

// S = g * S + outer(k, v) and y += q * S for a square S, in strips of 32 columns that stay in registers.
void retain(float* S, const float* k, const float* q, const float* v, float* y, float g, int n) {
    int c = 0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 vg = _mm256_set1_ps(g);
    for (; c + 32 <= n; c += 32) {
        const __m256 v0 = _mm256_loadu_ps(v + c), v1 = _mm256_loadu_ps(v + c + 8), v2 = _mm256_loadu_ps(v + c + 16), v3 = _mm256_loadu_ps(v + c + 24);
        __m256 y0 = _mm256_loadu_ps(y + c), y1 = _mm256_loadu_ps(y + c + 8), y2 = _mm256_loadu_ps(y + c + 16), y3 = _mm256_loadu_ps(y + c + 24);
        for (int r = 0; r < n; ++r) {
            float* s = S + static_cast<size_t>(r) * static_cast<size_t>(n) + c;
            const __m256 kk = _mm256_broadcast_ss(k + r), qq = _mm256_broadcast_ss(q + r);
            const __m256 s0 = _mm256_fmadd_ps(kk, v0, _mm256_mul_ps(vg, _mm256_loadu_ps(s)));
            const __m256 s1 = _mm256_fmadd_ps(kk, v1, _mm256_mul_ps(vg, _mm256_loadu_ps(s + 8)));
            const __m256 s2 = _mm256_fmadd_ps(kk, v2, _mm256_mul_ps(vg, _mm256_loadu_ps(s + 16)));
            const __m256 s3 = _mm256_fmadd_ps(kk, v3, _mm256_mul_ps(vg, _mm256_loadu_ps(s + 24)));
            _mm256_storeu_ps(s, s0), _mm256_storeu_ps(s + 8, s1), _mm256_storeu_ps(s + 16, s2), _mm256_storeu_ps(s + 24, s3);
            y0 = _mm256_fmadd_ps(qq, s0, y0), y1 = _mm256_fmadd_ps(qq, s1, y1), y2 = _mm256_fmadd_ps(qq, s2, y2), y3 = _mm256_fmadd_ps(qq, s3, y3);
        }
        _mm256_storeu_ps(y + c, y0), _mm256_storeu_ps(y + c + 8, y1), _mm256_storeu_ps(y + c + 16, y2), _mm256_storeu_ps(y + c + 24, y3);
    }
#endif
    if (c == n) return;
    for (int r = 0; r < n; ++r) {
        float* s = S + static_cast<size_t>(r) * static_cast<size_t>(n);
        for (int e = c; e < n; ++e) s[e] = g * s[e] + k[r] * v[e], y[e] += q[r] * s[e];
    }
}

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

    // In-place update of x: [T, D]. Uses precomputed RoPE cos/sin [T, hd/2] in RecScratch.
    void run(std::vector<float>& x, int T, const float* rope_cos, const float* rope_sin) const {
        const int hd = D / heads;
        const int half_hd = hd / 2;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hd));
        auto& sc = rec_scratch();
        sc.tmp.resize(static_cast<size_t>(T) * D);
        sc.qkv_out.resize(static_cast<size_t>(T) * 3 * D);
        sc.attn_out.assign(static_cast<size_t>(T) * D, 0.f);
        sc.proj.resize(static_cast<size_t>(T) * D);
        sc.ff.resize(static_cast<size_t>(T) * 2 * D);

        n1.run(x.data(), T, D, sc.tmp.data());
        qkv.run_linear(sc.tmp.data(), T, sc.qkv_out.data(), abits == 1 ? &ai : nullptr);

        // Exact O(T) bidirectional RetNet retention with fused row-major S update & qr @ S read.
        std::vector<float> S(static_cast<size_t>(hd) * hd);
        std::vector<float> qr(hd), kr(hd);

        for (int h = 0; h < heads; ++h) {
            const bool causal = h < heads / 2;
            const float g = gam[causal ? h : (h - heads / 2)];
            std::fill(S.begin(), S.end(), 0.f);
            for (int step = 0; step < T; ++step) {
                const int t = causal ? step : (T - 1 - step);
                const float* row = sc.qkv_out.data() + static_cast<size_t>(t) * 3 * D;
                const float* q_raw = row + h * hd;
                const float* k_raw = row + D + h * hd;
                const float* v_raw = row + 2 * D + h * hd;
                const float* cs_t = rope_cos + static_cast<size_t>(t) * half_hd;
                const float* sn_t = rope_sin + static_cast<size_t>(t) * half_hd;
                for (int j = 0; j < half_hd; ++j) {
                    const float cs = cs_t[j], sn = sn_t[j];
                    const float qu = q_raw[2 * j], qv = q_raw[2 * j + 1];
                    const float ku = k_raw[2 * j], kv = k_raw[2 * j + 1];
                    qr[2 * j] = (qu * cs - qv * sn) * inv_sqrt_d;
                    qr[2 * j + 1] = (qu * sn + qv * cs) * inv_sqrt_d;
                    kr[2 * j] = ku * cs - kv * sn;
                    kr[2 * j + 1] = ku * sn + kv * cs;
                }

                float* __restrict yt = sc.attn_out.data() + static_cast<size_t>(t) * D + h * hd;
                retain(S.data(), kr.data(), qr.data(), v_raw, yt, g, hd);
            }
        }

        // Output projection + residual
        n3.run(sc.attn_out.data(), T, D, sc.tmp.data());
        o.run_linear(sc.tmp.data(), T, sc.proj.data(), abits == 1 ? &ao : nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += sc.proj[i];

        // FFN + residual
        n2.run(x.data(), T, D, sc.tmp.data());
        f1.run_linear(sc.tmp.data(), T, sc.ff.data(), abits == 1 ? &af : nullptr);
        if (abits == 8) {
            for (float& v : sc.ff) if (v < 0.f) v = 0.f;
        } else {
            std::vector<float> ff_n(sc.ff.size());
            n4.run(sc.ff.data(), T, 2 * D, ff_n.data());
            sc.ff.swap(ff_n);
        }
        f2.run_linear(sc.ff.data(), T, sc.proj.data(), abits == 1 ? &ag : nullptr);
        for (size_t i = 0; i < x.size(); ++i) x[i] += sc.proj[i];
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
            dst[y * nw + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
        }
    }
    return dst;
}

}  // namespace

std::vector<uint8_t> line_input(const uint8_t* gray, int w, int h) {
    int nw = 0;
    return resize_to_32(gray, w, h, nw);
}

bool char_allowed_for_lang(char32_t cp, const std::string& lang);

struct Recognizer::Impl {
    std::vector<std::vector<uint8_t>> allowed;  // [n_lang][n_cls]: may this language use the output class?
    bool ok = false;
    size_t file_bytes = 0;
    std::string mixer;
    int C2 = 48, C3 = 96, D = 112, L = 4, k = 5, abits = 8, heads = 4;
    int n_cls = 0, n_lang = 0;
    bool head_i8 = true;
    std::vector<std::string> langs;
    std::u32string vocab;

    // Stem: 32 x 1 x 3 x 3
    std::vector<float> stem_wt, stem_b, stem_prelu;  // stem_wt: [9][32]
    std::vector<Block2dW> b2, b3;
    std::vector<float> down_shift;
    BinMat down;
    std::vector<float> script_w, script_b;
    std::vector<RetNetBlockW> mix_retnet;
    std::vector<Conv1BlockW> mix_conv;
    LayerNormW norm;
    std::vector<float> head_w_f32;
    FloatPanels head_panels;
    LetterLM letters;
    std::vector<float> head_b;

    void forward(const uint8_t* gray, int w, std::vector<float>& logits, std::vector<float>& sc_out) const {
        const int W = ((w + 3) / 4) * 4;
        // 1. Input normalization: 1 - px / 255, padded right with white (0.0)
        std::vector<float> inp(static_cast<size_t>(32) * W, 0.f);
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < w; ++c) inp[r * W + c] = 1.0f - static_cast<float>(gray[r * w + c]) / 255.0f;
        }

        // 2. Stem: Conv2d(1, 32, 3, stride=2, pad=1) + fused BN + PReLU -> [32, 16, W/2]
        const int H1 = 16, W1 = W / 2;
        const bool nhwc = abits == 8;  // W1A8 keeps channels last from here to `down`; W1A1 keeps them first
        std::vector<float> cur(static_cast<size_t>(32) * H1 * W1);
        for (int oh = 0; oh < H1; ++oh) {
            for (int ow = 0; ow < W1; ++ow) {
                float acc[32];
                std::copy_n(stem_b.data(), 32, acc);
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = oh * 2 - 1 + kh;
                    if (ih < 0 || ih >= 32) continue;
                    for (int kw_i = 0; kw_i < 3; ++kw_i) {
                        const int iw = ow * 2 - 1 + kw_i;
                        if (iw < 0 || iw >= W) continue;
                        const float v = inp[static_cast<size_t>(ih) * W + iw];
                        const float* __restrict kw = stem_wt.data() + (kh * 3 + kw_i) * 32;
                        for (int oc = 0; oc < 32; ++oc) acc[oc] += kw[oc] * v;
                    }
                }
                for (int oc = 0; oc < 32; ++oc) acc[oc] = acc[oc] >= 0.f ? acc[oc] : acc[oc] * stem_prelu[oc];
                const size_t p = static_cast<size_t>(oh) * W1 + ow;
                if (nhwc) std::copy_n(acc, 32, cur.data() + p * 32);
                else for (int oc = 0; oc < 32; ++oc) cur[static_cast<size_t>(oc) * H1 * W1 + p] = acc[oc];
            }
        }

        // 3. b2: [32, 16, W/2] -> [C2, 8, W/4]
        std::vector<float> nxt;
        int H = H1, CW = W1;
        for (const auto& blk : b2) {
            nhwc ? blk.run_w1a8(cur.data(), H, CW, nxt) : blk.run(cur.data(), H, CW, nxt);
            H /= blk.sh; CW /= blk.sw;
            cur.swap(nxt);
        }

        // 4. b3: [C2, 8, W/4] -> [C3, 4, W/4]
        for (const auto& blk : b3) {
            nhwc ? blk.run_w1a8(cur.data(), H, CW, nxt) : blk.run(cur.data(), H, CW, nxt);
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
                for (int r = 0; r < 4; ++r)
                    std::memcpy(dst + r * C3, cur.data() + (static_cast<size_t>(r) * T + t) * C3, C3 * sizeof(float));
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
            const int hd = D / heads;
            const int half_hd = hd / 2;
            auto& sc = rec_scratch();
            sc.rope_cos.resize(static_cast<size_t>(valid_T) * half_hd);
            sc.rope_sin.resize(static_cast<size_t>(valid_T) * half_hd);
            std::vector<float> freqs(half_hd);
            for (int j = 0; j < half_hd; ++j)
                freqs[j] = 1.0f / std::pow(100.0f, static_cast<float>(2 * j) / static_cast<float>(hd));
            for (int t = 0; t < valid_T; ++t) {
                float* cs_t = sc.rope_cos.data() + static_cast<size_t>(t) * half_hd;
                float* sn_t = sc.rope_sin.data() + static_cast<size_t>(t) * half_hd;
                const float tf = static_cast<float>(t);
                for (int j = 0; j < half_hd; ++j) {
                    const float ang = tf * freqs[j];
                    cs_t[j] = std::cos(ang);
                    sn_t[j] = std::sin(ang);
                }
            }
            for (const auto& blk : mix_retnet) blk.run(h, valid_T, sc.rope_cos.data(), sc.rope_sin.data());
        } else {
            for (const auto& blk : mix_conv) blk.run(h, valid_T);
        }

        // 8. Final norm + CTC head
        std::vector<float> hn(static_cast<size_t>(valid_T) * D);
        norm.run(h.data(), valid_T, D, hn.data());
        logits.resize(static_cast<size_t>(valid_T) * n_cls);
        if (head_i8) {
            head_panels.run(hn.data(), valid_T, head_b.data(), logits.data());
        } else {
            for (int t = 0; t < valid_T; ++t) {
                const float* hp = hn.data() + static_cast<size_t>(t) * D;
                float* lp = logits.data() + static_cast<size_t>(t) * n_cls;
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
    const std::string folder = model_path.substr(0, model_path.find_last_of('/') + 1);
    set_word_list_folder(folder);
    LetterLM letters;
    letters.load(folder + "indic_letters.bin");  // optional
    ModelFile mf;
    if (!mf.load_file(model_path, err)) return false;
    try {
        auto im = std::make_unique<Impl>();
        im->letters = std::move(letters);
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

        const auto stem_w = copy_f32(mf, "stem.w");
        im->stem_wt.resize(stem_w.size());
        for (int oc = 0; oc < 32; ++oc)
            for (int j = 0; j < 9; ++j) im->stem_wt[j * 32 + oc] = stem_w[oc * 9 + j];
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
        im->down.init(mf, "down.w", im->abits, copy_f32(mf, "down.scale"), copy_f32(mf, "down.bias"),
                      im->abits == 8 ? 4 : 0);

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
            im->head_panels.init(tv.as_i8(), copy_f32(mf, "head.scale").data(), im->n_cls, im->D);
        } else {
            im->head_w_f32 = copy_f32(mf, "head.w");
        }
        for (const auto& l : im->langs) {
            auto& ok = im->allowed.emplace_back(im->n_cls, 1);
            for (int c = 1; c < im->n_cls; ++c) ok[c] = char_allowed_for_lang(im->vocab[c - 1], l);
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
    // Danda and double danda sit in the Devanagari block but end sentences in most Indic scripts.
    if (cp == 0x0964 || cp == 0x0965) return lang != "en";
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

RecResult Recognizer::recognize_twice(const uint8_t* gray, int w, int h, const std::string& force_lang) const {
    RecResult r = recognize(gray, w, h, force_lang);
    if (r.confidence < kSure && r.text.size() >= 3) second_look(gray, w, h, r, force_lang);
    return r;
}

bool Recognizer::second_look(const uint8_t* gray, int w, int h, RecResult& first, const std::string& force_lang) const {
    if (w < 8 || h < 6) return false;
    const int W = static_cast<int>(static_cast<float>(w) * 1.12f + 0.5f);
    std::vector<uint8_t> wide(static_cast<size_t>(W) * static_cast<size_t>(h));
    const float step = static_cast<float>(w) / static_cast<float>(W);
    for (int x = 0; x < W; ++x) {
        const float at = std::clamp((static_cast<float>(x) + 0.5f) * step - 0.5f, 0.f, static_cast<float>(w - 1));
        const int i = std::min(static_cast<int>(at), w - 2);
        const float f = at - static_cast<float>(i);
        for (int y = 0; y < h; ++y) {
            const uint8_t* row = gray + static_cast<size_t>(y) * static_cast<size_t>(w) + i;
            wide[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = static_cast<uint8_t>((1.f - f) * row[0] + f * row[1] + 0.5f);
        }
    }
    RecResult b = recognize(wide.data(), W, h, force_lang);
    if (b.confidence <= first.confidence + 0.005f) return false;
    if (b.text.size() * 10 < first.text.size() * 7 || b.text.size() * 7 > first.text.size() * 10) return false;  // another length: one of them lost a part
    first = std::move(b);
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
        const int T = static_cast<int>(logits.size()) / impl_->n_cls;
        // The script comes from the language head and the letters together: a script pays for every frame whose best
        // letter it does not allow. The language head alone takes short Indic words for English.
        std::string slice_lang;
        bool use_mask = false;
        if (!force_lang.empty()) {
            slice_lang = force_lang;
            use_mask = true;
            for (int l = 0; l < impl_->n_lang; ++l) sc_accum[l] += sc[l];
        } else if (impl_->n_lang > 1 && !impl_->langs.empty()) {
            const int nl = std::min(impl_->n_lang, static_cast<int>(impl_->langs.size()));
            constexpr float kHead = 0.5f;  // the language head is overconfident on short words
            const auto& ok = impl_->allowed;  // [n_lang][n_cls]
            std::vector<float> score(nl);
            for (int l = 0; l < nl; ++l) score[l] = kHead * sc[l];
            for (int t = 0; t < T; ++t) {
                // Only classes near the top matter: frames whose best letter is allowed everywhere cost nothing.
                const float* lp = logits.data() + static_cast<size_t>(t) * impl_->n_cls;
                const int top = static_cast<int>(std::max_element(lp, lp + impl_->n_cls) - lp);
                for (int l = 0; l < nl; ++l) {
                    if (ok[l][top]) continue;
                    float mine = lp[0];
                    for (int c = 1; c < impl_->n_cls; ++c)
                        if (ok[l][c] && lp[c] > mine) mine = lp[c];
                    score[l] -= lp[top] - mine;
                }
            }
            const int bl = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
            float z = 0.f;
            for (int l = 0; l < nl; ++l) z += std::exp(score[l] - score[bl]);
            for (int l = 0; l < nl; ++l) sc_accum[l] += score[l];
            if (1.0f / z > 0.50f) {
                slice_lang = impl_->langs[bl];
                use_mask = true;
            }
        }

        struct Emit { char32_t cp; int t; float max_v; };
        auto build_allowed = [&](bool mask, const std::string& lang) -> std::vector<uint8_t> {
            std::vector<uint8_t> ok(impl_->n_cls, 1);
            if (mask) {
                for (int c = 1; c < impl_->n_cls; ++c)
                    ok[c] = char_allowed_for_lang(impl_->vocab[c - 1], lang) ? 1 : 0;
            }
            return ok;
        };
        auto decode_greedy = [&](bool mask, const std::string& lang, float& c_sum, int& c_cnt) -> std::vector<Emit> {
            const auto allowed = build_allowed(mask, lang);
            std::vector<Emit> out;
            c_sum = 0.f; c_cnt = 0;
            int prev = 0;
            for (int t = 0; t < T; ++t) {
                const float* lp = logits.data() + static_cast<size_t>(t) * impl_->n_cls;
                int best_c = 0;
                float max_v = lp[0];
                for (int c = 1; c < impl_->n_cls; ++c) {
                    if (!allowed[c]) continue;
                    if (lp[c] > max_v) { max_v = lp[c]; best_c = c; }
                }
                if (best_c != 0 && best_c != prev) {
                    out.push_back({impl_->vocab[best_c - 1], t, max_v});
                    float z = 0.f;
                    const float cutoff = max_v - 16.f;
                    for (int c = 0; c < impl_->n_cls; ++c)
                        if (lp[c] >= cutoff) z += std::exp(lp[c] - max_v);
                    c_sum += 1.0f / std::max(z, 1.0f);
                    ++c_cnt;
                }
                prev = best_c;
            }
            return out;
        };

        // CTC prefix search over the likely letters of every frame, with a letter model inside of words.
        auto decode_letters = [&](const LetterLM::Script& lm, bool mask, const std::string& lang) -> std::vector<Emit> {
            constexpr float kLm = 0.35f, kLetter = 0.5f;
            constexpr size_t kBeams = 8, kTop = 6;
            const auto allowed = build_allowed(mask, lang);
            struct Beam { std::vector<Emit> out; float blank = -1e9f, end = -1e9f, lm = 0; uint32_t last = LetterLM::kStart; bool word = false; float score() const { return add(blank, end) + lm; } static float add(float a, float b) { const float m = std::max(a, b); return m < -1e8f ? m : m + std::log1p(std::exp(std::min(a, b) - m)); } };
            const auto inside = [&](char32_t cp) { return LetterLM::letter(cp) && (static_cast<uint32_t>(cp) & ~0x7Fu) == lm.base; };
            std::vector<Beam> beams(1);
            beams[0].blank = 0;
            std::vector<std::pair<float, int>> top;
            for (int t = 0; t < T; ++t) {
                const float* lp = logits.data() + static_cast<size_t>(t) * impl_->n_cls;
                top.clear();
                float best = lp[0];
                for (int c = 1; c < impl_->n_cls; ++c) if (allowed[c]) best = std::max(best, lp[c]);
                float z = 0;
                for (int c = 0; c < impl_->n_cls; ++c) if ((c == 0 || allowed[c]) && lp[c] > best - 16.f) { z += std::exp(lp[c] - best); if (c && lp[c] > best - 9.f) top.emplace_back(lp[c], c); }
                const float norm = best + std::log(z), blank = lp[0] - norm;
                if (blank > -0.0005f) { for (auto& b : beams) b.blank = Beam::add(b.blank, b.end) + blank, b.end = -1e9f; continue; }
                if (top.size() > kTop) std::partial_sort(top.begin(), top.begin() + kTop, top.end(), std::greater<>()), top.resize(kTop);
                std::map<std::u32string, Beam> next;
                for (const auto& b : beams) {
                    std::u32string s;
                    for (const auto& e : b.out) s += e.cp;
                    const float all = Beam::add(b.blank, b.end);
                    auto stay = [&]() -> Beam& { auto [it, fresh] = next.try_emplace(s, b); if (fresh) it->second.blank = it->second.end = -1e9f; return it->second; };
                    { Beam& q = stay(); q.blank = Beam::add(q.blank, all + blank); }
                    for (const auto& [v, c] : top) {
                        const char32_t cp = impl_->vocab[c - 1];
                        const float p = v - norm;
                        const bool again = !b.out.empty() && b.out.back().cp == cp;
                        if (again) { Beam& q = stay(); q.end = Beam::add(q.end, b.end + p); }
                        const float from = again ? b.blank : all;
                        if (from < -1e8f) continue;
                        auto [it, fresh] = next.try_emplace(s + cp, b);
                        Beam& q = it->second;
                        if (fresh) {
                            q.blank = q.end = -1e9f;
                            q.out.push_back({cp, t, v});
                            if (inside(cp)) {
                                const uint32_t letter = static_cast<uint32_t>(cp) & 0x7F;
                                q.lm += kLm * lm.lp(b.last, letter) + kLetter;
                                q.last = (b.last << 7 | letter) & 0x1FFFFF, q.word = true;
                            } else {
                                if (b.word) q.lm += kLm * lm.lp(b.last, LetterLM::kEdge);
                                q.last = LetterLM::kStart, q.word = false;
                            }
                        }
                        q.end = Beam::add(q.end, from + p);
                    }
                }
                beams.clear();
                for (auto& [s, b] : next) beams.push_back(std::move(b));
                if (beams.size() > kBeams) std::partial_sort(beams.begin(), beams.begin() + kBeams, beams.end(), [](const Beam& a, const Beam& b) { return a.score() > b.score(); }), beams.resize(kBeams);
            }
            for (auto& b : beams) if (b.word) b.lm += kLm * lm.lp(b.last, LetterLM::kEdge);
            return std::max_element(beams.begin(), beams.end(), [](const Beam& a, const Beam& b) { return a.score() < b.score(); })->out;
        };

        auto decode_ctc_beam = [&](bool mask, const std::string& lang, float& c_sum, int& c_cnt) -> std::vector<Emit> {
            const auto allowed = build_allowed(mask, lang);
            const EnLexModel& lm = en_lex_model();
            constexpr int kBeam = 8;
            constexpr int kTopK = 6;
            constexpr float kNegInf = -1e30f;
            auto lse = [](float a, float b) -> float {
                if (a <= kNegInf * 0.5f) return b;
                if (b <= kNegInf * 0.5f) return a;
                const float m = std::max(a, b);
                return m + std::log1p(std::exp(-std::abs(a - b)));
            };
            struct Beam {
                std::vector<int> seq;
                std::vector<int> emit_t;
                uint64_t hash = 14695981039346656037ULL;
                float p_b = kNegInf, p_nb = kNegInf, p_ctc = kNegInf;
                int32_t trie_node = 0;
                uint16_t word_len = 0, n_upper = 0;
                bool first_upper = false, prev_digit = false;
                uint8_t c1 = 0, c2 = 0;
                float lm_score = 0.f;
                float total() const { return p_ctc + lm_score; }
            };
            auto flush_word = [&](Beam& b) {
                if (b.word_len > 0) {
                    if (!b.prev_digit && b.n_upper <= 1) {
                        b.lm_score += 0.14f * lm.char_lp(b.c1, b.c2, 27);
                    }
                    if (!b.prev_digit && b.word_len >= 3 && b.word_len <= 18 && b.trie_node > 0 && lm.is_word[b.trie_node]) {
                        if (b.n_upper == 0 || (b.n_upper == 1 && b.first_upper)) {
                            b.lm_score += (b.word_len >= 5) ? 1.45f : 1.10f;
                        }
                    }
                    b.trie_node = 0; b.word_len = 0; b.n_upper = 0;
                    b.first_upper = false; b.c1 = 0; b.c2 = 0;
                }
            };
            auto advance_lm = [&](Beam& b, char32_t cp) {
                if ((cp >= U'a' && cp <= U'z') || (cp >= U'A' && cp <= U'Z')) {
                    const bool is_u = (cp >= U'A' && cp <= U'Z');
                    const int c3 = static_cast<int>(is_u ? (cp - U'A') : (cp - U'a')) + 1;
                    if (b.word_len == 0) b.first_upper = is_u;
                    if (is_u) ++b.n_upper;
                    ++b.word_len;
                    if (b.trie_node >= 0 && b.n_upper <= 1 && !b.prev_digit) {
                        b.trie_node = lm.trie[b.trie_node][c3 - 1];
                        if (b.trie_node >= 0) b.lm_score += 0.04f;
                    } else {
                        b.trie_node = -1;
                    }
                    if (b.n_upper <= 1 && !b.prev_digit) {
                        b.lm_score += 0.12f * lm.char_lp(b.c1, b.c2, c3);
                        b.c1 = b.c2;
                        b.c2 = static_cast<uint8_t>(c3);
                    }
                } else {
                    const bool is_dg = (cp >= U'0' && cp <= U'9');
                    if (is_dg) b.prev_digit = true;
                    flush_word(b);
                    b.prev_digit = is_dg;
                }
            };

            std::vector<Beam> beams(1);
            beams[0].p_b = 0.f;
            beams[0].p_ctc = 0.f;

            std::vector<float> frame_pmax(T, 0.f);
            std::vector<float> logp(impl_->n_cls, kNegInf);
            std::vector<std::pair<float, int>> topc;
            topc.reserve(impl_->n_cls);

            for (int t = 0; t < T; ++t) {
                const float* lp = logits.data() + static_cast<size_t>(t) * impl_->n_cls;
                float max_v = lp[0];
                for (int c = 1; c < impl_->n_cls; ++c) {
                    if (!allowed[c]) continue;
                    if (lp[c] > max_v) max_v = lp[c];
                }
                const float exp_cut = max_v - 16.f;
                const float top_cut = max_v - 5.5f;
                float z = (lp[0] >= exp_cut) ? std::exp(lp[0] - max_v) : 0.f;
                topc.clear();
                for (int c = 1; c < impl_->n_cls; ++c) {
                    if (!allowed[c]) continue;
                    const float lc = lp[c];
                    if (lc >= exp_cut) z += std::exp(lc - max_v);
                    if (lc >= top_cut) topc.emplace_back(lc, c);
                }
                const float log_z = max_v + std::log(std::max(z, 1e-12f));
                frame_pmax[t] = 1.0f / std::max(z, 1.0f);
                logp[0] = lp[0] - log_z;
                for (auto& kv : topc) kv.first -= log_z;
                if (static_cast<int>(topc.size()) > kTopK) {
                    std::partial_sort(topc.begin(), topc.begin() + kTopK, topc.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    topc.resize(kTopK);
                }

                std::vector<Beam> next_beams;
                next_beams.reserve(beams.size() * (topc.size() + 2));
                auto merge_beam = [&](const std::vector<int>& seq, uint64_t h, const Beam& proto,
                                      float add_b, float add_nb, bool apply_lm, char32_t emit_cp, int emit_t_new) {
                    for (auto& nb : next_beams) {
                        if (nb.hash == h && nb.seq == seq) {
                            nb.p_b = lse(nb.p_b, add_b);
                            nb.p_nb = lse(nb.p_nb, add_nb);
                            nb.p_ctc = lse(nb.p_b, nb.p_nb);
                            return;
                        }
                    }
                    Beam nb = proto;
                    nb.seq = seq;
                    nb.hash = h;
                    if (emit_t_new >= 0) nb.emit_t.push_back(emit_t_new);
                    if (apply_lm) advance_lm(nb, emit_cp);
                    nb.p_b = add_b;
                    nb.p_nb = add_nb;
                    nb.p_ctc = lse(nb.p_b, nb.p_nb);
                    next_beams.push_back(std::move(nb));
                };

                for (const auto& b : beams) {
                    // Blank step preserves collapsed sequence and LM state
                    merge_beam(b.seq, b.hash, b, b.p_ctc + logp[0], kNegInf, false, 0, -1);
                    for (const auto& [lp_c, c] : topc) {
                        if (!b.seq.empty() && b.seq.back() == c) {
                            // Extend non-blank run without duplicating character
                            merge_beam(b.seq, b.hash, b, kNegInf, b.p_nb + lp_c, false, 0, -1);
                            // Emit genuine double letter only via blank bridge (b.p_b)
                            if (b.p_b > kNegInf * 0.5f) {
                                std::vector<int> ns = b.seq;
                                ns.push_back(c);
                                uint64_t nh = (b.hash ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
                                merge_beam(ns, nh, b, kNegInf, b.p_b + lp_c, true, impl_->vocab[c - 1], t);
                            }
                        } else {
                            std::vector<int> ns = b.seq;
                            ns.push_back(c);
                            uint64_t nh = (b.hash ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
                            merge_beam(ns, nh, b, kNegInf, b.p_ctc + lp_c, true, impl_->vocab[c - 1], t);
                        }
                    }
                }
                if (static_cast<int>(next_beams.size()) > kBeam) {
                    std::partial_sort(next_beams.begin(), next_beams.begin() + kBeam, next_beams.end(),
                                      [](const Beam& a, const Beam& b) { return a.total() > b.total(); });
                    next_beams.resize(kBeam);
                }
                beams = std::move(next_beams);
            }

            size_t best_idx = 0;
            float best_sc = -1e30f;
            for (size_t i = 0; i < beams.size(); ++i) {
                flush_word(beams[i]);
                if (beams[i].total() > best_sc) { best_sc = beams[i].total(); best_idx = i; }
            }
            const auto& win = beams[best_idx];
            std::vector<Emit> out;
            out.reserve(win.seq.size());
            c_sum = 0.f; c_cnt = 0;
            for (size_t i = 0; i < win.seq.size(); ++i) {
                int t_em = (i < win.emit_t.size()) ? win.emit_t[i] : 0;
                const float* lp = logits.data() + static_cast<size_t>(t_em) * impl_->n_cls;
                const int cls = win.seq[i];
                out.push_back({impl_->vocab[cls - 1], t_em, lp[cls]});
                c_sum += frame_pmax[t_em];
                ++c_cnt;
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

        // Doubtful lines of an Indic script: search again with the letter model of the script.
        if (n_indic >= 2 && n_indic > n_latin && c_cnt && c_sum < 0.985f * static_cast<float>(c_cnt)) {
            std::map<uint32_t, int> blocks;
            for (const auto& e : emits) if (LetterLM::letter(e.cp)) ++blocks[static_cast<uint32_t>(e.cp) & ~0x7Fu];
            const auto main = std::max_element(blocks.begin(), blocks.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
            if (const auto* lm = main == blocks.end() ? nullptr : impl_->letters.find(main->first + 5)) emits = decode_letters(*lm, use_mask, slice_lang);
        }

        // Upgrade English/Latin non-math prose lines from 1-step greedy to K=8 CTC Prefix Beam Search
        // with Trie Lexicon Prefix/Word + Char 3-Gram LM bonuses (handles insertions/deletions/splits).
        bool is_prose_en = (slice_lang == "en" || (n_latin >= 4 && n_indic == 0));
        if (is_prose_en) {
            for (const auto& e : emits) {
                if (e.cp == U'=' || e.cp == 0x2211 || e.cp == 0x222B) { is_prose_en = false; break; }
            }
        }
        if (is_prose_en && T > 0 && en_lex_model().trie.size() > 1) {
            emits = decode_ctc_beam(use_mask, slice_lang, c_sum, c_cnt);
        }
        conf_sum += c_sum;
        conf_cnt += c_cnt;

        // Post-beam logit-guided digit-in-word (shou1d->should) and mid-word case polish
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
        }

        // Lexicon-constrained word correction (typewriter/old-scan confusions: 1eg1slators -> legislators,
        // Bome -> some). For each out-of-lexicon word span, search per-character logit alternatives at the
        // emit frame through the lexicon trie and take the cheapest in-lexicon word within a logit budget.
        // Digits embedded in letter words must be replaced; pure-letter words get a tighter budget so
        // correct proper nouns survive.
        if (is_prose_en && emits.size() >= 3 && en_lex_model().trie.size() > 1) {
            const EnLexModel& lm = en_lex_model();
            auto is_lo = [](char32_t c) { return c >= U'a' && c <= U'z'; };
            auto is_hi = [](char32_t c) { return c >= U'A' && c <= U'Z'; };
            auto is_dg = [](char32_t c) { return c >= U'0' && c <= U'9'; };
            auto is_wc = [&](char32_t c) { return is_lo(c) || is_hi(c) || is_dg(c); };
            auto lex_has = [&](const std::u32string& w) -> bool {
                int32_t node = 0;
                for (char32_t c : w) {
                    const char32_t l = is_hi(c) ? c + 32 : c;
                    if (!is_lo(l)) return false;
                    node = lm.trie[node][l - U'a'];
                    if (node < 0) return false;
                }
                return node > 0 && lm.is_word[node];
            };
            size_t a = 0;
            while (a < emits.size()) {
                if (!is_wc(emits[a].cp)) { ++a; continue; }
                size_t b = a;
                while (b < emits.size() && is_wc(emits[b].cp)) ++b;
                const size_t n = b - a;
                int n_dg = 0, n_up = 0;
                for (size_t k = a; k < b; ++k) {
                    if (is_dg(emits[k].cp)) ++n_dg;
                    if (is_hi(emits[k].cp)) ++n_up;
                }
                std::u32string cur;
                for (size_t k = a; k < b; ++k) cur.push_back(emits[k].cp);
                const bool first_up = is_hi(emits[a].cp);
                const bool case_ok = (n_up == 0) || (n_up == 1 && first_up);
                const size_t min_n = (n_dg > 0) ? 2 : 3;
                const bool skip = n < min_n || n > 18 || n_dg * 2 > static_cast<int>(n) ||
                                  (n == 2 && n_dg != 1) ||
                                  !case_ok || (n_dg == 0 && lex_has(cur));
                if (!skip) {
                    const float per_char = (n_dg > 0) ? 4.5f : 2.2f;
                    const float budget = (n_dg > 0) ? 9.0f : 3.0f;
                    const int max_sub = (n_dg > 0) ? std::max(3, n_dg + 1) : 2;
                    // Per-position candidates: (lowercase letter, cost); original letter costs 0
                    std::vector<std::vector<std::pair<char32_t, float>>> cand(n);
                    for (size_t k = 0; k < n; ++k) {
                        const Emit& e = emits[a + k];
                        const float* lp = logits.data() + static_cast<size_t>(e.t) * impl_->n_cls;
                        const char32_t orig_l = is_hi(e.cp) ? e.cp + 32 : e.cp;
                        if (is_lo(orig_l)) cand[k].push_back({orig_l, 0.f});
                        // Typewriter / worn-type digit-for-letter confusions at a fixed cost, since the
                        // model is often confidently wrong on them (logit gap alone never recovers them).
                        if (is_dg(e.cp)) {
                            static const char* kConf[10] = {"o", "li", "z", "", "d", "s", "b", "", "s", "g"};
                            for (const char* q = kConf[e.cp - U'0']; *q; ++q)
                                cand[k].push_back({static_cast<char32_t>(*q), 1.0f});
                        }
                        std::vector<std::pair<float, char32_t>> alts;
                        for (int c = 1; c < impl_->n_cls; ++c) {
                            char32_t vc = impl_->vocab[c - 1];
                            if (is_hi(vc)) vc += 32;
                            if (!is_lo(vc) || vc == orig_l) continue;
                            const float gap = e.max_v - lp[c];
                            if (gap <= per_char) alts.push_back({gap, vc});
                        }
                        std::sort(alts.begin(), alts.end());
                        // Collapse case duplicates, keep best 4
                        int kept = 0;
                        for (const auto& [g, vc] : alts) {
                            bool dup = false;
                            for (const auto& cc : cand[k]) if (cc.first == vc) { dup = true; break; }
                            if (dup) continue;
                            cand[k].push_back({vc, std::max(0.05f, g)});
                            if (++kept >= 4) break;
                        }
                    }
                    std::u32string best_w, path(n, U'a');
                    float best_cost = budget + 1e-3f;
                    std::function<void(size_t, int32_t, float, int)> dfs = [&](size_t k, int32_t node, float cost, int subs) {
                        if (cost >= best_cost || subs > max_sub) return;
                        if (k == n) {
                            if (lm.is_word[node]) { best_cost = cost; best_w = path; }
                            return;
                        }
                        for (const auto& [lc, c_cost] : cand[k]) {
                            const int32_t nx = lm.trie[node][lc - U'a'];
                            if (nx < 0) continue;
                            path[k] = lc;
                            dfs(k + 1, nx, cost + c_cost, subs + (c_cost > 0.f ? 1 : 0));
                        }
                    };
                    dfs(0, 0, 0.f, 0);
                    if (!best_w.empty()) {
                        for (size_t k = 0; k < n; ++k) {
                            char32_t c = best_w[k];
                            if (k == 0 && first_up) c -= 32;
                            emits[a + k].cp = c;
                        }
                    }
                }
                a = b;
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
                // The middle of the whitest seven columns: as wide as a word space, while the gap between two letters of clean
                // print is just as white but narrower. The last of several equal places wins.
                const int lo = pos + 240, hi = pos + kMaxChunk;
                auto ink = [&](int x) { int w = 0; for (int k = std::max(0, x - 3); k <= std::min(nw - 1, x + 3); ++k) w += col_ink[k]; return w; };
                int best = ink(hi - 1);
                end = hi - 1;
                for (int x = hi - 2; x >= lo; --x) if (const int w = ink(x); w < best) best = w, end = x;
                int from = end;
                while (from > lo && ink(from - 1) == best) --from;
                end = (from + end + 1) / 2;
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

bool english_word(const std::string& w) {
    const EnLexModel& m = en_lex_model();
    int32_t node = 0;
    for (char c : w) {
        if (c < 'a' || c > 'z') return false;
        node = m.trie[static_cast<size_t>(node)][static_cast<size_t>(c - 'a')];
        if (node <= 0) return false;
    }
    return node > 0 && m.is_word[static_cast<size_t>(node)] != 0;
}

float english_ratio(const std::string& text) {
    const EnLexModel& m = en_lex_model();
    size_t words = 0, known = 0;
    auto end = [&](const std::string& w) {
        if (w.size() < 3) return;
        ++words;
        int32_t node = 0;
        for (char c : w) {
            node = c >= 'a' && c <= 'z' ? m.trie[static_cast<size_t>(node)][static_cast<size_t>(c - 'a')] : -1;
            if (node <= 0) return;
        }
        known += m.is_word[static_cast<size_t>(node)] != 0;
    };
    std::string w;
    for (unsigned char c : text + " ") {
        if (c > ' ') { w.push_back(static_cast<char>(std::tolower(c))); continue; }
        // Punctuation around a word does not count; symbols inside it make it unknown.
        size_t a = 0, b = w.size();
        while (a < b && std::ispunct(static_cast<unsigned char>(w[a]))) ++a;
        while (b > a && std::ispunct(static_cast<unsigned char>(w[b - 1]))) --b;
        if (!std::all_of(w.begin() + static_cast<long>(a), w.begin() + static_cast<long>(b), [](unsigned char q) { return std::isdigit(q) || q == '.' || q == ',' || q == '-' || q == '/'; }))
            end(w.substr(a, b - a));
        w.clear();
    }
    return words < 4 ? 1.f : static_cast<float>(known) / static_cast<float>(words);
}

}  // namespace binnocr
