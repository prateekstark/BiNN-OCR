#include "vision/math_rec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "core/kernels.h"
#include "core/model_file.h"

namespace binnocr {

namespace {

int json_int(std::string_view s, std::string_view key, int def = 0) {
    const std::string pat = "\"" + std::string(key) + "\":";
    auto p = s.find(pat);
    if (p == std::string_view::npos) return def;
    p += pat.size();
    return std::atoi(std::string(s.substr(p, 16)).c_str());
}

// Parse a JSON array of strings (handles escaped \" and \\ cleanly).
std::vector<std::string> parse_json_vocab(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    while (i < n && s[i] != '[') ++i;
    if (i >= n) return out;
    ++i;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
        if (i >= n || s[i] == ']') break;
        if (s[i] != '"') { ++i; continue; }
        ++i;
        std::string tok;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                ++i;
                if (s[i] == 'n') tok.push_back('\n');
                else if (s[i] == 't') tok.push_back('\t');
                else if (s[i] == 'r') tok.push_back('\r');
                else tok.push_back(s[i]);
            } else {
                tok.push_back(s[i]);
            }
            ++i;
        }
        if (i < n && s[i] == '"') ++i;
        out.push_back(std::move(tok));
    }
    return out;
}

std::vector<float> copy_f32(const ModelFile& mf, const std::string& name) {
    const auto& tv = mf.require(name, DType::F32);
    std::vector<float> v(tv.numel());
    std::memcpy(v.data(), tv.data, v.size() * sizeof(float));
    return v;
}

struct BinMatW1A8 {
    int m = 0, n = 0;
    BytePanels bytes;
    std::vector<float> w_sum;
    std::vector<float> scale;
    std::vector<float> bias;

    void init(const ModelFile& mf, const std::string& w_name,
              std::vector<float> sc, std::vector<float> bi = {}) {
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
        bytes = pack_bytes(unpacked.data(), m, n);
        scale = std::move(sc);
        bias = std::move(bi);
    }

    // Apply to `positions` rows of float input X (positions * n) -> Y (positions * m).
    void matmul(const float* x, int positions, float* y) const {
        const size_t stride = byte_stride(n);
        std::vector<uint8_t> qx(static_cast<size_t>(positions) * stride, 0);
        std::vector<float> x_min(positions), x_step(positions);
        for (int p = 0; p < positions; ++p) {
            const float* xr = x + static_cast<size_t>(p) * n;
            float mn = xr[0], mx = xr[0];
            for (int i = 1; i < n; ++i) {
                if (xr[i] < mn) mn = xr[i];
                if (xr[i] > mx) mx = xr[i];
            }
            float step = (mx - mn) / 255.f;
            if (step < 1e-8f) step = 1e-8f;
            const float inv = 1.f / step;
            x_min[p] = mn;
            x_step[p] = step;
            uint8_t* qr = qx.data() + static_cast<size_t>(p) * stride;
            for (int i = 0; i < n; ++i) {
                int v = static_cast<int>(std::lround((xr[i] - mn) * inv));
                qr[i] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
        std::vector<int32_t> yi(static_cast<size_t>(positions) * m);
        w1a8(bytes, qx.data(), stride, positions, yi.data());
        const bool has_bias = !bias.empty();
        for (int p = 0; p < positions; ++p) {
            const int32_t* yr = yi.data() + static_cast<size_t>(p) * m;
            float* out = y + static_cast<size_t>(p) * m;
            const float mn = x_min[p], st = x_step[p];
            for (int o = 0; o < m; ++o) {
                float v = (static_cast<float>(yr[o]) * st + mn * w_sum[o]) * scale[o];
                if (has_bias) v += bias[o];
                out[o] = v;
            }
        }
    }
};

struct LayerNormParam {
    std::vector<float> w, b;
    void load(const ModelFile& mf, const std::string& p) {
        w = copy_f32(mf, p + ".w");
        b = copy_f32(mf, p + ".b");
    }
    void apply(const float* x, int rows, int d, float* y) const {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * d;
            float* yr = y + static_cast<size_t>(r) * d;
            float mean = 0.f;
            for (int i = 0; i < d; ++i) mean += xr[i];
            mean /= static_cast<float>(d);
            float var = 0.f;
            for (int i = 0; i < d; ++i) {
                float df = xr[i] - mean;
                var += df * df;
            }
            const float inv = 1.f / std::sqrt(var / static_cast<float>(d) + 1e-5f);
            for (int i = 0; i < d; ++i) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
        }
    }
};

struct EncBlock {
    int ci = 0, co = 0, sh = 1, sw = 1;
    BinMatW1A8 conv;
    std::vector<float> prelu;
};

struct DecBlock {
    LayerNormParam n1, n2, n3;
    BinMatW1A8 sqkv, so, cq, ckv, co, f1, f2;
};

std::vector<float> sin_pos_1d(int len, int dim) {
    std::vector<float> pe(static_cast<size_t>(len) * dim, 0.f);
    for (int p = 0; p < len; ++p) {
        for (int i = 0; i < dim; i += 2) {
            float div = std::exp(static_cast<float>(i) * (-std::log(10000.f) / static_cast<float>(dim)));
            float ang = static_cast<float>(p) * div;
            pe[static_cast<size_t>(p) * dim + i] = std::sin(ang);
            if (i + 1 < dim) pe[static_cast<size_t>(p) * dim + i + 1] = std::cos(ang);
        }
    }
    return pe;
}

std::vector<float> sin_pos_2d(int H, int W, int dim) {
    const int half = dim / 2;
    auto py = sin_pos_1d(H, half);
    auto px = sin_pos_1d(W, half);
    std::vector<float> pe(static_cast<size_t>(H) * W * dim);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float* dst = pe.data() + static_cast<size_t>(y * W + x) * dim;
            std::memcpy(dst, py.data() + static_cast<size_t>(y) * half, half * sizeof(float));
            std::memcpy(dst + half, px.data() + static_cast<size_t>(x) * half, half * sizeof(float));
        }
    }
    return pe;
}

// 3x3 Conv2d on NCHW float -> NCHW float using BinMatW1A8 (im2col in NHWC order).
std::vector<float> run_enc_block(const EncBlock& blk, const std::vector<float>& in,
                                 int H, int W, int& outH, int& outW) {
    outH = (H + blk.sh - 1) / blk.sh;
    outW = (W + blk.sw - 1) / blk.sw;
    const int positions = outH * outW;
    const int kdim = blk.ci * 9;
    std::vector<float> cols(static_cast<size_t>(positions) * kdim, 0.f);
    for (int oy = 0; oy < outH; ++oy) {
        const int iy0 = oy * blk.sh - 1;
        for (int ox = 0; ox < outW; ++ox) {
            const int ix0 = ox * blk.sw - 1;
            float* dst = cols.data() + static_cast<size_t>(oy * outW + ox) * kdim;
            for (int c = 0; c < blk.ci; ++c) {
                const float* ch = in.data() + static_cast<size_t>(c) * H * W;
                float* cd = dst + c * 9;
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = iy0 + ky;
                    if (iy < 0 || iy >= H) continue;
                    const float* row = ch + iy * W;
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = ix0 + kx;
                        if (ix >= 0 && ix < W) cd[ky * 3 + kx] = row[ix];
                    }
                }
            }
        }
    }
    std::vector<float> y_nhwc(static_cast<size_t>(positions) * blk.co);
    blk.conv.matmul(cols.data(), positions, y_nhwc.data());

    // Residual shortcut (avg_pool2d if stride != 1, channel repeat if co != ci) + PReLU
    std::vector<float> out(static_cast<size_t>(blk.co) * outH * outW);
    for (int c = 0; c < blk.co; ++c) {
        const int sc = c % blk.ci;
        const float* src_ch = in.data() + static_cast<size_t>(sc) * H * W;
        const float a = blk.prelu[c];
        float* dst_ch = out.data() + static_cast<size_t>(c) * outH * outW;
        for (int oy = 0; oy < outH; ++oy) {
            for (int ox = 0; ox < outW; ++ox) {
                float res = 0.f;
                if (blk.sh == 1 && blk.sw == 1) {
                    res = src_ch[oy * W + ox];
                } else {
                    float s = 0.f;
                    int cnt = 0;
                    for (int dy = 0; dy < blk.sh; ++dy) {
                        const int iy = oy * blk.sh + dy;
                        if (iy >= H) continue;
                        for (int dx = 0; dx < blk.sw; ++dx) {
                            const int ix = ox * blk.sw + dx;
                            if (ix < W) { s += src_ch[iy * W + ix]; ++cnt; }
                        }
                    }
                    res = cnt > 0 ? s / static_cast<float>(cnt) : 0.f;
                }
                float v = y_nhwc[static_cast<size_t>(oy * outW + ox) * blk.co + c] + res;
                dst_ch[oy * outW + ox] = v >= 0.f ? v : a * v;
            }
        }
    }
    return out;
}

std::string detokenize_latex(const std::vector<std::string>& toks) {
    std::string out;
    std::string prev;
    for (const auto& t : toks) {
        if (!prev.empty() && prev[0] == '\\' && prev.size() > 1 &&
            std::isalpha(static_cast<unsigned char>(prev[1]))) {
            if (!t.empty() && std::isalpha(static_cast<unsigned char>(t[0]))) {
                out.push_back(' ');
            }
        }
        out += t;
        prev = t;
    }
    // Canonicalize formatting macros (\mathrm{fn} -> \fn, strip \displaystyle)
    static const char* kFns[] = {"log", "ln", "sin", "cos", "tan", "exp", "lim", "max", "min", "det", "sup", "inf"};
    for (const char* fn : kFns) {
        const std::string from = std::string("\\mathrm{") + fn + "}";
        const std::string to = std::string("\\") + fn;
        size_t pos = 0;
        while ((pos = out.find(from, pos)) != std::string::npos) {
            out.replace(pos, from.size(), to);
            pos += to.size();
        }
    }
    for (const char* strip : {"\\displaystyle ", "\\displaystyle", "\\bf "}) {
        const std::string s(strip);
        size_t pos = 0;
        while ((pos = out.find(s, pos)) != std::string::npos) out.erase(pos, s.size());
    }
    return out;
}

}  // namespace

struct MathRecognizer::Impl {
    int D = 256, L = 4, heads = 4, V = 0, H = 64, W_max = 384;
    int bos_id = 1, eos_id = 2, pad_id = 0;
    std::vector<std::string> vocab;

    std::vector<float> stem_w, stem_b, stem_prelu;
    std::vector<EncBlock> enc;
    LayerNormParam enc_norm;

    std::vector<float> tok_emb;  // dequantized (V, D) for fast lookup
    std::vector<DecBlock> dec;
    LayerNormParam dec_norm;

    std::vector<int8_t> head_w;
    std::vector<float> head_scale, head_b;
    bool ready = false;
};

MathRecognizer::MathRecognizer() : impl_(std::make_unique<Impl>()) {}
MathRecognizer::~MathRecognizer() = default;
MathRecognizer::MathRecognizer(MathRecognizer&&) noexcept = default;
MathRecognizer& MathRecognizer::operator=(MathRecognizer&&) noexcept = default;

bool MathRecognizer::loaded() const { return impl_ && impl_->ready; }
int MathRecognizer::vocab_size() const { return impl_ ? impl_->V : 0; }
int MathRecognizer::hidden_dim() const { return impl_ ? impl_->D : 0; }

void MathRecognizer::load(const std::string& binn_path) {
    ModelFile mf;
    std::string err;
    if (!mf.load_file(binn_path, &err)) {
        throw std::runtime_error("MathRecognizer: failed to load " + binn_path + ": " + err);
    }
    const std::string_view meta = mf.require("meta.json", DType::UTF8).as_utf8();
    impl_->D = json_int(meta, "D", 256);
    impl_->L = json_int(meta, "L", 4);
    impl_->heads = json_int(meta, "heads", 4);
    impl_->V = json_int(meta, "V", 0);
    impl_->H = json_int(meta, "H", 64);
    impl_->W_max = json_int(meta, "W_max", 384);
    impl_->bos_id = json_int(meta, "bos_id", 1);
    impl_->eos_id = json_int(meta, "eos_id", 2);
    impl_->pad_id = json_int(meta, "pad_id", 0);
    impl_->vocab = parse_json_vocab(mf.require("vocab.json", DType::UTF8).as_utf8());
    if (impl_->V <= 0) impl_->V = static_cast<int>(impl_->vocab.size());

    impl_->stem_w = copy_f32(mf, "stem.w");
    impl_->stem_b = copy_f32(mf, "stem.b");
    impl_->stem_prelu = copy_f32(mf, "stem.prelu");

    const int enc_cfg[6][4] = {
        {32, 64, 2, 2}, {64, 64, 1, 1},
        {64, 128, 2, 2}, {128, 128, 1, 1},
        {128, impl_->D, 2, 1}, {impl_->D, impl_->D, 1, 1},
    };
    impl_->enc.resize(6);
    for (int i = 0; i < 6; ++i) {
        std::string p = "enc." + std::to_string(i);
        auto& b = impl_->enc[i];
        b.ci = enc_cfg[i][0]; b.co = enc_cfg[i][1];
        b.sh = enc_cfg[i][2]; b.sw = enc_cfg[i][3];
        b.conv.init(mf, p + ".w", copy_f32(mf, p + ".scale"), copy_f32(mf, p + ".bias"));
        b.prelu = copy_f32(mf, p + ".prelu");
    }
    impl_->enc_norm.load(mf, "enc_norm");

    // Dequantize token embedding into float table (~420 KB RAM)
    {
        const auto& tv = mf.require("tok_emb.w", DType::I8);
        auto sc = copy_f32(mf, "tok_emb.scale");
        impl_->tok_emb.resize(static_cast<size_t>(impl_->V) * impl_->D);
        const auto* qw = reinterpret_cast<const int8_t*>(tv.data);
        for (int v = 0; v < impl_->V; ++v) {
            const float s = sc[v];
            for (int d = 0; d < impl_->D; ++d) {
                impl_->tok_emb[static_cast<size_t>(v) * impl_->D + d] =
                    static_cast<float>(qw[static_cast<size_t>(v) * impl_->D + d]) * s;
            }
        }
    }

    impl_->dec.resize(impl_->L);
    for (int i = 0; i < impl_->L; ++i) {
        std::string p = "dec." + std::to_string(i);
        auto& b = impl_->dec[i];
        b.n1.load(mf, p + ".n1");
        b.sqkv.init(mf, p + ".sqkv.w", copy_f32(mf, p + ".sqkv.alpha"));
        b.so.init(mf, p + ".so.w", copy_f32(mf, p + ".so.alpha"));
        b.n2.load(mf, p + ".n2");
        b.cq.init(mf, p + ".cq.w", copy_f32(mf, p + ".cq.alpha"));
        b.ckv.init(mf, p + ".ckv.w", copy_f32(mf, p + ".ckv.alpha"));
        b.co.init(mf, p + ".co.w", copy_f32(mf, p + ".co.alpha"));
        b.n3.load(mf, p + ".n3");
        b.f1.init(mf, p + ".f1.w", copy_f32(mf, p + ".f1.alpha"));
        b.f2.init(mf, p + ".f2.w", copy_f32(mf, p + ".f2.alpha"));
    }
    impl_->dec_norm.load(mf, "dec_norm");

    {
        const auto& tv = mf.require("head.w", DType::I8);
        impl_->head_w.resize(tv.numel());
        std::memcpy(impl_->head_w.data(), tv.data, tv.numel());
        impl_->head_scale = copy_f32(mf, "head.scale");
        impl_->head_b = copy_f32(mf, "head.b");
    }
    impl_->ready = true;
}

MathResult MathRecognizer::recognize(const uint8_t* gray, int w, int h, int max_tokens) const {
    MathResult res;
    if (!loaded() || !gray || w <= 0 || h <= 0) return res;

    // 0. Normalize shaded/yellowed paper background to pure 255 white so phone photos & old_scans_math
    //    match BiMathNet's clean white-background training distribution before border trimming!
    std::vector<uint8_t> norm_buf(gray, gray + static_cast<size_t>(w) * h);
    {
        int hist[256] = {};
        for (uint8_t v : norm_buf) ++hist[v];
        const int tot = static_cast<int>(norm_buf.size());
        int acc = 0, fg = 0, bg = 255;
        for (int i = 0; i < 256; ++i) { acc += hist[i]; if (acc >= tot / 30) { fg = i; break; } }
        acc = 0;
        for (int i = 0; i < 256; ++i) { acc += hist[i]; if (acc >= (tot * 4) / 5) { bg = i; break; } }
        if (bg - fg > 20 && (bg < 245 || fg > 18)) {
            const float lo = static_cast<float>(fg);
            const float hi = lo + 0.85f * static_cast<float>(bg - fg);
            const float inv = 255.0f / std::max(1.0f, hi - lo);
            for (uint8_t& v : norm_buf) {
                float u = (static_cast<float>(v) - lo) * inv;
                v = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(u)), 0, 255));
            }
        }
    }
    const uint8_t* src_g = norm_buf.data();

    // 1. Trim white borders (matching prepare_math.py)
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (src_g[y * w + x] < 235) {
                if (x < x0) x0 = x;
                if (x > x1) x1 = x;
                if (y < y0) y0 = y;
                if (y > y1) y1 = y;
            }
        }
    }
    if (x1 < x0 || y1 < y0) return res;
    x0 = std::max(0, x0 - 4);
    y0 = std::max(0, y0 - 4);
    x1 = std::min(w - 1, x1 + 4);
    y1 = std::min(h - 1, y1 + 4);
    const int cw = x1 - x0 + 1;
    const int ch = y1 - y0 + 1;

    float scale = 56.f / static_cast<float>(ch);
    int nw = std::max(8, static_cast<int>(std::lround(cw * scale)));
    int nh = 56;
    if (nw > impl_->W_max - 8) {
        scale = static_cast<float>(impl_->W_max - 8) / static_cast<float>(cw);
        nw = impl_->W_max - 8;
        nh = std::max(12, static_cast<int>(std::lround(ch * scale)));
    }
    const int W = std::clamp(((nw + 8 + 7) / 8) * 8, 32, impl_->W_max);
    const int H = impl_->H;
    std::vector<float> img(static_cast<size_t>(H) * W, 0.f);  // 0=white, 1=ink
    const int y_off = (H - nh) / 2;
    const int x_off = (W - nw) / 2;

    for (int dy = 0; dy < nh; ++dy) {
        const float sy = (static_cast<float>(dy) + 0.5f) * static_cast<float>(ch) / static_cast<float>(nh) - 0.5f;
        const int iy0 = std::clamp(static_cast<int>(std::floor(sy)), 0, ch - 1);
        const int iy1 = std::min(ch - 1, iy0 + 1);
        const float fy = std::clamp(sy - static_cast<float>(iy0), 0.f, 1.f);
        for (int dx = 0; dx < nw; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * static_cast<float>(cw) / static_cast<float>(nw) - 0.5f;
            const int ix0 = std::clamp(static_cast<int>(std::floor(sx)), 0, cw - 1);
            const int ix1 = std::min(cw - 1, ix0 + 1);
            const float fx = std::clamp(sx - static_cast<float>(ix0), 0.f, 1.f);
            float p00 = src_g[(y0 + iy0) * w + (x0 + ix0)];
            float p01 = src_g[(y0 + iy0) * w + (x0 + ix1)];
            float p10 = src_g[(y0 + iy1) * w + (x0 + ix0)];
            float p11 = src_g[(y0 + iy1) * w + (x0 + ix1)];
            float p = (p00 * (1.f - fx) + p01 * fx) * (1.f - fy) +
                      (p10 * (1.f - fx) + p11 * fx) * fy;
            img[(y_off + dy) * W + (x_off + dx)] = 1.f - p / 255.f;
        }
    }

    // 2. Stem: Conv2d(1, 32, 3, stride=2, pad=1) + fused BN + PReLU
    int curH = (H + 1) / 2, curW = (W + 1) / 2;
    std::vector<float> feat(static_cast<size_t>(32) * curH * curW, 0.f);
    for (int oc = 0; oc < 32; ++oc) {
        const float* kw = impl_->stem_w.data() + oc * 9;
        const float b = impl_->stem_b[oc];
        const float a = impl_->stem_prelu[oc];
        float* dst = feat.data() + static_cast<size_t>(oc) * curH * curW;
        for (int oy = 0; oy < curH; ++oy) {
            for (int ox = 0; ox < curW; ++ox) {
                float s = b;
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = oy * 2 + ky - 1;
                    if (iy < 0 || iy >= H) continue;
                    for (int kx = 0; kx < 3; ++kx) {
                        const int ix = ox * 2 + kx - 1;
                        if (ix >= 0 && ix < W) s += img[iy * W + ix] * kw[ky * 3 + kx];
                    }
                }
                dst[oy * curW + ox] = s >= 0.f ? s : a * s;
            }
        }
    }

    // 3. 1-bit 2D Encoder blocks
    for (const auto& blk : impl_->enc) {
        int nh2 = 0, nw2 = 0;
        feat = run_enc_block(blk, feat, curH, curW, nh2, nw2);
        curH = nh2;
        curW = nw2;
    }

    // 4. Flatten (D, curH, curW) -> (S, D) + 2D pos emb + LayerNorm
    const int D = impl_->D;
    const int S = curH * curW;
    std::vector<float> mem_in(static_cast<size_t>(S) * D);
    auto pe2d = sin_pos_2d(curH, curW, D);
    for (int y = 0; y < curH; ++y) {
        for (int x = 0; x < curW; ++x) {
            const int s = y * curW + x;
            for (int d = 0; d < D; ++d) {
                mem_in[static_cast<size_t>(s) * D + d] =
                    feat[static_cast<size_t>(d) * S + s] + pe2d[static_cast<size_t>(s) * D + d];
            }
        }
    }
    std::vector<float> mem(static_cast<size_t>(S) * D);
    impl_->enc_norm.apply(mem_in.data(), S, D, mem.data());

    // Precompute cross-attention K and V for each decoder layer: (L, S, 2D)
    std::vector<std::vector<float>> cross_kv(impl_->L);
    for (int l = 0; l < impl_->L; ++l) {
        cross_kv[l].resize(static_cast<size_t>(S) * 2 * D);
        impl_->dec[l].ckv.matmul(mem.data(), S, cross_kv[l].data());
    }

    // 5. KV-cached autoregressive Beam=3 search with length normalization & repetition guard
    const int nH = impl_->heads;
    const int hd = D / nH;
    const float inv_sqrt_hd = 1.f / std::sqrt(static_cast<float>(hd));
    auto pe1d = sin_pos_1d(max_tokens + 2, D);

    auto has_rep_loop = [](const std::vector<int>& ids) -> bool {
        const size_t L_id = ids.size();
        if (L_id < 7) return false;
        bool rep1 = true;
        for (size_t k = 1; k < 7; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1]) { rep1 = false; break; }
        if (rep1) return true;
        if (L_id >= 10) {
            bool rep2 = true;
            for (size_t k = 0; k < 8; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1 - (k % 2)]) { rep2 = false; break; }
            if (rep2) return true;
        }
        if (L_id >= 12) {
            bool rep3 = true;
            for (size_t k = 0; k < 9; ++k) if (ids[L_id - 1 - k] != ids[L_id - 1 - (k % 3)]) { rep3 = false; break; }
            if (rep3) return true;
        }
        return false;
    };

    struct Beam {
        int last_tok = 1;
        float logp = 0.f;
        float prob_sum = 0.f;
        bool done = false;
        std::vector<int> ids;
        std::vector<std::vector<float>> self_k, self_v;
        float norm_score() const {
            return logp / std::pow(static_cast<float>(ids.size() + 1), 0.65f);
        }
    };

    constexpr int kBeam = 3;
    std::vector<Beam> beams(1);
    beams[0].last_tok = impl_->bos_id;
    beams[0].self_k.resize(impl_->L);
    beams[0].self_v.resize(impl_->L);

    std::vector<float> x(D), xn(D), qkv(3 * D), attn_out(D), proj(D), ff1(2 * D), logits(impl_->V);

    for (int step = 0; step < max_tokens; ++step) {
        bool any_active = false;
        for (const auto& bm : beams) if (!bm.done) { any_active = true; break; }
        if (!any_active) break;

        struct Cand { int bidx; int tok; float logp; float prob; };
        std::vector<Cand> cands;
        std::vector<Beam> next_beams;

        for (int bi = 0; bi < static_cast<int>(beams.size()); ++bi) {
            auto& bm = beams[bi];
            if (bm.done) { next_beams.push_back(bm); continue; }

            for (int d = 0; d < D; ++d) {
                x[d] = impl_->tok_emb[static_cast<size_t>(bm.last_tok) * D + d] +
                       pe1d[static_cast<size_t>(step) * D + d];
            }
            for (int l = 0; l < impl_->L; ++l) {
                const auto& blk = impl_->dec[l];
                blk.n1.apply(x.data(), 1, D, xn.data());
                blk.sqkv.matmul(xn.data(), 1, qkv.data());
                bm.self_k[l].insert(bm.self_k[l].end(), qkv.begin() + D, qkv.begin() + 2 * D);
                bm.self_v[l].insert(bm.self_v[l].end(), qkv.begin() + 2 * D, qkv.begin() + 3 * D);
                const int T = step + 1;
                std::fill(attn_out.begin(), attn_out.end(), 0.f);
                std::vector<float> sc(T);
                for (int h_i = 0; h_i < nH; ++h_i) {
                    const int off = h_i * hd;
                    float mx = -1e30f;
                    for (int t = 0; t < T; ++t) {
                        float dot = 0.f;
                        const float* kt = bm.self_k[l].data() + static_cast<size_t>(t) * D + off;
                        for (int k = 0; k < hd; ++k) dot += qkv[off + k] * kt[k];
                        sc[t] = dot * inv_sqrt_hd;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float sum_e = 0.f;
                    for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - mx); sum_e += sc[t]; }
                    const float inv_s = 1.f / sum_e;
                    for (int t = 0; t < T; ++t) {
                        const float wt = sc[t] * inv_s;
                        const float* vt = bm.self_v[l].data() + static_cast<size_t>(t) * D + off;
                        for (int k = 0; k < hd; ++k) attn_out[off + k] += wt * vt[k];
                    }
                }
                blk.so.matmul(attn_out.data(), 1, proj.data());
                for (int d = 0; d < D; ++d) x[d] += proj[d];

                blk.n2.apply(x.data(), 1, D, xn.data());
                blk.cq.matmul(xn.data(), 1, qkv.data());
                std::fill(attn_out.begin(), attn_out.end(), 0.f);
                std::vector<float> csc(S);
                const float* ckv_ptr = cross_kv[l].data();
                for (int h_i = 0; h_i < nH; ++h_i) {
                    const int off = h_i * hd;
                    float mx = -1e30f;
                    for (int s = 0; s < S; ++s) {
                        float dot = 0.f;
                        const float* ks = ckv_ptr + static_cast<size_t>(s) * 2 * D + off;
                        for (int k = 0; k < hd; ++k) dot += qkv[off + k] * ks[k];
                        csc[s] = dot * inv_sqrt_hd;
                        if (csc[s] > mx) mx = csc[s];
                    }
                    float sum_e = 0.f;
                    for (int s = 0; s < S; ++s) { csc[s] = std::exp(csc[s] - mx); sum_e += csc[s]; }
                    const float inv_s = 1.f / sum_e;
                    for (int s = 0; s < S; ++s) {
                        const float wt = csc[s] * inv_s;
                        const float* vs = ckv_ptr + static_cast<size_t>(s) * 2 * D + D + off;
                        for (int k = 0; k < hd; ++k) attn_out[off + k] += wt * vs[k];
                    }
                }
                blk.co.matmul(attn_out.data(), 1, proj.data());
                for (int d = 0; d < D; ++d) x[d] += proj[d];

                blk.n3.apply(x.data(), 1, D, xn.data());
                blk.f1.matmul(xn.data(), 1, ff1.data());
                for (float& v : ff1) if (v < 0.f) v = 0.f;
                blk.f2.matmul(ff1.data(), 1, proj.data());
                for (int d = 0; d < D; ++d) x[d] += proj[d];
            }

            impl_->dec_norm.apply(x.data(), 1, D, xn.data());
            float mx = -1e30f;
            for (int v = 0; v < impl_->V; ++v) {
                const int8_t* wr = impl_->head_w.data() + static_cast<size_t>(v) * D;
                float dot = 0.f;
                for (int d = 0; d < D; ++d) dot += static_cast<float>(wr[d]) * xn[d];
                logits[v] = dot * impl_->head_scale[v] + impl_->head_b[v];
                if (logits[v] > mx) mx = logits[v];
            }
            float sum_e = 0.f;
            for (float lg : logits) sum_e += std::exp(lg - mx);
            const float log_z = mx + std::log(sum_e);

            // Top-kBeam next tokens for this beam
            int top_i[kBeam] = {0, 0, 0};
            float top_v[kBeam] = {-1e30f, -1e30f, -1e30f};
            for (int v = 0; v < impl_->V; ++v) {
                if (v == impl_->pad_id || v == impl_->bos_id) continue;
                float lg = logits[v];
                if (lg > top_v[kBeam - 1]) {
                    int pos = kBeam - 1;
                    while (pos > 0 && lg > top_v[pos - 1]) {
                        top_v[pos] = top_v[pos - 1]; top_i[pos] = top_i[pos - 1]; --pos;
                    }
                    top_v[pos] = lg; top_i[pos] = v;
                }
            }
            for (int k = 0; k < kBeam; ++k) {
                float lp = top_v[k] - log_z;
                cands.push_back({bi, top_i[k], bm.logp + lp, std::exp(lp)});
            }
        }

        // Rank expanded candidates by length-normalized score
        std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
            float sa = a.logp / std::pow(static_cast<float>(beams[a.bidx].ids.size() + 2), 0.65f);
            float sb = b.logp / std::pow(static_cast<float>(beams[b.bidx].ids.size() + 2), 0.65f);
            return sa > sb;
        });

        for (const auto& cd : cands) {
            if (static_cast<int>(next_beams.size()) >= kBeam) break;
            Beam nb = beams[cd.bidx];
            nb.logp = cd.logp;
            if (cd.tok == impl_->eos_id) {
                nb.done = true;
            } else {
                nb.last_tok = cd.tok;
                if (cd.tok > 3 && cd.tok < static_cast<int>(impl_->vocab.size())) {
                    nb.ids.push_back(cd.tok);
                    nb.prob_sum += cd.prob;
                    if (has_rep_loop(nb.ids)) continue;  // prune looping beam!
                }
            }
            next_beams.push_back(std::move(nb));
        }
        if (next_beams.empty()) break;
        std::sort(next_beams.begin(), next_beams.end(),
                  [](const Beam& a, const Beam& b) { return a.norm_score() > b.norm_score(); });
        if (static_cast<int>(next_beams.size()) > kBeam) next_beams.resize(kBeam);
        beams = std::move(next_beams);
    }

    if (beams.empty() || has_rep_loop(beams[0].ids)) {
        res.tokens = 0; res.avg_conf = 0.f; res.latex.clear();
        return res;
    }
    const auto& best = beams[0];
    std::vector<std::string> out_toks;
    out_toks.reserve(best.ids.size());
    for (int id : best.ids) out_toks.push_back(impl_->vocab[id]);
    res.tokens = static_cast<int>(out_toks.size());
    res.avg_conf = res.tokens > 0 ? best.prob_sum / static_cast<float>(res.tokens) : 0.f;
    res.latex = detokenize_latex(out_toks);
    // Sanitize invalid LaTeX backslash noise on degraded scans (e.g. "\x" -> " x", "\+" -> "+", "\2" -> "2", "\\tan" -> "\tan")
    {
        std::string clean;
        clean.reserve(res.latex.size() + 8);
        const size_t n = res.latex.size();
        for (size_t i = 0; i < n; ++i) {
            if (res.latex[i] == '\\' && i + 1 < n) {
                const char c = res.latex[i + 1];
                // Invalid escaped digits or operators ("\+","\-","\=","\*","\0".."9")
                if ((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '=' || c == '*') {
                    clean.push_back(c);
                    ++i;
                    continue;
                }
                // Invalid single-letter commands ("\x" -> "x", inserting space if preceded by a letter like "\log")
                if (std::isalpha(static_cast<unsigned char>(c))) {
                    const bool single_alpha = (i + 2 >= n || !std::isalpha(static_cast<unsigned char>(res.latex[i + 2])));
                    if (single_alpha && c != 'P' && c != 'S' && c != 'L' && c != 'O') {
                        if (!clean.empty() && std::isalpha(static_cast<unsigned char>(clean.back()))) clean.push_back(' ');
                        clean.push_back(c);
                        ++i;
                        continue;
                    }
                }
            }
            clean.push_back(res.latex[i]);
        }
        res.latex = std::move(clean);
    }
    return res;
}

bool is_likely_math_line(const std::string& ocr_text, int box_w, int box_h, float median_line_h) {
    if (box_w <= 0 || box_h <= 0) return false;
    const bool tall = (median_line_h > 4.f && static_cast<float>(box_h) > 1.45f * median_line_h);
    int math_ops = 0, rule_chars = 0, uni_math = 0, has_eq = 0;
    int alpha_words = 0, cur_word = 0, non_space = 0, digits = 0, letters = 0;

    size_t i = 0, n = ocr_text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(ocr_text[i]);
        if (c < 0x80) {
            ++i;
            if (std::isspace(c)) {
                if (cur_word >= 4) ++alpha_words;
                cur_word = 0;
                continue;
            }
            ++non_space;
            if (std::isalpha(c)) {
                ++cur_word;
                ++letters;
            } else {
                if (cur_word >= 4) ++alpha_words;
                cur_word = 0;
                if (std::isdigit(c)) {
                    ++digits;
                } else if (c == '=') {
                    ++math_ops; ++has_eq; ++rule_chars;
                } else if (c == '-' || c == '~' || c == '_') {
                    ++math_ops; ++rule_chars;
                } else if (c == '+' || c == '^' || c == '<' || c == '>' ||
                           c == '/' || c == '\\' || c == '{' || c == '}' || c == '|') {
                    ++math_ops;
                }
            }
            continue;
        }
        // Decode UTF-8 codepoint
        uint32_t cp = 0;
        if ((c & 0xE0) == 0xC0 && i + 1 < n) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(ocr_text[i + 2]) & 0x3F);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(ocr_text[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(ocr_text[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(ocr_text[i + 3]) & 0x3F);
            i += 4;
        } else {
            ++i;
            continue;
        }
        if (cur_word >= 4) ++alpha_words;
        cur_word = 0;
        ++non_space;
        // Greek, math operators, arrows, blackboard/script symbols, ±, ×, ÷
        if ((cp >= 0x0370 && cp <= 0x03FF) || (cp >= 0x2190 && cp <= 0x22FF) ||
            (cp >= 0x2A00 && cp <= 0x2AFF) || (cp >= 0x2100 && cp <= 0x214F) ||
            (cp >= 0x1D400 && cp <= 0x1D7FF) || cp == 0x00B1 || cp == 0x00D7 || cp == 0x00F7) {
            ++uni_math;
            ++math_ops;
        }
    }
    if (cur_word >= 4) ++alpha_words;
    // Reject pure punctuation/border/rule fragments (e.g. "-----", "-=-=-", "~ r----~~") with no math symbols
    if ((digits + letters + uni_math) == 0) return false;
    if (rule_chars >= 4 && rule_chars * 2 > non_space && uni_math == 0) return false;
    if (tall && alpha_words <= 2 && (digits + math_ops + uni_math >= 1 || letters >= 2)) return true;
    if (uni_math >= 1 && alpha_words <= 2 && non_space >= 2) return true;
    if (has_eq >= 1 && ((alpha_words <= 1 && non_space >= 3) || (alpha_words == 0 && non_space >= 2))) return true;
    if (non_space >= 4 && math_ops >= 2 && alpha_words <= 1 &&
        static_cast<float>(math_ops) / static_cast<float>(non_space) >= 0.16f) {
        return true;
    }
    return false;
}

}  // namespace binnocr
